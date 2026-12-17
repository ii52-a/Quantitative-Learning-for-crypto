import logging
import multiprocessing
import os
import queue
import threading
import time
from collections import deque
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from quantlab.infrastructure.records import job_entries
from quantlab.infrastructure.settings import web_runtime, workspace
from web_quant.backend.common import atomic_json, clean, read_json
from web_quant.backend.tasks import PipeEvents, task_entry

TERMINAL = {"completed", "failed", "cancelled", "interrupted"}
logger = logging.getLogger(__name__)


def utc_now():
    return datetime.now(UTC).isoformat()


class JobManager:
    def __init__(
        self,
        root=None,
        max_workers=2,
        *,
        cancel_timeout=5,
        live_cancel_timeout=15,
        worker_target=task_entry,
    ):
        self.root = Path(root) if root is not None else web_runtime() / "jobs"
        self.root.mkdir(parents=True, exist_ok=True)
        self._ownership = (self.root.parent / "server.lock").open("a+b")
        try:
            if os.name == "nt":
                import msvcrt

                if self._ownership.seek(0, 2) == 0:
                    self._ownership.write(b"0")
                    self._ownership.flush()
                self._ownership.seek(0)
                msvcrt.locking(self._ownership.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(self._ownership.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            self._ownership.close()
            raise RuntimeError("此工作区已有 Web 服务在运行，请使用已有服务或先关闭它") from exc
        self.max_workers = max_workers
        self.cancel_timeout = cancel_timeout
        self.live_cancel_timeout = live_cancel_timeout
        self.worker_target = worker_target
        self.context = multiprocessing.get_context("spawn")
        self.lock = threading.RLock()
        self.jobs = {}
        self.active = {}
        self.waiting = deque()
        self.closing = False
        for state in job_entries(workspace(), self.root):
            try:
                path = self.root / state["id"] / "job.json"
                resume_queued = state["status"] == "queued" and state["kind"] != "live"
                if state["status"] not in TERMINAL and not resume_queued:
                    cancelling = state["status"] == "cancelling"
                    state.update(
                        status="cancelled" if cancelling else "interrupted",
                        ended_at=utc_now(),
                        message="服务重启，已结束取消任务"
                        if cancelling
                        else "服务重启，先前任务已中断",
                    )
                self._recover_result(state, path.parent)
                if state["status"] in {"cancelled", "interrupted", "failed"}:
                    self._recover_trials(state)
                if state["kind"] == "live" and state["status"] in TERMINAL and state.get("live"):
                    state["live"].update(connected=False, running=False)
                atomic_json(path, state)
                self.jobs[state["id"]] = state
                if resume_queued:
                    self.waiting.append((state["id"], state["config"]))
            except (OSError, ValueError, KeyError):
                continue
        self.monitor = threading.Thread(target=self._monitor, name="web-task-monitor", daemon=True)
        self.monitor.start()

    @staticmethod
    def _recover_result(state, directory):
        if state["status"] != "interrupted" or not (directory / "result.json").exists():
            return False
        state["has_result"] = True
        if state.get("audit_path"):
            status_path = Path(state["audit_path"]).with_suffix("").with_suffix(".status.json")
            if status_path.exists() and read_json(status_path).get("status") == "completed":
                state.update(status="completed", message="已恢复完整回测结果")
                return True
        state["message"] = "服务中断，已恢复中断前生成的结果"
        return True

    @staticmethod
    def _recover_trials(state):
        if state["kind"] == "experiment" and not state.get("attempts_closed"):
            from quantlab.infrastructure.store import TrialStore

            TrialStore(workspace()).interrupt(state["id"], state["message"])
            state["attempts_closed"] = True

    def check_idle(self, kind, study):
        with self.lock:
            if any(
                s["kind"] == kind
                and s["config"].get("study_id") == study
                and s["status"] not in TERMINAL
                for s in self.jobs.values()
            ):
                raise ValueError("该研究已有排队或运行中的任务，请勿重复提交")

    def submit(self, kind, spec, *, cached=None):
        with self.lock:
            if self.closing:
                raise ValueError("服务正在关闭")
            if kind == "live" and any(
                row["kind"] == "live" and row["status"] not in TERMINAL
                for row in self.jobs.values()
            ):
                raise ValueError("已有交易会话，请先断开当前会话")
            if kind in {"experiment", "search"}:
                self.check_idle(kind, spec["study_id"])
            identifier = uuid4().hex
            state = {
                "id": identifier,
                "kind": kind,
                "status": "queued",
                "created_at": utc_now(),
                "message": "等待执行",
                "logs": [],
                "version": 1,
                "config": {
                    key: value
                    for key, value in clean(spec).items()
                    if key not in ("api_key", "api_secret")
                },
            }
            state["workspace"] = str(workspace())
            self.jobs[identifier] = state
            if cached is None:
                self.waiting.append((identifier, spec))
            else:
                atomic_json(self.root / identifier / "result.json", cached)
                total = min(cached["unique"], spec["budget"])
                state.update(
                    has_result=True,
                    status="completed",
                    ended_at=utc_now(),
                    result_market=cached.get("market"),
                    message="预算已完成，复用检查点",
                    progress=dict(current=total, total=total, phase=kind),
                )
            self._persist(state)
            return self.public(state)

    def public(self, state):
        return clean(state)

    def catalog(self):
        # Project just the uniform summary while holding the lock. Do not copy logs or curves.
        from quantlab.application.records import job_entry

        with self.lock:
            return [job_entry(state) for state in self.jobs.values()]

    def list(self):
        with self.lock:
            ordered = sorted(self.jobs.values(), key=lambda row: row["created_at"], reverse=True)
            return [
                self.public(
                    {
                        key: value
                        for key, value in row.items()
                        if key not in ("snapshot", "live", "trials", "logs", "error")
                    }
                )
                for i, row in enumerate(ordered)
                if i < 200 or row["status"] not in TERMINAL
            ]

    def get(self, identifier):
        with self.lock:
            return self.public(self.jobs[identifier])

    def directory(self, identifier):
        if identifier not in self.jobs:
            raise KeyError(identifier)
        return self.root / identifier

    def cancel(self, identifier):
        with self.lock:
            state = self.jobs[identifier]
            if state["status"] in TERMINAL:
                return self.public(state)
            if state["status"] == "cancelling":
                return self.public(state)
            if identifier in self.active:
                self._request_cancel(state, self.active[identifier])
            else:
                state.update(status="cancelled", ended_at=utc_now(), message="已取消排队任务")
            self._persist(state)
            return self.public(state)

    def _request_cancel(self, state, handle):
        timeout = self.live_cancel_timeout if state["kind"] == "live" else self.cancel_timeout
        handle["cancel_deadline"] = time.monotonic() + timeout
        handle["stop"].set()
        state.update(
            status="cancelling",
            cancel_requested_at=utc_now(),
            message=f"正在取消，最多等待 {timeout:g} 秒后结束后台进程",
        )

    def command(self, identifier, action):
        with self.lock:
            state = self.jobs[identifier]
            if (
                state["kind"] != "live"
                or identifier not in self.active
                or state["status"] in TERMINAL
            ):
                raise ValueError("交易会话尚未就绪")
            self.active[identifier]["commands"].put({"action": action})

    def _persist(self, state):
        state["version"] += 1
        atomic_json(self.root / state["id"] / "job.json", state)

    def _consume(self, state, event):
        event_type, data = event["type"], event["data"]
        if state["status"] in TERMINAL:
            return
        cancelling = state["status"] == "cancelling"
        cancel_message = state["message"]
        if event_type == "started":
            state.update(
                status="cancelling" if state["status"] == "cancelling" else "running",
                started_at=utc_now(),
                pid=data["pid"],
                message="正在执行",
            )
        elif event_type == "audit":
            state["audit_path"] = data
        elif event_type in ("log", "order"):
            state["logs"].append(
                {"time": utc_now(), "text": data if isinstance(data, str) else str(data)}
            )
            state["logs"] = state["logs"][-250:]
            state["message"] = data if isinstance(data, str) else "订单状态已更新"
        elif event_type == "progress":
            state["progress"] = data
            if state["kind"] in ("search", "experiment"):
                state["message"] = f"已完成 {data['current']:,}/{data['total']:,} 个候选"
        elif event_type == "snapshot":
            state["snapshot"] = data
            state["progress"] = {
                "current": data["current"],
                "total": data["total"],
                "phase": "backtest",
            }
            state["message"] = f"回测进度 {data['current']:,}/{data['total']:,}"
        elif event_type == "trial":
            state.setdefault("trials", []).append(data)
            state["trials"] = state["trials"][-100:]
        elif event_type == "live":
            state["live"] = data
            state["message"] = "交易运行中" if data["running"] else "交易环境已连接"
        elif event_type == "completed":
            state.update(
                status="cancelled" if cancelling else "completed",
                ended_at=utc_now(),
                message="已取消" if cancelling else "任务已完成",
                has_result=data["has_result"],
                result_market=data.get("market"),
            )
        elif event_type == "cancelled":
            state.update(status="cancelled", ended_at=utc_now(), message=data)
            state["has_result"] = (self.root / state["id"] / "result.json").exists()
        elif event_type == "error":
            state.update(
                status="cancelled" if cancelling else "failed",
                ended_at=utc_now(),
                message="任务已取消" if cancelling else data["message"],
                error=data,
            )
        if cancelling and state["status"] not in TERMINAL:
            state["message"] = cancel_message

    @staticmethod
    def _read_events(connection, inbox, finished, stop):
        # recv can block on a partial frame if a child is killed mid-write. Keep
        # it away from the scheduler lock, API threads and every other task.
        try:
            while not stop.is_set():
                event = connection.recv()
                while not stop.is_set():
                    try:
                        inbox.put(event, timeout=0.1)
                        break
                    except queue.Full:
                        pass
        except (EOFError, OSError, ValueError):
            pass
        finally:
            connection.close()
            finished.set()

    def _start(self, state, spec):
        reader, writer = self.context.Pipe(duplex=False)
        handle = {
            "events": queue.Queue(maxsize=256),
            "reader": reader,
            "reader_finished": threading.Event(),
            "reader_stop": threading.Event(),
            "stop": self.context.Event(),
            "commands": self.context.Queue(),
        }
        process = self.context.Process(
            target=self.worker_target,
            args=(
                state["kind"],
                spec,
                str(self.root / state["id"]),
                PipeEvents(writer),
                handle["stop"],
                handle["commands"],
            ),
            name=f"quant-{state['kind']}-{state['id'][:6]}",
        )
        try:
            process.start()
        except Exception:
            reader.close()
            handle["commands"].close()
            raise
        finally:
            writer.close()
        handle["process"] = process
        self.active[state["id"]] = handle
        threading.Thread(
            target=self._read_events,
            args=(reader, handle["events"], handle["reader_finished"], handle["reader_stop"]),
            name=f"events-{state['id'][:6]}",
            daemon=True,
        ).start()
        state.update(status="starting", pid=process.pid, message="启动独立计算进程")
        self._persist(state)

    def _close_audit(self, state, forced):
        if not state.get("audit_path"):
            return
        if not forced and state["status"] != "interrupted":
            return
        # The process has exited. Flag unfinished engine/optimizer child runs
        # as well as the outer task, without rewriting compressed log data.
        for path in Path(state["audit_path"]).parent.glob("*.status.json"):
            try:
                status = read_json(path)
                if status.get("pid") != state.get("pid") or status.get("status") != "running":
                    continue
                status.update(
                    status="cancelled" if state["status"] == "cancelled" else "interrupted",
                    ended_at=utc_now(),
                    forced_termination=forced,
                    reason="Task process stopped before audit cleanup finished",
                )
                atomic_json(path, status)
            except (OSError, ValueError):
                logger.exception("Could not finalize task audit %s", path)

    def _service(self, identifier, handle):
        state = self.jobs[identifier]
        process = handle["process"]
        dirty = False
        # Bound the time and number of events handled under the shared lock.
        deadline = time.monotonic() + 0.025
        for _ in range(64):
            try:
                event = handle["events"].get_nowait()
            except queue.Empty:
                break
            try:
                self._consume(state, event)
                dirty = True
            except (KeyError, TypeError, ValueError):
                logger.exception("Invalid worker event for %s", identifier)
            if time.monotonic() >= deadline:
                break
        now = time.monotonic()
        if state["status"] in TERMINAL:
            # Even a worker that sent its final event must actually exit.
            handle.setdefault("cancel_deadline", now + 2)
        cancel_deadline = handle.get("cancel_deadline")
        if process.is_alive() and cancel_deadline is not None and now >= cancel_deadline:
            if not handle.get("terminated_at"):
                process.terminate()
                handle["terminated_at"] = now
                state["forced_termination"] = True
                dirty = True
            elif now - handle["terminated_at"] >= 2:
                process.kill()
        if not process.is_alive():
            handle.setdefault("exited_at", now)
            drained = handle["reader_finished"].is_set() and handle["events"].empty()
            if drained or now - handle["exited_at"] >= 2:
                process.join(timeout=0)
                if state["status"] not in TERMINAL:
                    cancelled = state["status"] == "cancelling"
                    state.update(
                        status="cancelled" if cancelled else "interrupted",
                        ended_at=utc_now(),
                        message="已取消，后台进程已结束"
                        if cancelled
                        else f"计算进程意外退出（{process.exitcode}）",
                    )
                if state["status"] == "cancelled":
                    state["has_result"] = (self.root / identifier / "result.json").exists()
                if state["kind"] == "live" and state.get("live"):
                    state["live"].update(connected=False, running=False)
                if state["status"] != "completed":
                    self._recover_trials(state)
                self._close_audit(state, state.get("forced_termination", False))
                handle["reader_stop"].set()
                handle["commands"].cancel_join_thread()
                handle["commands"].close()
                process.close()
                del self.active[identifier]
                dirty = True
        if dirty:
            self._persist(state)

    def _monitor(self):
        while True:
            with self.lock:
                for identifier, handle in list(self.active.items()):
                    try:
                        self._service(identifier, handle)
                    except Exception:
                        # One damaged event channel must not kill the scheduler.
                        logger.exception("Task monitor error for %s", identifier)
                research_count = sum(self.jobs[key]["kind"] != "live" for key in self.active)
                for _ in range(len(self.waiting)):
                    identifier, spec = self.waiting.popleft()
                    state = self.jobs[identifier]
                    if state["status"] in TERMINAL:
                        continue
                    if self.closing:
                        state.update(
                            status="cancelled",
                            ended_at=utc_now(),
                            message="服务关闭，已取消排队任务",
                        )
                        self._persist(state)
                        continue
                    if state["kind"] != "live" and research_count >= self.max_workers:
                        self.waiting.append((identifier, spec))
                        continue
                    try:
                        self._start(state, spec)
                    except Exception as exc:
                        state.update(
                            status="failed", ended_at=utc_now(), message=f"启动计算进程失败：{exc}"
                        )
                        self._persist(state)
                        logger.exception("Could not start task %s", identifier)
                    research_count += state["kind"] != "live" and identifier in self.active
                if self.closing and not self.active and not self.waiting:
                    return
            time.sleep(0.05)

    def shutdown(self):
        with self.lock:
            self.closing = True
            for identifier, handle in self.active.items():
                state = self.jobs[identifier]
                if state["status"] not in TERMINAL and state["status"] != "cancelling":
                    self._request_cancel(state, handle)
                    self._persist(state)
        self.monitor.join(timeout=max(self.cancel_timeout, self.live_cancel_timeout) + 7)
        if self.monitor.is_alive():
            raise RuntimeError("后台任务未在关闭期限内退出")
        self._ownership.close()
