"""Task entry points. Each task runs in a spawned Python process."""

import os
import pickle
import queue
import threading
import time
import traceback
from dataclasses import asdict, replace
from pathlib import Path

import pandas as pd

from backtest.audit import AuditRun, _process_identity
from backtest.engine import BacktestEngine
from backtest.report import BacktestReport
from Data.data_service import UnifiedDataService, kline_duration
from Strategy.parameter_optimizer import (
    OptimizationResult,
    ParameterOptimizer,
    ParameterRange,
    get_all_optimizable_params,
    split_optimization_params,
)
from Strategy.templates import STRATEGY_REGISTRY
from web_quant.backend.common import atomic_json, clean, curve_points
from web_quant.backend.models import OptimizationInput, WebBacktest


class PipeEvents:
    """Synchronous child-to-parent events, without a Queue feeder to join on exit."""

    def __init__(self, connection):
        self.connection = connection

    def put(self, message, timeout=None):
        self.connection.send(message)

    def cancel_join_thread(self):
        # Kept for the parent-loss path; a Pipe has no background feeder thread.
        pass

    def close(self):
        self.connection.close()


def snapshot_data(snapshot):
    result = {key: value for key, value in snapshot.items() if key not in ("curve", "last_trade")}
    result["curve"] = [
        {"time": int(pd.Timestamp(timestamp).timestamp()), "value": equity}
        for timestamp, equity in snapshot["curve"]
    ]
    return result


def pinned_bars(settings):
    """Use the selected offline snapshot exclusively, including the warm-up."""
    from Data.data_service import INTERVAL_MAP, snapshot_frame
    from quantlab.data.bars import gaps
    from quantlab.data.catalog import Snapshot
    from quantlab.infrastructure.settings import workspace

    ref = settings.snapshot
    snap = Snapshot(workspace(), ref.dataset, ref.version)
    if snap.meta["symbol"] != settings.symbol:
        raise ValueError("交易对与固定快照不一致")
    count = settings.data_num + 350
    bars = snap.query(INTERVAL_MAP[settings.interval], limit=count)
    if bars.height < count or not gaps(bars).is_empty():
        raise ValueError(f"固定快照需要连续 {count} 根 K 线（含 350 根预热）")
    return snapshot_frame(snap, bars, settings.interval)


def chart_window(data, trades):
    """Bound browser payload and show only fills in the displayed time window."""
    window = data.tail(1000)
    bars = [
        {
            "open_time": int(pd.Timestamp(t).timestamp() * 1000),
            **dict(zip(("open", "high", "low", "close", "volume"), values, strict=True)),
        }
        for t, *values in window[["open", "high", "low", "close", "volume"]].itertuples(name=None)
    ]
    markers = []
    for trade in trades:
        stamp = int(pd.Timestamp(trade.timestamp).timestamp() * 1000)
        if bars and bars[0]["open_time"] <= stamp <= bars[-1]["open_time"]:
            markers.append({"time": stamp // 1000, "side": trade.side, "price": trade.price})
    return {"bars": bars, "markers": markers}


def store_backtest(directory, data, result, config, strategy_params):
    directory = Path(directory)
    with (directory / "artifact.pkl").open("wb") as stream:
        pickle.dump({"data": data, "result": result, "config": config}, stream, protocol=5)
    atomic_json(directory / "trades.json", result.completed_trades)
    summary = {
        "metrics": result.to_dict(),
        "fees": sum(fill.commission for fill in result.trades),
        "fills": len(result.trades),
        "bars": len(data),
        "chart": chart_window(data, result.trades),
        "snapshot": data.attrs.get("snapshot"),
        "equity": curve_points(result.equity_curve),
        "drawdown": curve_points(result.drawdown_curve),
        "configuration": asdict(config),
        "strategy": result.strategy_name,
        "strategy_params": strategy_params,
        "report_text": BacktestReport(
            result, result.strategy_name, config.symbol, config.interval
        ).format_text_report(),
    }
    atomic_json(directory / "result.json", summary)
    return summary


def optimize(spec, service, emit, stop):
    settings = OptimizationInput.model_validate(spec)
    config = settings.backtest_config()
    cutoff = pd.Timestamp(settings.selection_cutoff).tz_convert("UTC")
    emit("log", "读取选参区间的已收盘行情…")
    data = service.get_klines(
        settings.symbol,
        settings.interval,
        settings.data_num,
        end_time=cutoff,
        should_stop=stop.is_set,
    )
    if not data.empty:
        data = data.loc[data.index + kline_duration(settings.interval) <= cutoff]
    if data.empty:
        raise ValueError("选参区间没有可用行情")
    emit("log", f"选参区间 {data.index[0]} 至 {data.index[-1]} · {len(data):,} 根K线")
    if data.attrs.get("data_warning"):
        emit("log", data.attrs["data_warning"])
    strategy_class = STRATEGY_REGISTRY[settings.strategy]
    optimizer = ParameterOptimizer(
        strategy_class,
        data,
        config,
        optimization_metric=settings.optimization_metric,
        should_stop=stop.is_set,
    )
    definitions = get_all_optimizable_params(strategy_class(), include_risk_params=True)
    ranges = [ParameterRange(**item) for item in settings.param_ranges] or definitions[
        "strategy"
    ] + definitions["risk"]
    last_progress = [0.0]

    def progress(current, total):
        now = time.monotonic()
        if now - last_progress[0] >= 0.2 or current == total:
            last_progress[0] = now
            emit("progress", {"current": current, "total": total, "phase": "optimization"})

    def trial(row):
        emit("trial", {key: value for key, value in row.items() if key != "backtest_result"})

    common = {"param_ranges": ranges, "progress_callback": progress, "result_callback": trial}
    methods = {
        "网格搜索": lambda: optimizer.grid_search(**common, max_iterations=settings.iterations),
        "随机搜索": lambda: optimizer.random_search(**common, n_iterations=settings.iterations),
        "贝叶斯优化": lambda: optimizer.bayesian_optimization(
            **common, n_iterations=settings.iterations
        ),
        "遗传算法": lambda: optimizer.genetic_algorithm(
            **common, n_generations=max(5, settings.iterations // 20), population_size=20
        ),
        "模拟退火": lambda: optimizer.simulated_annealing(
            **common, n_iterations=settings.iterations
        ),
        "粒子群优化": lambda: optimizer.particle_swarm_optimization(
            **common, n_particles=20, n_iterations=max(5, settings.iterations // 20)
        ),
        "强化学习": lambda: optimizer.reinforcement_learning_optimize(
            **common, n_episodes=settings.iterations
        ),
    }
    if settings.opt_method == "复合优化":
        from Strategy.composite_param_optimizer import CompositeParameterOptimizer

        combined = CompositeParameterOptimizer(
            strategy_class, data, config, settings.optimization_metric, should_stop=stop.is_set
        )
        combined_result = combined.run_composite(
            ranges,
            iterations_per_algorithm=max(10, settings.iterations // 6),
            progress_callback=lambda name, current, total: progress(current, total),
            result_callback=lambda result: emit(
                "log", f"{result.algorithm_name} · 最优得分 {result.best_score:.4f}"
            ),
        )
        result = OptimizationResult(
            combined_result.best_params,
            combined_result.best_score,
            None,
            [row for algorithm in combined_result.all_results for row in algorithm.top_results],
            "composite",
            sum(item.iterations for item in combined_result.all_results),
            combined_result.execution_time,
        )
    else:
        result = methods[settings.opt_method]()
    result.selection_context = {
        "strategy": settings.strategy,
        "symbol": settings.symbol,
        "interval": settings.interval,
        "selection_start": data.index[0].isoformat(),
        "selection_end": (data.index[-1] + kline_duration(settings.interval)).isoformat(),
        "requested_cutoff": cutoff.isoformat(),
        "selection_bars": len(data),
        "selection_source": data.attrs.get("selection_source"),
        "backtest_config": asdict(config),
    }
    return {
        **result.to_dict(),
        "snapshot": data.attrs.get("snapshot"),
        "selection_context": result.selection_context,
        "convergence": result.convergence_data or [],
    }


def run_research(kind, spec, directory, emit, stop):
    if kind in ("search", "experiment"):
        from web_quant.backend.research import run_job

        result = run_job(kind, spec, emit, stop, Path(directory).name)
        atomic_json(Path(directory) / "result.json", result)
        return result
    service = UnifiedDataService()
    try:
        if kind == "optimization":
            result = optimize(spec, service, emit, stop)
            atomic_json(Path(directory) / "result.json", result)
            return result
        if kind in ("report", "enhanced"):
            with (Path(spec["artifact_directory"]) / "artifact.pkl").open("rb") as stream:
                artifact = pickle.load(stream)
            data, result, config = artifact["data"], artifact["result"], artifact["config"]
            if kind == "report":
                from backtest.visualization import BacktestVisualizer

                emit("log", "正在生成完整交互式 HTML 报告…")
                BacktestVisualizer().save_html_report(
                    data,
                    result,
                    str(Path(directory) / "report.html"),
                    config.interval,
                    f"回测报告 · {config.symbol}",
                )
                summary = {"report": True, "source_job": spec["source_job"]}
            else:
                from backtest.enhanced_backtester import EnhancedBacktester

                tester = EnhancedBacktester(
                    STRATEGY_REGISTRY[result.strategy_name], config, should_stop=stop.is_set
                )
                summary = {}
                for name, enabled, action in (
                    (
                        "scenarios",
                        spec.get("run_scenarios", True),
                        lambda: tester.run_all_scenarios(data, result.strategy_params),
                    ),
                    (
                        "monte_carlo",
                        spec.get("run_monte_carlo", True),
                        lambda: tester.run_monte_carlo(
                            data,
                            n_simulations=spec.get("n_simulations", 30),
                            strategy_params=result.strategy_params,
                        ),
                    ),
                    (
                        "walk_forward",
                        spec.get("run_walk_forward", False),
                        lambda: tester.run_walk_forward(data),
                    ),
                ):
                    if stop.is_set():
                        raise InterruptedError("强化回测已取消")
                    if enabled:
                        emit("log", f"正在运行 {name}…")
                        try:
                            summary[name] = clean(action())
                        except InterruptedError:
                            raise
                        except Exception as exc:
                            summary[name + "_error"] = str(exc)
            summary["snapshot"] = data.attrs.get("snapshot")
            summary["symbol"] = config.symbol
            summary["interval"] = config.interval
            atomic_json(Path(directory) / "result.json", summary)
            return summary
        if kind == "holdout":
            from core.config import BacktestConfig

            context, candidate = spec["context"], spec["candidate"]
            strategy_class = STRATEGY_REGISTRY[context["strategy"]]
            proposed_strategy, proposed_risk = split_optimization_params(
                candidate["params"], strategy_class
            )
            params = candidate.get("strategy_params") or proposed_strategy
            risk = candidate.get("risk_params")
            config = replace(
                BacktestConfig(**context["backtest_config"]),
                **(risk if risk is not None else proposed_risk),
            )
            data = service.get_test_window(
                config.symbol,
                config.interval,
                pd.Timestamp(context["selection_end"]),
                pd.Timestamp.now(tz="UTC"),
                **(
                    {"selection_source": context["selection_source"]}
                    if context.get("selection_source")
                    else {}
                ),
                should_stop=stop.is_set,
                status_callback=lambda text: emit("log", text),
                progress_callback=lambda current, total: emit(
                    "progress",
                    {
                        "current": current,
                        "total": total,
                        "phase": "data",
                    },
                ),
            )
        else:
            settings = WebBacktest.model_validate(spec)
            config, params = settings.backtest_config(), settings.strategy_params
            strategy_class = STRATEGY_REGISTRY[settings.strategy]
            emit("log", f"读取 {config.symbol} {config.interval} 行情…")
            if settings.snapshot:
                data = pinned_bars(settings)
            else:
                data = service.get_backtest_data(
                    settings.symbol, settings.interval, settings.data_num, should_stop=stop.is_set
                )
        if data.empty:
            raise ValueError("没有可用行情")
        if data.attrs.get("data_warning"):
            emit("log", data.attrs["data_warning"])
        emit("log", f"开始逐根回测 · {len(data):,} 根K线")
        strategy = strategy_class(params)
        initial_params = strategy.get_parameters()
        engine = BacktestEngine(strategy, config)
        result = engine.run(
            data,
            should_stop=stop.is_set,
            progress_callback=lambda snapshot: emit("snapshot", snapshot_data(snapshot)),
        )
        return store_backtest(directory, data, result, config, initial_params)
    finally:
        service._close_client()


def task_entry(kind, spec, directory, events, stop, commands):
    """The only multiprocessing entry point. All API data stays JSON serializable."""
    directory = Path(directory)
    metadata = {key: value for key, value in spec.items() if key not in ("api_key", "api_secret")}
    parent_pid = os.getppid()
    parent_identity = _process_identity(parent_pid)
    orphaned = threading.Event()
    finished = threading.Event()

    def parent_lost():
        identity = _process_identity(parent_pid)
        return identity != "unknown" and identity != parent_identity

    def watch_parent():
        while not finished.wait(0.5):
            if parent_lost():
                orphaned.set()
                stop.set()
                events.cancel_join_thread()
                return

    def enqueue(message):
        while not orphaned.is_set():
            try:
                events.put(message, timeout=0.25)
                return
            except queue.Full:
                if parent_lost():
                    orphaned.set()
                    stop.set()
                    events.cancel_join_thread()

    threading.Thread(target=watch_parent, name="parent-watch", daemon=True).start()
    try:
        with AuditRun("web_" + kind, metadata) as audit:

            def emit(event_type, value):
                audit.event(event_type, value=value)
                enqueue({"type": event_type, "data": clean(value)})

            emit("audit", str(audit.path))
            emit("started", {"pid": os.getpid()})
            try:
                if stop.is_set():
                    raise InterruptedError("任务已取消")
                market = {}
                if kind == "live":
                    from web_quant.backend.paper import simulate

                    simulate(spec, emit, stop, commands)
                else:
                    from quantlab.application.records import result_market

                    result = run_research(kind, spec, directory, emit, stop)
                    market = result_market(result)
                if stop.is_set():
                    raise InterruptedError("任务已取消")
                emit(
                    "completed",
                    {"has_result": (directory / "result.json").exists(), "market": market},
                )
            except InterruptedError as exc:
                audit.outcome = "interrupted" if orphaned.is_set() else "cancelled"
                if orphaned.is_set():
                    audit.event("parent_lost", parent_pid=parent_pid)
                emit("cancelled", str(exc))
            except Exception as exc:
                audit.outcome = "failed"
                emit("error", {"message": str(exc), "traceback": traceback.format_exc()})
    except Exception as exc:
        enqueue(
            {"type": "error", "data": {"message": str(exc), "traceback": traceback.format_exc()}}
        )
    finally:
        if parent_lost():
            events.cancel_join_thread()
        finished.set()
        events.close()
