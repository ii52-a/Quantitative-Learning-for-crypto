"""Task entry points. Each task runs in a spawned Python process."""

import os
import pickle
import queue
import time
import traceback
import threading
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from backtest.audit import AuditRun, _process_identity
from backtest.engine import BacktestEngine
from backtest.report import BacktestReport
from Data.data_service import UnifiedDataService, kline_duration
from Strategy.parameter_optimizer import (
    OptimizationResult, ParameterOptimizer, ParameterRange, get_all_optimizable_params,
    split_optimization_params,
)
from Strategy.templates import STRATEGY_REGISTRY
from web_quant.backend.common import atomic_json, clean, curve_points
from web_quant.backend.models import BacktestInput, OptimizationInput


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


def store_backtest(directory, data, result, config, strategy_params):
    directory = Path(directory)
    with (directory / "artifact.pkl").open("wb") as stream:
        pickle.dump({"data": data, "result": result, "config": config}, stream, protocol=5)
    atomic_json(directory / "trades.json", result.completed_trades)
    summary = {
        "metrics": result.to_dict(),
        "fees": sum(fill.commission for fill in result.trades),
        "fills": len(result.trades), "bars": len(data),
        "equity": curve_points(result.equity_curve),
        "drawdown": curve_points(result.drawdown_curve),
        "configuration": asdict(config),
        "strategy": result.strategy_name, "strategy_params": strategy_params,
        "report_text": BacktestReport(result, result.strategy_name, config.symbol, config.interval).format_text_report(),
    }
    atomic_json(directory / "result.json", summary)
    return summary


def optimize(spec, service, emit, stop):
    settings = OptimizationInput.model_validate(spec)
    config = settings.backtest_config()
    cutoff = pd.Timestamp(settings.selection_cutoff).tz_convert("UTC")
    emit("log", "读取选参区间的已收盘行情…")
    data = service.get_klines(settings.symbol, settings.interval, settings.data_num,
                              end_time=cutoff, should_stop=stop.is_set)
    if not data.empty:
        data = data.loc[data.index + kline_duration(settings.interval) <= cutoff]
    if data.empty:
        raise ValueError("选参区间没有可用行情")
    emit("log", f"选参区间 {data.index[0]} 至 {data.index[-1]} · {len(data):,} 根K线")
    if data.attrs.get("data_warning"):
        emit("log", data.attrs["data_warning"])
    strategy_class = STRATEGY_REGISTRY[settings.strategy]
    optimizer = ParameterOptimizer(strategy_class, data, config,
                                   optimization_metric=settings.optimization_metric, should_stop=stop.is_set)
    definitions = get_all_optimizable_params(strategy_class(), include_risk_params=True)
    ranges = [ParameterRange(**item) for item in settings.param_ranges] or definitions["strategy"] + definitions["risk"]
    last_progress = [0.0]

    def progress(current, total):
        now = time.monotonic()
        if now - last_progress[0] >= .2 or current == total:
            last_progress[0] = now
            emit("progress", {"current": current, "total": total, "phase": "optimization"})

    def trial(row):
        emit("trial", {key: value for key, value in row.items() if key != "backtest_result"})

    common = {"param_ranges": ranges, "progress_callback": progress, "result_callback": trial}
    methods = {
        "网格搜索": lambda: optimizer.grid_search(**common, max_iterations=settings.iterations),
        "随机搜索": lambda: optimizer.random_search(**common, n_iterations=settings.iterations),
        "贝叶斯优化": lambda: optimizer.bayesian_optimization(**common, n_iterations=settings.iterations),
        "遗传算法": lambda: optimizer.genetic_algorithm(
            **common, n_generations=max(5, settings.iterations // 20), population_size=20),
        "模拟退火": lambda: optimizer.simulated_annealing(**common, n_iterations=settings.iterations),
        "粒子群优化": lambda: optimizer.particle_swarm_optimization(
            **common, n_particles=20, n_iterations=max(5, settings.iterations // 20)),
        "强化学习": lambda: optimizer.reinforcement_learning_optimize(**common, n_episodes=settings.iterations),
    }
    if settings.opt_method == "复合优化":
        from Strategy.composite_param_optimizer import CompositeParameterOptimizer
        combined = CompositeParameterOptimizer(strategy_class, data, config,
                                               settings.optimization_metric, should_stop=stop.is_set)
        combined_result = combined.run_composite(
            ranges, iterations_per_algorithm=max(10, settings.iterations // 6),
            progress_callback=lambda name, current, total: progress(current, total),
            result_callback=lambda result: emit("log", f"{result.algorithm_name} · 最优得分 {result.best_score:.4f}"),
        )
        result = OptimizationResult(
            combined_result.best_params, combined_result.best_score, None,
            [row for algorithm in combined_result.all_results for row in algorithm.top_results],
            "composite", sum(item.iterations for item in combined_result.all_results),
            combined_result.execution_time,
        )
    else:
        result = methods[settings.opt_method]()
    result.selection_context = {
        "strategy": settings.strategy, "symbol": settings.symbol, "interval": settings.interval,
        "selection_start": data.index[0].isoformat(),
        "selection_end": (data.index[-1] + kline_duration(settings.interval)).isoformat(),
        "requested_cutoff": cutoff.isoformat(), "selection_bars": len(data), "backtest_config": asdict(config),
    }
    return {**result.to_dict(), "selection_context": result.selection_context,
            "convergence": result.convergence_data or []}


def run_research(kind, spec, directory, emit, stop):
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
                BacktestVisualizer().save_html_report(data, result, str(Path(directory) / "report.html"),
                                                      config.interval, f"回测报告 · {config.symbol}")
                summary = {"report": True, "source_job": spec["source_job"]}
            else:
                from backtest.enhanced_backtester import EnhancedBacktester
                tester = EnhancedBacktester(STRATEGY_REGISTRY[result.strategy_name], config, should_stop=stop.is_set)
                summary = {}
                for name, enabled, action in (
                    ("scenarios", spec.get("run_scenarios", True),
                     lambda: tester.run_all_scenarios(data, result.strategy_params)),
                    ("monte_carlo", spec.get("run_monte_carlo", True),
                     lambda: tester.run_monte_carlo(data, n_simulations=spec.get("n_simulations", 30),
                                                    strategy_params=result.strategy_params)),
                    ("walk_forward", spec.get("run_walk_forward", False), lambda: tester.run_walk_forward(data)),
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
            atomic_json(Path(directory) / "result.json", summary)
            return summary
        if kind == "holdout":
            from core.config import BacktestConfig
            context, candidate = spec["context"], spec["candidate"]
            strategy_class = STRATEGY_REGISTRY[context["strategy"]]
            proposed_strategy, proposed_risk = split_optimization_params(candidate["params"], strategy_class)
            params = candidate.get("strategy_params") or proposed_strategy
            risk = candidate.get("risk_params")
            config = replace(BacktestConfig(**context["backtest_config"]),
                             **(risk if risk is not None else proposed_risk))
            data = service.get_test_window(
                config.symbol, config.interval, pd.Timestamp(context["selection_end"]), pd.Timestamp.now(tz="UTC"),
                should_stop=stop.is_set, status_callback=lambda text: emit("log", text),
                progress_callback=lambda current, total: emit("progress", {
                    "current": current, "total": total, "phase": "data",
                }),
            )
        else:
            settings = BacktestInput.model_validate(spec)
            config, params = settings.backtest_config(), settings.strategy_params
            strategy_class = STRATEGY_REGISTRY[settings.strategy]
            emit("log", f"读取 {config.symbol} {config.interval} 行情…")
            data = service.get_backtest_data(settings.symbol, settings.interval, settings.data_num,
                                             should_stop=stop.is_set)
        if data.empty:
            raise ValueError("没有可用行情")
        if data.attrs.get("data_warning"):
            emit("log", data.attrs["data_warning"])
        emit("log", f"开始逐根回测 · {len(data):,} 根K线")
        strategy = strategy_class(params)
        initial_params = strategy.get_parameters()
        engine = BacktestEngine(strategy, config)
        result = engine.run(data, should_stop=stop.is_set,
                            progress_callback=lambda snapshot: emit("snapshot", snapshot_data(snapshot)))
        return store_backtest(directory, data, result, config, initial_params)
    finally:
        service._close_client()


def run_live(spec, emit, stop, commands):
    from Trading.live_trader import LiveTrader, TradingConfig, TradingMode
    from Strategy.templates import get_strategy
    interval = spec["interval"].replace("min", "m")
    config_fields = TradingConfig.__dataclass_fields__
    values = {key: value for key, value in spec.items() if key in config_fields}
    values.update(
        mode=TradingMode[spec["mode"]], interval=interval, testnet=spec["mode"] == "TEST",
        api_key=spec.get("api_key") or os.getenv("BINANCE_API_KEY", "") or os.getenv("API_KEY", ""),
        api_secret=spec.get("api_secret") or os.getenv("BINANCE_API_SECRET", "") or os.getenv("API_SECRET", ""),
    )
    trader = LiveTrader(TradingConfig(**values))
    latest = None
    live_finished = threading.Event()

    def stop_on_disconnect():
        while not live_finished.wait(.2):
            if stop.is_set():
                trader.stop()
                return

    guardian = threading.Thread(target=stop_on_disconnect, name="live-stop-watch", daemon=True)
    guardian.start()
    try:
        if not trader.connect():
            raise ValueError("连接交易环境失败，请检查配置")
        trader.set_strategy(get_strategy(spec["strategy"], spec["strategy_params"]))
        trader.set_callbacks(
            order_callback=lambda order: emit("order", order),
            error_callback=lambda text: emit("log", text),
        )
        emit("log", "交易环境已连接，等待启动策略")
        history = []
        refresh_at = 0.0
        while not stop.is_set():
            try:
                command = commands.get(timeout=.15)
                if command["action"] == "start":
                    if not trader.start():
                        raise ValueError("交易策略启动失败")
                    emit("log", "交易策略已启动")
                elif command["action"] == "stop":
                    trader.stop()
                    emit("log", "交易策略已停止")
                elif command["action"] == "refresh":
                    refresh_at = 0
            except queue.Empty:
                pass
            if time.monotonic() >= refresh_at:
                trader._update_positions()
                stats = trader.get_statistics()
                point = {"time": int(time.time()), "value": stats["balance"] + stats["unrealized_pnl"]}
                if history and history[-1]["time"] == point["time"]:
                    history[-1] = point
                else:
                    history.append(point)
                history = history[-2000:]
                latest = {
                    "connected": True, "running": trader.is_running, "mode": spec["mode"],
                    "symbol": trader.config.symbol, "strategy": spec["strategy"],
                    "stats": stats, "positions": [clean(value) for value in list(trader.positions.values())],
                    "orders": trader.get_pending_orders(), "indicators": trader.get_indicators(),
                    "reason": trader.get_signal_reason(), "trades": trader.get_trade_history(100),
                    "equity": history, "ticker": trader.get_ticker_24hr(trader.config.symbol),
                }
                emit("live", latest)
                refresh_at = time.monotonic() + 3
    finally:
        try:
            trader.stop()
        finally:
            live_finished.set()
            guardian.join()
        if latest is not None:
            emit("live", {**latest, "connected": False, "running": False})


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
        while not finished.wait(.5):
            if parent_lost():
                orphaned.set()
                stop.set()
                events.cancel_join_thread()
                return

    def enqueue(message):
        while not orphaned.is_set():
            try:
                events.put(message, timeout=.25)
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
                if kind == "live":
                    run_live(spec, emit, stop, commands)
                else:
                    run_research(kind, spec, directory, emit, stop)
                if stop.is_set():
                    raise InterruptedError("任务已取消")
                emit("completed", {"has_result": (directory / "result.json").exists()})
            except InterruptedError as exc:
                audit.outcome = "interrupted" if orphaned.is_set() else "cancelled"
                if orphaned.is_set():
                    audit.event("parent_lost", parent_pid=parent_pid)
                emit("cancelled", str(exc))
            except Exception as exc:
                audit.outcome = "failed"
                emit("error", {"message": str(exc), "traceback": traceback.format_exc()})
    except Exception as exc:
        enqueue({"type": "error", "data": {"message": str(exc), "traceback": traceback.format_exc()}})
    finally:
        if parent_lost():
            events.cancel_join_thread()
        finished.set()
        events.close()
