import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import time
import threading
from PyQt5.QtCore import QEventLoop, QTimer, QThread
from PyQt5.QtWidgets import QApplication, QWidget
from UI.main_ui import TradingUI, OptimizerWorker

class Harness(QWidget):
    _run_network_task = TradingUI._run_network_task
    _shutdown_thread = TradingUI._shutdown_thread

def test_slow_network_keeps_gui_ticking_and_returns_on_gui_thread():
    app = QApplication.instance() or QApplication([])
    host = Harness()
    loop = QEventLoop()
    ticks = []
    results = []
    main_thread = threading.get_ident()
    timer = QTimer()
    timer.timeout.connect(lambda: ticks.append(time.monotonic()))
    timer.start(10)
    def action():
        assert threading.get_ident() != main_thread
        time.sleep(.2)
        return 42
    def complete(value, error):
        results.append((value,error,threading.get_ident()))
        loop.quit()
    host._run_network_task(action,complete)
    tasks=list(host._network_tasks)
    QTimer.singleShot(3000,loop.quit)
    loop.exec_()
    for task in tasks:
        task.wait(1000)
    timer.stop()
    assert len(ticks) >= 3
    assert results == [(42,None,main_thread)]
    app.processEvents()

def test_shutdown_calls_optimizer_stop_without_wrong_timeout_argument():
    app = QApplication.instance() or QApplication([])
    host=Harness()
    worker=OptimizerWorker({})
    host._shutdown_thread(worker,'optimizer')
    assert worker._stopped


def test_optimizer_initialization_does_not_clear_ui_stop_request(monkeypatch):
    import pandas as pd
    from Strategy.parameter_optimizer import ParameterOptimizer, ParameterRange
    from Strategy.templates import get_strategy
    from core.config import BacktestConfig

    worker = OptimizerWorker({})
    optimizer = ParameterOptimizer(
        type(get_strategy("MACDStrategy")), pd.DataFrame(), BacktestConfig(),
        should_stop=worker._should_stop,
    )
    evaluated = []
    monkeypatch.setattr(optimizer, "_evaluate_params", lambda params: evaluated.append(params))
    worker.stop()
    result = optimizer.random_search([ParameterRange("fast_period", 10, 12)], n_iterations=2)
    assert optimizer.is_stopped()
    assert not evaluated
    assert not result.best_params

def test_network_error_is_delivered():
    app = QApplication.instance() or QApplication([])
    host=Harness(); loop=QEventLoop(); errors=[]
    def fail():
        raise ValueError('simulated timeout')
    def complete(value,error):
        errors.append(error); loop.quit()
    host._run_network_task(fail,complete)
    tasks=list(host._network_tasks)
    QTimer.singleShot(3000,loop.quit); loop.exec_()
    for task in tasks:
        task.wait(1000)
    assert errors == ['simulated timeout']
    app.processEvents()


def test_completed_optimization_buttons_apply_and_save_snapshot(tmp_path, monkeypatch):
    import json
    from dataclasses import asdict

    from PyQt5.QtWidgets import QDialog, QMessageBox
    from core.config import BacktestConfig
    from Strategy.parameter_optimizer import OptimizationResult, ParameterRange

    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(TradingUI, "_load_last_session_params", lambda self: None)
    monkeypatch.setattr(TradingUI, "_save_session_params", lambda self: None)
    host = TradingUI()
    host._params_file = tmp_path / "last_session.json"
    context = {"strategy": "OrderFlowWoolStrategy", "symbol": "ETHUSDT", "interval": "15min",
               "selection_end": "2026-01-01T00:15:00+00:00", "selection_bars": 5000,
               "backtest_config": asdict(BacktestConfig())}
    trial = {"params": {"take_profit_pct": 5, "risk.take_profit_pct": 9}, "score": 1.25,
             "strategy_params": {"take_profit_pct": 5}, "risk_params": {"take_profit_pct": 9}}
    result = OptimizationResult(trial["params"], 1.25, None, [trial],
                                "grid_search", 1, 0.5, selection_context=context)
    monkeypatch.setattr(OptimizerWorker, "run", lambda self: self.result_ready.emit(result))
    monkeypatch.setattr(host, "_get_param_ranges_from_table", lambda: [ParameterRange("fast_period", 12, 13)])
    monkeypatch.setattr(QDialog, "exec_", lambda dialog: QDialog.Accepted)
    monkeypatch.setattr(QMessageBox, "information", lambda *args: None)
    errors = []
    monkeypatch.setattr(QMessageBox, "critical", lambda *args: errors.append(args[-1]))
    loop = QEventLoop()
    host.main_tabs.setCurrentIndex(1)
    try:
        assert not host.apply_params_btn.isEnabled()
        assert not host.save_params_btn.isEnabled()
        host.start_opt_btn.click()
        host._optimizer_worker.finished.connect(loop.quit)
        QTimer.singleShot(5000, loop.quit)
        loop.exec_()

        assert host._optimizer_worker is None
        assert host.apply_params_btn.isEnabled()
        assert host.save_params_btn.isEnabled()
        assert host.holdout_latest_btn.isEnabled()
        host.save_params_btn.click()
        assert not errors
        saved = json.loads(next(tmp_path.glob("optimization_*.json")).read_text(encoding="utf-8"))
        assert saved["selection_context"] == context
        assert saved["params"][0]["risk_params"]["take_profit_pct"] == 9

        host.apply_params_btn.click()
        assert host.main_tabs.currentIndex() == 0
        assert host.symbol.currentText() == "ETHUSDT"
        assert host.interval.currentText() == "15min"
        assert host._param_widgets["take_profit_pct"].value() == 5
        assert host.take_profit.value() == 9

        empty_result = OptimizationResult({}, float("-inf"), None, [], "grid_search", 1, 0.1,
                                          selection_context=context)
        host._on_optimization_finished(empty_result)
        assert not host.apply_params_btn.isEnabled()
        assert not host.save_params_btn.isEnabled()
        assert "没有有效组合可应用或保存" in host.statusBar().currentMessage()
    finally:
        host.close()
        app.processEvents()


def test_backtest_completion_keeps_all_trades_and_builds_report_in_worker(monkeypatch, tmp_path):
    import json
    from types import SimpleNamespace

    import pandas as pd
    from PyQt5.QtCore import Qt
    from PyQt5.QtWidgets import QInputDialog, QMessageBox
    from backtest.engine import BacktestEngine, BacktestResult
    from backtest.report import BacktestReport
    from Data import data_service

    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(TradingUI, "_load_last_session_params", lambda self: None)
    monkeypatch.setattr(TradingUI, "_save_session_params", lambda self: None)
    host = TradingUI()
    host._custom_strategy_dir = tmp_path
    host._param_widgets["fast_period"].setValue(11)
    host.commission_rate.setValue(0.001)
    monkeypatch.setattr(QInputDialog, "getText", lambda *args: ("回测配置", True))
    monkeypatch.setattr(QMessageBox, "information", lambda *args: None)
    errors = []
    monkeypatch.setattr(QMessageBox, "critical", lambda *args: errors.append(args[-1]))
    frame = pd.DataFrame({"low": [100.0], "high": [110.0]},
                         index=pd.date_range("2026-01-01", periods=1, tz="UTC"))
    trade = SimpleNamespace(
        entry_time=frame.index[0], exit_time=frame.index[0], entry_price=100, exit_price=110, pnl=10,
    )
    result = BacktestResult(
        strategy_name="MACDStrategy", strategy_params={"fast_period": 22},
        total_trades=100_000, completed_trades=[trade] * 100_000,
    )
    provider = SimpleNamespace(get_backtest_data=lambda *args, **kwargs: frame)
    monkeypatch.setattr(data_service, "get_data_service", lambda config: provider)
    monkeypatch.setattr(BacktestEngine, "run", lambda *args, **kwargs: result)
    report_threads = []

    def render_report(report):
        report_threads.append(threading.get_ident())
        time.sleep(0.08)
        return "<文本报告>"

    monkeypatch.setattr(BacktestReport, "format_text_report", render_report)
    loop = QEventLoop()
    timer = QTimer()
    ticks = []

    def tick():
        ticks.append(time.monotonic())
        if host._worker is None:
            loop.quit()

    host.show()
    try:
        host.run_btn.click()
        assert not host.run_btn.isEnabled()
        assert not host.save_custom_btn.isEnabled()
        timer.timeout.connect(tick)
        timer.start(10)
        QTimer.singleShot(5000, loop.quit)
        loop.exec_()
        assert host.run_btn.isEnabled()
        assert len(ticks) >= 3
        assert len(report_threads) == 1 and report_threads[0] != threading.get_ident()
        assert host.report_output.toPlainText() == "<文本报告>"
        model = host.trades_table.model()
        assert model.rowCount() == 100_000
        assert model.data(model.index(99_999, 4), Qt.DisplayRole) == "10.00"
        host._flush_ui_logs()
        assert "100000" in host.log_output.toPlainText()
        assert host.save_custom_btn.isEnabled()
        assert not host.save_params_btn.isEnabled()
        host._param_widgets["fast_period"].setValue(33)
        host.commission_rate.setValue(0.002)
        host.save_custom_btn.click()
        assert not errors
        saved = json.loads((tmp_path / "回测配置.json").read_text(encoding="utf-8"))
        assert saved["strategy_params"]["fast_period"] == 11
        assert saved["commission_rate"] == 0.001
        assert host.live_custom_strategy.findText("回测配置") >= 0
    finally:
        timer.stop()
        host.close()
        app.processEvents()


def test_close_waits_for_pending_backtest_without_blocking_qt(monkeypatch):
    from types import SimpleNamespace
    from Data import data_service

    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(TradingUI, "_load_last_session_params", lambda self: None)
    monkeypatch.setattr(TradingUI, "_save_session_params", lambda self: None)
    host = TradingUI()
    started = threading.Event()
    cancelled = threading.Event()
    ticks = []
    initial_close_result = []

    def read_data(*args, should_stop):
        started.set()
        deadline = time.monotonic() + 3
        while not should_stop() and time.monotonic() < deadline:
            time.sleep(0.01)
        if should_stop():
            cancelled.set()
        time.sleep(0.1)
        raise InterruptedError("cancelled")

    monkeypatch.setattr(data_service, "get_data_service",
                        lambda config: SimpleNamespace(get_backtest_data=read_data))
    loop = QEventLoop()
    timer = QTimer()

    def tick():
        if started.is_set() and not host._closing:
            initial_close_result.append(host.close())
        if host._closing:
            ticks.append(time.monotonic())
        if not host.isVisible():
            loop.quit()

    host.show()
    try:
        host.run_btn.click()
        timer.timeout.connect(tick)
        timer.start(10)
        QTimer.singleShot(5000, loop.quit)
        loop.exec_()
        assert initial_close_result == [False]
        assert cancelled.is_set()
        assert len(ticks) >= 3
        assert host._worker is None
        assert not host.isVisible()
    finally:
        timer.stop()
        host.close()
        app.processEvents()


def test_holdout_streams_progress_metrics_and_final_trades(monkeypatch, tmp_path):
    from dataclasses import asdict
    import gzip
    import json
    import numpy as np
    import pandas as pd
    from Data.data_service import UnifiedDataService
    from Strategy.templates import MACDStrategy, STRATEGY_REGISTRY
    from core.config import BacktestConfig
    from backtest import audit

    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(audit, "AUDIT_DIR", tmp_path)
    monkeypatch.setattr(TradingUI, "_load_last_session_params", lambda self: None)
    monkeypatch.setattr(TradingUI, "_save_session_params", lambda self: None)
    price = 100 + np.sin(np.arange(200) / 3) * 5
    frame = pd.DataFrame(
        {"open": price, "high": price + 1, "low": price - 1, "close": price, "volume": 100},
        index=pd.date_range("2026-01-01", periods=len(price), freq="min", tz="UTC"),
    )

    class SlowMACD(MACDStrategy):
        def on_bar(self, bar, context):
            time.sleep(0.004)
            return super().on_bar(bar, context)

    monkeypatch.setitem(STRATEGY_REGISTRY, "MACDStrategy", SlowMACD)

    def data_window(self, *args, should_stop, progress_callback, status_callback):
        status_callback("本地可用 200/200 根，需要联网补齐 0 根")
        progress_callback(200, 200)
        return frame

    monkeypatch.setattr(UnifiedDataService, "get_test_window", data_window)
    host = TradingUI()
    host._set_holdout_parameters(
        {"strategy": "MACDStrategy", "symbol": "ETHUSDT", "interval": "1min",
         "selection_end": frame.index[0].isoformat(), "backtest_config": asdict(BacktestConfig())},
        [{"params": {}}],
    )
    host.main_tabs.setCurrentIndex(7)
    host.show()
    loop = QEventLoop()
    timer = QTimer()
    interim = []

    def tick():
        if host._holdout_worker is None:
            loop.quit()
        elif host._holdout_snapshot is not None and host._holdout_outcome is None:
            interim.append(host.holdout_metrics["equity"].value_label.text())

    try:
        host.run_holdout_btn.click()
        assert not host.holdout_candidate_combo.isEnabled()
        timer.timeout.connect(tick)
        timer.start(10)
        QTimer.singleShot(10000, loop.quit)
        loop.exec_()
        assert host._holdout_worker is None
        assert interim and all(text != "—" for text in interim)
        assert host._holdout_outcome == "complete"
        assert "独立测试完成" in host.holdout_status.text()
        assert host.holdout_progress.value() == 200
        assert len(host._holdout_curve.get_ydata()) > 1
        assert "无持仓" in host.holdout_bar_status.text() or "多仓" in host.holdout_bar_status.text()
        assert host._holdout_trades_model.rowCount() > 0
        assert "累计手续费 0.000000" not in host.holdout_status.text()
        assert host.holdout_candidate_combo.isEnabled()

        def cancelled_window(self, *args, should_stop, progress_callback, status_callback):
            status_callback("等待历史数据请求配额，可取消…")
            deadline = time.monotonic() + 3
            while not should_stop() and time.monotonic() < deadline:
                time.sleep(.01)
            raise InterruptedError("独立测试已取消")

        monkeypatch.setattr(UnifiedDataService, "get_test_window", cancelled_window)
        host.run_holdout_btn.click()
        QTimer.singleShot(50, host.stop_holdout_btn.click)
        loop.exec_()
        assert host._holdout_worker is None
        assert host._holdout_outcome == "cancelled"
        assert host.run_holdout_btn.isEnabled()
        assert host._holdout_snapshot is None
        assert "已取消" in host.holdout_status.text()
        states = [json.loads(path.read_text(encoding="utf-8")) for path in tmp_path.glob("*.status.json")]
        holdout_states = [state for state in states if state["kind"] == "holdout"]
        assert {state["status"] for state in holdout_states} == {"completed", "cancelled"}
        completed = next(state for state in holdout_states if state["status"] == "completed")
        with gzip.open(completed["log_path"], "rt", encoding="utf-8") as stream:
            events = [json.loads(line) for line in stream]
        assert any(event["event"] == "status" and "200/200" in event["values"][0] for event in events)
        assert any(state["parent_run_id"] == completed["run_id"] for state in states if state["kind"] == "engine")
    finally:
        timer.stop()
        host.close()
        app.processEvents()


def test_saved_parameter_library_restores_complete_candidate(tmp_path, monkeypatch):
    import json
    from dataclasses import asdict
    from core.config import BacktestConfig
    from UI.saved_parameters import read_parameter_file

    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(TradingUI, "_load_last_session_params", lambda self: None)
    monkeypatch.setattr(TradingUI, "_save_session_params", lambda self: None)
    context = {
        "strategy": "OrderFlowWoolStrategy", "symbol": "ETHUSDT", "interval": "1min",
        "selection_bars": 50000, "selection_end": "2026-02-02T15:10:00+00:00",
        "backtest_config": asdict(BacktestConfig(initial_capital=123, commission_rate=.001, slippage=.002)),
    }
    document = {
        "name": "saved wool", "selection_context": context,
        "params": [{"params": {"take_profit_pct": 8, "risk.take_profit_pct": 15},
                    "risk_params": {"leverage": 15, "take_profit_pct": 15, "position_size": .2}}],
    }
    file = tmp_path / "saved_wool.json"
    file.write_text(json.dumps(document), encoding="utf-8")
    legacy = tmp_path / "custom_strategies" / "legacy.json"
    legacy.parent.mkdir()
    legacy.write_text(json.dumps({
        "name": "legacy macd", "strategy": "MACDStrategy", "symbol": "BTCUSDT", "interval": "30min",
        "strategy_params": {"fast_period": 10, "slow_period": 26}, "leverage": 3,
    }), encoding="utf-8")
    host = TradingUI()
    try:
        host._params_file = tmp_path / "last_session.json"
        host.main_tabs.setCurrentIndex(2)
        assert host.main_tabs.tabText(2) == "加载参数"
        assert len(host._params_history) == 2
        index = next(i for i, row in enumerate(host._params_history) if row["name"] == "saved wool")
        host.params_history_table.selectRow(index)
        host.load_params_btn.click()
        assert host.main_tabs.currentIndex() == 0
        assert host.symbol.currentText() == "ETHUSDT"
        assert host.interval.currentText() == "1min"
        assert host.data_limit.value() == 50000
        assert host.capital.value() == 123
        assert host.leverage.value() == 15
        assert host.position_size.value() == 20
        assert host.commission_rate.value() == .001
        assert host.slippage.value() == .002
        assert host.take_profit.value() == 15
        assert host._param_widgets["take_profit_pct"].value() == 8
        assert read_parameter_file(legacy)[0]["config"]["leverage"] == 3
    finally:
        host.close()
        app.processEvents()
