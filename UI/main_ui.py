"""Qt compatibility workbench for legacy presets. All calculations run off the GUI thread."""

import json
from dataclasses import asdict, replace
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
from PyQt5.QtCore import QAbstractTableModel, Qt, QThread, QTimer, pyqtSignal
from PyQt5.QtGui import QPainter
from PyQt5.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QInputDialog,
    QLabel,
    QMainWindow,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QTableView,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QWidget,
)

from backtest.audit import AuditRun
from backtest.engine import BacktestEngine
from backtest.report import BacktestReport
from core.config import BacktestConfig
from Data import data_service
from Strategy.parameter_optimizer import (
    ParameterOptimizer,
    get_all_optimizable_params,
    split_optimization_params,
)
from Strategy.templates import STRATEGY_REGISTRY

from .saved_parameters import read_parameter_file


class Action(QThread):
    result_ready = pyqtSignal(object)
    error = pyqtSignal(str)
    snapshot = pyqtSignal(object)

    def __init__(self, fn):
        super().__init__()
        self.fn = fn
        self._stopped = False

    def stop(self):
        self._stopped = True

    def _should_stop(self):
        return self._stopped

    def run(self):
        try:
            self.result_ready.emit(self.fn(self))
        except Exception as exc:
            self.error.emit(str(exc))


class OptimizerWorker(Action):
    def __init__(self, settings):
        self.settings = settings
        super().__init__(self.optimize)

    def optimize(self, worker):
        config, cls, ranges = self.settings
        svc = data_service.get_data_service(None)
        try:
            frame = svc.get_klines(
                config.symbol, config.interval, config.data_limit, should_stop=self._should_stop
            )
            optimizer = ParameterOptimizer(cls, frame, config, should_stop=self._should_stop)
            result = optimizer.random_search(ranges, n_iterations=20)
            result.selection_context = dict(
                strategy=cls.name,
                symbol=config.symbol,
                interval=config.interval,
                selection_bars=len(frame),
                selection_source=frame.attrs.get("selection_source"),
                selection_end=(
                    frame.index[-1] + data_service.kline_duration(config.interval)
                ).isoformat(),
                backtest_config=asdict(config),
            )
            return result
        finally:
            svc._close_client()


class Trades(QAbstractTableModel):
    columns = ("entry_time", "exit_time", "entry_price", "exit_price", "pnl")

    def __init__(self, rows):
        super().__init__()
        self.rows = rows

    def rowCount(self, parent=None):
        return len(self.rows)

    def columnCount(self, parent=None):
        return len(self.columns)

    def headerData(self, section, orientation, role):
        if role == Qt.DisplayRole:
            return self.columns[section] if orientation == Qt.Horizontal else section + 1

    def data(self, index, role):
        if index.isValid() and role == Qt.DisplayRole:
            value = getattr(self.rows[index.row()], self.columns[index.column()])
            return f"{value:.2f}" if index.column() >= 2 else str(value)


class Curve(QWidget):
    values = ()

    def get_ydata(self):
        return self.values

    def paintEvent(self, event):
        if len(self.values) < 2:
            return
        painter = QPainter(self)
        low = min(self.values)
        scale = (self.height() - 2) / (max(self.values) - low or 1)
        last = None
        for i, v in enumerate(self.values):
            xy = (
                int(i * (self.width() - 1) / (len(self.values) - 1)),
                self.height() - 1 - int((v - low) * scale),
            )
            if last is not None:
                painter.drawLine(*last, *xy)
            last = xy


class TradingUI(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("历史策略兼容工作台")
        self.resize(820, 800)
        self._worker = self._holdout_worker = self._optimizer_worker = None
        self._closing = False
        self._params_file = Path("saved_params/last_session.json")
        self._custom_strategy_dir = self._params_file.parent / "custom_strategies"
        self.main_tabs = QTabWidget()
        self.setCentralWidget(self.main_tabs)

        def tab(title):
            page = QWidget()
            self.main_tabs.addTab(page, title)
            return QFormLayout(page)

        form = tab("回测")
        opt = tab("参数探索")
        library = tab("加载参数")
        report = tab("报告")
        trades = tab("成交")
        presets = tab("已存策略")
        logs = tab("日志")
        holdout = tab("独立测试")

        def choice(name, items):
            box = QComboBox()
            box.addItems(items)
            form.addRow(name, box)
            return box

        self.symbol = choice("合约", ["ETHUSDT", "BTCUSDT"])
        self.interval = choice("周期", list(data_service.INTERVAL_MAP))
        self.strategy = choice("策略", list(STRATEGY_REGISTRY))

        def number(name, value):
            box = QDoubleSpinBox()
            box.setDecimals(6)
            box.setRange(-1e9, 1e9)
            box.setValue(value)
            form.addRow(name, box)
            return box

        self.data_limit = number("行情根数", 1000)
        self.capital = number("本金", 10000)
        self.leverage = number("杠杆", 5)
        self.position_size = number("仓位 %", 10)
        self.commission_rate = number("手续费率", 0.0004)
        self.slippage = number("滑点", 0.0001)
        self.take_profit = number("全局止盈 %", 0)
        self.stop_loss = number("全局止损 %", 0)
        self._param_widgets = {}
        self._params = {}

        def change_strategy(name):
            for widget in self._param_widgets.values():
                form.removeRow(widget)
            self._params = STRATEGY_REGISTRY[name]().get_parameters()
            self._param_widgets = {
                key: number(key, val)
                for key, val in self._params.items()
                if isinstance(val, (int, float))
            }

        self.strategy.currentTextChanged.connect(change_strategy)
        change_strategy(self.strategy.currentText())

        def button(layout, text, slot, active=True):
            btn = QPushButton(text)
            btn.setEnabled(active)
            btn.clicked.connect(slot)
            layout.addRow(btn)
            return btn

        self.run_btn = button(form, "运行回测", self.run_backtest)
        self.save_custom_btn = button(form, "保存本次配置", self.save_custom, False)
        self.start_opt_btn = button(opt, "随机探索", self.optimize)
        self.apply_params_btn = button(opt, "应用候选", lambda: self.apply(self.rows[0]), False)
        self.save_params_btn = button(opt, "保存候选", self.save_results, False)
        self.holdout_latest_btn = button(
            opt, "独立测试", lambda: self.main_tabs.setCurrentIndex(7), False
        )
        self.live_custom_strategy = QComboBox()
        presets.addRow(self.live_custom_strategy)
        self.trades_table = QTableView()
        trades.addRow(self.trades_table)
        self.report_output = QPlainTextEdit()
        self.log_output = QPlainTextEdit()
        logs.addRow(self.log_output)
        report.addRow(self.report_output)
        self.params_history_table = QTableWidget(0, 1)
        library.addRow(self.params_history_table)
        self.load_params_btn = button(library, "加载", self.load)
        self.holdout_candidate_combo = QComboBox()
        self.holdout_status = QLabel()
        self.holdout_bar_status = QLabel()
        self.holdout_progress = QProgressBar()
        self._holdout_curve = Curve()
        self._holdout_curve.setMinimumHeight(100)
        equity = QLabel("—")
        self.holdout_metrics = {"equity": SimpleNamespace(value_label=equity)}
        for widget in (
            self.holdout_candidate_combo,
            self.holdout_progress,
            self.holdout_status,
            self.holdout_bar_status,
            equity,
            self._holdout_curve,
        ):
            holdout.addRow(widget)
        self.run_holdout_btn = button(holdout, "开始独立测试", self.holdout, False)
        self.stop_holdout_btn = button(
            holdout, "取消", lambda: self._holdout_worker and self._holdout_worker.stop()
        )
        self.holdout_table = QTableView()
        holdout.addRow(self.holdout_table)
        self.main_tabs.currentChanged.connect(self.refresh)
        self._load_last_session_params()

    def _run_network_task(self, action, callback):
        if not hasattr(self, "_network_tasks"):
            self._network_tasks = set()
        task = Action(lambda worker: action())
        self._network_tasks.add(task)
        task.result_ready.connect(lambda value: callback(value, None))
        task.error.connect(lambda error: callback(None, error))
        task.finished.connect(lambda: self._network_tasks.discard(task))
        task.start()

    def _shutdown_thread(self, worker, name):
        if worker:
            worker.stop()

    def closeEvent(self, event):
        self._closing = True
        active = [
            t
            for t in [
                self._worker,
                self._optimizer_worker,
                self._holdout_worker,
                *getattr(self, "_network_tasks", ()),
            ]
            if t
        ]
        if active:
            event.ignore()
            for t in active:
                t.stop()
            QTimer.singleShot(40, self.close)
        else:
            self._save_session_params()
            event.accept()

    def settings(self):
        config = BacktestConfig(
            symbol=self.symbol.currentText(),
            interval=self.interval.currentText(),
            data_limit=int(self.data_limit.value()),
            initial_capital=self.capital.value(),
            leverage=int(self.leverage.value()),
            position_size=self.position_size.value() / 100,
            commission_rate=self.commission_rate.value(),
            slippage=self.slippage.value(),
            stop_loss_pct=self.stop_loss.value(),
            take_profit_pct=self.take_profit.value(),
        )
        params = {**self._params, **{key: box.value() for key, box in self._param_widgets.items()}}
        return config, STRATEGY_REGISTRY[self.strategy.currentText()], params

    def launch(self, key, worker, button, done):
        setattr(self, key, worker)
        button.setEnabled(False)
        worker.result_ready.connect(done)
        worker.error.connect(lambda error: self.statusBar().showMessage(error))

        def finish():
            setattr(self, key, None)
            button.setEnabled(True)

        worker.finished.connect(finish)
        worker.start()

    def run_backtest(self):
        config, cls, params = self.settings()
        self.save_custom_btn.setEnabled(False)

        def run(worker):
            service = data_service.get_data_service(None)
            try:
                frame = service.get_backtest_data(
                    config.symbol,
                    config.interval,
                    config.data_limit,
                    should_stop=worker._should_stop,
                )
                result = BacktestEngine(cls(params), config).run(
                    frame, should_stop=worker._should_stop
                )
                return result, BacktestReport(
                    result, cls.name, config.symbol, config.interval
                ).format_text_report()
            finally:
                if hasattr(service, "_close_client"):
                    service._close_client()

        def complete(pair):
            result, text = pair
            self.report_output.setPlainText(text)
            self._model = Trades(result.completed_trades)
            self.trades_table.setModel(self._model)
            self._record = {**asdict(config), "strategy": cls.name, "strategy_params": params}
            self.log_output.appendPlainText(f"交易次数 {result.total_trades}")
            self.save_custom_btn.setEnabled(True)

        self.launch("_worker", Action(run), self.run_btn, complete)

    def _flush_ui_logs(self):
        self.log_output.ensureCursorVisible()

    def save_custom(self):
        name, ok = QInputDialog.getText(self, "保存", "名称")
        if ok and name and Path(name).name == name:
            path = self._custom_strategy_dir / (name + ".json")
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_text(json.dumps(self._record), encoding="utf-8")
            self.live_custom_strategy.addItem(name)

    def _get_param_ranges_from_table(self):
        return get_all_optimizable_params(self.settings()[1]())["strategy"]

    def optimize(self):
        config, cls, _ = self.settings()
        worker = OptimizerWorker((config, cls, self._get_param_ranges_from_table()))
        self.launch("_optimizer_worker", worker, self.start_opt_btn, self._on_optimization_finished)

    def _on_optimization_finished(self, result):
        self.context = result.selection_context
        self.rows = result.to_dict()["top_results"]
        for button in (self.apply_params_btn, self.save_params_btn, self.holdout_latest_btn):
            button.setEnabled(bool(self.rows))
        if not self.rows:
            self.statusBar().showMessage("没有有效组合可应用或保存")
            return
        self._set_holdout_parameters(self.context, self.rows)

    def save_results(self):
        path = self._params_file.with_name(
            datetime.now().strftime("optimization_%Y%m%d_%H%M%S_%f.json")
        )
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_text(
            json.dumps(dict(selection_context=self.context, params=self.rows)), encoding="utf-8"
        )

    def apply(self, row):
        context = row.get("context") or self.context
        self.apply_settings(
            context["strategy"],
            row.get("strategy_params") or row.get("params", {}),
            {
                **context["backtest_config"],
                "symbol": context["symbol"],
                "interval": context["interval"],
                "data_limit": context.get("selection_bars", 1000),
                **row.get("risk_params", {}),
            },
        )

    def apply_settings(self, name, params, config):
        self.strategy.setCurrentText(name)
        self.symbol.setCurrentText(config["symbol"])
        self.interval.setCurrentText(config["interval"])
        for widget, key in (
            (self.leverage, "leverage"),
            (self.capital, "initial_capital"),
            (self.data_limit, "data_limit"),
            (self.commission_rate, "commission_rate"),
            (self.slippage, "slippage"),
            (self.take_profit, "take_profit_pct"),
            (self.stop_loss, "stop_loss_pct"),
        ):
            widget.setValue(config[key])
        self.position_size.setValue(config["position_size"] * 100)
        self._params = STRATEGY_REGISTRY[name](params).get_parameters()
        for key, widget in self._param_widgets.items():
            widget.setValue(self._params[key])
        self.main_tabs.setCurrentIndex(0)

    def refresh(self, index):
        if index != 2:
            return
        self._params_history = []
        for path in self._params_file.parent.rglob("*.json"):
            if path == self._params_file:
                continue
            try:
                self._params_history.extend(read_parameter_file(path))
            except (KeyError, ValueError) as exc:
                self.log_output.appendPlainText(str(exc))
        self.params_history_table.setRowCount(len(self._params_history))
        for i, row in enumerate(self._params_history):
            self.params_history_table.setItem(i, 0, QTableWidgetItem(row["name"]))

    def load(self):
        i = self.params_history_table.currentRow()
        if i >= 0:
            row = self._params_history[i]
            self.apply_settings(row["strategy"], row["params"], row["config"])

    def _load_last_session_params(self):
        path = self._params_file.with_name("desktop-session.json")
        if path.exists():
            self.apply_settings(**json.loads(path.read_text(encoding="utf-8")))

    def _save_session_params(self):
        config, cls, params = self.settings()
        self._params_file.parent.mkdir(parents=True, exist_ok=True)
        self._params_file.with_name("desktop-session.json").write_text(
            json.dumps(dict(name=cls.name, config=asdict(config), params=params)), encoding="utf-8"
        )

    def _set_holdout_parameters(self, context, candidates):
        self.context = context
        self.rows = candidates
        self.holdout_candidate_combo.clear()
        self.holdout_candidate_combo.addItems([str(row["params"]) for row in candidates])
        self.run_holdout_btn.setEnabled(bool(candidates))

    def holdout(self):
        context = self.context
        row = self.rows[self.holdout_candidate_combo.currentIndex()]
        self._holdout_snapshot = self._holdout_outcome = None
        self.holdout_candidate_combo.setEnabled(False)

        def run(worker):
            with AuditRun("holdout", context) as audit:
                svc = data_service.UnifiedDataService()
                try:
                    cls = STRATEGY_REGISTRY[context["strategy"]]
                    params, risk = split_optimization_params(row["params"], cls)
                    config = replace(
                        BacktestConfig(**context["backtest_config"]), **row.get("risk_params", risk)
                    )
                    data = svc.get_test_window(
                        context["symbol"],
                        context["interval"],
                        pd.Timestamp(context["selection_end"]),
                        pd.Timestamp.now(tz="UTC"),
                        **(
                            {"selection_source": context["selection_source"]}
                            if context.get("selection_source")
                            else {}
                        ),
                        should_stop=worker._should_stop,
                        status_callback=lambda text: audit.event("status", values=[text]),
                        progress_callback=lambda n, total: audit.event(
                            "progress", current=n, total=total
                        ),
                    )
                    return BacktestEngine(cls(row.get("strategy_params") or params), config).run(
                        data,
                        should_stop=worker._should_stop,
                        progress_callback=worker.snapshot.emit,
                    )
                finally:
                    svc._close_client()

        worker = Action(run)

        def update(state):
            self._holdout_snapshot = state
            self.holdout_progress.setMaximum(state["total"])
            self.holdout_progress.setValue(state["current"])
            self.holdout_metrics["equity"].value_label.setText(f"{state['equity']:.2f}")
            self._holdout_curve.values = [p[1] for p in state["curve"]]
            self._holdout_curve.update()
            self.holdout_bar_status.setText(
                {"EMPTY": "无持仓", "LONG": "多仓", "SHORT": "空仓"}[state["position"]]
            )

        def error(text):
            self._holdout_outcome = "cancelled" if worker._stopped else "failed"
            self.holdout_status.setText("已取消" if worker._stopped else text)

        def done(result):
            self._holdout_outcome = "complete"
            self.holdout_status.setText(
                f"独立测试完成，累计手续费 {sum(t.commission for t in result.trades):.6f}"
            )
            self._holdout_trades_model = Trades(result.completed_trades)
            self.holdout_table.setModel(self._holdout_trades_model)

        worker.snapshot.connect(update)
        worker.error.connect(error)
        worker.finished.connect(lambda: self.holdout_candidate_combo.setEnabled(True))
        self.launch("_holdout_worker", worker, self.run_holdout_btn, done)
