import gzip
import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from backtest import audit
from backtest.engine import BacktestEngine
from core.config import BacktestConfig
from Strategy.base import BaseStrategy, Signal, StrategyResult
from core.constants import SignalType


class RoundTrip(BaseStrategy):
    name = "AuditRoundTrip"

    def initialize(self, context):
        self.count = 0

    def on_bar(self, bar, context):
        self.count += 1
        kind = SignalType.OPEN_LONG if self.count == 1 else SignalType.CLOSE_LONG
        return StrategyResult(signal=Signal(kind, bar.close, reason="audit test"))


def records(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


@pytest.mark.parametrize("stop_after_open", [False, True])
def test_engine_log_records_fills_fees_and_terminal_state(tmp_path, monkeypatch, stop_after_open):
    monkeypatch.setattr(audit, "AUDIT_DIR", tmp_path)
    data = pd.DataFrame(
        {name: [100, 110] for name in ("open", "high", "low", "close")},
        index=pd.date_range("2026-01-01", periods=2, tz="UTC"),
    )
    strategy = RoundTrip()
    engine = BacktestEngine(strategy, BacktestConfig(commission_rate=.001, slippage=0))
    if stop_after_open:
        with pytest.raises(InterruptedError):
            engine.run(data, should_stop=lambda: getattr(strategy, "count", 0) >= 1)
    else:
        result = engine.run(data)
    status = json.loads(next(tmp_path.glob("*.status.json")).read_text(encoding="utf-8"))
    log = records(Path(status["log_path"]))
    assert log[0]["metadata"]["config"]["commission_rate"] == .001
    assert status["status"] == ("cancelled" if stop_after_open else "completed")
    assert log[-1]["event"] == "finished"
    fills = [row["fill"] for row in log if row["event"] == "fill"]
    assert len(fills) == (1 if stop_after_open else 2)
    assert all(fill["commission"] == pytest.approx(fill["quantity"] * fill["price"] * .001) for fill in fills)
    if not stop_after_open:
        summary = next(row for row in log if row["event"] == "result")
        assert summary["result"]["final_capital"] == result.final_capital
        assert summary["total_commission"] == pytest.approx(sum(fill["commission"] for fill in fills))


def test_failed_validation_is_logged(tmp_path, monkeypatch):
    monkeypatch.setattr(audit, "AUDIT_DIR", tmp_path)
    with pytest.raises(ValueError):
        BacktestEngine(RoundTrip(), BacktestConfig(initial_capital=-1)).run(pd.DataFrame())
    state = json.loads(next(tmp_path.glob("*.status.json")).read_text(encoding="utf-8"))
    assert state["status"] == "failed"
    assert any(row["event"] == "exception" and row["traceback"] for row in records(Path(state["log_path"])))


def test_abrupt_exit_recovery_preserves_live_runs(tmp_path, monkeypatch):
    monkeypatch.setattr(audit, "AUDIT_DIR", tmp_path)
    with audit.AuditRun("active", {}) as active:
        assert audit.recover_interrupted_runs() == []
        assert json.loads(active.status_path.read_text(encoding="utf-8"))["status"] == "running"

    script = (
        "import os, sys; from pathlib import Path; from backtest import audit; "
        "audit.AUDIT_DIR=Path(sys.argv[1]); "
        "run=audit.AuditRun('forced_exit', {'test': True}); os._exit(7)"
    )
    process = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path)],
        cwd=Path(__file__).resolve().parents[1], capture_output=True, timeout=20,
    )
    assert process.returncode == 7, process.stderr.decode(errors="replace")
    recovered = audit.recover_interrupted_runs()
    assert len(recovered) == 1
    state = json.loads(Path(recovered[0]).read_text(encoding="utf-8"))
    assert state["status"] == "interrupted"
    assert records(Path(state["log_path"]))[0]["event"] == "started"
    assert audit.recover_interrupted_runs() == []
