"""Compatibility tests stay separate from QuantLab's P3/P4 metric contracts."""

import json
from datetime import timedelta

import pandas as pd
import pytest

from backtest.engine import BacktestResult
from backtest.report import BacktestReport
from benchmarks.market import synthetic_bars
from core.config import BacktestConfig
from Data.data_service import DataSourceError, UnifiedDataService
from Strategy.parameter_optimizer import OptimizationResult, ParameterOptimizer, ParameterRange
from Strategy.templates import STRATEGY_REGISTRY


def test_legacy_discrete_axes_invalid_rows_and_report():
    axis = ParameterRange("fast_period", 0, 10, 3)
    assert axis.get_values() == [0, 3, 6, 9]
    assert ParameterRange("x", 0, 0).get_values() == [0]
    assert ParameterRange("x", 0, 0, values=[0, 2, 19]).nearest(16) == 19
    with pytest.raises(ValueError):
        ParameterRange("x", 0, 1, 0).get_values()
    optimizer = ParameterOptimizer(
        next(iter(STRATEGY_REGISTRY.values())), pd.DataFrame(), BacktestConfig()
    )
    bad = optimizer._evaluate_params({"fast_period": 20, "slow_period": 10})
    assert bad["score"] == float("-inf")
    optimizer._results = [bad] + [
        {"params": {"a": i, "b": 1}, "score": float(i)} for i in range(10)
    ]
    importance = optimizer._calculate_parameter_importance()
    assert importance == pytest.approx({"a": 1, "b": 0})
    result = OptimizationResult(
        {"a": 9}, 9, None, optimizer._results, "grid", 11, 0.1, parameter_importance=importance
    )
    report = result.to_dict()
    assert len(report["top_results"]) == 10 and report["top_results"][0]["score"] == 9
    json.dumps(report, allow_nan=False)
    for _ in range(20):
        candidate = optimizer._mutate({"fast_period": 6}, [axis])
        assert candidate["fast_period"] in axis.get_values()


def test_legacy_text_report_uses_saved_cost_metrics():
    result = BacktestResult(
        initial_capital=1000,
        final_capital=975,
        total_return=-25,
        total_return_pct=-2.5,
        equity_curve=pd.Series([1000.0, 975.0], index=pd.date_range("2025-01-01", periods=2)),
    )
    report = BacktestReport(result, "test", "ETHUSDT", "5min")
    assert report.get_summary()["performance"]["total_return"] == -2.5
    text = report.format_text_report()
    assert "ETHUSDT" in text and "975.00" in text and "-2.50%" in text


def test_sqlite_selection_pins_table_and_forbids_remote_fill(tmp_path, monkeypatch):
    monkeypatch.setenv("QUANTLAB_LEGACY_DATA", str(tmp_path))
    svc = UnifiedDataService()
    bars = synthetic_bars(100, minutes=1)
    svc.save_to_database(bars, "ETHUSDT", "1min")
    start, end = bars.index[40], bars.index[70]
    selected = svc.get_klines("ETHUSDT", "1min", 40, end_time=start)
    source = selected.attrs["selection_source"]
    monkeypatch.setattr(svc, "_remote", lambda *args: pytest.fail("unexpected fallback"))
    window = svc.get_test_window("ETHUSDT", "1min", start, end, selection_source=source)
    assert len(window) == 30 and window.attrs["selection_source"] == source
    with pytest.raises(DataSourceError, match="不一致"):
        svc.get_test_window("ETHUSDT", "5min", start, end, selection_source=source)
    with pytest.raises(DataSourceError, match="未覆盖"):
        svc.get_test_window(
            "ETHUSDT", "1min", start, end + timedelta(hours=3), selection_source=source
        )


def test_snapshot_selection_pins_version_even_if_head_changes(tmp_path, monkeypatch):
    import polars as pl

    from quantlab.data import service
    from quantlab.data.catalog import Snapshot, ingest

    monkeypatch.setenv("QUANTLAB_WORKSPACE", str(tmp_path))
    monkeypatch.setenv("QUANTLAB_LEGACY_DATA", str(tmp_path / "db"))
    bars = synthetic_bars(100, minutes=1)
    frame = pl.DataFrame(
        {k: bars[k].to_list() for k in ["open", "high", "low", "close", "volume"]}
    ).with_columns(open_time=pl.Series(bars.index.as_unit("ms").asi8))
    ingest(tmp_path, "local", "ETHUSDT", "sample", frame, synthetic=True)
    snap = Snapshot(tmp_path, "local")
    monkeypatch.setattr(service, "resolve", lambda *a, **kw: snap)
    svc = UnifiedDataService()
    start, end = bars.index[40], bars.index[70]
    selected = svc.get_klines("ETHUSDT", "1min", 40, end_time=start)
    source = selected.attrs["selection_source"]
    svc.save_to_database(bars.assign(close=bars.close * 2), "ETHUSDT", "1min")
    (snap.path / "HEAD").write_text("0" * 64)
    window = svc.get_test_window("ETHUSDT", "1min", start, end, selection_source=source)
    assert len(window) == 30 and window.close.iloc[0] == bars.close.iloc[40]
    with pytest.raises(FileNotFoundError):
        svc.get_test_window(
            "ETHUSDT", "1min", start, end, selection_source={**source, "version": "0" * 64}
        )
