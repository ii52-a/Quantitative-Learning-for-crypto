"""Provide explicit local closed bars to legacy Web tests and their spawned workers."""

import pytest


@pytest.fixture(autouse=True)
def isolated_web_data(tmp_path, monkeypatch):
    from benchmarks.market import synthetic_bars
    from Data.data_service import UnifiedDataService

    monkeypatch.setenv("QUANTLAB_LEGACY_DATA", str(tmp_path / "legacy"))
    monkeypatch.setenv("QUANTLAB_WORKSPACE", str(tmp_path / "workspace"))
    UnifiedDataService().save_to_database(synthetic_bars(1600, minutes=1), "ETHUSDT", "1min")
