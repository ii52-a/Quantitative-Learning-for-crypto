import json
from pathlib import Path
import subprocess
import sys

import pytest

from benchmarks.legacy import benchmark, digest, snapshot
from benchmarks.market import seed_market

ROOT = Path(__file__).resolve().parents[2]
BASELINE = ROOT / "benchmarks/baselines/d88e0fe.json"


def test_reference_market_and_trades():
    expected = json.loads(BASELINE.read_text())
    assert snapshot() == expected


def test_market_refuses_existing_file(tmp_path):
    existing = tmp_path / "ETHUSDT_aggerate.db"
    existing.write_bytes(b"existing file")
    with pytest.raises(FileExistsError):
        seed_market(tmp_path, 30)
    assert existing.read_bytes() == b"existing file"


def test_benchmark_collects_each_stage():
    result = benchmark(100, 2)
    assert result["summary"]["bars"] == 100
    assert set(result["stages"]) == {
        "macd", "aggregate_1m_to_30m", "sqlite_read", "backtest_end_to_end",
    }
    for stage in result["stages"].values():
        assert len(stage["samples_ms"]) == 2
        assert stage["median_ms"] > 0


def cli(*args):
    return subprocess.run([sys.executable, "-m", "benchmarks.phase0", "probe", *args],
                          cwd=ROOT, capture_output=True, text=True, timeout=60)


def test_agent_trace_contains_only_jsonl_and_respects_parameters():
    root = cli("--origin", "user", "--study", "macd", "--hypothesis", "默认周期")
    assert root.returncode == 0, root.stderr
    parent = json.loads(root.stdout)
    assert parent["parent_trial_id"] is None and parent["origin"] == "user"
    batch = cli("--origin", "agent", "--study", "macd", "--parent", parent["trial_id"],
                "--hypothesis", "缩短周期", "--candidate", "12,26,9",
                "--candidate", "8,21,5", "--candidate", "12,26,9")
    assert batch.returncode == 0, batch.stderr
    first, second = map(json.loads, batch.stdout.splitlines())
    for record in (first, second):
        assert record["origin"] == "agent" and record["hypothesis"] == "缩短周期"
        assert record["study_id"] == "macd" and record["parent_trial_id"] == parent["trial_id"]
        assert record["status"] == "completed" and record["scenario"]["synthetic"]
        assert record["scenario_id"] == digest(record["scenario"])
    assert first["scenario_id"] == parent["scenario_id"]
    assert len({parent["trial_id"], first["trial_id"], second["trial_id"]}) == 3
    assert first["summary"] == json.loads(BASELINE.read_text())["summary"]
    assert second["scenario"]["params"] == {"fast": 8, "slow": 21, "signal": 5}
    assert first["summary"]["trades"] != second["summary"]["trades"]


def test_invalid_user_batch_does_not_start_partial_run():
    batch = cli("--origin", "user", "--hypothesis", "test", "--candidate", "12,26,9",
                "--candidate", "30,20,4")
    assert batch.returncode == 2
    assert not batch.stdout
    assert "fast < slow" in batch.stderr
