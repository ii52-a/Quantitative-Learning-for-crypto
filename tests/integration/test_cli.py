import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from quantlab.domain.experiments import Trial

ROOT = Path(__file__).resolve().parents[2]


def invoke(tmp_path, *arguments, code=0):
    proc = subprocess.run(
        [sys.executable, "-m", "quantlab", *arguments],
        cwd=ROOT,
        env={**os.environ, "QUANTLAB_WORKSPACE": str(tmp_path)},
        text=True,
        capture_output=True,
        timeout=60,
    )
    assert proc.returncode == code, (proc.stdout, proc.stderr)
    if code:
        assert not proc.stdout
        return json.loads(proc.stderr)["error"]
    if "--jsonl" in arguments:
        return [json.loads(line) for line in proc.stdout.splitlines()]
    return json.loads(proc.stdout)


def test_discovery_and_config(tmp_path):
    assert invoke(tmp_path, "doctor", "--json")["status"] == "ok"
    caps = invoke(tmp_path, "capabilities", "--json")
    assert not caps["synthetic_only"] and "experiment run" in caps["commands"]
    assert "data query" in caps["commands"]
    assert "candidates" in invoke(tmp_path, "schema", "experiment")["properties"]
    assert invoke(tmp_path, "schema", "trial") == Trial.model_json_schema()
    data = invoke(tmp_path, "config", "validate", "configs/default.yaml")
    assert data["origin"] == "user" and len(data["candidates"]) == 3
    assert not list(tmp_path.iterdir())


def test_user_agent_lineage_and_baseline(tmp_path):
    (root,) = invoke(
        tmp_path,
        "experiment",
        "run",
        "--config",
        "configs/default.yaml",
        "--candidate",
        "12,26,9",
        "--json",
    )
    baseline = json.loads((ROOT / "benchmarks/baselines/isolated-macd.json").read_text())
    assert root["summary"] == baseline["summary"]
    assert root["origin"] == "user" and root["parent_trial_id"] is None
    children = invoke(
        tmp_path,
        "experiment",
        "run",
        "--study",
        root["study_id"],
        "--parent",
        root["trial_id"],
        "--origin",
        "agent",
        "--hypothesis",
        "调整快线",
        "--candidate",
        "8,26,9",
        "--candidate",
        "8,26,9",
        "--candidate",
        "12,26,9",
        "--jsonl",
    )
    assert len(children) == 2
    assert children[1]["scenario_id"] == root["scenario_id"]
    assert children[0]["summary"]["trades"] != root["summary"]["trades"]
    for child in children:
        record = Trial.model_validate(child)
        assert record.parent_trial_id == root["trial_id"]
        assert record.status == "completed" and record.origin == "agent"
    assert invoke(tmp_path, "experiment", "inspect", root["trial_id"]) == root
    assert invoke(
        tmp_path, "experiment", "list", "--study", root["study_id"], "--limit", "1", "--offset", "1"
    ) == [children[0]]
    error = invoke(
        tmp_path,
        "experiment",
        "run",
        "--config",
        "configs/default.yaml",
        "--study",
        "other",
        "--parent",
        root["trial_id"],
        code=2,
    )
    assert error["code"] == "invalid_config"
    assert invoke(tmp_path, "experiment", "list", "--study", "other") == []
    events = [
        json.loads(line) for line in (tmp_path / "logs/quantlab.jsonl").read_text().splitlines()
    ]
    completed = {item["trial_id"] for item in events if item["event"] == "trial.completed"}
    assert completed == {item["trial_id"] for item in [root, *children]}


@pytest.mark.parametrize(
    "args,code,error",
    [
        (
            [
                "experiment",
                "run",
                "--config",
                "configs/default.yaml",
                "--candidate",
                "10,30,9",
                "--candidate",
                "40,30,9",
            ],
            2,
            "invalid_config",
        ),
        (["experiment", "inspect", "missing"], 3, "not_found"),
        (["experiment", "run", "--bars", "NaN"], 2, "arguments"),
    ],
)
def test_structured_errors(tmp_path, args, code, error):
    assert invoke(tmp_path, *args, code=code)["code"] == error
    if code == 2:
        assert not list(tmp_path.iterdir())


def test_data_to_trial_and_version_replay(tmp_path):
    market = invoke(tmp_path, "data", "sample", "--bars", "2100", "--json")
    assert market["synthetic"] and market["intervals"]["5m"]["rows"] == 420
    selected = invoke(
        tmp_path,
        "data",
        "query",
        "--dataset",
        "demo",
        "--interval",
        "5m",
        "--align",
        "1h",
        "--from",
        "2025-01-01T00:55Z",
        "--limit",
        "2",
    )
    a, b = selected["rows"]
    assert a["1h_new"] and not b["1h_new"] and b["1h_close"] == a["1h_close"]
    args = [
        "experiment",
        "run",
        "--study",
        "demo",
        "--origin",
        "agent",
        "--hypothesis",
        "sample",
        "--bars",
        "100",
        "--dataset",
        "demo",
        "--interval",
        "5m",
        "--json",
    ]
    (trial,) = invoke(tmp_path, *args)
    spec = trial["scenario"]
    assert spec["dataset_version"] == market["version"] and spec["synthetic"]
    assert spec["start"] == market["intervals"]["5m"]["first"] + 320 * 300_000
    new = invoke(tmp_path, "data", "sample", "--bars", "2700")
    assert new["version"] != market["version"]
    (replay,) = invoke(tmp_path, *args, "--dataset-version", market["version"])
    assert replay["summary"] == trial["summary"] and replay["scenario_id"] == trial["scenario_id"]
    assert invoke(tmp_path, "experiment", "inspect", trial["trial_id"]) == trial


def test_csv_incremental_reimport_and_validate_exit_code(tmp_path):
    path = tmp_path / "bars.csv"
    header = "timestamp,open,high,low,close,volume\n"
    path.write_text(header + "0,10,11,9,10,20\n120000,11,13,9,10,7\n")
    args = ["data", "import", str(path), "--symbol", "BTCUSDT", "--dataset", "local", "--synthetic"]
    assert invoke(tmp_path, *args)["intervals"]["1m"]["rows"] == 2
    result = subprocess.run(
        [sys.executable, "-m", "quantlab", "data", "validate", "--dataset", "local"],
        cwd=ROOT,
        env={**os.environ, "QUANTLAB_WORKSPACE": str(tmp_path)},
        text=True,
        capture_output=True,
        timeout=60,
    )
    assert result.returncode == 4
    assert json.loads(result.stdout)["gaps"] == [{"from_ms": 60000, "to_ms": 120000}]
    path.write_text(header + "60000,10,12,9,11,13\n")
    invoke(tmp_path, *args)
    assert invoke(tmp_path, "data", "validate", "--dataset", "local")["valid"]
    result = invoke(tmp_path, "data", "aggregate", "--dataset", "local", "--interval", "3m")
    assert result["intervals"]["3m"]["rows"] == 1
    record = invoke(tmp_path, "data", "query", "--dataset", "local", "--interval", "3m")["rows"][0]
    assert record["volume"] == 40 and record["number_of_trades"] is None


def test_multiframe_replay_and_mode(tmp_path):
    dataset = invoke(tmp_path, "data", "sample")
    args = ["experiment", "run", "--config", "configs/multiframe.yaml", "--jsonl"]
    first, second = invoke(tmp_path, *args)
    assert first["scenario"]["confirm"] == ["5m", "15m"]
    assert first["scenario"]["execution"] == "isolated_minute_v2"
    assert first["summary"]["max_drawdown_pct"] >= 0
    assert first["scenario_id"] != second["scenario_id"]
    assert invoke(tmp_path, "experiment", "inspect", first["trial_id"]) == first
    replay = invoke(
        tmp_path, *args, "--dataset-version", dataset["version"], "--candidate", "12,26,9"
    )[0]
    assert replay["scenario_id"] == first["scenario_id"]
    assert replay["summary"] == first["summary"]
    other = invoke(tmp_path, *args, "--mode", "any", "--confirm", "5m", "--candidate", "12,26,9")[0]
    assert other["scenario_id"] != first["scenario_id"]
    assert other["scenario"]["confirm"] == ["5m"]


def test_agent_search_lifecycle(tmp_path):
    assert "search plan" in invoke(tmp_path, "capabilities")["commands"]
    assert "entry" in invoke(tmp_path, "schema", "strategy")["properties"]
    plan = invoke(
        tmp_path,
        "search",
        "plan",
        "--study",
        "agent-test",
        "--confirm",
        "5m",
        "--indicator",
        "ema",
        "--indicator",
        "macd",
        "--periods",
        "6:12:3",
        "--budget",
        "5",
    )
    plan["min_trades"] = 0
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(plan))
    info = invoke(tmp_path, "search", "validate", str(path))
    assert info["unique"] == 36 and info["higher"] == ["5m"]
    assert invoke(tmp_path, "search", "validate", "configs/search.yaml")["unique"] == 12
    invoke(tmp_path, "data", "sample")
    cmd = ("search", "run", "--config", str(path))
    first = invoke(tmp_path, *cmd, "--budget", "2", "--jsonl")
    rest = invoke(
        tmp_path,
        "search",
        "run",
        "--study",
        "agent-test",
        "--budget",
        "5",
        "--workers",
        "2",
        "--jsonl",
    )
    assert invoke(tmp_path, "search", "list")[0]["completed"] == 5
    assert len(first) == 2 and len(rest) == 3
    assert len({r["candidate"] for r in first + rest}) == 5
    assert all(r["market"] == first[0]["market"] and "test" not in r for r in first + rest)
    assert invoke(tmp_path, *cmd, "--jsonl") == []
    study = ("--study", "agent-test")
    rank = invoke(tmp_path, "search", "rank", *study)
    assert rank["completed"] == 5 and rank["plan"]["budget"] == 5
    leader = rank["ranking"][0]
    inspected = invoke(tmp_path, "search", "inspect", *study, "--trial-id", leader["trial_id"])
    assert inspected["strategy"]["exit"] == leader["params"]["sell"]
    final = invoke(tmp_path, "search", "finalize", *study)
    assert final["trial_id"] == leader["trial_id"] and final["test"]["bars"] == 500
    assert invoke(tmp_path, *cmd, code=2)["code"] == "invalid_config"


def test_mapping_and_adaptive_preview(tmp_path):
    data = invoke(tmp_path, "data", "sample")
    caps = invoke(tmp_path, "capabilities")
    assert set(caps["evaluation_mapping"]["commands"]) <= set(caps["commands"])
    assert caps["adaptive_search"]["method"] == "tpe"
    plan = invoke(
        tmp_path,
        "search",
        "plan",
        "--study",
        "preview",
        "--indicator",
        "macd",
        "--budget",
        "6",
        "--method",
        "tpe",
        "--dataset-version",
        data["version"],
        "--from",
        "2025-01-02",
        "--leverage",
        "2",
        "--slippage-bps",
        "4",
    )
    plan["min_trades"] = 0
    path = tmp_path / "preview.json"
    path.write_text(json.dumps(plan))
    config = ("--config", str(path))
    study = ("--study", "preview")
    info = invoke(tmp_path, "search", "coverage", *config, "--limit", "2")
    assert info["mapped"] == 0 and info["uncovered"] == 9
    first = invoke(tmp_path, "search", "next", *config)["proposal"]
    assert not (tmp_path / "search").exists()
    assert not (tmp_path / "mapping.sqlite3").exists()
    rows = invoke(tmp_path, "search", "run", *config, "--jsonl")
    assert rows[0]["evaluation_id"] == first["evaluation_id"]
    preview = invoke(tmp_path, "search", "next", *study)
    assert preview["status"] == "increase_budget" and preview["next_budget"] == 7
    row = invoke(tmp_path, "search", "run", *study, "--budget", "7", "--jsonl")[0]
    assert row["candidate"] == preview["proposal"]["candidate"]
    info = invoke(tmp_path, "search", "coverage", *study)
    assert info["mapped"] == 7 and info["uncovered"] == 2
    mapped = invoke(tmp_path, "search", "lookup", row["evaluation_id"])
    assert mapped["folds"] == row["folds"] and mapped["context"]["costs"]["leverage"] == 2
    assert mapped["context"]["market"]["version"] == data["version"]
    assert mapped["indicators"] and "test" not in mapped
    invoke(tmp_path, "search", "finalize", *study)
    assert invoke(tmp_path, "search", "next", *study)["status"] == "sealed"
    assert invoke(tmp_path, "search", "lookup", "missing", code=3)["code"] == "not_found"


def test_factor_registry_and_library_cli(tmp_path):
    def call(*args):
        return invoke(tmp_path, *args, "--json")

    call("data", "sample")
    registration = call("factor", "register", "configs/factor-strength.yaml")
    assert call("factor", "list")[0]["factor_id"] == registration["factor_id"]
    args = ("trend-strength", "--version", "1")
    assert call("factor", "inspect", *args)["history"] == 26
    assert len(call("factor", "dependencies", *args)["inputs"]) == 4
    config = ("--config", "configs/search-factor.yaml")
    preview = call("search", "next", *config)["proposal"]
    path = tmp_path / "strategy.json"
    path.write_text(json.dumps(preview["strategy"]))
    identified = call("strategy", "identify", str(path))
    assert not identified["known"]
    rows = invoke(tmp_path, "search", "run", *config, "--workers", "2", "--jsonl")
    assert len(rows) == 4 and all(r["family_id"] == identified["family_id"] for r in rows)
    assert call("strategy", "identify", str(path))["known"]
    assert len(call("strategy", "family", identified["family_id"])) == 4
    assert len(call("strategy", "using", "--indicator", "volume")) == 4
    exported = call("strategy", "inspect", identified["strategy_id"])
    assert exported["entry"]["left"]["expression"]
    saved = tmp_path / "saved.json"
    saved.write_text(json.dumps(exported))
    assert call("strategy", "diff", str(path), str(saved))["same_strategy"]
    same = call("strategy", "similar", rows[0]["evaluation_id"])
    assert same["scanned"] == 3 and 0 < same["recommendations"][0]["signal_jaccard"] <= 1
    assert call("search", "coverage", "--study", "factor-demo")["families"][0]["mapped"] == 4
    assert call("mapping", "check")["counts"]["signals"] == 4
    assert (
        call(
            "mapping",
            "windows",
            "--dataset",
            "demo",
            "--interval",
            "1m",
            "--from",
            "2025-01-01",
            "--to",
            "2025-01-10",
        )[0]["evaluations"]
        == 4
    )
