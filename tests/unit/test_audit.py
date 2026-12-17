import gzip
import json
import subprocess
import sys
from pathlib import Path

from quantlab.infrastructure import audit


def records(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def test_abrupt_exit_recovery_preserves_live_runs(tmp_path, monkeypatch):
    monkeypatch.setattr(audit, "AUDIT_DIR", tmp_path)
    with audit.AuditRun("active", {}) as active:
        assert audit.recover_interrupted_runs() == []
        assert json.loads(active.status_path.read_text(encoding="utf-8"))["status"] == "running"

    script = (
        "import os, sys; from pathlib import Path; from quantlab.infrastructure import audit; "
        "audit.AUDIT_DIR=Path(sys.argv[1]); "
        "run=audit.AuditRun('forced_exit', {'test': True}); os._exit(7)"
    )
    process = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path)],
        cwd=Path(__file__).resolve().parents[2],
        capture_output=True,
        timeout=20,
    )
    assert process.returncode == 7, process.stderr.decode(errors="replace")
    recovered = audit.recover_interrupted_runs()
    assert len(recovered) == 1
    state = json.loads(Path(recovered[0]).read_text(encoding="utf-8"))
    assert state["status"] == "interrupted"
    assert records(Path(state["log_path"]))[0]["event"] == "started"
    assert audit.recover_interrupted_runs() == []
