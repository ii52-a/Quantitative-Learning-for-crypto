"""Filesystem configuration and validation for the CLI process."""

import json
import logging
import os
from datetime import UTC, datetime
from logging.handlers import RotatingFileHandler
from pathlib import Path

import yaml

from quantlab.domain.experiments import Experiment, Macd

# Editable checkouts share their repository root. Wheels use a per-user directory.
_checkout = Path(__file__).resolve().parents[3]
BASE = _checkout if (_checkout / "pyproject.toml").is_file() else Path.home() / ".quantlab"


def resolve_path(value):
    return (BASE / Path(value).expanduser()).resolve()


def selection():
    path = BASE / ".quantlab-selection.json"
    return json.loads(path.read_bytes()) if path.exists() else {}


def workspace() -> Path:
    value = os.getenv("QUANTLAB_WORKSPACE")
    if value:
        return resolve_path(value)
    chosen = selection().get("path")
    if chosen and not Path(chosen).is_dir():
        raise ValueError("Selected workspace missing. Run workspace rollback")
    return resolve_path(chosen or "workspace")


def workspace_status():
    from hashlib import sha256

    path = workspace()
    selected = selection().get("path")
    return dict(
        workspace=str(path),
        workspace_id=sha256(str(path).encode()).hexdigest()[:16],
        selected=selected,
        override=bool(os.getenv("QUANTLAB_WORKSPACE")),
        mismatch=bool(selected and path != resolve_path(selected)),
    )


def load_request(path: Path | None, candidates: list[str] | None, **overrides) -> Experiment:
    data = yaml.safe_load(path.read_text(encoding="utf-8")) if path is not None else {}
    if not isinstance(data, dict):
        raise ValueError("Expected a YAML/JSON object")
    risk = {k: v for k, v in overrides.pop("risk_overrides", {}).items() if v is not None}
    if risk:
        if not isinstance(data.get("risk") or {}, dict):
            raise ValueError("Expected risk settings")
        data["risk"] = {**(data.get("risk") or {}), **risk}
    market = {k: v for k, v in overrides.pop("market_overrides", {}).items() if v is not None}
    if market:
        existing = data.get("market") or {}
        if not isinstance(existing, dict):
            raise ValueError("Expected market object")
        data["market"] = {**existing, **market}
    data.update({key: value for key, value in overrides.items() if value is not None})
    if candidates:
        parsed = []
        for value in candidates:
            try:
                fast, slow, signal = map(int, value.split(","))
            except ValueError:
                raise ValueError("Expected --candidate FAST,SLOW,SIGNAL") from None
            parsed.append(Macd(fast=fast, slow=slow, signal=signal))
        data["candidates"] = parsed
    return Experiment.model_validate(data)


class EventFormatter(logging.Formatter):
    def format(self, record):
        event = {
            "time": datetime.fromtimestamp(record.created, UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "event": record.getMessage(),
        }
        for key in ("trial_id", "study_id"):
            if hasattr(record, key):
                event[key] = getattr(record, key)
        return json.dumps(event, ensure_ascii=False)


def configure_logging(root: Path) -> None:
    directory = root / "logs"
    directory.mkdir(parents=True, exist_ok=True)
    handler = RotatingFileHandler(
        directory / "quantlab.jsonl",
        maxBytes=5_000_000,
        backupCount=3,
        encoding="utf-8",
        delay=True,
    )
    handler.setFormatter(EventFormatter())
    logger = logging.getLogger("quantlab")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    for previous in logger.handlers[:]:
        logger.removeHandler(previous)
        previous.close()
    logger.addHandler(handler)


def web_runtime() -> Path:
    """Keep an existing default installation in place. New workspaces own their jobs."""
    override = os.getenv("QUANTLAB_WEB_RUNTIME")
    if override:
        return resolve_path(override)
    root = workspace()
    old = BASE / "web_quant" / "runtime"
    if root == (BASE / "workspace").resolve() and (old / "jobs").is_dir():
        return old
    return root / "web"
