"""Offline session commands and a single-session JSONL channel for model operators."""

import os
import queue
import sys
import threading
from pathlib import Path
from uuid import uuid4

import typer
import yaml

from quantlab.application import simulation as service
from quantlab.application.records import freeze
from quantlab.domain.simulation import Control, Simulation, Step
from quantlab.infrastructure.settings import workspace

from .output import Compact, emit

simulation = typer.Typer(help="Step through a pinned 1m market, stopping at each execution event.")


def read(config):
    return yaml.safe_load(sys.stdin if str(config) == "-" else config.read_text(encoding="utf-8"))


@simulation.command()
def create(config: Path, json_output: Compact = False):
    emit(service.create(workspace(), Simulation.model_validate(read(config))), json_output)


@simulation.command()
def inspect(session: str, json_output: Compact = False):
    emit(service.inspect(workspace(), session), json_output)


@simulation.command()
def history(session: str, limit: int = 25, before: int | None = None, json_output: Compact = False):
    emit(service.history(workspace(), session, limit, before), json_output)


@simulation.command()
def step(session: str, config: Path, json_output: Compact = False):
    emit(service.apply(workspace(), session, Step.model_validate(read(config))), json_output)


def register(action):
    @simulation.command(action)
    def control(session: str, config: Path, json_output: Compact = False):
        payload = read(config)
        if not isinstance(payload, dict):
            raise ValueError("Expected a control object")
        emit(
            service.apply(
                workspace(), session, Control.model_validate({**payload, "action": action})
            ),
            json_output,
        )


for action in ("pause", "resume", "cancel", "handover"):
    register(action)


@simulation.command()
def replay(session: str, json_output: Compact = False):
    emit(service.replay(workspace(), session), json_output)


@simulation.command()
def report(session: str, json_output: Compact = False):
    emit(freeze(workspace(), "simulation", session, channel="cli"), json_output)


@simulation.command()
def interact(
    session: str,
    model: str = typer.Option(...),
    timeout: int = typer.Option(300, min=1),
):
    """Send the current view on stdout, consume one JSON decision per stdin line. No other tools."""
    if not model.strip() or len(model) > 160:
        raise ValueError("Expected a model identifier of 1..160 characters")
    root = workspace()
    state = service.inspect(root, session)
    if state["owner"] != "model" or state["status"] != "active":
        raise ValueError("Active model session required")
    if state["config"].get("relay") and model not in state["config"]["relay"]["models"]:
        raise ValueError("Unregistered model")
    lines = queue.Queue(maxsize=1)

    def reader():
        # Avoid blocking interpreter shutdown on a buffered stdin lock after timeout.
        buf = b""
        try:
            while chunk := os.read(sys.stdin.fileno(), 8192):
                buf += chunk
                while b"\n" in buf:
                    line, buf = buf.split(b"\n", 1)
                    lines.put(line)
                if len(buf) > 131072:
                    lines.put(b"")
                    return
            if buf:
                lines.put(buf)
        finally:
            lines.put(None)

    threading.Thread(target=reader, daemon=True).start()
    emit(state, True)
    while state["status"] == "active" and state["owner"] == "model":
        reason = None
        try:
            line = lines.get(timeout=timeout)
            if line is None:
                reason = "Model disconnected"
            else:
                req = Step.model_validate_json(line)
                if req.actor != "model" or req.model != model:
                    raise ValueError("Wrong actor")
                state = service.apply(root, session, req)
        except queue.Empty:
            reason = "Decision timed out"
        except ValueError:
            reason = "Invalid model decision"
        if reason:
            state = service.apply(
                root,
                session,
                Control(
                    action="pause",
                    round=state["round"],
                    key=uuid4().hex,
                    actor="model",
                    model=model,
                    reason=reason,
                    risk="Clock stopped",
                ),
            )
        emit(state, True)


@simulation.command("research")
def research(session: str, json_output: Compact = False):
    """Audit preregistrations and validation results outside the model channel."""
    from quantlab.application.relay import audit

    emit(audit(workspace(), session), json_output)


@simulation.command("review")
def review(session: str, offset: int = 0, limit: int = 25, json_output: Compact = False):
    """Compare mature local decisions against fixed alternatives."""
    from quantlab.application.decision_review import review as compare

    emit(compare(workspace(), session, offset, limit), json_output)


@simulation.command("drive")
def drive(
    session: str,
    model: str = typer.Option(...),
    rounds: int = typer.Option(1, min=1, max=100000),
    timeout: int = typer.Option(60, min=1, max=600),
    json_output: Compact = False,
):
    """Opt in to sending the observation to QUANTLAB_MODEL_URL (chat completions)."""
    from quantlab.application.operator_loop import run

    endpoint = os.getenv("QUANTLAB_MODEL_URL")
    if not endpoint:
        raise ValueError("Set QUANTLAB_MODEL_URL explicitly")
    emit(
        run(
            workspace(), session, model, endpoint, timeout, rounds, os.getenv("QUANTLAB_MODEL_KEY")
        ),
        json_output,
    )


@simulation.command("compare")
def compare(baseline: str, variant: str, json_output: Compact = False):
    """Compare two completed runs with different reference permissions."""
    from quantlab.application.decision_review import compare as paired

    emit(paired(workspace(), baseline, variant), json_output)


@simulation.command()
def audit(session: str, json_output: Compact = False):
    """Recompute and audit all experience including later disclosures."""
    from quantlab.application.relay import evidence_audit

    emit(evidence_audit(workspace(), session), json_output)
