from fastapi import APIRouter

from quantlab.application import simulation
from quantlab.domain.simulation import Control, Simulation, Step
from quantlab.infrastructure.settings import workspace

router = APIRouter(prefix="/api/simulations")


@router.post("", status_code=201)
def create(config: Simulation):
    return simulation.create(workspace(), config, "web")


@router.get("/{sid}")
def inspect(sid: str):
    return simulation.inspect(workspace(), sid)


@router.post("/{sid}/step")
def step(sid: str, req: Step):
    return simulation.apply(workspace(), sid, req)


@router.post("/{sid}/control")
def control(sid: str, req: Control):
    return simulation.apply(workspace(), sid, req)


@router.get("/{sid}/history")
def history(sid: str, limit: int = 25, before: int | None = None):
    return simulation.history(workspace(), sid, limit, before)


@router.post("/{sid}/replay")
def replay(sid: str):
    return simulation.replay(workspace(), sid)


@router.post("/{sid}/audit")
def audit(sid: str):
    from quantlab.application.relay import evidence_audit

    return evidence_audit(workspace(), sid)
