"""QuantLab endpoints use the CLI's schemas, snapshot resolver and durable stores."""

from fastapi import APIRouter, Query, Request
from pydantic import BaseModel, ConfigDict, Field

from quantlab.domain.experiments import Experiment, StudyId
from quantlab.domain.search import SearchPlan, Strategy
from quantlab.infrastructure.search_store import SearchStore
from quantlab.infrastructure.settings import workspace
from quantlab.infrastructure.store import TrialStore

router = APIRouter(prefix="/api/research")


class Resume(BaseModel):
    model_config = ConfigDict(extra="forbid")
    budget: int = Field(ge=1, le=50000, strict=True)


@router.get("/schemas")
def schemas():
    return {
        "experiment": Experiment.model_json_schema(),
        "search": SearchPlan.model_json_schema(),
        "strategy": Strategy.model_json_schema(),
    }


@router.get("/markets")
def markets():
    from quantlab.data.catalog import catalog

    return catalog(workspace())


@router.get("/experiments")
def experiments(
    study: StudyId | None = None,
    limit: int = Query(50, ge=1, le=1000),
    offset: int = Query(0, ge=0),
):
    return TrialStore(workspace()).recent(study, limit, offset)


@router.get("/experiments/{trial_id}")
def experiment(trial_id: str):
    return TrialStore(workspace()).get(trial_id)


@router.post("/experiments", status_code=202)
def submit_experiment(payload: Experiment, request: Request):
    return request.app.state.manager.submit("experiment", payload.model_dump(mode="json"))


@router.get("/searches")
def searches():
    return list(SearchStore.studies(workspace()))


@router.get("/searches/{study}")
def ranking(study: StudyId, limit: int = Query(10, ge=1, le=1000), offset: int = Query(0, ge=0)):
    from quantlab.application.search import report

    return report(workspace(), study, limit, offset)


@router.get("/searches/{study}/trials")
def candidates(study: StudyId, limit: int = Query(50, ge=1, le=1000), offset: int = Query(0, ge=0)):
    from quantlab.application.search import load

    return load(SearchStore(workspace(), study), limit=limit, offset=offset)[1]


@router.post("/searches", status_code=202)
def submit_search(payload: SearchPlan, request: Request):
    payload.candidates()
    return request.app.state.manager.submit("search", payload.model_dump(mode="json"))


@router.post("/searches/{study}/resume", status_code=202)
def resume(study: StudyId, payload: Resume, request: Request):
    from quantlab.application.search import load

    meta, _, final = load(SearchStore(workspace(), study), limit=0)
    if final:
        raise ValueError("Finalized study is read-only")
    return request.app.state.manager.submit("search", {**meta["plan"], "budget": payload.budget})


def run_job(kind, spec, emit, stop):
    from quantlab.application import experiments, search

    root = workspace()

    def check():
        if stop.is_set():
            raise InterruptedError("研究已取消，已提交的候选保留")

    check()
    if kind == "experiment":
        payload = Experiment.model_validate(spec)
        results = []
        for trial in experiments.run(payload, TrialStore(root), should_stop=stop.is_set):
            results.append(trial.model_dump(mode="json"))
            emit("trial", results[-1])
            emit(
                "progress",
                dict(current=len(results), total=len(set(payload.candidates)), phase=kind),
            )
            check()
        return {"trials": results}
    plan = SearchPlan.model_validate(spec)
    existing = SearchStore(root, plan.study_id).read(limit=0)
    done = search.report(root, plan.study_id, 0)["completed"] if existing else 0

    def checkpoint(row):
        nonlocal done
        done += 1
        emit("trial", row)
        emit("progress", dict(current=done, total=plan.budget, phase=kind))
        check()

    search.run(root, plan, on_result=checkpoint)
    return search.report(root, plan.study_id)
