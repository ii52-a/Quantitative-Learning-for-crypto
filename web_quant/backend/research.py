"""QuantLab endpoints use the CLI's schemas, snapshot resolver and durable stores."""

from fastapi import APIRouter, Query, Request
from pydantic import BaseModel, ConfigDict, Field

from quantlab.domain.experiments import Experiment, StudyId
from quantlab.domain.robustness import ExternalMarket, Review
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
        "robustness": Review.model_json_schema(),
        "external": ExternalMarket.model_json_schema(),
    }


@router.get("/markets")
def markets():
    from quantlab.data.catalog import catalog

    return catalog(workspace())


@router.get("/experiments")
def experiments(
    study: StudyId | None = None,
    lineage: bool = False,
    limit: int = Query(50, ge=1, le=1000),
    offset: int = Query(0, ge=0),
):
    store = TrialStore(workspace())
    return (store.lineage if lineage else store.recent)(study, limit, offset)


@router.get("/experiments/{trial_id}")
def experiment(trial_id: str):
    return TrialStore(workspace()).get(trial_id)


@router.post("/experiments", status_code=202)
def submit_experiment(payload: Experiment, request: Request):
    return request.app.state.manager.submit("experiment", payload.model_dump(mode="json"))


@router.get("/searches")
def searches(
    q: str = "",
    offset: int = Query(0, ge=0),
    limit: int | None = Query(None, ge=1, le=1000),
    sealed: bool | None = None,
):
    from itertools import islice

    matches = (
        s
        for s in SearchStore.studies(workspace())
        if (sealed is None or s["finalized"] == sealed)
        and any(
            q.casefold() in s[key].casefold()
            for key in ("study_id", "hypothesis", "origin", "created_via")
        )
    )
    return list(islice(matches, offset, None if limit is None else offset + limit))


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
    from quantlab.application.search import preflight

    manager = request.app.state.manager
    manager.check_idle("search", payload.study_id)
    cached = preflight(workspace(), payload)
    return manager.submit("search", payload.model_dump(mode="json"), cached=cached)


@router.post("/searches/{study}/resume", status_code=202)
def resume(study: StudyId, payload: Resume, request: Request):
    from quantlab.application.search import load

    meta, _, final = load(SearchStore(workspace(), study), limit=0)
    if final:
        raise ValueError("Finalized study is read-only")
    return submit_search(
        SearchPlan.model_validate({**meta["plan"], "budget": payload.budget}), request
    )


def run_job(kind, spec, emit, stop, job_id=None):
    from quantlab.application import experiments, search

    root = workspace()

    def check():
        if stop.is_set():
            raise InterruptedError("研究已取消，已提交的候选保留")

    check()
    if kind == "experiment":
        payload = Experiment.model_validate(spec)
        results = []
        for trial in experiments.run(payload, TrialStore(root, job_id), should_stop=stop.is_set):
            results.append(trial.model_dump(mode="json"))
            emit("trial", results[-1])
            emit(
                "progress",
                dict(current=len(results), total=len(set(payload.candidates)), phase=kind),
            )
            check()
        return {"trials": results}
    plan = SearchPlan.model_validate(spec)
    done = total = 0

    def begin(count, limit):
        nonlocal done, total
        done, total = count, limit
        emit("progress", dict(current=min(done, total), total=total, phase=kind))

    def checkpoint(row):
        nonlocal done
        done += 1
        emit("trial", row)
        emit("progress", dict(current=done, total=total, phase=kind))
        check()

    search.run(root, plan, on_result=checkpoint, check=check, on_start=begin, channel="web")
    return search.report(root, plan.study_id)


@router.get("/experiments/{trial_id}/replay")
def replay_experiment(
    trial_id: str, offset: int = Query(0, ge=0), limit: int = Query(1000, ge=1, le=5000)
):
    from quantlab.application.replay import experiment

    return experiment(workspace(), trial_id, offset, limit)


@router.get("/searches/{study}/trials/{trial_id}/replay")
def replay_candidate(
    study: StudyId,
    trial_id: str,
    fold: int = Query(0, ge=0),
    segment: str = "validation",
    offset: int = Query(0, ge=0),
    limit: int = Query(1000, ge=1, le=5000),
):
    from quantlab.application.replay import candidate

    return candidate(workspace(), study, trial_id, fold, segment, offset, limit)


@router.get("/searches/{study}/heatmap")
def heatmap(study: StudyId, x: StudyId, y: StudyId):
    from quantlab.application.search import load

    store = SearchStore(workspace(), study)
    axes = load(store, limit=0)[0]["plan"]["space"]
    if x not in axes or y not in axes:
        raise ValueError("Unknown axis")
    return store.heatmap(x, y)


class Seal(BaseModel):
    confirm_study: StudyId


@router.post("/searches/{study}/finalize")
def finalize(study: StudyId, payload: Seal, request: Request):
    from quantlab.application.search import finalize

    if payload.confirm_study != study:
        raise ValueError("请确认研究 ID，封存后不可追加候选")
    request.app.state.manager.check_idle("search", study)
    return finalize(workspace(), study)


@router.post("/searches/{study}/robustness")
def robustness(study: StudyId, payload: Review):
    from quantlab.application.robustness import review_study

    return review_study(workspace(), study, payload)


@router.get("/searches/{study}/audit")
def exposure(study: StudyId):
    from quantlab.application.verification import audit

    return audit(workspace(), study)


class Verification(Seal):
    market: ExternalMarket


@router.post("/searches/{study}/verify")
def verify(study: StudyId, payload: Verification):
    from quantlab.application.verification import verify as check_market

    if payload.confirm_study != study:
        raise ValueError("请确认已封存的研究 ID")
    return check_market(workspace(), study, payload.market)
