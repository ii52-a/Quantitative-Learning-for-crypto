"""QuantLab endpoints use the CLI's schemas, snapshot resolver and durable stores."""

from fastapi import APIRouter, Query, Request
from pydantic import BaseModel, ConfigDict, Field

from quantlab.application import versions
from quantlab.domain.experiments import Experiment, StudyId
from quantlab.domain.market import DatasetName, Version
from quantlab.domain.robustness import ExternalMarket, Review
from quantlab.domain.scoring import Scoring
from quantlab.domain.search import SearchPlan, Strategy
from quantlab.domain.workbench import Desk
from quantlab.infrastructure.search_store import SearchStore
from quantlab.infrastructure.settings import workspace
from quantlab.infrastructure.store import TrialStore
from quantlab.infrastructure.versions import Versions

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


@router.get("/candles")
def candles(
    period: str,
    dataset: DatasetName | None = None,
    version: Version | None = None,
    limit: int = Query(240, ge=1, le=2000),
):
    from quantlab.data.catalog import Snapshot
    from quantlab.data.preview import preview

    if dataset is None and version is None:
        frame = preview(period).tail(limit)
        synthetic = True
    elif dataset and version:
        snapshot = Snapshot(workspace(), dataset, version)
        frame = snapshot.query(period, limit=limit)
        synthetic = snapshot.meta["synthetic"]
    else:
        raise ValueError("请同时指定数据集和版本")
    return {
        "dataset": dataset,
        "version": version,
        "synthetic": synthetic,
        "bars": frame.select("open_time", "open", "high", "low", "close", "volume").to_dicts(),
    }


class MarketCSV(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dataset: DatasetName
    symbol: str = Field(pattern=r"^[A-Z0-9_]{2,32}$")
    period: str
    synthetic: bool
    csv: str = Field(min_length=1, max_length=16 * 1024 * 1024)


@router.post("/markets/import", status_code=201)
def import_market(payload: MarketCSV):
    import io

    import polars as pl

    from quantlab.data.catalog import ingest
    from quantlab.domain.market import interval

    if payload.dataset == "web-demo":
        raise ValueError("web-demo 为合成预览保留")
    period = interval(payload.period)
    try:
        frame = pl.read_csv(io.BytesIO(payload.csv.encode()), infer_schema=False)
    except pl.exceptions.PolarsError as exc:
        raise ValueError("无法解析 CSV，请检查文件和列名") from exc
    return ingest(
        workspace(),
        payload.dataset,
        payload.symbol,
        "csv",
        frame,
        base=period,
        periods=("5m", "15m", "30m", "1h", "4h") if period == "1m" else (),
        synthetic=payload.synthetic,
        create_only=True,
    )


@router.post("/markets/sample")
def create_sample():
    from quantlab.data.preview import create_preview

    return create_preview(workspace())


@router.get("/markets/quality")
def market_quality(dataset: DatasetName, version: Version, period: str):
    from quantlab.data.catalog import Snapshot

    return Snapshot(workspace(), dataset, version).validate(period)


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


@router.post("/searches/{study}/rerank")
def rerank(study: StudyId, scoring: Scoring):
    from quantlab.application.search import rerank as compare

    return compare(workspace(), study, scoring)


@router.get("/searches/{study}/trials")
def candidates(study: StudyId, limit: int = Query(50, ge=1, le=1000), offset: int = Query(0, ge=0)):
    from quantlab.application.search import load

    return load(SearchStore(workspace(), study), limit=limit, offset=offset)[1]


@router.post("/searches", status_code=202)
def submit_search(payload: SearchPlan, request: Request):
    from quantlab.application.library import resolve_plan
    from quantlab.application.search import preflight

    payload = resolve_plan(workspace(), payload)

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
        for trial in experiments.run(
            payload, TrialStore(root, job_id), should_stop=stop.is_set, actor="user", channel="web"
        ):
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

    search.run(
        root,
        plan,
        on_result=checkpoint,
        check=check,
        on_start=begin,
        channel="web",
        actor="user",
        job_id=job_id,
    )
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
    overview: bool = False,
    offset: int = Query(0, ge=0),
    limit: int = Query(1000, ge=1, le=5000),
):
    from quantlab.application.replay import candidate

    return candidate(workspace(), study, trial_id, fold, segment, offset, limit, overview=overview)


@router.get("/searches/{study}/trajectory")
def trajectory(study: StudyId, training: bool = False):
    from quantlab.application.search import load

    store = SearchStore(workspace(), study)
    load(store, limit=0)
    return store.trajectory(training=training)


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
    return check_market(workspace(), study, payload.market, channel="web")


@router.get("/desk")
def desk_contract():
    from quantlab.application.workbench import descriptors

    return descriptors()


@router.post("/desk")
def desk_plan(payload: Desk):
    from quantlab.application.workbench import compile_plan

    return compile_plan(workspace(), payload)


@router.get("/versions")
def saved_versions(limit: int = Query(25, ge=1, le=100), offset: int = Query(0, ge=0)):
    return Versions(workspace()).listing(limit, offset)


@router.post("/versions")
def save_version(payload: versions.Save):
    return versions.save(workspace(), payload, "web")


@router.get("/versions/{identifier}")
def version_detail(identifier: str):
    return Versions(workspace()).get(identifier)


@router.post("/versions/{identifier}/backtest")
def version_test(identifier: str, force: bool = False):
    return versions.backtest(workspace(), identifier, force)


@router.post("/versions/{identifier}/tune")
def version_tune(identifier: str, payload: versions.Tune):
    return versions.tune(workspace(), identifier, payload)


@router.post("/versions/{identifier}/archive")
def version_archive(identifier: str):
    return versions.archive(workspace(), identifier, "web")


@router.post("/drafts")
def import_draft(payload: SearchPlan, source: str = Query(min_length=1, max_length=150)):
    from quantlab.application.library import resolve_plan

    plan = resolve_plan(workspace(), payload)
    plan.candidates()
    return Versions(workspace()).import_draft(plan.model_dump(mode="json"), source)


@router.get("/drafts")
def workspace_drafts():
    return Versions(workspace()).drafts()


@router.post("/searches/{study}/trials/{trial_id}/refill")
def refill_candidate(study: StudyId, trial_id: str):
    from quantlab.application.replay import refill

    return refill(workspace(), study, trial_id)
