"""Compare workbench traces to full minute execution on isolated synthetic data."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from quantlab.application import replay, search
from quantlab.application.directional import DIRECTIONS, execute
from quantlab.application.workbench import compile_plan
from quantlab.data.preview import create_preview
from quantlab.domain.search import SearchPlan
from quantlab.domain.workbench import PRESETS, Desk
from quantlab.infrastructure.mapping import MappingStore


def compare(root, name, direction):
    study = f"{name}-{direction}"
    request = Desk(
        study_id=study,
        market=dict(dataset="web-demo", interval="5m"),
        preset=name,
        direction=direction,
        train=300,
        validation=300,
        axes=dict(stop=[1], take=[2], trail=[1], hold=[10], cooldown=[2], breakeven=[0.4]),
        atr=name in ("atr", "macd"),
        zero_filter=name == "macd",
        outer_exit=name == "boll",
        breakout=name == "boll",
    )
    plan = SearchPlan.model_validate(compile_plan(root, request)["plan"])
    rows = []
    search.run(root, plan, on_result=rows.append)
    (row,) = rows
    data = replay.candidate(root, study, row["trial_id"], 0, "validation", 0, 300)
    _, strategy = plan.expand(row["indices"])
    evaluator = search.Evaluator(root, plan, row["market"])
    trace = {}
    summary = execute(
        evaluator.spec,
        evaluator.frame[plan.split.train :],
        evaluator.signals.events(strategy)[plan.split.train :],
        protection=strategy.protection,
        tape=evaluator.tape,
        fast=False,
        trace=trace,
    )
    assert data["summary"] == summary.model_dump(), study
    for field in ("fills", "trades"):
        assert data[field] == trace[field], (study, field)
    for field in ("equity", "drawdown"):
        np.testing.assert_array_equal(data[field], trace[field], err_msg=study)
    return len(data["fills"])


def main():
    with TemporaryDirectory() as folder:
        root = Path(folder)
        sample = create_preview(root)
        fills = {
            f"{key}-{side}": compare(root, key, side) for key in PRESETS for side in DIRECTIONS
        }
        status = MappingStore(root).check()
        print(json.dumps(dict(synthetic=sample["synthetic"], fills=fills, mapping=status)))


if __name__ == "__main__":
    main()
