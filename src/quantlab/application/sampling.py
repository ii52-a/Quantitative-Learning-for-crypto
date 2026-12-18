"""Reproducible discrete proposals. TPE observes training metrics only."""

import random


def proposals(plan, candidates, records, *, sources=None):
    remaining = dict.fromkeys(candidates)
    for row in records:
        remaining.pop(row["candidate"])
    if plan.method == "grid":
        yield from remaining
        return

    order = list(candidates)
    random.Random(plan.seed).shuffle(order)
    fallback = (key for key in order if key in remaining)
    if plan.method == "random":
        yield from fallback
        return

    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="maximize")
    axes = {
        k: optuna.distributions.CategoricalDistribution(range(len(v)))
        for k, v in sorted(plan.space.items())
    }
    by_indices = {tuple(indices.values()): key for key, indices in candidates.items()}

    def observe(row):
        study.add_trial(
            optuna.trial.create_trial(
                params=candidates[row["candidate"]], distributions=axes, value=row["train_score"]
            )
        )

    for row in records:
        observe(row)
    while remaining:
        # Independent seed by step makes resumed proposals identical to uninterrupted runs.
        study.sampler = optuna.samplers.TPESampler(
            seed=(plan.seed + len(records)) % 2**32, n_startup_trials=5
        )
        trial = study.ask(axes)
        key = by_indices.get(tuple(trial.params[name] for name in axes))
        origin = "startup" if len(records) < 5 else "adaptive"
        if key not in remaining:
            origin = "invalid_fallback" if key is None else "duplicate_fallback"
            study.tell(trial, state=optuna.trial.TrialState.FAIL)
            key = next(fallback)
            trial = None
        remaining.pop(key)
        if sources is not None:
            sources[key] = origin
        yield key
        if trial is None:
            observe(records[-1])
        else:
            study.tell(trial, records[-1]["train_score"])
