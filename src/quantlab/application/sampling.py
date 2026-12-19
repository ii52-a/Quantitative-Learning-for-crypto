"""Reproducible discrete proposals. TPE observes training metrics only."""

import random


def proposals(plan, candidates, records, *, sources=None, states=None):
    method = selection(plan, len(candidates))["method"]
    if method in ("hybrid", "evolution"):
        yield from adaptive(plan, candidates, records, sources)
        return
    if method == "anneal":
        yield from annealing(plan, candidates, records, sources, states)
        return
    remaining = dict.fromkeys(candidates)
    for row in records:
        remaining.pop(row["candidate"])
    if method == "grid":
        yield from remaining
        return

    order = list(candidates)
    random.Random(plan.seed).shuffle(order)
    fallback = (key for key in order if key in remaining)
    if method == "random":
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
                params=candidates[row["candidate"]],
                distributions=axes,
                value=row["train_score"],
                state=optuna.trial.TrialState.FAIL
                if row["train_score"] is None
                else optuna.trial.TrialState.COMPLETE,
            )
        )

    for row in records:
        observe(row)
    observed = sum(row["train_score"] is not None for row in records)
    while remaining:
        # Independent seed by step makes resumed proposals identical to uninterrupted runs.
        study.sampler = optuna.samplers.TPESampler(
            seed=(plan.seed + len(records)) % 2**32, n_startup_trials=5
        )
        trial = study.ask(axes)
        key = by_indices.get(tuple(trial.params[name] for name in axes))
        origin = "startup" if observed < 5 else "adaptive"
        if key not in remaining:
            origin = "invalid_fallback" if key is None else "duplicate_fallback"
            study.tell(trial, state=optuna.trial.TrialState.FAIL)
            key = next(fallback)
            trial = None
        remaining.pop(key)
        if sources is not None:
            sources[key] = origin
        yield key
        observed += int(records[-1]["train_score"] is not None)
        if trial is None:
            observe(records[-1])
        else:
            score = records[-1]["train_score"]
            if score is None:
                study.tell(trial, state=optuna.trial.TrialState.FAIL)
            else:
                study.tell(trial, score)


def selection(plan, size):
    """Freeze the decision at the first budget, including on later extensions."""
    tf = plan.market.interval
    minutes = 43200 if tf == "1mo" else int(tf[:-1]) * dict(m=1, h=60, d=1440, w=10080)[tf[-1]]
    cost = minutes * (plan.split.train + plan.split.validation) * plan.split.folds
    method = plan.method
    reason = "手动选择"
    if plan.numeric_grid and method == "auto":
        method, reason = "random", "大空间按预算无放回抽样"
    if method == "auto":
        if plan.budget >= size:
            method, reason = "grid", "预算足够，按顺序遍历所有有效组合"
        elif plan.budget <= 5:
            method, reason = "random", "前 5 组仅采样，采用无放回随机"
        elif (
            plan.safety
            and 10 <= plan.budget
            and size <= 256
            and all(type(v) in (float, int) for axis in plan.space.values() for v in axis)
        ):
            method, reason = "hybrid", "小型数值空间先探索，再细化训练表现较好的区域"
        elif cost >= 1000 or plan.budget >= 20:
            method, reason = "tpe", "单组成本较高或反馈充足，先采样 5 组再自适应"
        else:
            method, reason = "random", "单组成本低且预算有限，优先随机覆盖"
    return dict(
        method=method, reason=reason, initial_budget=plan.budget, minutes_per_trial=cost, space=size
    )


def transition(state, key, score):
    """Metropolis update. No validation scores or eligibility enter the chain."""
    from math import exp

    old = state["current_score"]
    probability = (
        0.0
        if score is None
        else 1.0
        if old is None or score >= old
        else exp((score - old) / state["temperature"])
    )
    accepted = state["draw"] < probability
    best = state["best_score"]
    improved = score is not None and (best is None or score > best)
    return {
        **state,
        "accepted": accepted,
        "probability": probability,
        "current": key if accepted else state["current"],
        "current_score": score if accepted else old,
        "best": key if improved else state["best"],
        "best_score": score if improved else best,
    }


def annealing(plan, candidates, records, sources, states):
    rng = random.Random(plan.seed)
    order = list(candidates)
    rng.shuffle(order)
    unseen = set(order)
    fallback = iter(order)
    names = sorted(plan.space)
    by_point = {tuple(candidates[k][name] for name in names): k for k in order}
    current = best = current_score = best_score = None
    step = 0
    while unseen:
        neighbors = []
        if current is not None:
            indices = candidates[current]
            point = tuple(indices[name] for name in names)
            for i in range(len(point)):
                for delta in (-1, 1):
                    other = by_point.get((*point[:i], point[i] + delta, *point[i + 1 :]))
                    if other in unseen:
                        neighbors.append(other)
        kind = "neighbor" if neighbors else ("restart" if step else "initial")
        key = rng.choice(neighbors) if neighbors else next(k for k in fallback if k in unseen)
        unseen.remove(key)
        state = dict(
            temperature=max(1e-6, 0.97**step),
            cooling=0.97,
            draw=rng.random(),
            current=current,
            current_score=current_score,
            best=best,
            best_score=best_score,
            initial=order[0],
            neighbors=len(neighbors),
        )
        if step == len(records):
            if sources is not None:
                sources[key] = kind
            if states is not None:
                states[key] = state
            yield key
        row = records[step]
        if row["candidate"] != key:
            raise ValueError("退火历史与种子不一致，无法续跑")
        result = transition(state, key, row["train_score"])
        current, current_score = result["current"], result["current_score"]
        best, best_score = result["best"], result["best_score"]
        step += 1


def adaptive(plan, candidates, records, sources):
    """Replay the same bounded proposal window from training-only observations."""
    from itertools import islice

    rng = random.Random(plan.seed)
    order = list(candidates)
    if not plan.numeric_grid:
        rng.shuffle(order)
    stream = iter(order)
    pool = {k: candidates[k] for k in islice(stream, 64)}
    axes = [k for k, v in sorted(plan.space.items()) if len(v) > 1]
    elite = []
    step = 0
    while pool:
        if step < 5 or not elite or step % 5 == 4 or not axes:
            key = rng.choice(list(pool))
            kind = "explore"
        else:
            target = dict(rng.choice(elite[:3])[2])
            kind = "refine"
            if plan.method == "evolution":
                other = rng.choice(elite)[2]
                for axis in axes:
                    if rng.random() < 0.5:
                        target[axis] = other[axis]
                axis = rng.choice(axes)
                target[axis] = rng.randrange(len(plan.space[axis]))
                kind = "mutation"

            def distance(k, target=target):
                return sum(abs(pool[k][a] - target[a]) / (len(plan.space[a]) - 1) for a in axes)

            key = min(pool, key=distance)
        point = pool.pop(key)
        if step == len(records):
            if sources is not None:
                sources[key] = kind
            yield key
        row = records[step]
        if row["candidate"] != key:
            raise ValueError("搜索历史与参数或种子不一致，无法续跑")
        if row["train_score"] is not None:
            elite.append((row["train_score"], key, point))
            elite.sort(reverse=True)
            del elite[8:]
        fresh = next(stream, None)
        if fresh is not None:
            pool[fresh] = candidates[fresh]
        step += 1
