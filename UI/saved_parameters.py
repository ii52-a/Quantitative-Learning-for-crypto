"""Read current and legacy parameter files into one loadable representation."""

import json
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

from core.config import BacktestConfig
from Strategy.parameter_optimizer import split_optimization_params
from Strategy.templates import STRATEGY_REGISTRY


def read_parameter_file(path: Path) -> list[dict]:
    document = json.loads(path.read_text(encoding="utf-8"))
    records = []
    documents = document if isinstance(document, list) else [document]
    for item in documents:
        if not isinstance(item, dict):
            raise ValueError("参数文件中的记录必须是对象")
        context = item.get("selection_context")
        strategy = context["strategy"] if context else item.get("strategy")
        if strategy not in STRATEGY_REGISTRY:
            raise ValueError(f"不支持的策略 {strategy}")
        strategy_class = STRATEGY_REGISTRY[strategy]
        base = asdict(BacktestConfig())
        if context:
            base.update(context["backtest_config"])
            base.update(
                symbol=context["symbol"],
                interval=context["interval"],
                data_limit=context.get("selection_bars", base["data_limit"]),
            )
            candidates = item["params"]
        else:
            base.update(item.get("config", {}))
            base.update({key: value for key, value in item.items() if key in base})
            candidates = [{"params": item.get("strategy_params", item.get("params", {}))}]
        if not isinstance(candidates, list):
            raise ValueError("候选参数必须是列表")
        for index, candidate in enumerate(candidates, 1):
            params = candidate["params"]
            if not isinstance(params, dict):
                raise ValueError("策略参数必须是对象")
            strategy_params, risk = split_optimization_params(params, strategy_class)
            config = {**base, **(candidate.get("risk_params") or risk)}
            strategy_params = candidate.get("strategy_params") or strategy_params
            errors = BacktestConfig(**config).validate()
            if errors:
                raise ValueError("，".join(errors))
            records.append(
                {
                    "name": item.get("name", path.stem),
                    "candidate": index if context else None,
                    "time": item.get(
                        "created_at",
                        item.get(
                            "saved_at",
                            item.get(
                                "time",
                                datetime.fromtimestamp(path.stat().st_mtime)
                                .astimezone()
                                .isoformat(),
                            ),
                        ),
                    ),
                    "strategy": strategy,
                    "params": strategy_params,
                    "config": config,
                    "context": context,
                    "source": str(path),
                }
            )
    return records
