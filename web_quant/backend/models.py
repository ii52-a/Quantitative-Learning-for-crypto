from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from core.config import BacktestConfig
from Data.data_service import INTERVAL_MAP, SECOND_INTERVAL_TO_SECONDS
from quantlab.domain.market import DatasetName, Version
from Strategy.templates import STRATEGY_REGISTRY


class BacktestInput(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    symbol: str = Field(default="ETHUSDT", pattern=r"^[A-Z0-9]{3,30}$")
    interval: str = "15min"
    strategy: str = "MACDStrategy"
    strategy_params: dict[str, Any] = Field(default_factory=dict)
    data_num: int = Field(default=5000, ge=100, le=100000)
    initial_capital: float = Field(default=10000, gt=0)
    leverage: int = Field(default=5, ge=1, le=125)
    position_size: float = Field(default=0.1, gt=0, le=1)
    stop_loss_pct: float = Field(default=0, ge=0, le=100)
    take_profit_pct: float = Field(default=0, ge=0, le=1000)
    commission_rate: float = Field(default=0.0004, ge=0, lt=1)
    slippage: float = Field(default=0.0001, ge=0, lt=1)

    @model_validator(mode="after")
    def validate_core(self):
        if self.strategy not in STRATEGY_REGISTRY:
            raise ValueError("策略不存在")
        if self.interval not in {*INTERVAL_MAP, *SECOND_INTERVAL_TO_SECONDS}:
            raise ValueError("不支持的K线周期")
        strategy = STRATEGY_REGISTRY[self.strategy]()
        required_interval = getattr(strategy, "required_interval", None)
        if required_interval and self.interval != required_interval:
            raise ValueError(f"该策略必须使用 {required_interval} K线")
        errors = strategy.set_parameters(self.strategy_params)
        if errors:
            raise ValueError("，".join(errors))
        return self

    def backtest_config(self):
        names = BacktestConfig.__dataclass_fields__
        values = {key: value for key, value in self.model_dump().items() if key in names}
        return BacktestConfig(**values, data_limit=self.data_num)


class PinnedMarket(BaseModel):
    model_config = ConfigDict(extra="forbid")
    dataset: DatasetName
    version: Version


class WebBacktest(BacktestInput):
    snapshot: PinnedMarket | None = None


class OptimizationInput(BacktestInput):
    opt_method: Literal[
        "网格搜索",
        "随机搜索",
        "遗传算法",
        "模拟退火",
        "粒子群优化",
        "强化学习",
        "复合优化",
        "贝叶斯优化",
    ] = "贝叶斯优化"
    iterations: int = Field(default=60, ge=1, le=1000)
    optimization_metric: Literal["sharpe_ratio", "total_return", "composite"] = "total_return"
    selection_cutoff: datetime = Field(default_factory=lambda: datetime.now(UTC))
    param_ranges: list[dict[str, Any]] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_cutoff(self):
        if self.interval == "1M":
            raise ValueError("参数探索需要固定长度的K线周期")
        if self.selection_cutoff.tzinfo is None:
            raise ValueError("选参截止时间必须包含时区")
        if self.selection_cutoff > datetime.now(UTC):
            raise ValueError("选参截止时间不能晚于现在")
        from Strategy.parameter_optimizer import ParameterRange, get_all_optimizable_params

        strategy = STRATEGY_REGISTRY[self.strategy]()
        definitions = get_all_optimizable_params(strategy, include_risk_params=True)
        allowed = {row.name for rows in definitions.values() for row in rows}
        for item in self.param_ranges:
            parameter = ParameterRange(**item)
            if parameter.name not in allowed:
                raise ValueError(f"无效的参数 {parameter.name}")
            if not parameter.get_values():
                raise ValueError("参数取值不能为空")
        return self


class HoldoutInput(BaseModel):
    context: dict
    candidate: dict

    @model_validator(mode="after")
    def validate_context(self):
        import pandas as pd

        from Strategy.parameter_optimizer import split_optimization_params

        context = self.context
        if not {"strategy", "interval", "selection_end", "backtest_config"}.issubset(context):
            raise ValueError("独立测试缺少选参上下文")
        if not isinstance(self.candidate.get("params"), dict):
            raise ValueError("候选参数格式不正确")
        strategy = context.get("strategy")
        if strategy not in STRATEGY_REGISTRY:
            raise ValueError("策略不存在")
        if context.get("interval") not in INTERVAL_MAP or context["interval"] == "1M":
            raise ValueError("独立测试支持固定周期的一分钟及以上K线")
        boundary = pd.Timestamp(context["selection_end"])
        if boundary.tzinfo is None:
            raise ValueError("选参截止时间必须包含时区")
        if boundary >= pd.Timestamp.now(tz="UTC"):
            raise ValueError("测试起点必须早于现在")
        config = BacktestConfig(**context["backtest_config"])
        _, risk = split_optimization_params(self.candidate["params"], STRATEGY_REGISTRY[strategy])
        from dataclasses import replace

        errors = replace(config, **(self.candidate.get("risk_params") or risk)).validate()
        if errors:
            raise ValueError("，".join(errors))
        return self


class JobInput(BaseModel):
    kind: Literal["backtest", "optimization", "holdout", "enhanced", "report"]
    config: dict


class SaveInput(BaseModel):
    name: str
    job_id: str
    candidates: list[int] = Field(default_factory=lambda: [0])


class ArtifactInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    source_job: str
    run_scenarios: bool = True
    run_monte_carlo: bool = True
    run_walk_forward: bool = False
    n_simulations: int = Field(default=30, ge=1, le=1000)


class LiveInput(BacktestInput):
    mode: Literal["TEST"] = "TEST"
    # Accept old TEST requests, but never pass obsolete fields to a worker.
    api_key: str = Field("", exclude=True, repr=False)
    api_secret: str = Field("", exclude=True, repr=False)
    max_positions: int = Field(default=1, ge=1)
    max_daily_loss: float = Field(default=20, ge=0)
    max_daily_trades: int = Field(default=10, ge=1)

    @model_validator(mode="after")
    def validate_live_support(self):
        if getattr(STRATEGY_REGISTRY[self.strategy], "backtest_only", False):
            raise ValueError("该策略当前仅支持回测，尚未接入实盘执行")
        return self
