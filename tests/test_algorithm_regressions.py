import pandas as pd
import pytest
from Strategy.base import BaseStrategy, Signal, StrategyResult
from Strategy.indicators import RSI
from Strategy.parameter_optimizer import ParameterOptimizer
from backtest.engine import BacktestEngine
from core.config import BacktestConfig
from core.constants import SignalType

class ScriptStrategy(BaseStrategy):
    def __init__(self, params=None, signals=None):
        super().__init__(params)
        self.signals = signals or [SignalType.OPEN_LONG, SignalType.CLOSE_LONG]
    def initialize(self, context):
        self.seen = []
    def on_bar(self, bar, context):
        self.seen.append((context.data_count, context.available_capital))
        i = len(self.seen) - 1
        return StrategyResult(signal=Signal(self.signals[i], bar.close) if i < len(self.signals) else None)

def bars(prices):
    return pd.DataFrame({k: prices for k in ('open','high','low','close')}, index=pd.date_range('2024-01-01', periods=len(prices), freq='h'))

@pytest.mark.parametrize('prices,expected', [([1,2,3],100),([3,2,1],0),([2,2,2],50)])
def test_rsi_boundaries(prices, expected):
    assert RSI().calculate(pd.Series(prices)).iloc[-1] == expected

@pytest.mark.parametrize('side,prices', [(SignalType.OPEN_LONG,[100,110]), (SignalType.OPEN_SHORT,[100,90])])
def test_leveraged_ledger_reconciles(side, prices):
    close = SignalType.CLOSE_LONG if side == SignalType.OPEN_LONG else SignalType.CLOSE_SHORT
    strategy = ScriptStrategy(signals=[side,close])
    config = BacktestConfig(initial_capital=1000, leverage=5, position_size=.2, commission_rate=.001, slippage=0)
    result = BacktestEngine(strategy, config).run(bars(prices))
    assert result.trades[0].quantity == 10
    expected = 1000 + 100 - 1 - prices[-1]*10*.001
    assert result.final_capital == pytest.approx(expected)
    assert result.completed_trades[0].pnl == pytest.approx(expected-1000)
    assert result.equity_curve.iloc[0] == 999
    assert strategy.seen[1][1] == 799

def test_progress_callback_preserves_ledger_and_reports_net_equity():
    data = bars([100, 110, 105, 115])
    config = BacktestConfig(initial_capital=1000, leverage=5, position_size=.2,
                            commission_rate=.001, slippage=.001)
    plain = BacktestEngine(ScriptStrategy(), config).run(data)
    snapshots = []
    streamed = BacktestEngine(ScriptStrategy(), config).run(data, progress_callback=snapshots.append)
    assert streamed.final_capital == plain.final_capital
    assert streamed.completed_trades == plain.completed_trades
    assert snapshots[0]["current"] == 1
    assert snapshots[-1]["current"] == len(data)
    assert snapshots[-1]["equity"] == streamed.final_capital
    assert snapshots[-1]["fees"] == pytest.approx(sum(fill.commission for fill in streamed.trades))
    assert snapshots[-1]["drawdown"] == pytest.approx(streamed.max_drawdown_pct)
    assert snapshots[-1]["curve"][-1][1] == streamed.final_capital


def test_empty_and_repeat_run():
    engine = BacktestEngine(ScriptStrategy(), BacktestConfig(slippage=0))
    first = engine.run(bars([100,110]))
    second = engine.run(bars([100,110]))
    assert first.final_capital == second.final_capital
    assert len(second.trades) == 2
    empty = engine.run(pd.DataFrame())
    assert empty.final_capital == empty.initial_capital
    assert empty.total_return == 0

def test_stop_updates_equity_and_feeds_indicator():
    strategy = ScriptStrategy(signals=[SignalType.OPEN_LONG])
    engine = BacktestEngine(strategy, BacktestConfig(initial_capital=1000, leverage=1, position_size=.5, stop_loss_pct=5, commission_rate=0, slippage=0))
    result = engine.run(bars([100,90,91]))
    assert result.final_capital == 950
    assert result.equity_curve.iloc[1] == 950
    assert len(strategy.seen) == 3

def test_intrabar_liquidation_and_no_overallocation():
    strategy = ScriptStrategy(signals=[SignalType.OPEN_LONG])
    engine = BacktestEngine(strategy, BacktestConfig(initial_capital=1000, leverage=5, position_size=1, commission_rate=0, slippage=0))
    data=bars([100,100]); data.iloc[1, data.columns.get_loc('low')] = 79
    result=engine.run(data)
    assert result.final_capital == 0
    assert result.liquidation_hits == 1
    assert result.completed_trades[0].exit_price == 80

def test_cancel_does_not_return_partial_result():
    with pytest.raises(InterruptedError):
        BacktestEngine(ScriptStrategy(),BacktestConfig()).run(bars([100,101]), should_stop=lambda: True)

def test_optimizer_preserves_cost_configuration():
    config=BacktestConfig(initial_capital=1000, leverage=1, position_size=.5, commission_rate=.01, slippage=.02)
    opt=ParameterOptimizer(ScriptStrategy,bars([100,110]),config)
    result=opt._evaluate_params({})['backtest_result']
    direct=BacktestEngine(ScriptStrategy(),config).run(bars([100,110]))
    assert result.final_capital == direct.final_capital
    assert result.commission_rate == .01

@pytest.mark.parametrize('bad', [0,float('nan'),float('inf')])
def test_invalid_prices_rejected(bad):
    with pytest.raises(ValueError):
        BacktestEngine(ScriptStrategy(),BacktestConfig()).run(bars([100,bad]))


def test_parameter_sampling_honors_grid_and_rejects_unbounded_allocation():
    from Strategy.parameter_optimizer import ParameterRange
    pr=ParameterRange('period',5,20,5)
    assert {pr.get_random_value() for _ in range(100)} <= {5,10,15,20}
    with pytest.raises(ValueError):
        ParameterRange('huge',0,1,1e-10).get_values()

def test_full_margin_cannot_add_again():
    engine=BacktestEngine(ScriptStrategy(), BacktestConfig(initial_capital=1000,leverage=5,position_size=1,commission_rate=.001,slippage=0))
    from Strategy.base import Bar
    from datetime import datetime
    bar=Bar(datetime.now(),100,100,100,100,1)
    engine._process_signal(Signal(SignalType.OPEN_LONG,100),bar,bar.timestamp)
    quantity=engine._position.quantity
    engine._process_signal(Signal(SignalType.OPEN_LONG,100,extra={'add_position_pct':.5}),bar,bar.timestamp)
    assert engine._position.quantity == pytest.approx(quantity)
    assert engine._capital >= quantity*100/5 - 1e-9

def test_sharpe_uses_bar_frequency():
    data=bars([100,110,105,120])
    config=BacktestConfig(initial_capital=1000,leverage=1,position_size=.5,commission_rate=0,slippage=0)
    result=BacktestEngine(ScriptStrategy(signals=[SignalType.OPEN_LONG]),config).run(data)
    expected=result.returns.mean()/result.returns.std()*(365.25*24)**.5
    assert result.sharpe_ratio == pytest.approx(expected)


def test_short_trailing_exit_remains_active_below_profit_target():
    from Strategy.templates import get_strategy
    from Strategy.base import Bar, Position, StrategyContext
    from core.constants import PositionSide
    from datetime import datetime
    now=datetime.now()
    strategy=get_strategy('OrderFlowWoolStrategy', {'take_profit_pct':1.5,'trailing_enable_pct':2.0,'trailing_callback_pct':.5})
    position=Position(PositionSide.SHORT,1,100,now)
    context=StrategyContext('TEST','1h',position,1000,1000,100,now)
    strategy.initialize(context)
    strategy._closes.extend([100]*30)
    strategy._volumes.extend([100]*30)
    strategy._max_profit_pct=3.0
    result=strategy.on_bar(Bar(now,99,99,99,99,100),context)
    assert result.signal.type == SignalType.CLOSE_SHORT


def test_particle_swarm_history_matches_parameters_used_in_backtest():
    from Strategy.parameter_optimizer import ParameterRange
    optimizer = ParameterOptimizer(ScriptStrategy, bars([100, 110]), BacktestConfig(), "total_return")
    result = optimizer.particle_swarm_optimization(
        [ParameterRange("position_size", .1, .3, .1)], n_particles=4, n_iterations=3,
    )
    for trial in result.all_results:
        assert trial["params"]["position_size"] in {.1, .2, .3}
        assert trial["params"]["position_size"] == trial["backtest_result"].position_size


def test_particle_swarm_with_no_completed_trade_returns_no_ranked_results():
    from Strategy.parameter_optimizer import ParameterRange
    optimizer = ParameterOptimizer(ScriptStrategy, bars([100]), BacktestConfig())
    result = optimizer.particle_swarm_optimization([ParameterRange("leverage", 1, 3, 1)],
                                                   n_particles=2, n_iterations=2)
    assert result.total_iterations == 4
    assert result.best_result is None
    assert result.to_dict()["top_results"] == []


def test_strategy_and_global_take_profit_are_independent():
    from Strategy.parameter_optimizer import get_all_optimizable_params
    from Strategy.templates import OrderFlowWoolStrategy
    strategy = OrderFlowWoolStrategy()
    ranges = get_all_optimizable_params(strategy)
    assert "take_profit_pct" in {parameter.name for parameter in ranges["strategy"]}
    assert "risk.take_profit_pct" in {parameter.name for parameter in ranges["risk"]}
    optimizer = ParameterOptimizer(type(strategy), bars([100, 110]), BacktestConfig())
    trial = optimizer._evaluate_params({"take_profit_pct": 5, "risk.take_profit_pct": 9})
    assert trial["strategy_params"]["take_profit_pct"] == 5
    assert trial["backtest_result"].take_profit_pct == 9


def test_truncated_grid_samples_across_the_leading_dimension():
    from Strategy.parameter_optimizer import ParameterRange
    optimizer = ParameterOptimizer(ScriptStrategy, bars([100, 110]), BacktestConfig())
    result = optimizer.grid_search([ParameterRange("leverage", 1, 5, 1),
                                    ParameterRange("position_size", .1, .3, .1)], max_iterations=3)
    rows = [row["params"] for row in result.all_results]
    assert len({(row["leverage"], row["position_size"]) for row in rows}) == 3
    assert len({row["leverage"] for row in rows}) > 1


def test_walk_forward_runs_selection_on_earlier_candles():
    from backtest.enhanced_backtester import EnhancedBacktester
    seen = []

    class TrackingStrategy(ScriptStrategy):
        def on_bar(self, bar, context):
            seen.append(bar.timestamp)
            return super().on_bar(bar, context)

    data = bars([100, 101, 100, 105])
    result = EnhancedBacktester(TrackingStrategy, BacktestConfig()).run_walk_forward(
        data, train_window=2, test_window=2, step=2,
    )
    assert seen == list(data.index)
    assert result.window_results[0]["test_start"] == data.index[2]
