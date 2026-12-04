"""Tests for BacktestRunner and PerformanceMetrics analytics."""

from src.backtesting import BacktestConfig, BacktestRunner
from src.config import MarketRegime, StrategyType


def test_backtest_runner_compares_all_strategies_across_regimes():
    cfg = BacktestConfig(
        strategies=(
            StrategyType.FIXED_SPREAD,
            StrategyType.INVENTORY_AWARE,
            StrategyType.ADAPTIVE,
        ),
        regimes=(MarketRegime.NORMAL, MarketRegime.ADVERSE_SELECTION),
        seeds=(42, 101),
        n_steps=80,
    )
    suite = BacktestRunner(cfg).run()

    # 3 strategies * 2 regimes * 2 seeds = 12 runs
    assert len(suite.runs_df) == 12
    assert len(suite.summary_by_strategy_df) == 3
    assert len(suite.summary_by_regime_df) == 6
    for col in (
        "total_pnl",
        "sharpe_ratio",
        "max_drawdown",
        "fill_rate",
        "spread_capture",
        "adverse_selection_markout",
        "max_abs_inventory",
        "transaction_costs",
    ):
        assert col in suite.runs_df.columns
        assert suite.runs_df[col].notna().all()
