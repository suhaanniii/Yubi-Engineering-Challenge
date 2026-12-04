"""Multi-strategy, multi-regime, multi-seed backtesting harness."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Dict, List, Sequence

import pandas as pd

from src.analytics import PerformanceMetrics, compute_performance_metrics
from src.config import (
    ExchangeConfig,
    MarketConfig,
    MarketRegime,
    RiskConfig,
    SimulationConfig,
    StrategyConfig,
    StrategyType,
)
from src.simulator import LocalExchangeSimulator


@dataclass
class BacktestConfig:
    """Configuration for comparative strategy backtesting."""

    strategies: Sequence[StrategyType] = (
        StrategyType.FIXED_SPREAD,
        StrategyType.INVENTORY_AWARE,
        StrategyType.ADAPTIVE,
    )
    regimes: Sequence[MarketRegime] = (
        MarketRegime.NORMAL,
        MarketRegime.VOLATILE,
        MarketRegime.LOW_LIQUIDITY,
        MarketRegime.ADVERSE_SELECTION,
        MarketRegime.AGGRESSIVE_TRADING,
    )
    seeds: Sequence[int] = (42, 101, 202, 303, 404)
    n_steps: int = 350
    base_strategy: StrategyConfig = field(default_factory=StrategyConfig)
    base_risk: RiskConfig = field(default_factory=RiskConfig)
    base_exchange: ExchangeConfig = field(default_factory=ExchangeConfig)
    base_market: MarketConfig = field(default_factory=MarketConfig)


@dataclass
class BacktestSuiteResult:
    """Container for per-run and aggregated backtest results."""

    run_metrics: List[PerformanceMetrics]
    runs_df: pd.DataFrame
    summary_by_strategy_df: pd.DataFrame
    summary_by_regime_df: pd.DataFrame


class BacktestRunner:
    """
    Runs controlled paired experiments comparing market-making strategies across
    regimes and random seeds under identical market/fee/risk assumptions.
    """

    def __init__(self, config: BacktestConfig | None = None) -> None:
        self.config = config or BacktestConfig()

    def run(self) -> BacktestSuiteResult:
        """Execute the full matrix of (regime x seed x strategy) simulations."""
        metrics_list: List[PerformanceMetrics] = []

        for regime in self.config.regimes:
            market_cfg = replace(self.config.base_market, regime=regime)
            for seed in self.config.seeds:
                for strat_type in self.config.strategies:
                    strat_cfg = replace(self.config.base_strategy, strategy_type=strat_type)
                    sim_cfg = SimulationConfig(
                        n_steps=self.config.n_steps,
                        seed=seed,
                        enable_adversarial=True,
                        market=market_cfg,
                        strategy=strat_cfg,
                        risk=self.config.base_risk,
                        exchange=self.config.base_exchange,
                    )
                    sim = LocalExchangeSimulator(sim_cfg)
                    sim_res = sim.run()
                    metrics_list.append(compute_performance_metrics(sim_res))

        runs_df = pd.DataFrame([m.to_dict() for m in metrics_list])

        agg_cols: Dict[str, str] = {
            "total_pnl": "mean",
            "realized_pnl": "mean",
            "sharpe_ratio": "mean",
            "max_drawdown": "mean",
            "fill_rate": "mean",
            "spread_capture": "mean",
            "adverse_selection_markout": "mean",
            "avg_abs_inventory": "mean",
            "max_abs_inventory": "mean",
            "transaction_costs": "mean",
            "mm_trade_count": "mean",
            "halt_rate": "mean",
        }

        summary_by_strategy_df = (
            runs_df.groupby("strategy", as_index=False)
            .agg(agg_cols)
            .sort_values("total_pnl", ascending=False)
            .reset_index(drop=True)
        )

        summary_by_regime_df = (
            runs_df.groupby(["regime", "strategy"], as_index=False)
            .agg(agg_cols)
            .sort_values(["regime", "total_pnl"], ascending=[True, False])
            .reset_index(drop=True)
        )

        return BacktestSuiteResult(
            run_metrics=metrics_list,
            runs_df=runs_df,
            summary_by_strategy_df=summary_by_strategy_df,
            summary_by_regime_df=summary_by_regime_df,
        )
