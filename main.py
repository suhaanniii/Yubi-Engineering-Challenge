"""Command-line pipeline for running sample adversarial sessions and multi-regime benchmarks."""

from __future__ import annotations

import argparse
import os
import time
from typing import Sequence

from src.analytics import compute_performance_metrics
from src.backtesting import BacktestConfig, BacktestRunner
from src.config import (
    MarketConfig,
    MarketRegime,
    OFFICIAL_PROBLEM_STATEMENT,
    PROJECT_TITLE,
    SimulationConfig,
    StrategyConfig,
    StrategyType,
)
from src.market_data import MarketEvent
from src.simulator import LocalExchangeSimulator


def run_sample_episode(steps: int = 400, seed: int = 42, output_dir: str = "outputs") -> None:
    """Execute a sample adversarial episode featuring scheduled volatility and drift shocks."""
    sim_cfg = SimulationConfig(
        n_steps=steps,
        seed=seed,
        enable_adversarial=True,
        market=MarketConfig(regime=MarketRegime.ADVERSE_SELECTION),
        strategy=StrategyConfig(strategy_type=StrategyType.ADAPTIVE),
    )
    sim = LocalExchangeSimulator(sim_cfg)
    sim.schedule_market_event(
        MarketEvent(step=min(120, steps // 3), event_type="VOLATILITY_SPIKE", magnitude=2.2, description="Intra-session vol surge")
    )
    sim.schedule_market_event(
        MarketEvent(step=min(240, (2 * steps) // 3), event_type="INFORMATION_SHOCK", magnitude=0.008, description="Abrupt fundamental jump")
    )
    result = sim.run()
    metrics = compute_performance_metrics(result)

    os.makedirs(output_dir, exist_ok=True)
    result.history_df.to_csv(os.path.join(output_dir, "sample_episode.csv"), index=False)

    print("\n" + "=" * 78)
    print(f"{PROJECT_TITLE}")
    print(f'"{OFFICIAL_PROBLEM_STATEMENT}"')
    print("=" * 78)
    print("[Illustrative Simulated Run — Local Exchange Environment]")
    print(f"Active Strategy      : {metrics.strategy_name}")
    print(f"Market Environment   : {metrics.regime} (seed={metrics.seed}, steps={steps})")
    print(f"Net P&L              : ${metrics.total_pnl:,.2f} (Realized=${metrics.realized_pnl:,.2f}, Unrealized=${metrics.unrealized_pnl:,.2f})")
    print(f"Sharpe / Sortino     : {metrics.sharpe_ratio:.3f} / {metrics.sortino_ratio:.3f}")
    print(f"Peak Drawdown        : ${metrics.max_drawdown:,.2f} ({metrics.max_drawdown_pct:.4f}%)")
    print(f"Quote Fill Rate      : {metrics.fill_rate * 100:.2f}% | Agent Fills={metrics.mm_trade_count} / Book Trades={metrics.trade_count}")
    print(f"Mean Spread Capture  : ${metrics.spread_capture:.5f}/unit | Mean Markout=${metrics.adverse_selection_markout:.5f}")
    print(f"Mean / Peak |Inv|    : {metrics.avg_abs_inventory:.2f} / {metrics.max_abs_inventory:.2f} (Cap={sim_cfg.risk.max_inventory:.1f})")
    print(f"Total Fees           : ${metrics.transaction_costs:.2f} | Quoting Halt Rate={metrics.halt_rate * 100:.2f}%")
    print(f"Circuit Breaker Hit  : {metrics.emergency_stopped}")

    print("\n[Counterparty & Adversarial Flow Breakdown]")
    for agent_type, stats in result.agent_stats.items():
        print(
            f"  - {agent_type:<26} orders={int(stats['orders']):>4}  trades={int(stats['trades']):>4}  volume={stats['volume']:>8.1f}"
        )


def run_benchmark_suite(
    steps: int = 350,
    seeds: Sequence[int] = (42, 101, 202, 303, 404),
    output_dir: str = "outputs",
) -> None:
    """Run paired multi-regime benchmarks across all strategies and emit summary tables."""
    bt_cfg = BacktestConfig(n_steps=steps, seeds=tuple(seeds))
    runner = BacktestRunner(bt_cfg)
    suite = runner.run()

    os.makedirs(output_dir, exist_ok=True)
    suite.runs_df.to_csv(os.path.join(output_dir, "benchmark_runs.csv"), index=False)
    suite.summary_by_strategy_df.to_csv(
        os.path.join(output_dir, "benchmark_by_strategy.csv"), index=False
    )
    suite.summary_by_regime_df.to_csv(
        os.path.join(output_dir, "benchmark_by_regime.csv"), index=False
    )

    print("\n" + "-" * 78)
    print(f"[Cross-Regime Strategy Evaluation — {len(seeds)} seeds x {len(bt_cfg.regimes)} regimes x {len(bt_cfg.strategies)} strategies]")
    print("-" * 78)
    display_cols = [
        "strategy",
        "total_pnl",
        "sharpe_ratio",
        "max_drawdown",
        "fill_rate",
        "spread_capture",
        "adverse_selection_markout",
        "max_abs_inventory",
        "mm_trade_count",
    ]
    print(suite.summary_by_strategy_df[display_cols].to_string(index=False))

    print("\n[Regime-Wise Strategy Breakdown]")
    regime_cols = [
        "regime",
        "strategy",
        "total_pnl",
        "sharpe_ratio",
        "max_drawdown",
        "adverse_selection_markout",
        "max_abs_inventory",
    ]
    print(suite.summary_by_regime_df[regime_cols].to_string(index=False))
    print(f"\nExported run telemetry and benchmark CSV files to: {os.path.abspath(output_dir)}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=PROJECT_TITLE)
    parser.add_argument("--steps", type=int, default=350, help="Steps per simulation run")
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=[42, 101, 202, 303, 404],
        help="Random seeds for paired backtests",
    )
    parser.add_argument("--output-dir", type=str, default="outputs", help="Directory for output CSVs")
    return parser.parse_args()


def main() -> None:
    t0 = time.perf_counter()
    args = parse_args()
    run_sample_episode(steps=args.steps, seed=args.seeds[0], output_dir=args.output_dir)
    run_benchmark_suite(steps=args.steps, seeds=args.seeds, output_dir=args.output_dir)
    elapsed = time.perf_counter() - t0
    print(f"\nEnd-to-end execution completed in {elapsed:.2f}s.")


if __name__ == "__main__":
    main()
