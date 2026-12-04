"""Performance analytics computed strictly from simulation telemetry and trade logs."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict

import numpy as np

from src.config import Side
from src.simulator import LocalExchangeSimulator, SimulationResult


@dataclass(frozen=True)
class PerformanceMetrics:
    """Comprehensive execution, risk, and profitability metrics for a simulation run."""

    strategy_name: str
    regime: str
    seed: int
    total_pnl: float
    realized_pnl: float
    unrealized_pnl: float
    sharpe_ratio: float
    sortino_ratio: float
    max_drawdown: float
    max_drawdown_pct: float
    fill_rate: float
    spread_capture: float
    adverse_selection_markout: float
    avg_abs_inventory: float
    max_abs_inventory: float
    transaction_costs: float
    trade_count: int
    mm_trade_count: int
    mm_volume: float
    total_market_volume: float
    pnl_per_trade: float
    halt_rate: float
    emergency_stopped: bool

    def to_dict(self) -> Dict[str, object]:
        return {
            "strategy": self.strategy_name,
            "regime": self.regime,
            "seed": self.seed,
            "total_pnl": self.total_pnl,
            "realized_pnl": self.realized_pnl,
            "unrealized_pnl": self.unrealized_pnl,
            "sharpe_ratio": self.sharpe_ratio,
            "sortino_ratio": self.sortino_ratio,
            "max_drawdown": self.max_drawdown,
            "max_drawdown_pct": self.max_drawdown_pct,
            "fill_rate": self.fill_rate,
            "spread_capture": self.spread_capture,
            "adverse_selection_markout": self.adverse_selection_markout,
            "avg_abs_inventory": self.avg_abs_inventory,
            "max_abs_inventory": self.max_abs_inventory,
            "transaction_costs": self.transaction_costs,
            "trade_count": self.trade_count,
            "mm_trade_count": self.mm_trade_count,
            "mm_volume": self.mm_volume,
            "total_market_volume": self.total_market_volume,
            "pnl_per_trade": self.pnl_per_trade,
            "halt_rate": self.halt_rate,
            "emergency_stopped": self.emergency_stopped,
        }


def compute_performance_metrics(result: SimulationResult) -> PerformanceMetrics:
    """Calculate actual quantitative performance analytics from a SimulationResult."""
    df = result.history_df
    if df.empty:
        return PerformanceMetrics(
            strategy_name=result.strategy_name,
            regime=result.config.market.regime.value,
            seed=result.config.seed,
            total_pnl=0.0,
            realized_pnl=0.0,
            unrealized_pnl=0.0,
            sharpe_ratio=0.0,
            sortino_ratio=0.0,
            max_drawdown=0.0,
            max_drawdown_pct=0.0,
            fill_rate=0.0,
            spread_capture=0.0,
            adverse_selection_markout=0.0,
            avg_abs_inventory=0.0,
            max_abs_inventory=0.0,
            transaction_costs=0.0,
            trade_count=0,
            mm_trade_count=0,
            mm_volume=0.0,
            total_market_volume=0.0,
            pnl_per_trade=0.0,
            halt_rate=0.0,
            emergency_stopped=result.emergency_stopped,
        )

    total_pnl = float(df["total_pnl"].iloc[-1])
    realized_pnl = float(df["realized_pnl"].iloc[-1])
    unrealized_pnl = float(df["unrealized_pnl"].iloc[-1])
    transaction_costs = float(df["total_fees"].iloc[-1])

    # Step-level P&L increments for Sharpe & Sortino (scaled by sqrt(N_steps))
    pnl_series = df["total_pnl"].to_numpy(dtype=float)
    step_diffs = np.diff(np.insert(pnl_series, 0, 0.0))
    mean_diff = float(np.mean(step_diffs))
    std_diff = float(np.std(step_diffs, ddof=1)) if len(step_diffs) > 1 else 0.0
    scale = math.sqrt(len(step_diffs))
    sharpe = (mean_diff / std_diff) * scale if std_diff > 1e-12 else 0.0

    downside = step_diffs[step_diffs < 0.0]
    down_std = float(np.sqrt(np.mean(downside ** 2))) if len(downside) > 0 else 0.0
    sortino = (mean_diff / down_std) * scale if down_std > 1e-12 else sharpe

    # Drawdown from cumulative peak P&L
    max_drawdown = float(df["drawdown"].max())
    initial_cash = max(1.0, result.config.exchange.initial_cash)
    max_drawdown_pct = (max_drawdown / initial_cash) * 100.0

    # Inventory statistics
    abs_inv = np.abs(df["inventory"].to_numpy(dtype=float))
    avg_abs_inv = float(np.mean(abs_inv))
    max_abs_inv = float(np.max(abs_inv))

    # Execution & spread capture statistics
    mm_owner = LocalExchangeSimulator.MM_OWNER
    mid_col = "pre_trade_mid" if "pre_trade_mid" in df.columns else "mid_price"
    mid_by_step = dict(zip(df["step"].astype(int), df[mid_col].astype(float)))

    mm_trades = [
        tr for tr in result.trades if tr.maker_owner == mm_owner or tr.taker_owner == mm_owner
    ]
    mm_trade_count = len(mm_trades)
    mm_volume = float(sum(tr.quantity for tr in mm_trades))
    total_market_volume = float(sum(tr.quantity for tr in result.trades))

    weighted_capture = 0.0
    if mm_volume > 1e-9:
        for tr in mm_trades:
            mid = mid_by_step.get(tr.step, tr.price)
            mm_side = tr.aggressor_side.opposite() if tr.maker_owner == mm_owner else tr.aggressor_side
            edge = (mid - tr.price) if mm_side == Side.BUY else (tr.price - mid)
            weighted_capture += edge * tr.quantity
        spread_capture = weighted_capture / mm_volume
    else:
        spread_capture = 0.0

    # Adverse-selection markout across matured fills
    markouts = result.toxicity_detector.completed_markouts
    avg_markout = float(np.mean(markouts)) if markouts else 0.0

    fill_rate = (
        min(1.0, result.mm_filled_orders / result.mm_submitted_sides)
        if result.mm_submitted_sides > 0
        else 0.0
    )
    pnl_per_trade = (total_pnl / mm_trade_count) if mm_trade_count > 0 else 0.0
    halt_rate = float(df["halted"].mean())

    return PerformanceMetrics(
        strategy_name=result.strategy_name,
        regime=result.config.market.regime.value,
        seed=result.config.seed,
        total_pnl=round(total_pnl, 4),
        realized_pnl=round(realized_pnl, 4),
        unrealized_pnl=round(unrealized_pnl, 4),
        sharpe_ratio=round(sharpe, 4),
        sortino_ratio=round(sortino, 4),
        max_drawdown=round(max_drawdown, 4),
        max_drawdown_pct=round(max_drawdown_pct, 4),
        fill_rate=round(fill_rate, 4),
        spread_capture=round(spread_capture, 6),
        adverse_selection_markout=round(avg_markout, 6),
        avg_abs_inventory=round(avg_abs_inv, 4),
        max_abs_inventory=round(max_abs_inv, 4),
        transaction_costs=round(transaction_costs, 4),
        trade_count=len(result.trades),
        mm_trade_count=mm_trade_count,
        mm_volume=round(mm_volume, 2),
        total_market_volume=round(total_market_volume, 2),
        pnl_per_trade=round(pnl_per_trade, 4),
        halt_rate=round(halt_rate, 4),
        emergency_stopped=result.emergency_stopped,
    )
