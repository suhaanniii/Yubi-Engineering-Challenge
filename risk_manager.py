"""Pre-trade risk validation and real-time portfolio circuit-breaker enforcement."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional

from src.config import RiskConfig, Side


EPS = 1e-9


@dataclass
class RiskState:
    """Snapshot of portfolio risk, exposure, P&L, and circuit-breaker status."""

    inventory: float = 0.0
    cash: float = 0.0
    realized_pnl: float = 0.0
    unrealized_pnl: float = 0.0
    total_pnl: float = 0.0
    peak_pnl: float = 0.0
    drawdown: float = 0.0
    notional_exposure: float = 0.0
    emergency_stop: bool = False
    stop_reason: Optional[str] = None
    violations: List[str] = field(default_factory=list)


@dataclass(frozen=True)
class RiskCheckResult:
    """Result of pre-trade risk validation."""

    approved: bool
    reason: str
    adjusted_quantity: float = 0.0


class RiskManager:
    """
    Enforces hard pre-trade and portfolio-level risk controls:
      - Emergency stop circuit breaker (blocks all new submissions)
      - Maximum order size limit
      - Worst-case inventory limit (current inventory + same-side open orders)
      - Maximum notional exposure limit
      - Maximum cumulative loss limit (triggers emergency stop)
      - Volatility circuit breaker
      - Logical price/quote validation
    """

    def __init__(self, config: RiskConfig, initial_cash: float = 100000.0) -> None:
        self.config = config
        self.initial_cash = initial_cash
        self.state = RiskState(cash=initial_cash)

    def trigger_emergency_stop(self, reason: str) -> None:
        """Activate emergency stop, blocking all new order submissions."""
        if not self.state.emergency_stop:
            self.state.emergency_stop = True
            self.state.stop_reason = reason
            self.state.violations.append(reason)

    def reset_emergency_stop(self) -> None:
        """Clear emergency stop manually."""
        self.state.emergency_stop = False
        self.state.stop_reason = None

    def update_metrics(
        self,
        inventory: float,
        cash: float,
        realized_pnl: float,
        unrealized_pnl: float,
        mid_price: float,
        volatility: float,
    ) -> RiskState:
        """Update live risk state and check loss and volatility limits."""
        total_pnl = realized_pnl + unrealized_pnl
        self.state.inventory = inventory
        self.state.cash = cash
        self.state.realized_pnl = realized_pnl
        self.state.unrealized_pnl = unrealized_pnl
        self.state.total_pnl = total_pnl
        self.state.peak_pnl = max(self.state.peak_pnl, total_pnl)
        self.state.drawdown = max(0.0, self.state.peak_pnl - total_pnl)
        self.state.notional_exposure = abs(inventory) * max(0.0, mid_price)

        if total_pnl <= -self.config.max_loss:
            self.trigger_emergency_stop(
                f"MAX_LOSS_BREACHED: total_pnl={total_pnl:.2f} <= -{self.config.max_loss:.2f}"
            )

        return self.state

    def is_volatility_halted(self, volatility: float) -> bool:
        """Return True if market volatility exceeds configured threshold."""
        if not math.isfinite(volatility):
            return True
        return volatility > self.config.max_volatility_threshold

    def validate_order(
        self,
        side: Side,
        quantity: float,
        price: Optional[float],
        current_inventory: float,
        pending_buy_qty: float = 0.0,
        pending_sell_qty: float = 0.0,
        open_order_count: int = 0,
        reference_price: float = 100.0,
        volatility: float = 0.0,
    ) -> RiskCheckResult:
        """Validate an order strictly against all risk invariants prior to submission."""
        if self.state.emergency_stop:
            return RiskCheckResult(False, f"EMERGENCY_STOP_ACTIVE: {self.state.stop_reason}")

        if self.is_volatility_halted(volatility):
            return RiskCheckResult(
                False,
                f"VOLATILITY_CIRCUIT_BREAKER: vol={volatility:.5f} > {self.config.max_volatility_threshold:.5f}",
            )

        if not math.isfinite(quantity) or quantity <= EPS:
            return RiskCheckResult(False, "INVALID_QUANTITY")

        if price is not None and (not math.isfinite(price) or price <= 0.0):
            return RiskCheckResult(False, "INVALID_PRICE")

        if open_order_count >= self.config.max_open_orders:
            return RiskCheckResult(False, "MAX_OPEN_ORDERS_REACHED")

        if quantity > self.config.max_order_size + EPS:
            return RiskCheckResult(
                False,
                f"MAX_ORDER_SIZE_EXCEEDED: {quantity:.2f} > {self.config.max_order_size:.2f}",
            )

        # Worst-case inventory limit including pending open orders on same side
        if side == Side.BUY:
            worst_case_inv = current_inventory + pending_buy_qty + quantity
            if worst_case_inv > self.config.max_inventory + EPS:
                return RiskCheckResult(
                    False,
                    f"MAX_LONG_INVENTORY_EXCEEDED: worst_case={worst_case_inv:.2f} > {self.config.max_inventory:.2f}",
                )
        else:
            worst_case_inv = current_inventory - pending_sell_qty - quantity
            if worst_case_inv < -self.config.max_inventory - EPS:
                return RiskCheckResult(
                    False,
                    f"MAX_SHORT_INVENTORY_EXCEEDED: worst_case={worst_case_inv:.2f} < -{self.config.max_inventory:.2f}",
                )

        # Notional exposure limit
        eval_price = price if (price is not None and price > 0) else reference_price
        if not math.isfinite(eval_price) or eval_price <= 0:
            return RiskCheckResult(False, "INVALID_REFERENCE_PRICE")

        worst_abs_inv = max(abs(current_inventory), abs(worst_case_inv))
        projected_notional = worst_abs_inv * eval_price
        if projected_notional > self.config.max_notional_exposure + EPS:
            return RiskCheckResult(
                False,
                f"MAX_NOTIONAL_EXCEEDED: {projected_notional:.2f} > {self.config.max_notional_exposure:.2f}",
            )

        return RiskCheckResult(True, "APPROVED", adjusted_quantity=quantity)

    @staticmethod
    def validate_quote_pair(bid_price: Optional[float], ask_price: Optional[float]) -> bool:
        """Ensure two-sided quotes are logically ordered (bid < ask) and positive finite."""
        if bid_price is not None:
            if not math.isfinite(bid_price) or bid_price <= 0.0:
                return False
        if ask_price is not None:
            if not math.isfinite(ask_price) or ask_price <= 0.0:
                return False
        if bid_price is not None and ask_price is not None:
            if bid_price >= ask_price:
                return False
        return True
