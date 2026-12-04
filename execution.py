"""Order execution lifecycle manager with risk gating, deduplication, and mark-to-market accounting."""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Dict, List, Optional, Set

from src.config import OrderStatus, OrderType, Side
from src.order_book import EPS, Order, OrderBook, Trade
from src.risk_manager import RiskCheckResult, RiskManager


@dataclass(frozen=True)
class ExecutionReport:
    """Summary of an execution event processed by the execution engine."""

    order_id: str
    trade_id: str
    side: Side
    price: float
    quantity: float
    fee: float
    timestamp: int
    status: OrderStatus


class ExecutionEngine:
    """
    Manages the market maker's order lifecycle, execution accounting, and risk checks.

    Guarantees:
      - Pre-trade risk validation is executed before every order submission.
      - Duplicate trade IDs are idempotently ignored (no double counting).
      - Cash, inventory, average cost, realized P&L, and unrealized P&L satisfy:
            cash + inventory * mid - initial_cash == realized_pnl + unrealized_pnl
      - Cancelled orders are tracked and cannot receive subsequent fills.
    """

    def __init__(
        self,
        owner: str,
        order_book: OrderBook,
        risk_manager: RiskManager,
        initial_cash: float = 100000.0,
    ) -> None:
        self.owner = owner
        self.order_book = order_book
        self.risk_manager = risk_manager
        self.initial_cash = float(initial_cash)

        self._lock = threading.RLock()
        self._order_seq: int = 0

        # Portfolio accounting state
        self.cash: float = float(initial_cash)
        self.inventory: float = 0.0
        self.avg_entry_price: float = 0.0
        self.realized_pnl: float = 0.0
        self.total_fees: float = 0.0

        # Order & execution tracking
        self.submitted_orders: Dict[str, Order] = {}
        self.cancelled_order_ids: Set[str] = set()
        self.processed_trade_ids: Set[str] = set()
        self.execution_reports: List[ExecutionReport] = []
        self.rejected_count: int = 0
        self.submitted_count: int = 0

    def _next_order_id(self, step: int) -> str:
        self._order_seq += 1
        return f"{self.owner}-{step}-{self._order_seq}"

    def pending_quantities(self) -> tuple[float, float, int]:
        """Return (pending_buy_qty, pending_sell_qty, open_order_count)."""
        with self._lock:
            pending_buy = 0.0
            pending_sell = 0.0
            open_count = 0
            for order in self.submitted_orders.values():
                if order.status.is_active and order.order_id not in self.cancelled_order_ids:
                    open_count += 1
                    if order.side == Side.BUY:
                        pending_buy += order.remaining_quantity
                    else:
                        pending_sell += order.remaining_quantity
            return pending_buy, pending_sell, open_count

    def submit_order(
        self,
        side: Side,
        quantity: float,
        price: Optional[float],
        order_type: OrderType = OrderType.LIMIT,
        step: int = 0,
        reference_price: float = 100.0,
        volatility: float = 0.0,
    ) -> tuple[Optional[Order], RiskCheckResult]:
        """Validate risk limits and submit an order to the order book."""
        with self._lock:
            pending_buy, pending_sell, open_count = self.pending_quantities()
            check = self.risk_manager.validate_order(
                side=side,
                quantity=quantity,
                price=price,
                current_inventory=self.inventory,
                pending_buy_qty=pending_buy,
                pending_sell_qty=pending_sell,
                open_order_count=open_count,
                reference_price=reference_price,
                volatility=volatility,
            )
            if not check.approved:
                self.rejected_count += 1
                return None, check

            order_id = self._next_order_id(step)
            order, trades = self.order_book.submit_order(
                order_id=order_id,
                owner=self.owner,
                side=side,
                order_type=order_type,
                quantity=check.adjusted_quantity,
                price=price,
                timestamp=step,
            )
            self.submitted_orders[order_id] = order
            self.submitted_count += 1

            for tr in trades:
                self.process_trade(tr)

            return order, check

    def cancel_order(self, order_id: str) -> bool:
        """Cancel an active order and record it to prevent future execution."""
        with self._lock:
            success = self.order_book.cancel_order(order_id)
            if success:
                self.cancelled_order_ids.add(order_id)
            return success

    def cancel_all_orders(self) -> int:
        """Cancel all active orders owned by this execution engine."""
        with self._lock:
            active_ids = [
                oid
                for oid, order in self.submitted_orders.items()
                if order.status.is_active and oid not in self.cancelled_order_ids
            ]
            cancelled = 0
            for oid in active_ids:
                if self.cancel_order(oid):
                    cancelled += 1
            return cancelled

    def process_trade(self, trade: Trade) -> bool:
        """
        Process a trade affecting this engine's orders.

        Enforces duplicate execution protection and rejects fills referencing
        already-cancelled orders. Returns True if applied.
        """
        with self._lock:
            if trade.trade_id in self.processed_trade_ids:
                return False

            if trade.maker_owner == self.owner:
                order_id = trade.maker_order_id
                side = trade.aggressor_side.opposite()
                fee = trade.maker_fee
            elif trade.taker_owner == self.owner:
                order_id = trade.taker_order_id
                side = trade.aggressor_side
                fee = trade.taker_fee
            else:
                return False

            if order_id in self.cancelled_order_ids:
                raise RuntimeError(f"Invariant violation: cancelled order {order_id} received trade {trade.trade_id}")

            order = self.submitted_orders.get(order_id)
            if order is not None and order.filled_quantity > order.quantity + EPS:
                raise RuntimeError(
                    f"Invariant violation: filled_quantity {order.filled_quantity} > quantity {order.quantity}"
                )

            self.processed_trade_ids.add(trade.trade_id)
            self._apply_fill_accounting(side=side, price=trade.price, qty=trade.quantity, fee=fee)

            status = order.status if order is not None else OrderStatus.FILLED
            self.execution_reports.append(
                ExecutionReport(
                    order_id=order_id,
                    trade_id=trade.trade_id,
                    side=side,
                    price=trade.price,
                    quantity=trade.quantity,
                    fee=fee,
                    timestamp=trade.timestamp,
                    status=status,
                )
            )
            return True

    def _apply_fill_accounting(self, side: Side, price: float, qty: float, fee: float) -> None:
        """Update cash, inventory, average cost, and realized P&L consistently."""
        signed_qty = qty if side == Side.BUY else -qty

        # Cash update (always deduct positive fee)
        if side == Side.BUY:
            self.cash -= price * qty + fee
        else:
            self.cash += price * qty - fee
        self.total_fees += fee

        old_inv = self.inventory
        new_inv = old_inv + signed_qty

        # Realize P&L on closing portion and update average entry price
        if abs(old_inv) <= EPS:
            self.avg_entry_price = price if abs(new_inv) > EPS else 0.0
        elif (old_inv > 0 and signed_qty > 0) or (old_inv < 0 and signed_qty < 0):
            # Increasing existing position
            total_abs = abs(old_inv) + qty
            self.avg_entry_price = (
                abs(old_inv) * self.avg_entry_price + qty * price
            ) / total_abs
        else:
            # Reducing, closing, or flipping position
            closed_qty = min(abs(old_inv), qty)
            if old_inv > 0:
                self.realized_pnl += closed_qty * (price - self.avg_entry_price)
            else:
                self.realized_pnl += closed_qty * (self.avg_entry_price - price)

            if abs(new_inv) <= EPS:
                self.avg_entry_price = 0.0
                new_inv = 0.0
            elif (old_inv > 0 and new_inv < 0) or (old_inv < 0 and new_inv > 0):
                # Position flipped direction; remaining inventory opened at fill price
                self.avg_entry_price = price

        # Net fees directly from realized P&L so realized + unrealized == mark-to-market total P&L
        self.realized_pnl -= fee
        self.inventory = new_inv

    def unrealized_pnl(self, mark_price: float) -> float:
        """Compute mark-to-market unrealized P&L at `mark_price`."""
        with self._lock:
            if abs(self.inventory) <= EPS:
                return 0.0
            return self.inventory * (mark_price - self.avg_entry_price)

    def total_pnl(self, mark_price: float) -> float:
        """Compute exact mark-to-market total P&L relative to initial cash."""
        with self._lock:
            return (self.cash + self.inventory * mark_price) - self.initial_cash
