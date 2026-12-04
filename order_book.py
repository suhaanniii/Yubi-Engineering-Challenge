"""Limit Order Book with price-time priority, microprice, OBI, and queue tracking."""

from __future__ import annotations

import math
import threading
from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, List, Optional, Tuple

from src.config import OrderStatus, OrderType, Side


EPS = 1e-9


@dataclass
class Order:
    """Represents a single limit or market order in the order book."""

    order_id: str
    owner: str
    side: Side
    order_type: OrderType
    price: Optional[float]
    quantity: float
    remaining_quantity: float
    filled_quantity: float = 0.0
    status: OrderStatus = OrderStatus.OPEN
    timestamp: int = 0
    sequence_id: int = 0

    def __post_init__(self) -> None:
        if not math.isfinite(self.quantity) or self.quantity <= 0:
            raise ValueError(f"Invalid order quantity: {self.quantity}")
        if self.order_type == OrderType.LIMIT:
            if self.price is None or not math.isfinite(self.price) or self.price <= 0:
                raise ValueError(f"Invalid limit order price: {self.price}")


@dataclass(frozen=True)
class BookLevel:
    """Aggregated price level snapshot."""

    price: float
    total_quantity: float
    order_count: int


@dataclass(frozen=True)
class Trade:
    """Executed fill record produced by matching an incoming order against a resting order."""

    trade_id: str
    step: int
    maker_order_id: str
    taker_order_id: str
    maker_owner: str
    taker_owner: str
    aggressor_side: Side
    price: float
    quantity: float
    maker_fee: float
    taker_fee: float
    timestamp: int


class OrderBook:
    """
    Thread-safe Limit Order Book implementing strict price-time priority.

    Invariant guarantees:
    - Filled quantity never exceeds submitted quantity (filled + remaining == quantity).
    - Cancelled orders are immediately removed from active levels and never fill afterward.
    - Price levels are maintained in strict FIFO queue order for queue-position realism.
    """

    def __init__(
        self,
        tick_size: float = 0.01,
        maker_fee_bps: float = 0.2,
        taker_fee_bps: float = 2.0,
    ) -> None:
        self.tick_size = tick_size
        self.maker_fee_bps = maker_fee_bps
        self.taker_fee_bps = taker_fee_bps
        self._lock = threading.RLock()

        # price -> deque of order_ids (FIFO price-time priority)
        self._bids: Dict[float, Deque[str]] = {}
        self._asks: Dict[float, Deque[str]] = {}
        self.orders: Dict[str, Order] = {}
        self.trades: List[Trade] = []

        self._seq_counter: int = 0
        self._trade_counter: int = 0

    def _norm_price(self, price: float) -> float:
        return round(round(price / self.tick_size) * self.tick_size, 6)

    def _next_seq(self) -> int:
        self._seq_counter += 1
        return self._seq_counter

    def _next_trade_id(self, step: int) -> str:
        self._trade_counter += 1
        return f"TRD-{step}-{self._trade_counter}"

    def _compute_fee(self, price: float, qty: float, bps: float) -> float:
        return round(price * qty * (bps / 10000.0), 8)

    def submit_order(
        self,
        order_id: str,
        owner: str,
        side: Side,
        order_type: OrderType,
        quantity: float,
        price: Optional[float] = None,
        timestamp: int = 0,
    ) -> Tuple[Order, List[Trade]]:
        """Submit a limit or market order and return updated order and resulting trades."""
        with self._lock:
            if order_id in self.orders:
                raise ValueError(f"Duplicate order_id: {order_id}")
            if not math.isfinite(quantity) or quantity <= EPS:
                raise ValueError(f"Order quantity must be positive finite: {quantity}")

            norm_price: Optional[float] = None
            if order_type == OrderType.LIMIT:
                if price is None or not math.isfinite(price) or price <= 0.0:
                    raise ValueError(f"Limit order requires positive finite price: {price}")
                norm_price = self._norm_price(price)
                if norm_price <= 0.0:
                    raise ValueError(f"Normalized price must be positive: {norm_price}")

            order = Order(
                order_id=order_id,
                owner=owner,
                side=side,
                order_type=order_type,
                price=norm_price,
                quantity=float(quantity),
                remaining_quantity=float(quantity),
                filled_quantity=0.0,
                status=OrderStatus.OPEN,
                timestamp=timestamp,
                sequence_id=self._next_seq(),
            )
            self.orders[order_id] = order

            trades = self._match_order(order, step=timestamp)

            if order.remaining_quantity <= EPS:
                order.remaining_quantity = 0.0
                order.filled_quantity = order.quantity
                order.status = OrderStatus.FILLED
            elif order_type == OrderType.MARKET:
                # Unfilled remainder of market order is cancelled (IOC semantics)
                order.status = (
                    OrderStatus.PARTIAL if order.filled_quantity > EPS else OrderStatus.CANCELLED
                )
                if order.filled_quantity > EPS:
                    # Market order partial means no more liquidity; finalize as CANCELLED remainder
                    order.status = OrderStatus.CANCELLED
                order.remaining_quantity = 0.0
            else:
                # Limit order rests remaining quantity on book
                assert norm_price is not None
                order.status = (
                    OrderStatus.PARTIAL if order.filled_quantity > EPS else OrderStatus.OPEN
                )
                book_side = self._bids if side == Side.BUY else self._asks
                book_side.setdefault(norm_price, deque()).append(order.order_id)

            return order, trades

    def _match_order(self, incoming: Order, step: int) -> List[Trade]:
        executed: List[Trade] = []
        opposite_book = self._asks if incoming.side == Side.BUY else self._bids

        while incoming.remaining_quantity > EPS and opposite_book:
            best_price = (
                min(opposite_book.keys())
                if incoming.side == Side.BUY
                else max(opposite_book.keys())
            )
            if incoming.order_type == OrderType.LIMIT:
                assert incoming.price is not None
                if incoming.side == Side.BUY and best_price > incoming.price + EPS:
                    break
                if incoming.side == Side.SELL and best_price < incoming.price - EPS:
                    break

            level_queue = opposite_book[best_price]
            while level_queue and incoming.remaining_quantity > EPS:
                maker_id = level_queue[0]
                maker = self.orders[maker_id]

                # Invariant 6: Cancelled or non-active orders must never execute
                if not maker.status.is_active or maker.remaining_quantity <= EPS:
                    level_queue.popleft()
                    continue

                # Self-trade prevention: cancel resting order if same non-LP owner
                if maker.owner == incoming.owner and maker.owner != "EXCHANGE_LP":
                    maker.status = OrderStatus.CANCELLED
                    maker.remaining_quantity = 0.0
                    level_queue.popleft()
                    continue

                fill_qty = min(incoming.remaining_quantity, maker.remaining_quantity)
                if fill_qty <= EPS:
                    break

                # Update quantities while preserving filled + remaining == quantity
                maker.filled_quantity = min(maker.quantity, maker.filled_quantity + fill_qty)
                maker.remaining_quantity = max(0.0, maker.quantity - maker.filled_quantity)
                if maker.remaining_quantity <= EPS:
                    maker.remaining_quantity = 0.0
                    maker.filled_quantity = maker.quantity
                    maker.status = OrderStatus.FILLED
                    level_queue.popleft()
                else:
                    maker.status = OrderStatus.PARTIAL

                incoming.filled_quantity = min(
                    incoming.quantity, incoming.filled_quantity + fill_qty
                )
                incoming.remaining_quantity = max(
                    0.0, incoming.quantity - incoming.filled_quantity
                )

                trade = Trade(
                    trade_id=self._next_trade_id(step),
                    step=step,
                    maker_order_id=maker.order_id,
                    taker_order_id=incoming.order_id,
                    maker_owner=maker.owner,
                    taker_owner=incoming.owner,
                    aggressor_side=incoming.side,
                    price=best_price,
                    quantity=fill_qty,
                    maker_fee=self._compute_fee(best_price, fill_qty, self.maker_fee_bps),
                    taker_fee=self._compute_fee(best_price, fill_qty, self.taker_fee_bps),
                    timestamp=step,
                )
                executed.append(trade)
                self.trades.append(trade)

            if not level_queue:
                del opposite_book[best_price]

        return executed

    def cancel_order(self, order_id: str) -> bool:
        """Cancel an active order and remove it from the book queue."""
        with self._lock:
            order = self.orders.get(order_id)
            if order is None or not order.status.is_active:
                return False

            order.status = OrderStatus.CANCELLED
            order.remaining_quantity = 0.0
            if order.price is not None:
                book_side = self._bids if order.side == Side.BUY else self._asks
                queue = book_side.get(order.price)
                if queue is not None:
                    try:
                        queue.remove(order_id)
                    except ValueError:
                        pass
                    if not queue:
                        del book_side[order.price]
            return True

    def cancel_owner_orders(self, owner: str) -> int:
        """Cancel all active orders belonging to a specific owner."""
        with self._lock:
            active_ids = [
                oid
                for oid, order in self.orders.items()
                if order.owner == owner and order.status.is_active
            ]
            cancelled = 0
            for oid in active_ids:
                if self.cancel_order(oid):
                    cancelled += 1
            return cancelled

    def best_bid(self) -> Optional[float]:
        with self._lock:
            return max(self._bids.keys()) if self._bids else None

    def best_ask(self) -> Optional[float]:
        with self._lock:
            return min(self._asks.keys()) if self._asks else None

    def mid_price(self) -> Optional[float]:
        with self._lock:
            bb = self.best_bid()
            ba = self.best_ask()
            if bb is not None and ba is not None:
                return round(0.5 * (bb + ba), 6)
            return bb if bb is not None else ba

    def spread(self) -> Optional[float]:
        with self._lock:
            bb = self.best_bid()
            ba = self.best_ask()
            if bb is not None and ba is not None:
                return round(ba - bb, 6)
            return None

    def depth(self, levels: int = 5) -> Tuple[List[BookLevel], List[BookLevel]]:
        """Return top `levels` aggregated bid and ask levels."""
        with self._lock:
            bid_prices = sorted(self._bids.keys(), reverse=True)[:levels]
            ask_prices = sorted(self._asks.keys())[:levels]

            bids: List[BookLevel] = []
            for p in bid_prices:
                q = self._bids[p]
                total_qty = sum(self.orders[oid].remaining_quantity for oid in q if self.orders[oid].status.is_active)
                if total_qty > EPS:
                    bids.append(BookLevel(price=p, total_quantity=round(total_qty, 6), order_count=len(q)))

            asks: List[BookLevel] = []
            for p in ask_prices:
                q = self._asks[p]
                total_qty = sum(self.orders[oid].remaining_quantity for oid in q if self.orders[oid].status.is_active)
                if total_qty > EPS:
                    asks.append(BookLevel(price=p, total_quantity=round(total_qty, 6), order_count=len(q)))

            return bids, asks

    def order_book_imbalance(self, levels: int = 3) -> float:
        """Compute multi-level Order Book Imbalance in [-1, 1]."""
        with self._lock:
            bids, asks = self.depth(levels=levels)
            bid_vol = sum(lvl.total_quantity for lvl in bids)
            ask_vol = sum(lvl.total_quantity for lvl in asks)
            denom = bid_vol + ask_vol
            if denom <= EPS:
                return 0.0
            return float((bid_vol - ask_vol) / denom)

    def microprice(self) -> Optional[float]:
        """
        Compute top-of-book volume-weighted microprice:
            P_micro = (P_ask * V_bid + P_bid * V_ask) / (V_bid + V_ask)
        """
        with self._lock:
            bids, asks = self.depth(levels=1)
            if not bids or not asks:
                return self.mid_price()
            v_bid = bids[0].total_quantity
            v_ask = asks[0].total_quantity
            denom = v_bid + v_ask
            if denom <= EPS:
                return self.mid_price()
            p_micro = (asks[0].price * v_bid + bids[0].price * v_ask) / denom
            return round(float(p_micro), 6)

    def queue_position_ahead(self, order_id: str) -> float:
        """Return total volume ahead of `order_id` at its price level."""
        with self._lock:
            order = self.orders.get(order_id)
            if order is None or not order.status.is_active or order.price is None:
                return 0.0
            book_side = self._bids if order.side == Side.BUY else self._asks
            queue = book_side.get(order.price)
            if not queue:
                return 0.0
            ahead = 0.0
            for oid in queue:
                if oid == order_id:
                    break
                other = self.orders[oid]
                if other.status.is_active:
                    ahead += other.remaining_quantity
            return round(ahead, 6)

    def get_active_orders(self, owner: Optional[str] = None) -> List[Order]:
        with self._lock:
            return [
                order
                for order in self.orders.values()
                if order.status.is_active and (owner is None or order.owner == owner)
            ]
