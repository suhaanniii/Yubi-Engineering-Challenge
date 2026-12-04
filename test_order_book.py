"""Tests for OrderBook matching, price-time priority, partial fills, microprice, and OBI."""

import pytest

from src.config import OrderStatus, OrderType, Side
from src.order_book import OrderBook


def test_price_time_priority_and_partial_fills():
    book = OrderBook(tick_size=0.01)
    o1, _ = book.submit_order("B1", "USER1", Side.BUY, OrderType.LIMIT, quantity=10.0, price=99.90, timestamp=1)
    o2, _ = book.submit_order("B2", "USER2", Side.BUY, OrderType.LIMIT, quantity=10.0, price=99.90, timestamp=2)
    o3, _ = book.submit_order("B3", "USER3", Side.BUY, OrderType.LIMIT, quantity=5.0, price=100.00, timestamp=3)

    # Higher price B3 fills first, then earlier timestamp B1
    _, trades = book.submit_order("S1", "TAKER", Side.SELL, OrderType.MARKET, quantity=12.0, timestamp=4)
    assert len(trades) == 2
    assert trades[0].maker_order_id == "B3"
    assert trades[0].quantity == pytest.approx(5.0)
    assert trades[1].maker_order_id == "B1"
    assert trades[1].quantity == pytest.approx(7.0)

    assert o3.status == OrderStatus.FILLED
    assert o1.status == OrderStatus.PARTIAL
    assert o1.filled_quantity == pytest.approx(7.0)
    assert o1.remaining_quantity == pytest.approx(3.0)
    assert o2.status == OrderStatus.OPEN


def test_cancelled_order_never_executes():
    book = OrderBook(tick_size=0.01)
    order, _ = book.submit_order("A1", "MM", Side.SELL, OrderType.LIMIT, quantity=10.0, price=100.10, timestamp=1)
    assert book.cancel_order("A1") is True
    assert order.status == OrderStatus.CANCELLED
    assert order.remaining_quantity == 0.0

    _, trades = book.submit_order("B1", "TAKER", Side.BUY, OrderType.MARKET, quantity=10.0, timestamp=2)
    assert trades == []
    assert order.filled_quantity == 0.0


def test_microprice_obi_and_queue_position():
    book = OrderBook(tick_size=0.01)
    book.submit_order("B1", "LP1", Side.BUY, OrderType.LIMIT, quantity=30.0, price=100.00, timestamp=1)
    book.submit_order("B2", "MM", Side.BUY, OrderType.LIMIT, quantity=10.0, price=100.00, timestamp=2)
    book.submit_order("A1", "LP2", Side.SELL, OrderType.LIMIT, quantity=10.0, price=100.10, timestamp=3)

    assert book.best_bid() == pytest.approx(100.00)
    assert book.best_ask() == pytest.approx(100.10)
    assert book.mid_price() == pytest.approx(100.05)

    # Microprice tilts toward ask when bid depth > ask depth
    micro = book.microprice()
    assert micro is not None and micro > 100.05

    obi = book.order_book_imbalance(levels=1)
    assert obi == pytest.approx((40.0 - 10.0) / 50.0)
    assert book.queue_position_ahead("B2") == pytest.approx(30.0)
