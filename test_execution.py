"""Tests for ExecutionEngine accounting, duplicate protection, and cancellation safety."""

import pytest

from src.config import OrderStatus, OrderType, RiskConfig, Side
from src.execution import ExecutionEngine
from src.order_book import OrderBook, Trade
from src.risk_manager import RiskManager


def test_execution_accounting_identity_across_flips_and_fees():
    book = OrderBook(tick_size=0.01, maker_fee_bps=1.0, taker_fee_bps=2.0)
    rm = RiskManager(RiskConfig(max_inventory=100.0, max_order_size=50.0), initial_cash=10000.0)
    exe = ExecutionEngine("MM", book, rm, initial_cash=10000.0)

    # Rest a BUY 10 @ 100.00 and fill via taker
    b_ord, _ = exe.submit_order(Side.BUY, quantity=10.0, price=100.00, step=1)
    assert b_ord is not None
    _, trades1 = book.submit_order("T1", "TAKER", Side.SELL, OrderType.MARKET, quantity=10.0, timestamp=1)
    for tr in trades1:
        exe.process_trade(tr)

    assert exe.inventory == pytest.approx(10.0)
    mark = 100.50
    assert exe.cash + exe.inventory * mark - 10000.0 == pytest.approx(
        exe.realized_pnl + exe.unrealized_pnl(mark), abs=1e-6
    )

    # Flip short: sell 25 @ 100.50
    s_ord, _ = exe.submit_order(Side.SELL, quantity=25.0, price=100.50, step=2)
    assert s_ord is not None
    _, trades2 = book.submit_order("T2", "TAKER", Side.BUY, OrderType.MARKET, quantity=25.0, timestamp=2)
    for tr in trades2:
        exe.process_trade(tr)

    assert exe.inventory == pytest.approx(-15.0)
    mark2 = 99.80
    assert exe.cash + exe.inventory * mark2 - 10000.0 == pytest.approx(
        exe.realized_pnl + exe.unrealized_pnl(mark2), abs=1e-6
    )


def test_duplicate_trade_id_ignored_and_cancelled_order_protected():
    book = OrderBook(tick_size=0.01)
    rm = RiskManager(RiskConfig(), initial_cash=10000.0)
    exe = ExecutionEngine("MM", book, rm, initial_cash=10000.0)

    order, _ = exe.submit_order(Side.BUY, quantity=10.0, price=100.00, step=1)
    assert order is not None
    _, trades = book.submit_order("T1", "TAKER", Side.SELL, OrderType.MARKET, quantity=4.0, timestamp=1)
    assert len(trades) == 1
    assert exe.process_trade(trades[0]) is True
    # Duplicate trade_id must be ignored
    assert exe.process_trade(trades[0]) is False
    assert exe.inventory == pytest.approx(4.0)

    # Cancel remaining 6 units
    assert exe.cancel_order(order.order_id) is True
    assert order.status == OrderStatus.CANCELLED

    # Injecting a forged trade on a cancelled order must raise invariant violation
    forged = Trade(
        trade_id="FORGED-1",
        step=2,
        maker_order_id=order.order_id,
        taker_order_id="X",
        maker_owner="MM",
        taker_owner="TAKER",
        aggressor_side=Side.SELL,
        price=100.0,
        quantity=1.0,
        maker_fee=0.0,
        taker_fee=0.0,
        timestamp=2,
    )
    with pytest.raises(RuntimeError, match="cancelled order"):
        exe.process_trade(forged)
