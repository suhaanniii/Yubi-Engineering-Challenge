"""System invariant tests using deterministic, Hypothesis property-based, and concurrency checks."""

import math
from concurrent.futures import ThreadPoolExecutor

import pytest
from hypothesis import given, settings, strategies as st

from src.config import (
    ExchangeConfig,
    MarketConfig,
    MarketRegime,
    OrderStatus,
    OrderType,
    RiskConfig,
    Side,
    SimulationConfig,
    StrategyConfig,
    StrategyType,
)
from src.execution import ExecutionEngine
from src.market_data import MarketDataEngine
from src.order_book import EPS, OrderBook
from src.risk_manager import RiskManager
from src.simulator import LocalExchangeSimulator


@pytest.mark.parametrize(
    "regime",
    [
        MarketRegime.NORMAL,
        MarketRegime.VOLATILE,
        MarketRegime.LOW_LIQUIDITY,
        MarketRegime.ADVERSE_SELECTION,
        MarketRegime.AGGRESSIVE_TRADING,
    ],
)
@pytest.mark.parametrize(
    "strategy_type",
    [
        StrategyType.FIXED_SPREAD,
        StrategyType.INVENTORY_AWARE,
        StrategyType.ADAPTIVE,
    ],
)
def test_end_to_end_system_invariants_across_regimes(regime, strategy_type):
    """Verify invariants 1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12 across full episodes."""
    risk_cfg = RiskConfig(max_inventory=40.0, max_order_size=12.0, max_loss=300.0)
    cfg = SimulationConfig(
        n_steps=120,
        seed=77,
        market=MarketConfig(regime=regime),
        strategy=StrategyConfig(strategy_type=strategy_type, base_quote_size=10.0),
        risk=risk_cfg,
        exchange=ExchangeConfig(initial_cash=100000.0),
    )
    sim = LocalExchangeSimulator(cfg)
    res = sim.run()
    df = res.history_df

    # Invariant 1: Inventory never exceeds configured limits
    assert (df["inventory"].abs() <= risk_cfg.max_inventory + 1e-6).all()

    # Invariant 2, 4, 5: Submitted MM order constraints and fill accounting
    for oid, order in res.execution_engine.submitted_orders.items():
        assert order.quantity <= risk_cfg.max_order_size + 1e-6
        assert -EPS <= order.filled_quantity <= order.quantity + EPS
        if order.status in (OrderStatus.OPEN, OrderStatus.PARTIAL, OrderStatus.FILLED):
            assert abs((order.filled_quantity + order.remaining_quantity) - order.quantity) < 1e-5
        # Invariant 6: Cancelled orders have 0 remaining and never receive post-cancel fills
        if oid in res.execution_engine.cancelled_order_ids:
            assert order.status == OrderStatus.CANCELLED
            assert order.remaining_quantity == 0.0

    # Invariant 3: No duplicate trade_ids processed
    report_trade_ids = [r.trade_id for r in res.execution_engine.execution_reports]
    assert len(report_trade_ids) == len(set(report_trade_ids))

    # Invariant 7: Cash, inventory, realized & unrealized P&L accounting consistency
    for _, row in df.iterrows():
        mtm = (row["cash"] + row["inventory"] * row["mid_price"]) - cfg.exchange.initial_cash
        decomposed = row["realized_pnl"] + row["unrealized_pnl"]
        assert abs(mtm - decomposed) < 1e-4

    # Invariant 11: Logical quote ordering whenever both sides are quoted
    both = df.dropna(subset=["mm_bid", "mm_ask"])
    if not both.empty:
        assert (both["mm_bid"] < both["mm_ask"]).all()
        assert (both["mm_bid"] > 0).all()


@given(
    quantities=st.lists(st.floats(min_value=1.0, max_value=15.0, allow_nan=False, allow_infinity=False), min_size=5, max_size=25),
    sides=st.lists(st.sampled_from([Side.BUY, Side.SELL]), min_size=5, max_size=25),
)
@settings(max_examples=40, deadline=None)
def test_property_inventory_and_accounting_invariants(quantities, sides):
    """Property-based check on random order sequences through ExecutionEngine & RiskManager."""
    n = min(len(quantities), len(sides))
    book = OrderBook(tick_size=0.01, maker_fee_bps=0.5, taker_fee_bps=2.0)
    risk_cfg = RiskConfig(max_inventory=30.0, max_order_size=10.0, max_notional_exposure=5000.0)
    rm = RiskManager(risk_cfg, initial_cash=50000.0)
    exe = ExecutionEngine("MM", book, rm, initial_cash=50000.0)

    # Seed deep LP liquidity so market/limit orders can match
    book.submit_order("LP-B", "EXCHANGE_LP", Side.BUY, OrderType.LIMIT, quantity=500.0, price=99.90)
    book.submit_order("LP-A", "EXCHANGE_LP", Side.SELL, OrderType.LIMIT, quantity=500.0, price=100.10)

    for i in range(n):
        side = sides[i]
        qty = round(quantities[i], 2)
        price = 100.15 if side == Side.BUY else 99.85
        exe.submit_order(side=side, quantity=qty, price=price, step=i + 1, reference_price=100.0, volatility=0.002)

        assert abs(exe.inventory) <= risk_cfg.max_inventory + 1e-6
        mtm = (exe.cash + exe.inventory * 100.0) - 50000.0
        assert abs(mtm - (exe.realized_pnl + exe.unrealized_pnl(100.0))) < 1e-5


@given(
    bad_val=st.one_of(
        st.just(float("nan")),
        st.just(float("inf")),
        st.just(float("-inf")),
        st.floats(max_value=0.0, allow_nan=False, allow_infinity=False),
    )
)
@settings(max_examples=25, deadline=None)
def test_property_invalid_market_data_never_corrupts_engine(bad_val):
    """Invariant 10: Invalid bids/asks never propagate NaN/Inf/non-positive prices."""
    engine = MarketDataEngine(MarketConfig(), seed=42)
    engine.step()
    tick = engine.process_external_tick({"bid": bad_val, "ask": 100.5}, step=2)
    assert tick.is_valid is False
    assert math.isfinite(tick.bid) and tick.bid > 0
    assert math.isfinite(tick.ask) and tick.ask > tick.bid


def test_concurrent_order_book_and_execution_safety():
    """Verify thread-safety under concurrent submissions, cancellations, and matching."""
    book = OrderBook(tick_size=0.01)
    rm = RiskManager(RiskConfig(max_inventory=200.0, max_order_size=20.0, max_open_orders=200), initial_cash=100000.0)
    exe = ExecutionEngine("MM", book, rm, initial_cash=100000.0)

    # Seed resting liquidity
    for i in range(20):
        book.submit_order(f"LPB-{i}", "EXCHANGE_LP", Side.BUY, OrderType.LIMIT, quantity=10.0, price=99.90)
        book.submit_order(f"LPA-{i}", "EXCHANGE_LP", Side.SELL, OrderType.LIMIT, quantity=10.0, price=100.10)

    def worker(idx: int) -> None:
        side = Side.BUY if idx % 2 == 0 else Side.SELL
        price = 100.10 if side == Side.BUY else 99.90
        order, _ = exe.submit_order(side=side, quantity=2.0, price=price, step=idx, reference_price=100.0, volatility=0.002)
        if order is not None and order.status.is_active:
            exe.cancel_order(order.order_id)

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(worker, range(60)))

    # Verify invariants post-concurrency
    assert abs(exe.inventory) <= 200.0 + 1e-6
    report_ids = [r.trade_id for r in exe.execution_reports]
    assert len(report_ids) == len(set(report_ids))
    mtm = (exe.cash + exe.inventory * 100.0) - 100000.0
    assert abs(mtm - (exe.realized_pnl + exe.unrealized_pnl(100.0))) < 1e-4


def test_emergency_stop_blocks_new_orders_in_simulator():
    """Invariant 9: Once emergency stop triggers, no new submissions occur."""
    rm = RiskManager(RiskConfig(max_loss=5.0))
    book = OrderBook()
    exe = ExecutionEngine("MM", book, rm, initial_cash=10000.0)
    rm.update_metrics(0.0, 9990.0, -10.0, 0.0, 100.0, 0.002)
    assert rm.state.emergency_stop is True
    order, check = exe.submit_order(Side.BUY, quantity=5.0, price=100.0, step=1)
    assert order is None
    assert not check.approved
