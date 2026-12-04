"""Tests for all five adversarial trading agents and ToxicityDetector."""

from src.adversarial_agents import (
    AdversarialTrader,
    AggressiveLiquidityTaker,
    InformedTrader,
    MomentumTrader,
    RandomTrader,
    build_adversarial_agents,
)
from src.config import MarketRegime, OrderType, Side
from src.market_data import MarketTick
from src.order_book import OrderBook, Trade
from src.toxicity import ToxicityDetector


def test_all_five_adversarial_agents_instantiated_and_distinct():
    agents = build_adversarial_agents(MarketRegime.ADVERSE_SELECTION, seed=42)
    types = {a.agent_type for a in agents}
    assert types == {
        "RandomTrader",
        "MomentumTrader",
        "InformedTrader",
        "AggressiveLiquidityTaker",
        "AdversarialTrader",
    }


def test_informed_trader_snipes_mispriced_quote():
    book = OrderBook(tick_size=0.01)
    book.submit_order("MM-ASK", "MARKET_MAKER", Side.SELL, OrderType.LIMIT, quantity=10.0, price=100.00)
    book.submit_order("MM-BID", "MARKET_MAKER", Side.BUY, OrderType.LIMIT, quantity=10.0, price=99.90)

    # True value jumps well above resting MM ask
    tick = MarketTick(
        step=1, timestamp=1.0, bid=99.95, ask=100.05, mid=100.00,
        last_price=100.00, volume=10.0, volatility=0.002, true_value=100.50,
        regime=MarketRegime.ADVERSE_SELECTION,
    )
    informed = InformedTrader(seed=1, activity_rate=1.0)
    intents = informed.generate_orders(1, tick, book, mm_bid=99.90, mm_ask=100.00, mm_inventory=0.0)
    assert len(intents) == 1
    assert intents[0].side == Side.BUY


def test_momentum_aggressive_and_adversarial_agents_generate_orders():
    book = OrderBook(tick_size=0.01)
    book.submit_order("LP-B", "EXCHANGE_LP", Side.BUY, OrderType.LIMIT, quantity=50.0, price=99.95)
    book.submit_order("LP-A", "EXCHANGE_LP", Side.SELL, OrderType.LIMIT, quantity=50.0, price=100.05)

    mom = MomentumTrader(seed=2, activity_rate=1.0)
    agg = AggressiveLiquidityTaker(seed=3, activity_rate=1.0)
    adv = AdversarialTrader(seed=4, activity_rate=1.0)
    rnd = RandomTrader(seed=5, activity_rate=1.0)

    for i in range(6):
        t = MarketTick(
            step=i + 1, timestamp=float(i + 1),
            bid=99.95 + 0.05 * i, ask=100.05 + 0.05 * i, mid=100.0 + 0.05 * i,
            last_price=100.0 + 0.05 * i, volume=20.0, volatility=0.001,
            true_value=100.1 + 0.05 * i, regime=MarketRegime.AGGRESSIVE_TRADING,
        )
        mom_intents = mom.generate_orders(i + 1, t, book, 99.96, 100.04, mm_inventory=25.0)
        if i >= 4:
            assert any(o.side == Side.BUY for o in mom_intents)

    assert len(agg.generate_orders(6, t, book, 100.2, 100.3, 0.0)) >= 1
    assert len(adv.generate_orders(6, t, book, 100.2, 100.24, 25.0)) >= 1
    assert len(rnd.generate_orders(6, t, book, 100.2, 100.3, 0.0)) >= 1


def test_toxicity_detector_scores_one_sided_flow_and_negative_markout():
    td = ToxicityDetector(window_size=20, bucket_volume=20.0, markout_horizon=3, mm_owner="MM")
    # MM sells at 100.00 to aggressive buyers, then price rallies to 100.50 (adverse selection)
    trades = [
        Trade(f"T-{i}", i, f"M-{i}", f"TK-{i}", "MM", "INFORMED", Side.BUY, 100.00, 10.0, 0.01, 0.1, i)
        for i in range(1, 5)
    ]
    m1 = td.record_step(1, 100.00, trades)
    td.record_step(2, 100.20, [])
    td.record_step(3, 100.35, [])
    m4 = td.record_step(4, 100.50, [])

    assert m1.order_flow_imbalance > 0.9
    assert m4.avg_markout < 0.0
    assert m4.toxicity_score > 0.45
    assert m4.spread_multiplier > 1.3
