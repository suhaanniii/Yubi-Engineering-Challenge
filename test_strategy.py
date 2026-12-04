"""Tests for FairValueEstimator, AvellanedaStoikovModel, and quoting strategies."""

import pytest

from src.avellaneda_stoikov import AvellanedaStoikovModel
from src.config import MarketRegime, OrderType, RiskConfig, Side, StrategyConfig, StrategyType
from src.fair_value import FairValueEstimator
from src.market_data import MarketTick
from src.market_maker import AdaptiveMarketMaker, InventoryAwareMarketMaker, build_strategy
from src.order_book import OrderBook
from src.toxicity import ToxicityMetrics


def _sample_tick(vol: float = 0.002) -> MarketTick:
    return MarketTick(
        step=10,
        timestamp=10.0,
        bid=99.98,
        ask=100.02,
        mid=100.00,
        last_price=100.00,
        volume=50.0,
        volatility=vol,
        true_value=100.00,
        regime=MarketRegime.NORMAL,
    )


def test_avellaneda_stoikov_inventory_skew_and_vol_widening():
    model = AvellanedaStoikovModel(gamma=0.2, kappa=25.0, tick_size=0.01)
    neutral = model.compute_quotes(fair_value=100.0, inventory=0.0, volatility_ret=0.002)
    long_inv = model.compute_quotes(fair_value=100.0, inventory=25.0, volatility_ret=0.002)
    short_inv = model.compute_quotes(fair_value=100.0, inventory=-25.0, volatility_ret=0.002)
    high_vol = model.compute_quotes(fair_value=100.0, inventory=0.0, volatility_ret=0.01)

    assert long_inv.reservation_price < neutral.reservation_price < short_inv.reservation_price
    assert high_vol.optimal_spread > neutral.optimal_spread
    assert neutral.bid_price < neutral.ask_price


def test_fair_value_estimator_reflects_obi():
    book = OrderBook(tick_size=0.01)
    book.submit_order("B1", "LP", Side.BUY, OrderType.LIMIT, quantity=80.0, price=99.98)
    book.submit_order("A1", "LP", Side.SELL, OrderType.LIMIT, quantity=10.0, price=100.02)
    est = FairValueEstimator().update(book, fallback_mid=100.0, volatility=0.002)
    assert est.obi > 0.5
    assert est.fair_value > est.mid_price


def test_adaptive_strategy_widens_and_halts_on_toxicity():
    strat = AdaptiveMarketMaker(StrategyConfig(), RiskConfig(), tick_size=0.01)
    book = OrderBook(tick_size=0.01)
    book.submit_order("B1", "LP", Side.BUY, OrderType.LIMIT, quantity=20.0, price=99.98)
    book.submit_order("A1", "LP", Side.SELL, OrderType.LIMIT, quantity=20.0, price=100.02)
    tick = _sample_tick()

    calm = ToxicityMetrics(0.10, 0.05, 0.1, 0.1, 0.0, 0.0, False, False, 1.05, 0.95)
    toxic = ToxicityMetrics(0.65, 0.70, 0.7, 0.6, -0.05, -0.05, True, False, 2.6, 0.5)
    extreme = ToxicityMetrics(0.90, 0.90, 0.9, 0.8, -0.10, -0.10, True, True, 3.5, 0.2)

    q_calm = strat.generate_quotes(tick, book, inventory=0.0, step=10, total_steps=100, toxicity=calm)
    q_toxic = strat.generate_quotes(tick, book, inventory=0.0, step=11, total_steps=100, toxicity=toxic)
    q_halt = strat.generate_quotes(tick, book, inventory=0.0, step=12, total_steps=100, toxicity=extreme)

    assert q_toxic.half_spread > q_calm.half_spread
    assert q_toxic.ask_size < q_calm.ask_size
    assert q_halt.halted is True
    assert q_halt.bid_price is None and q_halt.ask_price is None


def test_strategy_factory_creates_all_three():
    for stype in (StrategyType.FIXED_SPREAD, StrategyType.INVENTORY_AWARE, StrategyType.ADAPTIVE):
        s = build_strategy(stype, StrategyConfig(strategy_type=stype), RiskConfig())
        assert isinstance(s.name, str) and len(s.name) > 0
        if stype == StrategyType.INVENTORY_AWARE:
            assert isinstance(s, InventoryAwareMarketMaker)
