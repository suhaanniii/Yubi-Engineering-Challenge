"""Tests for MarketDataEngine, regimes, event processing, and invalid data handling."""

import math
import pytest

from src.config import MarketConfig, MarketRegime
from src.market_data import MarketDataEngine, MarketEvent


def test_market_engine_generates_valid_ticks():
    engine = MarketDataEngine(MarketConfig(regime=MarketRegime.NORMAL), seed=42)
    for _ in range(50):
        tick = engine.step()
        assert tick.is_valid
        assert math.isfinite(tick.bid) and tick.bid > 0
        assert math.isfinite(tick.ask) and tick.ask > tick.bid
        assert math.isfinite(tick.mid) and tick.bid < tick.mid < tick.ask
        assert math.isfinite(tick.volatility) and tick.volatility > 0


def test_market_events_affect_volatility_and_true_value():
    engine = MarketDataEngine(MarketConfig(initial_price=100.0), seed=7)
    base_vol = engine.current_vol
    engine.schedule_event(MarketEvent(step=5, event_type="VOLATILITY_SPIKE", magnitude=3.0))
    engine.schedule_event(MarketEvent(step=6, event_type="INFORMATION_SHOCK", magnitude=0.05))

    for step in range(1, 7):
        tick = engine.step()
        if step == 5:
            assert tick.volatility > base_vol * 1.5
            assert "VOLATILITY_SPIKE" in (tick.event or "")
        if step == 6:
            assert tick.true_value > 103.0
            assert "INFORMATION_SHOCK" in (tick.event or "")


@pytest.mark.parametrize(
    "bad_tick",
    [
        {"bid": float("nan"), "ask": 100.5},
        {"bid": 100.0, "ask": float("inf")},
        {"bid": -10.0, "ask": 100.0},
        {"bid": 101.0, "ask": 100.0},  # crossed quotes
        {"bid": 100.0, "ask": 100.0},  # zero spread
        {"bid": None, "ask": 100.5},
        {"ask": 100.5},  # missing bid
        {"bid": 100.0, "ask": 100.5, "volume": -5.0},
    ],
)
def test_invalid_market_data_rejected_safely(bad_tick):
    engine = MarketDataEngine(MarketConfig(initial_price=100.0), seed=42)
    good = engine.step()
    out = engine.process_external_tick(bad_tick, step=2)
    assert out.is_valid is False
    assert engine.invalid_tick_count == 1
    assert out.bid == good.bid
    assert out.ask == good.ask
    assert math.isfinite(out.mid)
