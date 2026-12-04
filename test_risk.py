"""Tests for RiskManager limits, emergency stop, and volatility controls."""

from src.config import RiskConfig, Side
from src.risk_manager import RiskManager


def test_risk_manager_blocks_oversized_and_excess_inventory_orders():
    rm = RiskManager(
        RiskConfig(max_inventory=50.0, max_order_size=15.0, max_notional_exposure=6000.0)
    )
    # Order size limit
    res_size = rm.validate_order(Side.BUY, quantity=20.0, price=100.0, current_inventory=0.0)
    assert not res_size.approved
    assert "MAX_ORDER_SIZE" in res_size.reason

    # Inventory limit considering pending open orders
    res_inv = rm.validate_order(
        Side.BUY,
        quantity=10.0,
        price=100.0,
        current_inventory=35.0,
        pending_buy_qty=10.0,
    )
    assert not res_inv.approved
    assert "MAX_LONG_INVENTORY" in res_inv.reason

    # Opposite side reducing inventory is approved
    res_reduce = rm.validate_order(
        Side.SELL,
        quantity=10.0,
        price=100.0,
        current_inventory=35.0,
        pending_buy_qty=10.0,
    )
    assert res_reduce.approved


def test_emergency_stop_on_max_loss_and_volatility_breaker():
    rm = RiskManager(RiskConfig(max_loss=100.0, max_volatility_threshold=0.02))
    # Volatility spike blocks new orders
    vol_res = rm.validate_order(
        Side.BUY, quantity=5.0, price=100.0, current_inventory=0.0, volatility=0.03
    )
    assert not vol_res.approved
    assert "VOLATILITY_CIRCUIT_BREAKER" in vol_res.reason

    # Loss breach triggers permanent emergency stop until reset
    state = rm.update_metrics(
        inventory=0.0,
        cash=99890.0,
        realized_pnl=-110.0,
        unrealized_pnl=0.0,
        mid_price=100.0,
        volatility=0.002,
    )
    assert state.emergency_stop is True
    post_stop = rm.validate_order(
        Side.BUY, quantity=5.0, price=100.0, current_inventory=0.0, volatility=0.002
    )
    assert not post_stop.approved
    assert "EMERGENCY_STOP" in post_stop.reason
