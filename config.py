"""Configuration schemas, enums, and regime presets."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict


PROJECT_TITLE = "Problem 3 — Adversarial Market-Making Agent"
OFFICIAL_PROBLEM_STATEMENT = (
    "Architect an automated market-making agent capable of executing profitable "
    "quoting strategies while remaining resilient against adverse selection and "
    "toxic order flow."
)


class MarketRegime(str, Enum):
    NORMAL = "normal"
    VOLATILE = "volatile"
    LOW_LIQUIDITY = "low_liquidity"
    ADVERSE_SELECTION = "adverse_selection"
    AGGRESSIVE_TRADING = "aggressive_trading"


class Side(str, Enum):
    BUY = "BUY"
    SELL = "SELL"

    def opposite(self) -> "Side":
        return Side.SELL if self == Side.BUY else Side.BUY


class OrderType(str, Enum):
    LIMIT = "LIMIT"
    MARKET = "MARKET"


class OrderStatus(str, Enum):
    PENDING = "PENDING"
    OPEN = "OPEN"
    PARTIAL = "PARTIAL"
    FILLED = "FILLED"
    CANCELLED = "CANCELLED"
    REJECTED = "REJECTED"

    @property
    def is_active(self) -> bool:
        return self in (OrderStatus.PENDING, OrderStatus.OPEN, OrderStatus.PARTIAL)


class StrategyType(str, Enum):
    FIXED_SPREAD = "fixed_spread"
    INVENTORY_AWARE = "inventory_aware"
    ADAPTIVE = "adaptive"


@dataclass(frozen=True)
class MarketConfig:
    initial_price: float = 100.0
    tick_size: float = 0.01
    lot_size: float = 1.0
    dt: float = 1.0
    base_volatility: float = 0.00065
    mean_reversion: float = 0.02
    jump_prob: float = 0.01
    jump_std: float = 0.003
    base_spread_ticks: int = 10
    base_depth_per_level: float = 40.0
    regime: MarketRegime = MarketRegime.NORMAL


@dataclass(frozen=True)
class StrategyConfig:
    strategy_type: StrategyType = StrategyType.ADAPTIVE
    gamma: float = 0.35
    kappa: float = 14.0
    horizon_steps: int = 200
    base_quote_size: float = 8.0
    min_quote_size: float = 1.0
    fixed_half_spread: float = 0.04
    min_half_spread: float = 0.01
    max_half_spread: float = 0.75
    order_book_depth: int = 3
    ewma_alpha: float = 0.25
    fair_value_obi_weight: float = 0.20
    fair_value_momentum_weight: float = 0.25
    toxicity_spread_multiplier: float = 3.5
    toxicity_size_reduction: float = 0.80
    toxicity_halt_threshold: float = 0.68
    toxicity_skew_weight: float = 0.08
    markout_horizon: int = 5


@dataclass(frozen=True)
class RiskConfig:
    max_inventory: float = 80.0
    max_order_size: float = 20.0
    max_notional_exposure: float = 12000.0
    max_loss: float = 400.0
    max_volatility_threshold: float = 0.025
    max_open_orders: int = 20


@dataclass(frozen=True)
class ExchangeConfig:
    tick_size: float = 0.01
    maker_fee_bps: float = 0.2
    taker_fee_bps: float = 2.0
    latency_steps: int = 0
    initial_cash: float = 100000.0
    background_levels: int = 5
    background_level_size: float = 12.0


@dataclass
class SimulationConfig:
    n_steps: int = 400
    seed: int = 42
    enable_adversarial: bool = True
    market: MarketConfig = field(default_factory=MarketConfig)
    strategy: StrategyConfig = field(default_factory=StrategyConfig)
    risk: RiskConfig = field(default_factory=RiskConfig)
    exchange: ExchangeConfig = field(default_factory=ExchangeConfig)


REGIME_PRESETS: Dict[MarketRegime, Dict[str, float]] = {
    MarketRegime.NORMAL: {
        "vol_mult": 1.0,
        "jump_prob": 0.005,
        "jump_std": 0.004,
        "depth_mult": 1.0,
        "spread_ticks": 8,
        "random_rate": 0.50,
        "momentum_rate": 0.20,
        "informed_rate": 0.10,
        "aggressive_rate": 0.08,
        "adversarial_rate": 0.10,
    },
    MarketRegime.VOLATILE: {
        "vol_mult": 2.6,
        "jump_prob": 0.04,
        "jump_std": 0.010,
        "depth_mult": 0.75,
        "spread_ticks": 12,
        "random_rate": 0.45,
        "momentum_rate": 0.35,
        "informed_rate": 0.20,
        "aggressive_rate": 0.20,
        "adversarial_rate": 0.15,
    },
    MarketRegime.LOW_LIQUIDITY: {
        "vol_mult": 1.3,
        "jump_prob": 0.015,
        "jump_std": 0.007,
        "depth_mult": 0.35,
        "spread_ticks": 14,
        "random_rate": 0.30,
        "momentum_rate": 0.15,
        "informed_rate": 0.15,
        "aggressive_rate": 0.12,
        "adversarial_rate": 0.12,
    },
    MarketRegime.ADVERSE_SELECTION: {
        "vol_mult": 1.4,
        "jump_prob": 0.03,
        "jump_std": 0.009,
        "depth_mult": 0.85,
        "spread_ticks": 8,
        "random_rate": 0.30,
        "momentum_rate": 0.25,
        "informed_rate": 0.60,
        "aggressive_rate": 0.15,
        "adversarial_rate": 0.45,
    },
    MarketRegime.AGGRESSIVE_TRADING: {
        "vol_mult": 1.8,
        "jump_prob": 0.02,
        "jump_std": 0.007,
        "depth_mult": 0.70,
        "spread_ticks": 10,
        "random_rate": 0.40,
        "momentum_rate": 0.40,
        "informed_rate": 0.25,
        "aggressive_rate": 0.55,
        "adversarial_rate": 0.35,
    },
}


def get_regime_params(regime: MarketRegime) -> Dict[str, float]:
    """Return a copy of the preset parameters for the given market regime."""
    return dict(REGIME_PRESETS[regime])
