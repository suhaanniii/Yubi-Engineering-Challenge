"""Market-making quoting strategies: Fixed-Spread, Inventory-Aware, and Adaptive."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional

from src.avellaneda_stoikov import AvellanedaStoikovModel
from src.config import RiskConfig, StrategyConfig, StrategyType
from src.fair_value import FairValueEstimator
from src.market_data import MarketTick
from src.order_book import OrderBook
from src.toxicity import ToxicityMetrics


@dataclass(frozen=True)
class QuoteDecision:
    """Output of a market-making strategy for one quoting cycle."""

    bid_price: Optional[float]
    ask_price: Optional[float]
    bid_size: float
    ask_size: float
    fair_value: float
    reservation_price: float
    half_spread: float
    toxicity_score: float
    halted: bool
    reason: str = "OK"


class MarketMakerStrategy(ABC):
    """Abstract exchange-agnostic interface for automated market-making strategies."""

    def __init__(
        self,
        strategy_config: StrategyConfig,
        risk_config: RiskConfig,
        tick_size: float = 0.01,
    ) -> None:
        self.config = strategy_config
        self.risk_config = risk_config
        self.tick_size = tick_size

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable strategy name."""

    @abstractmethod
    def generate_quotes(
        self,
        tick: MarketTick,
        order_book: OrderBook,
        inventory: float,
        step: int,
        total_steps: int,
        toxicity: Optional[ToxicityMetrics] = None,
    ) -> QuoteDecision:
        """Compute bid/ask quote prices and sizes for the current market state."""

    def _round_bid_ask(self, raw_bid: float, raw_ask: float) -> tuple[float, float]:
        tick = self.tick_size
        bid = max(tick, round(math.floor(raw_bid / tick) * tick, 6))
        ask = max(tick, round(math.ceil(raw_ask / tick) * tick, 6))
        if ask <= bid:
            ask = round(bid + tick, 6)
        return bid, ask

    def _enforce_passive_bounds(
        self, bid: float, ask: float, order_book: OrderBook
    ) -> tuple[float, float]:
        """Clamp quotes to remain strictly passive (post-only) and logically ordered."""
        tick = self.tick_size
        best_bid = order_book.best_bid()
        best_ask = order_book.best_ask()
        if best_ask is not None and bid >= best_ask:
            bid = max(tick, round(best_ask - tick, 6))
        if best_bid is not None and ask <= best_bid:
            ask = round(best_bid + tick, 6)
        if ask <= bid:
            ask = round(bid + tick, 6)
        return bid, ask

    def _compute_inventory_sizes(
        self,
        inventory: float,
        base_size: float,
        size_multiplier: float = 1.0,
    ) -> tuple[float, float]:
        """Throttle quote sizes asymmetrically as inventory approaches hard limits."""
        max_inv = max(1.0, self.risk_config.max_inventory)
        max_ord = max(1.0, self.risk_config.max_order_size)
        min_sz = self.config.min_quote_size

        inv_ratio = inventory / max_inv  # in [-1, 1]
        # When long (inv_ratio > 0), shrink bid size and allow full/enhanced ask size
        bid_factor = max(0.0, 1.0 - max(0.0, inv_ratio))
        ask_factor = max(0.0, 1.0 - max(0.0, -inv_ratio))

        raw_bid_sz = base_size * size_multiplier * bid_factor
        raw_ask_sz = base_size * size_multiplier * ask_factor

        # Respect remaining headroom to max_inventory
        headroom_buy = max(0.0, max_inv - inventory)
        headroom_sell = max(0.0, max_inv + inventory)

        bid_size = min(max_ord, headroom_buy, round(raw_bid_sz, 2))
        ask_size = min(max_ord, headroom_sell, round(raw_ask_sz, 2))

        if bid_size < min_sz:
            bid_size = 0.0
        if ask_size < min_sz:
            ask_size = 0.0
        return bid_size, ask_size


class FixedSpreadMarketMaker(MarketMakerStrategy):
    """Baseline fixed-spread strategy quoting symmetrically around current mid-price."""

    @property
    def name(self) -> str:
        return "Fixed-Spread MM"

    def generate_quotes(
        self,
        tick: MarketTick,
        order_book: OrderBook,
        inventory: float,
        step: int,
        total_steps: int,
        toxicity: Optional[ToxicityMetrics] = None,
    ) -> QuoteDecision:
        mid = order_book.mid_price() or tick.mid
        hs = max(self.tick_size, self.config.fixed_half_spread)
        bid, ask = self._round_bid_ask(mid - hs, mid + hs)
        bid, ask = self._enforce_passive_bounds(bid, ask, order_book)

        max_inv = self.risk_config.max_inventory
        max_ord = self.risk_config.max_order_size
        base_sz = min(self.config.base_quote_size, max_ord)

        bid_sz = min(base_sz, max(0.0, max_inv - inventory))
        ask_sz = min(base_sz, max(0.0, max_inv + inventory))
        if bid_sz < self.config.min_quote_size:
            bid_sz = 0.0
        if ask_sz < self.config.min_quote_size:
            ask_sz = 0.0

        tox_score = toxicity.toxicity_score if toxicity else 0.0
        return QuoteDecision(
            bid_price=bid if bid_sz > 0 else None,
            ask_price=ask if ask_sz > 0 else None,
            bid_size=bid_sz,
            ask_size=ask_sz,
            fair_value=mid,
            reservation_price=mid,
            half_spread=round(0.5 * (ask - bid), 6),
            toxicity_score=tox_score,
            halted=False,
            reason="FIXED_SPREAD",
        )


class InventoryAwareMarketMaker(MarketMakerStrategy):
    """Avellaneda-Stoikov market maker with inventory-aware quote skewing and volatility scaling."""

    def __init__(
        self,
        strategy_config: StrategyConfig,
        risk_config: RiskConfig,
        tick_size: float = 0.01,
    ) -> None:
        super().__init__(strategy_config, risk_config, tick_size)
        self.as_model = AvellanedaStoikovModel(
            gamma=strategy_config.gamma,
            kappa=strategy_config.kappa,
            tick_size=tick_size,
            min_half_spread=strategy_config.min_half_spread,
            max_half_spread=strategy_config.max_half_spread,
        )

    @property
    def name(self) -> str:
        return "Inventory-Aware MM (Avellaneda-Stoikov)"

    def generate_quotes(
        self,
        tick: MarketTick,
        order_book: OrderBook,
        inventory: float,
        step: int,
        total_steps: int,
        toxicity: Optional[ToxicityMetrics] = None,
    ) -> QuoteDecision:
        mid = order_book.mid_price() or tick.mid
        tau = max(0.10, 1.0 - (step % max(1, self.config.horizon_steps)) / max(1, self.config.horizon_steps))

        as_out = self.as_model.compute_quotes(
            fair_value=mid,
            inventory=inventory,
            volatility_ret=tick.volatility,
            tau=tau,
            spread_multiplier=1.0,
        )
        bid, ask = self._enforce_passive_bounds(as_out.bid_price, as_out.ask_price, order_book)
        bid_sz, ask_sz = self._compute_inventory_sizes(
            inventory=inventory,
            base_size=self.config.base_quote_size,
            size_multiplier=1.0,
        )
        tox_score = toxicity.toxicity_score if toxicity else 0.0

        return QuoteDecision(
            bid_price=bid if bid_sz > 0 else None,
            ask_price=ask if ask_sz > 0 else None,
            bid_size=bid_sz,
            ask_size=ask_sz,
            fair_value=mid,
            reservation_price=as_out.reservation_price,
            half_spread=round(0.5 * (ask - bid), 6),
            toxicity_score=tox_score,
            halted=False,
            reason="AVELLANEDA_STOIKOV",
        )


class AdaptiveMarketMaker(MarketMakerStrategy):
    """
    Adaptive adversarial-resilient market maker combining:
      - Microstructure fair value (microprice + OBI + EWMA momentum)
      - Avellaneda-Stoikov inventory & volatility optimal quoting
      - Toxic flow & adverse-selection defense (spread widening, defensive skew,
        size throttling, and temporary quoting halts under extreme toxicity)
    """

    def __init__(
        self,
        strategy_config: StrategyConfig,
        risk_config: RiskConfig,
        tick_size: float = 0.01,
    ) -> None:
        super().__init__(strategy_config, risk_config, tick_size)
        self.fv_estimator = FairValueEstimator(
            ewma_alpha=strategy_config.ewma_alpha,
            obi_weight=strategy_config.fair_value_obi_weight,
            momentum_weight=strategy_config.fair_value_momentum_weight,
            depth_levels=strategy_config.order_book_depth,
            tick_size=tick_size,
        )
        self.as_model = AvellanedaStoikovModel(
            gamma=strategy_config.gamma,
            kappa=strategy_config.kappa,
            tick_size=tick_size,
            min_half_spread=strategy_config.min_half_spread,
            max_half_spread=strategy_config.max_half_spread,
        )

    @property
    def name(self) -> str:
        return "Adaptive Toxicity-Aware MM"

    def generate_quotes(
        self,
        tick: MarketTick,
        order_book: OrderBook,
        inventory: float,
        step: int,
        total_steps: int,
        toxicity: Optional[ToxicityMetrics] = None,
    ) -> QuoteDecision:
        fv_est = self.fv_estimator.update(
            order_book=order_book,
            fallback_mid=tick.mid,
            volatility=tick.volatility,
        )
        tox_score = toxicity.toxicity_score if toxicity else 0.0

        # Temporary quoting halt when toxicity exceeds threshold
        if toxicity is not None and toxicity.halt_quoting:
            return QuoteDecision(
                bid_price=None,
                ask_price=None,
                bid_size=0.0,
                ask_size=0.0,
                fair_value=fv_est.fair_value,
                reservation_price=fv_est.fair_value,
                half_spread=0.0,
                toxicity_score=tox_score,
                halted=True,
                reason=f"TOXICITY_HALT(score={tox_score:.2f})",
            )

        spread_mult = toxicity.spread_multiplier if toxicity else 1.0
        size_mult = toxicity.size_multiplier if toxicity else 1.0

        # Anti-spoofing defense: attenuate OBI influence when toxicity is high
        mid_ref = order_book.mid_price() or tick.mid
        effective_fv = (1.0 - 0.7 * tox_score) * fv_est.fair_value + (0.7 * tox_score) * mid_ref

        # Skew reservation price in the direction of toxic order flow to avoid being picked off
        ofi = toxicity.order_flow_imbalance if toxicity else 0.0
        toxicity_skew = (
            self.config.toxicity_skew_weight * tox_score * ofi * effective_fv * tick.volatility * 12.0
        )

        # Increase effective risk aversion slightly when toxicity or volatility rises
        tau = max(0.15, 1.0 - (step % max(1, self.config.horizon_steps)) / max(1, self.config.horizon_steps))
        effective_vol = tick.volatility * (1.0 + 0.75 * tox_score)

        as_out = self.as_model.compute_quotes(
            fair_value=effective_fv,
            inventory=inventory,
            volatility_ret=effective_vol,
            tau=tau,
            spread_multiplier=spread_mult,
            toxicity_skew=toxicity_skew,
        )
        bid, ask = self._enforce_passive_bounds(as_out.bid_price, as_out.ask_price, order_book)

        bid_sz, ask_sz = self._compute_inventory_sizes(
            inventory=inventory,
            base_size=self.config.base_quote_size,
            size_multiplier=size_mult,
        )

        # Additional asymmetric pullback if strong one-sided toxic flow threatens passive side
        if toxicity is not None and toxicity.is_toxic:
            if ofi > 0.35:
                # Heavy aggressive buying => passive ask is in danger of being picked off
                ask_sz = round(ask_sz * 0.35, 2)
                if ask_sz < self.config.min_quote_size:
                    ask_sz = 0.0
            elif ofi < -0.35:
                # Heavy aggressive selling => passive bid is in danger of being picked off
                bid_sz = round(bid_sz * 0.35, 2)
                if bid_sz < self.config.min_quote_size:
                    bid_sz = 0.0

        return QuoteDecision(
            bid_price=bid if bid_sz > 0 else None,
            ask_price=ask if ask_sz > 0 else None,
            bid_size=bid_sz,
            ask_size=ask_sz,
            fair_value=fv_est.fair_value,
            reservation_price=as_out.reservation_price,
            half_spread=round(0.5 * (ask - bid), 6),
            toxicity_score=tox_score,
            halted=False,
            reason="ADAPTIVE_TOXICITY_AWARE" if (toxicity and toxicity.is_toxic) else "ADAPTIVE_NORMAL",
        )


def build_strategy(
    strategy_type: StrategyType,
    strategy_config: StrategyConfig,
    risk_config: RiskConfig,
    tick_size: float = 0.01,
) -> MarketMakerStrategy:
    """Factory for constructing a market-making strategy instance."""
    if strategy_type == StrategyType.FIXED_SPREAD:
        return FixedSpreadMarketMaker(strategy_config, risk_config, tick_size)
    if strategy_type == StrategyType.INVENTORY_AWARE:
        return InventoryAwareMarketMaker(strategy_config, risk_config, tick_size)
    return AdaptiveMarketMaker(strategy_config, risk_config, tick_size)
