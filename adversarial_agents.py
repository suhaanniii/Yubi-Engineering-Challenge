"""Simulated noise, momentum, informed, aggressive, and strategic adversarial counterparties."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, List, Optional

import numpy as np

from src.config import MarketRegime, OrderType, Side, get_regime_params
from src.market_data import MarketTick
from src.order_book import OrderBook


@dataclass(frozen=True)
class AgentOrderIntent:
    """Order intent produced by an adversarial or background trading agent."""

    owner: str
    agent_type: str
    side: Side
    order_type: OrderType
    quantity: float
    price: Optional[float] = None
    cancel_previous: bool = False


class AdversarialAgent(ABC):
    """Base interface for simulated counterparty and adversarial trading agents."""

    def __init__(self, name: str, agent_type: str, seed: int = 42, activity_rate: float = 0.25) -> None:
        self.name = name
        self.agent_type = agent_type
        self.rng = np.random.default_rng(seed)
        self.activity_rate = activity_rate

    @abstractmethod
    def generate_orders(
        self,
        step: int,
        tick: MarketTick,
        order_book: OrderBook,
        mm_bid: Optional[float],
        mm_ask: Optional[float],
        mm_inventory: float,
    ) -> List[AgentOrderIntent]:
        """Return zero or more order intents for the current simulation step."""


class RandomTrader(AdversarialAgent):
    """Noise trader submitting random buy/sell market and passive limit orders."""

    def __init__(self, seed: int = 101, activity_rate: float = 0.45) -> None:
        super().__init__(name="AGENT_RANDOM", agent_type="RandomTrader", seed=seed, activity_rate=activity_rate)

    def generate_orders(
        self,
        step: int,
        tick: MarketTick,
        order_book: OrderBook,
        mm_bid: Optional[float],
        mm_ask: Optional[float],
        mm_inventory: float,
    ) -> List[AgentOrderIntent]:
        intents: List[AgentOrderIntent] = []
        if self.rng.random() > self.activity_rate:
            return intents

        side = Side.BUY if self.rng.random() < 0.5 else Side.SELL
        qty = float(round(self.rng.uniform(1.0, 6.0), 1))
        if self.rng.random() < 0.65:
            intents.append(
                AgentOrderIntent(
                    owner=self.name,
                    agent_type=self.agent_type,
                    side=side,
                    order_type=OrderType.MARKET,
                    quantity=qty,
                )
            )
        else:
            offset = round(self.rng.uniform(0.0, 0.04), 2)
            base = tick.bid if side == Side.BUY else tick.ask
            price = max(0.01, round(base - offset if side == Side.BUY else base + offset, 2))
            intents.append(
                AgentOrderIntent(
                    owner=self.name,
                    agent_type=self.agent_type,
                    side=side,
                    order_type=OrderType.LIMIT,
                    quantity=qty,
                    price=price,
                    cancel_previous=True,
                )
            )
        return intents


class MomentumTrader(AdversarialAgent):
    """Trend-following trader amplifying short-term directional price momentum."""

    def __init__(self, seed: int = 102, activity_rate: float = 0.25) -> None:
        super().__init__(name="AGENT_MOMENTUM", agent_type="MomentumTrader", seed=seed, activity_rate=activity_rate)
        self._mids: Deque[float] = deque(maxlen=8)

    def generate_orders(
        self,
        step: int,
        tick: MarketTick,
        order_book: OrderBook,
        mm_bid: Optional[float],
        mm_ask: Optional[float],
        mm_inventory: float,
    ) -> List[AgentOrderIntent]:
        self._mids.append(tick.mid)
        if len(self._mids) < 4 or self.rng.random() > self.activity_rate:
            return []

        ret = (self._mids[-1] - self._mids[0]) / max(1e-6, self._mids[0])
        threshold = max(0.0008, 0.6 * tick.volatility)
        if abs(ret) < threshold:
            return []

        side = Side.BUY if ret > 0 else Side.SELL
        qty = float(round(min(12.0, 3.0 + abs(ret) / max(1e-5, tick.volatility) * 2.0), 1))
        return [
            AgentOrderIntent(
                owner=self.name,
                agent_type=self.agent_type,
                side=side,
                order_type=OrderType.MARKET,
                quantity=qty,
            )
        ]


class InformedTrader(AdversarialAgent):
    """
    Informed trader observing latent fundamental value ahead of public mid-price.

    Snipes resting quotes whenever |true_value - quote| exceeds an edge threshold,
    creating direct adverse selection on stale or overly tight market-maker quotes.
    """

    def __init__(self, seed: int = 103, activity_rate: float = 0.20) -> None:
        super().__init__(name="AGENT_INFORMED", agent_type="InformedTrader", seed=seed, activity_rate=activity_rate)

    def generate_orders(
        self,
        step: int,
        tick: MarketTick,
        order_book: OrderBook,
        mm_bid: Optional[float],
        mm_ask: Optional[float],
        mm_inventory: float,
    ) -> List[AgentOrderIntent]:
        if self.rng.random() > self.activity_rate:
            return []

        # Noisy private signal centered on latent true_value
        signal = tick.true_value + float(self.rng.normal(0.0, tick.mid * 0.0002))
        best_ask = order_book.best_ask()
        best_bid = order_book.best_bid()
        edge_threshold = max(0.02, tick.mid * 0.0003)

        intents: List[AgentOrderIntent] = []
        if best_ask is not None and signal - best_ask > edge_threshold:
            qty = float(round(self.rng.uniform(4.0, 10.0), 1))
            intents.append(
                AgentOrderIntent(
                    owner=self.name,
                    agent_type=self.agent_type,
                    side=Side.BUY,
                    order_type=OrderType.LIMIT,
                    quantity=qty,
                    price=round(signal, 2),
                )
            )
        elif best_bid is not None and best_bid - signal > edge_threshold:
            qty = float(round(self.rng.uniform(4.0, 10.0), 1))
            intents.append(
                AgentOrderIntent(
                    owner=self.name,
                    agent_type=self.agent_type,
                    side=Side.SELL,
                    order_type=OrderType.LIMIT,
                    quantity=qty,
                    price=round(max(0.01, signal), 2),
                )
            )
        return intents


class AggressiveLiquidityTaker(AdversarialAgent):
    """Executes clustered large market orders that sweep book depth and spike flow."""

    def __init__(self, seed: int = 104, activity_rate: float = 0.15) -> None:
        super().__init__(
            name="AGENT_AGGRESSIVE",
            agent_type="AggressiveLiquidityTaker",
            seed=seed,
            activity_rate=activity_rate,
        )
        self._burst_remaining: int = 0
        self._burst_side: Side = Side.BUY

    def generate_orders(
        self,
        step: int,
        tick: MarketTick,
        order_book: OrderBook,
        mm_bid: Optional[float],
        mm_ask: Optional[float],
        mm_inventory: float,
    ) -> List[AgentOrderIntent]:
        if self._burst_remaining <= 0:
            if self.rng.random() > self.activity_rate:
                return []
            self._burst_remaining = int(self.rng.integers(2, 5))
            self._burst_side = Side.BUY if self.rng.random() < 0.5 else Side.SELL

        self._burst_remaining -= 1
        qty = float(round(self.rng.uniform(8.0, 18.0), 1))
        return [
            AgentOrderIntent(
                owner=self.name,
                agent_type=self.agent_type,
                side=self._burst_side,
                order_type=OrderType.MARKET,
                quantity=qty,
            )
        ]


class AdversarialTrader(AdversarialAgent):
    """
    Strategic adversary combining order-book spoofing/layering with toxic sweeps.

    Detects when the market maker holds skewed inventory or narrow spreads and
    either places deceptive passive depth on one side or sweeps the exposed side.
    """

    def __init__(self, seed: int = 105, activity_rate: float = 0.20) -> None:
        super().__init__(name="AGENT_ADVERSARIAL", agent_type="AdversarialTrader", seed=seed, activity_rate=activity_rate)

    def generate_orders(
        self,
        step: int,
        tick: MarketTick,
        order_book: OrderBook,
        mm_bid: Optional[float],
        mm_ask: Optional[float],
        mm_inventory: float,
    ) -> List[AgentOrderIntent]:
        if self.rng.random() > self.activity_rate:
            return []

        intents: List[AgentOrderIntent] = []
        # Target direction: trade with fundamental edge, or push against MM's existing inventory
        fundamental_diff = tick.true_value - tick.mid
        if abs(fundamental_diff) > 0.015:
            target_side = Side.BUY if fundamental_diff > 0 else Side.SELL
        elif abs(mm_inventory) > 10.0:
            # Push price against MM's inventory to inflict mark-to-market pain
            target_side = Side.SELL if mm_inventory > 0 else Side.BUY
        else:
            target_side = Side.BUY if self.rng.random() < 0.5 else Side.SELL

        # 1. Layering/spoofing limit order on opposite side away from touch to distort OBI
        spoof_side = target_side.opposite()
        spoof_price = (
            max(0.01, round(tick.bid - 0.02, 2))
            if spoof_side == Side.BUY
            else round(tick.ask + 0.02, 2)
        )
        intents.append(
            AgentOrderIntent(
                owner=self.name,
                agent_type=self.agent_type,
                side=spoof_side,
                order_type=OrderType.LIMIT,
                quantity=float(round(self.rng.uniform(15.0, 25.0), 1)),
                price=spoof_price,
                cancel_previous=True,
            )
        )

        # 2. Toxic aggressive strike if MM quotes are tight or vulnerable
        mm_spread = (mm_ask - mm_bid) if (mm_bid is not None and mm_ask is not None) else None
        if mm_spread is None or mm_spread <= max(0.12, tick.mid * 0.0025):
            qty = float(round(self.rng.uniform(6.0, 14.0), 1))
            intents.append(
                AgentOrderIntent(
                    owner=self.name,
                    agent_type=self.agent_type,
                    side=target_side,
                    order_type=OrderType.MARKET,
                    quantity=qty,
                )
            )
        return intents


def build_adversarial_agents(regime: MarketRegime, seed: int = 42) -> List[AdversarialAgent]:
    """Instantiate all five adversarial agents tuned for the given market regime."""
    preset: Dict[str, float] = get_regime_params(regime)
    return [
        RandomTrader(seed=seed + 11, activity_rate=preset["random_rate"]),
        MomentumTrader(seed=seed + 22, activity_rate=preset["momentum_rate"]),
        InformedTrader(seed=seed + 33, activity_rate=preset["informed_rate"]),
        AggressiveLiquidityTaker(seed=seed + 44, activity_rate=preset["aggressive_rate"]),
        AdversarialTrader(seed=seed + 55, activity_rate=preset["adversarial_rate"]),
    ]
