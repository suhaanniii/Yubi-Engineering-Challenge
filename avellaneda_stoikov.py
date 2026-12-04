"""Continuous-time Avellaneda–Stoikov (2008) reservation price and optimal spread calculator."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Tuple


@dataclass(frozen=True)
class ASQuoteOutput:
    """Raw and tick-aligned Avellaneda-Stoikov reservation price and quote outputs."""

    reservation_price: float
    optimal_spread: float
    half_spread: float
    bid_price: float
    ask_price: float


class AvellanedaStoikovModel:
    """
    Implements the continuous-time Avellaneda-Stoikov (2008) quoting equations:

        Reservation price:
            r(s, q, t) = s - q * gamma * sigma_p^2 * tau

        Optimal total spread:
            delta*(t) = gamma * sigma_p^2 * tau + (2 / gamma) * ln(1 + gamma / kappa)

        Optimal quotes:
            p_bid = r - delta* / 2
            p_ask = r + delta* / 2

    where:
        s       : current fair value / reference mid-price
        q       : current signed inventory
        gamma   : risk-aversion parameter (> 0)
        sigma_p : price-unit volatility (sigma_ret * s)
        kappa   : order-book arrival intensity decay parameter (> 0)
        tau     : remaining normalized horizon (T - t) / T in (0, 1]
    """

    def __init__(
        self,
        gamma: float = 0.15,
        kappa: float = 25.0,
        tick_size: float = 0.01,
        min_half_spread: float = 0.01,
        max_half_spread: float = 0.75,
    ) -> None:
        if gamma <= 0:
            raise ValueError("Risk aversion gamma must be positive.")
        if kappa <= 0:
            raise ValueError("Arrival intensity decay kappa must be positive.")
        self.gamma = gamma
        self.kappa = kappa
        self.tick_size = tick_size
        self.min_half_spread = min_half_spread
        self.max_half_spread = max_half_spread

    def compute_reservation_price(
        self,
        fair_value: float,
        inventory: float,
        volatility_ret: float,
        tau: float = 1.0,
    ) -> float:
        """Compute inventory-adjusted reservation price."""
        sigma_p = max(1e-5, volatility_ret) * fair_value
        safe_tau = max(0.05, min(1.0, tau))
        skew = inventory * self.gamma * (sigma_p ** 2) * safe_tau
        return max(self.tick_size, fair_value - skew)

    def compute_optimal_spread(
        self,
        fair_value: float,
        volatility_ret: float,
        tau: float = 1.0,
    ) -> float:
        """Compute optimal bid-ask total spread."""
        sigma_p = max(1e-5, volatility_ret) * fair_value
        safe_tau = max(0.05, min(1.0, tau))
        vol_term = self.gamma * (sigma_p ** 2) * safe_tau
        liquidity_term = (2.0 / self.gamma) * math.log(1.0 + self.gamma / self.kappa)
        total_spread = vol_term + liquidity_term
        min_total = 2.0 * self.min_half_spread
        max_total = 2.0 * self.max_half_spread
        return max(min_total, min(max_total, total_spread))

    def round_quote_pair(self, raw_bid: float, raw_ask: float) -> Tuple[float, float]:
        """Round bid down and ask up to tick boundaries while preserving bid < ask."""
        tick = self.tick_size
        bid = round(math.floor(raw_bid / tick) * tick, 6)
        ask = round(math.ceil(raw_ask / tick) * tick, 6)
        bid = max(tick, bid)
        if ask <= bid:
            ask = round(bid + tick, 6)
        return bid, ask

    def compute_quotes(
        self,
        fair_value: float,
        inventory: float,
        volatility_ret: float,
        tau: float = 1.0,
        spread_multiplier: float = 1.0,
        toxicity_skew: float = 0.0,
    ) -> ASQuoteOutput:
        """Compute reservation price, optimal spread, and valid tick-aligned bid/ask."""
        reservation = self.compute_reservation_price(
            fair_value=fair_value,
            inventory=inventory,
            volatility_ret=volatility_ret,
            tau=tau,
        )
        reservation = max(self.tick_size, reservation + toxicity_skew)

        base_spread = self.compute_optimal_spread(
            fair_value=fair_value,
            volatility_ret=volatility_ret,
            tau=tau,
        )
        scaled_spread = min(
            2.0 * self.max_half_spread,
            max(2.0 * self.min_half_spread, base_spread * max(1.0, spread_multiplier)),
        )
        half_spread = 0.5 * scaled_spread

        bid, ask = self.round_quote_pair(reservation - half_spread, reservation + half_spread)
        return ASQuoteOutput(
            reservation_price=round(reservation, 6),
            optimal_spread=round(ask - bid, 6),
            half_spread=round(0.5 * (ask - bid), 6),
            bid_price=bid,
            ask_price=ask,
        )
