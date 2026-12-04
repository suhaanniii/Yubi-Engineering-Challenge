"""Microstructure fair-value estimation fusing mid-price, microprice, OBI, EWMA drift, and volatility."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

from src.order_book import OrderBook


@dataclass(frozen=True)
class FairValueEstimate:
    """Decomposed fair value estimate and market microstructure signals."""

    fair_value: float
    mid_price: float
    microprice: float
    obi: float
    short_term_return: float
    volatility: float
    confidence: float


class FairValueEstimator:
    """
    Microstructure-aware fair value estimator.

    Mathematical basis:
        1. Top-of-book microprice captures immediate queue pressure:
               P_micro = (P_ask * V_bid + P_bid * V_ask) / (V_bid + V_ask)
        2. Multi-level Order Book Imbalance (OBI_k) in [-1, 1] measures deeper
           supply/demand asymmetry across the top k levels:
               OBI_k = (Sum_k V_bid - Sum_k V_ask) / (Sum_k V_bid + Sum_k V_ask)
        3. Exponentially Weighted Moving Average (EWMA) of log returns captures
           short-term directional drift:
               r_ewma,t = alpha * r_t + (1 - alpha) * r_ewma,t-1
        4. Fair value adjusts microprice with bounded OBI and momentum terms:
               F_t = P_micro + w_obi * spread * OBI_k + w_mom * mid * r_ewma,t
           Clamped within +/- 3 * sigma * mid to avoid extreme outliers during
           illiquid or volatile spikes.
    """

    def __init__(
        self,
        ewma_alpha: float = 0.25,
        obi_weight: float = 0.30,
        momentum_weight: float = 0.35,
        depth_levels: int = 3,
        tick_size: float = 0.01,
    ) -> None:
        self.ewma_alpha = ewma_alpha
        self.obi_weight = obi_weight
        self.momentum_weight = momentum_weight
        self.depth_levels = depth_levels
        self.tick_size = tick_size

        self._prev_mid: Optional[float] = None
        self._ewma_return: float = 0.0

    def update(
        self,
        order_book: OrderBook,
        fallback_mid: float,
        volatility: float,
    ) -> FairValueEstimate:
        """Estimate current fair value from order book state and recent returns."""
        book_mid = order_book.mid_price()
        mid = book_mid if (book_mid is not None and math.isfinite(book_mid) and book_mid > 0) else fallback_mid

        micro = order_book.microprice()
        if micro is None or not math.isfinite(micro) or micro <= 0:
            micro = mid

        spread = order_book.spread()
        if spread is None or not math.isfinite(spread) or spread <= 0:
            spread = self.tick_size

        obi = order_book.order_book_imbalance(levels=self.depth_levels)
        if not math.isfinite(obi):
            obi = 0.0

        # Update EWMA return
        if self._prev_mid is not None and self._prev_mid > 0 and mid > 0:
            inst_ret = math.log(mid / self._prev_mid)
            if math.isfinite(inst_ret):
                self._ewma_return = (
                    self.ewma_alpha * inst_ret + (1.0 - self.ewma_alpha) * self._ewma_return
                )
        self._prev_mid = mid

        safe_vol = max(1e-5, volatility if math.isfinite(volatility) else 1e-3)

        obi_adj = self.obi_weight * spread * obi
        mom_adj = self.momentum_weight * mid * self._ewma_return
        raw_fv = micro + obi_adj + mom_adj

        # Bound deviation from mid within 3-sigma price band
        max_dev = max(2.0 * self.tick_size, 3.0 * safe_vol * mid)
        bounded_fv = max(mid - max_dev, min(mid + max_dev, raw_fv))
        bounded_fv = max(self.tick_size, round(bounded_fv, 6))

        # Confidence decays when volatility or spread widens sharply
        spread_bps = (spread / mid) * 10000.0 if mid > 0 else 0.0
        confidence = max(0.1, min(1.0, 1.0 / (1.0 + 50.0 * safe_vol + 0.01 * spread_bps)))

        return FairValueEstimate(
            fair_value=bounded_fv,
            mid_price=round(mid, 6),
            microprice=round(micro, 6),
            obi=round(obi, 6),
            short_term_return=round(self._ewma_return, 8),
            volatility=safe_vol,
            confidence=round(confidence, 4),
        )
