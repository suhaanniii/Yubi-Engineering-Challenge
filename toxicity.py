"""Real-time order-flow toxicity scoring and post-trade adverse-selection markout monitor."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Deque, List, Tuple

import numpy as np

from src.config import Side
from src.order_book import Trade


@dataclass(frozen=True)
class ToxicityMetrics:
    """Real-time toxic order flow and adverse selection metrics."""

    toxicity_score: float
    order_flow_imbalance: float
    vpin_proxy: float
    aggressive_trade_ratio: float
    avg_markout: float
    recent_markout: float
    is_toxic: bool
    halt_quoting: bool
    spread_multiplier: float
    size_multiplier: float


@dataclass
class PendingMarkout:
    """Tracks a market-maker fill awaiting future mid-price markout evaluation."""

    fill_step: int
    mm_side: Side
    fill_price: float
    quantity: float
    evaluated: bool = False
    markout_value: float = 0.0


class ToxicityDetector:
    """
    Detects toxic order flow and adverse selection using:
      1. Signed Order Flow Imbalance (OFI) over a rolling trade window.
      2. Volume-synchronized toxicity proxy (VPIN-inspired imbalance over buckets).
      3. Aggressive trade arrival burst ratio relative to baseline volume.
      4. Short-term price drift alignment with aggressive flow.
      5. Realized post-fill adverse-selection markouts:
             markout = side_sign * (mid_{t+h} - fill_price)
         Negative markout indicates the market maker was picked off by informed flow.
    """

    def __init__(
        self,
        window_size: int = 30,
        bucket_volume: float = 50.0,
        markout_horizon: int = 5,
        spread_multiplier_gain: float = 3.0,
        size_reduction_gain: float = 0.75,
        halt_threshold: float = 0.82,
        mm_owner: str = "MARKET_MAKER",
    ) -> None:
        self.window_size = window_size
        self.bucket_volume = max(1.0, bucket_volume)
        self.markout_horizon = markout_horizon
        self.spread_multiplier_gain = spread_multiplier_gain
        self.size_reduction_gain = size_reduction_gain
        self.halt_threshold = halt_threshold
        self.mm_owner = mm_owner

        self._recent_trades: Deque[Trade] = deque(maxlen=window_size)
        self._step_volumes: Deque[float] = deque(maxlen=40)
        self._mid_history: Deque[Tuple[int, float]] = deque(maxlen=40)

        # VPIN bucket state
        self._bucket_imbalances: Deque[float] = deque(maxlen=10)
        self._curr_buy_vol: float = 0.0
        self._curr_sell_vol: float = 0.0

        # Markout tracking
        self._pending_markouts: Deque[PendingMarkout] = deque(maxlen=200)
        self.completed_markouts: List[float] = []

        self._last_score: float = 0.0

    def record_step(self, step: int, mid_price: float, step_trades: List[Trade]) -> ToxicityMetrics:
        """Ingest step trades and mid-price, evaluate matured markouts, and compute toxicity."""
        self._mid_history.append((step, mid_price))

        step_vol = 0.0
        for tr in step_trades:
            self._recent_trades.append(tr)
            step_vol += tr.quantity

            if tr.aggressor_side == Side.BUY:
                self._curr_buy_vol += tr.quantity
            else:
                self._curr_sell_vol += tr.quantity

            total_bucket = self._curr_buy_vol + self._curr_sell_vol
            if total_bucket >= self.bucket_volume:
                imb = abs(self._curr_buy_vol - self._curr_sell_vol) / total_bucket
                self._bucket_imbalances.append(imb)
                self._curr_buy_vol = 0.0
                self._curr_sell_vol = 0.0

            # Track market maker fills for markout analysis
            if tr.maker_owner == self.mm_owner:
                mm_side = tr.aggressor_side.opposite()
                self._pending_markouts.append(
                    PendingMarkout(
                        fill_step=step,
                        mm_side=mm_side,
                        fill_price=tr.price,
                        quantity=tr.quantity,
                    )
                )
            elif tr.taker_owner == self.mm_owner:
                self._pending_markouts.append(
                    PendingMarkout(
                        fill_step=step,
                        mm_side=tr.aggressor_side,
                        fill_price=tr.price,
                        quantity=tr.quantity,
                    )
                )

        self._step_volumes.append(step_vol)

        # Evaluate matured markouts
        recent_evals: List[float] = []
        for pm in self._pending_markouts:
            if not pm.evaluated and step - pm.fill_step >= self.markout_horizon:
                sign = 1.0 if pm.mm_side == Side.BUY else -1.0
                pm.markout_value = sign * (mid_price - pm.fill_price)
                pm.evaluated = True
                self.completed_markouts.append(pm.markout_value)
                recent_evals.append(pm.markout_value)

        return self.compute_metrics(mid_price=mid_price, latest_markouts=recent_evals)

    def compute_metrics(
        self, mid_price: float, latest_markouts: List[float] | None = None
    ) -> ToxicityMetrics:
        """Calculate normalized toxicity score and adaptive quoting multipliers."""
        # 1. Order Flow Imbalance (OFI)
        buy_vol = sum(t.quantity for t in self._recent_trades if t.aggressor_side == Side.BUY)
        sell_vol = sum(t.quantity for t in self._recent_trades if t.aggressor_side == Side.SELL)
        total_vol = buy_vol + sell_vol
        ofi = (buy_vol - sell_vol) / total_vol if total_vol > 1e-9 else 0.0

        # 2. VPIN proxy across completed buckets + current partial bucket
        vpin_vals = list(self._bucket_imbalances)
        curr_tot = self._curr_buy_vol + self._curr_sell_vol
        if curr_tot > 1e-9:
            vpin_vals.append(abs(self._curr_buy_vol - self._curr_sell_vol) / curr_tot)
        vpin_proxy = float(np.mean(vpin_vals)) if vpin_vals else abs(ofi)

        # 3. Aggressive burst ratio (latest step volume vs trailing baseline)
        if len(self._step_volumes) >= 5:
            baseline = max(1.0, float(np.mean(list(self._step_volumes)[:-1])))
            latest_vol = self._step_volumes[-1]
            burst_ratio = min(3.0, latest_vol / baseline) / 3.0
        else:
            burst_ratio = 0.0

        # 4. Short-term directional price alignment with OFI
        drift_alignment = 0.0
        if len(self._mid_history) >= 5:
            p_old = self._mid_history[-5][1]
            p_now = self._mid_history[-1][1]
            if p_old > 0:
                ret = (p_now - p_old) / p_old
                # Positive when flow and subsequent price move point same direction
                signed_align = max(0.0, ofi * (ret * 200.0))
                drift_alignment = min(1.0, signed_align)

        # 5. Adverse-selection markout pressure (negative markout => high toxicity)
        avg_markout = (
            float(np.mean(self.completed_markouts[-20:])) if self.completed_markouts else 0.0
        )
        recent_markout = (
            float(np.mean(latest_markouts))
            if latest_markouts
            else (self.completed_markouts[-1] if self.completed_markouts else 0.0)
        )
        scale = max(0.02, mid_price * 0.002)
        markout_penalty = max(0.0, min(1.0, -avg_markout / scale))

        raw_score = (
            0.35 * abs(ofi)
            + 0.25 * vpin_proxy
            + 0.15 * burst_ratio
            + 0.10 * drift_alignment
            + 0.15 * markout_penalty
        )
        # Smooth score with EWMA to react promptly while avoiding single-tick flicker
        score = max(0.0, min(1.0, 0.55 * raw_score + 0.45 * self._last_score))
        if not math.isfinite(score):
            score = 0.0
        self._last_score = score

        halt = score >= self.halt_threshold
        is_toxic = score >= 0.45
        spread_mult = 1.0 + self.spread_multiplier_gain * (score ** 1.3)
        size_mult = max(0.15, 1.0 - self.size_reduction_gain * score)

        return ToxicityMetrics(
            toxicity_score=round(score, 4),
            order_flow_imbalance=round(ofi, 4),
            vpin_proxy=round(vpin_proxy, 4),
            aggressive_trade_ratio=round(burst_ratio, 4),
            avg_markout=round(avg_markout, 6),
            recent_markout=round(recent_markout, 6),
            is_toxic=is_toxic,
            halt_quoting=halt,
            spread_multiplier=round(spread_mult, 4),
            size_multiplier=round(size_mult, 4),
        )
