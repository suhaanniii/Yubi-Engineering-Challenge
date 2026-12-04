"""Market data simulation engine with volatility tracking and data validation."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, List, Optional

import numpy as np

from src.config import MarketConfig, MarketRegime, get_regime_params


@dataclass
class MarketEvent:
    """Discrete market event affecting volatility, liquidity, or true value."""

    step: int
    event_type: str
    magnitude: float
    description: str = ""


@dataclass
class MarketTick:
    """Validated market data snapshot at a discrete simulation step."""

    step: int
    timestamp: float
    bid: float
    ask: float
    mid: float
    last_price: float
    volume: float
    volatility: float
    true_value: float
    regime: MarketRegime
    depth_multiplier: float = 1.0
    event: Optional[str] = None
    is_valid: bool = True


class MarketDataValidationError(ValueError):
    """Raised when strict market data validation rejects a corrupt tick."""


class MarketDataEngine:
    """Generates simulated market ticks and validates external market updates."""

    def __init__(self, config: MarketConfig, seed: int = 42) -> None:
        self.config = config
        self.rng = np.random.default_rng(seed)
        self.regime = config.regime
        self._preset = get_regime_params(self.regime)

        self.step_count: int = 0
        self.true_value: float = float(config.initial_price)
        self.anchor_price: float = float(config.initial_price)
        self.current_vol: float = float(
            config.base_volatility * self._preset["vol_mult"]
        )
        self.depth_multiplier: float = float(self._preset["depth_mult"])

        self._return_window: Deque[float] = deque(maxlen=30)
        self._price_history: Deque[float] = deque(maxlen=100)
        self._price_history.append(self.true_value)

        self._scheduled_events: Dict[int, List[MarketEvent]] = {}
        self.invalid_tick_count: int = 0
        self.last_valid_tick: Optional[MarketTick] = self._build_initial_tick()

    def _round_tick(self, price: float) -> float:
        tick = self.config.tick_size
        return round(round(price / tick) * tick, 6)

    def _build_initial_tick(self) -> MarketTick:
        half_spread = max(
            self.config.tick_size,
            0.5 * self._preset["spread_ticks"] * self.config.tick_size,
        )
        bid = self._round_tick(self.true_value - half_spread)
        ask = self._round_tick(self.true_value + half_spread)
        if ask <= bid:
            ask = self._round_tick(bid + self.config.tick_size)
        mid = round(0.5 * (bid + ask), 6)
        return MarketTick(
            step=0,
            timestamp=0.0,
            bid=bid,
            ask=ask,
            mid=mid,
            last_price=mid,
            volume=0.0,
            volatility=self.current_vol,
            true_value=self.true_value,
            regime=self.regime,
            depth_multiplier=self.depth_multiplier,
            event=None,
            is_valid=True,
        )

    def schedule_event(self, event: MarketEvent) -> None:
        """Schedule a market event to be processed at a future step."""
        self._scheduled_events.setdefault(event.step, []).append(event)

    def set_regime(self, regime: MarketRegime) -> None:
        """Switch the market regime dynamically."""
        self.regime = regime
        self._preset = get_regime_params(regime)
        self.depth_multiplier = float(self._preset["depth_mult"])

    def _apply_event(self, event: MarketEvent) -> str:
        etype = event.event_type.upper()
        if etype == "VOLATILITY_SPIKE":
            self.current_vol = min(0.05, self.current_vol * max(1.0, event.magnitude))
        elif etype == "LIQUIDITY_DROP":
            self.depth_multiplier = max(0.1, self.depth_multiplier * min(1.0, event.magnitude))
        elif etype == "INFORMATION_SHOCK":
            self.true_value = max(
                self.config.tick_size * 10,
                self.true_value * (1.0 + event.magnitude),
            )
        elif etype == "MEAN_REVERT_RESET":
            self.anchor_price = self.true_value
        return f"{etype}:{event.magnitude:+.4f}"

    def step(self) -> MarketTick:
        """Advance the market simulation by one step and return a validated tick."""
        self.step_count += 1
        event_notes: List[str] = []

        # Decay temporary shocks back toward regime baseline
        target_vol = self.config.base_volatility * self._preset["vol_mult"]
        self.current_vol = 0.85 * self.current_vol + 0.15 * target_vol
        target_depth = self._preset["depth_mult"]
        self.depth_multiplier = 0.90 * self.depth_multiplier + 0.10 * target_depth

        if self.step_count in self._scheduled_events:
            for ev in self._scheduled_events[self.step_count]:
                event_notes.append(self._apply_event(ev))

        # Ornstein-Uhlenbeck drift + diffusion + occasional Poisson jump
        prev_true = self.true_value
        reversion = self.config.mean_reversion * (self.anchor_price - prev_true)
        shock = self.rng.normal(0.0, self.current_vol * prev_true)

        jump = 0.0
        jump_prob = self._preset["jump_prob"]
        if self.rng.random() < jump_prob:
            jump_ret = self.rng.normal(0.0, self._preset["jump_std"])
            jump = prev_true * jump_ret
            event_notes.append(f"JUMP:{jump_ret:+.4f}")

        new_true = max(self.config.tick_size * 10, prev_true + reversion + shock + jump)
        log_ret = math.log(new_true / prev_true) if prev_true > 0 else 0.0

        self.true_value = new_true
        self._return_window.append(log_ret)
        self._price_history.append(new_true)

        # EWMA + rolling realized volatility update
        ewma_var = 0.88 * (self.current_vol ** 2) + 0.12 * (log_ret ** 2)
        self.current_vol = max(1e-5, math.sqrt(ewma_var))

        # Public quote lags true_value slightly during adverse-selection regimes
        if self.regime == MarketRegime.ADVERSE_SELECTION and self.last_valid_tick is not None:
            public_center = 0.55 * new_true + 0.45 * self.last_valid_tick.mid
        else:
            public_center = new_true

        vol_spread_ticks = max(
            1,
            int(round((self.current_vol / max(self.config.base_volatility, 1e-6)) * 2)),
        )
        half_spread = max(
            self.config.tick_size,
            0.5 * max(self._preset["spread_ticks"], vol_spread_ticks) * self.config.tick_size,
        )

        bid = self._round_tick(public_center - half_spread)
        ask = self._round_tick(public_center + half_spread)
        if ask <= bid:
            ask = self._round_tick(bid + self.config.tick_size)
        mid = round(0.5 * (bid + ask), 6)

        volume = float(max(1.0, self.rng.lognormal(mean=3.0, sigma=0.5)))
        tick = MarketTick(
            step=self.step_count,
            timestamp=self.step_count * self.config.dt,
            bid=bid,
            ask=ask,
            mid=mid,
            last_price=mid,
            volume=volume,
            volatility=self.calculate_volatility(),
            true_value=round(new_true, 6),
            regime=self.regime,
            depth_multiplier=self.depth_multiplier,
            event="; ".join(event_notes) if event_notes else None,
            is_valid=True,
        )
        self.last_valid_tick = tick
        return tick

    def calculate_volatility(self) -> float:
        """Return rolling realized volatility blended with EWMA volatility."""
        if len(self._return_window) < 3:
            return float(self.current_vol)
        arr = np.asarray(self._return_window, dtype=float)
        realized = float(np.std(arr, ddof=1))
        return max(1e-5, 0.3 * realized + 0.7 * self.current_vol)

    @staticmethod
    def validate_tick_data(raw: Dict[str, object]) -> bool:
        """Validate raw tick fields against finiteness, positivity, and spread logic."""
        required = ("bid", "ask")
        for key in required:
            if key not in raw or raw[key] is None:
                return False
        try:
            bid = float(raw["bid"])  # type: ignore[arg-type]
            ask = float(raw["ask"])  # type: ignore[arg-type]
            vol = float(raw.get("volume", 0.0) or 0.0)  # type: ignore[arg-type]
            volatility = float(raw.get("volatility", 0.0) or 0.0)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return False

        if not (
            math.isfinite(bid)
            and math.isfinite(ask)
            and math.isfinite(vol)
            and math.isfinite(volatility)
        ):
            return False
        if bid <= 0.0 or ask <= 0.0 or ask <= bid:
            return False
        if vol < 0.0 or volatility < 0.0:
            return False
        if "mid" in raw and raw["mid"] is not None:
            try:
                mid = float(raw["mid"])  # type: ignore[arg-type]
            except (TypeError, ValueError):
                return False
            if not math.isfinite(mid) or mid <= 0.0:
                return False
        return True

    def process_external_tick(self, raw: Dict[str, object], step: int) -> MarketTick:
        """
        Safely ingest an external/untrusted tick dictionary.

        Invalid or missing data increments `invalid_tick_count` and falls back to
        the last known valid tick with `is_valid=False` so system state is never
        corrupted (Invariant 10).
        """
        if not self.validate_tick_data(raw):
            self.invalid_tick_count += 1
            if self.last_valid_tick is None:
                raise MarketDataValidationError("Invalid initial market data.")
            fallback = self.last_valid_tick
            return MarketTick(
                step=step,
                timestamp=float(step * self.config.dt),
                bid=fallback.bid,
                ask=fallback.ask,
                mid=fallback.mid,
                last_price=fallback.last_price,
                volume=0.0,
                volatility=fallback.volatility,
                true_value=fallback.true_value,
                regime=self.regime,
                depth_multiplier=fallback.depth_multiplier,
                event="INVALID_DATA_FALLBACK",
                is_valid=False,
            )

        bid = self._round_tick(float(raw["bid"]))  # type: ignore[arg-type]
        ask = self._round_tick(float(raw["ask"]))  # type: ignore[arg-type]
        if ask <= bid:
            ask = self._round_tick(bid + self.config.tick_size)
        mid = round(0.5 * (bid + ask), 6)
        last_price = float(raw.get("last_price") or mid)  # type: ignore[arg-type]
        if not math.isfinite(last_price) or last_price <= 0:
            last_price = mid
        volume = float(raw.get("volume") or 0.0)  # type: ignore[arg-type]
        vol = float(raw.get("volatility") or self.calculate_volatility())  # type: ignore[arg-type]
        true_val = float(raw.get("true_value") or mid)  # type: ignore[arg-type]
        if not math.isfinite(true_val) or true_val <= 0:
            true_val = mid

        prev_mid = self.last_valid_tick.mid if self.last_valid_tick else mid
        if prev_mid > 0 and mid > 0:
            self._return_window.append(math.log(mid / prev_mid))
        self.current_vol = max(1e-5, vol)

        tick = MarketTick(
            step=step,
            timestamp=float(step * self.config.dt),
            bid=bid,
            ask=ask,
            mid=mid,
            last_price=last_price,
            volume=volume,
            volatility=self.calculate_volatility(),
            true_value=true_val,
            regime=self.regime,
            depth_multiplier=self.depth_multiplier,
            event=None,
            is_valid=True,
        )
        self.last_valid_tick = tick
        return tick
