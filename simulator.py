"""Self-contained exchange simulator supporting price-time priority, latency, fees, and counterparties."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.adversarial_agents import AdversarialAgent, AgentOrderIntent, build_adversarial_agents
from src.config import OrderType, Side, SimulationConfig
from src.execution import ExecutionEngine
from src.market_data import MarketDataEngine, MarketEvent, MarketTick
from src.market_maker import MarketMakerStrategy, QuoteDecision, build_strategy
from src.order_book import BookLevel, OrderBook, Trade
from src.risk_manager import RiskManager
from src.toxicity import ToxicityDetector, ToxicityMetrics


@dataclass
class PendingLatencyOrder:
    """Order delayed in transit due to simulated exchange latency."""

    release_step: int
    side: Side
    price: Optional[float]
    quantity: float
    order_type: OrderType
    reference_price: float
    volatility: float


@dataclass
class SimulationResult:
    """Complete output of a single simulation run."""

    config: SimulationConfig
    strategy_name: str
    history_df: pd.DataFrame
    trades: List[Trade]
    agent_stats: Dict[str, Dict[str, float]]
    final_book_snapshot: Tuple[List[BookLevel], List[BookLevel]]
    mm_submitted_sides: int
    mm_filled_orders: int
    mm_rejected_orders: int
    emergency_stopped: bool
    stop_reason: Optional[str]
    execution_engine: ExecutionEngine = field(repr=False)
    toxicity_detector: ToxicityDetector = field(repr=False)


class LocalExchangeSimulator:
    """
    Event-driven local exchange simulator.

    Models:
      - Limit & market orders with strict price-time priority
      - Background liquidity ladder around tick bid/ask for realistic queue depth
      - Configurable order latency (step-based transit queue)
      - Maker/taker transaction fees
      - Adversarial counterparties (Random, Momentum, Informed, Aggressive, Adversarial)
      - Full step-by-step telemetry and trade ledger
    """

    MM_OWNER = "MARKET_MAKER"
    LP_OWNER = "EXCHANGE_LP"

    def __init__(self, config: SimulationConfig) -> None:
        self.config = config
        self.rng = np.random.default_rng(config.seed)

        self.market_engine = MarketDataEngine(config.market, seed=config.seed)
        self.order_book = OrderBook(
            tick_size=config.exchange.tick_size,
            maker_fee_bps=config.exchange.maker_fee_bps,
            taker_fee_bps=config.exchange.taker_fee_bps,
        )
        self.risk_manager = RiskManager(
            config.risk, initial_cash=config.exchange.initial_cash
        )
        self.execution_engine = ExecutionEngine(
            owner=self.MM_OWNER,
            order_book=self.order_book,
            risk_manager=self.risk_manager,
            initial_cash=config.exchange.initial_cash,
        )
        self.strategy: MarketMakerStrategy = build_strategy(
            strategy_type=config.strategy.strategy_type,
            strategy_config=config.strategy,
            risk_config=config.risk,
            tick_size=config.exchange.tick_size,
        )
        self.toxicity_detector = ToxicityDetector(
            markout_horizon=config.strategy.markout_horizon,
            spread_multiplier_gain=config.strategy.toxicity_spread_multiplier,
            size_reduction_gain=config.strategy.toxicity_size_reduction,
            halt_threshold=config.strategy.toxicity_halt_threshold,
            mm_owner=self.MM_OWNER,
        )
        self.agents: List[AdversarialAgent] = (
            build_adversarial_agents(config.market.regime, seed=config.seed)
            if config.enable_adversarial
            else []
        )

        self._lp_seq: int = 0
        self._agent_seq: int = 0
        self._latency_queue: List[PendingLatencyOrder] = []
        self._active_mm_bid_id: Optional[str] = None
        self._active_mm_ask_id: Optional[str] = None
        self._mm_submitted_sides: int = 0

        self.agent_stats: Dict[str, Dict[str, float]] = {
            agent.agent_type: {"orders": 0.0, "trades": 0.0, "volume": 0.0}
            for agent in self.agents
        }

    def schedule_market_event(self, event: MarketEvent) -> None:
        """Forward a discrete market event to the market data engine."""
        self.market_engine.schedule_event(event)

    def _refresh_background_liquidity(self, tick: MarketTick, step: int) -> None:
        """Replace background LP ladder around current market touch."""
        self.order_book.cancel_owner_orders(self.LP_OWNER)
        levels = self.config.exchange.background_levels
        base_sz = self.config.exchange.background_level_size * max(0.15, tick.depth_multiplier)
        t_sz = self.config.exchange.tick_size

        for lvl in range(levels):
            qty = max(1.0, round(base_sz * (1.0 + 0.35 * lvl), 1))
            bid_p = max(t_sz, round(tick.bid - lvl * t_sz, 6))
            ask_p = max(bid_p + t_sz, round(tick.ask + lvl * t_sz, 6))

            cur_best_ask = self.order_book.best_ask()
            if cur_best_ask is None or bid_p < cur_best_ask - 1e-6:
                self._lp_seq += 1
                self.order_book.submit_order(
                    order_id=f"LP-B-{step}-{self._lp_seq}",
                    owner=self.LP_OWNER,
                    side=Side.BUY,
                    order_type=OrderType.LIMIT,
                    quantity=qty,
                    price=bid_p,
                    timestamp=step,
                )

            cur_best_bid = self.order_book.best_bid()
            if cur_best_bid is None or ask_p > cur_best_bid + 1e-6:
                self._lp_seq += 1
                self.order_book.submit_order(
                    order_id=f"LP-A-{step}-{self._lp_seq}",
                    owner=self.LP_OWNER,
                    side=Side.SELL,
                    order_type=OrderType.LIMIT,
                    quantity=qty,
                    price=ask_p,
                    timestamp=step,
                )

    def _sync_mm_quotes(
        self,
        quote: QuoteDecision,
        tick: MarketTick,
        step: int,
    ) -> None:
        """Update market-maker orders in the book while preserving queue position when unchanged."""
        # If halted or emergency stopped, cancel active MM quotes immediately
        if quote.halted or self.risk_manager.state.emergency_stop or self.risk_manager.is_volatility_halted(tick.volatility):
            self.execution_engine.cancel_all_orders()
            self._active_mm_bid_id = None
            self._active_mm_ask_id = None
            return

        if not self.risk_manager.validate_quote_pair(quote.bid_price, quote.ask_price):
            self.execution_engine.cancel_all_orders()
            self._active_mm_bid_id = None
            self._active_mm_ask_id = None
            return

        # Reconcile bid side
        self._active_mm_bid_id = self._reconcile_side(
            existing_id=self._active_mm_bid_id,
            side=Side.BUY,
            target_price=quote.bid_price,
            target_size=quote.bid_size,
            tick=tick,
            step=step,
        )
        # Reconcile ask side
        self._active_mm_ask_id = self._reconcile_side(
            existing_id=self._active_mm_ask_id,
            side=Side.SELL,
            target_price=quote.ask_price,
            target_size=quote.ask_size,
            tick=tick,
            step=step,
        )

    def _reconcile_side(
        self,
        existing_id: Optional[str],
        side: Side,
        target_price: Optional[float],
        target_size: float,
        tick: MarketTick,
        step: int,
    ) -> Optional[str]:
        if existing_id is not None:
            existing_order = self.execution_engine.submitted_orders.get(existing_id)
            if existing_order is not None and existing_order.status.is_active:
                same_price = (
                    target_price is not None
                    and existing_order.price is not None
                    and abs(existing_order.price - target_price) < 1e-6
                )
                same_size = abs(existing_order.remaining_quantity - target_size) < 0.5
                if same_price and same_size:
                    return existing_id
            self.execution_engine.cancel_order(existing_id)

        if target_price is None or target_size <= 0.0:
            return None

        self._mm_submitted_sides += 1
        if self.config.exchange.latency_steps > 0:
            self._latency_queue.append(
                PendingLatencyOrder(
                    release_step=step + self.config.exchange.latency_steps,
                    side=side,
                    price=target_price,
                    quantity=target_size,
                    order_type=OrderType.LIMIT,
                    reference_price=tick.mid,
                    volatility=tick.volatility,
                )
            )
            return None

        order, _ = self.execution_engine.submit_order(
            side=side,
            quantity=target_size,
            price=target_price,
            order_type=OrderType.LIMIT,
            step=step,
            reference_price=tick.mid,
            volatility=tick.volatility,
        )
        return order.order_id if (order is not None and order.status.is_active) else None

    def _release_latency_orders(self, step: int) -> None:
        """Submit orders whose simulated transit latency has elapsed."""
        if not self._latency_queue:
            return
        due = [item for item in self._latency_queue if item.release_step <= step]
        self._latency_queue = [item for item in self._latency_queue if item.release_step > step]
        for item in due:
            order, _ = self.execution_engine.submit_order(
                side=item.side,
                quantity=item.quantity,
                price=item.price,
                order_type=item.order_type,
                step=step,
                reference_price=item.reference_price,
                volatility=item.volatility,
            )
            if order is not None and order.status.is_active:
                if item.side == Side.BUY:
                    self._active_mm_bid_id = order.order_id
                else:
                    self._active_mm_ask_id = order.order_id

    def _execute_agent_intents(
        self, intents: List[AgentOrderIntent], step: int
    ) -> List[Trade]:
        step_trades: List[Trade] = []
        owner_to_type = {a.name: a.agent_type for a in self.agents}
        for intent in intents:
            if intent.cancel_previous:
                self.order_book.cancel_owner_orders(intent.owner)
            self._agent_seq += 1
            oid = f"{intent.owner}-{step}-{self._agent_seq}"
            _, trades = self.order_book.submit_order(
                order_id=oid,
                owner=intent.owner,
                side=intent.side,
                order_type=intent.order_type,
                quantity=intent.quantity,
                price=intent.price,
                timestamp=step,
            )
            stats = self.agent_stats.setdefault(
                intent.agent_type, {"orders": 0.0, "trades": 0.0, "volume": 0.0}
            )
            stats["orders"] += 1.0

            for tr in trades:
                step_trades.append(tr)
                if tr.maker_owner == self.MM_OWNER or tr.taker_owner == self.MM_OWNER:
                    self.execution_engine.process_trade(tr)
                if tr.taker_owner in owner_to_type:
                    atype = owner_to_type[tr.taker_owner]
                    self.agent_stats[atype]["trades"] += 1.0
                    self.agent_stats[atype]["volume"] += tr.quantity
        return step_trades

    def run(self) -> SimulationResult:
        """Run the full simulation episode and return structured telemetry."""
        records: List[Dict[str, object]] = []
        last_tox: Optional[ToxicityMetrics] = None

        for step in range(1, self.config.n_steps + 1):
            tick = self.market_engine.step()
            self._refresh_background_liquidity(tick, step)
            self._release_latency_orders(step)

            # Check loss/vol limits before quoting
            unreal = self.execution_engine.unrealized_pnl(tick.mid)
            self.risk_manager.update_metrics(
                inventory=self.execution_engine.inventory,
                cash=self.execution_engine.cash,
                realized_pnl=self.execution_engine.realized_pnl,
                unrealized_pnl=unreal,
                mid_price=tick.mid,
                volatility=tick.volatility,
            )

            quote = self.strategy.generate_quotes(
                tick=tick,
                order_book=self.order_book,
                inventory=self.execution_engine.inventory,
                step=step,
                total_steps=self.config.n_steps,
                toxicity=last_tox,
            )
            self._sync_mm_quotes(quote, tick, step)
            pre_trade_mid = self.order_book.mid_price() or tick.mid

            # Adversarial and background order flow
            all_intents: List[AgentOrderIntent] = []
            for agent in self.agents:
                all_intents.extend(
                    agent.generate_orders(
                        step=step,
                        tick=tick,
                        order_book=self.order_book,
                        mm_bid=quote.bid_price,
                        mm_ask=quote.ask_price,
                        mm_inventory=self.execution_engine.inventory,
                    )
                )
            step_trades = self._execute_agent_intents(all_intents, step)

            book_mid = self.order_book.mid_price() or tick.mid
            micro = self.order_book.microprice() or book_mid
            best_bid = self.order_book.best_bid() or tick.bid
            best_ask = self.order_book.best_ask() or tick.ask
            obi = self.order_book.order_book_imbalance(levels=3)

            last_tox = self.toxicity_detector.record_step(
                step=step,
                mid_price=book_mid,
                step_trades=step_trades,
            )

            # Update portfolio mark-to-market after step trades
            unreal = self.execution_engine.unrealized_pnl(book_mid)
            risk_state = self.risk_manager.update_metrics(
                inventory=self.execution_engine.inventory,
                cash=self.execution_engine.cash,
                realized_pnl=self.execution_engine.realized_pnl,
                unrealized_pnl=unreal,
                mid_price=book_mid,
                volatility=tick.volatility,
            )
            if risk_state.emergency_stop:
                self.execution_engine.cancel_all_orders()

            mm_trades_in_step = sum(
                1 for t in step_trades if t.maker_owner == self.MM_OWNER or t.taker_owner == self.MM_OWNER
            )

            records.append(
                {
                    "step": step,
                    "true_value": tick.true_value,
                    "market_bid": tick.bid,
                    "market_ask": tick.ask,
                    "best_bid": best_bid,
                    "best_ask": best_ask,
                    "pre_trade_mid": pre_trade_mid,
                    "mid_price": book_mid,
                    "microprice": micro,
                    "fair_value": quote.fair_value,
                    "reservation_price": quote.reservation_price,
                    "mm_bid": quote.bid_price,
                    "mm_ask": quote.ask_price,
                    "mm_bid_size": quote.bid_size,
                    "mm_ask_size": quote.ask_size,
                    "half_spread": quote.half_spread,
                    "obi": obi,
                    "volatility": tick.volatility,
                    "inventory": self.execution_engine.inventory,
                    "cash": self.execution_engine.cash,
                    "realized_pnl": self.execution_engine.realized_pnl,
                    "unrealized_pnl": unreal,
                    "total_pnl": risk_state.total_pnl,
                    "drawdown": risk_state.drawdown,
                    "total_fees": self.execution_engine.total_fees,
                    "toxicity_score": last_tox.toxicity_score,
                    "ofi": last_tox.order_flow_imbalance,
                    "vpin_proxy": last_tox.vpin_proxy,
                    "avg_markout": last_tox.avg_markout,
                    "halted": quote.halted or risk_state.emergency_stop,
                    "emergency_stop": risk_state.emergency_stop,
                    "step_trades": len(step_trades),
                    "mm_step_trades": mm_trades_in_step,
                    "event": tick.event or "",
                }
            )

        history_df = pd.DataFrame(records)
        mm_filled = sum(
            1
            for o in self.execution_engine.submitted_orders.values()
            if o.filled_quantity > 0
        )
        final_book = self.order_book.depth(levels=8)
        return SimulationResult(
            config=self.config,
            strategy_name=self.strategy.name,
            history_df=history_df,
            trades=list(self.order_book.trades),
            agent_stats=self.agent_stats,
            final_book_snapshot=final_book,
            mm_submitted_sides=self._mm_submitted_sides,
            mm_filled_orders=mm_filled,
            mm_rejected_orders=self.execution_engine.rejected_count,
            emergency_stopped=self.risk_manager.state.emergency_stop,
            stop_reason=self.risk_manager.state.stop_reason,
            execution_engine=self.execution_engine,
            toxicity_detector=self.toxicity_detector,
        )
