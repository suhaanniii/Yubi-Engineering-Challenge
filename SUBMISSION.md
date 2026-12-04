Problem Number & Title: Problem 3 – Adversarial Market-Making Agent

Candidate Name: Suhani Agarwal

Institution & Roll Identifier: VIT Vellore | 23BCE2074

GitHub Repository Link: https://github.com/suhaanniii/Yubi-Engineering-Challenge

Target Commit Hash: 87767a2b7e7308d36575d9887b8ae25af9151d27

---

## 1. Problem Definition

Market makers generate returns by continuously quoting passive bids and asks around fair value, capturing the bid-ask spread. However, they are acutely exposed to **adverse selection**—informed traders picking off stale quotes prior to price adjustments—and **inventory accumulation** during directional sweeps. This project builds an automated market-making agent that sustains resilient quoting profitability while enforcing strict risk and execution invariants under toxic flow.

## 2. Solution Approach with Use Case

Consider a quantitative trading team operating an electronic market maker exposed to mixed noise, trend, and informed takers:
1. **Data Integrity:** `MarketDataEngine` estimates EWMA/realized volatility and safely falls back on invalid, NaN, or crossed market ticks.
2. **Microstructure Fair Value & Quoting:** `FairValueEstimator` integrates microprice, multi-level Order Book Imbalance (OBI), and EWMA momentum into an Avellaneda–Stoikov quoting engine.
3. **Adverse-Selection Protection:** `ToxicityDetector` fuses OFI, VPIN buckets, burst ratio, drift alignment, and 5-step post-fill markouts; when toxicity rises, the agent attenuates spoofed OBI signals, widens spreads, trims exposed sizes, or temporarily pauses quoting.
4. **Risk-Gated Routing:** `RiskManager` verifies worst-case inventory, order size, exposure, volatility, and loss cutoffs prior to `ExecutionEngine` submission.

## 3. User Interface Design

The Streamlit + Plotly interface (`dashboard.py`) presents a prominent synthetic-data banner alongside sidebar controls for strategy type, market regime, PRNG seed, Avellaneda–Stoikov parameters ($\gamma, \kappa$), toxicity cutoffs, risk caps, latency, and fees. Five tabs visualize: (1) touch prices, microprice, fair value, agent quotes, book depth, and OBI; (2) toxicity score vs. half-spread, inventory trajectory, and markout histogram; (3) total/realized/unrealized P&L, drawdown, and fill statistics; (4) counterparty agent volume; and (5) paired multi-regime strategy comparisons.

## 4. System Architecture & Technical Approach

The codebase separates `MarketDataEngine`, `RLock`-synchronized `OrderBook` (FIFO price-time priority, microprice $P_{\text{micro}} = \frac{P_a V_b + P_b V_a}{V_b + V_a}$, OBI), `FairValueEstimator`, `AvellanedaStoikovModel` ($r = F_t - q\gamma\sigma_p^2\tau$, $\delta^* = \gamma\sigma_p^2\tau + \frac{2}{\gamma}\ln(1+\gamma/\kappa)$), `ToxicityDetector`, `RiskManager`, `ExecutionEngine`, and `LocalExchangeSimulator`. Five distinct adversaries (`RandomTrader`, `MomentumTrader`, `InformedTrader`, `AggressiveLiquidityTaker`, `AdversarialTrader`) stress-test quoting across five regimes. Built on Python 3.11, NumPy, Pandas, SciPy, Streamlit, Plotly, Pytest, Hypothesis, and Docker.

## 5. Invariants, Concurrency & Edge Conditions

Twelve system invariants are verified across 45 `pytest` tests, including `Hypothesis` property tests and `ThreadPoolExecutor` concurrency tests: worst-case inventory (`current + pending + qty <= max_inventory`), max order size, idempotent `trade_id` deduplication, partial-fill conservation (`filled + remaining == quantity`), zero fills on cancelled orders, exact P&L identity (`cash + inv * mid - initial_cash == realized + unrealized`), pre-trade risk validation, emergency-stop enforcement, corrupt-tick fallback, valid quote ordering (`bid < ask`), and volatility circuit breaking.

## 6. Empirical Benchmarks & Performance Metrics

Under identical assumptions (`$100,000` starting cash, `max_inventory=80`, `max_order_size=20`, `0.2` bps maker / `2.0` bps taker fees, 350 steps × 5 seeds × 5 regimes):

- **Aggregate Mean (25 runs/strategy):**
  - **Adaptive MM:** P&L `-$9.67`, Max Drawdown **`$51.35`**, Spread Capture **`$0.1306/u`**, Markout **`-$0.0097/u`**, Max \|Inv\| **`21.39`**, Fill Rate `12.6%`.
  - **Inventory-Aware MM:** P&L `-$18.11`, Drawdown `$71.45`, Spread Capture `$0.0683/u`, Markout `-$0.0421/u`, Max \|Inv\| `32.39`, Fill Rate `22.5%`.
  - **Fixed-Spread MM:** P&L `+$18.13`, Drawdown `$144.00`, Spread Capture `$0.0407/u`, Markout `-$0.0229/u`, Max \|Inv\| `78.85`, Fill Rate `42.3%`.
- **Normal Regime:** Adaptive delivers top Sharpe (**`0.731`** vs `0.410` Fixed), lowest drawdown (**`$21.50`** vs `$57.53`), and positive markout (**`+$0.0384/u`**).
- **Adverse-Selection Regime:** Adaptive limits losses to **`-$31.19`** (`$49.14` drawdown) versus Fixed **`-$85.58`** (`$172.55`) and AS **`-$89.84`**.

## 7. Trade-Off Analysis & Scalability Limits

**Trade-offs:** Toxicity-driven spread widening (`3.5x`) and halts cut drawdown by `64%` and peak inventory by `73%` relative to Fixed-Spread, trading off lower fill rates (`12.6%` vs `42.3%`) during trending volatility.

**10× Scaling Bottlenecks:** At 10× order velocity, Python `min`/`max` scans across price-level dictionaries, O(N) list cancellations, and DataFrame row accumulation limit throughput. Replacing level dicts with `sortedcontainers` trees, doubly-linked O(1) order nodes, and pre-allocated NumPy telemetry buffers eliminates these bottlenecks.

## 8. AI Assistance Audit Log (Mandatory)

AI coding assistance accelerated initial module scaffolding, Hypothesis property-test drafting, and Streamlit chart layout, while the candidate directed all system boundaries, Avellaneda–Stoikov parameterization, invariant specifications, and empirical evaluations.

**Real Bug Identified & Resolved:** Early backtests yielded negative spread capture (`-$0.16/u`). Auditing trade logs exposed two defects: (1) `_refresh_background_liquidity` inserted `EXCHANGE_LP` depth *prior* to MM re-quoting, causing passive LP orders to cross and snipe stale $t-1$ MM quotes after mid-price shifts; and (2) `AdaptiveMarketMaker` lacked post-only clamping when OBI shifted fair value past the touch. Making LP placement strictly non-crossing, adding post-only quote bounds, and attenuating spoofed OBI restored positive spread capture (`+$0.1306/u`) and positive normal-regime markouts.
