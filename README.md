# Problem 3 — Adversarial Market-Making Agent

> **Problem Statement:** "Architect an automated market-making agent capable of executing profitable quoting strategies while remaining resilient against adverse selection and toxic order flow."

---

## Overview & Motivation

Electronic market makers continuously provide two-sided liquidity by posting passive bid and ask orders around an inferred fair value, capturing the bid-ask spread across trades. In practice, naive spread quoting suffers severely from **adverse selection**—informed participants sniping stale quotes ahead of price discovery—and **inventory accumulation** during sustained directional flow.

This repository implements a complete, reproducible quantitative trading and simulation suite built around:
- A microstructure-informed **Adaptive Toxicity-Aware Market Maker** extending the **Avellaneda–Stoikov (2008)** quoting framework.
- Real-time **flow toxicity analytics** (signed Order Flow Imbalance, VPIN-inspired volume buckets, trade burst ratios, and post-fill markout tracking) coupled with anti-spoofing filtering and dynamic quoting halts.
- A thread-safe **Local Exchange Simulator** modeling FIFO price-time priority, queue positioning, partial fills, configurable transit latency, and maker/taker fees.
- **Five distinct counterparty agents** that stress-test quoting resilience across five market regimes.
- Strict **pre-trade risk invariants** validated with `pytest`, `Hypothesis` property tests, and concurrent stress tests.
- An interactive **Streamlit + Plotly** analytical dashboard.

---

## Technology Stack

- **Runtime:** Python 3.11 (Docker target; locally verified on Python 3.12.7)
- **Quantitative Computing:** NumPy `1.26.3`, Pandas `2.1.4`, SciPy `1.13.1`
- **Visualization:** Streamlit `1.37.1`, Plotly `5.24.1`
- **Verification:** Pytest `8.3.5`, Hypothesis `6.170.28`
- **Packaging:** Docker (`python:3.11-slim`) & `Makefile`

---

## System Architecture

```mermaid
flowchart LR
    MD["MarketDataEngine\n(Latent Value, Vol, Shocks)"] --> SIM["LocalExchangeSimulator"]
    ADV["Adversarial Counterparties\n(5 Agent Archetypes)"] --> SIM
    SIM --> OB["OrderBook\n(Price-Time Priority, Microprice)"]
    OB --> FV["FairValueEstimator\n(Microprice, OBI, EWMA)"]
    OB --> TOX["ToxicityDetector\n(OFI, VPIN, Markout)"]
    FV --> MM["MarketMakerStrategy\n(Fixed / AS / Adaptive)"]
    TOX --> MM
    MM --> RM["RiskManager\n(Inventory, Loss & Vol Gates)"]
    RM --> EXE["ExecutionEngine\n(Deduplication, Accounting)"]
    EXE --> OB
    SIM --> BT["BacktestRunner & Analytics"]
    BT --> UI["Streamlit Dashboard"]
```

---

## Component Breakdown

| File | Role |
| :--- | :--- |
| [config.py](src/config.py) | Typed configuration dataclasses, enums (`MarketRegime`, `StrategyType`, `Side`, `OrderStatus`), and regime presets. |
| [market_data.py](src/market_data.py) | Ornstein–Uhlenbeck + jump-diffusion tick generator, rolling/EWMA volatility estimator, discrete event handler, and strict validation against NaN/Inf/crossed quotes. |
| [order_book.py](src/order_book.py) | `RLock`-guarded limit order book enforcing FIFO price-time priority, partial fills, cancellations, depth snapshots, OBI, microprice, and queue-ahead tracking. |
| [fair_value.py](src/fair_value.py) | Combines top-of-book microprice, multi-level OBI, and EWMA log-return drift within 3-sigma volatility bounds. |
| [avellaneda_stoikov.py](src/avellaneda_stoikov.py) | Computes reservation prices, optimal total spreads, and conservative tick-rounded bid/ask pairs. |
| [toxicity.py](src/toxicity.py) | Evaluates OFI, VPIN volume buckets, burst intensity, drift alignment, and 5-step post-fill markouts into a `[0, 1]` toxicity score. |
| [market_maker.py](src/market_maker.py) | Abstract `MarketMakerStrategy` interface with `FixedSpreadMarketMaker`, `InventoryAwareMarketMaker`, and `AdaptiveMarketMaker` (including post-only clamping and anti-spoofing OBI attenuation). |
| [risk_manager.py](src/risk_manager.py) | Enforces pre-trade worst-case inventory bounds, single-order caps, notional limits, volatility circuit breakers, and cumulative loss emergency stops. |
| [execution.py](src/execution.py) | Risk-gated order routing, idempotent trade-ID deduplication, cancelled-order protection, and exact average-cost P&L accounting. |
| [adversarial_agents.py](src/adversarial_agents.py) | Implements `RandomTrader`, `MomentumTrader`, `InformedTrader`, `AggressiveLiquidityTaker`, and `AdversarialTrader`. |
| [simulator.py](src/simulator.py) | Coordinates background passive LP depth, transit latency queue, matching, fees, and step telemetry. |
| [backtesting.py](src/backtesting.py) | Runs paired-seed comparative benchmarks across all 3 strategies and 5 market regimes. |
| [analytics.py](src/analytics.py) | Derives realized/unrealized P&L, Sharpe/Sortino ratios, max drawdown, fill rate, spread capture, markouts, inventory metrics, and fees. |
| [main.py](src/main.py) | CLI entrypoint executing an illustrative adversarial session and full cross-regime benchmark suite. |
| [dashboard.py](dashboard.py) | Interactive Streamlit + Plotly web interface with explicit simulated-data labeling. |

---

## Quantitative Methodology

### Fair Value Modeling
Top-of-book **microprice** captures immediate queue imbalance:
$$P_{\text{micro}} = \frac{P_{\text{ask}} V_{\text{bid},1} + P_{\text{bid}} V_{\text{ask},1}}{V_{\text{bid},1} + V_{\text{ask},1}}$$

Integrating multi-level Order Book Imbalance ($OBI_k \in [-1, 1]$) and EWMA return momentum ($r_{\text{ewma},t}$):
$$F_t = \text{clamp}\!\left(P_{\text{micro}} + w_{\text{obi}} \cdot s_t \cdot OBI_k + w_{\text{mom}} \cdot P_{\text{mid}} \cdot r_{\text{ewma},t},\; P_{\text{mid}} \pm 3\sigma_t P_{\text{mid}}\right)$$

### Avellaneda–Stoikov Quoting Core
With price-unit volatility $\sigma_p = \sigma_{\text{ret}} \cdot F_t$ and normalized horizon $\tau \in (0, 1]$:
$$r(F_t, q, \tau) = F_t - q \gamma \sigma_p^2 \tau, \qquad \delta^* = \gamma \sigma_p^2 \tau + \frac{2}{\gamma} \ln\left(1 + \frac{\gamma}{\kappa}\right)$$
Quotes are centered at $r \pm \delta^*/2$, conservatively rounded to tick boundaries, and **post-only clamped** so the market maker remains strictly passive.

---

## Toxicity Defense & Risk Controls

`ToxicityDetector` aggregates five indicators into `toxicity_score` $\in [0, 1]$: rolling signed OFI, VPIN bucket imbalance, volume burst ratio, short-term drift alignment, and 5-step post-fill markout ($\text{Markout}_h = d \cdot (P_{\text{mid},t+h} - p_{\text{fill}})$). Under elevated toxicity, `AdaptiveMarketMaker` attenuates OBI weights (resisting spoofing), widens spreads by $1 + 3.5 \cdot \text{score}^{1.3}$, throttles size on the exposed quote side, and halts quoting whenever `toxicity_score >= 0.68`.

`RiskManager` blocks any submission breaching max order size, worst-case inventory (`current + pending + new <= max_inventory`), notional caps, volatility thresholds, or loss limits.

---

## Local Exchange Simulator

Because no official exchange API or scoring function is provided, `LocalExchangeSimulator` models a self-contained exchange featuring FIFO price-time priority, strictly passive background LP depth, queue-position preservation for unchanged quotes, optional step latency, and maker/taker fees (`0.2` bps maker / `2.0` bps taker) across five market regimes (`normal`, `volatile`, `low_liquidity`, `adverse_selection`, `aggressive_trading`).

---

## Setup, Execution & Testing

```bash
pip install -r requirements.txt
```

### One-Command End-to-End Run (< 3 minutes)
```bash
make run
```
Executes the entire `pytest` + `Hypothesis` suite followed by `python3 -m src.main` (sample episode + 75 paired backtests across 3 strategies × 5 regimes × 5 seeds) in **~15–20 seconds**.

### Additional Commands
```bash
make test         # Run all 45 unit, property-based, and concurrency tests
make dashboard    # Launch Streamlit dashboard at http://localhost:8501
make docker-build # Build Python 3.11 container image
make docker-run   # Execute end-to-end pipeline inside Docker
```
*(Docker CLI was unavailable in the local test environment, so Docker packaging is provided via `Dockerfile` and pinned `requirements.txt`, while local test and benchmark runs were verified directly.)*

---

## Benchmark Protocol & Observed Results

Every strategy was tested under identical conditions (`$100,000` starting cash, `max_inventory=80`, `max_order_size=20`, `max_loss=$400`, `0.2` bps maker / `2.0` bps taker fee, `350` steps/episode, paired seeds `[42, 101, 202, 303, 404]`).

### Aggregate Mean Across All 25 Runs per Strategy (5 Regimes × 5 Seeds)

| Strategy | Mean P&L ($) | Mean Sharpe | Max Drawdown ($) | Fill Rate | Spread Capture ($/u) | Mean Markout ($/u) | Max \|Inv\| | MM Fills |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Fixed-Spread MM** | 18.13 | 0.097 | 144.00 | 42.34% | 0.0407 | -0.0229 | 78.85 | 261.8 |
| **Adaptive Toxicity-Aware MM** | -9.67 | -0.139 | **51.35** | 12.62% | **0.1306** | **-0.0097** | **21.39** | 94.4 |
| **Inventory-Aware MM (AS)** | -18.11 | -0.301 | 71.45 | 22.54% | 0.0683 | -0.0421 | 32.39 | 171.9 |

### Selected Regimes (`normal` & `adverse_selection`)

| Regime | Strategy | Mean P&L ($) | Sharpe | Max Drawdown ($) | Markout ($/u) | Max \|Inv\| |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `normal` | **Adaptive Toxicity-Aware MM** | 13.55 | **0.731** | **21.50** | **+0.0384** | **22.72** |
| `normal` | Inventory-Aware MM (AS) | 11.69 | 0.612 | 23.82 | +0.0096 | 27.90 |
| `normal` | Fixed-Spread MM | 17.49 | 0.410 | 57.53 | -0.0015 | 74.36 |
| `adverse_selection` | **Adaptive Toxicity-Aware MM** | **-31.19** | -1.059 | **49.14** | -0.1069 | **21.79** |
| `adverse_selection` | Fixed-Spread MM | -85.58 | -0.835 | 172.55 | -0.0886 | 80.00 |
| `adverse_selection` | Inventory-Aware MM (AS) | -89.84 | -3.094 | 101.76 | -0.1484 | 32.53 |

**Illustrative Episode (`adverse_selection`, seed 42 + shocks):** Adaptive MM ended at **+$7.86** (`Sharpe=0.326`, `Max Drawdown=$22.42`, `Spread Capture=+$0.13557/u`, `Avg Markout=+$0.01420/u`, `Halt Rate=2.29%`).

**Summary Insight:** Fixed-Spread relies on taking near-cap unhedged exposure (`78.85 / 80.0`) with `$144.00` average drawdown. Adaptive MM reduces peak drawdown by **64%** (`$51.35`), cuts peak inventory by **73%** (`21.39`), more than triples spread capture (`$0.1306/u`), and outperforms both baselines by **+$54–$59** under severe adverse selection.

---

## Limitations & Future Directions

- **Synthetic Price Process:** Uses simulated Ornstein–Uhlenbeck + jump-diffusion paths rather than historical L3 tick replays.
- **Discrete Event Clock:** Approximates continuous microstructure races using discrete steps and a step-delay queue.
- **Extensions:** Online Hawkes/Bayesian estimation of $\kappa$, adaptive threshold tuning, and async FIX/WebSocket venue connectors.
