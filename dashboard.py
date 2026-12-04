"""Interactive Streamlit dashboard for Problem 3 — Adversarial Market-Making Agent."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from src.analytics import compute_performance_metrics
from src.backtesting import BacktestConfig, BacktestRunner
from src.config import (
    ExchangeConfig,
    MarketConfig,
    MarketRegime,
    OFFICIAL_PROBLEM_STATEMENT,
    PROJECT_TITLE,
    RiskConfig,
    SimulationConfig,
    StrategyConfig,
    StrategyType,
)
from src.market_data import MarketEvent
from src.simulator import LocalExchangeSimulator


st.set_page_config(
    page_title=PROJECT_TITLE,
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title(PROJECT_TITLE)
st.caption(OFFICIAL_PROBLEM_STATEMENT)
st.info(
    "SYNTHETIC SIMULATION NOTICE: Every price series, order-book level, counterparty trade, "
    "and P&L figure presented in this interface is produced dynamically by the local exchange simulator."
)

# --- Sidebar Controls ---
st.sidebar.header("Control Panel")

strategy_label_map = {
    "Adaptive (Toxicity-Resilient)": StrategyType.ADAPTIVE,
    "Inventory-Aware (Avellaneda–Stoikov)": StrategyType.INVENTORY_AWARE,
    "Fixed-Spread (Baseline)": StrategyType.FIXED_SPREAD,
}
selected_strat_label = st.sidebar.selectbox(
    "Quoting Strategy",
    list(strategy_label_map.keys()),
    index=0,
)
strategy_type = strategy_label_map[selected_strat_label]

regime_label_map = {
    "Normal Conditions": MarketRegime.NORMAL,
    "Elevated Volatility": MarketRegime.VOLATILE,
    "Thin / Low Liquidity": MarketRegime.LOW_LIQUIDITY,
    "High Adverse Selection": MarketRegime.ADVERSE_SELECTION,
    "Aggressive Flow": MarketRegime.AGGRESSIVE_TRADING,
}
selected_regime_label = st.sidebar.selectbox(
    "Market Environment",
    list(regime_label_map.keys()),
    index=3,
)
regime = regime_label_map[selected_regime_label]

n_steps = st.sidebar.slider("Horizon Length (Steps)", min_value=100, max_value=1000, value=400, step=50)
seed = st.sidebar.number_input("PRNG Seed", min_value=1, max_value=99999, value=42, step=1)
enable_adversarial = st.sidebar.checkbox("Simulate Adversarial Counterparties", value=True)
inject_shock = st.sidebar.checkbox("Trigger Mid-Session Vol & Info Shocks", value=True)

st.sidebar.subheader("Model & Toxicity Tuning")
gamma = st.sidebar.slider("Inventory Risk Aversion (gamma)", min_value=0.05, max_value=1.00, value=0.35, step=0.05)
kappa = st.sidebar.slider("Order Arrival Decay (kappa)", min_value=5.0, max_value=60.0, value=14.0, step=1.0)
base_quote_size = st.sidebar.slider("Baseline Quote Quantity", min_value=2.0, max_value=25.0, value=8.0, step=1.0)
toxicity_halt_threshold = st.sidebar.slider(
    "Quoting Halt Toxicity Cutoff", min_value=0.45, max_value=0.95, value=0.68, step=0.02
)
toxicity_spread_mult = st.sidebar.slider(
    "Toxicity Spread Widening Gain", min_value=0.5, max_value=5.0, value=3.5, step=0.25
)

st.sidebar.subheader("Risk Limits & Exchange Settings")
max_inventory = st.sidebar.slider("Inventory Cap (Units)", min_value=20.0, max_value=200.0, value=80.0, step=10.0)
max_order_size = st.sidebar.slider("Single Order Cap (Units)", min_value=5.0, max_value=50.0, value=20.0, step=5.0)
max_loss = st.sidebar.slider("Cumulative Loss Stop ($)", min_value=100.0, max_value=2000.0, value=400.0, step=50.0)
latency_steps = st.sidebar.slider("Order Transit Latency (Steps)", min_value=0, max_value=3, value=0, step=1)
maker_fee_bps = st.sidebar.slider("Maker Fee Rate (bps)", min_value=0.0, max_value=5.0, value=0.2, step=0.1)


@st.cache_data(show_spinner=False)
def run_cached_simulation(
    strat_val: str,
    reg_val: str,
    steps: int,
    seed_val: int,
    adv: bool,
    shock: bool,
    gamma_val: float,
    kappa_val: float,
    quote_sz: float,
    tox_halt: float,
    tox_spread: float,
    max_inv: float,
    max_ord: float,
    max_loss_val: float,
    lat_steps: int,
    maker_bps: float,
):
    cfg = SimulationConfig(
        n_steps=steps,
        seed=seed_val,
        enable_adversarial=adv,
        market=MarketConfig(regime=MarketRegime(reg_val)),
        strategy=StrategyConfig(
            strategy_type=StrategyType(strat_val),
            gamma=gamma_val,
            kappa=kappa_val,
            base_quote_size=quote_sz,
            toxicity_halt_threshold=tox_halt,
            toxicity_spread_multiplier=tox_spread,
        ),
        risk=RiskConfig(
            max_inventory=max_inv,
            max_order_size=max_ord,
            max_loss=max_loss_val,
        ),
        exchange=ExchangeConfig(
            latency_steps=lat_steps,
            maker_fee_bps=maker_bps,
        ),
    )
    sim = LocalExchangeSimulator(cfg)
    if shock and steps >= 120:
        sim.schedule_market_event(
            MarketEvent(step=steps // 3, event_type="VOLATILITY_SPIKE", magnitude=2.2, description="Vol Spike")
        )
        sim.schedule_market_event(
            MarketEvent(step=(2 * steps) // 3, event_type="INFORMATION_SHOCK", magnitude=0.008, description="Info Shock")
        )
    res = sim.run()
    metrics = compute_performance_metrics(res)
    return {
        "history_df": res.history_df,
        "metrics": metrics,
        "agent_stats": res.agent_stats,
        "final_book_snapshot": res.final_book_snapshot,
        "completed_markouts": list(res.toxicity_detector.completed_markouts),
        "mm_submitted_sides": res.mm_submitted_sides,
        "mm_filled_orders": res.mm_filled_orders,
        "mm_rejected_orders": res.mm_rejected_orders,
        "stop_reason": res.stop_reason,
    }


@st.cache_data(show_spinner=False)
def run_cached_backtest(
    steps: int,
    gamma_val: float,
    kappa_val: float,
    tox_halt: float,
    max_inv: float,
    max_ord: float,
    max_loss_val: float,
):
    bt_cfg = BacktestConfig(
        n_steps=min(steps, 350),
        seeds=(42, 101, 202),
        base_strategy=StrategyConfig(
            gamma=gamma_val,
            kappa=kappa_val,
            toxicity_halt_threshold=tox_halt,
        ),
        base_risk=RiskConfig(
            max_inventory=max_inv,
            max_order_size=max_ord,
            max_loss=max_loss_val,
        ),
    )
    suite = BacktestRunner(bt_cfg).run()
    return suite


sim_data = run_cached_simulation(
    strategy_type.value,
    regime.value,
    int(n_steps),
    int(seed),
    bool(enable_adversarial),
    bool(inject_shock),
    float(gamma),
    float(kappa),
    float(base_quote_size),
    float(toxicity_halt_threshold),
    float(toxicity_spread_mult),
    float(max_inventory),
    float(max_order_size),
    float(max_loss),
    int(latency_steps),
    float(maker_fee_bps),
)

df = sim_data["history_df"]
metrics = sim_data["metrics"]

# --- KPI Top Strip ---
col1, col2, col3, col4, col5, col6 = st.columns(6)
col1.metric("Net P&L", f"${metrics.total_pnl:,.2f}", f"Realized ${metrics.realized_pnl:,.2f}")
col2.metric("Sharpe", f"{metrics.sharpe_ratio:.2f}", f"Sortino {metrics.sortino_ratio:.2f}")
col3.metric("Peak Drawdown", f"${metrics.max_drawdown:,.2f}", f"{metrics.max_drawdown_pct:.3f}%")
col4.metric("Quote Fill Rate", f"{metrics.fill_rate * 100:.1f}%", f"{metrics.mm_trade_count} fills")
col5.metric("Mean Markout", f"${metrics.adverse_selection_markout:.5f}", f"Edge ${metrics.spread_capture:.5f}")
col6.metric(
    "Peak |Inventory|",
    f"{metrics.max_abs_inventory:.1f} / {max_inventory:.0f}",
    "CIRCUIT BREAKER" if metrics.emergency_stopped else f"Halt {metrics.halt_rate * 100:.1f}%",
)

if metrics.emergency_stopped:
    st.error(f"Emergency Stop Activated: {sim_data['stop_reason']}")

tab_market, tab_toxicity, tab_pnl, tab_adv, tab_backtest = st.tabs(
    [
        "Order Book & Quotes",
        "Flow Toxicity & Inventory",
        "P&L & Execution Stats",
        "Counterparty Flow",
        "Benchmark Comparison",
    ]
)

with tab_market:
    fig_quotes = go.Figure()
    fig_quotes.add_trace(go.Scatter(x=df["step"], y=df["best_bid"], name="Best Bid", line=dict(color="#94a3b8", width=1, dash="dot")))
    fig_quotes.add_trace(go.Scatter(x=df["step"], y=df["best_ask"], name="Best Ask", line=dict(color="#94a3b8", width=1, dash="dot")))
    fig_quotes.add_trace(go.Scatter(x=df["step"], y=df["mid_price"], name="Mid-Price", line=dict(color="#0ea5e9", width=2)))
    fig_quotes.add_trace(go.Scatter(x=df["step"], y=df["microprice"], name="Microprice", line=dict(color="#8b5cf6", width=1.5, dash="dash")))
    fig_quotes.add_trace(go.Scatter(x=df["step"], y=df["fair_value"], name="Estimated Fair Value", line=dict(color="#f59e0b", width=1.5)))
    fig_quotes.add_trace(go.Scatter(x=df["step"], y=df["mm_bid"], name="Agent Bid Quote", mode="lines", line=dict(color="#10b981", width=1.5)))
    fig_quotes.add_trace(go.Scatter(x=df["step"], y=df["mm_ask"], name="Agent Ask Quote", mode="lines", line=dict(color="#ef4444", width=1.5)))
    fig_quotes.update_layout(
        title="Simulated Touch Prices, Microprice, Fair Value & Agent Quotes",
        xaxis_title="Simulation Step",
        yaxis_title="Price ($)",
        height=460,
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
    )
    st.plotly_chart(fig_quotes, use_container_width=True)

    c_book, c_obi = st.columns(2)
    with c_book:
        bids, asks = sim_data["final_book_snapshot"]
        book_rows = [{"Side": "Bid", "Price": b.price, "Quantity": b.total_quantity} for b in bids] + [
            {"Side": "Ask", "Price": a.price, "Quantity": a.total_quantity} for a in asks
        ]
        book_df = pd.DataFrame(book_rows)
        if not book_df.empty:
            fig_book = px.bar(
                book_df,
                x="Price",
                y="Quantity",
                color="Side",
                color_discrete_map={"Bid": "#10b981", "Ask": "#ef4444"},
                title="End-of-Run Limit Order Book Depth",
            )
            st.plotly_chart(fig_book, use_container_width=True)

    with c_obi:
        fig_obi = go.Figure()
        fig_obi.add_trace(go.Scatter(x=df["step"], y=df["obi"], name="Book Imbalance", fill="tozeroy", line=dict(color="#6366f1")))
        fig_obi.update_layout(title="Multi-Level Order Book Imbalance", xaxis_title="Simulation Step", yaxis_title="OBI [-1, 1]")
        st.plotly_chart(fig_obi, use_container_width=True)

with tab_toxicity:
    fig_tox = make_subplots(specs=[[{"secondary_y": True}]])
    fig_tox.add_trace(
        go.Scatter(x=df["step"], y=df["toxicity_score"], name="Toxicity Score", line=dict(color="#ef4444", width=2)),
        secondary_y=False,
    )
    fig_tox.add_hline(
        y=toxicity_halt_threshold,
        line_dash="dash",
        line_color="#991b1b",
        annotation_text="Quoting Halt Cutoff",
    )
    fig_tox.add_trace(
        go.Scatter(x=df["step"], y=df["half_spread"], name="Quoted Half-Spread ($)", line=dict(color="#0ea5e9", width=1.5)),
        secondary_y=True,
    )
    fig_tox.update_layout(title="Detected Flow Toxicity vs. Quoted Half-Spread", xaxis_title="Simulation Step", height=380)
    fig_tox.update_yaxes(title_text="Toxicity Score [0, 1]", secondary_y=False, range=[0, 1.05])
    fig_tox.update_yaxes(title_text="Half-Spread ($)", secondary_y=True)
    st.plotly_chart(fig_tox, use_container_width=True)

    c_inv, c_mark = st.columns(2)
    with c_inv:
        fig_inv = go.Figure()
        fig_inv.add_trace(go.Scatter(x=df["step"], y=df["inventory"], name="Net Position", line=dict(color="#3b82f6", width=2)))
        fig_inv.add_hline(y=max_inventory, line_dash="dash", line_color="#ef4444", annotation_text="Upper Limit")
        fig_inv.add_hline(y=-max_inventory, line_dash="dash", line_color="#ef4444", annotation_text="Lower Limit")
        fig_inv.update_layout(title="Position Trajectory & Inventory Limits", xaxis_title="Simulation Step", yaxis_title="Units")
        st.plotly_chart(fig_inv, use_container_width=True)

    with c_mark:
        markouts = sim_data["completed_markouts"]
        if markouts:
            fig_m = px.histogram(
                x=markouts,
                nbins=25,
                title="Post-Trade Markout Distribution (5-Step Horizon)",
                labels={"x": "Markout ($/unit)"},
                color_discrete_sequence=["#8b5cf6"],
            )
            fig_m.add_vline(x=0.0, line_dash="dash", line_color="#ef4444")
            st.plotly_chart(fig_m, use_container_width=True)
        else:
            st.info("No matured fills recorded for markout calculation yet.")

with tab_pnl:
    fig_pnl = go.Figure()
    fig_pnl.add_trace(go.Scatter(x=df["step"], y=df["total_pnl"], name="Total P&L", line=dict(color="#10b981", width=2.5)))
    fig_pnl.add_trace(go.Scatter(x=df["step"], y=df["realized_pnl"], name="Realized P&L", line=dict(color="#0ea5e9", width=1.5)))
    fig_pnl.add_trace(go.Scatter(x=df["step"], y=df["unrealized_pnl"], name="Unrealized P&L", line=dict(color="#f59e0b", width=1.5, dash="dot")))
    fig_pnl.update_layout(title="Portfolio P&L Trajectory (Total, Realized & Unrealized)", xaxis_title="Simulation Step", yaxis_title="P&L ($)", height=380)
    st.plotly_chart(fig_pnl, use_container_width=True)

    c_dd, c_exec = st.columns(2)
    with c_dd:
        fig_dd = go.Figure()
        fig_dd.add_trace(go.Scatter(x=df["step"], y=-df["drawdown"], name="Drawdown", fill="tozeroy", line=dict(color="#ef4444")))
        fig_dd.update_layout(title="Running Drawdown Profile", xaxis_title="Simulation Step", yaxis_title="Drawdown ($)")
        st.plotly_chart(fig_dd, use_container_width=True)

    with c_exec:
        exec_summary = pd.DataFrame(
            [
                {"Metric": "Quote Sides Posted", "Value": sim_data["mm_submitted_sides"]},
                {"Metric": "Orders Filled (Partial/Full)", "Value": sim_data["mm_filled_orders"]},
                {"Metric": "Risk-Blocked Orders", "Value": sim_data["mm_rejected_orders"]},
                {"Metric": "Market-Maker Fills", "Value": metrics.mm_trade_count},
                {"Metric": "Market-Maker Volume", "Value": metrics.mm_volume},
                {"Metric": "Total Fees Paid ($)", "Value": metrics.transaction_costs},
                {"Metric": "Mean Spread Capture ($/u)", "Value": metrics.spread_capture},
                {"Metric": "Mean |Inventory|", "Value": metrics.avg_abs_inventory},
            ]
        )
        st.subheader("Execution & Accounting Ledger")
        st.dataframe(exec_summary, use_container_width=True, hide_index=True)

with tab_adv:
    adv_rows = [
        {
            "Counterparty": name,
            "Orders Posted": int(stats["orders"]),
            "Trades Matched": int(stats["trades"]),
            "Executed Volume": round(stats["volume"], 1),
        }
        for name, stats in sim_data["agent_stats"].items()
    ]
    adv_df = pd.DataFrame(adv_rows)
    if not adv_df.empty:
        c_bar, c_tbl = st.columns([2, 1])
        with c_bar:
            fig_adv = px.bar(
                adv_df,
                x="Counterparty",
                y="Executed Volume",
                color="Counterparty",
                title="Executed Volume by Adversarial & Noise Agent",
            )
            st.plotly_chart(fig_adv, use_container_width=True)
        with c_tbl:
            st.subheader("Counterparty Breakdown")
            st.dataframe(adv_df, use_container_width=True, hide_index=True)
    else:
        st.info("Adversarial counterparties are currently toggled off.")

with tab_backtest:
    st.subheader("Paired Cross-Regime Strategy Evaluation")
    with st.spinner("Executing paired simulations across 3 strategies x 5 regimes x 3 seeds..."):
        suite = run_cached_backtest(
            int(n_steps),
            float(gamma),
            float(kappa),
            float(toxicity_halt_threshold),
            float(max_inventory),
            float(max_order_size),
            float(max_loss),
        )

    st.markdown("**Aggregate Mean Metrics Across All Regimes**")
    st.dataframe(suite.summary_by_strategy_df, use_container_width=True, hide_index=True)

    fig_bt = px.bar(
        suite.summary_by_regime_df,
        x="regime",
        y="total_pnl",
        color="strategy",
        barmode="group",
        title="Mean Net P&L Across Market Regimes & Strategies",
    )
    st.plotly_chart(fig_bt, use_container_width=True)

    st.markdown("**Per-Regime Strategy Matrix**")
    st.dataframe(suite.summary_by_regime_df, use_container_width=True, hide_index=True)
