"""
Project FORESIGHT — Planning Dashboard (D5) + Scoring Service (D6)
Run locally with: streamlit run app/streamlit_app.py
Deploy on Streamlit Community Cloud pointing at this file.
"""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

st.set_page_config(page_title="FORESIGHT — NorthBay Living", layout="wide")


@st.cache_data
def load_data():
    weekly = pd.read_csv(DATA_DIR / "weekly_history.csv", parse_dates=["week_start"])
    forecast = pd.read_csv(DATA_DIR / "forecast.csv", parse_dates=["week_start"])
    risk = pd.read_csv(DATA_DIR / "risk_scored.csv")
    sku_master = pd.read_csv(DATA_DIR / "sku_master_clean.csv")
    return weekly, forecast, risk, sku_master


try:
    weekly, forecast, risk, sku_master = load_data()
except FileNotFoundError:
    st.error(
        "Data files not found. Run the pipeline first:\n\n"
        "```\npython src/pipeline.py\npython src/forecast.py\npython src/risk.py\n```"
    )
    st.stop()

st.title("📦 Project FORESIGHT")
st.caption("AI-powered demand & inventory intelligence — NorthBay Living")

# ---------------------------------------------------------------------------
# Sidebar filters
# ---------------------------------------------------------------------------
st.sidebar.header("Filters")
categories = ["All"] + sorted(sku_master["category"].dropna().unique().tolist())
selected_cat = st.sidebar.selectbox("Category", categories)

sku_pool = sku_master if selected_cat == "All" else sku_master[sku_master["category"] == selected_cat]
sku_options = ["All"] + sorted(sku_pool["sku_id"].unique().tolist())
selected_sku = st.sidebar.selectbox("SKU", sku_options)

st.sidebar.markdown("---")
st.sidebar.caption(
    "Data note: the data is synthetic. It follows the table format in the "
    "project brief."
)

# ---------------------------------------------------------------------------
# Top-level KPIs
# ---------------------------------------------------------------------------
risk_f = risk if selected_cat == "All" else risk[risk["category"] == selected_cat]
if selected_sku != "All":
    risk_f = risk_f[risk_f["sku_id"] == selected_sku]

def rupees(x):
    """Short form, so the number fits on small screens: 13698119 -> ₹13.7M"""
    if x >= 1e6:
        return f"₹{x / 1e6:.1f}M"
    if x >= 1e3:
        return f"₹{x / 1e3:.0f}K"
    return f"₹{x:.0f}"


col1, col2, col3, col4 = st.columns(4)
col1.metric("SKUs in view", f"{risk_f['sku_id'].nunique()}")
col2.metric("Sales at risk", rupees(risk_f["sales_at_risk_inr"].sum()), help="Sales we could lose because stock runs out")
col3.metric("Capital locked", rupees(risk_f["capital_locked_inr"].sum()), help="Money stuck in extra stock")
n_reorder = (risk_f["quadrant"] == "Reorder now").sum()
col4.metric("SKUs to reorder", n_reorder)

st.markdown("---")

# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------
tab1, tab2, tab3 = st.tabs(["📈 Forecast vs Actual", "🎯 Risk Grid", "📋 Reorder / Markdown List"])

with tab1:
    if selected_sku == "All":
        # total of every product in view, so the first screen already has a chart
        in_view = risk_f["sku_id"]
        total = weekly[weekly["sku_id"].isin(in_view)].groupby("week_start")["units_sold"].sum()
        ahead = forecast[forecast["sku_id"].isin(in_view)].groupby("week_start")[
            ["forecast_baseline", "chosen_forecast"]].sum()
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=total.index, y=total, mode="lines",
                                 name="Actual demand", line=dict(color="#8a94a6")))
        fig.add_trace(go.Scatter(x=ahead.index, y=ahead["forecast_baseline"], mode="lines",
                                 name="Seasonal-naive baseline", line=dict(color="orange", dash="dash")))
        fig.add_trace(go.Scatter(x=ahead.index, y=ahead["chosen_forecast"], mode="lines",
                                 name="Model forecast", line=dict(color="#4B4EFC")))
        fig.update_layout(height=450, xaxis_title="Week", yaxis_title="Units / week",
                          title="All products in view — actual, baseline, and model forecast")
        st.plotly_chart(fig, width="stretch")
        st.caption("Pick one SKU in the sidebar to see its own chart.")
        top_skus = risk_f.sort_values("revenue_at_stake_inr", ascending=False).head(5)["sku_id"].tolist()
        st.write("Top SKUs by revenue at stake in this view:", ", ".join(top_skus) if top_skus else "—")
    else:
        hist = weekly[weekly["sku_id"] == selected_sku].sort_values("week_start")
        fc = forecast[forecast["sku_id"] == selected_sku].sort_values("week_start")

        fig = go.Figure()
        fig.add_trace(go.Scatter(x=hist["week_start"], y=hist["units_sold"],
                                  mode="lines", name="Actual demand", line=dict(color="#8a94a6")))
        fig.add_trace(go.Scatter(x=fc["week_start"], y=fc["forecast_baseline"],
                                  mode="lines", name="Seasonal-naive baseline",
                                  line=dict(color="orange", dash="dash")))
        fig.add_trace(go.Scatter(x=fc["week_start"], y=fc["chosen_forecast"],
                                  mode="lines", name="Model forecast", line=dict(color="#4B4EFC")))
        fig.add_trace(go.Scatter(
            x=pd.concat([fc["week_start"], fc["week_start"][::-1]]),
            y=pd.concat([fc["forecast_upper"], fc["forecast_lower"][::-1]]),
            fill="toself", fillcolor="rgba(75,78,252,0.15)", line=dict(width=0),
            mode="lines", name="80% interval", showlegend=True,
        ))
        fig.update_layout(height=450, xaxis_title="Week", yaxis_title="Units / week",
                           title=f"{selected_sku} — actual, baseline, and model forecast")
        st.plotly_chart(fig, width="stretch")

        beats = fc["model_beats_baseline"].iloc[0] if len(fc) else None
        if beats is not None:
            st.caption(
                "✅ Model beat the seasonal-naive baseline on backtest — using model forecast."
                if beats else
                "⚠️ Model did not beat the seasonal-naive baseline on backtest — "
                "shipping the honest baseline forecast instead."
            )

with tab2:
    st.subheader("Stockout vs overstock risk — every SKU")
    fig2 = px.scatter(
        risk_f, x="overstock_risk", y="stockout_risk",
        size="revenue_at_stake_inr", color="quadrant",
        hover_data=["sku_id", "category", "recommended_action", "revenue_at_stake_inr"],
        color_discrete_map={
            "Reorder now": "#E4572E", "Watch / volatile": "#D8A73C",
            "Markdown / clear": "#5C6BC0", "Healthy": "#4CAF50",
        },
        labels={"overstock_risk": "Overstock risk →", "stockout_risk": "Stockout risk →"},
    )
    fig2.add_hline(y=0.5, line_dash="dot", line_color="gray")
    fig2.add_vline(x=0.5, line_dash="dot", line_color="gray")
    fig2.update_layout(height=500)
    st.plotly_chart(fig2, width="stretch")

with tab3:
    st.subheader("Prioritised action list")
    action_filter = st.multiselect(
        "Show quadrants", options=risk_f["quadrant"].unique().tolist(),
        default=[q for q in ["Reorder now", "Markdown / clear", "Watch / volatile"]
                 if q in risk_f["quadrant"].unique()],
    )
    show_df = risk_f[risk_f["quadrant"].isin(action_filter)].sort_values(
        "revenue_at_stake_inr", ascending=False
    )
    if show_df.empty:
        st.info("No SKUs match the current filters — nothing needs action right now.")
    else:
        st.dataframe(
            show_df[["sku_id", "category", "subcategory", "quadrant", "recommended_action",
                     "on_hand_units", "on_order_units", "stockout_risk", "overstock_risk",
                     "revenue_at_stake_inr"]].style.format({
                "stockout_risk": "{:.2f}", "overstock_risk": "{:.2f}",
                "revenue_at_stake_inr": "₹{:,.0f}",
            }),
            width="stretch", height=450,
        )

st.markdown("---")
st.caption(
    "Project FORESIGHT — built for NorthBay Living. Forecast backtested with "
    "rolling-origin CV; WAPE reported in reports/model_summary.md. "
    "This is a decision-support tool, not an automated ordering system."
)
