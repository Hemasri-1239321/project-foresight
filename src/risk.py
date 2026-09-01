"""
Project FORESIGHT — Risk Scoring & Decisioning (D4)
Combines the forecast with the current inventory position to score stockout
and overstock risk for every SKU, assign a quadrant + recommended action, and
attach the rupee value at stake — matching Section 08 of the brief exactly.

Run with: python src/risk.py
"""
import pandas as pd
import numpy as np
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
REPORTS_DIR = Path(__file__).resolve().parent.parent / "reports"


def latest_inventory_position(inv: pd.DataFrame) -> pd.DataFrame:
    latest = inv.sort_values("date").groupby("sku_id").tail(1)
    return latest[["sku_id", "date", "on_hand_units", "on_order_units",
                    "lead_time_days", "reorder_point"]].rename(columns={"date": "snapshot_date"})


def demand_over_horizon(forecast: pd.DataFrame, weeks: int) -> pd.DataFrame:
    """Sum forecast demand over the first `weeks` of the forecast horizon per SKU."""
    df = forecast.sort_values(["sku_id", "week_start"])
    top_n = df.groupby("sku_id").head(weeks)
    agg = top_n.groupby("sku_id", as_index=False)["chosen_forecast"].sum()
    agg = agg.rename(columns={"chosen_forecast": f"forecast_demand_{weeks}w"})
    return agg


def score_risk(forecast: pd.DataFrame, inventory_latest: pd.DataFrame,
                sku_master: pd.DataFrame) -> pd.DataFrame:
    df = inventory_latest.merge(sku_master[["sku_id", "category", "subcategory", "unit_cost", "list_price"]],
                                 on="sku_id", how="left")

    # demand over lead time (for stockout) — convert lead time days to weeks
    df["lead_time_weeks"] = np.ceil(df["lead_time_days"] / 7).astype(int).clip(lower=1)

    lt_demand_frames = []
    for lt, g in df.groupby("lead_time_weeks"):
        d = demand_over_horizon(forecast, lt)
        d = d.rename(columns={f"forecast_demand_{lt}w": "forecast_demand_leadtime"})
        lt_demand_frames.append(d[d["sku_id"].isin(g["sku_id"])])
    lt_demand = pd.concat(lt_demand_frames, ignore_index=True) if lt_demand_frames else pd.DataFrame(
        columns=["sku_id", "forecast_demand_leadtime"])
    df = df.merge(lt_demand, on="sku_id", how="left")

    # overstock forward window: fixed 6 weeks (matches forecast horizon)
    overstock_window = demand_over_horizon(forecast, 6).rename(
        columns={"forecast_demand_6w": "forecast_demand_6w"})
    df = df.merge(overstock_window, on="sku_id", how="left")

    df["forecast_demand_leadtime"] = df["forecast_demand_leadtime"].fillna(0)
    df["forecast_demand_6w"] = df["forecast_demand_6w"].fillna(0)

    # --- Stockout risk (0-1): how far projected stock falls short of lead-time demand ---
    projected_stock = df["on_hand_units"] + df["on_order_units"]
    safety_buffer = df["reorder_point"].clip(lower=1)
    shortfall = (df["forecast_demand_leadtime"] - projected_stock)
    df["stockout_risk"] = (shortfall / (df["forecast_demand_leadtime"].clip(lower=1))).clip(0, 1)
    # extra weight if already below the reorder point
    below_reorder = projected_stock < safety_buffer
    df.loc[below_reorder, "stockout_risk"] = np.maximum(df.loc[below_reorder, "stockout_risk"], 0.6)

    # --- Overstock risk (0-1): how far on-hand exceeds the 6-week forward demand ---
    excess = df["on_hand_units"] - df["forecast_demand_6w"]
    df["overstock_risk"] = (excess / df["on_hand_units"].clip(lower=1)).clip(0, 1)
    df.loc[df["on_hand_units"] == 0, "overstock_risk"] = 0.0

    # --- Quadrant + recommended action (Section 08.2) ---
    def quadrant(row):
        so, ov = row["stockout_risk"], row["overstock_risk"]
        if so >= 0.5 and ov < 0.5:
            return "Reorder now"
        if ov >= 0.5 and so < 0.5:
            return "Markdown / clear"
        if so >= 0.5 and ov >= 0.5:
            return "Watch / volatile"
        return "Healthy"

    df["quadrant"] = df.apply(quadrant, axis=1)

    action_map = {
        "Reorder now": "Raise a replenishment order before stock runs out.",
        "Markdown / clear": "Promote or discount to free up capital.",
        "Watch / volatile": "Investigate — demand is erratic; review manually.",
        "Healthy": "No action needed; leave as is.",
    }
    df["recommended_action"] = df["quadrant"].map(action_map)

    # --- Rupee value at stake ---
    # Stockout: revenue at risk = shortfall units * list price (only if positive)
    df["sales_at_risk_inr"] = np.maximum(shortfall, 0) * df["list_price"]
    # Overstock: capital locked = excess units * unit cost (only if positive)
    df["capital_locked_inr"] = np.maximum(excess, 0) * df["unit_cost"]
    df["revenue_at_stake_inr"] = df["sales_at_risk_inr"] + df["capital_locked_inr"]

    return df.sort_values("revenue_at_stake_inr", ascending=False)


def main():
    forecast = pd.read_csv(DATA_DIR / "forecast.csv", parse_dates=["week_start"])
    inventory = pd.read_csv(DATA_DIR / "inventory_clean.csv", parse_dates=["date"])
    sku_master = pd.read_csv(DATA_DIR / "sku_master_clean.csv")

    inv_latest = latest_inventory_position(inventory)
    risk_df = score_risk(forecast, inv_latest, sku_master)

    out_path = DATA_DIR / "risk_scored.csv"
    risk_df.to_csv(out_path, index=False)

    summary = risk_df.groupby("quadrant").agg(
        n_skus=("sku_id", "count"),
        revenue_at_stake_inr=("revenue_at_stake_inr", "sum"),
    ).reset_index().sort_values("revenue_at_stake_inr", ascending=False)

    total_sales_risk = risk_df["sales_at_risk_inr"].sum()
    total_capital_locked = risk_df["capital_locked_inr"].sum()

    print(risk_df[["sku_id", "category", "quadrant", "stockout_risk",
                    "overstock_risk", "revenue_at_stake_inr"]].head(10))
    print(f"\nTotal sales at risk (stockouts): ₹{total_sales_risk:,.0f}")
    print(f"Total capital locked (overstock): ₹{total_capital_locked:,.0f}")
    print(f"\nBy quadrant:\n{summary}")

    with open(REPORTS_DIR / "risk_summary.md", "w") as f:
        f.write("# Risk Scoring Summary (D4)\n\n")
        f.write(f"- **Total sales at risk from stockouts: ₹{total_sales_risk:,.0f}**\n")
        f.write(f"- **Total capital locked in overstock: ₹{total_capital_locked:,.0f}**\n\n")
        f.write("## SKUs by quadrant\n\n")
        f.write(summary.to_markdown(index=False))
        f.write("\n\n## Top 10 SKUs by revenue at stake\n\n")
        f.write(risk_df[["sku_id", "category", "quadrant", "recommended_action",
                          "revenue_at_stake_inr"]].head(10).to_markdown(index=False))

    print(f"\nSaved risk_scored.csv ({risk_df.shape}) and reports/risk_summary.md")


if __name__ == "__main__":
    main()
