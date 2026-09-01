"""
Synthetic data generator for Project FORESIGHT (NorthBay Living).
Matches the schema in Appendix A of the brief: sales_daily, sku_master,
calendar, inventory_snapshots. Deliberately imperfect (missing values,
duplicates, inconsistent labels) to mirror a real client extract.

Random seed is fixed so this is reproducible.
"""
import numpy as np
import pandas as pd
from datetime import timedelta

rng = np.random.default_rng(42)

# ---------------------------------------------------------------------------
# 0. Config
# ---------------------------------------------------------------------------
START_DATE = pd.Timestamp("2023-01-01")
N_DAYS = 600  # ~20 months of daily history
END_DATE = START_DATE + timedelta(days=N_DAYS - 1)
N_SKUS = 120

CATEGORIES = {
    "Furnishings": ["Sofas", "Chairs", "Tables", "Storage"],
    "Decor": ["Wall Art", "Rugs", "Lighting", "Vases"],
    "Small Appliances": ["Kitchen", "Cleaning", "Personal Care"],
}

# base weekly demand (mean) and price range per subcategory — rough realism
SUBCAT_PROFILE = {
    "Sofas":          dict(demand=3,  price=(18000, 45000)),
    "Chairs":         dict(demand=10, price=(2500, 9000)),
    "Tables":         dict(demand=6,  price=(4000, 15000)),
    "Storage":        dict(demand=8,  price=(2000, 8000)),
    "Wall Art":       dict(demand=15, price=(800, 3500)),
    "Rugs":           dict(demand=9,  price=(1500, 6000)),
    "Lighting":       dict(demand=12, price=(1200, 5000)),
    "Vases":          dict(demand=18, price=(500, 2000)),
    "Kitchen":        dict(demand=20, price=(1500, 7000)),
    "Cleaning":       dict(demand=25, price=(600, 2500)),
    "Personal Care":  dict(demand=22, price=(700, 3000)),
}

# ---------------------------------------------------------------------------
# 1. calendar
# ---------------------------------------------------------------------------
dates = pd.date_range(START_DATE, END_DATE, freq="D")
calendar = pd.DataFrame({"date": dates})
calendar["week"] = calendar["date"].dt.isocalendar().week.astype(int)
calendar["month"] = calendar["date"].dt.month
calendar["season"] = calendar["month"].map(lambda m: (
    "Winter" if m in (12, 1, 2) else
    "Spring" if m in (3, 4, 5) else
    "Summer" if m in (6, 7, 8) else "Autumn"
))

fixed_holidays = ["01-26", "08-15", "10-02", "12-25", "01-01"]
calendar["is_holiday"] = calendar["date"].dt.strftime("%m-%d").isin(fixed_holidays).astype(int)

promo_windows = [
    ("2023-01-14", "2023-01-20", "Republic Day Sale"),
    ("2023-05-01", "2023-05-07", "Summer Kickoff"),
    ("2023-08-25", "2023-09-05", "Festive Season Sale"),
    ("2023-11-20", "2023-11-27", "BlackFriday"),
    ("2023-12-18", "2023-12-26", "Year End Sale"),
    ("2024-01-14", "2024-01-20", "Republic Day Sale"),
    ("2024-05-01", "2024-05-07", "Summer Kickoff"),
    ("2024-08-25", "2024-09-05", "Festive Season Sale"),
]
calendar["promo_event"] = None
for s, e, name in promo_windows:
    mask = (calendar["date"] >= s) & (calendar["date"] <= e)
    calendar.loc[mask, "promo_event"] = name

# ---------------------------------------------------------------------------
# 2. sku_master
# ---------------------------------------------------------------------------
sku_rows = []
sku_ids = [f"SKU-{i:04d}" for i in range(1, N_SKUS + 1)]
subcats_flat = [(cat, sub) for cat, subs in CATEGORIES.items() for sub in subs]

for i, sku_id in enumerate(sku_ids):
    cat, sub = subcats_flat[rng.integers(0, len(subcats_flat))]
    profile = SUBCAT_PROFILE[sub]
    unit_cost = round(rng.uniform(*profile["price"]) * rng.uniform(0.4, 0.6), 2)
    list_price = round(unit_cost / rng.uniform(0.4, 0.6), 2)
    # most SKUs launched before history starts; ~15% launched mid-period (new SKUs)
    if rng.random() < 0.15:
        launch_date = START_DATE + timedelta(days=int(rng.uniform(30, N_DAYS - 60)))
    else:
        launch_date = START_DATE - timedelta(days=int(rng.uniform(30, 900)))
    sku_rows.append(dict(
        sku_id=sku_id, category=cat, subcategory=sub,
        launch_date=launch_date, unit_cost=unit_cost, list_price=list_price,
        base_weekly_demand=profile["demand"] * rng.uniform(0.4, 2.2),
        trend=rng.choice(["decline", "flat", "flat", "growth"], p=[0.15, 0.55, 0.0, 0.30])
        if False else rng.choice(["decline", "flat", "growth"], p=[0.15, 0.55, 0.30]),
    ))

sku_master = pd.DataFrame(sku_rows)

# --- inject messiness into sku_master ---
sku_master_dirty = sku_master.copy()
# inconsistent category/subcategory casing & whitespace
def messy_label(x):
    r = rng.random()
    if r < 0.15:
        return x.upper()
    if r < 0.30:
        return f" {x.lower()} "
    return x

sku_master_dirty["category"] = sku_master_dirty["category"].apply(messy_label)
sku_master_dirty["subcategory"] = sku_master_dirty["subcategory"].apply(messy_label)

# a handful of missing launch_date
missing_idx = rng.choice(sku_master_dirty.index, size=4, replace=False)
sku_master_dirty.loc[missing_idx, "launch_date"] = pd.NaT

# a couple of duplicate SKU rows (slightly different unit_cost — data entry dupes)
dupe_idx = rng.choice(sku_master_dirty.index, size=3, replace=False)
dupes = sku_master_dirty.loc[dupe_idx].copy()
dupes["unit_cost"] = dupes["unit_cost"] * rng.uniform(0.95, 1.05, size=len(dupes))
sku_master_dirty = pd.concat([sku_master_dirty, dupes], ignore_index=True)

sku_master_out = sku_master_dirty.drop(columns=["base_weekly_demand", "trend"])

# ---------------------------------------------------------------------------
# 3. sales_daily (uses clean sku_master internally for demand generation)
# ---------------------------------------------------------------------------
dow_factor = np.array([0.85, 0.85, 0.9, 0.95, 1.05, 1.35, 1.25])  # Mon..Sun, weekend lift

sales_rows = []
for _, sku in sku_master.iterrows():
    sku_id = sku["sku_id"]
    base = sku["base_weekly_demand"] / 7.0
    trend_dir = {"decline": -1, "flat": 0, "growth": 1}[sku["trend"]]
    launch = sku["launch_date"]

    for day_offset, date in enumerate(dates):
        if date < launch:
            continue
        days_live = (date - launch).days
        trend_factor = 1 + trend_dir * min(days_live / 500, 1) * 0.6
        # yearly seasonality bump around festive season (Aug-Sep) and year-end
        month = date.month
        season_factor = 1.0
        if month in (8, 9):
            season_factor = 1.3
        elif month == 12:
            season_factor = 1.4
        elif month in (1,):
            season_factor = 0.85
        dow = date.dayofweek
        promo = calendar.loc[calendar["date"] == date, "promo_event"].values[0]
        promo_flag = 1 if (promo is not None and rng.random() < 0.7) else 0
        promo_factor = 1.6 if promo_flag else 1.0
        holiday = calendar.loc[calendar["date"] == date, "is_holiday"].values[0]
        holiday_factor = 1.2 if holiday else 1.0

        lam = base * dow_factor[dow] * season_factor * trend_factor * promo_factor * holiday_factor
        lam = max(lam, 0.02)
        units = rng.poisson(lam)

        price_noise = rng.uniform(0.97, 1.03)
        unit_price = round(sku["list_price"] * (0.85 if promo_flag else 1.0) * price_noise, 2)
        revenue = round(units * unit_price, 2)

        sales_rows.append((date, sku_id, units, revenue, unit_price, promo_flag))

sales_daily = pd.DataFrame(sales_rows, columns=[
    "date", "sku_id", "units_sold", "revenue", "unit_price", "promo_flag"
])

# --- inject messiness into sales_daily ---
sales_dirty = sales_daily.copy()

# ~2% missing unit_price
miss_idx = rng.choice(sales_dirty.index, size=int(0.02 * len(sales_dirty)), replace=False)
sales_dirty.loc[miss_idx, "unit_price"] = np.nan

# ~0.3% duplicate rows
dup_idx = rng.choice(sales_dirty.index, size=int(0.003 * len(sales_dirty)), replace=False)
sales_dirty = pd.concat([sales_dirty, sales_dirty.loc[dup_idx]], ignore_index=True)

# ~0.1% fat-finger outliers in units_sold (e.g. 10x-50x typo)
out_idx = rng.choice(sales_dirty.index, size=int(0.001 * len(sales_dirty)), replace=False)
sales_dirty.loc[out_idx, "units_sold"] = (
    sales_dirty.loc[out_idx, "units_sold"] * rng.integers(15, 40, size=len(out_idx)) + 50
)

# ~0.5% random rows dropped entirely (simulating missing feed days) — just sample away
drop_idx = rng.choice(sales_dirty.index, size=int(0.005 * len(sales_dirty)), replace=False)
sales_dirty = sales_dirty.drop(index=drop_idx).reset_index(drop=True)

sales_daily_out = sales_dirty.sort_values(["date", "sku_id"]).reset_index(drop=True)

# ---------------------------------------------------------------------------
# 4. inventory_snapshots (weekly, simple reorder simulation)
# ---------------------------------------------------------------------------
inv_rows = []
weekly_dates = pd.date_range(START_DATE, END_DATE, freq="7D")

sales_by_sku = sales_daily.groupby("sku_id")

for _, sku in sku_master.iterrows():
    sku_id = sku["sku_id"]
    avg_weekly = max(sku["base_weekly_demand"], 1)
    lead_time_days = int(rng.integers(7, 22))
    reorder_point = round(avg_weekly * (lead_time_days / 7) * 1.5)
    target_stock = round(reorder_point + avg_weekly * 2)

    on_hand = round(target_stock * rng.uniform(0.6, 1.6))
    on_order = 0
    pending_orders = []  # (arrival_week_idx, qty)

    sku_sales = sales_by_sku.get_group(sku_id) if sku_id in sales_by_sku.groups else pd.DataFrame(columns=["date","units_sold"])
    sku_sales = sku_sales.set_index("date")["units_sold"]

    for w_idx, wk_start in enumerate(weekly_dates):
        wk_end = wk_start + timedelta(days=6)
        week_units = sku_sales.loc[wk_start:wk_end].sum() if len(sku_sales) else 0

        # receive any orders due this week
        arrived = sum(q for wk, q in pending_orders if wk == w_idx)
        pending_orders = [(wk, q) for wk, q in pending_orders if wk != w_idx]
        on_hand = max(on_hand - week_units + arrived, 0)
        on_order = sum(q for wk, q in pending_orders)

        # reorder logic
        if on_hand + on_order < reorder_point and wk_start <= END_DATE - timedelta(days=lead_time_days):
            order_qty = max(target_stock - on_hand - on_order, 0)
            if order_qty > 0:
                arrival_wk = w_idx + max(1, round(lead_time_days / 7))
                pending_orders.append((arrival_wk, order_qty))
                on_order += order_qty

        inv_rows.append((wk_start, sku_id, int(on_hand), int(on_order), lead_time_days, int(reorder_point)))

inventory_snapshots = pd.DataFrame(inv_rows, columns=[
    "date", "sku_id", "on_hand_units", "on_order_units", "lead_time_days", "reorder_point"
])

# --- inject messiness into inventory_snapshots ---
inv_dirty = inventory_snapshots.copy()
# a few negative on_hand from a data entry error
neg_idx = rng.choice(inv_dirty.index, size=8, replace=False)
inv_dirty.loc[neg_idx, "on_hand_units"] = -inv_dirty.loc[neg_idx, "on_hand_units"].abs()

# drop ~1% of snapshot rows (missing weeks in the feed)
drop_idx = rng.choice(inv_dirty.index, size=int(0.01 * len(inv_dirty)), replace=False)
inv_dirty = inv_dirty.drop(index=drop_idx).reset_index(drop=True)

inventory_snapshots_out = inv_dirty.sort_values(["date", "sku_id"]).reset_index(drop=True)

# ---------------------------------------------------------------------------
# 5. Save
# ---------------------------------------------------------------------------
out_dir = "data"
sales_daily_out.to_csv(f"{out_dir}/sales_daily.csv", index=False)
sku_master_out.to_csv(f"{out_dir}/sku_master.csv", index=False)
calendar.drop(columns=[]).to_csv(f"{out_dir}/calendar.csv", index=False)
inventory_snapshots_out.to_csv(f"{out_dir}/inventory_snapshots.csv", index=False)

print("sales_daily:", sales_daily_out.shape)
print("sku_master:", sku_master_out.shape)
print("calendar:", calendar.shape)
print("inventory_snapshots:", inventory_snapshots_out.shape)
print("\nsales_daily nulls:\n", sales_daily_out.isna().sum())
print("\nsku_master sample categories:", sku_master_out["category"].unique()[:6])
print("\ndate range:", sales_daily_out["date"].min(), "to", sales_daily_out["date"].max())
