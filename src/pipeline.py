"""
Project FORESIGHT — Data Pipeline (D1)
Ingests the 4 raw extracts, cleans them, and produces one analysis-ready dataset.
Re-run end-to-end with: python src/pipeline.py

All cleaning decisions are logged to reports/data_quality_report.md so they are
documented, not hidden (per the brief's acceptance criteria for D1/D2).
"""
import pandas as pd
import numpy as np
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
REPORTS_DIR = Path(__file__).resolve().parent.parent / "reports"
REPORTS_DIR.mkdir(exist_ok=True)

log_lines = []


def log(msg):
    print(msg)
    log_lines.append(msg)


def load_raw():
    sales = pd.read_csv(DATA_DIR / "sales_daily.csv", parse_dates=["date"])
    sku = pd.read_csv(DATA_DIR / "sku_master.csv", parse_dates=["launch_date"])
    calendar = pd.read_csv(DATA_DIR / "calendar.csv", parse_dates=["date"])
    inventory = pd.read_csv(DATA_DIR / "inventory_snapshots.csv", parse_dates=["date"])
    log(f"Loaded raw: sales_daily={sales.shape}, sku_master={sku.shape}, "
        f"calendar={calendar.shape}, inventory_snapshots={inventory.shape}")
    return sales, sku, calendar, inventory


def clean_sku_master(sku: pd.DataFrame) -> pd.DataFrame:
    df = sku.copy()

    # Normalize category/subcategory: strip whitespace, title-case
    for col in ["category", "subcategory"]:
        before_unique = df[col].nunique()
        df[col] = df[col].astype(str).str.strip().str.title()
        after_unique = df[col].nunique()
        log(f"sku_master.{col}: normalized casing/whitespace, "
            f"{before_unique} -> {after_unique} distinct labels")

    # Drop exact + near-duplicate SKU rows (same sku_id, keep the first occurrence)
    dupe_ids = df[df.duplicated("sku_id", keep=False)]["sku_id"].unique()
    n_dupes = df.duplicated("sku_id").sum()
    if n_dupes:
        log(f"sku_master: found {n_dupes} duplicate sku_id rows "
            f"({list(dupe_ids)}) — kept first occurrence of each, dropped rest")
        df = df.drop_duplicates("sku_id", keep="first")

    # Missing launch_date: impute with the earliest sales date for that SKU later;
    # for now flag and fall back to the dataset's overall earliest date.
    n_missing_launch = df["launch_date"].isna().sum()
    if n_missing_launch:
        log(f"sku_master: {n_missing_launch} SKUs missing launch_date — "
            f"will backfill from their first sales_daily record")

    return df


def clean_sales_daily(sales: pd.DataFrame, sku_ids: set) -> pd.DataFrame:
    df = sales.copy()
    n0 = len(df)

    # Drop exact duplicate rows
    n_dupes = df.duplicated(["date", "sku_id"]).sum()
    if n_dupes:
        df = df.drop_duplicates(["date", "sku_id"], keep="first")
        log(f"sales_daily: dropped {n_dupes} duplicate (date, sku_id) rows")

    # Drop rows for SKUs not in sku_master (orphan rows)
    n_before = len(df)
    df = df[df["sku_id"].isin(sku_ids)]
    n_orphans = n_before - len(df)
    if n_orphans:
        log(f"sales_daily: dropped {n_orphans} rows referencing unknown sku_id")

    # Missing unit_price: derive from revenue/units_sold where possible,
    # else fall back to category-median price (filled later after merge)
    n_missing_price = df["unit_price"].isna().sum()
    can_derive = df["unit_price"].isna() & (df["units_sold"] > 0)
    df.loc[can_derive, "unit_price"] = (
        df.loc[can_derive, "revenue"] / df.loc[can_derive, "units_sold"]
    )
    still_missing = df["unit_price"].isna().sum()
    log(f"sales_daily: {n_missing_price} missing unit_price -> derived "
        f"{n_missing_price - still_missing} from revenue/units_sold, "
        f"{still_missing} left to fill with category median after merge")

    # Outlier units_sold: cap at 99.5th percentile per SKU (fat-finger typos)
    # rather than dropping the row, so we don't lose the date.
    n_before_sum = df["units_sold"].sum()
    per_sku_cap = np.ceil(df.groupby("sku_id")["units_sold"].transform(
        lambda s: s.quantile(0.995)
    ))
    over_cap = df["units_sold"] > per_sku_cap
    df.loc[over_cap, "units_sold"] = per_sku_cap[over_cap].astype(int)
    n_after_sum = df["units_sold"].sum()
    log(f"sales_daily: capped per-SKU outlier units_sold at the 99.5th percentile "
        f"(total units_sold {n_before_sum:.0f} -> {n_after_sum:.0f})")

    # Recompute revenue where price was just derived/filled (keep consistent)
    df["revenue"] = df["units_sold"] * df["unit_price"]

    log(f"sales_daily: {n0} raw rows -> {len(df)} cleaned rows")
    return df


def clean_inventory(inv: pd.DataFrame, sku_ids: set) -> pd.DataFrame:
    df = inv.copy()
    n0 = len(df)

    df = df[df["sku_id"].isin(sku_ids)]

    # Negative on_hand_units is a data-entry error -> clip at 0, log how many
    n_negative = (df["on_hand_units"] < 0).sum()
    if n_negative:
        df.loc[df["on_hand_units"] < 0, "on_hand_units"] = 0
        log(f"inventory_snapshots: clipped {n_negative} negative on_hand_units to 0")

    log(f"inventory_snapshots: {n0} raw rows -> {len(df)} cleaned rows")
    return df


def build_analysis_dataset(sales, sku, calendar, inventory):
    # Fill remaining missing unit_price with category median price
    merged = sales.merge(sku[["sku_id", "category", "subcategory", "list_price"]],
                          on="sku_id", how="left")
    cat_median_price = merged.groupby("category")["unit_price"].transform("median")
    still_missing = merged["unit_price"].isna()
    merged.loc[still_missing, "unit_price"] = cat_median_price[still_missing]
    merged.loc[still_missing, "revenue"] = (
        merged.loc[still_missing, "units_sold"] * merged.loc[still_missing, "unit_price"]
    )
    log(f"sales_daily: filled {still_missing.sum()} remaining missing unit_price "
        f"with category median")

    # Join calendar attributes
    merged = merged.merge(calendar, on="date", how="left", suffixes=("", "_cal"))

    # Backfill missing launch_date from first sale, then join sku attributes
    first_sale = sales.groupby("sku_id")["date"].min().rename("first_sale_date")
    sku2 = sku.merge(first_sale, on="sku_id", how="left")
    sku2["launch_date"] = sku2["launch_date"].fillna(sku2["first_sale_date"])
    sku2 = sku2.drop(columns=["first_sale_date"])

    analysis = merged.merge(
        sku2[["sku_id", "launch_date", "unit_cost", "list_price"]],
        on="sku_id", how="left", suffixes=("", "_sku")
    )

    # drop the duplicate list_price column brought in from the first merge
    if "list_price_sku" in analysis.columns:
        analysis["list_price"] = analysis["list_price"].fillna(analysis["list_price_sku"])
        analysis = analysis.drop(columns=["list_price_sku"])

    return analysis, sku2


def main():
    sales, sku, calendar, inventory = load_raw()

    sku_clean = clean_sku_master(sku)
    sku_ids = set(sku_clean["sku_id"])

    sales_clean = clean_sales_daily(sales, sku_ids)
    inv_clean = clean_inventory(inventory, sku_ids)

    analysis_df, sku_final = build_analysis_dataset(sales_clean, sku_clean, calendar, inv_clean)

    out_analysis = DATA_DIR / "analysis_ready.csv"
    out_sku = DATA_DIR / "sku_master_clean.csv"
    out_inv = DATA_DIR / "inventory_clean.csv"

    analysis_df.to_csv(out_analysis, index=False)
    sku_final.to_csv(out_sku, index=False)
    inv_clean.to_csv(out_inv, index=False)

    log(f"\nSaved: {out_analysis.name} ({analysis_df.shape}), "
        f"{out_sku.name} ({sku_final.shape}), {out_inv.name} ({inv_clean.shape})")

    with open(REPORTS_DIR / "data_quality_report.md", "w") as f:
        f.write("# Data-Quality & Cleaning Log (D1/D2)\n\n")
        f.write("Auto-generated by `src/pipeline.py`. Every cleaning decision below\n")
        f.write("was made in code (not manually) and is reproducible by re-running the script.\n\n")
        f.write("```\n" + "\n".join(log_lines) + "\n```\n")

    print(f"\nData-quality report written to {REPORTS_DIR / 'data_quality_report.md'}")


if __name__ == "__main__":
    main()
