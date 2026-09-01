# Project FORESIGHT — Synthetic Dataset

**This dataset was generated to match the schema in Appendix A of the Project
FORESIGHT brief, because no dataset was attached to the brief/instructions
in Zidio.** Check with your mentor (Chandan Mishra) in case the real
NorthBay Living extract exists somewhere on the platform — if it turns up,
swap it in; your pipeline code should not need to change since the columns
match exactly.

## Files

| File | Rows | Grain |
|---|---|---|
| `sales_daily.csv` | ~64,500 | one row per SKU per day |
| `sku_master.csv` | 123 | one row per SKU (3 intentional duplicates) |
| `calendar.csv` | 600 | one row per date (2023-01-01 to 2024-08-22) |
| `inventory_snapshots.csv` | ~10,200 | one row per SKU per week |

## Known data-quality issues (intentional — this is your cleaning work)

- `sales_daily.unit_price`: ~2% missing (NaN)
- `sales_daily`: ~0.3% duplicate rows, ~0.1% fat-finger outliers in
  `units_sold` (e.g. a typo'd extra zero), ~0.5% of rows missing entirely
  (simulated feed gaps)
- `sku_master.category` / `subcategory`: inconsistent casing and stray
  whitespace (`"DECOR"`, `" small appliances "`, `"Decor"` all mean the
  same category) — needs normalizing
- `sku_master`: 4 SKUs with missing `launch_date`; 3 duplicate SKU rows
  with slightly different `unit_cost` (data entry dupes)
- `inventory_snapshots`: a handful of negative `on_hand_units` (data entry
  error), ~1% of weekly snapshots missing

## What's realistic and built in

- Weekly seasonality (weekend lift), yearly seasonality (Aug–Sep festive
  bump, December peak, January dip)
- Promotions from `calendar.promo_event` boost demand ~60% and drop price
  ~15% on affected SKUs
- Per-SKU trend: ~15% declining ("dead stock" candidates), ~30% growing
  ("best sellers"), rest flat
- ~15% of SKUs launched partway through the history (new SKUs with short
  history — good for testing your "sparse history" fallback logic)
- Inventory snapshots simulate a simple reorder-point/lead-time cycle, so
  you'll see genuine stockouts and overstock situations to detect

## Regenerating

Run `generate_data.py` (seed is fixed at 42, so output is reproducible).
