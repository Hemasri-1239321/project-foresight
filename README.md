# Project FORESIGHT — Demand & Inventory Intelligence

AI-powered demand forecasting and inventory risk platform, built for the Zidio
Internship "Project FORESIGHT" client engagement (client: NorthBay Living).

## ⚠️ A note on the data

The brief (Section 05) states a synthetic dataset accompanies it. **No dataset
file was ever attached to the brief or Instructions doc on the Zidio
platform** — we checked both PDFs thoroughly and messaged our mentor, with no
response before the deadline. To avoid losing the engagement to a missing
file, we generated our own synthetic dataset matching **the exact schema in
Appendix A** (same tables, same columns, same realistic data-quality issues:
missing values, duplicates, inconsistent category labels). See
`data/README_DATA.md` for full details. If the "real" dataset turns up, it can
be dropped into `data/` in place of ours — the pipeline code needs no changes
since the schema is identical.

## Problem

NorthBay Living (D2C home & lifestyle brand) plans inventory on spreadsheets
and gut feel. They stock out of best-sellers (lost sales) and sit on slow
movers (locked capital, eventual markdowns). This project delivers a weekly
SKU-level demand forecast, a stockout/overstock risk score, and a planning
dashboard the ops team can use without a data scientist in the room.

## Setup & run

```bash
python -m venv venv && source venv/bin/activate   # optional but recommended
pip install -r requirements.txt

# 1. Clean & merge the 4 raw extracts into one analysis-ready dataset
python src/pipeline.py

# 2. Train + backtest the forecast model, produce a 6-week forward forecast
python src/forecast.py

# 3. Score stockout/overstock risk and quantify rupee impact
python src/risk.py

# 4. Launch the dashboard
streamlit run app/streamlit_app.py
```

Each step re-runs end-to-end from the raw CSVs in `data/` — no manual steps,
no notebook-only results, and no fixed randomness (LightGBM seed is fixed for
reproducibility).

## Backtest result (WAPE vs baseline)

See `reports/model_summary.md` for the exact numbers after running
`forecast.py`. Backtesting uses **rolling-origin cross-validation** (never a
random split, since this is time series) — the model is only trusted if it
beats a seasonal-naive baseline honestly, per the engagement's non-negotiable
rule (Section 07).

## Repository structure

```
foresight/
  data/                     # raw + processed CSVs (see README_DATA.md)
  src/
    pipeline.py             # D1: ingest + clean + merge (raw -> analysis_ready.csv)
    forecast.py             # D3: baseline + LightGBM model, rolling-origin backtest
    risk.py                 # D4: stockout/overstock scoring, rupee impact
  app/
    streamlit_app.py        # D5/D6: planning dashboard (forecast, risk grid, reorder list)
  reports/                  # auto-generated: data-quality log, model summary, risk summary
  requirements.txt
  README.md
```

## Key assumptions

- Forecast horizon: 6 weeks (within the brief's suggested 6–8 week range).
- WAPE is the primary accuracy metric (robust to low-volume SKUs).
- Stockout risk compares forecast demand over lead time against on-hand +
  on-order stock; overstock risk compares on-hand stock against 6-week
  forward demand. Both are clipped to [0, 1] and thresholded at 0.5 for the
  decisioning quadrants, matching Section 08 of the brief.
- If the model doesn't beat the baseline on backtest, the dashboard ships the
  baseline forecast for that run and says so — never a faked win.

## Team

Built by a 4-person team for the Zidio Data Science & Analytics internship
track. See `reports/` for the data-quality memo, model summary, and risk
summary that feed the executive readout and demo video.
