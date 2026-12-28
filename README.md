# Foresight: Demand Forecasting and Stock Planning

Foresight forecasts the weekly sales of 120 products for the next 6 weeks and shows which ones to reorder. It was a project in the Zidio Data Science & Analytics internship (August to November 2026), for a home-products brand called NorthBay Living.

**Live dashboard:** https://foresight-hemasri.streamlit.app

| Result | Value |
|---|---|
| Forecast error (WAPE), LightGBM | **0.195** |
| Forecast error (WAPE), same week last year | 0.257 |
| Improvement | about 24% lower error |
| Products to reorder now | 78 of 120 |

WAPE = all the errors added up ÷ all the real sales added up. Lower is better.

## How it works

1. **Clean** (`src/pipeline.py`). Joins 4 raw tables, merges 9 category spellings into 3, removes 192 duplicate sales rows and fills 1,288 missing prices. 64,293 rows are left.
2. **Forecast** (`src/forecast.py`). One LightGBM model learns from all 120 products. It uses the sales of 1, 2, 4 and 8 weeks ago, 4-week and 8-week averages, the time of year, promotions and holidays. Weeks with missing days are left out.
3. **Find the risk** (`src/risk.py`). Compares the forecast with the stock in hand and on order, and marks each product as reorder now, healthy, watch or clear.
4. **Show it** (`app/streamlit_app.py`). A Streamlit dashboard with filters for category and product.

## How it was tested

Each test trains only on the past and forecasts the next 6 weeks. The forecast for one week becomes the input for the next, so the model never sees the real sales of the test weeks. It had a lower error in all 4 tests.

| Test starts | LightGBM | Same week last year |
|---|---|---|
| 5 Mar 2024 | 0.192 | 0.263 |
| 16 Apr 2024 | 0.207 | 0.265 |
| 28 May 2024 | 0.196 | 0.255 |
| 9 Jul 2024 | 0.186 | 0.244 |

Products with less than a year of history are compared with their sales 4 weeks earlier.

## Data

The data is synthetic. It follows the table format in the project brief, with missing values, duplicates and typing mistakes added on purpose. `data/generate_data.py` creates it, and `data/README_DATA.md` describes it.

## Run it

```bash
pip install -r requirements.txt
python src/pipeline.py
python src/forecast.py
python src/risk.py
streamlit run app/streamlit_app.py
```

## Team

Foresight was a 4-person team project: Narina HemaSri, Shehjad Shabbir Sayyad, Mohan A and Yaramala Sai Sandeep Reddy.

This repo is Narina HemaSri's version. Sandeep's repo, [foresight-demand-inventory](https://github.com/YaramalaSaiSandeepreddy/foresight-demand-inventory), has another version with a different dataset and model.
