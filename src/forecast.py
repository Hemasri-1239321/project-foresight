"""
Project FORESIGHT — Demand Forecast (D3)
Aggregates daily sales to weekly SKU-level series, builds a seasonal-naive
baseline, engineers features, trains a LightGBM model, backtests both with
rolling-origin CV, and reports WAPE. Produces a 6-week forward forecast with
an 80% interval for every SKU.

Run with: python src/forecast.py
"""
import pandas as pd
import numpy as np
from pathlib import Path
import lightgbm as lgb

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
REPORTS_DIR = Path(__file__).resolve().parent.parent / "reports"
REPORTS_DIR.mkdir(exist_ok=True)

HORIZON_WEEKS = 6          # how far ahead we forecast
MIN_HISTORY_WEEKS = 10     # SKUs with less history than this use a category fallback
SEASONAL_LAG_WEEKS = 52    # "same week last year" for the naive baseline; falls back to 4


def wape(actual, pred):
    actual = np.asarray(actual, dtype=float)
    pred = np.asarray(pred, dtype=float)
    denom = np.sum(np.abs(actual))
    if denom == 0:
        return np.nan
    return np.sum(np.abs(actual - pred)) / denom


def build_weekly_series(analysis_df: pd.DataFrame) -> pd.DataFrame:
    df = analysis_df.copy()
    df["week_start"] = df["date"].dt.to_period("W-MON").dt.start_time

    # keep only full weeks: the first and last weeks in the data have 2-3 days,
    # and a half-empty week looks like a sudden fall in sales
    days_in_week = df.groupby("week_start")["date"].nunique()
    full_weeks = days_in_week[days_in_week == 7].index
    df = df[df["week_start"].isin(full_weeks)]

    weekly = (
        df.groupby(["sku_id", "category", "week_start"], as_index=False)
        .agg(units_sold=("units_sold", "sum"),
             revenue=("revenue", "sum"),
             promo_flag=("promo_flag", "max"),
             is_holiday=("is_holiday", "max"))
    )
    return weekly


def make_features(weekly: pd.DataFrame) -> pd.DataFrame:
    df = weekly.sort_values(["sku_id", "week_start"]).copy()
    g = df.groupby("sku_id")["units_sold"]

    # lag features (never use future info)
    for lag in [1, 2, 4, 8]:
        df[f"lag_{lag}"] = g.shift(lag)
    df["roll_mean_4"] = g.shift(1).rolling(4).mean().reset_index(level=0, drop=True)
    df["roll_mean_8"] = g.shift(1).rolling(8).mean().reset_index(level=0, drop=True)
    df["roll_std_4"] = g.shift(1).rolling(4).std().reset_index(level=0, drop=True)

    df["week_of_year"] = df["week_start"].dt.isocalendar().week.astype(int)
    df["month"] = df["week_start"].dt.month
    df["sin_woy"] = np.sin(2 * np.pi * df["week_of_year"] / 52)
    df["cos_woy"] = np.cos(2 * np.pi * df["week_of_year"] / 52)

    df["category_code"] = df["category"].astype("category").cat.codes
    return df


def seasonal_naive_forecast(history: pd.Series, horizon: int, lag_weeks: int = SEASONAL_LAG_WEEKS):
    """Predict each future week as the value `lag_weeks` back; fall back to a
    4-week lag (or the series mean) when there isn't enough history yet."""
    vals = history.values
    n = len(vals)
    preds = []
    for h in range(1, horizon + 1):
        idx = n + h - 1 - lag_weeks
        if 0 <= idx < n:
            preds.append(vals[idx])
        else:
            idx4 = n + h - 1 - 4
            if 0 <= idx4 < n:
                preds.append(vals[idx4])
            else:
                preds.append(vals[-4:].mean() if n >= 1 else 0.0)
    return np.array(preds)


def predict_week_by_week(model, history, weeks, cat_code, feature_cols):
    """Forecast the given weeks for one SKU. Each prediction is added to the
    history and becomes a lag for the next week, so the model never sees the
    real sales of the weeks it is forecasting."""
    extended = list(history)
    preds = []
    for wk in weeks:
        woy = wk.isocalendar()[1]
        row = pd.DataFrame([{
            "lag_1": extended[-1] if len(extended) >= 1 else 0,
            "lag_2": extended[-2] if len(extended) >= 2 else 0,
            "lag_4": extended[-4] if len(extended) >= 4 else 0,
            "lag_8": extended[-8] if len(extended) >= 8 else 0,
            "roll_mean_4": np.mean(extended[-4:]) if len(extended) >= 1 else 0,
            "roll_mean_8": np.mean(extended[-8:]) if len(extended) >= 1 else 0,
            "roll_std_4": np.std(extended[-4:], ddof=1) if len(extended) >= 2 else 0,
            "sin_woy": np.sin(2 * np.pi * woy / 52), "cos_woy": np.cos(2 * np.pi * woy / 52),
            "month": wk.month, "promo_flag": 0, "is_holiday": 0,
            "category_code": cat_code,
        }])[feature_cols]
        pred = max(0.0, float(model.predict(row)[0]))
        preds.append(pred)
        extended.append(pred)
    return preds


def rolling_origin_backtest(weekly_feat: pd.DataFrame, n_folds=4, fold_gap=6):
    """
    Rolling-origin backtest: repeatedly pick a cutoff week, train on everything
    before it, predict the next `fold_gap` weeks the same way as the real
    forecast (week by week, on the model's own predictions), and compare the
    baseline with the model.
    """
    feature_cols = [
        "lag_1", "lag_2", "lag_4", "lag_8",
        "roll_mean_4", "roll_mean_8", "roll_std_4",
        "sin_woy", "cos_woy", "month", "promo_flag", "is_holiday", "category_code",
    ]

    weeks = sorted(weekly_feat["week_start"].unique())
    if len(weeks) < fold_gap * (n_folds + 2):
        n_folds = max(1, len(weeks) // fold_gap - 2)

    fold_results = []
    for fold in range(n_folds):
        cutoff_idx = len(weeks) - fold_gap * (n_folds - fold)
        if cutoff_idx <= MIN_HISTORY_WEEKS:
            continue
        cutoff = weeks[cutoff_idx]
        test_weeks = weeks[cutoff_idx: cutoff_idx + fold_gap]
        if not test_weeks:
            continue

        train = weekly_feat[weekly_feat["week_start"] < cutoff].dropna(subset=feature_cols)
        test = weekly_feat[weekly_feat["week_start"].isin(test_weeks)]

        if len(train) < 50 or test.empty:
            continue

        model = lgb.LGBMRegressor(
            n_estimators=200, max_depth=5, learning_rate=0.05,
            min_child_samples=10, verbose=-1,
        )
        model.fit(train[feature_cols], train["units_sold"])
        test_valid = test.dropna(subset=feature_cols)
        if test_valid.empty:
            continue

        # model and seasonal-naive baseline for the same test rows, computed
        # per-SKU from history strictly before the cutoff (no leakage)
        model_pred, baseline_preds = [], []
        for sku_id, sub_test in test_valid.groupby("sku_id"):
            hist = weekly_feat[
                (weekly_feat["sku_id"] == sku_id) & (weekly_feat["week_start"] < cutoff)
            ].sort_values("week_start")["units_sold"]
            model_pred.extend(predict_week_by_week(
                model, hist, sub_test["week_start"], sub_test["category_code"].iloc[0], feature_cols))
            preds = seasonal_naive_forecast(hist, len(sub_test))
            baseline_preds.extend(preds[: len(sub_test)])

        fold_wape_model = wape(test_valid["units_sold"], model_pred)
        fold_wape_baseline = wape(test_valid["units_sold"], baseline_preds)
        fold_results.append(dict(fold=fold, cutoff=str(cutoff.date()),
                                  wape_model=fold_wape_model, wape_baseline=fold_wape_baseline,
                                  n_rows=len(test_valid)))

    return pd.DataFrame(fold_results), feature_cols


def train_final_model(weekly_feat: pd.DataFrame, feature_cols):
    train = weekly_feat.dropna(subset=feature_cols)
    model = lgb.LGBMRegressor(
        n_estimators=300, max_depth=5, learning_rate=0.05,
        min_child_samples=10, verbose=-1,
    )
    model.fit(train[feature_cols], train["units_sold"])

    # residual std for a simple, honest 80% interval (not a fancy quantile model,
    # but transparent and good enough for the ops team to gauge confidence)
    resid = train["units_sold"] - np.clip(model.predict(train[feature_cols]), 0, None)
    resid_std = resid.std()
    return model, resid_std


def forecast_forward(weekly_feat, model, resid_std, feature_cols, horizon=HORIZON_WEEKS):
    results = []
    last_week = weekly_feat["week_start"].max()
    future_weeks = [last_week + pd.Timedelta(weeks=i) for i in range(1, horizon + 1)]

    for sku_id, g in weekly_feat.groupby("sku_id"):
        g = g.sort_values("week_start").reset_index(drop=True)
        cat_code = g["category_code"].iloc[-1]
        category = g["category"].iloc[-1]
        history = g["units_sold"].tolist()

        # seasonal-naive forecast for this SKU
        naive_preds = seasonal_naive_forecast(pd.Series(history), horizon)

        # model forecast: week by week, feeding predictions back in as lags
        model_preds = predict_week_by_week(model, history, future_weeks, cat_code, feature_cols)

        for i, wk in enumerate(future_weeks):
            results.append(dict(
                sku_id=sku_id, category=category, week_start=wk,
                forecast_model=model_preds[i],
                forecast_baseline=naive_preds[i],
                forecast_lower=max(0.0, model_preds[i] - 1.28 * resid_std),
                forecast_upper=model_preds[i] + 1.28 * resid_std,
            ))

    return pd.DataFrame(results)


def main():
    analysis_df = pd.read_csv(DATA_DIR / "analysis_ready.csv", parse_dates=["date"])
    weekly = build_weekly_series(analysis_df)
    weekly_feat = make_features(weekly)

    print("Running rolling-origin backtest (this may take a minute)...")
    backtest_df, feature_cols = rolling_origin_backtest(weekly_feat)
    print(backtest_df)

    overall_wape_model = np.average(backtest_df["wape_model"], weights=backtest_df["n_rows"])
    overall_wape_baseline = np.average(backtest_df["wape_baseline"], weights=backtest_df["n_rows"])
    beats_baseline = overall_wape_model < overall_wape_baseline

    print(f"\nOverall backtest WAPE — model: {overall_wape_model:.3f}, "
          f"baseline: {overall_wape_baseline:.3f}")
    print("Model BEATS baseline" if beats_baseline else
          "Model does NOT beat baseline — shipping baseline is the honest call")

    model, resid_std = train_final_model(weekly_feat, feature_cols)
    forecast_df = forecast_forward(weekly_feat, model, resid_std, feature_cols)

    # if the model didn't beat the baseline, be honest about it in the output
    forecast_df["model_beats_baseline"] = beats_baseline
    forecast_df["chosen_forecast"] = np.where(
        beats_baseline, forecast_df["forecast_model"], forecast_df["forecast_baseline"]
    )

    out_path = DATA_DIR / "forecast.csv"
    forecast_df.to_csv(out_path, index=False)
    weekly_feat.to_csv(DATA_DIR / "weekly_history.csv", index=False)
    backtest_df.to_csv(REPORTS_DIR / "backtest_results.csv", index=False)

    with open(REPORTS_DIR / "model_summary.md", "w") as f:
        f.write("# Forecast Model Summary (D3)\n\n")
        f.write(f"- Forecast horizon: {HORIZON_WEEKS} weeks\n")
        f.write(f"- Backtest folds: {len(backtest_df)} (rolling-origin, no leakage)\n")
        f.write(f"- **Overall WAPE — model: {overall_wape_model:.3f}, "
                f"seasonal-naive baseline: {overall_wape_baseline:.3f}**\n")
        f.write(f"- Model beats baseline: **{beats_baseline}**\n\n")
        f.write("## Per-fold results\n\n")
        f.write(backtest_df.to_markdown(index=False))

    print(f"\nSaved forecast.csv ({forecast_df.shape}), weekly_history.csv, "
          f"and reports/model_summary.md")


if __name__ == "__main__":
    main()
