
"""
workspace_conversion_timeseries.py

Time-series forecasting script for workspace conversion rates.

What this script does
---------------------
1) Defines daily and monthly conversion rate series from the raw workspace CSV.
2) Also defines optional cohort-based conversion rates (e.g., 90-day conversion by signup cohort),
   which are often more faithful to funnel analysis because conversions lag signups.
3) Aggregates workspace-level features (categorical + numeric) to time-period level.
4) Fits and compares UNIVARIATE vs MULTIVARIATE models:
   - SARIMAX (statsmodels) - univariate with optional exogenous regressors
   - Lagged LightGBM (if installed) - both univariate and multivariate
   - Lagged XGBoost (if installed) - both univariate and multivariate
   - ElasticNet baseline with lag features
5) Uses chronological train/test split (oldest 80%, newest 20%).
6) Writes forecasts, metrics, feature importance, and simple explanations to disk.

Feature Types
-------------
- Lag Features: Past conversion rates (lag_1, lag_7, rolling_mean_7, etc.)
- Categorical Aggregates: Proportions per period (pct_Micro, pct_organic_search, etc.)
- Numeric Aggregates: Means per period (avg_invites_7d, avg_joins_7d, etc.)
- Signup Feature Rates: Proportion selecting each feature (pct_automations, pct_kanban, etc.)

Usage
-----
python workspace_conversion_timeseries.py \
  --csv "/mnt/data/Sr. Data Scientist - Take Home Data - df_2026.csv" \
  --outdir "/mnt/data/ts_results"

Optional:
  --horizon_cohort_days 90
"""

import argparse
import ast
import json
import math
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.linear_model import ElasticNet
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import LabelEncoder

warnings.filterwarnings("ignore")

try:
    from lightgbm import LGBMRegressor
    HAS_LGBM = True
except Exception:
    HAS_LGBM = False

try:
    from xgboost import XGBRegressor
    HAS_XGB = True
except Exception:
    HAS_XGB = False

try:
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    HAS_STATSMODELS = True
except Exception:
    HAS_STATSMODELS = False


# -----------------------------
# Feature Definitions
# -----------------------------

# Categorical features to aggregate as proportions per time period
CATEGORICAL_FEATURES = [
    "SEGMENT",
    "WORKSPACE_SALES_REGION",
    "WORKSPACE_ACQUISITION_SOURCE",
    "WORKSPACE_DOMAIN_TYPE",
    "WORKSPACE_ONBOARDING_USE_CASE",
    "WORKSPACE_ONBOARDING_SOLUTIONS",
]

# Numeric features to aggregate as means per time period
NUMERIC_FEATURES = [
    "INVITES_IN_FIRST_7D",
    "JOINS_IN_FIRST_7D",
]

# Known onboarding feature options (from WORKSPACE_ONBOARDING_FEATURES JSON)
ONBOARDING_FEATURE_OPTIONS = [
    "automations",
    "clips",
    "crm",
    "dashboards",
    "docs_wikis",
    "forms",
    "goals_okrs",
    "kanban_board",
    "scheduling",
    "sprints",
    "time_tracking",
    "whiteboards",
]


# -----------------------------
# Helpers
# -----------------------------

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", required=True, type=str)
    p.add_argument("--outdir", default="ts_results", type=str)
    p.add_argument("--horizon_cohort_days", default=90, type=int)
    return p.parse_args()


def smape(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    denom = (np.abs(y_true) + np.abs(y_pred)) / 2.0
    out = np.where(denom == 0, 0, np.abs(y_true - y_pred) / denom)
    return float(np.mean(out)) * 100.0


def mape_safe(y_true, y_pred, eps=1e-8):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    denom = np.maximum(np.abs(y_true), eps)
    return float(np.mean(np.abs((y_true - y_pred) / denom))) * 100.0


def rmse(y_true, y_pred):
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def clip_rate(x):
    return np.clip(np.asarray(x, dtype=float), 0.0, 1.0)


def write_df(df, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


# -----------------------------
# Data prep and rate definitions
# -----------------------------

def safe_json_list(x):
    """Parse JSON list from string."""
    if pd.isna(x):
        return []
    if isinstance(x, list):
        return x
    try:
        return json.loads(x)
    except Exception:
        try:
            return ast.literal_eval(x)
        except Exception:
            return []


def load_prepare(csv_path):
    """Load and prepare workspace data with all features."""
    df = pd.read_csv(csv_path)
    
    # Parse datetime columns
    for c in ["WORKSPACE_CREATED_AT", "WORKSPACE_PAID_CONVERSION_AT"]:
        df[c] = pd.to_datetime(df[c], errors="coerce")
    
    # Deduplicate by workspace
    if "WORKSPACE_ID" in df.columns:
        df = df.sort_values("WORKSPACE_CREATED_AT").drop_duplicates("WORKSPACE_ID", keep="last").reset_index(drop=True)
    
    # Target variable
    df["converted"] = df["WORKSPACE_PAID_CONVERSION_AT"].notna().astype(int)
    
    # Parse onboarding features JSON and create binary columns
    if "WORKSPACE_ONBOARDING_FEATURES" in df.columns:
        feature_lists = df["WORKSPACE_ONBOARDING_FEATURES"].apply(safe_json_list)
        for feat in ONBOARDING_FEATURE_OPTIONS:
            df[f"feat_{feat}"] = feature_lists.apply(lambda x: 1 if feat in x else 0)
        df["n_selected_features"] = feature_lists.apply(len)
    
    # Fill missing numeric features with 0
    for col in NUMERIC_FEATURES:
        if col in df.columns:
            df[col] = df[col].fillna(0)
    
    # Fill missing categorical features with "Unknown"
    for col in CATEGORICAL_FEATURES:
        if col in df.columns:
            df[col] = df[col].fillna("Unknown")
    
    return df


def aggregate_features_by_period(df, date_col, freq):
    """
    Aggregate workspace-level features to time-period level.
    
    Returns a DataFrame with:
    - Categorical proportions: pct_{category}_{value} for each category
    - Numeric means: avg_{column} for each numeric column
    - Onboarding feature rates: pct_feat_{feature} for each onboarding feature
    """
    # Add period column
    if freq == "D":
        df = df.copy()
        df["_period"] = df[date_col].dt.floor("D")
    else:  # MS (monthly)
        df = df.copy()
        df["_period"] = df[date_col].dt.to_period("M").dt.to_timestamp()
    
    agg_dict = {"WORKSPACE_ID": "count"}  # count workspaces per period
    rename_dict = {"WORKSPACE_ID": "workspace_count"}
    
    # Aggregate numeric features as means
    for col in NUMERIC_FEATURES:
        if col in df.columns:
            agg_dict[col] = "mean"
            rename_dict[col] = f"avg_{col.lower()}"
    
    # Aggregate n_selected_features if exists
    if "n_selected_features" in df.columns:
        agg_dict["n_selected_features"] = "mean"
        rename_dict["n_selected_features"] = "avg_n_selected_features"
    
    # Aggregate onboarding feature binary columns as means (= proportion selecting)
    for feat in ONBOARDING_FEATURE_OPTIONS:
        col = f"feat_{feat}"
        if col in df.columns:
            agg_dict[col] = "mean"
            rename_dict[col] = f"pct_{feat}"
    
    # Aggregate conversion rate
    if "converted" in df.columns:
        agg_dict["converted"] = "mean"
        rename_dict["converted"] = "conversion_rate"
    
    # Basic aggregation
    agg_df = df.groupby("_period").agg(agg_dict).reset_index().rename(columns=rename_dict)
    agg_df = agg_df.rename(columns={"_period": date_col})
    
    # Now handle categorical features - create proportion columns for each value
    cat_dfs = [agg_df]
    for cat_col in CATEGORICAL_FEATURES:
        if cat_col in df.columns:
            # One-hot encode and aggregate
            cat_props = df.groupby("_period")[cat_col].value_counts(normalize=True).unstack(fill_value=0)
            cat_props.columns = [f"pct_{cat_col}_{str(v).replace(' ', '_').replace('(', '').replace(')', '')}" 
                                 for v in cat_props.columns]
            cat_props = cat_props.reset_index().rename(columns={"_period": date_col})
            cat_dfs.append(cat_props)
    
    # Merge all categorical proportion dataframes
    result = cat_dfs[0]
    for cat_df in cat_dfs[1:]:
        result = result.merge(cat_df, on=date_col, how="left")
    
    return result


def make_operational_series(df):
    """
    Operational conversion rate:
        conversions observed in the period / workspaces created in the same period

    This is easy to monitor and forecast as a top-line KPI, but note that numerator and denominator
    refer to different cohorts because conversions typically lag creation.
    
    Also aggregates workspace-level features to time-period level for multivariate forecasting.
    """
    created_daily = (
        df.assign(date=df["WORKSPACE_CREATED_AT"].dt.floor("D"))
          .groupby("date").size().rename("created_count")
    )
    converted_daily = (
        df.loc[df["WORKSPACE_PAID_CONVERSION_AT"].notna()]
          .assign(date=df.loc[df["WORKSPACE_PAID_CONVERSION_AT"].notna(), "WORKSPACE_PAID_CONVERSION_AT"].dt.floor("D"))
          .groupby("date").size().rename("paid_conversion_count")
    )

    full_daily_index = pd.date_range(
        start=min(created_daily.index.min(), converted_daily.index.min() if len(converted_daily) else created_daily.index.min()),
        end=max(created_daily.index.max(), converted_daily.index.max() if len(converted_daily) else created_daily.index.max()),
        freq="D"
    )
    daily = pd.DataFrame(index=full_daily_index)
    daily.index.name = "date"
    daily = daily.join(created_daily, how="left").join(converted_daily, how="left").fillna(0)
    daily["operational_conversion_rate"] = np.where(
        daily["created_count"] > 0,
        daily["paid_conversion_count"] / daily["created_count"],
        0.0
    )
    daily = daily.reset_index()
    
    # Aggregate workspace-level features for daily multivariate model
    daily_features = aggregate_features_by_period(df, "WORKSPACE_CREATED_AT", "D")
    daily_features = daily_features.rename(columns={"WORKSPACE_CREATED_AT": "date"})
    daily_with_features = daily.merge(daily_features, on="date", how="left")

    # Monthly
    created_monthly = (
        df.assign(month=df["WORKSPACE_CREATED_AT"].dt.to_period("M").dt.to_timestamp())
          .groupby("month").size().rename("created_count")
    )
    converted_monthly = (
        df.loc[df["WORKSPACE_PAID_CONVERSION_AT"].notna()]
          .assign(month=df.loc[df["WORKSPACE_PAID_CONVERSION_AT"].notna(), "WORKSPACE_PAID_CONVERSION_AT"].dt.to_period("M").dt.to_timestamp())
          .groupby("month").size().rename("paid_conversion_count")
    )
    full_monthly_index = pd.date_range(
        start=min(created_monthly.index.min(), converted_monthly.index.min() if len(converted_monthly) else created_monthly.index.min()),
        end=max(created_monthly.index.max(), converted_monthly.index.max() if len(converted_monthly) else created_monthly.index.max()),
        freq="MS"
    )
    monthly = pd.DataFrame(index=full_monthly_index)
    monthly.index.name = "month"
    monthly = monthly.join(created_monthly, how="left").join(converted_monthly, how="left").fillna(0)
    monthly["operational_conversion_rate"] = np.where(
        monthly["created_count"] > 0,
        monthly["paid_conversion_count"] / monthly["created_count"],
        0.0
    )
    monthly = monthly.reset_index()
    
    # Aggregate workspace-level features for monthly multivariate model
    monthly_features = aggregate_features_by_period(df, "WORKSPACE_CREATED_AT", "MS")
    monthly_features = monthly_features.rename(columns={"WORKSPACE_CREATED_AT": "month"})
    monthly_with_features = monthly.merge(monthly_features, on="month", how="left")

    return daily, monthly, daily_with_features, monthly_with_features


def make_cohort_rate_series(df, horizon_days=90):
    """
    Cohort conversion rate by signup date/month:
        among workspaces created in period t, what fraction converted within horizon_days?

    Only uses mature cohorts whose horizon window has completed by max observed paid-conversion date.
    """
    max_obs = max(df["WORKSPACE_CREATED_AT"].max(), df["WORKSPACE_PAID_CONVERSION_AT"].max())
    if pd.isna(max_obs):
        raise ValueError("No valid dates found.")

    d = df.copy()
    d["created_date"] = d["WORKSPACE_CREATED_AT"].dt.floor("D")
    d["days_to_convert"] = (d["WORKSPACE_PAID_CONVERSION_AT"] - d["WORKSPACE_CREATED_AT"]).dt.days
    d["converted_within_horizon"] = ((d["days_to_convert"] >= 0) & (d["days_to_convert"] <= horizon_days)).astype(int)

    # Mature daily cohorts only
    mature_cutoff = (max_obs - pd.Timedelta(days=horizon_days)).floor("D")
    mature_daily = d[d["created_date"] <= mature_cutoff].copy()

    daily = (
        mature_daily.groupby("created_date")
        .agg(created_count=("WORKSPACE_ID", "size"),
             paid_within_horizon=("converted_within_horizon", "sum"))
        .reset_index()
        .rename(columns={"created_date": "date"})
    )

    full_daily_index = pd.date_range(daily["date"].min(), daily["date"].max(), freq="D") if len(daily) else pd.DatetimeIndex([])
    daily = (
        pd.DataFrame({"date": full_daily_index})
        .merge(daily, on="date", how="left")
        .fillna(0)
    )
    daily["cohort_conversion_rate"] = np.where(
        daily["created_count"] > 0,
        daily["paid_within_horizon"] / daily["created_count"],
        0.0
    )

    # Mature monthly cohorts only
    d["created_month"] = d["WORKSPACE_CREATED_AT"].dt.to_period("M").dt.to_timestamp()
    mature_monthly = d[d["WORKSPACE_CREATED_AT"] <= mature_cutoff].copy()
    monthly = (
        mature_monthly.groupby("created_month")
        .agg(created_count=("WORKSPACE_ID", "size"),
             paid_within_horizon=("converted_within_horizon", "sum"))
        .reset_index()
        .rename(columns={"created_month": "month"})
    )

    if len(monthly):
        full_monthly_index = pd.date_range(monthly["month"].min(), monthly["month"].max(), freq="MS")
        monthly = (
            pd.DataFrame({"month": full_monthly_index})
            .merge(monthly, on="month", how="left")
            .fillna(0)
        )
        monthly["cohort_conversion_rate"] = np.where(
            monthly["created_count"] > 0,
            monthly["paid_within_horizon"] / monthly["created_count"],
            0.0
        )
    else:
        monthly = pd.DataFrame(columns=["month", "created_count", "paid_within_horizon", "cohort_conversion_rate"])

    return daily, monthly, mature_cutoff


# -----------------------------
# Feature engineering for lag models
# -----------------------------

def add_calendar_features(df, date_col, freq):
    out = df.copy()
    # Ensure date column is datetime type
    out[date_col] = pd.to_datetime(out[date_col])
    if freq == "D":
        out["dow"] = out[date_col].dt.dayofweek
        out["dom"] = out[date_col].dt.day
        out["month"] = out[date_col].dt.month
        out["weekofyear"] = out[date_col].dt.isocalendar().week.astype(int)
    elif freq == "MS":
        out["month_num"] = out[date_col].dt.month
        out["quarter"] = out[date_col].dt.quarter
    return out


def make_lag_features(df, target_col, date_col, freq):
    out = df.copy()
    if freq == "D":
        lags = [1, 2, 3, 7, 14, 21, 28]
        rolls = [7, 14, 28]
        seasonal_lag = 7
    else:  # monthly
        lags = [1, 2, 3, 6, 12]
        rolls = [3, 6]
        seasonal_lag = 12

    for lag in lags:
        out[f"lag_{lag}"] = out[target_col].shift(lag)
    for w in rolls:
        out[f"roll_mean_{w}"] = out[target_col].shift(1).rolling(w).mean()
        out[f"roll_std_{w}"] = out[target_col].shift(1).rolling(w).std()
        out[f"roll_min_{w}"] = out[target_col].shift(1).rolling(w).min()
        out[f"roll_max_{w}"] = out[target_col].shift(1).rolling(w).max()
    out["seasonal_lag"] = out[target_col].shift(seasonal_lag)
    out = add_calendar_features(out, date_col, freq)
    return out


def chronological_split(df, split_frac=0.8):
    d = df.sort_values(df.columns[0]).reset_index(drop=True)
    split_idx = max(1, min(int(np.floor(len(d) * split_frac)), len(d) - 1))
    train = d.iloc[:split_idx].copy()
    test = d.iloc[split_idx:].copy()
    return train, test


# -----------------------------
# Models
# -----------------------------

def fit_sarimax(train_y, test_len, seasonal_period):
    """
    Small fixed-order search to stay runnable.
    """
    if not HAS_STATSMODELS:
        raise ImportError("statsmodels is not installed.")
    
    # For short series, use simpler models without seasonal component
    n = len(train_y)
    if n < seasonal_period * 3:
        # Too short for seasonal models - use simpler candidates
        candidates = [
            ((1, 0, 0), (0, 0, 0, 0)),
            ((1, 0, 1), (0, 0, 0, 0)),
            ((0, 1, 1), (0, 0, 0, 0)),
            ((1, 1, 0), (0, 0, 0, 0)),
            ((1, 1, 1), (0, 0, 0, 0)),
            ((2, 0, 0), (0, 0, 0, 0)),
            ((0, 0, 1), (0, 0, 0, 0)),
        ]
    else:
        candidates = [
            ((1, 0, 0), (0, 0, 0, seasonal_period)),
            ((1, 0, 1), (0, 0, 0, seasonal_period)),
            ((1, 1, 0), (0, 0, 0, seasonal_period)),
            ((1, 1, 1), (0, 0, 0, seasonal_period)),
            ((1, 0, 0), (1, 0, 0, seasonal_period)),
            ((1, 0, 1), (1, 0, 0, seasonal_period)),
            ((1, 1, 1), (1, 0, 0, seasonal_period)),
        ]
    
    best = None
    best_aic = np.inf
    best_cfg = None

    for order, seasonal_order in candidates:
        try:
            model = SARIMAX(
                train_y,
                order=order,
                seasonal_order=seasonal_order,
                trend="c",
                enforce_stationarity=False,
                enforce_invertibility=False,
            )
            # Increase maxiter and use more robust optimization method
            res = model.fit(disp=False, maxiter=500, method='lbfgs')
            if res.aic < best_aic:
                best_aic = res.aic
                best = res
                best_cfg = {"order": order, "seasonal_order": seasonal_order, "aic": float(res.aic)}
        except Exception:
            continue

    if best is None:
        raise RuntimeError("No SARIMAX candidate fit successfully.")

    fc = best.get_forecast(steps=test_len)
    pred = np.asarray(fc.predicted_mean, dtype=float)
    return clip_rate(pred), best_cfg


def prepare_lagged_train_test(df, target_col, date_col, freq):
    """Prepare univariate lagged features for train/test."""
    feat_df = make_lag_features(df, target_col, date_col, freq)
    feat_df = feat_df.dropna().reset_index(drop=True)

    train, test = chronological_split(feat_df, 0.8)
    feature_cols = [c for c in feat_df.columns if c not in {date_col, target_col}]
    X_train = train[feature_cols].copy()
    y_train = train[target_col].copy()
    X_test = test[feature_cols].copy()
    y_test = test[target_col].copy()
    return train, test, feature_cols, X_train, y_train, X_test, y_test


def prepare_multivariate_train_test(df_with_features, target_col, date_col, freq):
    """
    Prepare multivariate features (lag + exogenous) for train/test.
    
    Combines:
    - Lag features from target variable
    - Aggregated categorical proportions
    - Aggregated numeric means
    - Aggregated onboarding feature rates
    """
    # First add lag features
    feat_df = make_lag_features(df_with_features, target_col, date_col, freq)
    
    # Get all exogenous feature columns (those starting with avg_, pct_)
    exog_cols = [c for c in df_with_features.columns 
                 if c.startswith(('avg_', 'pct_')) and c in feat_df.columns]
    
    # Also include workspace_count if present
    if "workspace_count" in feat_df.columns:
        exog_cols.append("workspace_count")
    
    # Drop rows with NaN from lag features
    feat_df = feat_df.dropna().reset_index(drop=True)
    
    if len(feat_df) < 10:
        raise ValueError(f"Not enough data points after lag features: {len(feat_df)}")
    
    train, test = chronological_split(feat_df, 0.8)
    
    # Get all feature columns (lags + exogenous)
    lag_cols = [c for c in feat_df.columns if c.startswith(('lag_', 'roll_', 'seasonal_', 'dow', 'dom', 'month', 'weekofyear', 'quarter'))]
    feature_cols = lag_cols + [c for c in exog_cols if c in feat_df.columns]
    
    # Remove any duplicates and ensure columns exist
    feature_cols = list(dict.fromkeys([c for c in feature_cols if c in feat_df.columns and c not in {date_col, target_col}]))
    
    X_train = train[feature_cols].copy()
    y_train = train[target_col].copy()
    X_test = test[feature_cols].copy()
    y_test = test[target_col].copy()
    
    return train, test, feature_cols, X_train, y_train, X_test, y_test


def fit_lagged_model(model, X_train, y_train, X_test):
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    return clip_rate(pred)


def evaluate_forecast(y_true, y_pred):
    return {
        "mae": mean_absolute_error(y_true, y_pred),
        "rmse": rmse(y_true, y_pred),
        "smape": smape(y_true, y_pred),
        "mape_safe": mape_safe(y_true, y_pred),
    }


def run_forecasting_suite(df, date_col, target_col, freq, outdir: Path, label: str, df_with_features=None):
    """
    Run forecasting models and compare performance.
    
    Args:
        df: DataFrame with date and target columns (for univariate models)
        date_col: Name of date column
        target_col: Name of target column
        freq: Frequency - "D" for daily, "MS" for monthly
        outdir: Output directory
        label: Label for output files
        df_with_features: Optional DataFrame with aggregated features for multivariate models
    """
    outdir.mkdir(parents=True, exist_ok=True)

    # Split raw series 80/20 by date
    raw_train, raw_test = chronological_split(df[[date_col, target_col]].copy(), 0.8)
    raw_train.to_csv(outdir / f"{label}_raw_train.csv", index=False)
    raw_test.to_csv(outdir / f"{label}_raw_test.csv", index=False)

    results = []
    forecasts = []

    # SARIMAX on raw univariate series
    seasonal_period = 7 if freq == "D" else 12
    if len(raw_train) > max(20, seasonal_period * 2) and HAS_STATSMODELS:
        try:
            sarimax_pred, sarimax_cfg = fit_sarimax(raw_train[target_col], len(raw_test), seasonal_period)
            metrics = evaluate_forecast(raw_test[target_col].values, sarimax_pred)
            results.append({
                "model": "sarimax_univariate",
                "model_type": "univariate",
                **metrics,
                **sarimax_cfg,
            })
            f = raw_test[[date_col, target_col]].copy()
            f["prediction"] = sarimax_pred
            f["model"] = "sarimax_univariate"
            forecasts.append(f)
        except Exception as e:
            results.append({"model": "sarimax_univariate", "model_type": "univariate", "error": str(e)})
    else:
        results.append({"model": "sarimax_univariate", "model_type": "univariate", "error": "insufficient length or statsmodels unavailable"})

    # =====================
    # UNIVARIATE MODELS (lag features only)
    # =====================
    try:
        train_f, test_f, feature_cols, X_train, y_train, X_test, y_test = prepare_lagged_train_test(
            df[[date_col, target_col]].copy(), target_col, date_col, freq
        )
        
        # ElasticNet baseline (univariate)
        try:
            en = ElasticNet(alpha=0.001, l1_ratio=0.2, random_state=42, max_iter=10000)
            en_pred = fit_lagged_model(en, X_train, y_train, X_test)
            metrics = evaluate_forecast(y_test.values, en_pred)
            results.append({"model": "elasticnet_univariate", "model_type": "univariate", "n_features": len(feature_cols), **metrics})
            f = test_f[[date_col, target_col]].copy()
            f["prediction"] = en_pred
            f["model"] = "elasticnet_univariate"
            forecasts.append(f)
        except Exception as e:
            results.append({"model": "elasticnet_univariate", "model_type": "univariate", "error": str(e)})

        if HAS_LGBM:
            try:
                lgbm = LGBMRegressor(
                    n_estimators=300, learning_rate=0.05, num_leaves=31,
                    min_child_samples=10, subsample=0.9, colsample_bytree=0.9,
                    reg_alpha=0.1, reg_lambda=0.5, random_state=42, verbose=-1,
                )
                lgbm_pred = fit_lagged_model(lgbm, X_train, y_train, X_test)
                metrics = evaluate_forecast(y_test.values, lgbm_pred)
                results.append({"model": "lightgbm_univariate", "model_type": "univariate", "n_features": len(feature_cols), **metrics})
                f = test_f[[date_col, target_col]].copy()
                f["prediction"] = lgbm_pred
                f["model"] = "lightgbm_univariate"
                forecasts.append(f)
                
                imp = pd.DataFrame({"feature": feature_cols, "importance": lgbm.feature_importances_}).sort_values("importance", ascending=False)
                imp.to_csv(outdir / f"{label}_lightgbm_univariate_feature_importance.csv", index=False)
            except Exception as e:
                results.append({"model": "lightgbm_univariate", "model_type": "univariate", "error": str(e)})

        if HAS_XGB:
            try:
                xgb = XGBRegressor(
                    n_estimators=300, learning_rate=0.05, max_depth=5,
                    min_child_weight=3, subsample=0.9, colsample_bytree=0.9,
                    reg_alpha=0.1, reg_lambda=1.0, random_state=42, objective="reg:squarederror",
                )
                xgb_pred = fit_lagged_model(xgb, X_train, y_train, X_test)
                metrics = evaluate_forecast(y_test.values, xgb_pred)
                results.append({"model": "xgboost_univariate", "model_type": "univariate", "n_features": len(feature_cols), **metrics})
                f = test_f[[date_col, target_col]].copy()
                f["prediction"] = xgb_pred
                f["model"] = "xgboost_univariate"
                forecasts.append(f)
                
                imp = pd.DataFrame({"feature": feature_cols, "importance": xgb.feature_importances_}).sort_values("importance", ascending=False)
                imp.to_csv(outdir / f"{label}_xgboost_univariate_feature_importance.csv", index=False)
            except Exception as e:
                results.append({"model": "xgboost_univariate", "model_type": "univariate", "error": str(e)})
                
    except Exception as e:
        results.append({"model": "univariate_models", "model_type": "univariate", "error": str(e)})

    # =====================
    # MULTIVARIATE MODELS (lag + exogenous features)
    # =====================
    if df_with_features is not None:
        try:
            train_mv, test_mv, feature_cols_mv, X_train_mv, y_train_mv, X_test_mv, y_test_mv = prepare_multivariate_train_test(
                df_with_features, target_col, date_col, freq
            )
            
            # Count feature types
            n_lag_features = len([c for c in feature_cols_mv if c.startswith(('lag_', 'roll_', 'seasonal_'))])
            n_exog_features = len(feature_cols_mv) - n_lag_features
            
            # ElasticNet multivariate
            try:
                en_mv = ElasticNet(alpha=0.001, l1_ratio=0.2, random_state=42, max_iter=10000)
                en_mv_pred = fit_lagged_model(en_mv, X_train_mv, y_train_mv, X_test_mv)
                metrics = evaluate_forecast(y_test_mv.values, en_mv_pred)
                results.append({
                    "model": "elasticnet_multivariate", "model_type": "multivariate",
                    "n_features": len(feature_cols_mv), "n_lag_features": n_lag_features, "n_exog_features": n_exog_features,
                    **metrics
                })
                f = test_mv[[date_col, target_col]].copy()
                f["prediction"] = en_mv_pred
                f["model"] = "elasticnet_multivariate"
                forecasts.append(f)
            except Exception as e:
                results.append({"model": "elasticnet_multivariate", "model_type": "multivariate", "error": str(e)})

            if HAS_LGBM:
                try:
                    lgbm_mv = LGBMRegressor(
                        n_estimators=300, learning_rate=0.05, num_leaves=31,
                        min_child_samples=5, subsample=0.9, colsample_bytree=0.9,
                        reg_alpha=0.1, reg_lambda=0.5, random_state=42, verbose=-1,
                    )
                    lgbm_mv_pred = fit_lagged_model(lgbm_mv, X_train_mv, y_train_mv, X_test_mv)
                    metrics = evaluate_forecast(y_test_mv.values, lgbm_mv_pred)
                    results.append({
                        "model": "lightgbm_multivariate", "model_type": "multivariate",
                        "n_features": len(feature_cols_mv), "n_lag_features": n_lag_features, "n_exog_features": n_exog_features,
                        **metrics
                    })
                    f = test_mv[[date_col, target_col]].copy()
                    f["prediction"] = lgbm_mv_pred
                    f["model"] = "lightgbm_multivariate"
                    forecasts.append(f)
                    
                    # Save feature importance for multivariate model
                    imp_mv = pd.DataFrame({"feature": feature_cols_mv, "importance": lgbm_mv.feature_importances_}).sort_values("importance", ascending=False)
                    imp_mv["feature_type"] = imp_mv["feature"].apply(
                        lambda x: "lag" if x.startswith(('lag_', 'roll_', 'seasonal_')) else 
                                  "calendar" if x in ['dow', 'dom', 'month', 'weekofyear', 'month_num', 'quarter'] else "exogenous"
                    )
                    imp_mv.to_csv(outdir / f"{label}_lightgbm_multivariate_feature_importance.csv", index=False)
                except Exception as e:
                    results.append({"model": "lightgbm_multivariate", "model_type": "multivariate", "error": str(e)})

            if HAS_XGB:
                try:
                    xgb_mv = XGBRegressor(
                        n_estimators=300, learning_rate=0.05, max_depth=5,
                        min_child_weight=3, subsample=0.9, colsample_bytree=0.9,
                        reg_alpha=0.1, reg_lambda=1.0, random_state=42, objective="reg:squarederror",
                    )
                    xgb_mv_pred = fit_lagged_model(xgb_mv, X_train_mv, y_train_mv, X_test_mv)
                    metrics = evaluate_forecast(y_test_mv.values, xgb_mv_pred)
                    results.append({
                        "model": "xgboost_multivariate", "model_type": "multivariate",
                        "n_features": len(feature_cols_mv), "n_lag_features": n_lag_features, "n_exog_features": n_exog_features,
                        **metrics
                    })
                    f = test_mv[[date_col, target_col]].copy()
                    f["prediction"] = xgb_mv_pred
                    f["model"] = "xgboost_multivariate"
                    forecasts.append(f)
                    
                    imp_mv = pd.DataFrame({"feature": feature_cols_mv, "importance": xgb_mv.feature_importances_}).sort_values("importance", ascending=False)
                    imp_mv["feature_type"] = imp_mv["feature"].apply(
                        lambda x: "lag" if x.startswith(('lag_', 'roll_', 'seasonal_')) else 
                                  "calendar" if x in ['dow', 'dom', 'month', 'weekofyear', 'month_num', 'quarter'] else "exogenous"
                    )
                    imp_mv.to_csv(outdir / f"{label}_xgboost_multivariate_feature_importance.csv", index=False)
                except Exception as e:
                    results.append({"model": "xgboost_multivariate", "model_type": "multivariate", "error": str(e)})
                    
        except Exception as e:
            results.append({"model": "multivariate_models", "model_type": "multivariate", "error": str(e)})

    # Save results
    results_df = pd.DataFrame(results)
    sort_cols = [c for c in ["rmse", "mae", "smape"] if c in results_df.columns]
    if sort_cols:
        results_df = results_df.sort_values(sort_cols[0], na_position="last")
    results_df.to_csv(outdir / f"{label}_model_comparison.csv", index=False)

    if forecasts:
        all_fc = pd.concat(forecasts, ignore_index=True)
        all_fc.to_csv(outdir / f"{label}_test_forecasts.csv", index=False)

    split_info = pd.DataFrame([{
        "series_label": label,
        "train_points_raw": len(raw_train),
        "test_points_raw": len(raw_test),
        "train_start": raw_train[date_col].min(),
        "train_end": raw_train[date_col].max(),
        "test_start": raw_test[date_col].min(),
        "test_end": raw_test[date_col].max(),
        "frequency": freq,
        "multivariate_features_available": df_with_features is not None,
    }])
    split_info.to_csv(outdir / f"{label}_split_info.csv", index=False)

    return results_df


def write_readme(outdir, notes):
    text = f"""
Time-series conversion-rate forecasting outputs
===============================================

Definitions
-----------
1) operational_daily_conversion_rate:
   paid conversions observed on a calendar day / workspaces created on that same calendar day

2) operational_monthly_conversion_rate:
   paid conversions observed in a calendar month / workspaces created in that same calendar month

3) cohort90_daily_conversion_rate:
   among workspaces created on a day, the fraction converting within 90 days
   (only mature cohorts are included)

4) cohort90_monthly_conversion_rate:
   among workspaces created in a month, the fraction converting within 90 days
   (only mature cohorts are included)

Interpretation
--------------
- Operational rates are easy to monitor, but numerator and denominator come from different cohorts.
- Cohort rates are better aligned to funnel performance, but only mature cohorts can be used.

Models implemented
------------------
UNIVARIATE models (lag features only):
- SARIMAX via statsmodels
- LightGBM with lag / rolling features
- XGBoost with lag / rolling features
- ElasticNet lag baseline

MULTIVARIATE models (lag + exogenous features):
- LightGBM with lag + aggregated workspace features
- XGBoost with lag + aggregated workspace features
- ElasticNet with lag + aggregated workspace features

Exogenous Features (aggregated per time period):
- Categorical proportions: pct_Micro, pct_SMB, pct_organic_search, etc.
- Numeric means: avg_invites_in_first_7d, avg_joins_in_first_7d, etc.
- Onboarding feature rates: pct_automations, pct_kanban_board, etc.

Evaluation
----------
Models are evaluated on the newest 20% of time points using:
- MAE
- RMSE
- sMAPE
- safe MAPE

Notes from this run
-------------------
{notes}
"""
    (outdir / "README.txt").write_text(text.strip())


def main():
    args = parse_args()
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    df = load_prepare(args.csv)
    print(f"Loaded {len(df)} workspaces")
    print(f"Features parsed: {len([c for c in df.columns if c.startswith('feat_')])} onboarding features")

    # Build series (now returns 4 values including aggregated features)
    daily_oper, monthly_oper, daily_with_features, monthly_with_features = make_operational_series(df)
    daily_cohort, monthly_cohort, mature_cutoff = make_cohort_rate_series(df, horizon_days=args.horizon_cohort_days)

    # Save raw series
    daily_oper.to_csv(outdir / "daily_operational_conversion_rate.csv", index=False)
    monthly_oper.to_csv(outdir / "monthly_operational_conversion_rate.csv", index=False)
    daily_cohort.to_csv(outdir / f"daily_cohort{args.horizon_cohort_days}_conversion_rate.csv", index=False)
    monthly_cohort.to_csv(outdir / f"monthly_cohort{args.horizon_cohort_days}_conversion_rate.csv", index=False)
    
    # Save aggregated feature data
    daily_with_features.to_csv(outdir / "daily_operational_with_features.csv", index=False)
    monthly_with_features.to_csv(outdir / "monthly_operational_with_features.csv", index=False)
    
    # Count features
    n_exog_features = len([c for c in daily_with_features.columns if c.startswith(('avg_', 'pct_'))])
    print(f"Aggregated {n_exog_features} exogenous features per time period")

    summary = pd.DataFrame([
        {
            "daily_operational_points": len(daily_oper),
            "monthly_operational_points": len(monthly_oper),
            f"daily_cohort{args.horizon_cohort_days}_points": len(daily_cohort),
            f"monthly_cohort{args.horizon_cohort_days}_points": len(monthly_cohort),
            "n_exogenous_features": n_exog_features,
            "created_min": df["WORKSPACE_CREATED_AT"].min(),
            "created_max": df["WORKSPACE_CREATED_AT"].max(),
            "paid_conversion_min": df["WORKSPACE_PAID_CONVERSION_AT"].min(),
            "paid_conversion_max": df["WORKSPACE_PAID_CONVERSION_AT"].max(),
            f"mature_cutoff_for_cohort_{args.horizon_cohort_days}d": mature_cutoff,
        }
    ])
    summary.to_csv(outdir / "series_summary.csv", index=False)

    notes = []

    # =====================
    # DAILY OPERATIONAL FORECASTING (univariate + multivariate)
    # =====================
    notes.append("Daily operational series can be noisy because daily conversions are sparse.")
    print("\n=== Daily Operational Rate Forecasting ===")
    run_forecasting_suite(
        daily_oper[["date", "operational_conversion_rate"]].copy(),
        date_col="date",
        target_col="operational_conversion_rate",
        freq="D",
        outdir=outdir,
        label="daily_operational_rate",
        df_with_features=daily_with_features,  # Pass aggregated features for multivariate models
    )

    # =====================
    # MONTHLY OPERATIONAL FORECASTING (univariate + multivariate)
    # =====================
    notes.append("Monthly operational series is smoother but short; deep models are not appropriate with so few points.")
    print("\n=== Monthly Operational Rate Forecasting ===")
    run_forecasting_suite(
        monthly_oper[["month", "operational_conversion_rate"]].copy(),
        date_col="month",
        target_col="operational_conversion_rate",
        freq="MS",
        outdir=outdir,
        label="monthly_operational_rate",
        df_with_features=monthly_with_features,  # Pass aggregated features for multivariate models
    )

    # =====================
    # DAILY COHORT FORECASTING (univariate only for now)
    # =====================
    if len(daily_cohort) >= 40:
        notes.append(f"Daily cohort-{args.horizon_cohort_days} series is usually more faithful to funnel performance than the operational rate.")
        print(f"\n=== Daily Cohort-{args.horizon_cohort_days} Rate Forecasting ===")
        run_forecasting_suite(
            daily_cohort[["date", "cohort_conversion_rate"]].copy(),
            date_col="date",
            target_col="cohort_conversion_rate",
            freq="D",
            outdir=outdir,
            label=f"daily_cohort{args.horizon_cohort_days}_rate",
        )
    else:
        notes.append(f"Daily cohort-{args.horizon_cohort_days} series was too short for robust daily forecasting.")

    # =====================
    # MONTHLY COHORT FORECASTING (univariate only for now)
    # =====================
    if len(monthly_cohort) >= 12:
        print(f"\n=== Monthly Cohort-{args.horizon_cohort_days} Rate Forecasting ===")
        run_forecasting_suite(
            monthly_cohort[["month", "cohort_conversion_rate"]].copy(),
            date_col="month",
            target_col="cohort_conversion_rate",
            freq="MS",
            outdir=outdir,
            label=f"monthly_cohort{args.horizon_cohort_days}_rate",
        )
    else:
        notes.append(f"Monthly cohort-{args.horizon_cohort_days} series is very short; monthly forecasting should be interpreted cautiously.")

    # Advanced-model note from current literature/docs
    model_note = pd.DataFrame([
        {
            "advanced_model": "SARIMAX",
            "use_case": "strong statistical baseline for seasonal univariate forecasting",
            "source_note": "statsmodels documents SARIMAX as seasonal ARIMA with optional exogenous regressors"
        },
        {
            "advanced_model": "Lagged LightGBM / XGBoost (Univariate)",
            "use_case": "strong tabular time-series baseline using lag and rolling features only",
            "source_note": "widely used practical approach for forecasting on structured business series"
        },
        {
            "advanced_model": "Lagged LightGBM / XGBoost (Multivariate)",
            "use_case": "combines lag features with aggregated exogenous variables (categorical proportions, numeric means)",
            "source_note": "leverages workspace-level features aggregated to time period for improved forecasts"
        },
        {
            "advanced_model": "NHITS / TFT / Informer / TimeGPT",
            "use_case": "modern neural / foundation forecasting approaches, better suited to larger or multiseries settings",
            "source_note": "Nixtla documents NeuralForecast models including NHITS, TFT, Informer and TimeGPT ecosystem tools"
        },
    ])
    model_note.to_csv(outdir / "advanced_model_notes.csv", index=False)

    write_readme(outdir, " ".join(notes))
    print(f"\nDone. Results written to: {outdir.resolve()}")


if __name__ == "__main__":
    main()
