
"""
workspace_predictive_modeling.py

End-to-end predictive modeling script for the workspace conversion case.

Answers:
1) Who is likely to convert?
2) What plan will they convert to?
3) How will they convert? (journey + discrete-time hazard)
4) Where are the opportunities? (focus on acquisition source and onboarding features)
5) How can predictive analytics help continuously optimize conversions?

Key design choices
------------------
- Time-based 80/20 split using WORKSPACE_CREATED_AT (older 80% train, newer 20% test)
- Separate models for:
    A. Conversion propensity
    B. Plan choice among converters
    C. Journey / timing of conversion
- Avoids leakage by separating signup-time and day-7 features
- Primary model family: LightGBM
- Challenger model family: XGBoost
- Writes interpretable CSVs + a markdown executive summary
"""

import argparse
import ast
import json
import os
import warnings
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    top_k_accuracy_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, MultiLabelBinarizer, OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression

warnings.filterwarnings("ignore")

try:
    from lightgbm import LGBMClassifier
    HAS_LGBM = True
except Exception:
    HAS_LGBM = False

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except Exception:
    HAS_XGB = False


"""
try:
    from tabpfn import TabPFNClassifier
    HAS_TABPFN = True
except Exception:
    HAS_TABPFN = False
"""


DATE_COLS = [
    "WORKSPACE_CREATED_AT",
    "WORKSPACE_PAID_CONVERSION_AT",
    "WORKSPACE_FIRST_USER_INVITE_AT",
    "WORKSPACE_FIRST_USER_JOIN_AT",
]

SIGNUP_FEATURES = [
    "SEGMENT",
    "WORKSPACE_SALES_REGION",
    "WORKSPACE_ACQUISITION_SOURCE",
    "WORKSPACE_DOMAIN_TYPE",
    "WORKSPACE_ONBOARDING_USE_CASE",
    "WORKSPACE_ONBOARDING_SOLUTIONS",
    "created_month",
    "created_quarter",
    "created_dow",
]

DAY7_NUMERIC_FEATURES = [
    "INVITES_IN_FIRST_7D",
    "JOINS_IN_FIRST_7D",
    "days_to_first_invite",
    "days_to_first_join",
    "invite_to_join_lag",
    "join_rate_7d",
    "n_selected_features",
    "invited_in_7d",
    "joined_in_7d",
]

MISSINGNESS_FLAGS = [
    "WORKSPACE_FIRST_USER_INVITE_AT_missing",
    "WORKSPACE_FIRST_USER_JOIN_AT_missing",
    "INVITES_IN_FIRST_7D_missing",
    "JOINS_IN_FIRST_7D_missing",
]

# Rational features: curated subset avoiding collinear/redundant variables
RATIONAL_FEATURES = [
    "SEGMENT",
    "WORKSPACE_SALES_REGION",
    "WORKSPACE_ACQUISITION_SOURCE",
    "WORKSPACE_ONBOARDING_USE_CASE",
    "WORKSPACE_ONBOARDING_SOLUTIONS",
    "INVITES_IN_FIRST_7D",
    "JOINS_IN_FIRST_7D",
    "n_selected_features",
]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", required=True, type=str, help="Path to source CSV")
    p.add_argument("--outdir", default="predictive_results", type=str, help="Output directory")
    p.add_argument("--horizon_days", default=90, type=int, help="Horizon for discrete-time hazard model")
    return p.parse_args()


def safe_json_list(x):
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
            s = str(x).strip()
            if s.startswith("[") and s.endswith("]"):
                s = s[1:-1]
            return [p.strip().strip('"').strip("'") for p in s.split(",") if p.strip()]


def load_prepare(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)

    for c in DATE_COLS:
        if c in df.columns:
            df[c] = pd.to_datetime(df[c], errors="coerce")

    if "WORKSPACE_ID" in df.columns:
        df = (
            df.sort_values("WORKSPACE_CREATED_AT")
              .drop_duplicates("WORKSPACE_ID", keep="last")
              .reset_index(drop=True)
        )

    # Targets
    df["converted"] = df["WORKSPACE_PAID_CONVERSION_AT"].notna().astype(int)
    df["days_to_convert"] = (
        df["WORKSPACE_PAID_CONVERSION_AT"] - df["WORKSPACE_CREATED_AT"]
    ).dt.days

    # Timing / behavior features
    df["days_to_first_invite"] = (
        df["WORKSPACE_FIRST_USER_INVITE_AT"] - df["WORKSPACE_CREATED_AT"]
    ).dt.days
    df["days_to_first_join"] = (
        df["WORKSPACE_FIRST_USER_JOIN_AT"] - df["WORKSPACE_CREATED_AT"]
    ).dt.days
    df["invite_to_join_lag"] = (
        df["WORKSPACE_FIRST_USER_JOIN_AT"] - df["WORKSPACE_FIRST_USER_INVITE_AT"]
    ).dt.days

    df["invited_in_7d"] = (df["INVITES_IN_FIRST_7D"].fillna(0) > 0).astype(int)
    df["joined_in_7d"] = (df["JOINS_IN_FIRST_7D"].fillna(0) > 0).astype(int)
    df["join_rate_7d"] = (
        df["JOINS_IN_FIRST_7D"].fillna(0) / np.maximum(df["INVITES_IN_FIRST_7D"].fillna(0), 1)
    )

    # Calendar features
    df["created_month"] = df["WORKSPACE_CREATED_AT"].dt.month
    df["created_quarter"] = df["WORKSPACE_CREATED_AT"].dt.quarter
    df["created_dow"] = df["WORKSPACE_CREATED_AT"].dt.dayofweek

    # Missingness flags
    for c in [
        "WORKSPACE_FIRST_USER_INVITE_AT",
        "WORKSPACE_FIRST_USER_JOIN_AT",
        "INVITES_IN_FIRST_7D",
        "JOINS_IN_FIRST_7D",
    ]:
        df[f"{c}_missing"] = df[c].isna().astype(int)

    # Normalize typo if present
    if "WORKSPACE_ONBOARDING_SOLUTIONS" in df.columns:
        df["WORKSPACE_ONBOARDING_SOLUTIONS"] = df["WORKSPACE_ONBOARDING_SOLUTIONS"].replace({
            "pmo project management": "pmo - project management"
        })

    # Multiselect onboarding features
    feature_lists = df["WORKSPACE_ONBOARDING_FEATURES"].apply(safe_json_list)
    mlb = MultiLabelBinarizer()
    feat_bin = pd.DataFrame(
        mlb.fit_transform(feature_lists),
        columns=[f"feat__{c}" for c in mlb.classes_],
        index=df.index
    )
    df = pd.concat([df, feat_bin], axis=1)
    df["n_selected_features"] = feature_lists.apply(len)

    return df


def time_based_split(df: pd.DataFrame, split_frac: float = 0.8) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Timestamp]:
    d = df.sort_values("WORKSPACE_CREATED_AT").reset_index(drop=True).copy()
    split_idx = int(np.floor(len(d) * split_frac))
    split_idx = max(1, min(split_idx, len(d) - 1))
    split_date = d.loc[split_idx, "WORKSPACE_CREATED_AT"]
    train = d.iloc[:split_idx].copy()
    test = d.iloc[split_idx:].copy()
    return train, test, split_date


def feature_sets(df: pd.DataFrame):
    feat_cols = [c for c in df.columns if c.startswith("feat__")]
    signup = [c for c in SIGNUP_FEATURES if c in df.columns and df[c].nunique(dropna=False) > 1] + feat_cols
    #print(f"Signup features: {signup}")
    day7 = signup + [c for c in DAY7_NUMERIC_FEATURES if c in df.columns] + [c for c in MISSINGNESS_FLAGS if c in df.columns]
    #print(f"Day7 features: {day7}")
    return signup, day7, feat_cols


def build_preprocessor(X: pd.DataFrame) -> Tuple[ColumnTransformer, List[str], List[str]]:
    cat_cols = [c for c in X.columns if X[c].dtype == "object"]
    num_cols = [c for c in X.columns if c not in cat_cols]

    pre = ColumnTransformer(
        transformers=[
            ("num", Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler())
            ]), num_cols),
            ("cat", Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("ohe", OneHotEncoder(handle_unknown="ignore"))
            ]), cat_cols),
        ],
        remainder="drop"
    )
    return pre, num_cols, cat_cols


def make_binary_models(pos_weight: float):
    models = {}
    if HAS_LGBM:
        models["lightgbm"] = LGBMClassifier(
            objective="binary",
            n_estimators=250,
            learning_rate=0.05,
            num_leaves=31,
            min_child_samples=20,
            subsample=0.9,
            colsample_bytree=0.9,
            reg_alpha=0.1,
            reg_lambda=0.5,
            class_weight={0: 1.0, 1: float(pos_weight)},
            random_state=42,
            verbose=-1,
        )
    if HAS_XGB:
        models["xgboost"] = XGBClassifier(
            objective="binary:logistic",
            eval_metric="logloss",
            n_estimators=250,
            learning_rate=0.05,
            max_depth=5,
            min_child_weight=3,
            subsample=0.9,
            colsample_bytree=0.9,
            reg_alpha=0.1,
            reg_lambda=1.0,
            scale_pos_weight=float(pos_weight),
            random_state=42,
        )
    models["logistic_baseline"] = LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        solver="lbfgs",
    )
    # if HAS_TABPFN:
    #     models["tabpfn"] = TabPFNClassifier(device="cpu")
    return models


def make_multiclass_models(class_weight_dict=None):
    models = {}
    if HAS_LGBM:
        models["lightgbm_multiclass"] = LGBMClassifier(
            objective="multiclass",
            n_estimators=250,
            learning_rate=0.05,
            num_leaves=15,
            min_child_samples=10,
            subsample=0.9,
            colsample_bytree=0.9,
            reg_alpha=0.1,
            reg_lambda=0.5,
            class_weight=class_weight_dict,
            random_state=42,
            verbose=-1,
        )
    if HAS_XGB:
        models["xgboost_multiclass"] = XGBClassifier(
            objective="multi:softprob",
            eval_metric="mlogloss",
            n_estimators=250,
            learning_rate=0.05,
            max_depth=4,
            min_child_weight=2,
            subsample=0.9,
            colsample_bytree=0.9,
            reg_alpha=0.1,
            reg_lambda=1.0,
            random_state=42,
        )
    models["multinomial_logistic"] = LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        solver="lbfgs",
    )
    return models


def fit_evaluate_binary(train_df, test_df, features, outdir: Path, prefix: str):
    X_train = train_df[features].copy()
    X_test = test_df[features].copy()
    y_train = train_df["converted"].astype(int).copy()
    y_test = test_df["converted"].astype(int).copy()

    pre, _, _ = build_preprocessor(X_train)

    neg = max((y_train == 0).sum(), 1)
    pos = max((y_train == 1).sum(), 1)
    pos_weight = neg / pos

    models = make_binary_models(pos_weight=pos_weight)
    rows = []
    fitted = {}

    for name, mdl in models.items():
        pipe = Pipeline([
            ("pre", clone(pre)),
            ("model", mdl)
        ])
        pipe.fit(X_train, y_train)
        proba = pipe.predict_proba(X_test)[:, 1]
        pred = (proba >= 0.5).astype(int)

        rows.append({
            "model": name,
            "test_roc_auc": roc_auc_score(y_test, proba) if y_test.nunique() > 1 else np.nan,
            "test_pr_auc": average_precision_score(y_test, proba) if y_test.nunique() > 1 else np.nan,
            "test_precision@0.5": precision_score(y_test, pred, zero_division=0),
            "test_recall@0.5": recall_score(y_test, pred, zero_division=0),
            "test_f1@0.5": f1_score(y_test, pred, zero_division=0),
            "n_test": len(y_test),
            "n_test_pos": int(y_test.sum()),
        })
        fitted[name] = (pipe, proba)

    comp = pd.DataFrame(rows).sort_values(["test_pr_auc", "test_roc_auc"], ascending=False)
    comp.to_csv(outdir / f"{prefix}_binary_model_comparison.csv", index=False)

    best_name = comp.iloc[0]["model"]
    best_pipe, best_proba = fitted[best_name]

    scored = test_df[["WORKSPACE_ID", "WORKSPACE_CREATED_AT", "converted"]].copy()
    scored["predicted_conversion_probability"] = best_proba
    scored["predicted_conversion_decile"] = pd.qcut(
        scored["predicted_conversion_probability"].rank(method="first"),
        10,
        labels=False,
        duplicates="drop"
    ) + 1
    scored = scored.sort_values("predicted_conversion_probability", ascending=False)
    scored.to_csv(outdir / f"{prefix}_conversion_scored_test.csv", index=False)

    # top-decile lift
    top_n = max(1, int(np.ceil(len(scored) * 0.10)))
    top_decile_rate = scored.head(top_n)["converted"].mean()
    overall_rate = scored["converted"].mean()
    lift_df = pd.DataFrame([{
        "model": best_name,
        "top_decile_rate": top_decile_rate,
        "overall_rate": overall_rate,
        "top_decile_lift": top_decile_rate / overall_rate if overall_rate > 0 else np.nan,
    }])
    lift_df.to_csv(outdir / f"{prefix}_top_decile_lift.csv", index=False)

    return best_pipe, comp, scored


def model_importance(pipe: Pipeline, X_train: pd.DataFrame, X_test: pd.DataFrame, y_test: pd.Series, out_path: Path):
    feature_names = pipe.named_steps["pre"].get_feature_names_out()

    try:
        mdl = pipe.named_steps["model"]
        if hasattr(mdl, "feature_importances_"):
            imp = pd.DataFrame({
                "feature": feature_names,
                "importance": mdl.feature_importances_,
            }).sort_values("importance", ascending=False)
        elif hasattr(mdl, "coef_"):
            coef = np.ravel(mdl.coef_)
            imp = pd.DataFrame({
                "feature": feature_names,
                "importance": np.abs(coef[:len(feature_names)]),
            }).sort_values("importance", ascending=False)
        else:
            raise ValueError("No direct feature importance available")
    except Exception:
        r = permutation_importance(pipe, X_test, y_test, n_repeats=10, random_state=42, scoring="average_precision")
        imp = pd.DataFrame({
            "feature": feature_names,
            "importance": r.importances_mean,
        }).sort_values("importance", ascending=False)

    imp.to_csv(out_path, index=False)
    return imp


def aggregate_feature_groups(imp_df: pd.DataFrame, out_path: Path):
    def group_name(f: str):
        if f.startswith("num__"):
            f2 = f.replace("num__", "")
            if f2 in {"INVITES_IN_FIRST_7D", "JOINS_IN_FIRST_7D", "days_to_first_invite", "days_to_first_join", "invite_to_join_lag", "join_rate_7d", "invited_in_7d", "joined_in_7d"}:
                return "early_engagement"
            if f2 == "n_selected_features":
                return "onboarding_feature_count"
            if f2.endswith("_missing"):
                return "missingness_flags"
            if f2 in {"created_month", "created_quarter", "created_dow"}:
                return "calendar"
            return "numeric_other"
        if f.startswith("cat__"):
            f2 = f.replace("cat__", "")
            if f2.startswith("SEGMENT"):
                return "segment"
            if f2.startswith("WORKSPACE_SALES_REGION"):
                return "region"
            if f2.startswith("WORKSPACE_ACQUISITION_SOURCE"):
                return "acquisition_source"
            if f2.startswith("WORKSPACE_ONBOARDING_USE_CASE"):
                return "onboarding_use_case"
            if f2.startswith("WORKSPACE_ONBOARDING_SOLUTIONS"):
                return "onboarding_solution"
            if f2.startswith("WORKSPACE_DOMAIN_TYPE"):
                return "domain_type"
            return "categorical_other"
        return "other"

    g = imp_df.copy()
    g["feature_group"] = g["feature"].apply(group_name)
    out = g.groupby("feature_group", as_index=False)["importance"].sum().sort_values("importance", ascending=False)
    out.to_csv(out_path, index=False)
    return out


def fit_evaluate_plan_model(train_df, test_df, features, outdir: Path):
    train_conv = train_df[train_df["converted"] == 1].copy()
    test_conv = test_df[test_df["converted"] == 1].copy()

    # Filter out rows with missing plan
    train_conv = train_conv[train_conv["WORKSPACE_PLAN_AT_CONVERSION"].notna()].copy()
    test_conv = test_conv[test_conv["WORKSPACE_PLAN_AT_CONVERSION"].notna()].copy()

    if len(train_conv) < 20 or train_conv["WORKSPACE_PLAN_AT_CONVERSION"].nunique(dropna=True) < 2:
        pd.DataFrame([{"note": "Not enough converted data in train for robust plan modeling."}]).to_csv(
            outdir / "plan_model_comparison.csv", index=False
        )
        return None, None, pd.DataFrame(), pd.DataFrame()

    if len(test_conv) < 5:
        pd.DataFrame([{"note": "Not enough converted data with valid plan in test set."}]).to_csv(
            outdir / "plan_model_comparison.csv", index=False
        )
        return None, None, pd.DataFrame(), pd.DataFrame()

    X_train = train_conv[features].copy()
    X_test = test_conv[features].copy()
    y_train_str = train_conv["WORKSPACE_PLAN_AT_CONVERSION"].astype(str)
    y_test_str = test_conv["WORKSPACE_PLAN_AT_CONVERSION"].astype(str)

    # Encode labels for XGBoost compatibility (requires integer labels)
    label_encoder = LabelEncoder()
    y_train_encoded = label_encoder.fit_transform(y_train_str)
    y_test_encoded = label_encoder.transform(y_test_str)
    class_names = label_encoder.classes_

    pre, _, _ = build_preprocessor(X_train)

    class_counts = pd.Series(y_train_encoded).value_counts()
    class_weight = {cls: float(class_counts.max() / cnt) for cls, cnt in class_counts.items()}

    models = make_multiclass_models(class_weight_dict=class_weight)
    rows = []
    fitted = {}

    for name, mdl in models.items():
        pipe = Pipeline([
            ("pre", clone(pre)),
            ("model", mdl)
        ])
        pipe.fit(X_train, y_train_encoded)
        proba = pipe.predict_proba(X_test)
        pred_encoded = pipe.predict(X_test)
        pred = label_encoder.inverse_transform(pred_encoded)

        ll = log_loss(y_test_encoded, proba, labels=pipe.classes_)
        macro_f1 = f1_score(y_test_str, pred, average="macro")
        weighted_f1 = f1_score(y_test_str, pred, average="weighted")

        top2 = np.nan
        try:
            if len(pipe.classes_) > 2:
                top2 = top_k_accuracy_score(y_test_encoded, proba, k=min(2, len(pipe.classes_)), labels=pipe.classes_)
        except Exception:
            pass

        rows.append({
            "model": name,
            "test_log_loss": ll,
            "test_macro_f1": macro_f1,
            "test_weighted_f1": weighted_f1,
            "test_top2_accuracy": top2,
            "n_test_converted": len(y_test_str),
        })
        fitted[name] = (pipe, proba, pred, label_encoder)

    comp = pd.DataFrame(rows).sort_values(["test_macro_f1", "test_weighted_f1"], ascending=False)
    comp.to_csv(outdir / "plan_model_comparison.csv", index=False)

    best_name = comp.iloc[0]["model"]
    best_pipe, best_proba, best_pred, best_le = fitted[best_name]

    scored = test_conv[["WORKSPACE_ID", "WORKSPACE_CREATED_AT", "WORKSPACE_PLAN_AT_CONVERSION"]].copy()
    scored["predicted_plan"] = best_pred
    for i, cls in enumerate(class_names):
        scored[f"prob__{cls}"] = best_proba[:, i]
    scored.to_csv(outdir / "plan_scored_test.csv", index=False)

    cm = pd.DataFrame(
        confusion_matrix(y_test_str, best_pred, labels=class_names),
        index=[f"actual__{c}" for c in class_names],
        columns=[f"pred__{c}" for c in class_names],
    )
    cm.to_csv(outdir / "plan_confusion_matrix.csv")

    return best_name, best_pipe, comp, scored


def build_journey_sequence(row):
    seq = ["created"]
    if pd.notna(row.get("WORKSPACE_FIRST_USER_INVITE_AT")) or row.get("INVITES_IN_FIRST_7D", 0) > 0:
        seq.append("invited")
    if pd.notna(row.get("WORKSPACE_FIRST_USER_JOIN_AT")) or row.get("JOINS_IN_FIRST_7D", 0) > 0:
        seq.append("joined")
    if row.get("converted", 0) == 1:
        seq.append("converted")
    return seq


def journey_stats(train_df, test_df, outdir: Path):
    for name, d in [("train", train_df.copy()), ("test", test_df.copy())]:
        d["journey_sequence"] = d.apply(build_journey_sequence, axis=1)
        d["journey_path"] = d["journey_sequence"].apply(lambda x: " > ".join(x))

        path_counts = d["journey_path"].value_counts().rename_axis("journey_path").reset_index(name="count")
        path_counts["share"] = path_counts["count"] / len(d)
        path_counts.to_csv(outdir / f"journey_path_counts_{name}.csv", index=False)

        transitions = []
        for seq in d["journey_sequence"]:
            for i in range(len(seq) - 1):
                transitions.append((seq[i], seq[i + 1]))

        if transitions:
            tdf = pd.DataFrame(transitions, columns=["from_state", "to_state"])
            tm = pd.crosstab(tdf["from_state"], tdf["to_state"], normalize="index")
            tm.to_csv(outdir / f"journey_transition_matrix_{name}.csv")
        else:
            pd.DataFrame().to_csv(outdir / f"journey_transition_matrix_{name}.csv")


def fit_funnel_transition_models(train_df, test_df, signup_features, day7_features, outdir: Path):
    """
    Multi-state funnel model: predicts probability of each transition.
    
    For each workspace, outputs:
    - p_invite: P(will invite | created) - uses signup features only
    - p_join: P(will join | invited) - uses signup + invite timing
    - p_convert: P(will convert | joined) - uses signup + day7 features
    
    This helps answer: "At what stage are we losing users?"
    """
    results = []
    model_metrics = []
    
    # --- Stage 1: P(invite | created) ---
    # All workspaces are eligible; target = did they invite?
    train_s1 = train_df.copy()
    test_s1 = test_df.copy()
    train_s1["target_invited"] = (
        train_s1["INVITES_IN_FIRST_7D"].fillna(0) > 0
    ).astype(int) | train_s1["WORKSPACE_FIRST_USER_INVITE_AT"].notna().astype(int)
    test_s1["target_invited"] = (
        test_s1["INVITES_IN_FIRST_7D"].fillna(0) > 0
    ).astype(int) | test_s1["WORKSPACE_FIRST_USER_INVITE_AT"].notna().astype(int)
    
    # Use only signup features (no leakage from day7 behavioral features)
    s1_features = [f for f in signup_features if f in train_df.columns and not f.startswith("feat__")]
    
    X_train_s1 = train_s1[s1_features].copy()
    X_test_s1 = test_s1[s1_features].copy()
    y_train_s1 = train_s1["target_invited"]
    y_test_s1 = test_s1["target_invited"]
    
    pre_s1, _, _ = build_preprocessor(X_train_s1)
    neg_s1 = max((y_train_s1 == 0).sum(), 1)
    pos_s1 = max((y_train_s1 == 1).sum(), 1)
    
    if HAS_LGBM:
        model_s1 = LGBMClassifier(
            objective="binary", n_estimators=150, learning_rate=0.05,
            num_leaves=15, class_weight={0: 1.0, 1: neg_s1/pos_s1},
            random_state=42, verbose=-1
        )
    else:
        model_s1 = LogisticRegression(max_iter=1000, class_weight="balanced")
    
    pipe_s1 = Pipeline([("pre", pre_s1), ("model", model_s1)])
    pipe_s1.fit(X_train_s1, y_train_s1)
    p_invite_test = pipe_s1.predict_proba(X_test_s1)[:, 1]
    
    if y_test_s1.nunique() > 1:
        model_metrics.append({
            "stage": "created_to_invited",
            "train_base_rate": y_train_s1.mean(),
            "test_base_rate": y_test_s1.mean(),
            "test_roc_auc": roc_auc_score(y_test_s1, p_invite_test),
            "test_pr_auc": average_precision_score(y_test_s1, p_invite_test),
            "n_train": len(y_train_s1),
            "n_test": len(y_test_s1),
        })
    
    # --- Stage 2: P(join | invited) ---
    # Only workspaces that invited are eligible
    train_s2 = train_df[
        (train_df["INVITES_IN_FIRST_7D"].fillna(0) > 0) | 
        train_df["WORKSPACE_FIRST_USER_INVITE_AT"].notna()
    ].copy()
    test_s2 = test_df[
        (test_df["INVITES_IN_FIRST_7D"].fillna(0) > 0) | 
        test_df["WORKSPACE_FIRST_USER_INVITE_AT"].notna()
    ].copy()
    
    train_s2["target_joined"] = (
        train_s2["JOINS_IN_FIRST_7D"].fillna(0) > 0
    ).astype(int) | train_s2["WORKSPACE_FIRST_USER_JOIN_AT"].notna().astype(int)
    test_s2["target_joined"] = (
        test_s2["JOINS_IN_FIRST_7D"].fillna(0) > 0
    ).astype(int) | test_s2["WORKSPACE_FIRST_USER_JOIN_AT"].notna().astype(int)
    
    # Use signup + invite-related features (but not join features to avoid leakage)
    s2_features = s1_features + ["INVITES_IN_FIRST_7D", "days_to_first_invite"]
    s2_features = [f for f in s2_features if f in train_s2.columns]
    
    if len(train_s2) >= 50 and len(test_s2) >= 10:
        X_train_s2 = train_s2[s2_features].copy()
        X_test_s2 = test_s2[s2_features].copy()
        y_train_s2 = train_s2["target_joined"]
        y_test_s2 = test_s2["target_joined"]
        
        pre_s2, _, _ = build_preprocessor(X_train_s2)
        neg_s2 = max((y_train_s2 == 0).sum(), 1)
        pos_s2 = max((y_train_s2 == 1).sum(), 1)
        
        if HAS_LGBM:
            model_s2 = LGBMClassifier(
                objective="binary", n_estimators=150, learning_rate=0.05,
                num_leaves=15, class_weight={0: 1.0, 1: neg_s2/pos_s2},
                random_state=42, verbose=-1
            )
        else:
            model_s2 = LogisticRegression(max_iter=1000, class_weight="balanced")
        
        pipe_s2 = Pipeline([("pre", pre_s2), ("model", model_s2)])
        pipe_s2.fit(X_train_s2, y_train_s2)
        p_join_s2 = pipe_s2.predict_proba(X_test_s2)[:, 1]
        
        if y_test_s2.nunique() > 1:
            model_metrics.append({
                "stage": "invited_to_joined",
                "train_base_rate": y_train_s2.mean(),
                "test_base_rate": y_test_s2.mean(),
                "test_roc_auc": roc_auc_score(y_test_s2, p_join_s2),
                "test_pr_auc": average_precision_score(y_test_s2, p_join_s2),
                "n_train": len(y_train_s2),
                "n_test": len(y_test_s2),
            })
    else:
        pipe_s2 = None
        p_join_s2 = None
    
    # --- Stage 3: P(convert | joined) ---
    # Only workspaces that had joins are eligible
    train_s3 = train_df[
        (train_df["JOINS_IN_FIRST_7D"].fillna(0) > 0) | 
        train_df["WORKSPACE_FIRST_USER_JOIN_AT"].notna()
    ].copy()
    test_s3 = test_df[
        (test_df["JOINS_IN_FIRST_7D"].fillna(0) > 0) | 
        test_df["WORKSPACE_FIRST_USER_JOIN_AT"].notna()
    ].copy()
    
    train_s3["target_converted"] = train_s3["converted"]
    test_s3["target_converted"] = test_s3["converted"]
    
    # Use full day7 features for conversion prediction
    s3_features = [f for f in day7_features if f in train_s3.columns]
    
    if len(train_s3) >= 50 and len(test_s3) >= 10:
        X_train_s3 = train_s3[s3_features].copy()
        X_test_s3 = test_s3[s3_features].copy()
        y_train_s3 = train_s3["target_converted"]
        y_test_s3 = test_s3["target_converted"]
        
        pre_s3, _, _ = build_preprocessor(X_train_s3)
        neg_s3 = max((y_train_s3 == 0).sum(), 1)
        pos_s3 = max((y_train_s3 == 1).sum(), 1)
        
        if HAS_LGBM:
            model_s3 = LGBMClassifier(
                objective="binary", n_estimators=150, learning_rate=0.05,
                num_leaves=15, class_weight={0: 1.0, 1: neg_s3/pos_s3},
                random_state=42, verbose=-1
            )
        else:
            model_s3 = LogisticRegression(max_iter=1000, class_weight="balanced")
        
        pipe_s3 = Pipeline([("pre", pre_s3), ("model", model_s3)])
        pipe_s3.fit(X_train_s3, y_train_s3)
        p_convert_s3 = pipe_s3.predict_proba(X_test_s3)[:, 1]
        
        if y_test_s3.nunique() > 1:
            model_metrics.append({
                "stage": "joined_to_converted",
                "train_base_rate": y_train_s3.mean(),
                "test_base_rate": y_test_s3.mean(),
                "test_roc_auc": roc_auc_score(y_test_s3, p_convert_s3),
                "test_pr_auc": average_precision_score(y_test_s3, p_convert_s3),
                "n_train": len(y_train_s3),
                "n_test": len(y_test_s3),
            })
    else:
        pipe_s3 = None
        p_convert_s3 = None
    
    # --- Score ALL test workspaces with each stage probability ---
    scored = test_df[["WORKSPACE_ID", "WORKSPACE_CREATED_AT", "converted"]].copy()
    
    # P(invite | created) for all
    scored["p_invite"] = pipe_s1.predict_proba(test_df[s1_features])[:, 1]
    
    # P(join | invited) - only meaningful if invited, else set to NaN or use model on features
    if pipe_s2 is not None:
        # For workspaces that invited, get actual prediction
        invited_mask = (test_df["INVITES_IN_FIRST_7D"].fillna(0) > 0) | test_df["WORKSPACE_FIRST_USER_INVITE_AT"].notna()
        scored["p_join_given_invited"] = np.nan
        if invited_mask.sum() > 0:
            scored.loc[invited_mask.values, "p_join_given_invited"] = pipe_s2.predict_proba(
                test_df.loc[invited_mask, s2_features]
            )[:, 1]
    else:
        scored["p_join_given_invited"] = np.nan
    
    # P(convert | joined) - only meaningful if joined
    if pipe_s3 is not None:
        joined_mask = (test_df["JOINS_IN_FIRST_7D"].fillna(0) > 0) | test_df["WORKSPACE_FIRST_USER_JOIN_AT"].notna()
        scored["p_convert_given_joined"] = np.nan
        if joined_mask.sum() > 0:
            scored.loc[joined_mask.values, "p_convert_given_joined"] = pipe_s3.predict_proba(
                test_df.loc[joined_mask, s3_features]
            )[:, 1]
    else:
        scored["p_convert_given_joined"] = np.nan
    
    # Compute expected conversion probability through full funnel
    # P(convert) ≈ P(invite) × P(join|invited) × P(convert|joined)
    # Use average stage rates for missing values
    avg_p_join = test_s2["target_joined"].mean() if len(test_s2) > 0 else 0.5
    avg_p_convert = test_s3["target_converted"].mean() if len(test_s3) > 0 else 0.05
    
    scored["p_full_funnel_convert"] = (
        scored["p_invite"] * 
        scored["p_join_given_invited"].fillna(avg_p_join) * 
        scored["p_convert_given_joined"].fillna(avg_p_convert)
    )
    
    # Add actual outcomes for validation
    scored["actual_invited"] = (
        (test_df["INVITES_IN_FIRST_7D"].fillna(0) > 0) | 
        test_df["WORKSPACE_FIRST_USER_INVITE_AT"].notna()
    ).astype(int).values
    scored["actual_joined"] = (
        (test_df["JOINS_IN_FIRST_7D"].fillna(0) > 0) | 
        test_df["WORKSPACE_FIRST_USER_JOIN_AT"].notna()
    ).astype(int).values
    
    scored = scored.sort_values("p_full_funnel_convert", ascending=False)
    scored.to_csv(outdir / "funnel_transition_scored_test.csv", index=False)
    
    # Save model metrics
    pd.DataFrame(model_metrics).to_csv(outdir / "funnel_transition_model_metrics.csv", index=False)
    
    # Create funnel summary: where are we losing users?
    funnel_summary = pd.DataFrame([{
        "stage": "created",
        "n_test": len(test_df),
        "rate_to_next": scored["actual_invited"].mean(),
        "avg_predicted_rate": scored["p_invite"].mean(),
    }, {
        "stage": "invited",
        "n_test": scored["actual_invited"].sum(),
        "rate_to_next": test_s2["target_joined"].mean() if len(test_s2) > 0 else np.nan,
        "avg_predicted_rate": scored.loc[scored["actual_invited"]==1, "p_join_given_invited"].mean() if scored["actual_invited"].sum() > 0 else np.nan,
    }, {
        "stage": "joined",
        "n_test": scored["actual_joined"].sum(),
        "rate_to_next": test_s3["target_converted"].mean() if len(test_s3) > 0 else np.nan,
        "avg_predicted_rate": scored.loc[scored["actual_joined"]==1, "p_convert_given_joined"].mean() if scored["actual_joined"].sum() > 0 else np.nan,
    }, {
        "stage": "converted",
        "n_test": test_df["converted"].sum(),
        "rate_to_next": 1.0,
        "avg_predicted_rate": 1.0,
    }])
    funnel_summary.to_csv(outdir / "funnel_stage_summary.csv", index=False)
    
    return {
        "pipe_invite": pipe_s1,
        "pipe_join": pipe_s2,
        "pipe_convert": pipe_s3,
        "scored": scored,
        "metrics": model_metrics,
        "funnel_summary": funnel_summary,
    }


def build_discrete_time_dataset(df: pd.DataFrame, horizon_days: int = 90) -> pd.DataFrame:
    rows = []
    for _, r in df.iterrows():
        start = r["WORKSPACE_CREATED_AT"]
        if pd.isna(start):
            continue

        if pd.notna(r["WORKSPACE_PAID_CONVERSION_AT"]):
            duration = int((r["WORKSPACE_PAID_CONVERSION_AT"] - start).days)
            event_observed = 1
        else:
            duration = horizon_days
            event_observed = 0

        duration = max(1, min(duration if not pd.isna(duration) else horizon_days, horizon_days))

        for t in range(1, duration + 1):
            event_t = 1 if (event_observed == 1 and t == duration) else 0
            rows.append({
                "WORKSPACE_ID": r["WORKSPACE_ID"],
                "t": t,
                "event_t": event_t,
                "SEGMENT": r.get("SEGMENT"),
                "WORKSPACE_SALES_REGION": r.get("WORKSPACE_SALES_REGION"),
                "WORKSPACE_ACQUISITION_SOURCE": r.get("WORKSPACE_ACQUISITION_SOURCE"),
                "WORKSPACE_ONBOARDING_USE_CASE": r.get("WORKSPACE_ONBOARDING_USE_CASE"),
                "WORKSPACE_ONBOARDING_SOLUTIONS": r.get("WORKSPACE_ONBOARDING_SOLUTIONS"),
                "INVITES_IN_FIRST_7D": r.get("INVITES_IN_FIRST_7D"),
                "JOINS_IN_FIRST_7D": r.get("JOINS_IN_FIRST_7D"),
                "join_rate_7d": r.get("join_rate_7d"),
                "n_selected_features": r.get("n_selected_features"),
            })
            if event_t == 1:
                break
    return pd.DataFrame(rows)


def fit_hazard_model(train_df, test_df, outdir: Path, horizon_days: int = 90):
    dtrain = build_discrete_time_dataset(train_df, horizon_days=horizon_days)
    dtest = build_discrete_time_dataset(test_df, horizon_days=horizon_days)

    hazard_features = [
        "t",
        "SEGMENT",
        "WORKSPACE_SALES_REGION",
        "WORKSPACE_ACQUISITION_SOURCE",
        "WORKSPACE_ONBOARDING_USE_CASE",
        "WORKSPACE_ONBOARDING_SOLUTIONS",
        "INVITES_IN_FIRST_7D",
        "JOINS_IN_FIRST_7D",
        "join_rate_7d",
        "n_selected_features",
    ]

    X_train = dtrain[hazard_features].copy()
    y_train = dtrain["event_t"].astype(int)
    X_test = dtest[hazard_features].copy()
    y_test = dtest["event_t"].astype(int)

    # save X_train data as temp file to debug
    temp_path = outdir / "X_train_debug.csv"
    X_train.to_csv(temp_path, index=False)
    print(f"Saved X_train debug data to {temp_path}")


    pre, _, _ = build_preprocessor(X_train)
    neg = max((y_train == 0).sum(), 1)
    pos = max((y_train == 1).sum(), 1)
    pos_weight = neg / pos

    # Build all available models
    models = {
        "Logistic": LogisticRegression(max_iter=1000, class_weight="balanced"),
    }
    if HAS_LGBM:
        models["LightGBM"] = LGBMClassifier(
            objective="binary",
            n_estimators=200,
            learning_rate=0.05,
            num_leaves=31,
            class_weight={0: 1.0, 1: float(pos_weight)},
            random_state=42,
            verbose=-1,
        )
    if HAS_XGB:
        models["XGBoost"] = XGBClassifier(
            objective="binary:logistic",
            eval_metric="logloss",
            n_estimators=200,
            learning_rate=0.05,
            max_depth=4,
            scale_pos_weight=float(pos_weight),
            random_state=42,
        )

    # Train and evaluate all models
    results = []
    fitted_pipes = {}
    for name, model in models.items():
        pipe = Pipeline([("pre", clone(pre)), ("model", model)])
        pipe.fit(X_train, y_train)
        proba = pipe.predict_proba(X_test)[:, 1]
        
        roc = roc_auc_score(y_test, proba) if y_test.nunique() > 1 else np.nan
        pr = average_precision_score(y_test, proba) if y_test.nunique() > 1 else np.nan
        
        results.append({
            "model": name,
            "test_roc_auc": roc,
            "test_pr_auc": pr,
            "n_test_rows_person_period": len(y_test),
            "n_test_events": int(y_test.sum()),
        })
        fitted_pipes[name] = (pipe, proba)

    # Save model comparison
    comp_df = pd.DataFrame(results).sort_values(["test_pr_auc", "test_roc_auc"], ascending=False)
    comp_df.to_csv(outdir / "hazard_model_comparison.csv", index=False)

    # Select best model by PR-AUC
    best_name = comp_df.iloc[0]["model"]
    best_pipe, best_proba = fitted_pipes[best_name]
    
    # Save best model metrics
    best_metrics = comp_df[comp_df["model"] == best_name].copy()
    best_metrics["best_model"] = True
    best_metrics.to_csv(outdir / "hazard_model_metrics.csv", index=False)

    dtest_scored = dtest[["WORKSPACE_ID", "t", "event_t"]].copy()
    dtest_scored["predicted_hazard"] = best_proba
    dtest_scored.to_csv(outdir / "hazard_scored_test.csv", index=False)

    hazard_by_t = (
        dtest_scored.groupby("t")
        .agg(avg_predicted_hazard=("predicted_hazard", "mean"), observed_event_rate=("event_t", "mean"), n=("event_t", "size"))
        .reset_index()
    )
    hazard_by_t.to_csv(outdir / "hazard_by_time_test.csv", index=False)

    return best_pipe, hazard_by_t


def identify_opportunities(best_scores_df: pd.DataFrame, test_df: pd.DataFrame, feat_cols: List[str], outdir: Path):
    # best_scores_df already has 'converted', so don't select it again from test_df
    merge_cols = ["WORKSPACE_ID", "WORKSPACE_ACQUISITION_SOURCE", "SEGMENT", "WORKSPACE_SALES_REGION", "INVITES_IN_FIRST_7D", "JOINS_IN_FIRST_7D"] + feat_cols
    merge_cols = [c for c in merge_cols if c in test_df.columns]
    merged = best_scores_df.merge(
        test_df[merge_cols],
        on="WORKSPACE_ID",
        how="left"
    )

    # Acquisition source opportunities
    acq = (
        merged.groupby("WORKSPACE_ACQUISITION_SOURCE", dropna=False)
        .agg(
            n=("WORKSPACE_ID", "size"),
            actual_conversion_rate=("converted", "mean"),
            avg_predicted_conversion=("predicted_conversion_probability", "mean"),
        )
        .reset_index()
        .sort_values("avg_predicted_conversion", ascending=False)
    )
    acq["gap_vs_best_predicted"] = acq["avg_predicted_conversion"].max() - acq["avg_predicted_conversion"]
    acq.to_csv(outdir / "opportunities_acquisition_source.csv", index=False)

    # Segment opportunities
    if "SEGMENT" in merged.columns:
        seg = (
            merged.groupby("SEGMENT", dropna=False)
            .agg(
                n=("WORKSPACE_ID", "size"),
                actual_conversion_rate=("converted", "mean"),
                avg_predicted_conversion=("predicted_conversion_probability", "mean"),
            )
            .reset_index()
            .sort_values("avg_predicted_conversion", ascending=False)
        )
        seg["gap_vs_best_predicted"] = seg["avg_predicted_conversion"].max() - seg["avg_predicted_conversion"]
        seg.to_csv(outdir / "opportunities_segment.csv", index=False)
    else:
        seg = pd.DataFrame()

    # Region opportunities
    if "WORKSPACE_SALES_REGION" in merged.columns:
        reg = (
            merged.groupby("WORKSPACE_SALES_REGION", dropna=False)
            .agg(
                n=("WORKSPACE_ID", "size"),
                actual_conversion_rate=("converted", "mean"),
                avg_predicted_conversion=("predicted_conversion_probability", "mean"),
            )
            .reset_index()
            .sort_values("avg_predicted_conversion", ascending=False)
        )
        reg["gap_vs_best_predicted"] = reg["avg_predicted_conversion"].max() - reg["avg_predicted_conversion"]
        reg.to_csv(outdir / "opportunities_region.csv", index=False)
    else:
        reg = pd.DataFrame()

    # Onboarding feature opportunities
    feat_rows = []
    for c in feat_cols:
        present = merged[merged[c] == 1]
        absent = merged[merged[c] == 0]
        if len(present) < 20:
            continue
        feat_rows.append({
            "feature": c.replace("feat__", ""),
            "n_present": len(present),
            "actual_conversion_rate_present": present["converted"].mean(),
            "avg_predicted_conversion_present": present["predicted_conversion_probability"].mean(),
            "actual_conversion_rate_absent": absent["converted"].mean() if len(absent) else np.nan,
            "avg_predicted_conversion_absent": absent["predicted_conversion_probability"].mean() if len(absent) else np.nan,
            "predicted_lift_present_vs_absent": present["predicted_conversion_probability"].mean() - (absent["predicted_conversion_probability"].mean() if len(absent) else 0),
        })
    feat_df = pd.DataFrame(feat_rows).sort_values("predicted_lift_present_vs_absent", ascending=False)
    feat_df.to_csv(outdir / "opportunities_onboarding_features.csv", index=False)

    # Medium-propensity opportunity cohort
    merged["score_band"] = pd.qcut(merged["predicted_conversion_probability"].rank(method="first"), 5, labels=["Q1","Q2","Q3","Q4","Q5"])
    opportunity_cohort = merged[merged["score_band"].isin(["Q3", "Q4"])].copy()
    cohort_summary = pd.DataFrame([{
        "n_workspaces": len(opportunity_cohort),
        "actual_conversion_rate": opportunity_cohort["converted"].mean() if len(opportunity_cohort) else np.nan,
        "share_without_invites_7d": (opportunity_cohort["INVITES_IN_FIRST_7D"].fillna(0) == 0).mean() if len(opportunity_cohort) else np.nan,
        "share_without_joins_7d": (opportunity_cohort["JOINS_IN_FIRST_7D"].fillna(0) == 0).mean() if len(opportunity_cohort) else np.nan,
    }])
    cohort_summary.to_csv(outdir / "opportunity_mid_propensity_cohort.csv", index=False)

    return {
        "acquisition_source": acq,
        "segment": seg,
        "region": reg,
        "onboarding_features": feat_df,
        "cohort_summary": cohort_summary,
    }


def answer_business_questions(summary_payload: Dict, outdir: Path):
    md = []

    md.append("# Predictive Modeling Summary")
    md.append("")
    md.append("## 1. Who is likely to convert?")
    md.append(summary_payload["q1"])
    md.append("")
    md.append("## 2. What will they convert to?")
    md.append(summary_payload["q2"])
    md.append("")
    md.append("## 3. How will they convert?")
    md.append(summary_payload["q3"])
    md.append("")
    md.append("## 4. Where are our opportunities?")
    md.append(summary_payload["q4"])
    md.append("")
    md.append("## 5. How can predictive analytics help?")
    md.append(summary_payload["q5"])
    md.append("")
    md.append("## Split design")
    md.append(summary_payload["split"])
    md.append("")
    (outdir / "executive_summary.md").write_text("\n".join(md))


def main():
    args = parse_args()
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    df = load_prepare(args.csv)
    df.to_csv(outdir / "prepared_dataset_for_modeling.csv", index=False)

    train_df, test_df, split_date = time_based_split(df, split_frac=0.8)
    split_info = pd.DataFrame([{
        "split_date": split_date,
        "train_rows": len(train_df),
        "test_rows": len(test_df),
        "train_min_date": train_df["WORKSPACE_CREATED_AT"].min(),
        "train_max_date": train_df["WORKSPACE_CREATED_AT"].max(),
        "test_min_date": test_df["WORKSPACE_CREATED_AT"].min(),
        "test_max_date": test_df["WORKSPACE_CREATED_AT"].max(),
        "train_conversion_rate": train_df["converted"].mean(),
        "test_conversion_rate": test_df["converted"].mean(),
    }])
    split_info.to_csv(outdir / "time_based_split_info.csv", index=False)

    signup_features, day7_features, feat_cols = feature_sets(df)

    # Q1: conversion models - train separately on signup and day7 features
    best_signup_pipe, signup_comp, signup_scores = fit_evaluate_binary(train_df, test_df, signup_features, outdir, prefix="signup")
    best_day7_pipe, day7_comp, day7_scores = fit_evaluate_binary(train_df, test_df, day7_features, outdir, prefix="day7")

    # Train rational_features model: curated feature set avoiding collinearity
    rational_features = [c for c in RATIONAL_FEATURES if c in df.columns]
    best_rational_pipe, rational_comp, rational_scores = fit_evaluate_binary(train_df, test_df, rational_features, outdir, prefix="rational")

    # Create unified model comparison across all feature sets and algorithms
    all_models = []
    for _, row in signup_comp.iterrows():
        row_dict = row.to_dict()
        row_dict["feature_set"] = "signup"
        row_dict["model_full_name"] = f"signup_{row_dict['model']}"
        all_models.append(row_dict)
    for _, row in day7_comp.iterrows():
        row_dict = row.to_dict()
        row_dict["feature_set"] = "day7"
        row_dict["model_full_name"] = f"day7_{row_dict['model']}"
        all_models.append(row_dict)
    for _, row in rational_comp.iterrows():
        row_dict = row.to_dict()
        row_dict["feature_set"] = "rational"
        row_dict["model_full_name"] = f"rational_{row_dict['model']}"
        all_models.append(row_dict)
    
    all_models_df = pd.DataFrame(all_models).sort_values(["test_pr_auc", "test_roc_auc"], ascending=False)
    all_models_df.to_csv(outdir / "all_models_comparison.csv", index=False)

    # choose best overall model
    best_overall = all_models_df.iloc[0]
    if best_overall["feature_set"] == "rational":
        best_conv_pipe = best_rational_pipe
        best_conv_features = rational_features
        best_conv_scores = rational_scores
    elif best_overall["feature_set"] == "day7":
        best_conv_pipe = best_day7_pipe
        best_conv_features = day7_features
        best_conv_scores = day7_scores
    else:
        best_conv_pipe = best_signup_pipe
        best_conv_features = signup_features
        best_conv_scores = signup_scores
    
    best_conv_prefix = best_overall["feature_set"]
    best_model_name = best_overall["model"]

    X_train_best = train_df[best_conv_features].copy()
    X_test_best = test_df[best_conv_features].copy()
    y_test = test_df["converted"].astype(int)
    imp = model_importance(best_conv_pipe, X_train_best, X_test_best, y_test, outdir / "best_conversion_feature_importance.csv")
    group_imp = aggregate_feature_groups(imp, outdir / "best_conversion_feature_group_importance.csv")

    # Q2: plan choice model among converters
    plan_features = day7_features
    best_plan_name, best_plan_obj, plan_comp, plan_scored = fit_evaluate_plan_model(train_df, test_df, plan_features, outdir)

    if isinstance(best_plan_obj, Pipeline):
        imp_plan = model_importance(
            best_plan_obj,
            train_df[train_df["converted"] == 1][plan_features].copy(),
            test_df[test_df["converted"] == 1][plan_features].copy(),
            test_df[test_df["converted"] == 1]["WORKSPACE_PLAN_AT_CONVERSION"].astype(str),
            outdir / "best_plan_feature_importance.csv"
        )
        aggregate_feature_groups(imp_plan, outdir / "best_plan_feature_group_importance.csv")

    # Q3: journey / hazard
    journey_stats(train_df, test_df, outdir)
    hazard_pipe, hazard_summary = fit_hazard_model(train_df, test_df, outdir, horizon_days=args.horizon_days)
    
    # Q3b: Multi-state funnel transition model
    funnel_results = fit_funnel_transition_models(train_df, test_df, signup_features, day7_features, outdir)

    # Q4 opportunities
    opp_results = identify_opportunities(best_conv_scores, test_df, feat_cols, outdir)
    acq = opp_results["acquisition_source"]
    seg_opp = opp_results["segment"]
    reg_opp = opp_results["region"]
    feat_df = opp_results["onboarding_features"]
    cohort_summary = opp_results["cohort_summary"]

    top_features = imp.head(10)["feature"].tolist()
    top_groups = group_imp.head(5)["feature_group"].tolist()
    top_sources = acq.head(5)["WORKSPACE_ACQUISITION_SOURCE"].astype(str).tolist()
    top_segments = seg_opp.head(3)["SEGMENT"].astype(str).tolist() if len(seg_opp) else []
    top_regions = reg_opp.head(3)["WORKSPACE_SALES_REGION"].astype(str).tolist() if len(reg_opp) else []
    top_onboarding = feat_df.head(5)["feature"].tolist() if len(feat_df) else []
    top_journey = pd.read_csv(outdir / "journey_path_counts_test.csv").head(3)["journey_path"].tolist()
    hazard_peak = hazard_summary.sort_values("avg_predicted_hazard", ascending=False).head(3)["t"].tolist()

    summary_payload = {
        "split": (
            f"Used a strict time-based split on WORKSPACE_CREATED_AT: the oldest 80% of workspaces were used for training "
            f"and the newest 20% for testing. Split date: {pd.to_datetime(split_date).date()}."
        ),
        "q1": (
            f"The best conversion model was **{best_model_name}** on **{best_conv_prefix}** features, with test PR-AUC "
            f"{best_overall['test_pr_auc']:.3f} and ROC-AUC {best_overall['test_roc_auc']:.3f}. "
            f"All 3 algorithms (Logistic, LightGBM, XGBoost) were compared across signup, day7, and combined feature sets. "
            f"The most important feature groups: {', '.join(top_groups[:5])}. "
            f"Top individual predictors: {', '.join(top_features[:10])}."
        ),
        "q2": (
            f"The best plan-choice model on converted workspaces was {best_plan_name}. Review plan_model_comparison.csv "
            f"and plan_scored_test.csv for test-set performance and per-plan probabilities. This model estimates which "
            f"WORKSPACE_PLAN_AT_CONVERSION each converter is most likely to choose."
        ),
        "q3": (
            f"Journey modeling combines simple journey paths with a discrete-time hazard model. The most common observed "
            f"test-set paths were {', '.join(top_journey)}. The hazard model estimates when conversion is most likely; "
            f"the highest average predicted hazard periods were around t={hazard_peak} within the {args.horizon_days}-day horizon."
        ),
        "q4": (
            f"Opportunity analysis identifies gaps across acquisition source, segment, and region. "
            f"Top acquisition sources: {', '.join(top_sources[:5])}. "
            f"Top segments by predicted conversion: {', '.join(top_segments[:3]) if top_segments else 'N/A'}. "
            f"Top regions: {', '.join(top_regions[:3]) if top_regions else 'N/A'}. "
            f"Onboarding features with strongest predicted lift: "
            f"{', '.join(top_onboarding[:5]) if top_onboarding else 'no sufficiently frequent onboarding features to rank'}. "
            f"See opportunities_*.csv files for detailed gap analysis."
        ),
        "q5": (
            "Use the conversion model to score new workspaces at signup and again at day 7, use the plan model to route "
            "likely converters toward the right package messaging, use the hazard model to time nudges before the likely "
            "conversion window drops, and monitor feature-group importance over time to continuously refine onboarding and "
            "acquisition strategy."
        ),
    }
    answer_business_questions(summary_payload, outdir)

    with open(outdir / "model_summary.json", "w") as f:
        json.dump(summary_payload, f, indent=2)

    print(f"Run complete. Outputs saved to: {outdir.resolve()}")


if __name__ == "__main__":
    main()
