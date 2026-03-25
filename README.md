# Conversion Funnel Analysis - Predictive Modeling Documentation

## Overview

This project builds predictive models to optimize workspace-to-paid conversion for a SaaS product. The analysis answers five key business questions through machine learning:

1. **Who is likely to convert?** (Binary classification)
2. **What plan will they convert to?** (Multi-class classification)
3. **How will they convert?** (Funnel transition & hazard modeling)
4. **Where are the opportunities?** (Gap analysis)
5. **How can predictive analytics help?** (Continuous optimization framework)

---

## 1. Code & Methodology

### File Structure
```
├── workspace_predictive_modeling.py   # Main modeling pipeline
├── workspace_conversion_timeseries.py # Time series analysis
└── data/predictive_result/            # Model outputs & scored datasets
```

### Pipeline Steps

#### Step 1: Data Preprocessing
```python
# Load and prepare data
df = pd.read_csv(csv_path)

# Parse datetime columns
DATE_COLS = ["WORKSPACE_CREATED_AT", "WORKSPACE_PAID_CONVERSION_AT", 
             "WORKSPACE_FIRST_USER_INVITE_AT", "WORKSPACE_FIRST_USER_JOIN_AT"]

# Create target variables
df["converted"] = df["WORKSPACE_PAID_CONVERSION_AT"].notna().astype(int)
df["days_to_convert"] = (df["WORKSPACE_PAID_CONVERSION_AT"] - df["WORKSPACE_CREATED_AT"]).dt.days

# Engineer behavioral features
df["join_rate_7d"] = df["JOINS_IN_FIRST_7D"] / np.maximum(df["INVITES_IN_FIRST_7D"], 1)
df["invited_in_7d"] = (df["INVITES_IN_FIRST_7D"] > 0).astype(int)
df["joined_in_7d"] = (df["JOINS_IN_FIRST_7D"] > 0).astype(int)

# Calendar features
df["created_month"] = df["WORKSPACE_CREATED_AT"].dt.month
df["created_dow"] = df["WORKSPACE_CREATED_AT"].dt.dayofweek
```

#### Step 2: Train/Test Split
```python
# Time-based 80/20 split (avoids data leakage)
split_frac = 0.8
split_date = "2025-01-30"  # Oldest 80% train, newest 20% test
```

#### Step 3: Feature Engineering

**Signup Features** (available at workspace creation):
- `SEGMENT` - Company size category (Micro, SMB, Enterprise, Mid-Market)
- `WORKSPACE_SALES_REGION` - NA, EMEA, LATAM, APAC
- `WORKSPACE_ACQUISITION_SOURCE` - Channel attribution
- `WORKSPACE_ONBOARDING_USE_CASE` - Work, Personal, School
- `WORKSPACE_ONBOARDING_SOLUTIONS` - Selected product solutions
- Calendar features (month, quarter, day of week)

**Day-7 Behavioral Features**:
- `INVITES_IN_FIRST_7D`, `JOINS_IN_FIRST_7D` - Team engagement
- `days_to_first_invite`, `days_to_first_join` - Time to action
- `join_rate_7d` - % of invites that joined (strongest predictor)
- `n_selected_features` - Count of onboarding features selected

#### Step 4: Model Training
```python
# Preprocessing pipeline
preprocessor = ColumnTransformer([
    ("num", Pipeline([SimpleImputer(strategy="median"), StandardScaler()]), num_cols),
    ("cat", Pipeline([SimpleImputer(strategy="most_frequent"), 
                      OneHotEncoder(handle_unknown="ignore")]), cat_cols),
])

# Models compared
models = {
    "logistic": LogisticRegression(class_weight="balanced"),
    "lightgbm": LGBMClassifier(n_estimators=250, learning_rate=0.05, class_weight=...), 
    "xgboost": XGBClassifier(n_estimators=250, scale_pos_weight=...)
}
```

#### Step 5: Evaluation Metrics
- **Primary**: PR-AUC (handles class imbalance well)
- **Secondary**: ROC-AUC, Recall@0.5, F1-Score
- **Business**: Top-decile lift, conversion rate in top 10%

---

## 2. Data Quality Notes & Assumptions

### Dataset Characteristics
| Metric | Value |
|--------|-------|
| Total Records | 4,414 workspaces |
| Converted | 172 (3.9% base rate) |
| Timeline | Feb 2024 – Mar 2025 (424 days) |
| Domain Type | Uniformly "Company" (no variation) |

### Data Quality Observations

1. **Class Imbalance**: Only 3.9% conversion rate
   - *Mitigation*: Used `class_weight="balanced"` and `scale_pos_weight` parameters
   - *Mitigation*: Primary metric is PR-AUC (more sensitive to minority class)

2. **Collinearity Identified**:
   - `INVITES ↔ JOINS` correlation: 0.87 (kept one)
   - `created_month ↔ created_quarter`: 0.97 (removed quarter)
   - `days_to_invite ↔ days_to_join`: 0.83 (redundant)

3. **Missing Values**:
   - `WORKSPACE_FIRST_USER_INVITE_AT`: ~78% missing (not all workspaces invite)
   - `WORKSPACE_FIRST_USER_JOIN_AT`: ~73% missing
   - *Approach*: Created missingness flags as features

4. **Categorical Associations** (Cramér's V):
   - Most categorical features are independent (V < 0.15)
   - `Use Case ↔ Solutions`: V = 0.47 (moderate, expected overlap)

### Key Assumptions

1. **No Future Leakage**: Day-7 features only used for conversion prediction (not signup-time models)
2. **Time-Based Split**: Prevents information leakage from future patterns
3. **90-Day Conversion Horizon**: For hazard modeling, assumed max conversion window
4. **Multiselect Features**: Onboarding features parsed from JSON arrays and one-hot encoded

---

## 3. Model Features, Performance & Limitations

### Model Performance Summary

#### A. Conversion Model (Who converts?)
| Model | ROC-AUC | PR-AUC | Recall |
|-------|---------|--------|--------|
| **Logistic Regression** | **0.844** | **0.341** | 69.2% |
| XGBoost | 0.795 | 0.245 | - |
| LightGBM | 0.791 | 0.204 | - |

**Best Model**: Logistic Regression on Day-7 features
**Top-Decile Lift**: 6.1× (27% conversion rate vs 3.9% baseline)

#### B. Plan Choice Model (What plan?)
| Model | Top-2 Accuracy | Weighted F1 | Log Loss |
|-------|----------------|-------------|----------|
| **XGBoost** | **94.6%** | 52.8% | 0.98 |
| LightGBM | 91.9% | 57.9% | - |
| Logistic | 91.9% | 37.5% | - |

**Plan Distribution**: Unlimited (55%), Business (38%), Business Plus (8%)

#### C. Funnel Transition Models (How?)
| Transition | Base Rate | ROC-AUC | PR-AUC |
|------------|-----------|---------|--------|
| Created → Invited | 22.5% | 64.9% | 32.2% |
| Invited → Joined | 72.9% | 78.1% | **87.2%** |
| Joined → Converted | 19.3% | 68.3% | 37.6% |

**Key Finding**: Invite→Join transition has best predictability (PR 87.2%)

#### D. Hazard Model (When?)
- **ROC-AUC**: 90.0%
- **Peak Conversion**: Day 1 (35.9% of all conversions)
- **Horizon**: 90 days

### Feature Importance

**Conversion Model Top Features**:
1. Onboarding Solution (importance: 9.3)
2. Onboarding Use Case (3.8)
3. Acquisition Source (3.7)
4. Segment (3.1)
5. Early Engagement (2.7)

**Plan Model Top Features**:
1. Early Engagement (2003)
2. Calendar/Timing (1855)
3. Acquisition Source (537)

### Known Limitations

1. **Low PR-AUC for Conversion (34.1%)**: Due to extreme class imbalance (3.9% positive)
   - *Implication*: Many false positives at lower thresholds
   - *Recommendation*: Use for prioritization/ranking, not hard predictions

2. **Created→Invited Transition Weak (ROC 64.9%)**: Limited signal from signup-only features
   - *Implication*: Cannot reliably predict who will invite at signup
   - *Recommendation*: Focus interventions on later funnel stages

3. **Small Converted Sample (n=172)**: Plan model trained on limited converters
   - *Implication*: May not generalize well to edge cases
   - *Recommendation*: Retrain monthly as conversions accumulate

4. **Domain Type Constant**: `WORKSPACE_DOMAIN_TYPE` is uniformly "Company" (no predictive value)

5. **Temporal Patterns**: Model may not capture seasonality beyond month/DOW features
   - *Recommendation*: Monitor performance quarterly, retrain if drift detected

### Recommended Actions

| Priority | Action | Model Confidence |
|----------|--------|------------------|
| P0 | Day 1 intervention triggers | Hazard ROC 90% |
| P0 | Promote automation features | +79 predicted conversions |
| P0 | Drive team adoption early | Invite→Join PR 87% |

---

## Output Files

All results are saved to `data/predictive_result/`:

| File | Description |
|------|-------------|
| `day7_conversion_scored_test.csv` | Test set with conversion probabilities |
| `plan_scored_test.csv` | Plan predictions for converters |
| `funnel_transition_model_metrics.csv` | Stage-by-stage model performance |
| `opportunities_*.csv` | Gap analysis by segment/region/source |
| `best_conversion_feature_importance.csv` | Individual feature importances |
| `best_conversion_feature_group_importance.csv` | Aggregated feature groups |
| `executive_summary.md` | Human-readable summary |

---

## Usage

```bash
python workspace_predictive_modeling.py \
  --csv data/Sr.\ Data\ Scientist\ -\ Take\ Home\ Data\ -\ df_2026.csv \
  --outdir data/predictive_result \
  --horizon_days 90
```

---

## Dependencies

```
pandas>=1.5.0
numpy>=1.21.0
scikit-learn>=1.2.0
lightgbm>=3.3.0
xgboost>=1.7.0
```