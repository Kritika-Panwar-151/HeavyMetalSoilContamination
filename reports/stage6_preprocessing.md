# Stage 6: Leakage-Safe Preprocessing Pipeline Report

**Project:** Machine Learning for Heavy Metal Soil Contamination Prediction  
**Stage:** 6 — Leakage-Safe Preprocessing Infrastructure  
**Reusable Module:** `src/stage6_preprocessing.py`  
**Verification Artifact:** `reports/stage6_preprocessing_verification.json`

> **Stage 6 Compliance:** Zero models were trained. No transformations were fitted on the full dataset, and no test data was used to determine imputation values, scaling parameters, encodings, or feature choices. All upstream files (`DataSet.csv`, `data/processed/cleaned_soil_dataset.csv`, `data/splits/train_dev.csv`, `data/splits/test_holdout.csv`) were verified unmodified via SHA-256 checksums.

---

## 1. Feature Partition & Missing-Value Audit

### Finalized Input Features by Tier (`configs/task_definition.json`)
- **Primary Feature Set (`F_full_primary`, 10 features):**
  - **Numerical (8):** `soil_ph`, `soil_ec_dSm`, `soc_pct`, `clay_pct`, `silt_pct`, `sand_pct`, `latitude`, `longitude`
  - **Categorical (2):** `land_use` (4 categories), `region_cluster` (5 categories)
- **Ablation Set 1 (`F_soil_region_ablation`, 8 features):** Omits `latitude`, `longitude` (`6` numerical + `2` categorical).
- **Ablation Set 2 (`F_soil_only_ablation`, 7 features):** Omits `latitude`, `longitude`, `region_cluster` (`6` numerical + `1` categorical).

### Feature Missingness Across Master Splits
- **Development set (`X_train_dev`, `n = 313`):** Only `soil_ec_dSm` has missing values (`4` rows = `1.28%`). All other 9 features have `0` missing values.
- **Final unseen test set (`X_test_holdout`, `n = 135`):** Only `soil_ec_dSm` has missing values (`2` rows = `1.48%`). All other 9 features have `0` missing values.
- **Target missingness (`arsenic_mg_kg`):** Excluded from preprocessing of `X`; handled strictly by target-availability filtering (`n = 305` dev / `129` test) without ever imputing target values.

---

## 2. Preprocessing Design & Scientific Rationale

### 2.1 Target & Identifier Leakage Guardrail (`FeatureGuardrail`)
Every preprocessing pipeline begins with a custom `FeatureGuardrail` transformer that inspects column names on both `fit()` and `transform()` and raises a `ValueError` if any forbidden column (`lead_mg_kg`, `cadmium_mg_kg`, `chromium_mg_kg`, `nickel_mg_kg`, `zinc_mg_kg`, `copper_mg_kg`, `arsenic_mg_kg`, `sample_id`, `sampling_year`, or archived metadata) is accidentally present in `X`.

### 2.2 Imputation Strategy
- **Numerical features — `SimpleImputer(strategy="median")` (default):** Selected over mean imputation because `soil_ec_dSm` is heavily right-skewed (`skew = +2.75`, saline upper tail up to `4.50 dS/m`), making the median far more robust to extreme values. An optional `KNNImputer(n_neighbors=5, weights="distance")` toggle is also exposed for controlled CV sensitivity experiments in later stages.
- **Categorical features — `SimpleImputer(strategy="most_frequent")`:** Currently `0` categorical values are missing in dev/test, but this provides a leakage-safe safeguard for future dashboard inputs.

### 2.3 Statistically Justified Optional Feature Transformations
- **Selective `log1p` on right-skewed positive features (`soil_ec_dSm`, `soc_pct`):** Based on Stage 2 EDA, only `soil_ec_dSm` (`skew = +2.75`) and `soc_pct` (`skew = +1.32`) are strongly right-skewed, strictly positive soil inputs (`soil_ph`, `clay_pct`, `sand_pct`, `latitude`, and `longitude` are near-symmetric with `|skew| ≤ 0.34`). Thus, `FunctionTransformer(np.log1p, inverse_func=np.expm1)` is applied **only** to `["soil_ec_dSm", "soc_pct"]` (after median imputation) for linear, kernel, distance, and neural models, and disabled by default for tree models (monotonic split invariance).
- **Optional target transformation helper (`make_model_pipeline(..., log_target=True)`):** Wraps any pipeline in `TransformedTargetRegressor(func=np.log1p, inverse_func=np.expm1)` so Stages 7–13 can evaluate log-target modeling strictly inside CV while reporting all metrics on the original `mg/kg` scale.

### 2.4 Scaling & Collinearity Across Model Families

| Model Family Preset | Target Algorithms | Numerical Imputer | Optional `log1p` (`EC`, `SOC`) | Compositional Texture (`clay+silt+sand=100%`) | Scaling | Categorical Encoding (`OneHotEncoder`) | Output Cols (`F_full`) |
|---|---|---|---|---|---|---|---:|
| **`tree`** | Decision Tree, Random Forest, Extra Trees, Gradient Boosting, HistGB, XGBoost, LightGBM | Median | Off (tree-invariant) | Keep all 3 (`clay`, `silt`, `sand`) | **None** (monotonic split invariant; preserves physical units) | `drop=None`, `handle_unknown="ignore"` | 17 |
| **`linear_ols`** | Unregularized Linear Regression (baseline OLS) | Median | On (configurable) | **Drop `sand_pct`** (`sand = 100 - clay - silt`) to eliminate exact rank deficiency | **`StandardScaler`** | `drop="first"`, `handle_unknown="ignore"` (eliminates dummy trap) | **14** *(full rank verified)* |
| **`linear_regularized`** | Ridge, Lasso, ElasticNet, Huber, BayesianRidge | Median | On (configurable) | Keep all 3 (configurable; L2/L1 handles collinearity) | **`StandardScaler`** (required for fair penalty scaling) | `drop=None`, `handle_unknown="ignore"` (symmetric regularization across all categories) | 17 |
| **`distance_kernel_nn`** | SVR, KNN, MLP, Gaussian Process | Median | On (configurable) | Keep all 3 | **`RobustScaler`** (IQR-based, robust to residual soil tails; `StandardScaler` configurable) | `drop=None`, `handle_unknown="ignore"` | 17 |

*Note on `OneHotEncoder(handle_unknown="ignore")`*: Essential for both **Leave-One-Region-Out (LORO) spatial CV** (where the held-out region never appears in the training fold) and safe inference on new samples.

---

## 3. Leakage-Safety Verification Results

Running `python -m src.stage6_preprocessing` executed all verification tests with **zero models trained**:

1. **Train-Only Fitting Proof (`soil_ec_dSm` Imputer Audit):**
   - Learned imputer median across all 4 presets: **`0.589000 dS/m`** (matches `X_train_dev` median to `1e-12`).
   - Full-dataset median (`0.609500 dS/m`) and test-set median (`0.655000 dS/m`) were **strictly unused**.
   - Transforming `X_test_holdout` using the dev-fitted transformers produced `0` NaNs and `0` infinite values across all 4 presets.
2. **Full Column Rank Verification (`linear_ols`):**
   - Transformed `X_train_dev` shape `(313, 14)` achieved exact matrix rank **`14 / 14`** (`full_rank = true`), proving exact elimination of both texture-closure and dummy-variable collinearity.
3. **Independent Per-Fold CV Fitting Proof (5-Fold `StratifiedKFold` on `train_dev`):**
   - Each fold independently fitted its own imputer and scaler strictly on its ~250-row training split:
     - Fold 1 (`250` train / `63` val): learned EC median = `0.5890`, val NaNs = `0`
     - Fold 2 (`250` train / `63` val): learned EC median = `0.5920`, val NaNs = `0`
     - Fold 3 (`250` train / `63` val): learned EC median = `0.5890`, val NaNs = `0`
     - Fold 4 (`251` train / `62` val): learned EC median = `0.5890`, val NaNs = `0`
     - Fold 5 (`251` train / `62` val): learned EC median = `0.5835`, val NaNs = `0`
4. **LORO Spatial CV Compatibility Verified:**
   - All 5 `LeaveOneGroupOut` folds across `F_full_primary`, `F_soil_region_ablation`, and `F_soil_only_ablation` fitted and transformed with `0` NaNs and consistent column counts even when the held-out region was absent during training.
5. **Target/ID Leakage Guardrail Verified:**
   - Injecting `lead_mg_kg`, `arsenic_mg_kg`, `sample_id`, or `sampling_year` into `X` immediately triggered `ValueError` before any parameter could be fitted.

---

## 4. Reusable API for Stages 7–16

All downstream modeling stages will import directly from `src/stage6_preprocessing.py`:
- `build_preprocessor(model_family, feature_set="F_full_primary", ...)` — returns an unfitted, leakage-safe `Pipeline` (`FeatureGuardrail` + `ColumnTransformer`).
- `make_model_pipeline(estimator, model_family, feature_set="F_full_primary", log_target=False, ...)` — composes preprocessing + model (+ optional `TransformedTargetRegressor`).
- `get_dev_cv_splits(meta_dev, strategy="stratified_kfold" | "loro", n_splits=5, random_state=42)` — supplies identical, deterministic CV folds strictly inside the 313-sample development set.
