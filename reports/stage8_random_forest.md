# Stage 8: Random Forest Experiment Report

**Project:** Machine Learning for Heavy Metal Soil Contamination Prediction  
**Stage:** 8 — Random Forest Primary Model Evaluation  
**Data Partition Used:** `data/splits/train_dev.csv` ONLY (`n = 313` for Pb, Cd, Cr, Ni, Zn, Cu; `n = 305` valid for As)  
**Final Unseen Test Set (`test_holdout.csv`):** **Locked / Not Accessed (`include_test=False`)**  
**Experiment Script:** `src/stage8_random_forest.py`  
**Structured Results Directory:** `experiments/stage8_random_forest/`  
**Validation Plots Directory:** `reports/figures/stage8_random_forest/`

> **Important Scope Notice:** All metrics reported below are **5-fold cross-validation estimates strictly on the 70% development dataset** and must **not** be presented as final unseen test performance. No hyperparameter grid search was performed here (systematic tuning is reserved for Stage 11).

---

## 1. Model Configuration & Experimental Setup

- **Validation Protocol:** Exact same 5-fold `StratifiedKFold` (`n_splits=5, shuffle=True, random_state=42`, stratified by `region_cluster`) established in Stages 5–7. Preprocessing (`tree` preset: median numerical imputation, no feature scaling, all 3 texture columns retained, `OneHotEncoder(handle_unknown="ignore")`) was fitted independently inside every training fold.
- **Random Forest Configurations Evaluated (`F_full_primary`, 10 raw features → 17 encoded columns):**
  1. `RF_Default_Raw`: `RandomForestRegressor(n_estimators=300, random_state=42)` on raw `mg/kg` targets (`min_samples_leaf=1`, `max_features=1.0`).
  2. `RF_Default_Log1p`: Same default RF wrapped in `TransformedTargetRegressor(func=log1p, inverse_func=expm1)`, evaluated on original `mg/kg` scale.
  3. `RF_Leaf5_Sqrt_Raw`: Lightly constrained small-sample RF (`n_estimators=300, min_samples_leaf=5, max_features="sqrt", random_state=42`) on raw `mg/kg` targets.
  4. `RF_Leaf5_Sqrt_Log1p`: Same lightly constrained RF wrapped in `TransformedTargetRegressor(log1p / expm1)`.
- **Secondary Comparative Checks (Strictly on `train_dev`):**
  - Feature-set ablations (`F_full_primary`, `F_soil_region_ablation`, `F_soil_only_ablation`) and 5-fold `LeaveOneGroupOut` (LORO) spatial CV.
  - Native **Multi-Output Random Forest** (`RF_MultiOutput_6Metals_ScaledY`) jointly predicting `Pb, Cd, Cr, Ni, Zn, Cu` (`n = 313`) with `StandardScaler` on `Y` inside `TransformedTargetRegressor` so all 6 targets contribute equally to split impurity despite >200× scale differences.

---

## 2. 5-Fold Cross-Validation Performance Summary (`F_full_primary`)

### 2.1 Mean CV $R^2$ ± SD (Higher Is Better)

| Model | Pb (`n=313`) | Cd (`n=313`) | Cr (`n=313`) | Ni (`n=313`) | Zn (`n=313`) | Cu (`n=313`) | As (`n=305`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| *Stage 7 `Dummy_Mean`* | -0.008 ± 0.010 | -0.003 ± 0.003 | -0.010 ± 0.006 | -0.002 ± 0.002 | -0.004 ± 0.004 | -0.041 ± 0.053 | **-0.019 ± 0.020** |
| *Stage 7 `LinearRegression_Raw`* | 0.499 ± 0.078 | 0.180 ± 0.122 | 0.385 ± 0.069 | 0.525 ± 0.054 | 0.291 ± 0.090 | **0.350 ± 0.094** | -0.080 ± 0.106 |
| *Stage 7 `LinearRegression_Log1p`* | 0.488 ± 0.059 | **0.206 ± 0.084** | **0.388 ± 0.095** | **0.532 ± 0.074** | 0.275 ± 0.100 | 0.340 ± 0.104 | -0.088 ± 0.041 |
| `RF_Default_Raw` | 0.459 ± 0.093 | 0.097 ± 0.202 | 0.268 ± 0.105 | 0.496 ± 0.029 | 0.262 ± 0.078 | 0.256 ± 0.184 | -0.168 ± 0.124 |
| `RF_Default_Log1p` | 0.438 ± 0.084 | 0.137 ± 0.109 | 0.325 ± 0.106 | 0.521 ± 0.039 | 0.269 ± 0.090 | 0.285 ± 0.106 | -0.111 ± 0.037 |
| **`RF_Leaf5_Sqrt_Raw`** | **0.507 ± 0.068** | 0.198 ± 0.101 | 0.381 ± 0.062 | 0.527 ± 0.053 | **0.307 ± 0.080** | 0.334 ± 0.079 | -0.070 ± 0.041 |
| `RF_Leaf5_Sqrt_Log1p` | 0.490 ± 0.054 | 0.197 ± 0.073 | 0.344 ± 0.092 | 0.486 ± 0.057 | 0.276 ± 0.087 | 0.330 ± 0.110 | -0.080 ± 0.036 |

### 2.2 Mean CV RMSE (`mg/kg`) ± SD (Lower Is Better)

| Model | Pb | Cd | Cr | Ni | Zn | Cu | As |
|---|---:|---:|---:|---:|---:|---:|---:|
| *Stage 7 `Dummy_Mean`* | 24.60 ± 3.25 | 0.564 ± 0.159 | 94.42 ± 17.26 | 31.42 ± 4.11 | 56.61 ± 12.13 | 24.39 ± 2.96 | **2.75 ± 0.40** |
| *Stage 7 Best OLS* | 17.31 ± 2.52 | **0.498 ± 0.131** | **73.99 ± 17.24** | **21.51 ± 3.83** | 47.79 ± 12.40 | **19.20 ± 2.30** | 2.82 ± 0.41 |
| `RF_Default_Raw` | 17.92 ± 2.37 | 0.523 ± 0.114 | 80.56 ± 17.30 | 22.30 ± 3.14 | 48.61 ± 11.66 | 20.35 ± 1.86 | 2.92 ± 0.31 |
| `RF_Default_Log1p` | 18.33 ± 2.58 | 0.517 ± 0.124 | 77.80 ± 19.90 | 21.76 ± 3.37 | 48.59 ± 13.01 | 20.15 ± 2.73 | 2.86 ± 0.38 |
| **`RF_Leaf5_Sqrt_Raw`** | **17.19 ± 2.53** | 0.499 ± 0.124 | 74.36 ± 17.44 | 21.65 ± 3.80 | **47.32 ± 12.66** | 19.49 ± 2.61 | 2.81 ± 0.36 |
| `RF_Leaf5_Sqrt_Log1p` | 17.53 ± 2.77 | 0.501 ± 0.131 | 76.65 ± 19.40 | 22.55 ± 3.80 | 48.41 ± 13.24 | 19.62 ± 3.54 | 2.83 ± 0.40 |

### 2.3 Mean CV MAE (`mg/kg`), MedAE (`mg/kg`) & Spearman $\rho$

| Model | Pb (MAE / $\rho$) | Cd (MAE / $\rho$) | Cr (MAE / $\rho$) | Ni (MAE / $\rho$) | Zn (MAE / $\rho$) | Cu (MAE / $\rho$) | As (MAE / $\rho$) |
|---|---:|---:|---:|---:|---:|---:|---:|
| *Stage 7 `LinearRegression_Log1p`* | **12.39** / **0.604** | **0.336** / 0.547 | **44.89** / **0.737** | **14.70** / **0.642** | 33.96 / 0.489 | **14.28** / **0.586** | 1.93 / **0.089** |
| `RF_Default_Raw` | 13.14 / 0.578 | 0.360 / 0.533 | 50.59 / 0.692 | 15.71 / 0.585 | 35.70 / 0.457 | 15.31 / 0.528 | 2.16 / 0.077 |
| `RF_Default_Log1p` | 13.22 / 0.569 | 0.349 / 0.523 | 47.79 / 0.693 | 15.08 / 0.588 | 34.77 / 0.469 | 14.87 / 0.544 | 1.98 / 0.089 |
| `RF_Leaf5_Sqrt_Raw` | 12.70 / 0.600 | 0.342 / **0.552** | 47.97 / 0.715 | 15.51 / 0.603 | 34.40 / 0.493 | 14.44 / 0.580 | 2.04 / 0.077 |
| `RF_Leaf5_Sqrt_Log1p` | 12.52 / 0.600 | **0.336** / 0.550 | 46.79 / 0.711 | 15.09 / 0.582 | **33.61** / **0.497** | **14.28** / 0.576 | 1.93 / 0.080 |

### 2.4 Overfitting Gap (Mean Training-Fold $R^2$ vs. Mean CV $R^2$)
- `RF_Default_Raw`: Training $R^2 = 0.841–0.932$ vs. CV $R^2 = -0.168$ to $+0.496$ (severe overfitting gap of `0.44–1.01` $R^2$ points due to unpruned leaves `min_samples_leaf=1`).
- `RF_Leaf5_Sqrt_Raw`: Training $R^2$ drops to `0.385–0.706` while CV $R^2$ rises on **all 7 metals** (`+0.031` to `+0.113` $R^2$ gain over `RF_Default_Raw`), cutting the train–CV gap nearly in half!

---

## 3. Per-Fold Cross-Validation Breakdown (`rf_fold_metrics.csv`)

### Per-Fold Validation $R^2$ — `RF_Leaf5_Sqrt_Raw` (Top Overall RF Variant)

| Metal | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 | Mean | Std |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Pb** | 0.445 | 0.545 | 0.468 | 0.607 | 0.469 | **0.507** | 0.068 |
| **Cd** | 0.280 | 0.077 | 0.103 | 0.236 | 0.294 | **0.198** | 0.101 |
| **Cr** | 0.277 | 0.398 | 0.438 | 0.415 | 0.377 | **0.381** | 0.062 |
| **Ni** | 0.560 | 0.535 | 0.474 | 0.474 | 0.595 | **0.527** | 0.053 |
| **Zn** | 0.379 | 0.385 | 0.286 | 0.189 | 0.297 | **0.307** | 0.080 |
| **Cu** | 0.302 | 0.434 | 0.356 | 0.356 | 0.220 | **0.334** | 0.079 |
| **As** | -0.079 | -0.089 | -0.008 | -0.118 | -0.057 | **-0.070** | 0.041 |

*(Complete per-fold RMSE, MAE, $R^2$, MedAE, and Spearman $\rho$ for all 4 RF variants are stored in `experiments/stage8_random_forest/rf_fold_metrics.csv`.)*

---

## 4. Multi-Output RF Benchmark & Feature-Set Ablation

### 4.1 Native Multi-Output RF vs. Single-Target RF (6 Complete Metals, `n = 313`)

| Metal | Single `RF_Default_Raw` ($R^2$ / RMSE) | Multi-Output `RF_MultiOutput_6Metals_ScaledY` ($R^2$ / RMSE) | Single `RF_Leaf5_Sqrt_Raw` ($R^2$ / RMSE) |
|---|---:|---:|---:|
| **Pb** | 0.459 / 17.92 | 0.494 / 17.35 | **0.507 / 17.19** |
| **Cd** | 0.097 / 0.523 | 0.070 / 0.528 | **0.198 / 0.499** |
| **Cr** | 0.268 / 80.56 | 0.278 / 79.97 | **0.381 / 74.36** |
| **Ni** | 0.496 / 22.30 | 0.507 / 22.11 | **0.527 / 21.65** |
| **Zn** | 0.262 / 48.61 | 0.272 / 48.21 | **0.307 / 47.32** |
| **Cu** | 0.256 / 20.35 | 0.310 / 19.75 | **0.334 / 19.49** |

**Mechanistic Insight:** Compared to unregularized single-target `RF_Default_Raw`, joint multi-output RF improved CV $R^2$ on **5 of 6 metals** (`Pb`, `Cr`, `Ni`, `Zn`, `Cu`) — not because of strong within-region inter-metal covariance (Stage 2 showed `|ρ| ≤ 0.11`), but because requiring each tree split to reduce variance across 6 scaled metals simultaneously acts as an **implicit variance regularizer** against single-metal noise! Nevertheless, directly regularized single-target `RF_Leaf5_Sqrt_Raw` outperformed default multi-output RF across **all 6 metals**.

### 4.2 Feature-Set Ablation & Spatial LORO CV (`rf_feature_ablation.csv`)
- **Interesting contrast with Stage 7 OLS:** Whereas linear OLS improved when dropping `latitude`/`longitude` (`F_soil_region_ablation`), `RF_Leaf5_Sqrt_Log1p` performed slightly better on `F_full_primary` than `F_soil_region_ablation` across all 6 predictive metals (e.g., `Pb` `0.490` vs. `0.430`, `Ni` `0.486` vs. `0.449`, `Cr` `0.344` vs. `0.317`). Because `max_features="sqrt"` samples a small feature subset at each split, keeping `latitude` and `longitude` provides additional continuous spatial splitters alongside the 5 one-hot `region_cluster` indicators.
- **`F_soil_only_ablation` & `LORO_5` Spatial CV:** Without spatial context, RF CV $R^2$ drops to `-0.141` to `-0.003` (with weak positive Spearman $\rho$ surviving for `Ni = +0.246` and `Cu = +0.143`), and under LORO spatial CV all RF variants yield negative pooled OOF $R^2$ (`-0.096` to `-0.572`), confirming that nonlinear RF cannot recover unobserved regional industrial baselines from soil chemistry alone.

---

## 5. Validation Plots & Error Behavior Analysis

### 5.1 Out-of-Fold Observed vs. Predicted Concentrations
![RF OOF Actual vs Predicted](figures/stage8_random_forest/01_rf_oof_actual_vs_predicted.png)

**Observation:** Predictions form distinct horizontal regional tiers matching Tamil Nadu's 5 regional clusters (e.g., `Chennai_Ennore` Pb ~60–80 mg/kg, `Ranipet_Vellore` Cr ~160–240 mg/kg, `Salem_Dharmapuri` Ni ~65–95 mg/kg, `Coimbatore_Tiruppur` Zn ~120–165 and Cu ~60–85 mg/kg). Within each region, predicted spread is considerably narrower than observed spread, causing extreme high-concentration samples to sit far below the 1:1 line. For Arsenic (`As`), predictions collapse into a narrow band (`4.0–6.5 mg/kg`) regardless of observed concentration (`1.0–16.5 mg/kg`).

### 5.2 Out-of-Fold Residual Diagnostics
![RF OOF Residuals](figures/stage8_random_forest/02_rf_oof_residuals.png)

**Quantitative Hotspot Under-Prediction Bias (`rf_error_analysis.json`, `RF_Leaf5_Sqrt_Raw`):**

| Metal | Overall Mean Bias | Top-10% Threshold (`p90`) | Top-10% Mean Bias (`Obs − Pred`) | Top-10% MAE | Lower-90% MAE | Largest Single OOF Error (`sample_id`) |
|---|---:|---:|---:|---:|---:|---|
| **Pb** | -0.22 | 74.66 | **+30.87** | 31.14 | 10.61 | `TN_SOIL_0419`: obs `148.59`, pred `68.47` (`+80.12`) |
| **Cd** | -0.003 | 1.367 | **+1.016** | 1.017 | 0.266 | `TN_SOIL_0154`: obs `4.430`, pred `1.244` (`+3.186`) |
| **Cr** | -0.30 | 233.22 | **+149.91** | 149.91 | 36.38 | `TN_SOIL_0142`: obs `896.82`, pred `204.50` (`+692.32`) |
| **Ni** | -0.005 | 90.25 | **+42.17** | 42.17 | 12.48 | `TN_SOIL_0357`: obs `187.63`, pred `84.76` (`+102.87`) |
| **Zn** | +0.06 | 158.26 | **+90.72** | 90.72 | 27.95 | `TN_SOIL_0100`: obs `492.45`, pred `123.55` (`+368.90`) |
| **Cu** | -0.12 | 79.77 | **+38.08** | 38.08 | 11.74 | `TN_SOIL_0016`: obs `159.73`, pred `68.96` (`+90.78`) |
| **As** | -0.02 | 8.42 | **+6.48** | 6.48 | 1.54 | `TN_SOIL_0424`: obs `16.19`, pred `4.91` (`+11.28`) |

**Error Behavior Interpretation:**
1. **Unbiased on average, systematically conservative on hotspots:** Overall bias is near zero (`-0.30` to `+0.06 mg/kg`), yet every single metal shows 3×–4× higher MAE and severe positive bias (under-prediction) in the top 10% tail. This is an expected consequence of both tree-leaf averaging (RF cannot extrapolate beyond leaf means) and the absence of localized point-source pollution covariates (e.g., distance to tanneries, industrial effluent channels, or bedrock geology).
2. **Pronounced regional heteroscedasticity:** MAE scales directly with regional mean concentration (e.g., `Pb` MAE is `26.52 mg/kg` in `Chennai_Ennore` vs. `8.08 mg/kg` in `Cauvery_Delta`; `Cr` MAE is `72.99 mg/kg` in `Ranipet_Vellore` vs. `19.32 mg/kg` in `Cauvery_Delta`).

### 5.3 Comparison Against Stage 7 Baselines & Fold Stability
![RF vs Stage 7 Baselines](figures/stage8_random_forest/03_rf_vs_stage7_baselines.png)
![RF CV Fold Stability](figures/stage8_random_forest/04_rf_cv_fold_stability.png)

**Observations:**
- **Figure 3:** Regularized RF (`RF_Leaf5_Sqrt_Raw` / `Log1p`) vastly outperforms `DecisionTree_Shallow_d4` and unregularized `RF_Default_Raw` across every metal, surpasses Stage 7 OLS on `Pb` ($R^2 = 0.507$ vs. `0.499`) and `Zn` ($R^2 = 0.307$ vs. `0.291`; MAE `33.61` vs. `33.96`), and closely rivals OLS on `Cr`, `Cd`, `Ni`, and `Cu`.
- **Figure 4:** Regularizing leaf size and feature subsampling substantially tightens fold-to-fold $R^2$ dispersion across all 7 metals (eliminating `RF_Default_Raw`'s negative fold dips on `Cd` and `Cu`). Notice Fold 1 on `Cr` (`R² = 0.277` vs. `0.377–0.438` on Folds 2–5), reflecting the single-point RMSE leverage of `TN_SOIL_0142` (`Cr = 896.82 mg/kg`).

---

## 6. Key Stage 8 Conclusions

1. **Random Forest Is Competitive, Not Automatically Superior to Linear Models:** Unregularized default RF (`min_samples_leaf=1`) overfits small-sample noise (`train R² ≈ 0.90`) and actually trails Stage 7 Linear Regression. Regularized RF (`min_samples_leaf=5, max_features="sqrt"`) eliminates most of this overfitting, edges past OLS on `Pb` and `Zn`, and closely matches OLS on `Cr`, `Cd`, `Ni`, and `Cu`.
2. **Strong Motivation for Stage 9 (Additional Model Families):** Because regularized linear structure is already strong on this dataset (`n = 313`) while RF shows modest nonlinear gains on `Pb` and `Zn`, Stage 9 should compare **regularized linear models (Ridge, Lasso, ElasticNet, Huber)**, **tree ensembles (Extra Trees, Gradient Boosting / HistGradientBoosting, XGBoost / LightGBM if available)**, and **kernel/distance/neural models (SVR, KNN, MLP)** on the exact same 5-fold CV split.
3. **Persistent Predictability Limits on `As` & Hotspots:** Even nonlinear Random Forest cannot beat `Dummy_Mean` on `arsenic_mg_kg` (`R² = -0.070`), and extreme hotspots remain under-predicted across all metals due to unmeasured local point-source drivers.
