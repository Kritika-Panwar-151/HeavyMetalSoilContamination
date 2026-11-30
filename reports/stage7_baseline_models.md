# Stage 7: Baseline Model Experiments Report

**Project:** Machine Learning for Heavy Metal Soil Contamination Prediction  
**Stage:** 7 — Baseline Model Experiments  
**Data Partition Used:** `data/splits/train_dev.csv` ONLY (`n = 313` for Pb, Cd, Cr, Ni, Zn, Cu; `n = 305` valid for As)  
**Final Unseen Test Set (`test_holdout.csv`):** **Locked / Not Accessed (`include_test=False`)**  
**Experiment Script:** `src/stage7_baselines.py` (using shared `src/evaluation.py` and `src/stage6_preprocessing.py`)  
**Logged Artifacts:**  
- `experiments/stage7_baselines/baseline_cv_results.csv`  
- `experiments/stage7_baselines/baseline_feature_ablation.csv`  
- `experiments/stage7_baselines/baseline_loro_spatial_cv.csv`  
- `experiments/stage7_baselines/experiment_config.json`

---

## 1. Experimental Setup & Baseline Configurations

- **Validation Protocol (Primary):** 5-fold `StratifiedKFold` stratified by `region_cluster` (`shuffle=True, random_state=42`) strictly inside the 70% development set. Preprocessing was fitted independently inside every training fold.
- **Diagnostic Spatial Protocol:** 5-fold `LeaveOneGroupOut` (LORO) grouped by `region_cluster` strictly inside the 70% development set.
- **Metrics Scale:** All metrics (`RMSE`, `MAE`, `R²`, `MedAE`, `Spearman ρ`) were computed strictly on the **original physical `mg/kg` scale** (log-target predictions were back-transformed via `expm1` prior to scoring).
- **Baseline Models Evaluated (No Advanced Models, No Extensive Tuning):**
  1. `Dummy_Mean` — `DummyRegressor(strategy="mean")` (`tree` preprocessor)
  2. `Dummy_Median` — `DummyRegressor(strategy="median")` (`tree` preprocessor)
  3. `LinearRegression_Raw` — `LinearRegression()` (`linear_ols` full-rank preprocessor: median imputation, `log1p` on `EC`/`SOC`, `sand_pct` dropped, `StandardScaler`, `OHE(drop="first")`)
  4. `LinearRegression_Log1p` — `TransformedTargetRegressor(LinearRegression(), func=log1p, inverse_func=expm1)` (`linear_ols` preprocessor)
  5. `DecisionTree_Default` — `DecisionTreeRegressor(random_state=42)` (`tree` preprocessor)
  6. `DecisionTree_Shallow_d4` — `DecisionTreeRegressor(max_depth=4, min_samples_leaf=5, random_state=42)` (`tree` preprocessor)

---

## 2. Primary Baseline Comparison Tables (`F_full_primary`, 5-Fold Stratified CV)

### 2.1 Mean CV $R^2$ (Higher Is Better; ± SD Across 5 Folds)

| Baseline Model | Pb (`n=313`) | Cd (`n=313`) | Cr (`n=313`) | Ni (`n=313`) | Zn (`n=313`) | Cu (`n=313`) | As (`n=305`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Dummy_Mean` | -0.008 ± 0.010 | -0.003 ± 0.003 | -0.010 ± 0.006 | -0.002 ± 0.002 | -0.004 ± 0.004 | -0.041 ± 0.053 | **-0.019 ± 0.020** |
| `Dummy_Median` | -0.092 ± 0.049 | -0.083 ± 0.044 | -0.101 ± 0.045 | -0.128 ± 0.060 | -0.092 ± 0.034 | -0.073 ± 0.071 | -0.097 ± 0.098 |
| `LinearRegression_Raw` | **0.499 ± 0.078** | 0.180 ± 0.122 | 0.385 ± 0.069 | 0.525 ± 0.054 | **0.291 ± 0.090** | **0.350 ± 0.094** | -0.080 ± 0.106 |
| `LinearRegression_Log1p` | 0.488 ± 0.059 | **0.206 ± 0.084** | **0.388 ± 0.095** | **0.532 ± 0.074** | 0.275 ± 0.100 | 0.340 ± 0.104 | -0.088 ± 0.041 |
| `DecisionTree_Default` | 0.004 ± 0.193 | -0.769 ± 1.002 | -0.187 ± 0.257 | 0.034 ± 0.263 | -0.310 ± 0.277 | -0.334 ± 0.573 | -1.342 ± 1.103 |
| `DecisionTree_Shallow_d4` | 0.324 ± 0.157 | -0.048 ± 0.301 | 0.115 ± 0.121 | 0.440 ± 0.066 | 0.168 ± 0.163 | 0.155 ± 0.144 | -0.410 ± 0.184 |

### 2.2 Mean CV RMSE in `mg/kg` (Lower Is Better)

| Baseline Model | Pb | Cd | Cr | Ni | Zn | Cu | As |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Dummy_Mean` | 24.60 | 0.564 | 94.42 | 31.42 | 56.61 | 24.39 | **2.75** |
| `Dummy_Median` | 25.63 | 0.583 | 98.77 | 33.25 | 58.94 | 24.84 | 2.85 |
| `LinearRegression_Raw` | **17.31** | 0.503 | **73.99** | 21.64 | **47.79** | **19.20** | 2.82 |
| `LinearRegression_Log1p` | 17.56 | **0.498** | 74.08 | **21.51** | 48.38 | 19.37 | 2.84 |
| `DecisionTree_Default` | 24.42 | 0.677 | 101.09 | 30.23 | 63.44 | 26.64 | 4.03 |
| `DecisionTree_Shallow_d4` | 20.08 | 0.553 | 87.57 | 23.39 | 51.31 | 21.88 | 3.20 |

### 2.3 Mean CV MAE in `mg/kg` (Lower Is Better) & Mean CV Spearman $\rho$

| Baseline Model | Pb (MAE / $\rho$) | Cd (MAE / $\rho$) | Cr (MAE / $\rho$) | Ni (MAE / $\rho$) | Zn (MAE / $\rho$) | Cu (MAE / $\rho$) | As (MAE / $\rho$) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Dummy_Mean` | 18.29 / — | 0.401 / — | 69.67 / — | 23.30 / — | 41.32 / — | 18.42 / — | 2.01 / — |
| `Dummy_Median` | 17.14 / — | 0.379 / — | 65.62 / — | 21.81 / — | 39.19 / — | 17.95 / — | **1.91** / — |
| `LinearRegression_Raw` | 12.65 / 0.604 | 0.349 / 0.542 | 47.72 / **0.739** | 15.34 / 0.639 | 34.45 / 0.484 | 14.44 / 0.580 | 2.02 / 0.078 |
| `LinearRegression_Log1p` | **12.39** / **0.604** | **0.336** / **0.547** | **44.89** / 0.737 | **14.70** / **0.642** | **33.96** / **0.489** | **14.28** / **0.586** | 1.93 / **0.089** |
| `DecisionTree_Default` | 17.92 / 0.395 | 0.472 / 0.311 | 65.18 / 0.546 | 19.94 / 0.563 | 46.46 / 0.328 | 19.37 / 0.423 | 2.94 / -0.003 |
| `DecisionTree_Shallow_d4` | 14.42 / 0.554 | 0.378 / 0.503 | 54.42 / 0.659 | 16.39 / 0.613 | 35.96 / 0.473 | 16.49 / 0.495 | 2.32 / -0.025 |

### 2.4 Overfitting Diagnostics (Mean Training-Fold $R^2$ vs. Mean CV $R^2$)

| Baseline Model | Pb (Train / CV) | Cd (Train / CV) | Cr (Train / CV) | Ni (Train / CV) | Zn (Train / CV) | Cu (Train / CV) | As (Train / CV) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `LinearRegression_Raw` | 0.564 / 0.499 | 0.310 / 0.180 | 0.433 / 0.385 | 0.575 / 0.525 | 0.355 / 0.291 | 0.451 / 0.350 | 0.044 / -0.080 |
| `LinearRegression_Log1p` | 0.544 / 0.488 | 0.302 / 0.206 | 0.411 / 0.388 | 0.568 / 0.532 | 0.321 / 0.275 | 0.427 / 0.340 | 0.010 / -0.088 |
| `DecisionTree_Default` | 1.000 / 0.004 | 1.000 / -0.769 | 1.000 / -0.187 | 1.000 / 0.034 | 1.000 / -0.310 | 1.000 / -0.334 | 1.000 / -1.342 |
| `DecisionTree_Shallow_d4` | 0.683 / 0.324 | 0.530 / -0.048 | 0.601 / 0.115 | 0.722 / 0.440 | 0.531 / 0.168 | 0.578 / 0.155 | 0.238 / -0.410 |

---

## 3. Diagnostic Feature-Set Ablation & Spatial LORO Baselines (`train_dev` Only)

### 3.1 Feature-Set Ablation — Best Linear Baseline (`LinearRegression_Raw` / `Log1p`) Mean CV $R^2$

| Feature Set (5-Fold Stratified CV) | Pb | Cd | Cr | Ni | Zn | Cu | As |
|---|---:|---:|---:|---:|---:|---:|---:|
| `F_full_primary` (10 features: Soil + Land Use + Region + Lat/Lon) | 0.499 *(Raw)* | **0.206** *(Log1p)* | **0.388** *(Log1p)* | 0.532 *(Log1p)* | 0.291 *(Raw)* | 0.350 *(Raw)* | -0.080 *(Raw)* |
| `F_soil_region_ablation` (8 features: Soil + Land Use + Region, **no Lat/Lon**) | **0.512** *(Raw)* | 0.202 *(Log1p)* | 0.386 *(Log1p)* | **0.542** *(Log1p)* | **0.308** *(Raw)* | **0.361** *(Raw)* | -0.069 *(Raw)* |
| `F_soil_only_ablation` (7 features: Soil + Land Use, **no spatial features**) | -0.042 *(Raw)* | -0.052 *(Log1p)* | -0.018 *(Raw)* | **+0.021** *(Raw)* | -0.056 *(Raw)* | -0.018 *(Raw)* | -0.066 *(Raw)* |

### 3.2 Out-of-Region Spatial CV (`LORO_5`, `F_soil_only_ablation`, `train_dev` Only)

| Metric (Best Baseline Under LORO) | Pb | Cd | Cr | Ni | Zn | Cu | As |
|---|---:|---:|---:|---:|---:|---:|---:|
| Pooled OOF $R^2$ (`Dummy_Mean`) | -0.278 | -0.161 | -0.242 | -0.252 | -0.221 | -0.264 | -0.012 |
| Pooled OOF $R^2$ (`LinearRegression_Log1p`) | -0.284 | -0.147 | -0.280 | -0.226 | -0.256 | -0.225 | -0.095 |
| Mean Fold Spearman $\rho$ (`LinearRegression_Log1p` / `Raw`) | -0.044 | +0.112 | +0.139 | **+0.172** | +0.004 | **+0.186** | -0.164 |

---

## 4. What the Baseline Results Tell Us About the Dataset and Prediction Task

1. **Strong Real Predictive Signal Exists for 6 of 7 Metals (Within-Region):**
   - Even simple unregularized `LinearRegression` substantially beats both `Dummy_Mean` and `Dummy_Median` on `Ni` ($R^2 = 0.532$), `Pb` ($R^2 = 0.499$), `Cr` ($R^2 = 0.388$, Spearman $\rho = 0.739$), `Cu` ($R^2 = 0.350$), `Zn` ($R^2 = 0.291$), and `Cd` ($R^2 = 0.206$), reducing RMSE by 11%–32% and MAE by 16%–36% relative to `Dummy_Mean`.
   - Notice `Cr`'s striking gap between high rank accuracy ($\rho = 0.739$) and moderate $R^2 = 0.388$: this reflects heavy upper-tail skew and single-point leverage (such as extreme Ranipet Cr values).
2. **`arsenic_mg_kg` Cannot Beat a Naive Constant Baseline:**
   - Every linear and tree baseline performs **worse** than `Dummy_Mean` (`RMSE = 2.75`, $R^2 = -0.019$) and `Dummy_Median` (`MAE = 1.91`) on Arsenic (`LinearRegression_Raw` $R^2 = -0.080$, `DecisionTree_Shallow_d4` $R^2 = -0.410$). This directly confirms our Stage 2 EDA finding that Arsenic lacks both regional differentiation and monotonic soil-property signal. We will test whether nonlinear algorithms uncover any hidden interaction in Stages 8–9, while staying prepared to report honest non-predictability if none exists.
3. **`log1p` Target Modeling Consistently Improves MAE & Eliminates Negative Predictions:**
   - Across all 7 metals, `LinearRegression_Log1p` achieves lower MAE and MedAE than `LinearRegression_Raw` (e.g., `Cr` MAE `44.89` vs. `47.72`, `Cr` MedAE `25.42` vs. `33.47`; `Ni` MAE `14.70` vs. `15.34`), and guarantees physically non-negative predictions (`0` negative OOF predictions, whereas `LinearRegression_Raw` produced `1` negative OOF prediction on `Cr`). Meanwhile, `LinearRegression_Raw` retains a slight RMSE edge on `Pb`, `Zn`, and `Cu` because `expm1(E[log(1+y)])` targets the conditional median rather than the arithmetic mean.
4. **Severe Variance of Single Decision Trees Motivates Ensemble & Regularized Methods:**
   - `DecisionTree_Default` memorizes every training fold (`train R² = 1.000`) and collapses in CV (`R² = -1.342` to `+0.034`). Even `DecisionTree_Shallow_d4` still exhibits a large train–CV gap (`0.25–0.58` $R^2$) and underperforms `LinearRegression` on every metal. This confirms that variance reduction (Random Forest in Stage 8; regularized linear, boosting, and kernel models in Stage 9) is essential on *n* = 313.
5. **Removing Raw Coordinates Improves Linear Baseline Generalization (`F_soil_region` > `F_full`):**
   - Dropping `latitude` and `longitude` while retaining `region_cluster` (`F_soil_region_ablation`) improves Linear Regression CV $R^2$ on **Pb (`0.499 → 0.512`), Ni (`0.532 → 0.542`), Zn (`0.291 → 0.308`), and Cu (`0.350 → 0.361`)** and ties on `Cr`/`Cd`, directly validating our Stage 2 discovery that within-region Moran's *I* ≈ 0 and raw coordinates add within-region noise/clamping variance.
6. **Spatial Context Drives Absolute Prediction; Soil Chemistry Drives Weak Relative Ranking:**
   - Under `F_soil_only_ablation`, baseline $R^2$ drops to near zero (`-0.066` to `+0.021`), and under LORO spatial CV all models yield negative $R^2$ because unseen Tamil Nadu regions have vastly shifted contamination baselines. However, positive within-region Spearman $\rho$ persists under LORO for `Cu` (`+0.186`), `Ni` (`+0.172`), `Cr` (`+0.139`), and `Cd` (`+0.112`), reflecting modest transferable soil-retention ranking (e.g., via `soc_pct`).

---

## 5. Benchmark Targets for Stage 8 (Random Forest) & Beyond

To demonstrate genuine improvement over these Stage 7 baselines on the exact same 5-fold Stratified CV (`train_dev`), subsequent models must beat:
- **Pb:** $R^2 > 0.499$ (`0.512` on `F_soil_region`), RMSE < `17.31`, MAE < `12.39 mg/kg`
- **Cd:** $R^2 > 0.206$, RMSE < `0.498`, MAE < `0.336 mg/kg`
- **Cr:** $R^2 > 0.388$, RMSE < `73.99`, MAE < `44.89 mg/kg`
- **Ni:** $R^2 > 0.532$ (`0.542` on `F_soil_region`), RMSE < `21.51`, MAE < `14.70 mg/kg`
- **Zn:** $R^2 > 0.291$ (`0.308` on `F_soil_region`), RMSE < `47.79`, MAE < `33.96 mg/kg`
- **Cu:** $R^2 > 0.350$ (`0.361` on `F_soil_region`), RMSE < `19.20`, MAE < `14.28 mg/kg`
- **As:** $R^2 > -0.019$ (`Dummy_Mean`), RMSE < `2.75`, MAE < `1.91 mg/kg` (`Dummy_Median`)
