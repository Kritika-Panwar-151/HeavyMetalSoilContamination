# Stage 9: Multi-Model Experimentation Report

**Project:** Machine Learning for Heavy Metal Soil Contamination Prediction  
**Stage:** 9 — Systematic Comparison Across Diverse ML Model Families  
**Data Partition Used:** `data/splits/train_dev.csv` ONLY (`n = 313` for Pb, Cd, Cr, Ni, Zn, Cu; `n = 305` valid for As)  
**Final Unseen Test Set (`test_holdout.csv`):** **Locked / Not Accessed (`include_test=False`)**  
**Experiment Script:** `src/stage9_multi_model.py`  
**Structured Outputs Directory:** `experiments/stage9_multi_model/`  
**Evaluation Figures Directory:** `reports/figures/stage9_multi_model/`

> **Methodological Scope:** All 9 model families (18 configurations: Raw & Log1p targets) were evaluated under identical 5-fold `StratifiedKFold` CV (`random_state=42`, stratified by `region_cluster`) with independent per-fold preprocessing strictly on `train_dev.csv`. No hyperparameter grid search or test-set evaluation was performed. Because different metrics (`R²`/`RMSE` vs. `MAE`/`MedAE` vs. `Spearman ρ`) reflect different error priorities on right-skewed environmental data, all metrics are reported together without claiming a single universal winner where metrics diverge.

---

## 1. Dataset Characteristics & Model Suitability Assessment

With **`n = 313` development samples (~250 training rows per CV fold)**, `10` raw input features (`14–17` after encoding), strong regional shifts ($\eta^2_H = 0.315–0.586$ on 6 metals), subtle within-region `soc_pct` signal, and strongly right-skewed targets (`skew = +1.39` to `+2.43`), **variance control and tail robustness** are critical:

| Model Family | Stage 6 Preprocessor | Configuration Evaluated (No Grid Tuning) | Suitability Rationale for *n* = 313 |
|---|---|---|---|
| **`Ridge`** | `linear_regularized` (`log1p` on EC/SOC + `StandardScaler` + OHE) | `Ridge(alpha=10.0)` | Strong L2 shrinkage damps noisy within-region predictors (`lat/lon`, `land_use`, `pH`, `EC`) with low variance. |
| **`Huber`** | `linear_regularized` | `HuberRegressor(alpha=1.0, epsilon=1.35, max_iter=1000)` | Combines L2 regularization with linear-tail Huber loss — tailored for heavy-tailed hotspots (e.g., `Cr = 896.8 mg/kg`). |
| **`RandomForest`** | `tree` (median imputer, no scaling, OHE) | `RandomForestRegressor(n_estimators=300, min_samples_leaf=5, max_features='sqrt', random_state=42)` | Stage 8 primary tree-bagging anchor; `min_samples_leaf=5` limits small-sample overfitting. |
| **`ExtraTrees`** | `tree` | `ExtraTreesRegressor(n_estimators=300, min_samples_leaf=5, max_features='sqrt', random_state=42)` | Randomized split thresholds further reduce split variance relative to Random Forest on small noisy datasets. |
| **`GradientBoosting`** | `tree` | `GradientBoostingRegressor(n_estimators=100, lr=0.05, max_depth=3, min_samples_leaf=5, subsample=0.8, random_state=42)` | Shallow stochastic boosting captures smooth region × soil interactions (e.g., `soc_pct` on `Ni`). |
| **`HistGradientBoosting`** | `tree` | `HistGradientBoostingRegressor(max_iter=100, lr=0.05, max_depth=4, min_samples_leaf=10, l2_regularization=1.0, random_state=42)` | Modern LightGBM-style histogram boosting built natively into `scikit-learn 1.8.0`. |
| **`XGBoost`** (`v3.2.0`) | `tree` | `XGBRegressor(n_estimators=100, lr=0.05, max_depth=3, min_child_weight=5, subsample=0.8, colsample_bytree=0.8, reg_lambda=2.0, random_state=42)` | L2-regularized shallow gradient boosting with column/row subsampling suited for small tabular datasets. |
| **`SVR_RBF`** | `distance_kernel_nn` (`log1p` on EC/SOC + `RobustScaler` + OHE) + fold-fitted target `StandardScaler` | `SVR(kernel='rbf', C=1.0, epsilon=0.1, gamma='scale')` | Nonlinear kernel regression; fold-fitted target scaling guarantees fair `C`/`epsilon` across >200× target scale gaps (`Cd` vs. `Cr`). |
| **`KNN`** | `distance_kernel_nn` | `KNeighborsRegressor(n_neighbors=9, weights='distance', p=2)` | Non-parametric local neighborhood benchmark; vulnerable to distance dilution if many features are noisy. |

Each of the 9 families was evaluated on **both raw `mg/kg` targets and `log1p`-transformed targets (`TransformedTargetRegressor`)**, with all predictions inverse-transformed back to `mg/kg` prior to scoring (`18` total configurations).

---

## 2. Aggregate Multi-Metric Comparison Across the 6 Predictive Metals (`Pb, Cd, Cr, Ni, Zn, Cu`)

*Note: `As` is excluded from the 6-metal aggregate mean and reported separately below because no model outperforms naive baselines on Arsenic.*

| Model Configuration | Family | Target Scale | 6-Metal Mean CV $R^2$ | 6-Metal Mean Train $R^2$ | Overfit Gap (Train − CV) | 6-Metal Mean MAE Reduction vs. Dummy (%) | 6-Metal Mean Spearman $\rho$ |
|---|---|---|---:|---:|---:|---:|---:|
| **`ExtraTrees_Raw`** | ExtraTrees | Raw | **0.381** | 0.534 | 0.152 | 25.4% | 0.585 |
| **`RandomForest_Raw`** | RandomForest | Raw | 0.376 | 0.621 | 0.246 | 24.7% | 0.590 |
| **`Ridge_Raw`** | Ridge | Raw | 0.374 | 0.434 | 0.059 | 24.3% | 0.597 |
| *Stage 7 `LinearRegression_Raw`* | *Baseline OLS* | *Raw* | *0.372* | *0.448* | *0.076* | *24.6%* | *0.598* |
| *Stage 7 `LinearRegression_Log1p`* | *Baseline OLS* | *Log1p* | *0.371* | *0.429* | *0.058* | *26.9%* | *0.601* |
| **`Huber_Log1p`** | Huber | Log1p | 0.366 | 0.417 | 0.051 | 26.8% | 0.599 |
| **`ExtraTrees_Log1p`** | ExtraTrees | Log1p | 0.366 | 0.489 | 0.124 | **26.9%** | 0.586 |
| **`Ridge_Log1p`** | Ridge | Log1p | 0.360 | 0.402 | **0.042** | 26.7% | **0.601** |
| **`RandomForest_Log1p`** | RandomForest | Log1p | 0.354 | 0.571 | 0.217 | 26.2% | 0.586 |
| `Huber_Raw` | Huber | Raw | 0.331 | 0.366 | 0.035 | 24.6% | 0.596 |
| `XGBoost_Log1p` | XGBoost | Log1p | 0.329 | 0.697 | 0.368 | 24.4% | 0.567 |
| `XGBoost_Raw` | XGBoost | Raw | 0.329 | 0.772 | 0.443 | 22.3% | 0.565 |
| `GradientBoosting_Log1p` | GradientBoosting | Log1p | 0.316 | 0.738 | 0.422 | 23.6% | 0.559 |
| `GradientBoosting_Raw` | GradientBoosting | Raw | 0.313 | 0.803 | 0.491 | 21.6% | 0.571 |
| `HistGradientBoosting_Log1p` | HistGB | Log1p | 0.307 | 0.763 | 0.457 | 22.9% | 0.564 |
| `HistGradientBoosting_Raw` | HistGB | Raw | 0.304 | 0.812 | 0.507 | 21.0% | 0.565 |
| `SVR_RBF_Raw` | SVR_RBF | Raw | 0.290 | 0.567 | 0.277 | 21.9% | 0.558 |
| `KNN_Raw` | KNN | Raw | 0.283 | 1.000 | 0.717 | 20.3% | 0.563 |
| `SVR_RBF_Log1p` | SVR_RBF | Log1p | 0.281 | 0.562 | 0.280 | 22.2% | 0.563 |
| `KNN_Log1p` | KNN | Log1p | 0.280 | 1.000 | 0.720 | 22.6% | 0.571 |

---

## 3. Metal-by-Metal Multi-Metric Leaders (`model_ranking_by_metal.csv`)

Notice how **no single model dominates every metal or every metric** — validating both our per-metal modeling strategy and the importance of multi-metric reporting:

| Metal | Best Stage 9 by CV $R^2$ | Best Stage 9 by CV RMSE (`mg/kg`) | Best Stage 9 by CV MAE (`mg/kg`) | Best Stage 9 by Spearman $\rho$ | vs. Stage 7 OLS / Stage 8 RF |
|---|---|---|---|---|---|
| **Pb** | `ExtraTrees_Raw` (**0.514**) | `ExtraTrees_Raw` (**17.06**) | `ExtraTrees_Log1p` (**12.32**) | `ExtraTrees_Log1p` (**0.618**) | Beats both OLS (`0.499` / `12.39`) & RF (`0.507` / `12.52`) across all 4 metrics. |
| **Cd** | `ExtraTrees_Log1p` (**0.210**) | `ExtraTrees_Raw` (**0.497**) | `ExtraTrees_Log1p` (**0.333**) | `ExtraTrees_Log1p` (**0.568**) | Beats OLS (`0.206` / `0.336`) & RF (`0.198` / `0.336`) across all 4 metrics. |
| **Cr** | `Huber_Log1p` (**0.394**) | `Ridge_Raw` (**73.77**) | `Huber_Log1p` (**44.62**) | `Ridge_Raw` (**0.738**) | Regularized linear (`Huber_Log1p` / `Ridge_Raw`) beats OLS (`0.388` / `44.89`) & RF (`0.381` / `46.79`). |
| **Ni** | `GradientBoosting_Raw` (**0.537**) | `GradientBoosting_Raw` (**21.44**) | `XGBoost_Log1p` (**14.67**) | `HistGradientBoosting_Raw` (**0.643**) | **Boosting dominates Ni** (XGBoost `0.535`, GB `0.537`), edging out OLS (`0.532`) & RF (`0.527`). |
| **Zn** | `RandomForest_Raw` / `ExtraTrees_Raw` (**0.307**) | `ExtraTrees_Raw` (**47.31**) | `ExtraTrees_Log1p` (**33.55**) | `Ridge_Log1p` (**0.501**) | Bagged trees (`ET`/`RF`) clearly beat OLS (`0.291` / `33.96`) on $R^2$, RMSE, and MAE. |
| **Cu** | `ExtraTrees_Raw` (**0.347**) | `Ridge_Raw` (**19.24**) | `ExtraTrees_Log1p` (**14.21**) | `Huber_Raw` (**0.590**) | Close tie with Stage 7 `LinearRegression_Raw` (`0.350`, `19.20`); `ExtraTrees_Log1p` leads MAE (`14.21` vs. `14.28`). |
| **As** | `ExtraTrees_Raw` (**-0.053**) | `ExtraTrees_Raw` (**2.79**) | `Huber_Raw` (**1.91**) | `Huber_Raw` (**0.121**) | **No model beats `Dummy_Mean` (`R² = -0.019`, RMSE = `2.75`)** or `Dummy_Median` (`MAE = 1.91`). |

*(Full fold-by-fold metrics across all 5 folds × 18 configs × 7 metals = 630 fold rows are stored in `experiments/stage9_multi_model/multi_model_fold_metrics.csv`.)*

---

## 4. Visual Multi-Model Evaluation & Diagnostic Interpretation

### 4.1 Cross-Family CV $R^2$ and MAE-Reduction Heatmaps
![CV R2 Heatmap](figures/stage9_multi_model/01_cv_r2_heatmap_models_x_metals.png)
![CV MAE Reduction Heatmap](figures/stage9_multi_model/02_cv_mae_reduction_heatmap.png)

**Observations:**
- Comparing Figure 1 ($R^2$) and Figure 2 (% MAE reduction vs. `Dummy_Mean`) immediately exposes the **metric-dependent target-scale trade-off**:
  - **Raw-target models** (`ExtraTrees_Raw`, `RandomForest_Raw`, `Ridge_Raw`) lead the **CV $R^2$ / RMSE** leaderboard (`0.374–0.381` 6-metal mean $R^2$).
  - **`Log1p`-target models** (`ExtraTrees_Log1p`, `LinearRegression_Log1p`, `Huber_Log1p`, `Ridge_Log1p`, `RandomForest_Log1p`) dominate the **CV MAE** leaderboard (`26.2%–26.9%` mean MAE reduction vs. `24.3%–25.4%` for Raw-target counterparts!).
- Across all 18 candidate models, `As` remains in negative $R^2$ (`-0.053` to `-0.227`), proving that non-predictability of Arsenic is a fundamental dataset/feature-information limitation rather than an algorithm limitation.

### 4.2 Multi-Metric Trade-Off Frontier (`R²` vs. `MAE`)
![R2 vs MAE Tradeoff](figures/stage9_multi_model/03_r2_vs_mae_tradeoff_by_metal.png)

**Observation:** Plotting CV $R^2$ against inverted CV MAE reveals clear metal-specific Pareto winners: `Huber_Log1p` sits uniquely in the strict top-right corner for `Cr`; `ExtraTrees_Log1p` sits uniquely in the strict top-right corner for `Cd`; `ExtraTrees_Raw`/`Log1p` lead `Pb` and `Zn`; and `GradientBoosting_Raw`/`XGBoost_Log1p` lead `Ni` alongside `LinearRegression_Log1p`.

### 4.3 Bias–Variance Profile Across All Model Families
![Bias Variance Profile](figures/stage9_multi_model/04_overfitting_train_vs_cv_r2.png)

**Observation:** This diagnostic explains *why* untuned boosting (`XGBoost`, `GradientBoosting`, `HistGradientBoosting`), `SVR_RBF`, and `KNN` trailed `ExtraTrees`, `RandomForest`, `Ridge`, and `Huber` on 6-metal average:
- **Low-variance linear & randomized-tree models (`Ridge`, `Huber`, `ExtraTrees`, regularized `RandomForest`)** maintain tight train–CV gaps (`0.04–0.25` $R^2$) and generalize best on *n* = 250 training rows per fold.
- **All three boosting families** show large train–CV gaps (`train R² = 0.70–0.81` vs. `CV R² = 0.30–0.33`, gap `0.37–0.51`) — indicating they still overfit noisy within-region features on `Cd`, `Cr`, `Zn`, and `Cu`, even though they achieve the highest accuracy on `Ni` (where within-region `soc_pct` signal is strongest).
- **`KNN` (`train R² = 1.000`, `CV R² = 0.28`) and `SVR_RBF` (`CV R² = 0.28–0.29`)** suffer from isotropic distance/kernel dilution across the 10+ weakly informative soil/land-use dimensions.

---

## 5. Promising Model Families Recommended for Subsequent Stages

Based strictly on 5-fold CV performance, metric diversity, and mechanistic fit (no test-set peeking):

1. **Top Tier — Core Candidates for Feature Engineering (Stage 10), Hyperparameter Tuning (Stage 11) & Ensembling (Stage 13):**
   - **`ExtraTreesRegressor` (Raw & Log1p):** Highest 6-metal mean CV $R^2$ (`0.381`), highest 6-metal mean MAE reduction (`26.9%`), and #1 on `Pb`, `Cd`, `Zn` (tie), and `Cu` (MAE).
   - **`RandomForestRegressor` (Raw & Log1p):** Strong #2 overall CV $R^2$ (`0.376`) and co-#1 on `Zn` (`0.307`), with clear room to tune `max_features`, `min_samples_leaf`, and `max_depth`.
   - **`Ridge` & `HuberRegressor` (Raw & Log1p):** Tightest generalization gap (`0.04–0.06`), #1 on `Cr` (`Huber_Log1p` $R^2 = 0.394$, MAE `44.62`; `Ridge_Raw` RMSE `73.77`), #1 overall Spearman $\rho$ (`Ridge_Log1p = 0.601`), and ideal low-variance linear anchors for ensembles.
   - **`XGBoost` & `GradientBoosting` (Raw & Log1p):** #1 family on `Ni` ($R^2 = 0.537$, MAE `14.67`), with high upside in Stage 11 once stronger small-sample regularization (`max_depth=2`, lower `n_estimators`, higher `reg_lambda`/`reg_alpha`/`min_child_weight`) tames their `0.37–0.49` overfitting gap.
2. **Secondary / Conditional Candidates:**
   - **`SVR_RBF`:** Currently diluted by uninformative features (`CV R² = 0.290`), but worth testing after Stage 10 feature-set refinement (`F_soil_region` / feature pruning) and kernel hyperparameter (`C`, `gamma`, `epsilon`) tuning in Stage 11.
   - **`KNN` & `HistGradientBoosting`:** Lowest priority on *n* = 313 (`KNN` suffers from 17D distance dilution; `HistGradientBoosting` is outperformed by `XGBoost` and `GradientBoosting` at small *n* because histogram binning loses split resolution below ~500 rows).
3. **Important Finding on `arsenic_mg_kg`:** Across all 11 model families tested in Stages 7–9, none outperforms `Dummy_Mean`/`Dummy_Median`. Unless Stage 10 feature engineering uncovers a nonlinear interaction, `As` should be transparently documented as a **non-predictable target** under the available covariates rather than forcing a noisy model.
