# Stage 11: Hyperparameter Optimization Report

**Project:** Machine Learning for Heavy Metal Soil Contamination Prediction  
**Stage:** 11 — Systematic Hyperparameter Optimization  
**Data Partition Used:** `data/splits/train_dev.csv` ONLY (`n = 313` for Pb, Cd, Cr, Ni, Zn, Cu; `n = 305` valid for As)  
**Final Unseen Test Set (`test_holdout.csv`):** **Locked / Not Accessed (`include_test=False`; SHA-256 verified unmodified)**  
**Tuning Script:** [`src/stage11_hyperparameter_tuning.py`](../src/stage11_hyperparameter_tuning.py)  
**Structured Artifacts Directory:** `experiments/stage11_hyperparameter_tuning/`  
**Evaluation Figures Directory:** `reports/figures/stage11_hyperparameter_tuning/`

> **Methodological & Anti-Overfitting Compliance:** All searches were executed strictly on `train_dev.csv` using the exact 5-fold `StratifiedKFold` CV (`random_state=42`, stratified by `region_cluster`) with independent per-fold preprocessing and feature engineering. No hyperparameter decisions used `test_holdout.csv`. To guard against small-sample hyperparameter search overfitting (`n = 313`), we paired 5-fold `GridSearchCV`/`RandomizedSearchCV` with (a) fold-by-fold consistency checks (`folds_improved / 5`), (b) train–CV overfitting gap tracking, and (c) a strict **5×4 Nested Cross-Validation audit** quantifying hyperparameter selection optimism.

---

## 1. Selected Promising Models & Search Spaces (Tasks 1–8)

Building on Stages 9–10, we tuned all **7 diverse model families** across both **`Raw`** and **`Log1p`** target formulations (`14` configurations × `7` metals) primarily on **`FE1b_Prune_Coords_And_LandUse`** (Stage 10 primary default), plus targeted FE-conditioned tuning on **`FE8_Pruned_SoilRegion_Plus_Chem`** (`ExtraTrees`, `Huber_Log1p`, `GradientBoosting_Raw`) and **`FE0_Baseline_F_full`** (`RandomForest`, `XGBoost`).

- **Scoring & Refit Metric:** Searches logged `r2`, `neg_root_mean_squared_error`, and `neg_mean_absolute_error` strictly on the **original physical `mg/kg` scale** (via `TransformedTargetRegressor` inverse transform for `Log1p` models), refitting on **`r2`** to match the scale-independent cross-metal primary evaluation metric.
- **Search Strategy & Computational Budget (`search_space_configs.json`):**

| Model Family | Search Strategy | Candidates / Configs | Search Space (Regularization-Focused for *n* = 250/fold) | Untuned Stage 9/10 Anchor |
|---|---|---|---|---|
| **`Ridge`** (`Raw`, `Log1p`) | Exact `GridSearchCV` | `11` | `alpha` ∈ `[0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 40.0, 80.0, 150.0, 300.0]` | `alpha=10.0` |
| **`Huber`** (`Raw`, `Log1p`) | Exact `GridSearchCV` | `42` | `alpha` ∈ `[0.01, 0.1, 0.5, 1.0, 5.0, 15.0, 40.0]`, `epsilon` ∈ `[1.1, 1.25, 1.35, 1.5, 1.75, 2.0]` (`max_iter=3000`) | `alpha=1.0, epsilon=1.35` |
| **`ExtraTrees`** (`Raw`, `Log1p`) | `RandomizedSearchCV` | `36` | `n_estimators` ∈ `[300, 500]`, `max_depth` ∈ `[None, 6, 10, 14]`, `min_samples_leaf` ∈ `[3, 5, 8, 12]`, `min_samples_split` ∈ `[2, 6, 10]`, `max_features` ∈ `["sqrt", 0.5, 0.7, 1.0]` | `n_estimators=300, min_samples_leaf=5, max_features="sqrt"` |
| **`RandomForest`** (`Raw`, `Log1p`) | `RandomizedSearchCV` | `36` | `n_estimators` ∈ `[300, 500]`, `max_depth` ∈ `[None, 6, 10, 14]`, `min_samples_leaf` ∈ `[2, 4, 5, 8, 12]`, `min_samples_split` ∈ `[2, 5, 10]`, `max_features` ∈ `["sqrt", 0.4, 0.6, 0.8, 1.0]` | `n_estimators=300, min_samples_leaf=5, max_features="sqrt"` |
| **`GradientBoosting`** (`Raw`, `Log1p`) | `RandomizedSearchCV` | `36` | `n_estimators` ∈ `[60, 100, 150, 250]`, `learning_rate` ∈ `[0.02, 0.03, 0.05, 0.08]`, `max_depth` ∈ `[1, 2, 3]`, `min_samples_leaf` ∈ `[5, 10, 15, 20]`, `subsample` ∈ `[0.65, 0.8, 0.95]`, `max_features` ∈ `["sqrt", 0.6, 1.0]`, `loss` ∈ `["squared_error", "huber"]` | `n_estimators=100, lr=0.05, max_depth=3, min_samples_leaf=5, subsample=0.8` |
| **`XGBoost`** (`Raw`, `Log1p`) | `RandomizedSearchCV` | `36` | `n_estimators` ∈ `[60, 100, 150, 250]`, `learning_rate` ∈ `[0.02, 0.03, 0.05, 0.08]`, `max_depth` ∈ `[2, 3, 4]`, `min_child_weight` ∈ `[3, 5, 10, 15, 20]`, `subsample` ∈ `[0.65, 0.8, 0.95]`, `colsample_bytree` ∈ `[0.5, 0.7, 0.9]`, `reg_lambda` ∈ `[1, 2, 5, 10, 25]`, `reg_alpha` ∈ `[0, 0.1, 0.5, 2.0]` | `n_estimators=100, lr=0.05, max_depth=3, min_child_weight=5, reg_lambda=2.0` |
| **`SVR_RBF`** (`Raw`, `Log1p`) | Exact `GridSearchCV` | `120` | `C` ∈ `[0.25, 0.5, 1.0, 2.5, 5.0, 10.0]`, `gamma` ∈ `["scale", 0.01, 0.03, 0.1, 0.3]`, `epsilon` ∈ `[0.02, 0.05, 0.1, 0.2]` | `C=1.0, epsilon=0.1, gamma="scale"` |

---

## 2. Tuned vs. Untuned 6-Metal Performance Comparison (`FE1b_Prune_Coords_And_LandUse`, Tasks 10–11)

All metrics below are 5-fold `StratifiedKFold` CV averages across the 6 predictive metals (`Pb, Cd, Cr, Ni, Zn, Cu`; `As` is analyzed separately below):

| Model Configuration | Untuned CV $R^2$ | Tuned CV $R^2$ | $\Delta$ CV $R^2$ | Avg Folds Improved ($R^2$/5) | Untuned MAE (`mg/kg`) | Tuned MAE (`mg/kg`) | Untuned Train $R^2$ | Tuned Train $R^2$ | Tuned Spearman $\rho$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`ExtraTrees_Raw`** | **0.3975** | **0.4051** | +0.0076 | 3.50 / 5 | 20.40 | 20.32 | 0.494 | 0.484 | 0.6067 |
| **`Huber_Raw`** | 0.3145 | **0.3978** | **+0.0833** | **4.83 / 5** | 21.37 | 20.12 | 0.332 | 0.426 | **0.6169** |
| **`Ridge_Raw`** | 0.3912 | **0.3969** | +0.0056 | 2.50 / 5 | 20.57 | 20.37 | 0.425 | 0.435 | 0.6135 |
| **`ExtraTrees_Log1p`** | 0.3777 | **0.3930** | +0.0154 | 3.83 / 5 | 19.99 | 19.89 | 0.452 | 0.471 | 0.6083 |
| **`Huber_Log1p`** | 0.3863 | **0.3921** | +0.0058 | 3.83 / 5 | **19.81** | **19.77** | 0.411 | 0.416 | 0.6115 |
| **`RandomForest_Raw`** | 0.3725 | **0.3914** | +0.0189 | 4.17 / 5 | 20.88 | 20.49 | 0.605 | 0.521 | 0.6060 |
| **`Ridge_Log1p`** | 0.3620 | **0.3906** | +0.0285 | 4.33 / 5 | 20.02 | 19.79 | 0.383 | 0.418 | 0.6122 |
| **`XGBoost_Raw`** | 0.3256 | **0.3879** | +0.0622 | 4.17 / 5 | 21.47 | 20.62 | 0.731 | 0.512 | 0.6080 |
| **`GradientBoosting_Raw`** | 0.2966 | **0.3872** | **+0.0906** | 4.67 / 5 | 21.86 | 20.72 | 0.769 | 0.487 | 0.6031 |
| `RandomForest_Log1p` | 0.3504 | 0.3772 | +0.0268 | **4.83 / 5** | 20.40 | 20.11 | 0.552 | 0.523 | 0.5944 |
| `SVR_RBF_Raw` | 0.2944 | 0.3751 | **+0.0807** | 4.50 / 5 | 21.45 | 20.01 | 0.537 | 0.417 | 0.6134 |
| `SVR_RBF_Log1p` | 0.2878 | 0.3726 | **+0.0847** | 4.67 / 5 | 21.26 | 19.79 | 0.534 | 0.422 | 0.6149 |
| `GradientBoosting_Log1p` | 0.3000 | 0.3718 | +0.0717 | **4.83 / 5** | 21.15 | 20.18 | 0.704 | 0.496 | 0.6073 |
| `XGBoost_Log1p` | 0.3295 | 0.3644 | +0.0349 | 3.83 / 5 | 20.73 | 20.22 | 0.655 | 0.497 | 0.6028 |

![Tuned vs Untuned R2 and MAE](../reports/figures/stage11_hyperparameter_tuning/01_tuned_vs_untuned_r2_and_mae.png)
![Overfitting Gap Before vs After Tuning](../reports/figures/stage11_hyperparameter_tuning/02_overfitting_gap_before_after_tuning.png)

### Key Mechanistic Effect of Hyperparameter Tuning
Every model family converged toward **stronger small-sample regularization / smoother decision boundaries**, dramatically compressing the train–CV overfitting gaps observed in Stage 9:
- **Boosting (`GradientBoosting` & `XGBoost`):** Optimal `max_depth` shifted down from `3` to **`1` (stumps) or `2`**, `min_child_weight`/`min_samples_leaf` increased to **`10–20`**, and `reg_lambda` increased to **`5–25`**. This cut `GradientBoosting_Raw` training $R^2$ from `0.769 → 0.487` while raising CV $R^2$ from `0.2966 → 0.3872` (`+0.0906`, `4.67/5` folds improved).
- **`SVR_RBF`:** Shifting from `gamma="scale"` (too local in 11D) to smooth **`gamma=0.01–0.03`** with **`C=10.0`** jumped CV $R^2$ by `+0.0807–0.0847` and cut MAE by `1.44–1.47 mg/kg`.
- **`RandomForest` & `ExtraTrees`:** Increasing `min_samples_leaf` from `5` to **`8–12`** (`max_depth` `6–14`) reduced `RandomForest_Raw` train $R^2$ from `0.605 → 0.521` while raising CV $R^2$ from `0.3725 → 0.3914` (`4.17/5` folds).
- **`Huber_Raw` & `Ridge`:** Lowering `Huber_Raw` `alpha` (`1.0 → 0.01–0.1`) and raising `epsilon` (`1.35 → 1.75–2.0`) resolved untuned over-regularization on raw `mg/kg` (`+0.0833` $R^2$, Spearman $\rho = 0.6169$).

---

## 3. Consistency & Selection-Optimism Analysis via 5×4 Nested CV (Task 13)

To determine whether improvements are genuinely generalizable rather than an artifact of optimizing on the 5 CV folds (`nested_cv_verification.csv`), we ran an unbiased **5-outer × 4-inner Nested CV** strictly inside `train_dev.csv`:

| Model Configuration (`FE1b`) | Untuned 5-Fold $R^2$ | **Unbiased 5×4 Nested CV $R^2$** | Non-Nested Tuned $R^2$ | Search Optimism Gap | **Net Unbiased Nested Gain** | Interpretation |
|---|---:|---:|---:|---:|---:|---|
| **`GradientBoosting_Raw`** | 0.2966 | **0.3731** | 0.3872 | +0.0142 | **+0.0764** *(6/6 metals improved)* | **Genuinely transformative:** Regularizing depth (`1–2`) & leaf size consistently improves unseen folds. |
| **`SVR_RBF_Raw`** | 0.2944 | **0.3520** | 0.3751 | +0.0231 | **+0.0575** *(6/6 metals improved)* | **Genuinely strong:** Kernel smoothing (`gamma=0.01–0.03`) transfers cleanly to unseen folds. |
| **`XGBoost_Log1p`** | 0.3295 | **0.3476** | 0.3644 | +0.0169 | **+0.0181** | **Genuine gain:** Higher `min_child_weight` & `reg_lambda` curb boosting variance. |
| **`RandomForest_Raw`** | 0.3725 | **0.3805** | 0.3914 | +0.0110 | **+0.0080** | **Modest genuine gain:** Larger leaves (`8–12`) modestly improve generalization. |
| **`ExtraTrees_Log1p`** | 0.3777 | **0.3847** | 0.3930 | +0.0083 | **+0.0070** | **Modest genuine gain** on log-scale ExtraTrees. |
| **`Ridge_Raw`** | 0.3912 | **0.3946** | 0.3969 | +0.0023 | **+0.0033** | **Low optimism, small real gain** (`alpha = 2–5` vs. `10`). |
| **`Huber_Log1p`** | 0.3863 | **0.3862** | 0.3921 | +0.0059 | **-0.0001** | Untuned `alpha=1.0, epsilon=1.35` was already near-optimal on `Log1p`. |
| **`ExtraTrees_Raw`** | **0.3975** | **0.3953** | 0.4051 | +0.0098 | **-0.0022** | Untuned `min_samples_leaf=5, max_features="sqrt"` was already near-optimal; nominal `+0.0076` gain lies within ~`0.01` selection variance. |

![Nested CV Optimism Audit](../reports/figures/stage11_hyperparameter_tuning/03_nested_cv_vs_non_nested_optimism.png)

**Crucial Scientific Insight:** Hyperparameter tuning did **not** dramatically inflate the ceiling of already well-regularized leaders (`ExtraTrees_Raw` `0.395–0.405`, `Ridge_Raw` `0.395–0.397`, `Huber_Log1p` `0.386–0.392`), **but** it rescued `GradientBoosting` (`+0.0764` nested), `SVR_RBF` (`+0.0575` nested), `XGBoost`, and `Huber_Raw` (`+0.0833`), bringing **all 7 model families into a tight `0.375–0.405` CV $R^2$ band** — providing high-quality, architecturally diverse models for Stage 13 ensemble experiments!

---

## 4. Metal-by-Metal Best Tuned Configurations & FE-Conditioned Findings

![Stage 11 Best Model per Metal Heatmap](../reports/figures/stage11_hyperparameter_tuning/04_best_model_per_metal_stage11.png)

Across all tuned configurations (`FE1b`, `FE8`, and `FE0` in `best_hyperparameters.csv` / `best_hyperparameters.json`):

| Metal | Best Tuned Model by CV $R^2$ (`FE` Config) | Tuned CV $R^2$ (`Untuned → Tuned`, Folds Improved) | Tuned RMSE (`mg/kg`) | Best Tuned Model by CV MAE (`FE` Config) | Tuned MAE (`mg/kg`) | Key Tuned Hyperparameters |
|---|---|---|---:|---|---:|---|
| **Pb** | `ExtraTrees_Raw` (`FE1b`) | **`0.5259`** (`0.5228 → 0.5259`, `3/5`) | **16.84** | `Huber_Log1p` (`FE1b`) | **12.10** | ET: `min_samples_leaf=3, max_features='sqrt', n_estimators=300` |
| **Cd** | `ExtraTrees_Raw` (`FE1b`) | **`0.2309`** (`0.2168 → 0.2309`, `2/5`) | **0.49** | `ExtraTrees_Log1p` (`FE1b`) | **0.328** (`5/5` folds) | ET_Raw: `max_depth=6, min_samples_leaf=12, max_features='sqrt'` |
| **Cr** | `RandomForest_Raw` (`FE0`) | **`0.4133`** (`0.3808 → 0.4133`, **`5/5`**) | **72.44** | **`SVR_RBF_Log1p`** (`FE1b`) | **44.02** (**`5/5`**, $\rho=0.740$) | RF: `max_depth=10, min_samples_leaf=12, max_features=0.8, n_estimators=500`; SVR: `C=10, gamma=0.01, epsilon=0.2` |
| **Ni** | `ExtraTrees_Raw` (`FE8`) | **`0.5508`** (`0.5420 → 0.5508`, `3/5`) | **21.08** | `Huber_Log1p` (`FE1b`) | **14.55** (`R²=0.5446`) | ET: `max_features=1.0, max_depth=14, min_samples_leaf=8, n_estimators=500` |
| **Zn** | `ExtraTrees_Raw` (`FE8`) | **`0.3451`** (`0.3420 → 0.3451`, `3/5`) | **46.06** | `ExtraTrees_Log1p` (`FE8`) | **32.81** (`4/5`) | ET_Raw: `max_depth=14, min_samples_leaf=12, max_features=0.7, n_estimators=500` |
| **Cu** | `ExtraTrees_Raw` (`FE8`) | **`0.3835`** (`0.3821 → 0.3835`, **`4/5`**) | **18.79** | `ExtraTrees_Log1p` (`FE8`) | **13.84** | ET_Raw: `max_depth=14, min_samples_leaf=12, max_features=0.5, n_estimators=300` |
| **As** | `ExtraTrees_Raw` (`FE1b`) | `-0.0221` *(still < `Dummy_Mean -0.019`)* | 2.75 | `SVR_RBF_Raw` (`FE1b`) | 1.89 (`R²=-0.063`) | Confirms **As remains non-predictable** even after full tuning. |

### Notable FE-Conditioned Tuning Results
- **`FE8_Pruned_SoilRegion_Plus_Chem` + Tuning:** Tuned `ExtraTrees_Raw` on `FE8` achieved the overall Stage 11 leaders on all three divalent transition metals with strong SOC/CEC affinity: **`Ni` ($0.5508$)**, **`Zn` ($0.3451$)**, and **`Cu` ($0.3835$)**, and tuned `ExtraTrees_Log1p` on `FE8` achieved the lowest MAEs on `Zn` (`32.81 mg/kg`) and `Cu` (`13.84 mg/kg`).
- **`FE0_Baseline_F_full` + `RandomForest_Raw` on `Cr`:** Retaining raw `(latitude, longitude)` allowed tuned `RandomForest_Raw` (`max_depth=10, min_samples_leaf=12, max_features=0.8`) to isolate Ranipet/Coimbatore Cr sub-zones, jumping from `0.3808 → 0.4133` (**5/5 folds improved**), the single highest Chromium $R^2$ across Stages 7–11.

---

## 5. Saved Reproducible Artifacts (`experiments/stage11_hyperparameter_tuning/`)
- [`tuned_vs_untuned_cv_summary.csv`](../experiments/stage11_hyperparameter_tuning/tuned_vs_untuned_cv_summary.csv) — Full CV + training-fold metrics (`Untuned` vs. `Tuned`) across all configs × metals.
- [`tuned_fold_metrics.csv`](../experiments/stage11_hyperparameter_tuning/tuned_fold_metrics.csv) — Per-fold (`1..5`) RMSE, MAE, $R^2$, MedAE, and Spearman $\rho$.
- [`tuned_fold_consistency_deltas.csv`](../experiments/stage11_hyperparameter_tuning/tuned_fold_consistency_deltas.csv) — Paired fold-by-fold deltas and win counts (`folds_improved / 5`).
- [`best_hyperparameters.csv`](../experiments/stage11_hyperparameter_tuning/best_hyperparameters.csv) & [`best_hyperparameters.json`](../experiments/stage11_hyperparameter_tuning/best_hyperparameters.json) — Exact winning hyperparameters per FE config × metal × model.
- [`nested_cv_verification.csv`](../experiments/stage11_hyperparameter_tuning/nested_cv_verification.csv) — Unbiased 5×4 Nested CV results.
- [`search_space_configs.json`](../experiments/stage11_hyperparameter_tuning/search_space_configs.json) & [`experiment_config.json`](../experiments/stage11_hyperparameter_tuning/experiment_config.json) — Complete search space definitions and protocol metadata.
- [`tuned_oof_predictions.csv`](../experiments/stage11_hyperparameter_tuning/tuned_oof_predictions.csv) — Out-of-fold predictions (`Untuned` & `Tuned`) on `train_dev` for Stage 12/13 analysis.

---

*Next stage (`Stage 12: Systematic Model Comparison` / `Stage 13: Ensemble Learning`) not started. Awaiting explicit user instruction.*
