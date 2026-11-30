# Stage 12: Comprehensive Model Comparison Report

**Project:** Machine Learning for Heavy Metal Soil Contamination Prediction  
**Stage:** 12 — Systematic Consolidation & Multi-Stage Model Comparison  
**Data Partition Used:** `data/splits/train_dev.csv` ONLY (`n = 313` for Pb, Cd, Cr, Ni, Zn, Cu; `n = 305` valid for As)  
**Final Unseen Test Set (`test_holdout.csv`):** **Locked / Not Accessed (`include_test=False`; SHA-256 verified unmodified)**  
**Comparison Script:** [`src/stage12_model_comparison.py`](../src/stage12_model_comparison.py)  
**Structured Outputs Directory:** `experiments/stage12_model_comparison/`  
**Evaluation Figures Directory:** `reports/figures/stage12_model_comparison/`

> **Scope & Task Formulation Note:** All rankings, stability checks, and ensemble recommendations below use **exclusively 5-fold `StratifiedKFold` CV (`random_state=42`, stratified by `region_cluster`) on `train_dev.csv`**. Final test data (`test_holdout.csv`) was not used. Per [`configs/task_definition.json`](../configs/task_definition.json) (`classification_as_primary_ml_target = false`), all 7 targets are continuous concentrations (`mg/kg`), so all models are compared consistently using regression metrics (**$R^2$, RMSE, MAE**, alongside **MedAE** and **Spearman $\rho$**); classification metrics (accuracy, precision, recall, F1) are not applicable.

---

## 1. Consolidated Cross-Stage Performance Comparison (Tasks 1–5)

We consolidated **all 1,490+ model × target experiment evaluations** across Stages 7–11 into [`experiments/stage12_model_comparison/master_all_experiments_table.csv`](../experiments/stage12_model_comparison/master_all_experiments_table.csv). The table below summarizes the cross-stage progression across the **6 predictive metals (`Pb, Cd, Cr, Ni, Zn, Cu`)** with 5-fold CV mean ± fold SD, training–CV overfitting gap, and Stage 11 unbiased **5×4 Nested CV** verification (`stage_progression_6metal_summary.csv`):

| Stage & Feature Config | Model Configuration | Tuning | 6-Metal Mean CV $R^2$ (± Fold SD) | 6-Metal Mean RMSE (`mg/kg`) | 6-Metal Mean MAE (`mg/kg`) | 6-Metal Mean Spearman $\rho$ | Train–CV Overfit Gap | 5×4 Nested CV $R^2$ |
|---|---|---|---|---:|---:|---:|---:|---:|
| **S11 (`FE1b`)** | **`ExtraTrees_Raw`** | Tuned | **0.4051** ± 0.0769 | **29.44** | 20.32 | 0.6067 | 0.0784 | **0.3953** |
| **S11 (`FE8`)** | **`ExtraTrees_Raw`** | Tuned | 0.4030 ± 0.0767 | 29.53 | 20.35 | 0.6106 | 0.0793 | — |
| **S11 (`FE1b`)** | **`Huber_Raw`** | Tuned | 0.3978 ± 0.0786 | 29.60 | 20.12 | **0.6169** | 0.0277 | — |
| S10 (`FE1b`) | `ExtraTrees_Raw` | Untuned | 0.3975 ± 0.0804 | 29.62 | 20.40 | 0.6043 | 0.0963 | — |
| **S11 (`FE1b`)** | **`Ridge_Raw`** | Tuned | 0.3969 ± 0.0797 | 29.54 | 20.37 | 0.6135 | 0.0384 | **0.3946** |
| **S11 (`FE1b`)** | **`ExtraTrees_Log1p`** | Tuned | 0.3930 ± 0.0882 | 29.88 | 19.89 | 0.6083 | 0.0783 | 0.3847 |
| **S11 (`FE0`)** | `RandomForest_Raw` | Tuned | 0.3922 ± 0.0728 | 29.62 | 20.56 | 0.5971 | 0.1803 | — |
| **S11 (`FE1b`)** | **`Huber_Log1p`** | Tuned | 0.3921 ± 0.0879 | 29.74 | **19.77** | 0.6115 | **0.0237** | 0.3862 |
| **S11 (`FE1b`)** | **`RandomForest_Raw`** | Tuned | 0.3914 ± **0.0706** | 29.63 | 20.49 | 0.6060 | 0.1294 | 0.3805 |
| **S11 (`FE1b`)** | `Ridge_Log1p` | Tuned | 0.3906 ± 0.0844 | 29.80 | 19.79 | 0.6122 | 0.0273 | — |
| **S11 (`FE1b`)** | **`XGBoost_Raw`** | Tuned | 0.3879 ± 0.0743 | 29.84 | 20.62 | 0.6080 | 0.1239 | — |
| **S11 (`FE1b`)** | **`GradientBoosting_Raw`** | Tuned | 0.3872 ± 0.0781 | 29.85 | 20.72 | 0.6031 | 0.0995 | 0.3731 |
| S9 (`FE0`) | `ExtraTrees_Raw` | Untuned | 0.3814 ± 0.0791 | 30.01 | 20.78 | 0.5852 | 0.1522 | — |
| S8 (`FE0`) | `RF_Leaf5_Sqrt_Raw` | Untuned | 0.3756 ± 0.0739 | 30.08 | 20.89 | 0.5904 | 0.2457 | — |
| S9 (`FE0`) | `Ridge_Raw` | Untuned | 0.3745 ± 0.0834 | 30.03 | 20.91 | 0.5973 | 0.0593 | — |
| **S11 (`FE1b`)** | **`SVR_RBF_Raw`** | Tuned | 0.3751 ± 0.0731 | 30.09 | 20.01 | 0.6134 | 0.0414 | 0.3520 |
| **S11 (`FE1b`)** | **`SVR_RBF_Log1p`** | Tuned | 0.3726 ± 0.0756 | 30.08 | **19.79** | 0.6149 | 0.0499 | — |
| S7 (`FE0`) | `LinearRegression_Raw` | Baseline | 0.3718 ± 0.0845 | 30.07 | 20.82 | 0.5979 | 0.0761 | — |
| S7 (`FE0`) | `LinearRegression_Log1p` | Baseline | 0.3714 ± 0.0857 | 30.23 | 20.09 | 0.6009 | 0.0571 | — |
| S9 (`FE0`) | `XGBoost_Log1p` | Untuned | 0.3294 ± 0.0937 | 31.34 | 20.90 | 0.5667 | 0.3677 | — |
| S8 (`FE0`) | `RF_MultiOutput_6Metals_ScaledY` | Untuned | 0.3220 ± 0.1142 | 31.33 | 21.44 | 0.5681 | — | — |
| S9 (`FE0`) | `GradientBoosting_Raw` | Untuned | 0.3126 ± 0.1091 | 31.39 | 21.71 | 0.5714 | 0.4906 | — |
| S8 (`FE0`) | `RF_Default_Raw` | Untuned | 0.3064 ± 0.1151 | 31.71 | 21.80 | 0.5621 | 0.5980 | — |
| S9 (`FE0`) | `SVR_RBF_Raw` | Untuned | 0.2905 ± 0.0687 | 32.06 | 21.66 | 0.5580 | 0.2765 | — |
| S9 (`FE0`) | `KNN_Raw` | Untuned | 0.2830 ± 0.1090 | 32.16 | 22.33 | 0.5632 | 0.7170 | — |
| S7 (`FE0`) | `DecisionTree_Shallow_d4` | Baseline | 0.1925 ± 0.1586 | 34.13 | 23.01 | 0.5495 | 0.4149 | — |
| S7 (`FE0`) | `Dummy_Mean` | Baseline | -0.0112 ± 0.0129 | 38.67 | 28.57 | — | 0.0112 | — |
| S7 (`FE0`) | `DecisionTree_Default` | Baseline | -0.2603 ± 0.4274 | 41.08 | 28.22 | 0.4274 | 1.2603 | — |

![Cross-Stage Benchmark Progression](../reports/figures/stage12_model_comparison/01_cross_stage_progression_6metal.png)

**Cross-Stage Gain Decomposition:** Moving from Stage 7 OLS (`R² = 0.3718`, MAE `20.82`) → Stage 8/9 Untuned Trees (`ExtraTrees 0.3814`, `RF_Leaf5_Sqrt 0.3756`) → Stage 10 `FE1b` Pruning (`ExtraTrees 0.3975`, `Huber_Log1p 0.3863 / MAE 19.81`) → Stage 11 Regularized Tuning (`ExtraTrees 0.4051`, `Huber_Raw 0.3978`, `Ridge 0.3969`, `GradientBoosting 0.3872`, `SVR_RBF_Log1p MAE 19.79`) delivered steady, compounding gains in both **accuracy** (`+0.033` $R^2$ over OLS; `+0.099` over `RF_Default`) and **generalization stability** (cutting overfit gaps from `0.25–0.72` down to `0.02–0.13`).

---

## 2. Per-Metal Performance Comparison Across All 7 Heavy Metals (Task 6)

![Metal-by-Metal CV R2 Comparison](../reports/figures/stage12_model_comparison/03_per_metal_top_models_comparison.png)

No single model or feature configuration wins every metal and every metric (`per_metal_top_candidates.csv`):

| Metal | Best by CV $R^2$ & RMSE (`Stage / FE / Model`) | CV $R^2$ (± SD) | CV RMSE (`mg/kg`) | Best by CV MAE (`Stage / FE / Model`) | CV MAE (`mg/kg`) | Predictability & Dominant Drivers |
|---|---|---:|---:|---|---:|---|
| **Ni** | `S11 / FE8 / ExtraTrees_Raw` | **0.5508** ± 0.0446 | **21.08** | `S10 / FE1b / Huber_Log1p` | **14.54** *(S11: 14.55)* | **Highest predictability & tightest fold SD (`0.045`)**: ultramafic regional signal (`Salem`) + strong within-region `SOC`/`CEC` retention (`FE8`). |
| **Pb** | `S11 / FE9 / ExtraTrees_Raw` *(FE1b: 0.5259)* | **0.5278** ± 0.0680 *(0.5259)* | **16.84** | `S11 / FE1b / Huber_Log1p` | **12.10** | **Strong regional corridor signal (`Chennai_Ennore`)**: pruning coastal-clamped `lat/lon` (`FE1b`) boosts all linear & tree leaders. |
| **Cr** | `S11 / FE0 / RandomForest_Raw` | **0.4133** ± 0.0750 | **72.44** | `S11 / FE1b / SVR_RBF_Log1p` | **44.02** ($\rho=0.740$) | **Extreme right-skew (`max = 896.8 mg/kg` in Ranipet)**: tuned RF (`FE0`) captures sub-regional Cr hotspots for RMSE, while `SVR_RBF_Log1p`/`Huber_Log1p` dominate MAE & rank order. |
| **Cu** | `S11 / FE8 / ExtraTrees_Raw` | **0.3835** ± 0.0725 | **18.79** | `S10 / FE8 / ExtraTrees_Log1p` | **13.78** *(S11: 13.84)* | **Moderate predictability**: pruning noise (`FE1b`) + organo-mineral complexation indices (`FE8`) yield consistent 5/5-fold gains. |
| **Zn** | `S11 / FE8 / ExtraTrees_Raw` | **0.3451** ± 0.1112 | **46.06** | `S11 / FE8 / ExtraTrees_Log1p` | **32.81** | **Moderate predictability**: `FE8` + tuned ExtraTrees lifts CV $R^2$ by `+0.054` over Stage 7 OLS (`0.2908`). |
| **Cd** | `S11 / FE1b / ExtraTrees_Raw` | **0.2309** ± 0.0836 | **0.49** | `S11 / FE1b / ExtraTrees_Log1p` | **0.328** | **Modest predictability**: localized industrial spikes limit $R^2$, though rank order is meaningful ($\rho \approx 0.55–0.57$). |
| **As** | `S7 / FE0 / Dummy_Mean` *(Best ML: `S11/FE1b/ExtraTrees` -0.0221)* | **-0.0190** ± 0.020 | **2.75** | `S11 / FE1b / SVR_RBF_Raw` | **1.89** *(`Dummy_Median`: 1.91)* | **Non-predictable:** Every ML configuration across Stages 7–11 scores below `Dummy_Mean` on $R^2$ due to absence of As-specific covariates. |

---

## 3. Stability vs. Inconsistency Investigation (Tasks 7–9)

![Performance vs Stability Scatter](../reports/figures/stage12_model_comparison/02_performance_vs_stability_scatter.png)

### Strongest & Most Stable Models (Tasks 7–8)
- **Top Overall Accuracy + Stability:** Tuned `ExtraTrees_Raw` (`FE1b`: $R^2 = 0.4051 \pm 0.0769$, overfit gap `0.0784`, Nested CV `0.3953`) and `FE8` (`0.4030 \pm 0.0767`, Spearman $\rho = 0.6106$).
- **Lowest Overfit Gap & Lowest MAE:** Tuned `Huber_Log1p` (`FE1b`: MAE `19.77 mg/kg`, overfit gap **`0.0237`**, $R^2 = 0.3921$), `Ridge_Log1p` (`FE1b`: MAE `19.79`, gap `0.0273`), and `Huber_Raw` (`FE1b`: $R^2 = 0.3978$, gap `0.0277`, Spearman **`0.6169`**).
- **Lowest Cross-Fold SD Among Tree Models:** Tuned `RandomForest_Raw` (`FE1b`: $R^2 = 0.3914 \pm \mathbf{0.0706}$) and `SVR_RBF_Raw` (`FE1b`: $R^2 = 0.3751 \pm 0.0731$, gap `0.0414`).
- **Zero Fold Collapses Post-Tuning:** Across all **14 tuned models × 6 predictive metals = 84 pairs (`420` validation folds)** on `FE1b`, there were **zero negative-$R^2$ folds (`0 / 420`)**!

### Inconsistent / High-Variance Models Investigated (`fold_inconsistency_diagnostics.csv`, Task 9)
1. **Unpruned / Unregularized Trees & Nearest Neighbors:** `DecisionTree_Default` (`R² = -0.260 ± 0.427`, gap `1.260`), `DecisionTree_Shallow_d4` (`0.193 ± 0.159`), `RF_Default_Raw` (`0.306 ± 0.115`, gap `0.598`, `2` negative folds on `Cd` down to `-0.199` and `1` on `Cu`), and `KNN_Raw` (`0.283 ± 0.109`, gap `0.717`, `Cd` fold min `-0.342`) memorized local training noise (`n = 250`/fold) and failed inconsistently across folds.
2. **Untuned Gradient Boosting Variants:** Untuned `GradientBoosting_Raw` (`0.313 ± 0.109`, gap `0.491`, `2` negative folds on `Cd` down to `-0.195`), `HistGradientBoosting` (`0.304–0.307 ± 0.099–0.109`, `2` negative `Cd` folds), and `XGBoost_Raw` (`0.329 ± 0.094`, gap `0.443`, `1` negative `Cd` fold) overfit noisy covariates with `max_depth=3–4`. Stage 11 regularization (`max_depth=1–2`, `min_child_weight=10–20`) completely eliminated these collapses.
3. **Intrinsic Metal-Driven Fold Volatility (`Cr` & `Cd`):** Even after tuning, `Cr` exhibits the largest fold range (`0.232–0.499`, mean SD `0.100`) because Fold 1 contains the extreme `TN_SOIL_0142` Ranipet hotspot (`896.82 mg/kg`, >2× the second-highest Cr sample), disproportionately inflating Fold 1 squared error. `Cd` has lower absolute range (`0.113–0.297`, SD `0.070`) due to localized industrial outliers on small sample counts.

---

## 4. Performance–Complexity–Stability Trade-Offs (Task 11)

| Model Archetype | Complexity & Interpretability | Fold Stability & Overfit Gap | Predictive Trade-Off Summary |
|---|---|---|---|
| **Regularized Linear (`Huber`, `Ridge`) on `FE1b`** | **Lowest complexity** (`11` encoded features, explicit linear coefficients, instant inference) | **Highest stability** (`overfit gap = 0.024–0.038`; `Ridge_Raw` Nested CV `0.3946`) | Within `0.007–0.008` $R^2$ of the best tree ensemble while achieving the **best MAE (`19.77`)** and **best Spearman $\rho$ (`0.6169`)** — an exceptionally strong parsimonious anchor. |
| **Randomized / Bagged Trees (`ExtraTrees`, `RandomForest`) on `FE1b`/`FE8`** | **Moderate complexity** (300–500 regularized trees, `min_samples_leaf=8–12`, easy SHAP/feature importance) | **High stability** (`fold SD = 0.071–0.077`, gap `0.078–0.129`) | **Highest $R^2$ (`0.4051` overall; `0.551` Ni, `0.384` Cu, `0.345` Zn with `FE8`)**, capturing nonlinear region×soil interactions without blowing up variance. |
| **Shallow Regularized Boosting (`GradientBoosting`, `XGBoost`) on `FE1b`** | **Higher complexity** (sequential boosted trees/stumps, many hyperparameters) | **Moderate-high post-tuning** (gap `0.100–0.124`, Nested `+0.076` gain on GB) | Trails `ExtraTrees` slightly on 6-metal average (`0.387–0.388` vs `0.405`), but provides **architecturally distinct additive-stump predictions** for ensembling. |
| **Kernel SVR (`SVR_RBF`) on `FE1b`** | **Moderate-high complexity** (non-parametric RBF dual coefficients, requires target scaling, less transparent) | **High stability** (`fold SD = 0.073`, gap `0.041–0.050`) | Trails slightly on $R^2$ (`0.373–0.375`), yet excels on **rank & median/MAE error** (`19.79` MAE; **#1 Cr MAE `44.02`**) and has the **lowest residual correlation with trees**. |

---

## 5. Ensemble Candidate Recommendations & Selection Criteria (Tasks 12–13)

![OOF Residual Correlation and Fold Stability](../reports/figures/stage12_model_comparison/04_oof_residual_correlation_and_fold_stability.png)

### Selection Criteria (Documented in `ensemble_candidate_recommendations.json`)
1. **Multi-Metric Predictive Strength:** Competitive across CV $R^2$, RMSE, MAE, and Spearman $\rho$ on the 6 predictive metals.
2. **Cross-Fold Stability & Zero Collapses:** Low 5-fold SD and zero negative-$R^2$ validation folds.
3. **Generalization Integrity:** Tight train–CV gap ($\le 0.13$) confirmed by Stage 11 5×4 Nested CV.
4. **Error & Architectural Complementarity:** Prioritizing pairs with the **lowest pairwise OOF residual correlation (`oof_residual_correlations.csv`)** across distinct paradigms (randomized trees, robust/regularized linear models, regularized boosting, RBF kernel SVR) and complementary target scales (`Raw` for $R^2$/RMSE + `Log1p` for MAE).
5. **Feature-Set Parsimony:** Anchored on `FE1b_Prune_Coords_And_LandUse` (plus `FE8` on `Ni, Zn, Cu` and `FE0` `RandomForest` on `Cr`).

### Recommended Base Learners for Stage 13 Ensemble Experiments
- **Core Diverse Pool (`FE1b_Prune_Coords_And_LandUse`):**
  1. **`ExtraTrees_Raw`** — Primary nonlinear randomized-tree anchor ($R^2 = 0.4051$, RMSE `29.44`).
  2. **`ExtraTrees_Log1p`** — Log-scale tree anchor (MAE `19.89`, verified Nested CV gain).
  3. **`Huber_Log1p`** — Outlier-robust log-linear anchor (lowest MAE `19.77`, tightest overfit gap `0.0237`).
  4. **`Huber_Raw` / `Ridge_Raw`** — Raw-scale regularized linear anchors (`Huber_Raw` $R^2 = 0.3978$, $\rho = 0.6169$; `Ridge_Raw` $R^2 = 0.3969$, Nested `0.3946`). *(Note: `Huber_Raw` and `Ridge_Raw` share `r = 0.997` residuals, so include one raw-linear representative rather than stacking both redundantly.)*
  5. **`GradientBoosting_Raw` & `XGBoost_Raw`** — Regularized shallow boosting anchors (`r = 0.976–0.978` residual correlation with `ExtraTrees_Raw`).
  6. **`SVR_RBF_Log1p`** — Smooth RBF kernel anchor (MAE `19.79`, #1 `Cr` MAE `44.02`, **lowest residual correlation with `ExtraTrees_Raw` at `0.972`**).
- **Metal-Specific Additions:** Tuned `RandomForest_Raw` (`FE0`, $R^2 = 0.4133$) for **Cr**; tuned `ExtraTrees_Raw`/`Log1p` (`FE8`) for **Ni, Zn, Cu**.
- **Important Methodological Expectation for Stage 13:** Because pairwise OOF residual correlations across all tuned families remain high (`0.972–0.989` due to irreducible within-region point-source variance), ensembles are expected to provide **modest variance-reduction or multi-metric (`R²` + `MAE`) trade-off gains** rather than dramatic jumps—and must be strictly verified against the best single tuned model per metal inside CV (never assumed superior).

---

*Next stage (`Stage 13: Ensemble Learning Experiments`) not started. Awaiting explicit user instruction.*
