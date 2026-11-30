# Stage 13: Ensemble Learning Experiments Report

**Project:** Machine Learning for Heavy Metal Soil Contamination Prediction  
**Stage:** 13 — Leakage-Safe Ensemble Learning Experiments  
**Data Partition Used:** `data/splits/train_dev.csv` ONLY (`n = 313` for Pb, Cd, Cr, Ni, Zn, Cu; `n = 305` valid for As)  
**Final Unseen Test Set (`test_holdout.csv`):** **Locked / Not Accessed (`include_test=False`; SHA-256 verified unmodified)**  
**Experiment Script:** [`src/stage13_ensembles.py`](../src/stage13_ensembles.py)  
**Structured Outputs Directory:** `experiments/stage13_ensembles/`  
**Evaluation Figures Directory:** `reports/figures/stage13_ensembles/`

> **Zero-Leakage Stacking & Weighting Guarantee:** All 13 ensemble configurations were evaluated under the exact 5-fold outer `StratifiedKFold` CV (`random_state=42`, stratified by `region_cluster`) on `train_dev.csv`. For every weighted-averaging and stacking method, weights and meta-models were fitted **strictly on inner 4-fold `StratifiedKFold` out-of-fold predictions generated inside each outer training split (~250 rows)**—never on outer CV predictions and never using `test_holdout.csv`.

---

## 1. Selected Base Learners & Rationale (Tasks 1–2)

Drawing directly from Stage 12 (`ensemble_candidate_recommendations.json`), we selected Stage-11-tuned base learners spanning **4 distinct modeling paradigms** and **both target scales (`Raw` and `Log1p`)** to maximize architectural and error-scale complementarity:

| Base Model (`FE` Config) | Paradigm & Target Scale | Justification for Ensemble Inclusion (Stage 12 Evidence) |
|---|---|---|
| **`ExtraTrees_Raw`** (`FE1b`; `FE8` for `Ni/Zn/Cu`) | Randomized Tree Bagging (`Raw`) | Highest single 6-metal mean CV $R^2$ (`0.4051` on `FE1b`; `#1` on `Ni=0.551`, `Cu=0.384`, `Zn=0.345` on `FE8`). |
| **`ExtraTrees_Log1p`** (`FE1b`; `FE8` for `Ni/Zn/Cu`) | Randomized Tree Bagging (`Log1p`) | Strong log-scale tree anchor (MAE `19.89`, verified `+0.0070` Nested CV gain; top `Cd`, `Zn`, `Cu` MAE). |
| **`Huber_Log1p`** (`FE1b`) | Outlier-Robust Linear (`Log1p`) | Lowest single 6-metal mean MAE (`19.77 mg/kg`), tightest overfit gap (`0.0237`), strong on `Pb` and `Ni`. |
| **`Ridge_Raw`** (`FE1b`) | L2-Regularized Linear (`Raw`) | High-stability linear anchor ($R^2 = 0.3969$, Nested CV `0.3946`); retained without `Huber_Raw` (`r = 0.997` redundant). |
| **`GradientBoosting_Raw`** (`FE1b`) | Shallow Regularized Boosting (`Raw`) | Largest Nested CV tuning gain (`+0.0764`); low residual correlation with `ExtraTrees_Raw` (`r = 0.978`). |
| **`SVR_RBF_Log1p`** (`FE1b`) | Smooth RBF Kernel (`Log1p`) | Lowest pairwise residual correlation with `ExtraTrees_Raw` (`r = 0.972`) and `#1` `Cr` MAE (`44.02 mg/kg`). |
| *Metal-Tailored Additions (`Tailored7`)* | `RandomForest_Raw` (`FE0` for `Cr`); `XGBoost_Raw` (`FE1b` elsewhere) | `RandomForest_Raw (FE0)` achieved `#1` single `Cr` $R^2$ (`0.4133`); `XGBoost_Raw` adds L1/L2 regularized boosting diversity (`r = 0.976` vs. ET). |

---

## 2. Ensemble Methods Evaluated (Tasks 3–7)

We evaluated **13 ensemble configurations** across the three required regression paradigms:
1. **Simple Averaging (`4` configs):** Uniform mean across `Core6_FE1b` (`6` models), `Top3Diverse_FE1b` (`ExtraTrees_Raw` + `Huber_Log1p` + `GradientBoosting_Raw`), `TreeLinearPair_FE1b` (`50% ExtraTrees_Raw + 50% Huber_Log1p`), and `Tailored7`.
2. **Weighted Averaging (`4` configs):** Inner-OOF convex simplex weights ($w_j \ge 0, \sum w_j = 1$) fitted via SLSQP minimizing squared error plus L2 shrinkage toward uniform weights (`reg_uniform` tuned across `0.0`, `0.05`, `0.25` on dev CV).
3. **Inner-OOF Stacking (`5` configs):** Meta-learners trained on inner 4-fold stratified OOF predictions: `RidgeCV` (`alphas=[1..500]`), non-negative `Ridge(alpha=50, positive=True)`, and outlier-robust `HuberRegressor(alpha=10, epsilon=1.35)`.

---

## 3. 6-Metal Mean Performance: Ensembles vs. Single Tuned Models (Tasks 8–10)

| Rank | Configuration | Family / Method | 6-Metal Mean CV $R^2$ (± Fold SD) | Mean RMSE (`mg/kg`) | Mean MAE (`mg/kg`) | Spearman $\rho$ | Overfit Gap (Train − CV) |
|---:|---|---|---:|---:|---:|---:|---:|
| **1** | **`Ens_SimpleAvg_TreeLinearPair_FE1b`** | Simple Avg (ET Raw + Huber Log1p) | **0.4086** ± 0.0838 | 29.32 | 19.81 | 0.6143 | **0.0501** |
| **2** | **`Ens_WeightedSimplex_Reg005_Tailored7`** | Weighted Simplex (`reg=0.05`) | **0.4085** ± 0.0804 | **29.31** | 19.90 | 0.6158 | 0.0700 |
| **3** | `Ens_SimpleAvg_Top3Diverse_FE1b` | Simple Avg (3 Diverse) | 0.4075 ± 0.0818 | 29.32 | 19.92 | 0.6167 | 0.0658 |
| **4** | `Ens_WeightedSimplex_Reg005_Core6_FE1b` | Weighted Simplex (`reg=0.05`) | 0.4074 ± 0.0818 | 29.37 | 19.90 | 0.6169 | 0.0617 |
| **5** | `Ens_SimpleAvg_Tailored7` | Simple Avg (`Tailored7`) | 0.4070 ± **0.0795** | 29.34 | 19.83 | 0.6187 | 0.0665 |
| **6** | **`Ens_SimpleAvg_Core6_FE1b`** | Simple Avg (`Core6`) | 0.4062 ± 0.0804 | 29.38 | **19.80** | **0.6192** | 0.0597 |
| **7** | `Ens_WeightedSimplex_Reg0_Core6_FE1b` | Weighted Simplex (`reg=0.0`) | 0.4060 ± 0.0818 | 29.42 | 20.06 | 0.6138 | 0.0646 |
| **8** | `Ens_Stack_NonNegRidge50_Tailored7` | Stacking (`Ridge+`, $\alpha=50$) | 0.4053 ± 0.0811 | **29.25** | 20.11 | 0.6162 | 0.0670 |
| *ref* | *Best Single Tuned: `ExtraTrees_Raw (FE1b)`* | *Single Model (Stage 11)* | *0.4051 ± 0.0769* | *29.44* | *20.32* | *0.6067* | *0.0784* |
| **9** | `Ens_Stack_NonNegRidge50_Core6_FE1b` | Stacking (`Ridge+`, $\alpha=50$) | 0.4028 ± 0.0825 | 29.33 | 20.15 | 0.6149 | 0.0619 |
| **10** | `Ens_Stack_RidgeCV_Tailored7` | Stacking (`RidgeCV`) | 0.4020 ± 0.0902 | 29.47 | 20.31 | 0.6087 | 0.0644 |
| **11** | `Ens_Stack_RidgeCV_Core6_FE1b` | Stacking (`RidgeCV`) | 0.4004 ± 0.0914 | 29.55 | 20.34 | 0.6087 | 0.0491 |
| *ref* | *Lowest-MAE Single: `Huber_Log1p (FE1b)`* | *Single Model (Stage 11)* | *0.3921 ± 0.0879* | *29.74* | *19.77* | *0.6115* | *0.0237* |
| **12** | `Ens_Stack_Huber10_Core6_FE1b` | Stacking (`HuberRegressor`) | 0.3853 ± 0.0825 | 29.92 | 19.92 | 0.6028 | 0.0334 |

![Ensembles vs Single Tuned Models](../reports/figures/stage13_ensembles/01_ensembles_vs_single_models_6metal.png)

### Key Methodological Finding: Why Simple & Regularized-Simplex Averaging Outperform Stacking
- **Unconstrained `RidgeCV` & `Huber` Stacking Overfit Collinear Base Predictions:** On `n = 250` inner training rows where base predictions have `r = 0.972–0.989` residual correlation, `Ens_Stack_RidgeCV_Core6_FE1b` learned extreme opposing weights (e.g., on `Ni`: `+2.15 ExtraTrees_Log1p`, `+1.90 Huber_Log1p`, `-1.53 ExtraTrees_Raw`, `-1.44 SVR_RBF_Log1p`), increasing fold SD (`0.0914`) and lowering 6-metal mean $R^2$ (`0.4004`) below single `ExtraTrees_Raw` (`0.4051`).
- **Parsimonious Dual-Scale Averaging (`Ens_SimpleAvg_TreeLinearPair_FE1b`) Achieves a Pareto Trade-Off:** Combining just `50% ExtraTrees_Raw (FE1b)` + `50% Huber_Log1p (FE1b)` requires **zero meta-parameter estimation**, beats single `ExtraTrees_Raw` on **both** 6-metal mean $R^2$ (`0.4086` vs `0.4051`) and MAE (`19.81` vs `20.32 mg/kg`), virtually matches `Huber_Log1p`'s MAE (`19.81` vs `19.77`), and reduces the train–CV overfit gap to **`0.0501`**. Specifically vs. `ExtraTrees_Raw`, it improves MAE in **`5/5` folds** on `Cd`, `Ni`, `Zn` and **`4/5` folds** on `Pb`, `Cr`!

![Learned Ensemble Weights Heatmap](../reports/figures/stage13_ensembles/03_learned_ensemble_weights_heatmap.png)

---

## 4. Metal-by-Metal Ensemble Behavior (Task 11)

![Per-Metal Ensemble vs Best Single Model](../reports/figures/stage13_ensembles/02_per_metal_ensemble_vs_single.png)

| Metal | Best Single Tuned ($R^2$ / MAE) | Best Ensemble by $R^2$ (`R²`, $\Delta$ vs Single) | Best Ensemble by MAE (`MAE`, $\Delta$ vs Single) | Behavior Summary |
|---|---|---|---|---|
| **Ni** | `ExtraTrees_Raw (FE8)`: `0.5508` / `Huber_Log1p`: `14.55` | `Ens_Stack_RidgeCV_Core6_FE1b`: **`0.5737`** (**+0.0229**) *(Pair: `0.5564`, `4/5` folds > ET)* | `Ens_Stack_Huber10_Core6_FE1b`: **`14.46`** (`-0.083`) | **Strongest ensemble synergy**: nonlinear tree + log-linear `SOC` signals combine productively (`Ens_SimpleAvg_TreeLinearPair` beats ET in `4/5` folds $R^2$ & `5/5` folds MAE). |
| **Cr** | `RandomForest_Raw (FE0)`: `0.4133` / `SVR_RBF_Log1p`: `44.02` | `Ens_Stack_NonNegRidge50_Tailored7`: **`0.4201`** (**+0.0068**) | `Ens_Stack_Huber10_Core6_FE1b`: `44.76` (`+0.74`) | Non-negative stacking over `Tailored7` (including `FE0 RF_Raw`) boosts $R^2$/RMSE (`72.09` vs `72.44`), while single `SVR_RBF_Log1p` remains lowest on MAE. |
| **Pb** | `ExtraTrees_Raw (FE1b)`: `0.5259` / `Huber_Log1p`: `12.10` | `Ens_SimpleAvg_TreeLinearPair_FE1b`: **`0.5303`** (**+0.0044**) | `Ens_SimpleAvg_TreeLinearPair_FE1b`: `12.12` (`+0.015`) | Simple Tree+Huber average improves `Pb` $R^2$ in `4/5` folds and matches `Huber_Log1p` MAE. |
| **Cu** | `ExtraTrees_Raw (FE8)`: `0.3835` / `ExtraTrees_Log1p (FE8)`: `13.84` | `Ens_SimpleAvg_Tailored7`: **`0.3875`** (**+0.0040**) | `Ens_SimpleAvg_TreeLinearPair_FE1b`: **`13.81`** (`-0.031`) | Modest gains across both `SimpleAvg_Tailored7` ($R^2$) and `TreeLinearPair` (MAE). |
| **Cd** | `ExtraTrees_Raw (FE1b)`: `0.2309` / `ExtraTrees_Log1p`: `0.328` | `Ens_WeightedSimplex_Reg0_Core6_FE1b`: **`0.2334`** (`+0.0025`) | `Ens_Stack_Huber10_Core6_FE1b`: **`0.3268`** (`-0.001`) | Negligible difference over single `ExtraTrees`. |
| **Zn** | `ExtraTrees_Raw (FE8)`: **`0.3451`** / `ExtraTrees_Log1p (FE8)`: **`32.81`** | `Ens_WeightedSimplex_Reg0_Core6_FE1b`: `0.3432` (**-0.0019**) | `Ens_SimpleAvg_Core6_FE1b`: `32.90` (`+0.094`) | **No ensemble beats best single `ExtraTrees (FE8)`** — confirming ensembles are not universally better. |
| **As** | `Dummy_Mean`: `-0.019` (`ExtraTrees`: `-0.0221`) | `Ens_Stack_NonNegRidge50_Tailored7`: `-0.0174` | `Ens_Stack_Huber10_Core6_FE1b`: `1.907` | Remains essentially at naive constant baseline. |

---

## 5. Final Stage 13 Recommendation (Task 13)

Stored machine-readably in [`experiments/stage13_ensembles/ensemble_recommendations.json`](../experiments/stage13_ensembles/ensemble_recommendations.json):

1. **Retain `Ens_SimpleAvg_TreeLinearPair_FE1b` (`50% ExtraTrees_Raw + 50% Huber_Log1p` on `FE1b`) as the Primary Ensemble Candidate for Stage 14 Final Evaluation:**
   - Achieves the **highest 6-metal mean CV $R^2$ (`0.4086`)** across all 13 tested ensembles and all single models, **low MAE (`19.81 mg/kg`)**, **low RMSE (`29.32 mg/kg`)**, **tight overfit gap (`0.0501`)**, and **zero meta-learning overfitting risk**.
2. **Retain `Ens_WeightedSimplex_Reg005_Tailored7` (`R² = 0.4085`, RMSE `29.31`) and `Ens_SimpleAvg_Core6_FE1b` (`MAE = 19.80`, Spearman `0.6192`) as Secondary Ensemble Benchmarks**, while **rejecting unconstrained `RidgeCV`/`Huber` stacking** on 6-metal average due to collinearity-induced weight instability.
3. **Evaluate Alongside Top Single Models in Stage 14:** Because ensemble gains over the best single model (`ExtraTrees_Raw`) are **modest (`+0.0035` mean 6-metal $R^2$, `-0.51 mg/kg` mean MAE, with `Zn` slightly favoring single `ExtraTrees_Raw (FE8)`)**, Stage 14 should evaluate **both** the best single tuned model(s) (`ExtraTrees_Raw`, `Huber_Log1p`, plus metal-specific `FE8 ExtraTrees` / `FE0 RF`) and `Ens_SimpleAvg_TreeLinearPair_FE1b` on the locked unseen test set once Stage 14 is authorized.

---

*Next stage (`Stage 14: Final Model Selection & Unseen Test Evaluation`) not started. Awaiting explicit user instruction.*
