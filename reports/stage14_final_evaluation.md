# Stage 14: Final Model Selection and Unseen Test Evaluation

## 1. Executive Summary

Stage 14 evaluated the pre-registered final candidate model—[`Primary_Ens_TreeLinearPair_FE1b`](../models/final_models/model_manifest.json) (`Ens_SimpleAvg_TreeLinearPair_FE1b`, an unweighted 50% `ExtraTrees_Raw` + 50% `Huber_Log1p` ensemble on `FE1b_Prune_Coords_And_LandUse`)—alongside seven pre-registered comparative benchmarks once on the untouched 30% stratified holdout dataset ([`test_holdout.csv`](../data/splits/test_holdout.csv), `n = 135`; `As` `n = 129`).

- **No Leakage, No Retuning:** All preprocessing scalers, encoders, and models were fitted strictly on [`train_dev.csv`](../data/splits/train_dev.csv) (`n = 313`; `As` `n = 305`) using `random_state = 42`. Upstream SHA-256 hashes for raw, cleaned, development, and holdout datasets were verified unmodified (`retuned_on_test = false`).
- **Pre-Registered Selection Confirmed on Unseen Test Data:** `Primary_Ens_TreeLinearPair_FE1b` ranked **#1 across all 8 evaluated pipelines** on both 6-metal Development 5-fold CV (`R² = 0.4086`) and 6-metal Unseen Test (`R² = 0.4169`, `RMSE = 28.2096 mg/kg`, `MAE = 19.1222 mg/kg`, Spearman `ρ = 0.6174`), cutting mean 6-metal MAE by **33.7%** relative to `Baseline_Dummy_Mean` (`28.8626 mg/kg`).
- **Tight Validation-to-Test Alignment:** For all six predictable metals (`Pb`, `Cd`, `Cr`, `Ni`, `Zn`, `Cu`), unseen test $R^2$ fell within `[-0.259 SD, +0.750 SD]` (`z_score_test_vs_cv_r2`) of the 5-fold development CV mean ± SD, demonstrating faithful generalization without overfitting.
- **Transparent Failure-Mode Reporting (`As`) & Applicability Domain:** `arsenic_mg_kg` remains non-predictable near the naive baseline (`test R² = 0.0168`, `MAE = 2.0031 mg/kg`, `3.62%` MAE reduction vs. `Dummy_Mean`). Furthermore, this evaluation reflects **within-region stratified generalization across the 5 Tamil Nadu sampling clusters** and does **not** imply extrapolation to unobserved geographical regions (as established by Stage 7/8/10 LORO CV).

---

## 2. Task Scope & Final Model Selection Rationale

Per [`configs/task_definition.json`](../configs/task_definition.json), this research project models seven continuous soil heavy metal concentrations (`Pb`, `Cd`, `Cr`, `Ni`, `Zn`, `Cu`, `As` in `mg/kg`) as multi-target regression tasks (`classification_as_primary_ml_target = false`). Accordingly, classification metrics (accuracy, precision, recall, F1, ROC-AUC, confusion matrix) are not applicable.

### Why `Ens_SimpleAvg_TreeLinearPair_FE1b` Was Selected (Strictly Prior to Test Access)

1. **Best Overall Predictive Accuracy on Dev CV (Stages 12–13):** Across Stages 7–13, `Ens_SimpleAvg_TreeLinearPair_FE1b` achieved the highest 6-metal mean 5-fold CV $R^2$ (`0.4086 ± 0.0838`), outperforming single `ExtraTrees_Raw` (`0.4051`), single `Huber_Log1p` (`0.3921`), `Baseline_OLS_Raw` (`0.3718`), the metal-tailored single-model baseline (`0.4082`), and larger ensembles (`SimpleAvg_Core6_FE1b` `0.4062`, `WeightedSimplex_Tailored7` `0.4085`).
2. **Low Variance & Minimal Overfitting:** Averaging two genuinely distinct inductive biases—non-parametric axis-aligned partitions (`ExtraTreesRegressor` in raw `mg/kg` space) and a robust regularized linear model (`HuberRegressor` in `log1p` target space back-transformed via `expm1`)—keeps the ensemble parsimonious (`2` base learners, fixed `0.5/0.5` weights, zero meta-learner overfitting risk) with low dev train-vs-CV overfitting (`0.0501` in Stage 13).
3. **Parsimonious Domain-Clean Features (`FE1b_Prune_Coords_And_LandUse`):** Stage 10 showed that pruning raw `latitude`, `longitude`, and noisy `land_use` while retaining the six intrinsic soil physicochemical properties (`soil_ph`, `soil_ec_dSm`, `soc_pct`, `clay_pct`, `silt_pct`, `sand_pct`) plus `region_cluster` (`7` effective features) improved CV generalization and eliminated coordinate memorization.

---

## 3. Finalized Pipeline & Hyperparameters

The preprocessing pipeline accepts the 10-column raw feature schema (`soil_ph`, `soil_ec_dSm`, `soc_pct`, `clay_pct`, `silt_pct`, `sand_pct`, `latitude`, `longitude`, `land_use`, `region_cluster`), applies `DomainFeatureEngineer` (`FE1b_Prune_Coords_And_LandUse`) to retain the 7 effective predictors, and routes numeric and one-hot categorical transforms through top-level [`SchemaRoutedScalerEncoder`](../src/stage10_feature_engineering.py#L389-L482) inside scikit-learn pipelines (`random_state = 42`).

| Target (`symbol`) | `ExtraTrees_Raw` Hyperparameters | `Huber_Log1p` Hyperparameters | Predictability Status |
| :--- | :--- | :--- | :--- |
| `lead_mg_kg` (`Pb`) | `n_estimators=300`, `max_depth=None`, `min_samples_split=2`, `min_samples_leaf=3`, `max_features='sqrt'` | `alpha=1.0`, `epsilon=1.1` | `PREDICTIVE` |
| `cadmium_mg_kg` (`Cd`) | `n_estimators=300`, `max_depth=6`, `min_samples_split=2`, `min_samples_leaf=12`, `max_features='sqrt'` | `alpha=0.01`, `epsilon=2.0` | `PREDICTIVE` |
| `chromium_mg_kg` (`Cr`) | `n_estimators=300`, `max_depth=14`, `min_samples_split=6`, `min_samples_leaf=12`, `max_features=0.7` | `alpha=0.01`, `epsilon=1.35` | `PREDICTIVE` |
| `nickel_mg_kg` (`Ni`) | `n_estimators=300`, `max_depth=14`, `min_samples_split=2`, `min_samples_leaf=8`, `max_features=1.0` | `alpha=0.01`, `epsilon=1.75` | `PREDICTIVE` |
| `zinc_mg_kg` (`Zn`) | `n_estimators=300`, `max_depth=14`, `min_samples_split=6`, `min_samples_leaf=12`, `max_features=0.5` | `alpha=0.01`, `epsilon=2.0` | `PREDICTIVE` |
| `copper_mg_kg` (`Cu`) | `n_estimators=500`, `max_depth=None`, `min_samples_split=6`, `min_samples_leaf=5`, `max_features='sqrt'` | `alpha=5.0`, `epsilon=1.1` | `PREDICTIVE` |
| `arsenic_mg_kg` (`As`) | `n_estimators=300`, `max_depth=6`, `min_samples_split=2`, `min_samples_leaf=12`, `max_features='sqrt'` | `alpha=40.0`, `epsilon=2.0` | `NON_PREDICTABLE_NEAR_BASELINE` |

*(Full parameter records stored in [`model_manifest.json`](../models/final_models/model_manifest.json).)*

---

## 4. Final Unseen Test Results & Comparison with Dev CV

### 4.1 Primary Model: Development 5-Fold CV vs. Unseen 30% Test (`test_holdout.csv`)

Data source: [`primary_model_cv_vs_test.csv`](../experiments/stage14_final_evaluation/primary_model_cv_vs_test.csv). All test predictions across all seven targets had `0` negative concentration predictions (`n_negative_test_preds = 0`).

| Metal (`n_test`) | Dev CV $R^2$ (Mean ± SD) | Test $R^2$ | $\Delta R^2$ (Test − CV) | $z$-score | Dev CV RMSE | Test RMSE | Dev CV MAE | Test MAE | Test MedAE | Test Spearman $\rho$ | Mean Bias | MAE Reduction vs. Dummy |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Pb** (`135`) | `0.5303 ± 0.0815` | `0.5092` | `-0.0211` | `-0.259` | `16.7536` | `20.0918` | `12.1161` | `13.7003` | `8.8508` | `0.6552` | `+5.0167` | `30.11%` |
| **Cd** (`135`) | `0.2308 ± 0.0783` | `0.2219` | `-0.0089` | `-0.114` | `0.4925` | `0.3892` | `0.3340` | `0.2973` | `0.2428` | `0.5110` | `-0.0433` | `15.74%` |
| **Cr** (`135`) | `0.4115 ± 0.1054` | `0.4905` | `+0.0790` | `+0.750` | `72.6817` | `66.9422` | `45.0019` | `42.5733` | `25.5725` | `0.7906` | `+11.3770` | `40.54%` |
| **Ni** (`135`) | `0.5564 ± 0.0588` | `0.5424` | `-0.0140` | `-0.238` | `20.9235` | `22.9921` | `14.6076` | `14.7348` | `10.8392` | `0.6399` | `+2.6253` | `38.46%` |
| **Zn** (`135`) | `0.3387 ± 0.1024` | `0.3551` | `+0.0164` | `+0.160` | `46.2840` | `39.6493` | `33.0183` | `28.8892` | `20.9775` | `0.5326` | `-0.7882` | `25.81%` |
| **Cu** (`135`) | `0.3840 ± 0.0764` | `0.3821` | `-0.0019` | `-0.025` | `18.7644` | `19.1933` | `13.8089` | `14.5380` | `11.5702` | `0.5750` | `-0.3257` | `22.43%` |
| **6-Metal Mean** | **`0.4086`** | **`0.4169`** | **`+0.0083`** | — | **`29.3166`** | **`28.2096`** | **`19.8145`** | **`19.1222`** | — | **`0.6174`** | — | — |
| **As** (`129`)* | `-0.0277 ± 0.0257` | `0.0168` | `+0.0445` | `+1.730` | `2.7588` | `2.6511` | `1.9397` | `2.0031` | `1.5908` | `0.1733` | `+0.3049` | `3.62%` |

*\*`As` is reported separately as `NON_PREDICTABLE_NEAR_BASELINE`.*

### 4.2 6-Metal Mean Comparison Across Pre-Registered Benchmarks

Data source: [`final_test_metrics_summary.csv`](../experiments/stage14_final_evaluation/final_test_metrics_summary.csv).

| Pre-Registered Model / Benchmark | Dev CV $R^2$ | Unseen Test $R^2$ | Dev CV RMSE | Unseen Test RMSE | Dev CV MAE | Unseen Test MAE | Test Spearman $\rho$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Primary_Ens_TreeLinearPair_FE1b` (Selected)** | **`0.4086`** | **`0.4169`** | `29.3166` | **`28.2096`** | `19.8145` | `19.1222` | `0.6174` |
| `Benchmark_Ens_SimpleAvg_Core6_FE1b` | `0.4062` | `0.4143` | `29.3772` | `28.2962` | `19.7973` | `19.2135` | `0.6174` |
| `Benchmark_Ens_WeightedSimplex_Tailored7` | `0.4085` | `0.4141` | `29.3114` | `28.3140` | `19.9013` | `19.4820` | `0.6115` |
| `Benchmark_Single_Huber_Log1p_FE1b` | `0.3921` | `0.4114` | `29.7427` | `28.5021` | **`19.7658`** | **`18.8602`** | **`0.6227`** |
| `Benchmark_Single_ExtraTrees_Raw_FE1b` | `0.4051` | `0.4046` | `29.4356` | `28.4246` | `20.3215` | `19.7413` | `0.6020` |
| `Benchmark_MetalTailored_Single` | `0.4082` | `0.3984` | **`29.2816`** | `28.9402` | `20.2368` | `20.2361` | `0.6005` |
| `Baseline_OLS_Raw` | `0.3718` | `0.3851` | `30.0710` | `28.5934` | `20.8246` | `20.1176` | `0.6056` |
| `Baseline_Dummy_Mean` | `-0.0112` | `-0.0109` | `38.6662` | `38.5592` | `28.5657` | `28.8626` | — |

Key comparative takeaways:
1. **Ensemble Benefit Over Base Constituents:** `Primary_Ens_TreeLinearPair_FE1b` beat both of its constituent base learners on Test $R^2$ and Test RMSE (`0.4169` / `28.2096` vs. `Huber_Log1p` `0.4114` / `28.5021` and `ExtraTrees_Raw` `0.4046` / `28.4246`). Meanwhile, `Huber_Log1p` retained the lowest 6-metal MAE (`18.8602`) and highest rank correlation (`0.6227`) because training under `log1p` with Huber loss dampens tail variance at the cost of positive under-prediction bias on right-skewed hotspots (e.g., `Cr` test mean bias `+17.8936` vs. `+4.8604` for `ExtraTrees_Raw`).
2. **Parsimony Beats Per-Metal Tuning Complexity:** `Benchmark_MetalTailored_Single` dropped from CV $R^2 = 0.4082$ to Test $R^2 = 0.3984$, and `WeightedSimplex_Tailored7` dropped below both uniform `FE1b` ensembles on Test RMSE (`28.3140`) and Test MAE (`19.4820`). Fixed `50/50` blending on uniform `FE1b` avoided meta-selection overfitting.

---

## 5. CV-vs.-Test Gap & Test Error Analysis

Data source: [`test_error_analysis.json`](../experiments/stage14_final_evaluation/test_error_analysis.json) and evaluation figures under [`reports/figures/stage14_final_evaluation/`](../reports/figures/stage14_final_evaluation/).

### 5.1 Validation-to-Test Consistency

- **Near-Zero Gaps on `Cd`, `Cu`, `Ni`, `Zn`, `Pb`:** Test $R^2$ stayed within `[-0.0211, +0.0164]` of Dev CV $R^2$ across these five metals (`|z| <= 0.259`). On `Pb`, test RMSE (`20.0918` vs. CV `16.7536`) was slightly elevated by a few high-concentration `Chennai_Ennore` test samples (`TN_SOIL_0415`: actual `171.57`, predicted `66.083`, residual `+105.487 mg/kg`).
- **Positive Gap on `Cr` (`+0.0790` Test − CV $R^2$, `z = +0.750`):** `Cr` Dev CV (`0.4115 ± 0.1054`) was depressed by extreme upper-tail leverage inside `train_dev` (including the `896.82 mg/kg` Ranipet hotspot `TN_SOIL_0142`), whereas `test_holdout` max `Cr` was `438.92 mg/kg` (`TN_SOIL_0147`, predicted `191.692`).

### 5.2 Systematic Right-Tail Under-Prediction & Regional Heterogeneity

Across every predictive metal, errors are strongly concentrated in the **top-10% contamination tail** (`>= p90`) and specific industrial hot-spot clusters:

- **`Cr` (`p90 = 225.27 mg/kg`, `mean_bias = +11.377`):** Top-10% test MAE is `157.63 mg/kg` (mean bias `+157.63`) versus `29.261 mg/kg` on the lower 90% (**5.4× ratio**). Regional error is highest in `Ranipet_Vellore` (`MAE = 80.101`) and `Coimbatore` (`MAE = 51.178`), with largest errors on `TN_SOIL_0072` (`397.96` vs. `129.053`) and `TN_SOIL_0147` (`438.92` vs. `191.692`).
- **`Pb` (`p90 = 79.892 mg/kg`, `mean_bias = +5.0167`):** Top-10% MAE (`39.984`, bias `+39.984`) vs. lower-90% MAE (`10.659`); elevated `Chennai_Ennore` regional error (`MAE = 30.521`).
- **`Ni` (`p90 = 87.566 mg/kg`, `mean_bias = +2.6253`):** Top-10% MAE (`36.404`) vs. lower-90% MAE (`12.228`); elevated `Salem_Dharmapuri` MAE (`30.798`), largest residual on `TN_SOIL_0330` (`255.27` vs. `96.921`).
- **`Zn` (`p90 = 141.144 mg/kg`, `mean_bias = -0.7882`):** Top-10% MAE (`61.902`) vs. lower-90% MAE (`25.070`); highest regional MAE in `Coimbatore` (`41.796`), largest residual `TN_SOIL_0312` (`259.43` vs. `89.408`).
- **`Cu` (`p90 = 75.614 mg/kg`, `mean_bias = -0.3257`):** Top-10% MAE (`32.964`) vs. lower-90% MAE (`12.406`); highest regional MAE in `Coimbatore` (`21.095`), largest residual `TN_SOIL_0297` (`122.87` vs. `47.853`).
- **`Cd` (`p90 = 1.219 mg/kg`, `mean_bias = -0.0433`):** Top-10% MAE (`0.718`) vs. lower-90% MAE (`0.249`); highest regional MAE in `Ranipet_Vellore` (`0.447`), largest residual `TN_SOIL_0119` (`2.572` vs. `1.101`).
- **`As` (`p90 = 8.938 mg/kg`, `mean_bias = +0.3049`):** Top-10% MAE (`6.114`) vs. lower-90% MAE (`1.542`); largest residual `TN_SOIL_0044` (`13.22` vs. `4.752`), reflecting weak correlation with measured bulk soil properties.

**Interpretation:** Bulk physicochemical soil variables (`soil_ph`, `soil_ec_dSm`, `soc_pct`, texture) and broad `region_cluster` capture background geochemical/regional variation well (`Spearman ρ = 0.5110–0.7906` across the 6 predictive metals), but point-source industrial discharge plumes (tanneries, electroplating, localized urban hotspots) remain unmeasured covariates, causing conservative under-prediction at extreme right-tail concentrations.

---

## 6. Diagnostic Figures

1. [`01_test_actual_vs_predicted.png`](../reports/figures/stage14_final_evaluation/01_test_actual_vs_predicted.png) — Actual vs. Predicted concentrations on `test_holdout.csv` colored by `region_cluster` across all 7 metals.
2. [`02_test_residual_diagnostics.png`](../reports/figures/stage14_final_evaluation/02_test_residual_diagnostics.png) — Test residuals vs. predicted concentrations illustrating right-tail positive residuals (`y_true − y_pred > 0`) at extreme contamination levels.
3. [`03_cv_vs_test_comparison.png`](../reports/figures/stage14_final_evaluation/03_cv_vs_test_comparison.png) — Dev 5-fold CV (mean ± SD) vs. Unseen Test $R^2$ across metals and across pre-registered benchmarks.
4. [`04_test_error_by_region_and_tail.png`](../reports/figures/stage14_final_evaluation/04_test_error_by_region_and_tail.png) — Regional test MAE breakdown and top-10% hotspot vs. lower-90% error comparison.

---

## 7. Saved Artifacts & Reproducibility Record

- **Evaluation Script:** [`src/stage14_final_evaluation.py`](../src/stage14_final_evaluation.py) (with top-level pickle-safe [`SchemaRoutedScalerEncoder`](../src/stage10_feature_engineering.py#L389-L482))
- **Saved Final Models (`joblib`-serialized & round-trip verified):**
  - Primary ensembles (`models/final_models/primary_ensemble_{Pb,Cd,Cr,Ni,Zn,Cu,As}.joblib`)
  - Component pipelines (`models/final_models/single_extratrees_{...}.joblib`, `models/final_models/single_huber_log1p_{...}.joblib`)
  - Manifest: [`models/final_models/model_manifest.json`](../models/final_models/model_manifest.json)
- **Experiment Outputs (`experiments/stage14_final_evaluation/`):**
  - [`final_test_metrics_summary.csv`](../experiments/stage14_final_evaluation/final_test_metrics_summary.csv)
  - [`primary_model_cv_vs_test.csv`](../experiments/stage14_final_evaluation/primary_model_cv_vs_test.csv)
  - [`test_predictions_primary_and_benchmarks.csv`](../experiments/stage14_final_evaluation/test_predictions_primary_and_benchmarks.csv)
  - [`test_error_analysis.json`](../experiments/stage14_final_evaluation/test_error_analysis.json)
  - [`experiment_config.json`](../experiments/stage14_final_evaluation/experiment_config.json)
- **Software Environment:** Python `3.11.9` (`macOS-26.6.2-arm64-arm-64bit`), `scikit-learn 1.8.0`, `numpy 2.4.6`, `pandas 3.1.2`, `xgboost 3.2.0`, `joblib 1.6.0`, `random_state = 42`.
- **Applicability Domain Notice:** Metrics in this report certify **within-region predictive performance** on held-out sites drawn from the five studied Tamil Nadu clusters (`test_holdout.csv`). Predictions should not be extrapolated to new geographical regions outside those clusters without local retraining/calibration.
