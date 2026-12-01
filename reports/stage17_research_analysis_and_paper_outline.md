# Stage 17: Research Analysis and Paper Preparation

**Project:** Heavy Metal Soil Contamination Prediction (Tamil Nadu Soils)  
**Scope:** End-to-end synthesis of Stages 1–16 across exploratory data analysis, preprocessing, benchmarking, feature engineering, hyperparameter tuning, stability auditing, ensembling, locked unseen test evaluation, explainable AI, and dashboard operationalization.  
**Data & Split Discipline:** `data/processed/cleaned_soil_dataset.csv` ($N=448$ unique samples; `train_dev` $n=313$ [As $n=305$]; locked `test_holdout` $n=135$ [As $n=129$]), SHA-256 integrity preserved throughout with zero test-set tuning or silent model revision.

---

## Part I: Comprehensive Research Analysis (Tasks 1–15)

### 1. Consolidation of Experimental Progression Across Stages 7–14

Across Stages 7–13, **1,490+ structured model-target-configuration rows** (`experiments/stage12_model_comparison/master_all_experiments_table.csv`) were evaluated on the exact same 5-fold stratified development CV (`StratifiedKFold(n_splits=5, random_state=42)` stratified by `region_cluster`), followed by a one-shot locked evaluation on the 30% unseen test holdout (Stage 14). Using the 6 predictive metals (`Pb, Cd, Cr, Ni, Zn, Cu`) as the composite benchmark—while explicitly retaining non-predictive `As` separately to prevent metric dilution or cherry-picking—the progression of mean 6-metal performance was:

| Stage | Milestone Configuration | Feature Set | 6-Metal Dev CV $R^2$ | 6-Metal Dev CV RMSE | 6-Metal Dev CV MAE | Locked Test $R^2$ | Locked Test MAE |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Stage 7 | `Dummy_Mean` (Zero-Skill Baseline) | — | -0.0112 | 38.6662 | 28.5657 | -0.0109 | 28.8626 |
| Stage 7 | `DecisionTree_Default` | `F_full_primary` | -0.2603 | 43.0958 | 29.7549 | — | — |
| Stage 7 | `DecisionTree_Shallow_d4` | `F_full_primary` | 0.1925 | 34.4844 | 24.4966 | — | — |
| Stage 7 | `LinearRegression_Raw` (OLS Baseline) | `F_full_primary` | 0.3718 | 30.0710 | 20.8246 | 0.3851 | 20.1176 |
| Stage 7 | `LinearRegression_Log1p` | `F_full_primary` | 0.3714 | 30.2314 | 20.0908 | — | — |
| Stage 8 | `RF_Default_Raw` (Untuned 100-Tree RF) | `F_full_primary` | 0.3064 | — | — | — | — |
| Stage 8 | `RF_MultiOutput_6Metals_ScaledY` | `F_full_primary` | 0.3218 | — | — | — | — |
| Stage 8 | `RF_Leaf5_Sqrt_Raw` (Regularized RF) | `F_full_primary` | 0.3756 | — | — | — | — |
| Stage 9 | `ExtraTrees_Raw` (Untuned Leader) | `F_full_primary` | 0.3814 | — | — | — | — |
| Stage 9 | `Ridge_Raw` / `Huber_Log1p` | `F_full_primary` | 0.374 / 0.3665 | — | — | — | — |
| Stage 10 | `ExtraTrees_Raw` (Feature Pruning) | `FE1b_Prune_Coords_And_LandUse` | 0.3975 | — | — | — | — |
| Stage 10 | `Huber_Log1p` (Feature Pruning) | `FE1b_Prune_Coords_And_LandUse` | 0.3863 | — | 19.806 | — | — |
| Stage 11 | `ExtraTrees_Raw_Tuned` | `FE1b_Prune_Coords_And_LandUse` | 0.4051 | 29.4356 | 20.3215 | 0.4046 | 19.7413 |
| Stage 11 | `Huber_Log1p_Tuned` | `FE1b_Prune_Coords_And_LandUse` | 0.3921 | 29.7427 | 19.7658 | 0.4114 | 18.8602 |
| Stage 11 | `Metal-Tailored Best Single` (`FE1b`/`FE8`/`FE0`) | Mixed (`FE1b`, `FE8`, `FE0`) | 0.4082 | 29.2816 | 20.2368 | 0.3984 | 20.2361 |
| Stage 13 | `Ens_SimpleAvg_TreeLinearPair_FE1b` (**Primary**) | `FE1b_Prune_Coords_And_LandUse` | **0.4086** | **29.3166** | **19.8145** | **0.4169** | **19.1222** |

*(Note: Stage 7 also evaluated `F_soil_region` and `F_soil_only` ablations and Leave-One-Region-Out [LORO] spatial CV; Stage 10 evaluated 14 FE configurations plus Raw vs. Log1p vs. Box-Cox; Stage 11 included a 5×4 Nested CV optimism audit; Stage 14 evaluated 8 frozen benchmarks on the unseen holdout.)*

---

### 2. Baseline Model Analysis (Stage 7)

The Stage 7 baselines established critical reference bounds before any complex modeling:

1. **Zero-Skill Reference (`Dummy_Mean`):** Achieved 6-metal CV $R^2 = -0.0112$, RMSE $= 38.6662$ mg/kg, MAE $= 28.5657$ mg/kg (Test $R^2 = -0.0109$, RMSE $= 38.5592$, MAE $= 28.8626$).
2. **Unconstrained Single Tree Overfitting (`DecisionTree_Default`):** Memorized training data (`train R² = 1.000`) while collapsing to CV $R^2 = -0.2603$ across the 6 metals, proving that unregularized greedy partitioning fails catastrophically on $n \approx 250$ training rows per fold. Depth constraint (`DecisionTree_Shallow_d4`) recovered $R^2$ to $+0.1925$, still well below linear models.
3. **Linear Baseline (`LinearRegression_Raw` & `LinearRegression_Log1p`):** OLS on `F_full_primary` immediately captured most of the achievable variance ($R^2 = 0.3718$, MAE $= 20.8246$), while `LinearRegression_Log1p` matched $R^2 = 0.3714$ and cut raw MAE to $20.0908$ mg/kg—demonstrating early that (a) the dominant predictive structure is additive/regional and linear-compatible, and (b) log-scale fitting suppresses right-tail leverage to improve typical absolute error.
4. **Ablation & Spatial Reality Check:** Dropping coordinates and `land_use` (`F_soil_region`) improved OLS CV $R^2$ on `Pb` ($0.499 \to 0.512$), `Ni` ($0.525 \to 0.542$), `Zn` ($0.291 \to 0.308$), and `Cu` ($0.350 \to 0.361$). Conversely, removing `region_cluster` (`F_soil_only`) collapsed OLS $R^2$ to $[-0.056, +0.021]$, and `LORO_5` yielded negative pooled OOF $R^2$ ($-0.284$ to $-0.147$) alongside small positive rank correlations (`Cu` $\rho = +0.186$, `Ni` $+0.172$, `Cr` $+0.139$, `Cd` $+0.112$). Thus, Stage 7 already revealed that `region_cluster` carries the vast majority of variance and out-of-region zero-shot extrapolation fails.

---

### 3. Random Forest Analysis (Stage 8)

Stage 8 systematically dissected Random Forest behavior under sample-size constraints (`n_train ≈ 250/fold`):

- **Default Unconstrained RF Fails to Beat OLS:** `RF_Default_Raw` (`min_samples_leaf=1, max_features=1.0`) achieved `train R²` of $0.841$–$0.932$ but only `6-metal CV R² = 0.3064`, trailing OLS ($0.3718$) by $0.0654$ $R^2$ and displaying high fold instability (including 2 negative-R² folds on `Cd` and 1 on `Cu`).
- **Leaf & Feature Subsampling Regularization (`RF_Leaf5_Sqrt_Raw`):** Constraining `min_samples_leaf=5` and `max_features='sqrt'` lifted 6-metal CV $R^2$ from $0.3064 \to 0.3756$ (`Pb` $0.507$, `Cd` $0.198$, `Cr` $0.381$, `Ni` $0.527$, `Zn` $0.307$, `Cu` $0.334$, `As` $-0.070$), zeroing negative-R² folds across the 6 predictive metals and edging out OLS on mean $R^2$.
- **Multi-Output vs. Independent Single-Target RF:** `RF_MultiOutput_6Metals_ScaledY` ($R^2 = 0.3218$ / $0.3220$) outperformed unregularized `RF_Default_Raw` ($0.3064$) on 5/6 metals because joint multi-target impurity reduction acted as implicit cross-target regularization. However, it still underperformed single-target regularized `RF_Leaf5_Sqrt_Raw` ($0.3756$) on all 6 metals, empirically supporting our Stage 4 choice of independent per-target modeling over coupled multi-output trees—especially given different dominant metal profiles across regions and weak within-region inter-metal correlations ($|\rho| \le 0.11$).
- **Extreme-Tail Error Diagnosis:** `RF_Leaf5_Sqrt_Raw` exhibited 3×–4× higher MAE in the top-10% contamination tail than in the lower-90%, with systematic positive under-prediction bias (e.g., `Cr` top-10% mean bias $+149.91$ mg/kg; sample `TN_SOIL_0142` actual $896.82$ vs. predicted $204.50$ mg/kg).

---

### 4. Multi-Algorithm Benchmarking (Stage 9)

Stage 9 evaluated 9 distinct algorithm families across Raw and Log1p target scales (18 configurations) on `F_full_primary`:

- **Randomization & Regularized Linear Models Led Untuned Performance:** `ExtraTrees_Raw` ranked #1 untuned ($0.381$, overfit gap $0.152$), followed by `RandomForest_Raw` ($0.376$, gap $0.246$), `Ridge_Raw` ($0.374$, gap $0.059$), `Huber_Log1p` ($0.3665$, gap $0.051$, $26.8\%$ MAE reduction vs. `Dummy_Mean`), and `ExtraTrees_Log1p` ($0.366$, $26.9\%$ MAE reduction). Randomized split thresholds in `ExtraTrees` buffered continuous-feature variance better than greedy RF splits on small $n$.
- **Why Untuned Boosting Lagged:** `XGBoost` ($0.329$), `GradientBoosting` ($0.313$–$0.316$), and `HistGB` ($0.304$–$0.307$) substantially underperformed linear and bagging baselines out-of-the-box due to severe overfitting (`train R²` $= 0.70$–$0.81$, overfit gap $= 0.37$–$0.51$), though `GB_Raw` achieved the highest single untuned `Ni` score ($0.537$).
- **Why Kernel/Distance Methods Lagged:** `SVR_RBF` ($0.281$–$0.290$) and `KNN` ($0.280$–$0.283$, `train R² = 1.000`) suffered from 17D Euclidean distance dilution caused by noisy continuous covariates (`lat`, `lon`, `land_use` dummies) drowning out `region_cluster` signals.
- **Scale Trade-off Pattern:** `Raw`-target models consistently produced higher $R^2$ and lower RMSE (optimizing squared error on right-skewed concentrations), whereas `Log1p`-target models (particularly `Huber_Log1p` and `ExtraTrees_Log1p`) substantially lowered MAE by down-weighting upper-tail residuals during training.

---

### 5. Effect of Hyperparameter Tuning & Nested CV Optimism Audit (Stage 11)

Stage 11 conducted systematic grid/randomized hyperparameter tuning on `train_dev` (`FE1b` and `FE8`) alongside a **5×4 Nested CV audit** to measure selection optimism:

1. **Structural Mechanism of Tuning:** Across high-variance model families, tuning converged on aggressive complexity suppression: boosting shifted to shallow stumps (`max_depth = 1–2`), high leaf/child weights (`min_child_weight = 10–20`), and strong L2 penalties (`reg_lambda = 5–25`), while `SVR_RBF` shifted to wide kernels (`gamma = 0.01–0.03`, `C = 10`).
2. **Differential Gains & Optimism Audit (`5×4 Nested CV`):**
   - **Substantial Genuine Stabilization:** `GradientBoosting_Raw` gained $+0.0906$ in outer CV and **$+0.0764$ net in 5×4 Nested CV** ($0.2966 \to 0.3731$); `SVR_RBF_Raw` gained $+0.0807$ outer CV and **$+0.0575$ net Nested CV** ($0.2944 \to 0.3520$); `Huber_Raw` improved by $+0.0833$ ($0.3145 \to 0.3978$); `XGBoost_Raw` improved by $+0.0622$.
   - **Negligible Net Gain for Already-Well-Regularized Anchors:** `ExtraTrees_Raw` improved slightly in outer CV ($0.3975 \to 0.4051$) but had a 5×4 Nested CV score of $0.3953$ (tuning optimism $+0.0098$); `Huber_Log1p` moved from $0.3863 \to 0.3921$ outer CV vs. $0.3862$ Nested CV.
   - **Per-Metal Selection Caution:** Constructing a metal-tailored hybrid (`Benchmark_MetalTailored_Single`) yielded the best Stage 11 CV mean ($0.4082$), but its unseen Test $R^2$ slipped to $0.3984$ (ranking 6th of 8)—demonstrating that per-metal/per-FE greedy model picking on $n=313$ introduced mild selection overfitting compared to a parsimonious unified feature set (`FE1b`).

---

### 6. Effect of Feature Engineering & Target Transformations (Stage 10)

Stage 10 tested 14 engineered feature configurations (`FE0`–`FE8`) across 10 models, three target transformations, and LORO spatial generalization:

1. **Pruning Dominated Expansion (`FE1b_Prune_Coords_And_LandUse`):** Removing `latitude`, `longitude`, and `land_use` raised `ExtraTrees_Raw` 6-metal CV $R^2$ from $0.3814 \to 0.3975$ and `Huber_Log1p` from $0.3665 \to 0.3863$ (MAE $= 19.806$, winning in 3.83/5 folds across metals). Why: within-region spatial autocorrelation is negligible (`within-region Moran's I ≈ 0`) and `land_use` shows no bivariate relationship with metals ($p \ge 0.063$, $\eta^2_H \le 0.010$), so including them injects 6–7 nuisance dimensions that dilute tree splits, linear degrees of freedom, and kernel distances.
2. **Targeted Domain Chemistry Helps Specific Metals (`FE8_Pruned_SoilRegion_Plus_Chem`):** Adding continuous chemical interaction/log-soil proxies (`FE8`) improved metals with genuine soil-matrix associations—specifically `Ni` ($0.5420$, $\Delta\rho = +0.0701$, 5/5 fold wins), `Zn` ($0.3420$, 5/5 MAE fold wins), and `Cu` ($0.3821$, 5/5 R²/MAE/$\rho$ fold wins)—yet slightly degraded `Pb` and `Cr` relative to parsimonious `FE1b`, making `FE1b` the safer overall backbone while `FE8` highlights soil-specific chemistry.
3. **Why Complex Feature Expansions Failed:** Interaction expansions, polynomial terms, and discretized bins (`FE2`, `FE4/4b`, `FE6a`, `FE6b`, `FE7a/7b`) consistently degraded or failed to improve CV due to high parameter-to-sample variance at $n \approx 250$/fold.
4. **Target Transformations (`Raw` vs. `Log1p` vs. `Box-Cox`):** `log1p(y)` outperformed `Box-Cox` on $R^2$ and RMSE across all 5 tested model families, providing superior tail stabilization without fitting extra power-transform parameters on small fold samples.
5. **LORO Spatial Ablation Confirmation:** Even `SoilOnly_Plus_Chem` under LORO CV remained strongly negative in $R^2$ ($-1.19$ to $-2.18$), confirming that soil chemistry proxies cannot replace local baseline offsets when transferring to completely unseen regions.

---

### 7. Individual Models vs. Ensembles (Stage 13)

Stage 13 benchmarked 13 ensembles (4 Simple Averages, 4 Regularized Simplex Weightings, 5 Inner-OOF Stackers) against tuned single models:

- **Top Ensemble:** `Ens_SimpleAvg_TreeLinearPair_FE1b`—an equal 50/50 unweighted blend of `ExtraTrees_Raw (FE1b)` and `Huber_Log1p (FE1b)`—ranked #1 overall (6-metal CV $R^2 = 0.4086 \pm 0.0838$, RMSE $= 29.3166$, MAE $= 19.8145$, Spearman $\rho = 0.6143$, overfit gap $= 0.0501$).
- **Consistency Gains over Best Single Model (`ExtraTrees_Raw`):** `Ens_SimpleAvg_TreeLinearPair_FE1b` beat `ExtraTrees_Raw` MAE in **5/5 folds on `Cd`, `Ni`, `Zn`, and `As`**, **4/5 folds on `Pb` and `Cr`**, and **3/5 folds on `Cu`**, while reducing `R²` variance (`SD = 0.0838`) and test error simultaneously (`Test R² = 0.4169`, `Test RMSE = 28.2096`, `Test MAE = 19.1222`). Notably, `Huber_Log1p` alone had the lowest single Test MAE ($18.8602$), whereas `ExtraTrees_Raw` protected `R²`/RMSE; blending them resolved the Raw vs. Log1p objective trade-off cleanly.
- **Why Learned Stacking Underperformed:** Unconstrained `RidgeCV` stacking ($R^2 = 0.4004$) and `Huber10` stacking ($0.3853$) performed worse than equal-weight averaging. Inspection of `experiments/stage12_model_comparison/oof_residual_correlations.csv` explains why: pairwise OOF residual correlations across all tuned families span **$r = 0.9719$ to $0.9966$** (`ExtraTrees_Raw` vs. `SVR_RBF_Log1p` $0.9719$; vs. `XGBoost_Raw` $0.9762$; vs. `Huber_Log1p` $0.9816$; `Huber_Raw` vs. `Ridge_Raw` $0.9966$). Fitting meta-learners on 6 nearly collinear prediction vectors using $n=250$ inner rows produced unstable, opposing weights that amplified variance out-of-fold. Equal weighting (`TreeLinearPair`) avoids meta-parameter variance entirely while still exploiting genuine inductive-bias and target-scale diversity (`tree + raw squared loss` vs. `linear + log1p Huber loss`).
- **Metal-Specific Nuance:** On `Zn`, single `ExtraTrees_Raw (FE8)` ($0.3451$) slightly exceeded all `FE1b` ensembles ($\max = 0.3432$ CV), showing that `Zn` responds specifically to `FE8` organic/chemical terms rather than pure `FE1b` ensembling.

---

### 8. Per-Metal Performance Breakdown (Stages 7–15)

Each heavy metal exhibits a distinct predictability tier governed by regional contrast strength ($\eta^2_H$), organic/textural coupling, and extreme hotspot skewness:

| Metal | Target Range (EDA) & Skew | Region KW $\eta^2_H$ (Full) | Best Dev CV $R^2$ (Single / Config) | Primary Ens Dev CV $R^2$ | Primary Ens Test $R^2$ ($z$ vs CV) | Primary Ens Test RMSE / MAE | Primary Ens Test $\rho$ | Predictability Tier |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Ni** | Right-skewed (`log1p` beneficial) | 0.469 | 0.5508 (`ET_Raw FE8`) / 0.5564 (`Ens`) | 0.5564 $\pm$ 0.0588 | **0.5424** ($z=-0.238$) | 22.99 / 14.73 | 0.6399 | **High** (Region + `soc_pct` + texture) |
| **Pb** | Right-skewed (+0.28 log1p skew) | 0.492 | 0.5259 (`ET_Raw FE1b`) / 0.5303 (`Ens`) | 0.5303 $\pm$ 0.0812 | **0.5092** ($z=-0.259$) | 20.09 / 13.70 | 0.6552 | **High** (Region-dominated; `log1p` aids MAE) |
| **Cr** | Strong right tail (+0.005 log1p skew) | 0.586 | 0.4133 (`RF_Raw FE0`) / 0.4115 (`Ens`) | 0.4115 $\pm$ 0.1053 | **0.4905** ($z=+0.750$) | 66.94 / 42.57 | **0.7906** | **Moderate-High** (Strong rank order $\rho=0.791$; severe top-10% tail MAE 157.63 vs 29.26) |
| **Cu** | Skew +1.39 (+0.03 log1p skew) | 0.369 | 0.3835 (`ET_Raw FE8`) / 0.3840 (`Ens`) | 0.3840 $\pm$ 0.0757 | **0.3821** ($z=-0.025$) | 19.19 / 14.54 | 0.5750 | **Moderate** (Region + `soc_pct` + clay/silt texture) |
| **Zn** | Skew +0.19 log1p | 0.315 | 0.3451 (`ET_Raw FE8`) | 0.3387 $\pm$ 0.1027 | **0.3551** ($z=+0.160$) | 39.65 / 28.89 | 0.5326 | **Moderate** (Region + `soc_pct`; `FE8` aids single tree) |
| **Cd** | Extreme skew (+2.43) | 0.340 | 0.2309 (`ET_Raw FE1b`) | 0.2308 $\pm$ 0.0777 | **0.2219** ($z=-0.114$) | 0.3892 / 0.2973 | 0.5110 | **Low-Moderate** (Hotspot variance limits $R^2$; decent rank $\rho=0.511$) |
| **As** | Non-spatial (Moran's $I=+0.011$) | 0.026 | -0.0221 (`SVR_RBF` / near 0) | -0.0277 $\pm$ 0.0398 | **0.0168** ($z=+1.117$) | 2.65 / 2.00 | — | **Non-Predictable** (Only 3.62% MAE reduction over dummy mean; effectively pure noise under available features) |

---

### 9. Explainability Analysis Findings (Stage 15)

Stage 15 combined intrinsic weights (tree MDI and `Huber_Log1p` standardized log-space coefficients), grouped compositional permutation importance (Dev OOF and Test holdout), exact 128-coalition Shapley values (SHAP efficiency error $\le 5.68 \times 10^{-14}$), 1D PDPs, and sample-level waterfall decompositions (`TN_SOIL_0319`, `TN_SOIL_0142`, `TN_SOIL_0209`, `TN_SOIL_0440`):

1. **Dominance of `region_cluster`:** `region_cluster` accounted for **71.37%–88.47%** of Dev Mean |SHAP| across the 6 predictive metals (and **71.35%–88.94%** on Test), with grouped Dev OOF permutation $\Delta R^2$ spanning **+0.4820 to +1.1188** (`Ni` $+1.1188$, `Pb` $+1.0124$, `Cr` $+0.8087$, `Cu` $+0.6929$, `Zn` $+0.6064$, `Cd` $+0.4820$). `region_cluster` is a spatial proxy capturing unmeasured geological parent material and regional anthropogenic/industrial belts rather than a physical causal soil mechanism.
2. **Modest, Physically Plausible Secondary Soil Signals:** Testing the 6 intrinsic soil features as a joint block (`all_intrinsic_soil_group`) revealed measurable predictive contributions **after accounting for region**:
   - `Ni`: Dev OOF permutation $\Delta R^2 = +0.0808$ (with `soc_pct` positive PDP span $+12.68$ mg/kg and `texture_group` $\Delta R^2 = +0.0214$).
   - `Cu`: Dev OOF $\Delta R^2 = +0.0466$ (`texture_group` $\Delta R^2 = +0.0397$, `soc_pct` PDP span $+7.81$ mg/kg).
   - `Zn`: Dev OOF $\Delta R^2 = +0.0094$ (`soc_pct` PDP span $+15.18$ mg/kg, matching `FE8` findings).
   - `Cr` ($+0.0177$), `Pb` ($+0.0105$), and `Cd` ($+0.0014$) showed small positive joint soil contributions, while `As` was negative ($-0.0024$).
   - These associations (`soc_pct` and fine clay/silt retention with `Ni`, `Cu`, `Zn`) align with established soil geochemistry (chelation by organic matter and cation sorption on phyllosilicate clay surfaces), though they remain strictly correlational here.
3. **Methodological Discrepancies Exposed:**
   - **MDI Hallucination on `As`:** `ExtraTrees` MDI assigned **51.03%** of split impurity reduction on `As` to continuous soil features (`soil_ph`, `soil_ec_dSm`, `soc_pct`, texture) even though `As` OOF permutation $\Delta R^2$ was $\le 0$. High-cardinality continuous predictors attract spurious tree splits when target variance is uninformative.
   - **Compositional Collinearity Pitfall:** Individual single-feature permutation of `clay_pct` or `sand_pct` underestimates textural impact because `clay + silt + sand = 100.000%`. Permuting the joint `texture_group` block recovers true textural leverage (`Cu` $+0.0397$, `Ni` $+0.0214$), whereas marginal permutation creates physically impossible composition vectors (`sum != 100%`).
   - **Dual-Scale Model Attribution Differences:** On `Cr` and `Cd`, `ExtraTrees_Raw` gives larger raw-unit SHAP magnitude to high-concentration industrial regions (squared-loss alignment), whereas `Huber_Log1p` produces proportional multiplicative adjustments across regions—explaining why blending them balances tail spikes and typical accuracy.

---

### 10. Model Stability and Cross-Validation Variability (Stage 12)

Comparing fold-level behavior across Stages 7–13 (`experiments/stage12_model_comparison/fold_inconsistency_diagnostics.csv`):

- **Collapse of Negative-R² Folds:** Untuned `RF_Default_Raw` experienced $2/5$ negative-R² folds on `Cd` (`min = -0.1986`) and $1/5$ on `Cu` (`min = -0.0469`), and `DecisionTree_Default` failed across nearly all folds. After `FE1b` pruning and Stage 11 tuning, **0 out of 420** fold-target evaluations across the 14 tuned models × 6 predictive metals fell below $R^2 = 0$.
- **Inter-Fold Dispersion Remains Inherent to Data Tail Outliers:** Even for `Ens_SimpleAvg_TreeLinearPair_FE1b`, 6-metal CV $R^2$ standard deviation across the 5 folds is $\pm 0.0838$, driven largely by fold assignment of top-10% concentration hotspots (e.g., `Cr` fold SD $\pm 0.1053$, `Zn` $\pm 0.1027$, vs. tighter `Ni` $\pm 0.0588$).
- **Overfitting Control:** Tuning + pruning + `TreeLinearPair` ensembling compressed the train-minus-CV $R^2$ gap from $0.40$–$1.00$ (untuned trees/boosting/KNN) down to **`0.0501`**, matching the bias-variance profile of regularized linear models (`Ridge_Raw` gap `0.059`, `Huber_Log1p` gap `0.051`).

---

### 11. Development CV vs. Final Unseen Test Performance (Stage 14)

Comparing 5-fold Dev CV ($n=313$) against the locked 30% unseen test holdout ($n=135$, `As` $n=129$):

- **Exact Generalization Calibration Within Sampling Noise:** Every predictive metal's Test $R^2$ for `Primary_Ens_TreeLinearPair_FE1b` fell strictly within **$|z| \le 0.75$** of its Dev CV fold mean $\pm$ SD:
  - `Pb`: $0.5303 \pm 0.0812 \to 0.5092$ ($z = -0.259$)
  - `Cd`: $0.2308 \pm 0.0777 \to 0.2219$ ($z = -0.114$)
  - `Cr`: $0.4115 \pm 0.1053 \to 0.4905$ ($z = +0.750$)
  - `Ni`: $0.5564 \pm 0.0588 \to 0.5424$ ($z = -0.238$)
  - `Zn`: $0.3387 \pm 0.1027 \to 0.3551$ ($z = +0.160$)
  - `Cu`: $0.3840 \pm 0.0757 \to 0.3821$ ($z = -0.025$)
  - `As`: $-0.0277 \pm 0.0398 \to +0.0168$ ($z = +1.117$, still negligible $3.62\%$ MAE gain over dummy)
- **Zero Optimism Leakage:** Composite 6-metal Test $R^2$ ($0.4169$) slightly exceeded Dev CV ($0.4086$), Test RMSE dropped ($29.3166 \to 28.2096$), and Test MAE improved ($19.8145 \to 19.1222$, $-33.7\%$ vs. `Dummy_Mean` $28.8626$). This confirms zero leakage from imputation (`soil_ec_dSm`), feature pruning, tuning, or ensemble selection.
- **Persistent Tail Error Structure:** On the unseen test set, the **top-10% hotspot MAE vs. lower-90% MAE ratio** remained severe across every target: `Cr` **$157.63$ vs. $29.261$ ($5.4\times$)**, `Pb` $39.984$ vs. $10.659$ ($3.8\times$), `Ni` $36.404$ vs. $12.228$ ($3.0\times$), `Cu` $32.964$ vs. $12.406$ ($2.7\times$), `Zn` $61.902$ vs. $25.070$ ($2.5\times$), `Cd` $0.718$ vs. $0.249$ ($2.9\times$), `As` $6.114$ vs. $1.542$ ($4.0\times$). Thus, within-region generalization is honest and well-calibrated for typical/background soils, but extreme industrial spikes remain unresolvable from ambient topsoil covariates alone.

---

### 12. Data Limitations and Generalization Concerns

1. **Structural & Provenance Artifacts Discovered in EDA/Cleaning:**
   - Raw `DataSet.csv` contained 3 exact trailing duplicate rows (`TN_SOIL_0006`–`0008`), removed in Stage 3 ($451 \to 448$).
   - Several predictors exhibit hard truncation/clamping boundaries: **35 rows (7.8%)** clamped at `soc_pct = 0.15%`, **91 rows (20.2%)** with `silt_pct < 5%` (bimodal), **28 rows** aligned exactly on `lon = 80.30°E`, and **6 rows** at `lat = 13.50°N` (including 3 distinct samples sharing `(13.5, 80.3)`).
   - **Zero within-region spatial autocorrelation** (`mean within-region Moran's I = -0.039 to +0.004`), complete invariance of `land_use` ($p \ge 0.063, \eta^2_H \le 0.010$) and `sampling_year` ($p \ge 0.318$), and near-zero regional separation in soil properties (`Kruskal-Wallis p >= 0.066` except weak `clay_pct p=0.026, η²_H=0.016`) strongly raise the **hypothesis** that the dataset may be semi-synthetic, winsorized, or spatially jittered/anonymized around regional Tamil Nadu baselines rather than raw continuous field-survey coordinates. This must be explicitly stated so no downstream reader over-interprets `lat`/`lon` or `land_use` nulls as universal physical laws.
2. **Severe Regional Proxy Confounding:** Global inter-metal correlations (`Zn-Cu ρ=+0.34`, `Pb-Zn ρ=-0.33`) collapse within region (`|ρ| <= 0.11`). Models primarily learn regional geochemical baselines plus minor `soc_pct`/textural shifts.
3. **Failure of Out-of-Region (LORO) Extrapolation:** Pooled LORO $R^2$ is negative across all tested models and feature sets ($-0.147$ to $-2.18$). The model **cannot** be deployed zero-shot to unsampled districts or states outside the 5 `region_cluster` regimes without local calibration samples.
4. **Unmeasured Point-Source Drivers:** Missing covariates—such as distance to industrial effluents, tanneries/foundries, smelting/mining corridors, groundwater irrigation, redox/Eh, CEC, Fe/Mn oxyhydroxide oxides, and parent lithology—prevent accurate magnitude estimation of top-10% contamination spikes.
5. **Sample Size & Target-Specific Failure:** $n=313$ limits the complexity of multi-way interactions and meta-learners, while `As` lacks predictive signal under these covariates ($R^2 \approx 0.017$ on Test) and should be excluded from operational prediction claims.

---

### 13. Scientifically Meaningful Findings (Observed Evidence vs. Hypotheses)

| Category | Verified Experimental Finding (Observed) | Scientific Interpretation / Explicit Hypothesis (Unverified Causation) |
| :--- | :--- | :--- |
| **Spatial Hierarchy** | `region_cluster` drives 71–89% of SHAP attribution; global Moran's $I$ ($+0.267$ to $+0.504$) drops to $\approx 0$ within regions (`Pb, Cd, Cr, Ni, Zn, Cu`); LORO $R^2 < 0$. | *Hypothesis:* Trace-metal variance across Tamil Nadu sampling zones is primarily governed by macro-scale lithogenic/industrial baseline regimes rather than local topsoil pH/EC gradients alone. |
| **Geochemical Coupling** | After controlling for `region_cluster`, `soc_pct` exhibits consistent positive rank/PDP associations with `Ni` ($\rho=+0.26$, PDP $+12.68$), `Cu` ($\rho=+0.21$, $+7.81$), and `Zn` ($\rho=+0.12$, $+15.18$), and joint `texture_group` permutation adds $\Delta R^2 = +0.0397$ (`Cu`) and $+0.0214$ (`Ni`). | *Hypothesis:* Compatible with organic-matter complexation/chelation and fine clay-silt cation sorption retaining Cu, Ni, and Zn above regional baselines—cannot be proven causal without mechanistic soil speciation data. |
| **Arsenic Decoupling** | `As` lacks regional clustering ($\eta^2_H = 0.026$, Moran's $I = +0.011, p=0.551$), shows negative/near-zero CV & Test $R^2$ ($-0.0277 \to +0.0168$), and triggers spurious 51.03% continuous MDI splits. | *Hypothesis:* `As` variability in this cohort is likely driven by unmeasured micro-scale hydrogeochemical/redox processes (or analytical noise near low concentrations `MAE ≈ 2.0 mg/kg`), independent of surface industrial/soil covariates. |
| **Small-$n$ Tabular Learning** | Pruning uninformative covariates (`FE1b`) + equal-weight blending of Raw `ExtraTrees` and `Log1p` `Huber` (`0.4169` Test $R^2$) outperformed tuned GBDTs, SVR, neural/distance methods, multi-output RF, and RidgeCV stacking ($r \ge 0.972$ prediction collinearity). | *Empirical Principle:* Under $n \approx 300$ and heavy right-skewed targets, objective-scale complementarity (`Raw L2` + `Log1p Huber`) plus dimensionality pruning yields stronger variance reduction than learned stacking meta-models. |
| **Explainability Hygiene** | Standard MDI misattributed 51% importance to noise on `As`, and marginal permutation underestimated `clay`/`silt` effects due to 100% texture closure. | *Methodological Insight:* Soil ML papers must pair grouped compositional permutation with OOF/held-out SHAP rather than relying on default tree MDI. |

---

### 14. Potential Research Contributions Supported Strictly by Results

Without exaggerating performance ($R^2 \approx 0.22$–$0.54$ across 6 metals, zero predictability on `As`, no out-of-region zero-shot transfer), four defensible, evidence-backed contributions emerge:

1. **Leakage-Audited Multi-Stage Benchmarking Protocol for Small-$n$ Soil Geochemistry:** Demonstrates end-to-end methodological rigor—duplicate removal, locked 70:30 stratified holdout verified by SHA-256, 5×4 Nested CV tuning-optimism quantification, OOF residual correlation auditing ($r \ge 0.972$), and explicit negative-result reporting (`As`, LORO failure, `DecisionTree`/`KNN` overfitting).
2. **Evidence-Based Case for Parsimony & Dual-Scale Objective Ensembling (`TreeLinearPair`):** Empirically proves why combining a variance-reduced non-parametric tree in raw space (`ExtraTrees_Raw`) with a robust linear estimator in log-space (`Huber_Log1p`) resolves the squared-error vs. absolute-error trade-off on skewed environmental targets and beats meta-learned stacking under high model collinearity.
3. **Diagnostic Explainability Framework for Compositional & Spatially Confounded Soil Data:** Exposes two common pitfalls in environmental ML literature—MDI inflation on non-informative targets (`As`) and marginal permutation failure under 100% sand-silt-clay closure—and resolves them using grouped compositional permutation + exact Shapley decompositions partitioned by `train_dev` vs. `test_holdout`.
4. **Reproducible Interactive Research System (Stage 16 Dashboard):** Provides an auditable, modular research interface bridging EDA, live CV experiment logging (locked away from the test set), XAI inspection, uncertainty-aware single-sample inference (distinguished from lab ICP-MS/AAS assays), and frozen test evaluation.

---

### 15. Suggested Research Questions & Paper Objectives

**Primary Research Questions (RQs):**
- **RQ1 (Predictability & Spatial Confounding):** To what extent can topsoil physicochemical properties (`pH`, `EC`, `SOC`, `clay/silt/sand`) and regional zone indicators predict seven trace metals (`Pb, Cd, Cr, Ni, Zn, Cu, As`) in Tamil Nadu soils, and how does prediction generalize within vs. across geographic regions (Stratified CV vs. LORO CV)?
- **RQ2 (Algorithmic & Objective-Scale Trade-offs):** On small-sample ($N=448$), right-skewed geochemical datasets, how do linear, bagging, boosting, kernel, and distance-based learners—combined with `Raw`, `Log1p`, and `Box-Cox` target scales and feature pruning—trade off $R^2$/RMSE sensitivity against MAE tail robustness?
- **RQ3 (Ensemble Collapse vs. Complementarity):** Why do learned stacking meta-models degrade under high inter-family OOF residual collinearity ($r > 0.97$), and can simple dual-scale averaging (`ExtraTrees_Raw` + `Huber_Log1p`) systematically improve fold-level consistency and unseen test generalization?
- **RQ4 (Explainability Under Compositional & Proxy Confounding):** After stripping regional proxy effects, which intrinsic soil properties exhibit reproducible out-of-sample explanatory signal across metals, and how do MDI, compositional block permutation, and exact Shapley values diverge?

**Paper Objectives:**
1. Quantify metal-specific predictability limits and within-region vs. cross-region generalization boundaries using a strictly leakage-free pipeline.
2. Benchmark and explain model-family, regularization, feature-pruning (`FE1b`/`FE8`), and target-scale (`Raw`/`Log1p`/`Box-Cox`) dynamics under small-$n$ constraints with Nested CV optimism audits.
3. Evaluate whether dual-scale parsimonious ensembling yields superior stability and unseen test accuracy compared to individual tuned models and constrained/unconstrained stackers.
4. Establish a non-causal, composition-aware XAI interpretation pipeline separating macro-regional proxies from secondary soil chemistry drivers and hotspot residual limitations.

---

## Part II: Structured Research Paper Outline (14 Sections)

> **Working Title Suggestion:** *Parsimonious Dual-Scale Learning and Compositional Explainability for Multi-Metal Soil Contamination Prediction: Empirical Bounds, Spatial Confounding, and Generalization Audits*

### 1. Abstract
- **Context & Problem:** Multi-metal topsoil concentration prediction (`Pb, Cd, Cr, Ni, Zn, Cu, As`) across $N=448$ Tamil Nadu soil samples (`ICP-MS / AAS`, `0–15 cm`) using accessible physicochemical covariates and regional clusters.
- **Methodology:** Strictly leakage-audited pipeline (deduplication, locked 70:30 `region_cluster`-stratified split, 5-fold Stratified CV, 5×4 Nested CV, LORO spatial ablation, 14 FE sets, 9 ML families × Raw/Log1p/Box-Cox, 13 ensembles, and exact Shapley + grouped compositional permutation XAI).
- **Key Quantitative Results:** On the unseen holdout ($n=135$), a simple 50/50 dual-scale blend of tuned `ExtraTrees_Raw` and `Huber_Log1p` on pruned `FE1b` achieved composite 6-metal Test $R^2 = 0.4169$ (`Ni` $0.542$, `Pb` $0.509$, `Cr` $0.491$ / $\rho=0.791$, `Cu` $0.382$, `Zn` $0.355$, `Cd` $0.222$), reducing Test MAE by $33.7\%$ (`19.12` vs. `28.86` mg/kg dummy baseline), while `As` proved non-predictable ($R^2 = 0.017$) and LORO out-of-region $R^2$ collapsed below zero.
- **Takeaway:** `region_cluster` drives 71–89% of predictive SHAP signal, `soc_pct` and fine texture carry genuine secondary signal (`Ni, Cu, Zn`), extreme top-10% spikes remain unresolvable without point-source features, and parsimonious dual-scale averaging outperforms learned stacking under high model collinearity ($r \ge 0.972$).

### 2. Introduction
- Environmental monitoring challenge: heavy metal risk screening vs. costly `ICP-MS / AAS` laboratory assays; why routine topsoil covariates (`pH, EC, SOC, texture`) are often proposed as cheaper proxies.
- Core methodological gaps in environmental ML literature: leakage across imputation/tuning/splitting, conflating spatial interpolation with physical causation, default MDI misinterpretation under compositional closure (`clay+silt+sand=100%`), ignoring skewed tail bias (`Raw` vs. `Log1p`), and omitting negative targets/LORO failures.
- Explicit statement of RQs 1–4 and the four verifiable contributions from Section 14.

### 3. Related Work
- **Soil Heavy Metal Spatial & Pedotransfer ML:** Linear geostatistics/regression vs. Random Forests, ExtraTrees, GBDTs, and SVMs for trace-element mapping.
- **Spatial Confounding & Validation in Geo-Environmental ML:** Stratified random CV vs. spatial/regional block CV (LORO) and why coordinate inclusion induces overfitting in small clustered surveys.
- **Compositional Data & Environmental XAI:** Aitchison simplex closure (`clay+silt+sand=100%`), limits of Gini MDI vs. OOF/test grouped permutation and Shapley attributions.
- **Small-$n$ Tabular Ensembling & Target Skewness:** Objective trade-offs between L2/RMSE and log-space/Huber MAE estimators; stacking instability under correlated base predictors.

### 4. Dataset and Study Context
- **Source & Provenance (`Stage 1` & `Stage 3`):** $451 \to 448$ unique surface (`0–15 cm`) samples (`TN_SOIL_0001`–`0448`, `2021–2024`, `ICP-MS / AAS EPA 3050B`, `qc_status=PASSED`) after removing 3 trailing byte-for-byte duplicate rows; handling missingness (`soil_ec_dSm` $1.33\%$, `arsenic_mg_kg` $3.10\%$) without fabricating/deleting physical extremes (`Stage 3`).
- **EDA Characteristics (`Stage 2`):** Exact $100.000\%$ soil-texture closure ($r_{\text{silt,sand}} = -0.72$, $r_{\text{clay,silt}} = -0.59$); right-skewed targets (`Cd` $+2.43$, `Cr`/`Cu`/`Zn`/`Pb` normalized under `log1p`); regional contrast ($\eta^2_H = 0.315$–$0.586$ for 6 metals vs. `As` $0.026$); flat `land_use` ($p \ge 0.063$) and `sampling_year` ($p \ge 0.318$); boundary clampings (`soc_pct=0.15%`, `silt<5%`, `lon=80.30°E`, `lat=13.50°N`) and zero within-region Moran's $I$.

### 5. Methodology
- **Problem Formulation (`Stage 4`):** Independent continuous per-metal regression (`multiple_independent_continuous_regression`) as primary task over joint multi-output trees (justified empirically in Stage 8); exclusion of `sample_id`, `sampling_year`, and cross-metal predictors (`configs/task_definition.json`).
- **Splitting & Leakage Guardrails (`Stage 5`):** Locked 70:30 `region_cluster`-stratified split (`train_dev` $n=313$, `test_holdout` $n=135$), inner 5-fold `StratifiedKFold(random_state=42)` + 5-fold LORO, SHA-256 checksum enforcement on splits and test holdout.
- **Evaluation Protocol:** Multi-metric evaluation ($R^2$, RMSE, MAE, Spearman $\rho$) separately per metal plus 6-metal composite (`Pb, Cd, Cr, Ni, Zn, Cu`), keeping `As` unhidden as an explicit negative control; z-score calibration check between Dev CV and Test.

### 6. Data Preprocessing
- **Model-Family-Specific Pipelines (`Stage 6`, `src/stage6_preprocessing.py`):** Zero-leakage fold-fitted median imputation (`soil_ec_dSm` dev median `0.589`), asymmetric `log1p` transform on `[soil_ec_dSm, soc_pct]` for non-tree pipelines, collinearity-aware encoding (`linear_ols`: drop `sand_pct`, `drop='first'` 14 cols; `linear_regularized`: `StandardScaler`, symmetric OHE 17 cols; `distance_kernel_nn`: `RobustScaler`, 17 cols; `tree`: 17 cols).
- **Feature Guardrails:** Automated enforcement preventing target/ID/year leakage and verifying column bounds before model fitting.

### 7. Experimental Setup
- **Progression Architecture (Stages 7–14):** Baseline establishment (`Dummy`, `OLS`, `DecisionTree`) $\to$ RF diagnostic (`Default`, `Leaf5_Sqrt`, `MultiOutput`) $\to$ 9-family benchmark (`Raw` vs. `Log1p`) $\to$ 14-config feature engineering & `Raw`/`Log1p`/`Box-Cox` comparison $\to$ grid/random tuning + 5×4 Nested CV audit $\to$ 13 ensemble architectures $\to$ locked test evaluation.
- **Operationalized Research Dashboard (`Stage 16`):** Modular web laboratory built over the frozen pipeline enabling interactive Dev CV experiments while locking the unseen test set and predictions behind SHA-256 verification.

### 8. Model Benchmarking
- **Baselines (`Stage 7`):** Contrast `DecisionTree_Default` ($-0.2603$) vs. `OLS_Raw` ($0.3718$) vs. `OLS_Log1p` (lower MAE $20.09$), `F_soil_only` collapse ($-0.056$ to $+0.021$), and LORO failure ($-0.284$ to $-0.147$).
- **RF & Multi-Output Diagnostics (`Stage 8`):** Why `RF_Leaf5_Sqrt_Raw` ($0.3756$) beats `RF_Default_Raw` ($0.3064$) and `RF_MultiOutput_6Metals_ScaledY` ($0.3218$); early evidence of $3\times$–$4\times$ top-10% hotspot MAE asymmetry.
- **9-Family Comparison (`Stage 9`):** `ExtraTrees_Raw` ($0.381$), `Ridge_Raw` ($0.374$), `Huber_Log1p` ($0.3665$, $-26.8\%$ MAE) vs. overfitting untuned boosting (`XGBoost` $0.329$, `GB` $0.313$–$0.316$, `HistGB` $0.304$–$0.307$) and 17D distance dilution (`SVR` $0.281$–$0.290$, `KNN` $0.280$–$0.283$).
- **Feature Pruning & Target Scaling (`Stage 10`):** `FE1b` noise pruning ($0.3814 \to 0.3975$ for `ET_Raw`, $0.3665 \to 0.3863$ for `Huber_Log1p`), metal-specific `FE8` gains (`Ni` $0.5420$, `Zn` $0.3420$, `Cu` $0.3821$), failure of complex interactions (`FE2–FE7b`), and superiority of `log1p` over `Box-Cox`.

### 9. Hyperparameter Optimization
- **Regularization Shifts (`Stage 11`):** Shallow boosting (`max_depth=1–2`, `min_child_weight=10–20`, `reg_lambda=5–25`) and smooth SVR (`gamma=0.01–0.03`, `C=10`) eliminating fold collapse ($0/420$ negative folds across Stage 12).
- **5×4 Nested CV Optimism Audit:** Genuine net gains for `GradientBoosting` ($+0.0764$ Nested CV) and `SVR_RBF` ($+0.0575$) vs. minimal ceiling movement for already-tuned `ExtraTrees_Raw` ($0.3953$ Nested vs. $0.4051$ Outer) and `Huber_Log1p` ($0.3862$ vs. $0.3921$); cautionary over-selection observed in `Benchmark_MetalTailored_Single` ($0.4082$ CV $\to 0.3984$ Test).

### 10. Ensemble Experiments
- **OOF Residual Collinearity Analysis (`Stage 12`):** Empirical correlation matrix ($r = 0.9719$–$0.9966$) across tuned families explaining limited stacking headroom.
- **Comparative Ensemble Performance (`Stage 13`):** 13 candidates comparing Simple Averages, Simplex Weightings, and Inner-OOF Stackers. Why `Ens_SimpleAvg_TreeLinearPair_FE1b` ($0.4086$ CV, $0.0501$ overfit gap) beat `RidgeCV` ($0.4004$) and `Huber10` ($0.3853$) stackers and achieved 4–5/5 fold MAE wins over `ExtraTrees_Raw` across `Cd, Ni, Zn, Pb, Cr`.

### 11. Explainability Analysis
- **Multi-Method Attribution (`Stage 15`):** Intrinsic MDI / log-Huber coefficients, grouped compositional Dev OOF & Test permutation importance, exact 128-coalition Shapley values (efficiency error $\le 5.68 \times 10^{-14}$), 1D PDPs, and four individual sample waterfall case studies (`TN_SOIL_0319`, `TN_SOIL_0142`, `TN_SOIL_0209`, `TN_SOIL_0440`).
- **Substantive vs. Spurious Signals:** Regional proxy dominance (71–89% SHAP), verified secondary `soc_pct` + `texture_group` signal on `Ni, Cu, Zn`, MDI inflation ($51.03\%$ noise splits on `As`), and compositional closure artifacts (`clay+silt+sand=100%`). Explicit separation of predictive association from physical causation.

### 12. Results and Discussion
- **Locked Unseen Test Evaluation (`Stage 14`):** Full 8-benchmark Test comparison table (`Primary_Ens_TreeLinearPair_FE1b` #1 at $R^2=0.4169$, RMSE $=28.2096$, MAE $=19.1222$, $\rho=0.6174$), per-metal CV-vs-Test calibration ($|z| \le 0.75$ for all 6 predictive metals), and hotspot tail breakdown (`Cr` top-10% MAE $157.63$ vs. $29.26$ lower-90%).
- **Synthesis Against RQs 1–4:** Connecting spatial baseline dominance, small-$n$ parsimony, objective-scale synergy, and non-predictability of `As` into a cohesive environmental ML discussion.

### 13. Limitations
- Potential semi-synthetic/winsorization/spatial-anonymization artifacts (3 raw duplicates, 35 `soc_pct=0.15%` clamps, 91 `silt<5%`, 28 `lon=80.30°E`, zero within-region Moran's $I$, flat `land_use`/`year`).
- Complete failure of out-of-region LORO transfer ($R^2 < 0$): model is strictly scoped to within-cohort Tamil Nadu regional strata.
- Absence of point-source industrial/hydrogeochemical covariates (`Fe/Mn oxides`, `CEC`, `redox`, effluent proximity) causing $2.5\times$–$5.4\times$ upper-tail hotspot under-prediction.
- Small sample size ($N=448$) constraining interaction complexity and meta-learning, plus zero predictive utility for `As`.

### 14. Conclusion and Future Work
- **Summary of Verified Conclusions:** Honest predictive ceilings ($R^2 = 0.22$–$0.54$ across `Cd–Ni`), value of `FE1b` pruning + `TreeLinearPair` blending, and imperative of leakage-free, composition-aware validation.
- **Concrete Future Work:** Collect true un-clamped geospatial coordinates with land-use/effluent distance, `CEC`, `Fe/Mn` oxides, and redox covariates; evaluate spatial kriging / hybrid residual kriging where within-region Moran's $I > 0$; test two-stage quantile/extremes modeling for top-10% hotspot screening; and evaluate cross-region transfer via domain adaptation when additional Tamil Nadu districts are sampled.
