# Stage 10: Feature Engineering Investigation Report

**Project:** Machine Learning for Heavy Metal Soil Contamination Prediction  
**Stage:** 10 — Feature Engineering Investigation  
**Data Partition Used:** `data/splits/train_dev.csv` ONLY (`n = 313` for Pb, Cd, Cr, Ni, Zn, Cu; `n = 305` valid for As)  
**Final Unseen Test Set (`test_holdout.csv`):** **Locked / Not Accessed (`include_test=False`; SHA-256 verified unmodified)**  
**Reproducible Pipeline Module:** [`src/stage10_feature_engineering.py`](../src/stage10_feature_engineering.py)  
**Experiment Results Directory:** `experiments/stage10_feature_engineering/`  
**Evaluation Figures Directory:** `reports/figures/stage10_feature_engineering/`

> **Methodological & Leakage-Safety Compliance:** All feature hypotheses, pipeline transformations, target-transform comparisons, and retention decisions were evaluated strictly inside the 5-fold `StratifiedKFold` CV (`random_state=42`, stratified by `region_cluster`) on `train_dev.csv`. Every dataset-dependent parameter (imputation medians, regional centroids, coordinate PCA rotations, regional soil means, Yeo-Johnson/Box-Cox power parameters, scalers, and one-hot encoders) was fitted independently inside each CV training fold (~250 rows) with zero access to `y` inside feature engineering and zero access to `test_holdout.csv`.

---

## 1. Review of Existing Features & Soil-Science Relevance (Task 1)

The existing primary feature set (`F_full_primary`, 10 raw features) comprises:

| Feature Group | Features | Environmental / Soil-Science Relevance | Empirical Behavior in `train_dev` (`n = 313`) |
|---|---|---|---|
| **Soil Physicochemical (`6`)** | `soil_ph`, `soil_ec_dSm`, `soc_pct`, `clay_pct`, `silt_pct`, `sand_pct` | `soil_ph` governs metal speciation, hydrolysis, and surface charge; `soil_ec_dSm` reflects ionic strength and soluble chloro/sulfato-complexes; `soc_pct` provides humic/fulvic complexation ligands; `clay_pct`/`silt_pct`/`sand_pct` control Cation Exchange Capacity (CEC) and reactive surface area vs. quartz dilution. | `soil_ec_dSm` (skew `+2.98`, 4 NaNs) and `soc_pct` (skew `+1.24`, 25 rows at `0.15%` floor) are strongly right-skewed. Texture sums to `100.000%` (`64` dev rows have `silt_pct < 5%`). Within-region `soc_pct` correlates positively with `Ni` ($\rho = +0.226$), `Cu` ($+0.211$), and `Zn` ($+0.141$). |
| **Land-Use Context (`1`)** | `land_use` (4 categories) | Intended proxy for agricultural inputs, industrial discharge, or urban runoff. | Flat univariate signal across all 7 metals (Stage 2 Kruskal-Wallis $p \ge 0.063, \eta^2_H \le 0.010$); adds 4 one-hot columns that can dilute splits/regularization at `n = 250`/fold. |
| **Spatial Context (`3`)** | `region_cluster` (5 zones), `latitude`, `longitude` | `region_cluster` encodes Tamil Nadu's distinct industrial/geogenic contamination regimes (Ranipet Cr/Cd, Chennai Pb, Salem ultramafic Ni, Coimbatore Zn/Cu, Cauvery Delta baseline). Coordinates encode continuous geography. | `region_cluster` drives `31.5%–58.6%` of rank variance across 6 metals, whereas within-region Moran's $I \approx 0$ and `20` dev rows are clamped at `longitude = 80.30°E` (`4` at `latitude = 13.50°N`). |

---

## 2. Proposed Feature Engineering Configurations & Scientific Rationale (Tasks 2–8)

All 14 configurations (baseline + 13 domain-motivated variants) were implemented as leakage-safe scikit-learn `Pipeline` steps inside [`DomainFeatureEngineer`](../src/stage10_feature_engineering.py) and evaluated across 10 representative model configurations from Stage 9 (`Ridge_Raw`, `Ridge_Log1p`, `Huber_Log1p`, `ExtraTrees_Raw`, `ExtraTrees_Log1p`, `RandomForest_Raw`, `RandomForest_Log1p`, `GradientBoosting_Raw`, `SVR_RBF_Raw`, and `XGBoost_Log1p`):

| Config ID | Feature Engineering Hypothesis & Derived Features | Scientific / Statistical Rationale | Leakage-Safe Implementation |
|---|---|---|---|
| `FE0_Baseline_F_full` | Reference Stage 6/9 `F_full_primary` (`10` raw → `17` encoded cols). | Baseline anchor for paired fold-by-fold comparison. | Stage 6 `log1p` on `[EC, SOC]` for non-tree models. |
| `FE1a_Prune_Coords_SoilRegion` | Drop `latitude`, `longitude` (`F_soil_region_ablation`, `15` cols). | Within-region Moran's $I \approx 0$ and coastal clamping (`80.3°E`) add noise without local spatial signal. | Column pruning inside `DomainFeatureEngineer`. |
| **`FE1b_Prune_Coords_And_LandUse`** | Drop `latitude`, `longitude`, AND `land_use` (`6` soil + `region_cluster`, `11` encoded cols). | Removes both clamped coordinates and non-predictive `land_use` ($p \ge 0.063$) to maximize SNR on `n = 250` training rows/fold. | Column pruning inside `DomainFeatureEngineer`. |
| `FE2_Compositional_Texture` | `fine_fraction_pct = clay + silt`, `log_clay_sand = ln(clay/sand)`, `log_clay_silt = ln(clay/silt)`; replaces simplex with full-rank ALR (`alr_silt_sand`) for linear/SVR, adds CLR (`clr_clay`, `clr_silt`, `clr_sand`) for trees. | Aitchison geometry maps closed `clay+silt+sand=100%` simplex into unconstrained Euclidean space and isolates fine reactive matrix (`<50 µm`) vs. quartz sand. | Deterministic row-wise transform post-imputation (`eps = 1e-3`). |
| **`FE3_Soil_Chemistry_Indices`** | `log_soc_x_clay = log1p(soc)*clay`, `cec_proxy = 0.5*clay + 2.0*soc`, `ph_x_log_soc = ph*log1p(soc)`, `ec_per_sorption = log1p(ec)/(log1p(soc)+0.01*clay+0.1)`, `soc_clay_ratio = soc/(clay+1)`. | Captures organo-mineral complexation (`log_soc_x_clay` raised within-region `train_dev` $\rho$ on `Ni` to `+0.262`, `Cu` to `+0.261`), pedotransfer CEC, pH-dependent organic binding, and ionic salinity competition. | Computed strictly *after* fold-median imputation of `soil_ec_dSm`. |
| `FE4_Spatial_Centroid_Distances` | Fold-fitted Haversine distances (km) to 5 regional centroids + `dist_to_own_centroid_km` + 2D coordinate PCA (`coord_pc1_sw_ne`, `coord_pc2_nw_se`). | Tests whether radial proximity to industrial/geogenic hubs and SW–NE coastal/inland rotated axes improve spatial interpolation over axis-aligned `(lat, lon)`. | Centroids & 2D PCA fitted strictly on each training fold (`fold1` vs `fold2` Chennai centroid difference verified). |
| `FE4b_Spatial_Centroids_NoRawCoords` | Same derived centroid distances & rotated PCs, dropping raw clamped `latitude`/`longitude`. | Tests replacing clamped raw coordinates with smooth radial/rotated spatial features. | Same fold-fitted centroid/PCA pipeline. |
| `FE5_Region_Soil_Interactions` | 5 `region_cluster × z(log1p(soc_pct))` interaction terms + 3 region-centered soil deviations (`soc_dev_region`, `clay_dev_region`, `ph_dev_region`). | Allows linear/kernel models to fit region-specific `SOC` slopes (addressing Stage 2's suppression effect where `SOC` signal is within-region). | `log_soc` standardization & regional soil means fitted strictly per training fold (target-free). |
| `FE6a_Boundary_Flags` | Binary regime flags: `flag_soc_floor` (`soc <= 0.15`), `flag_silt_sub5` (`silt < 5%`), `flag_coord_clamped` (`lon >= 80.3` or `lat >= 13.5`). | Explicitly encodes Stage 2/3 boundary-clamping regimes. | Deterministic indicator functions. |
| `FE6b_YeoJohnson_Features` | Fold-fitted `PowerTransformer(method="yeo-johnson")` across all numerical inputs (replacing manual `log1p` on `EC`/`SOC`). | Tests data-adaptive skewness normalization across all soil predictors for linear/kernel models. | Fitted strictly inside each CV training fold. |
| `FE7a_Full_Plus_Chem_Comp` | `F_full_primary` + `FE3` Soil Chemistry + `FE2` Compositional Texture. | Tests combined chemical + textural augmentation on top of all 10 raw features. | Combined fold-safe pipeline. |
| `FE7b_SoilRegion_Plus_Chem_Comp` | `FE1a` (no `lat`/`lon`) + `FE3` + `FE2`. | Tests combined chemical + textural features without coordinate noise. | Combined fold-safe pipeline. |
| **`FE8_Pruned_SoilRegion_Plus_Chem`** | **`FE1b` (no `lat`/`lon`, no `land_use`) + `FE3` Soil Chemistry indices (`16` encoded cols).** | Combines noise pruning (`FE1b`) with mechanistically justified organo-mineral sorption & CEC indices (`FE3`). | Combined fold-safe pipeline. |
| `FE9_Pruned_SoilRegion_Plus_RegInter` | `FE1b` (no `lat`/`lon`, no `land_use`) + `FE5` Region × SOC interactions (`19` encoded cols). | Combines noise pruning (`FE1b`) with region-specific SOC retention slopes (`FE5`). | Combined fold-safe pipeline. |

---

## 3. Skewness & Target Transformation Assessment (Task 4)

Because all 7 targets are strongly right-skewed (`skew = +1.44` to `+2.64` in `train_dev`), we compared **Raw**, fixed **`Log1p`** (`log1p`/`expm1`), and fold-fitted **`Box-Cox`** (`PowerTransformer(method="box-cox")`) on `FE0_Baseline_F_full`, always scoring predictions back on the original `mg/kg` scale (`experiments/stage10_feature_engineering/fe_target_transform_comparison.csv`):

| Model Family | Target Transform | 6-Metal Mean CV $R^2$ | 6-Metal Mean CV RMSE (`mg/kg`) | 6-Metal Mean CV MAE (`mg/kg`) | 6-Metal Mean Spearman $\rho$ |
|---|---|---:|---:|---:|---:|
| **`ExtraTrees`** | `raw` | **0.3814** | **30.014** | 20.781 | 0.5852 |
| | `log1p` | 0.3656 | 30.586 | **20.295** | 0.5860 |
| | `boxcox` | 0.3539 | 30.728 | 20.309 | **0.5888** |
| **`Huber`** | `raw` | 0.3312 | 31.616 | 21.144 | 0.5964 |
| | **`log1p`** | **0.3665** | **30.248** | **20.129** | **0.5986** |
| | `boxcox` | 0.3611 | 30.291 | 20.136 | 0.5976 |
| **`Ridge`** | `raw` | **0.3745** | **30.029** | 20.909 | 0.5973 |
| | `log1p` | 0.3601 | 30.554 | **20.137** | **0.6006** |
| | `boxcox` | 0.3462 | 30.706 | 20.158 | 0.6006 |
| **`RandomForest`** | `raw` | **0.3756** | **30.084** | 20.893 | **0.5903** |
| | `log1p` | 0.3541 | 30.875 | **20.438** | 0.5859 |
| | `boxcox` | 0.3415 | 31.050 | 20.474 | 0.5839 |
| **`XGBoost`** | `raw` | 0.3256 | **31.009** | 21.501 | 0.5661 |
| | **`log1p`** | **0.3357** | 31.133 | **20.813** | 0.5688 |
| | `boxcox` | 0.3281 | 31.217 | 20.838 | **0.5689** |

![Target Transform Comparison](../reports/figures/stage10_feature_engineering/04_target_transform_raw_log1p_boxcox.png)

**Finding:** Fixed **`log1p`** consistently outperforms fold-fitted **`Box-Cox`** on 6-metal mean CV $R^2$ and RMSE across **all 5 model families** while matching or slightly beating `Box-Cox` on unweighted 6-metal mean MAE (`mg/kg`). Although `Box-Cox` yields a small percentage MAE gain on `Cd` (`0.323` vs `0.330 mg/kg` for ExtraTrees), estimating $\lambda$ per fold on `n = 250` adds variance and compresses upper-tail predictions (`Cd` $R^2$ drops `0.210 → 0.176`). **Decision:** Retain **`Raw`** (for $R^2$/RMSE optimization) and **`Log1p`** (for MAE/MedAE optimization and guaranteed non-negativity); **reject `Box-Cox`**.

---

## 4. Cross-Validation Comparison & Fold-by-Fold Consistency (Tasks 9–10)

### 4.1 Overall 6-Metal Aggregate Leaderboard (`fe_6metal_aggregate_comparison.csv`)

| Rank | Feature Engineering Config | Model | 6-Metal Mean CV $R^2$ | $\Delta$ CV $R^2$ vs. Baseline | 6-Metal Mean MAE (`mg/kg`) | % MAE Gain | 6-Metal Mean Spearman $\rho$ | Avg Folds Improved ($R^2$ / 5) |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| **1** | **`FE1b_Prune_Coords_And_LandUse`** | `ExtraTrees_Raw` | **0.3975** | **+0.0161** | 20.403 | **+1.82%** | 0.6043 | 3.50 / 5 |
| **2** | **`FE8_Pruned_SoilRegion_Plus_Chem`** | `ExtraTrees_Raw` | 0.3953 | +0.0139 | 20.424 | +1.72% | **0.6134** | 3.33 / 5 |
| **3** | `FE9_Pruned_SoilRegion_Plus_RegInter` | `ExtraTrees_Raw` | 0.3948 | +0.0134 | 20.436 | +1.66% | 0.6115 | 3.50 / 5 |
| **4** | **`FE1b_Prune_Coords_And_LandUse`** | `Ridge_Raw` | 0.3912 | +0.0168 | 20.566 | +1.64% | 0.6111 | 3.17 / 5 |
| **5** | **`FE1b_Prune_Coords_And_LandUse`** | `Huber_Log1p` | 0.3863 | **+0.0198** | **19.806** | +1.60% | 0.6122 | **3.83 / 5** |
| **6** | `FE8_Pruned_SoilRegion_Plus_Chem` | `Ridge_Raw` | 0.3865 | +0.0120 | 20.714 | +0.93% | 0.6087 | 2.50 / 5 |
| **7** | `FE0_Baseline_F_full` | `ExtraTrees_Raw` | 0.3814 | 0.0000 | 20.781 | 0.00% | 0.5852 | — |
| **8** | `FE1a_Prune_Coords_SoilRegion` | `Ridge_Raw` | 0.3805 | +0.0061 | 20.781 | +0.61% | 0.6043 | 2.33 / 5 |
| **9** | `FE8_Pruned_SoilRegion_Plus_Chem` | `Huber_Log1p` | 0.3803 | +0.0138 | 19.852 | +1.37% | 0.6065 | 3.67 / 5 |
| **10** | **`FE1b_Prune_Coords_And_LandUse`** | `ExtraTrees_Log1p` | 0.3777 | +0.0121 | 19.989 | +1.51% | 0.6056 | 3.17 / 5 |

*(Notable family-specific result: **`FE3_Soil_Chemistry_Indices`** improved **`GradientBoosting_Raw`** from `0.3128` → `0.3268` (`+0.0140` $R^2$, `3.50/5` folds improved), while `RandomForest_Raw` and `XGBoost_Log1p` performed best on `FE0_Baseline_F_full`.)*

### 4.2 Visual Heatmaps: $\Delta$ CV $R^2$, % MAE Gain, and Multi-Fold Consistency

![FE Delta R2 Heatmap](../reports/figures/stage10_feature_engineering/01_fe_delta_r2_heatmap.png)
![FE Delta MAE Heatmap](../reports/figures/stage10_feature_engineering/02_fe_delta_mae_heatmap.png)
![Fold Consistency Overview](../reports/figures/stage10_feature_engineering/03_fold_consistency_overview.png)

### 4.3 Metal-by-Metal Fold-Consistency Breakdown (`FE1b` and `FE8` vs. `FE0_Baseline`)

| Metal | Baseline Best ($R^2$ / MAE) | Best Stage 10 FE + Model ($R^2$ / MAE) | Fold Consistency vs. Same-Model `FE0` | Geochemical & Statistical Interpretation |
|---|---|---|---|---|
| **Pb** | `ExtraTrees_Raw`: `0.5140` / `12.49` | **`FE9` + `ExtraTrees_Raw`**: `0.5278` (`4/5` folds); **`FE1b` + `ExtraTrees_Raw`**: `0.5228` (`3/5`); **`FE1b` + `Huber_Log1p` MAE**: **`12.14`** (`R² = 0.5143`, **`5/5` folds**) | `Huber_Log1p` (`FE1b`): `ΔR² = +0.0268` (**5/5**), `ΔMAE = -0.325` (**5/5**) | Removing noisy coastal-clamped `lat`/`lon` (20 dev rows at `80.3°E`, especially in Chennai where Pb peaks) and `land_use` cuts variance across every CV fold. |
| **Cd** | `ExtraTrees_Log1p`: `0.2099` / `0.330` | **`FE1b` + `ExtraTrees_Log1p`**: **`0.2217`** / `0.330` (`3/5` folds); `FE1b` + `Ridge_Raw`: `0.2163` (`+0.0271`) | `ExtraTrees_Log1p` (`FE1b`): `ΔR² = +0.0118` (`3/5`) | Modest improvement from noise pruning; Cd remains the hardest of the 6 predictive metals due to localized industrial outliers. |
| **Cr** | `Huber_Log1p`: `0.3936` / `44.62` | **`FE4b` + `Huber_Log1p`**: **`0.4029`** / **`44.14`** (`4/5` folds); `FE1b` + `Huber_Log1p`: `0.3978` / `44.39` (`3/5` folds) | `FE4` / `FE4b` (`Huber_Log1p`): `4/5` folds $R^2$, **`5/5` folds MAE** (`44.12`) | Radial distance from Ranipet/Coimbatore centroids slightly sharpens Cr MAE for Huber, though `FE4b` hurts other metals and `FE1b` already improves Cr (`0.3978`). |
| **Ni** | `XGBoost_Log1p`: `0.5367` / `14.76` | **`FE1b` + `Huber_Log1p`**: **`0.5430`** / `14.54` (**4/5** folds); **`FE8` + `ExtraTrees_Raw`**: **`0.5420`** (`Spearman ρ +0.0701`, **5/5** folds!) | `Huber_Log1p` (`FE1b`): `ΔR² = +0.0182` (**4/5**), `ΔMAE = -0.219` (**4/5**); `ExtraTrees_Raw` (`FE8`): `Δρ = +0.0701` (**5/5**) | Organo-mineral indices (`log_soc_x_clay`, `cec_proxy`) in `FE8` capture Ni's within-region organic complexation signal, boosting ExtraTrees rank accuracy on **all 5 folds**. |
| **Zn** | `RandomForest_Raw`: `0.3073` / `34.40` | **`FE8` + `ExtraTrees_Raw`**: **`0.3420`** / `33.35` (`ΔMAE = -1.22`, **5/5** MAE folds); **`FE1b` + `ExtraTrees_Raw`**: `0.3411` (`5/5` $R^2$ & MAE folds); `FE8` + `Huber_Log1p`: `ΔR² = +0.0531` (**5/5**!) | `ExtraTrees_Raw` (`FE1b`): `ΔR² = +0.0340` (**5/5**), `ΔMAE = -0.931` (**5/5**); `Huber_Log1p` (`FE8`): `ΔR² = +0.0531` (**5/5**) | Strongest multi-fold win in Stage 10: pruning noise (`FE1b`) + divalent cation sorption indices (`FE8`) yield unanimous 5/5-fold gains. |
| **Cu** | `ExtraTrees_Raw`: `0.3471` / `14.25` | **`FE8` + `ExtraTrees_Raw`**: **`0.3821`** (`+0.0350`, **5/5** $R^2$, **5/5** MAE, **5/5** $\rho$); **`FE1b` + `ExtraTrees_Log1p` MAE**: **`13.89`** (**5/5** folds) | `ExtraTrees_Raw` (`FE8`): `ΔR² = +0.0350` (**5/5**), `ΔMAE = -0.381` (**5/5**), `Δρ = +0.0521` (**5/5**) | Cu has strong affinity for organic matter (`SOC × Clay`); `FE8` improves every single CV fold on $R^2$, MAE, and Spearman $\rho$. |
| **As** | `ExtraTrees_Raw`: `-0.0529` / `2.017` | `FE9` + `ExtraTrees_Raw`: `-0.0161`; `FE1b` + `ExtraTrees_Raw`: `-0.0256` / `1.991` (`4/5` folds) | Remains worse than/equal to `Dummy_Mean` (`R² = -0.019`) & `Dummy_Median` (`MAE = 1.91`) | **Critical negative result:** Even with domain soil chemistry, compositional, and spatial features, Arsenic remains non-predictable from topsoil covariates. |

---

## 5. Pure Soil-Chemistry & LORO Spatial Extrapolation Check (`fe_soil_only_loro_comparison.csv`)

Under `F_soil_only_ablation` (no `region_cluster` and no coordinates):
- **Within-Region `StratifiedKFold_5`:** Adding `FE3_Soil_Chemistry_Indices` improves `ExtraTrees_Raw` 6-metal mean CV $R^2$ slightly (`-0.0306 → -0.0233`) and Spearman $\rho$ (`+0.0424 → +0.0582`).
- **Out-of-Region `LORO_5`:** `SoilOnly_Plus_Chem` raises `ExtraTrees_Raw` Spearman $\rho$ (`+0.0627 → +0.0774`) and `RandomForest_Raw` $\rho$ (`+0.0640 → +0.0855`), but 6-metal mean CV $R^2$ remains strongly negative (`-1.19` to `-2.18`; pooled OOF $R^2 = -0.23$ to $-0.29$). This confirms that soil chemistry features improve *relative within-region metal ranking*, but cannot recover unobserved regional industrial/geogenic contamination baselines during out-of-region extrapolation.

---

## 6. Final Stage 10 Recommendations (Task 12)

Stored machine-readably in [`experiments/stage10_feature_engineering/fe_recommendations.json`](../experiments/stage10_feature_engineering/fe_recommendations.json):

1. **Retain as Primary Default Feature Set — `FE1b_Prune_Coords_And_LandUse` (`6` soil physicochemical properties + `region_cluster`, dropping `latitude`, `longitude`, and `land_use`):**
   - Delivers the largest and most consistent fold-by-fold improvements across `ExtraTrees` (`0.3814 → 0.3975`, MAE `-1.82%`), `Ridge_Raw` (`0.3745 → 0.3912`), and `Huber_Log1p` (`0.3665 → 0.3863`, MAE `20.13 → 19.81 mg/kg`, improving `3.83/5` folds on average), with `4/5` to `5/5` fold consistency on `Zn`, `Cu`, `Pb`, and `Ni`.
2. **Retain as Secondary / Metal-Specific Candidate for Stage 11 — `FE8_Pruned_SoilRegion_Plus_Chem` (`FE1b` + 5 Soil Chemistry Sorption Indices):**
   - Achieves the highest overall 6-metal Spearman $\rho$ (`ExtraTrees_Raw = 0.6134`, `+0.0282` over baseline) and achieves unanimous `5/5`-fold gains on divalent transition metals (`Cu` $R^2 = 0.3821$, `Zn` $R^2 = 0.3420$, `Ni` $R^2 = 0.5420$ for `ExtraTrees_Raw`; `Zn` `Huber_Log1p` $\Delta R^2 = +0.0531$). Stage 11 hyperparameter tuning should evaluate `FE1b` vs. `FE8` (and `FE0` for `RandomForest`/`XGBoost`, where raw coordinates help tree subsampling) per metal and model family.
3. **Retain Target Scales — `Raw` and `Log1p` (Reject `Box-Cox`):**
   - `Raw` remains superior for $R^2$/RMSE; fixed `Log1p` remains superior to `Box-Cox` on $R^2$ with equal/better unweighted MAE and zero overfitting from fold-wise $\lambda$ estimation.
4. **Discard Unhelpful / Over-Parameterized Feature Engineering Configurations:**
   - Do **not** retain `FE2_Compositional_Texture`, `FE4`/`FE4b` centroid distances, `FE6a_Boundary_Flags`, `FE6b_YeoJohnson_Features`, or `FE7a`/`FE7b` combined sets, as they degraded 6-metal CV performance across multiple model families on `n = 313`.
5. **Preserve Honest Scope on `arsenic_mg_kg`:**
   - Continue tracking `As` transparently as a non-predictable target ($R^2 < 0$ across all 14 feature configurations and 10 model families).

---

*Next stage (`Stage 11: Hyperparameter Optimization`) not started. Awaiting explicit user instruction.*
