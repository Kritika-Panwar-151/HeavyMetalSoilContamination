# Stage 15: Explainable AI (XAI) Analysis Report

**Project:** Machine Learning for Heavy Metal Soil Contamination Prediction  
**Stage:** 15 — Explainable AI Analysis  
**Models Explained:**
1. **Primary Selected Model:** `Primary_Ens_TreeLinearPair_FE1b` (`50% ExtraTrees_Raw + 50% Huber_Log1p` on `FE1b_Prune_Coords_And_LandUse`)
2. **Constituent Tree Model:** `ExtraTrees_Raw (FE1b)` (non-parametric axis-aligned partitions in raw `mg/kg` space)
3. **Constituent Linear Model:** `Huber_Log1p (FE1b)` (outlier-robust L2-regularized linear model in `log1p` target space, back-transformed via `expm1`)

**Reproducible Script:** [`src/stage15_explainability.py`](../src/stage15_explainability.py)  
**Structured Outputs Directory:** [`experiments/stage15_explainability/`](../experiments/stage15_explainability/)  
**Figures Directory:** [`reports/figures/stage15_explainability/`](../reports/figures/stage15_explainability/)  

> **Integrity, Reproducibility & Partition-Provenance Notice:**  
> - **Zero Post-Test Model Modification:** All 21 serialized model files under [`models/final_models/`](../models/final_models/) and all upstream data splits (`DataSet.csv`, `cleaned_soil_dataset.csv`, `train_dev.csv`, `test_holdout.csv`) were verified unmodified via SHA-256 checksums before and after Stage 15 (`retuned_or_modified_after_test = false`).  
> - **Explicit Data-Partition Labeling:** Throughout this report, every explanation explicitly states whether it is derived from **Development Data (`train_dev.csv`, `n = 313`; `As` `n = 305`)** or **Unseen Test Holdout Samples (`test_holdout.csv`, `n = 135`; `As` `n = 129`)**.  
> - **Association vs. Causation:** All feature importances, permutation drops, partial dependence curves, and Shapley attributions quantify **predictive model reliance (statistical associations learned from data)**—they do **not** establish physical or chemical causation.

---

## 1. Executive Summary & Explainability Methodology (Tasks 1–3)

### 1.1 Methodology Overview and Data-Partition Provenance

Because `FE1b_Prune_Coords_And_LandUse` retains **7 effective domain predictors** (`soil_ph`, `soil_ec_dSm`, `soc_pct`, `clay_pct`, `silt_pct`, `sand_pct`, and `region_cluster`—while deterministically pruning `latitude`, `longitude`, and `land_use`), we deployed a multi-method XAI suite tailored to both model families and the ensemble:

| Method | Models Covered | Data Partition Used | Technical Design & Provenance |
|---|---|---|---|
| **1. Intrinsic Feature Importance** | `ExtraTrees_Raw` (MDI), `Huber_Log1p` ($\hat{\beta}_j$) | **Development Set** (`train_dev`, `n = 313` / `305`) | `ExtraTrees` Mean Decrease in Impurity (11 OHE features + 7 domain-grouped); `Huber_Log1p` standardized `log1p`-space coefficients ($\pm$ 5-fold dev CV SD). |
| **2. Raw-Feature & Block Permutation Importance** | `Primary_Ensemble`, `ExtraTrees_Raw`, `Huber_Log1p` | **Both (Explicitly Separated):**<br>(a) **Dev 5-Fold OOF CV** (`n = 313` / `305`, `30` repeats/fold)<br>(b) **Unseen Test Holdout** (`n = 135` / `129`, `50` repeats) | Permutes each of the 7 raw predictors *before* OHE/scaling (so `region_cluster` moves as one unit), plus **4 joint domain/compositional blocks** (`texture_group`, `soil_chemistry_group`, `all_intrinsic_soil_group`, `region_cluster`). |
| **3. Exact Interventional Shapley Values (SHAP)** | `Primary_Ensemble`, `ExtraTrees_Raw`, `Huber_Log1p` | **Both (Explicitly Separated):**<br>(a) **Dev Set** (`train_dev`, `n = 313` / `305`)<br>(b) **Unseen Test** (`test_holdout`, `n = 135` / `129`) | Exact evaluation of all $2^7 = 128$ feature coalitions against the **full `train_dev` background** (`0` coalition/background sampling error; max efficiency error $\le 5.68 \times 10^{-14}$ mg/kg). |
| **4. 1D Partial Dependence (PDP) & Directionality** | `Primary_Ensemble`, `ExtraTrees_Raw`, `Huber_Log1p` | **Development Set** (`train_dev`, `n = 313` / `305`) | 25-point grid (2nd–98th percentile) marginal predictions (`mg/kg`) + Spearman $\rho(\text{feature}, \text{SHAP})$. |
| **5. Individual Sample Waterfall Diagnostics** | `Primary_Ensemble`, `ExtraTrees_Raw`, `Huber_Log1p` | **9 Unseen Test Cases** + **1 Dev Reference Hotspot** | Exact additive decomposition $\hat{f}(x) = \mathbb{E}[f(X_{\text{dev}})] + \sum_{j=1}^7 \phi_j(x)$ across baseline, well-predicted, under-predicted tail, over-predicted, and `As` cases. |

*Note on SHAP implementation:* Because the external `shap` package is not installed in the workspace environment, `src/stage15_explainability.py` implements **exact interventional Shapley values** over all $2^7 = 128$ domain-feature subsets. Beyond avoiding Monte Carlo or KernelSHAP approximation error, this preserves exact ensemble linearity ($\phi_j^{\text{Primary}} = 0.5\,\phi_j^{\text{ET}} + 0.5\,\phi_j^{\text{Huber}}$) and evaluates `region_cluster` as a unified 5-level categorical feature rather than splitting credit across five correlated one-hot columns.

### 1.2 Headline Findings

1. **`region_cluster` Dominates All Six Predictable Metals (`Pb`, `Cd`, `Cr`, `Ni`, `Zn`, `Cu`):** Across both Development 5-fold OOF permutation importance ($\Delta R^2 = 0.4820\text{–}1.1188$) and Unseen Test permutation importance ($\Delta R^2 = 0.5532\text{–}0.9492$), `region_cluster` accounts for **71.4%–88.5%** of total Mean $|\text{SHAP}|$ in `train_dev` (and **71.4%–88.9%** in `test_holdout`).
2. **Genuine Secondary Intrinsic Soil Signals Exist—Primarily `soc_pct` and Fine Texture (`clay_pct`/`silt_pct`):**
   - **`soc_pct` (`Ni`, `Zn`, `Cu`):** Soil organic carbon is the strongest intrinsic soil predictor for **`Ni`** (Dev OOF $\Delta R^2 = +0.0428$, $\Delta\text{MAE} = +0.739\text{ mg/kg}$; Test $\Delta R^2 = +0.0780$; `11.4%` of Dev $|\text{SHAP}|$), **`Zn`** (Dev OOF $\Delta R^2 = +0.0133$; Test $\Delta R^2 = +0.0377$; `11.0%` of $|\text{SHAP}|$), and **`Cu`** (Dev OOF $\Delta R^2 = +0.0122$; Test $\Delta R^2 = +0.0305$; `10.3%` of $|\text{SHAP}|$), all showing consistent **positive** slopes (`Spearman(soc, SHAP) = +0.977 to +0.996`).
   - **Soil Texture (`Cu`, `Ni`):** `clay_pct` (positive, $+$) and `silt_pct` (negative, $-$) contribute meaningfully to **`Cu`** (joint `texture_group` Dev OOF $\Delta R^2 = +0.0397$; `clay_pct` + `silt_pct` = `14.0%` of Dev $|\text{SHAP}|$) and **`Ni`** (joint `texture_group` $\Delta R^2 = +0.0214$).
   - **Joint Soil Block Impact:** Permuting all 6 intrinsic soil features together lowers Dev OOF $R^2$ by **`+0.0808` (`Ni`)**, **`+0.0466` (`Cu`)**, **`+0.0177` (`Cr`)**, **`+0.0105` (`Pb`)**, and **`+0.0094` (`Zn`)**, versus **`+0.0014` (`Cd`)** and **`-0.0024` (`As`)**.
3. **Arsenic (`As`) Confirms Complete Absence of Recoverable Signal:** Even though `ExtraTrees_Raw` MDI assigns `51.0%` of impurity splits to continuous soil features on `As`, **Dev 5-fold OOF permutation importance is near zero or negative across every single soil block** (`all_intrinsic_soil_group` $\Delta R^2 = -0.0024$; `region_cluster` $\Delta R^2 = +0.0188$), and total $|\text{SHAP}|$ perturbations remain tiny ($\le 0.22\text{ mg/kg}$), confirming that `As` collapses to near-constant baseline predictions.
4. **Why Point-Source Hotspots Are Under-Predicted (`Cr`, `Pb`, `Ni`, `Zn`, `Cu`, `Cd`):** Individual waterfall explanations on `test_holdout` show that the primary ensemble already adds strong regional baseline shifts (e.g., `+85.15 mg/kg` for `Ranipet_Vellore` on `Cr`, `+35.35 mg/kg` for `Chennai_Ennore` on `Pb`), but cannot predict extreme intra-cluster contamination spikes (e.g., `TN_SOIL_0147` `Cr = 438.92` vs. `191.69 mg/kg`) because point-source industrial/effluent proximity variables are absent from the dataset.

---

## 2. Global Feature Importance & Permutation Analysis (Tasks 1, 2, 4, 8)

### 2.1 Global Permutation Importance: Development 5-Fold OOF vs. Unseen Test

Data sources: [`permutation_importance_dev_oof_vs_test.csv`](../experiments/stage15_explainability/permutation_importance_dev_oof_vs_test.csv) and [`permutation_importance_grouped_blocks.csv`](../experiments/stage15_explainability/permutation_importance_grouped_blocks.csv).

![Global Permutation Importance: Dev 5-Fold OOF vs. Unseen Test](../reports/figures/stage15_explainability/01_global_permutation_importance_dev_vs_test.png)

**Table 1 — `Primary_Ens_TreeLinearPair_FE1b` Permutation Importance ($\Delta R^2$ / $\Delta\text{MAE}$ in mg/kg): Development 5-Fold OOF (`n = 313`; `As n = 305`) vs. Unseen Test (`n = 135`; `As n = 129`)**

| Feature / Block | **Pb** Dev OOF (Test) | **Cd** Dev OOF (Test) | **Cr** Dev OOF (Test) | **Ni** Dev OOF (Test) | **Zn** Dev OOF (Test) | **Cu** Dev OOF (Test) | **As*** Dev OOF (Test) |
|---|---|---|---|---|---|---|---|
| **`region_cluster`** ($\Delta R^2$) | **1.1188** (`0.9281`) | **0.4820** (`0.5532`) | **0.8081** (`0.8740`) | **1.0478** (`0.9492`) | **0.6809** (`0.7222`) | **0.7440** (`0.6814`) | `0.0188` (`0.0452`) |
| **`region_cluster`** ($\Delta\text{MAE}$) | **+10.244** (`+10.209`) | **+0.104** (`+0.095`) | **+35.494** (`+35.568`) | **+12.793** (`+12.400`) | **+13.689** (`+13.106`) | **+7.129** (`+7.479`) | `+0.024` (`+0.041`) |
| `soc_pct` ($\Delta R^2$) | `-0.0005` (`-0.0022`) | `-0.0023` (`-0.0003`) | `-0.0016` (`+0.0122`) | **+0.0428** (`+0.0780`) | **+0.0133** (`+0.0377`) | **+0.0122** (`+0.0305`) | `+0.0009` (`+0.0062`) |
| `clay_pct` ($\Delta R^2$) | `+0.0048` (`+0.0049`) | `-0.0006` (`-0.0010`) | `-0.0008` (`-0.0019`) | `+0.0037` (`-0.0006`) | `+0.0006` (`+0.0017`) | **+0.0175** (`+0.0105`) | `-0.0015` (`-0.0013`) |
| `silt_pct` ($\Delta R^2$) | `+0.0000` (`+0.0028`) | `+0.0005` (`+0.0014`) | `+0.0014` (`-0.0026`) | **+0.0128** (`+0.0006`) | `-0.0018` (`+0.0008`) | **+0.0131** (`-0.0105`) | `-0.0021` (`+0.0029`) |
| `sand_pct` ($\Delta R^2$) | `-0.0004` (`-0.0008`) | `-0.0004` (`+0.0018`) | `+0.0007` (`-0.0018`) | `+0.0001` (`+0.0008`) | `-0.0008` (`+0.0031`) | `+0.0001` (`-0.0037`) | `-0.0019` (`-0.0026`) |
| `soil_ph` ($\Delta R^2$) | `+0.0078` (`-0.0035`) | `-0.0033` (`+0.0010`) | `+0.0040` (`+0.0009`) | `+0.0002` (`-0.0023`) | `-0.0006` (`+0.0020`) | `-0.0033` (`+0.0017`) | `+0.0015` (`-0.0026`) |
| `soil_ec_dSm` ($\Delta R^2$) | `-0.0006` (`+0.0030`) | `+0.0053` (`-0.0036`) | `+0.0101` (`-0.0005`) | `+0.0074` (`+0.0055`) | `-0.0020` (`-0.0015`) | `-0.0010` (`-0.0010`) | `+0.0006` (`-0.0003`) |
| *Block: `all_intrinsic_soil_group`* ($\Delta R^2$) | `+0.0105` | `+0.0014` | `+0.0177` | **+0.0808** | `+0.0094` | **+0.0466** | `-0.0024` |
| *Block: `texture_group`* ($\Delta R^2$) | `+0.0028` | `+0.0014` | `+0.0058` | **+0.0214** | `-0.0024` | **+0.0397** | `-0.0067` |
| *Block: `soil_chemistry_group`* ($\Delta R^2$) | `+0.0067` | `-0.0003` | `+0.0160` | **+0.0516** | `+0.0131` | `+0.0116` | `+0.0046` |

*\*`As` is `NON_PREDICTABLE_NEAR_BASELINE` (`Test R² = 0.0168`). Note that $\Delta R^2$ for `region_cluster` exceeds the model's $R^2$ (`e.g., 1.119 > 0.530` for `Pb`) because permuting a strong predictor produces negative $R^2$ (`> 100%` MSE inflation relative to $\text{Var}(y)$).*

### 2.2 Zooming Into Intrinsic Soil Chemistry & Texture Signals

Because `region_cluster` dwarfs all soil covariates visually on a shared bar axis, **Figure 2** isolates the six intrinsic soil features using both Dev 5-fold OOF permutation importance and Exact Interventional Mean $|\text{SHAP}|$ on `train_dev`.

![Intrinsic Soil Feature Importance Zoom](../reports/figures/stage15_explainability/02_intrinsic_soil_feature_importance_zoom.png)

Key patterns across both methods:
- **`Ni`:** Strongest intrinsic soil signal (`all_intrinsic_soil_group` $\Delta R^2 = +0.0808$, $\Delta\text{MAE} = +1.195\text{ mg/kg}$), led by `soc_pct` (`+0.0428` $\Delta R^2$, `2.93 mg/kg` Mean $|\text{SHAP}|$, `11.4%` share) and `silt_pct`/`clay_pct` (`texture_group` $\Delta R^2 = +0.0214$).
- **`Cu`:** Second strongest intrinsic soil signal (`all_intrinsic_soil_group` $\Delta R^2 = +0.0466$, $\Delta\text{MAE} = +0.523\text{ mg/kg}$), driven almost equally by fine soil texture (`texture_group` $\Delta R^2 = +0.0397$; `silt_pct` `7.56%` + `clay_pct` `6.48%` of $|\text{SHAP}|$) and `soc_pct` (`+0.0122` $\Delta R^2$, `10.25%` of $|\text{SHAP}|$, rising to `+0.0305` on Test).
- **`Zn`:** Driven cleanly by `soc_pct` (`+0.0133` Dev OOF $\Delta R^2$, `+0.0377` Test $\Delta R^2$, `3.38 mg/kg` Mean $|\text{SHAP}|$ = `11.0%` share), while texture effects are negligible (`texture_group` $\Delta R^2 = -0.0024$).
- **`Cr`:** Small joint soil effect (`all_intrinsic_soil_group` $\Delta R^2 = +0.0177$, $\Delta\text{MAE} = +1.162\text{ mg/kg}$), distributed across `soil_ec_dSm` (`5.74%` of $|\text{SHAP}|$), `silt_pct` (`3.89%`), and `soc_pct` (`3.59%`, stronger in Test $\Delta R^2 = +0.0122$).
- **`Pb` & `Cd`:** Minimal intrinsic soil sensitivity (`all_intrinsic_soil_group` $\Delta R^2 = +0.0105$ on `Pb`, `+0.0014` on `Cd`), with only modest `soil_ph` (`4.07%` of $|\text{SHAP}|$) and `clay_pct` (`2.15%`) shifts on `Pb`, and `soil_ec_dSm` (`5.76%` of $|\text{SHAP}|$) on `Cd`.

### 2.3 Stability Between Development OOF and Unseen Test Explanations

Across all metals, `region_cluster` permutation importance is highly consistent between Dev 5-fold OOF and Unseen Test (`Pb`: `1.12` vs `0.93`, `Cd`: `0.48` vs `0.55`, `Cr`: `0.81` vs `0.87`, `Ni`: `1.05` vs `0.95`, `Zn`: `0.68` vs `0.72`, `Cu`: `0.74` vs `0.68`). Meanwhile, Spearman rank correlation across the 7 features (`rho_primary_dev_perm_vs_test_perm` in [`model_explanation_comparison.csv`](../experiments/stage15_explainability/model_explanation_comparison.csv)) is high for `Zn` (`0.857`) and `Ni` (`0.714`), moderate for `Cu` (`0.429`), and noisy (`0.250–0.321`) for `Pb`, `Cd`, and `Cr` solely because ranks 2–7 sit near zero (`|\Delta R^2| < 0.01`) where finite-sample permutation noise swaps minor ranks. By contrast, Mean $|\text{SHAP}|$ shares on `train_dev` vs `test_holdout` match within **$\pm 0.8$ percentage points** across every single metal and feature (Section 3).

---

## 3. Exact Interventional SHAP Analysis (Tasks 3, 5, 8)

Data sources: [`shap_global_summary_dev_and_test.csv`](../experiments/stage15_explainability/shap_global_summary_dev_and_test.csv), [`shap_region_cluster_shifts.csv`](../experiments/stage15_explainability/shap_region_cluster_shifts.csv), [`shap_values_dev_primary.csv`](../experiments/stage15_explainability/shap_values_dev_primary.csv), and [`shap_values_test_primary.csv`](../experiments/stage15_explainability/shap_values_test_primary.csv).

![SHAP Summary Beeswarm — Development Set](../reports/figures/stage15_explainability/03_shap_summary_beeswarm_dev.png)

**Table 2 — Exact Interventional Mean $|\text{SHAP}|$ in mg/kg (% Share of Total $|\text{SHAP}|$) for `Primary_Ensemble` on Development Set (`train_dev`, `n = 313`; `As n = 305`) [and Unseen Test % Share]**

| Feature | **Pb** (`Base=34.62`) | **Cd** (`Base=0.691`) | **Cr** (`Base=106.72`) | **Ni** (`Base=45.11`) | **Zn** (`Base=83.39`) | **Cu** (`Base=45.90`) | **As*** (`Base=4.76`) |
|---|---|---|---|---|---|---|---|
| **`region_cluster`** | **15.02** (`88.5%`) [`88.9%`] | **0.213** (`83.9%`) [`83.9%`] | **50.61** (`79.7%`) [`79.8%`] | **19.60** (`76.4%`) [`76.2%`] | **25.56** (`83.0%`) [`82.8%`] | **11.53** (`71.4%`) [`71.4%`] | `0.224` (`49.8%`) [`50.7%`] |
| **`soc_pct`** | `0.22` (`1.3%`) [`1.3%`] | `0.004` (`1.6%`) [`1.7%`] | `2.28` (`3.6%`) [`3.8%`] | **2.93** (`11.4%`) [`12.0%`] | **3.38** (`11.0%`) [`11.3%`] | **1.66** (`10.3%`) [`10.6%`] | `0.050` (`11.0%`) [`11.5%`] |
| **`silt_pct`** | `0.25` (`1.5%`) [`1.4%`] | `0.010` (`4.1%`) [`4.3%`] | `2.47` (`3.9%`) [`4.0%`] | `0.87` (`3.4%`) [`3.3%`] | `0.35` (`1.1%`) [`1.1%`] | **1.22** (`7.6%`) [`7.8%`] | `0.021` (`4.6%`) [`4.4%`] |
| **`clay_pct`** | `0.37` (`2.2%`) [`2.0%`] | `0.002` (`0.9%`) [`0.8%`] | `1.27` (`2.0%`) [`1.9%`] | `0.73` (`2.9%`) [`2.7%`] | `0.50` (`1.6%`) [`1.5%`] | **1.05** (`6.5%`) [`6.0%`] | `0.027` (`6.0%`) [`5.5%`] |
| **`soil_ec_dSm`** | `0.26` (`1.6%`) [`1.5%`] | `0.015` (`5.8%`) [`5.4%`] | `3.65` (`5.7%`) [`5.4%`] | `1.06` (`4.1%`) [`3.9%`] | `0.11` (`0.4%`) [`0.4%`] | `0.32` (`2.0%`) [`1.9%`] | `0.056` (`12.4%`) [`11.8%`] |
| **`soil_ph`** | `0.69` (`4.1%`) [`4.2%`] | `0.002` (`0.8%`) [`0.8%`] | `1.68` (`2.7%`) [`2.8%`] | `0.28` (`1.1%`) [`1.1%`] | `0.64` (`2.1%`) [`2.1%`] | `0.15` (`0.9%`) [`0.9%`] | `0.050` (`11.1%`) [`11.2%`] |
| **`sand_pct`** | `0.16` (`0.9%`) [`0.8%`] | `0.008` (`3.0%`) [`3.1%`] | `1.57` (`2.5%`) [`2.4%`] | `0.20` (`0.8%`) [`0.7%`] | `0.27` (`0.9%`) [`0.9%`] | `0.23` (`1.4%`) [`1.5%`] | `0.023` (`5.1%`) [`5.1%`] |

### 3.1 Regional Baseline SHAP Shifts Across Tamil Nadu Clusters

![Regional Cluster SHAP Shifts: Dev vs. Unseen Test](../reports/figures/stage15_explainability/04_shap_regional_baseline_shifts.png)

**Table 3 — Mean `region_cluster` SHAP Contribution (`mg/kg` Shift vs. Dev Background) on `train_dev` (`Primary_Ensemble`)**

| Region Cluster | **Pb** | **Cd** | **Cr** | **Ni** | **Zn** | **Cu** | **As*** |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`Chennai_Ennore`** | **+36.83** | **+0.15** | `-58.48` | **+23.70** | `-25.29` | `-11.72` | `-0.09` |
| **`Ranipet_Vellore`** | **+9.83** | **+0.40** | **+87.35** | `-15.05` | `-23.75` | `-10.61` | `-0.03` |
| **`Salem_Dharmapuri`** | `-6.71` | `-0.25` | `-12.13` | **+41.57** | `-22.32` | `-11.02` | `+0.14` |
| **`Coimbatore_Tiruppur`** | `-12.67` | `-0.27` | **+30.98** | `-14.01` | **+51.29** | **+23.11** | `+0.37` |
| **`Cauvery_Delta`** | `-13.42` | `+0.01` | `-58.99` | `-13.16` | `-3.42` | `-0.84` | `-0.39` |

Every predictive metal exhibits a crisp, non-overlapping regional fingerprint that is virtually identical between `train_dev` and `test_holdout`:
- **`Ranipet_Vellore`** drives `+87.35 mg/kg` on `Cr` and `+0.40 mg/kg` on `Cd` (plus `+9.83 mg/kg` on `Pb`).
- **`Chennai_Ennore`** drives `+36.83 mg/kg` on `Pb`, `+23.70 mg/kg` on `Ni`, and `+0.15 mg/kg` on `Cd`.
- **`Salem_Dharmapuri`** drives `+41.57 mg/kg` on `Ni`.
- **`Coimbatore_Tiruppur`** drives `+51.29 mg/kg` on `Zn`, `+23.11 mg/kg` on `Cu`, and `+30.98 mg/kg` on `Cr`.
- **`Cauvery_Delta`** sits at or below background across `Cr` (`-58.99`), `Pb` (`-13.42`), and `Ni` (`-13.16`), while remaining moderate on `Zn` (`-3.42`) and `Cu` (`-0.84`).

---

## 4. Direction and Magnitude of Feature Effects (Task 6)

Data sources: [`intrinsic_huber_log1p_coefficients.csv`](../experiments/stage15_explainability/intrinsic_huber_log1p_coefficients.csv) and [`pdp_and_directional_effects_dev.csv`](../experiments/stage15_explainability/pdp_and_directional_effects_dev.csv).

![Feature Effect Direction and Magnitude: Huber Coefficients & Centered PDP](../reports/figures/stage15_explainability/05_feature_effect_direction_and_pdp.png)

By pairing **`Huber_Log1p` standardized `log1p`-space coefficients** (which yield exact directional slopes and multiplicative factors $\exp(\hat{\beta}_j)$ with 5-fold CV uncertainty) with **1D Partial Dependence (PDP) spans** and **SHAP-feature Spearman correlations** on `train_dev`, we characterize both direction and physical magnitude (`mg/kg`) across the 2nd–98th percentile range of each intrinsic soil variable:

| Metal | Dominant Soil Effect(s) | Direction ($\rho_{\text{feat, SHAP}}$ / $\hat{\beta}_{\text{log1p}}$) | `Primary_Ensemble` 2nd–98th Pct PDP Span (`mg/kg`) | Interpretation of Effect Shape |
|---|---|---|---|---|
| **Ni** | `soc_pct` | **Positive ($+$)** ($\rho = +0.977$, $\beta = +0.099 \pm 0.008$) | **`12.68 mg/kg`** (`-4.1` to `+8.6`) | Clear monotonic rise in both `ExtraTrees_Raw` and `Huber_Log1p`; `soc_pct` is the cleanest continuous driver in the dataset. |
| **Zn** | `soc_pct` | **Positive ($+$)** ($\rho = +0.994$, $\beta = +0.083 \pm 0.018$) | **`15.18 mg/kg`** (`-5.2` to `+10.0`) | `Huber_Log1p` produces a steeper log-multiplicative slope (`~25 mg/kg` span) than `ExtraTrees_Raw` (`~5.3 mg/kg` span), explaining why `Huber` boosts `Zn` Test `soc_pct` permutation importance. |
| **Cu** | `soc_pct`, `clay_pct`, `silt_pct` | `soc_pct` **($+$)** ($\rho = +0.996$, $\beta = +0.076$); `clay_pct` **($+$)** ($\rho = +0.986$, $\beta = +0.033$); `silt_pct` **($-$)** ($\rho = -0.967$, $\beta = -0.032$) | `soc_pct`: **`7.81 mg/kg`**; `clay_pct`: **`4.99 mg/kg`**; `silt_pct`: **`4.47 mg/kg`** | Organo-mineral + fine-clay retention gradient; both models agree strongly on `clay_pct`/`silt_pct` directions (`rho_et_vs_huber = 0.893`). |
| **Cr** | `soil_ec_dSm`, `silt_pct`, `soc_pct` | `soil_ec_dSm` **($+$)** ($\rho = +0.978$, $\beta = +0.083$); `silt_pct` **($-$)** ($\rho = -0.960$, $\beta = -0.031$); `soc_pct` **($+$)** ($\rho = +0.983$, $\beta = +0.056$) | `soil_ec_dSm`: **`17.84 mg/kg`**; `soc_pct`: **`10.56 mg/kg`**; `silt_pct`: **`8.30 mg/kg`** | Note that `Huber_Log1p` drives most of the `EC` (`+0.083`) and `SOC` (`+0.056`) sensitivity, whereas `ExtraTrees_Raw` shows flatter `SOC` response (`0.40 mg/kg` Mean $|\text{SHAP}|$), while both agree on negative `silt_pct` (`Figure 5E`). |
| **Pb** | `soil_ph` | **Negative ($-$)** ($\rho = -0.961$, $\beta = -0.042 \pm 0.011$) | `soil_ph`: **`3.39 mg/kg`** | Subtle negative slope (higher pH $\rightarrow$ slightly lower predicted `Pb`), small relative to `Chennai_Ennore` (`+36.8 mg/kg`). |
| **Cd** | `soil_ec_dSm` | **Positive ($+$)** ($\rho = +0.996$, $\beta = +0.020 \pm 0.005$) | `soil_ec_dSm`: **`0.071 mg/kg`** | Very small absolute shifts ($\pm 0.035\text{ mg/kg}$) relative to `Ranipet_Vellore` (`+0.40 mg/kg`). |
| **As*** | None reliable | Weak / near-zero (`|\beta| <= 0.024`) | All features **`<= 0.27 mg/kg`** | Flat response around global mean (`4.76 mg/kg`). |

---

## 5. Individual Sample Prediction Explanations (Task 7)

Data source: [`individual_sample_explanations.json`](../experiments/stage15_explainability/individual_sample_explanations.json).

![Individual Prediction Waterfall Explanations — Unseen Test Holdout](../reports/figures/stage15_explainability/06_individual_waterfall_explanations.png)

**Table 4 — Selected Individual Sample Explanations (`Primary_Ensemble`, Exact Interventional SHAP in mg/kg)**

| Metal | Sample ID | Data Partition | Region (`Land Use`) | Actual (`mg/kg`) | Pred Primary (`ET` / `Huber`) | Residual (`Obs−Pred`) | Base $\mathbb{E}[f]$ | Top Additive SHAP Contributions ($\phi_j$ in mg/kg) | Diagnostic Takeaway |
|---|---|---|---|---:|---:|---:|---:|---|---|
| **Pb** | `TN_SOIL_0224` | **`test_holdout`** | `Cauvery_Delta` (`Agri`) | `21.19` | **`21.14`** (`22.25` / `20.02`) | `+0.05` | `34.62` | `Region=-13.53`, `Clay=+0.18`, `pH=-0.17` | Accurate regional agricultural baseline; soil shifts cancel within `0.2 mg/kg`. |
| **Pb** | `TN_SOIL_0418` | **`test_holdout`** | `Chennai_Ennore` (`Ind-Adj`) | `70.60` | **`74.05`** (`71.15` / `76.96`) | `-3.45` | `34.62` | `Region=+37.73`, `pH=+2.33` (`5.99`), `Clay=-0.68` | Well-predicted elevated industrial corridor site (`+37.7 mg/kg` Chennai shift + acidic pH `+2.33`). |
| **Pb** | `TN_SOIL_0415` | **`test_holdout`** | `Chennai_Ennore` (`Agri`) | `171.57` | **`66.08`** (`69.41` / `62.76`) | **`+105.49`** | `34.62` | `Region=+35.35`, `pH=-3.04` (`8.95`), `Sand=-0.87` | Model recognizes Chennai elevation (`+35.35`), slightly dampened by alkaline `pH=8.95`; `+105.5` point-source spike is unobserved. |
| **Cr** | `TN_SOIL_0147` | **`test_holdout`** | `Ranipet_Vellore` (`Ind-Adj`) | `438.92` | **`191.69`** (`195.85` / `187.54`) | **`+247.23`** | `106.72` | `Region=+85.15`, `Sand=+3.26` (`70.2%`), `Silt=+2.95` (`9.4%`) | Correctly raises baseline to `~192 mg/kg` via `Ranipet_Vellore` (`+85.15`), but severe chromate/tannery plume (`+247.2`) lacks local plume covariates. |
| **Cr** | `TN_SOIL_0142` | **`train_dev` (Ref)** | `Ranipet_Vellore` (`Urban`) | `896.82` | **`195.05`** (`225.85` / `164.25`) | **`+701.77`** | `106.72` | `Region=+89.30`, `SOC=-4.48` (`0.15%`), `Clay=+3.50` | Extreme dev hotspot; `ExtraTrees_Raw` reaches `225.9` vs `Huber_Log1p` `164.3` because log-loss resists single-point leverage. |
| **Ni** | `TN_SOIL_0364` | **`test_holdout`** | `Salem_Dharmapuri` (`Agri`) | `90.42` | **`90.24`** (`95.09` / `85.38`) | `+0.18` | `45.11` | `Region=+42.74`, `SOC=+6.88` (`1.16%`), `Clay=-1.73` | Textbook synergy: ultramafic region (`+42.74`) + organic carbon (`+6.88`) predicts `90.24` vs `90.42 mg/kg`! |
| **Ni** | `TN_SOIL_0330` | **`test_holdout`** | `Salem_Dharmapuri` (`Agri`) | `255.27` | **`96.92`** (`102.59` / `91.25`) | **`+158.35`** | `45.11` | `Region=+44.90`, `SOC=+7.87` (`1.21%`), `EC=+1.42` | Model captures both regional (`+44.90`) and `SOC` (`+7.87`) enrichment, leaving localized ultramafic/point-source tail (`+158.4`). |
| **Zn** | `TN_SOIL_0077` | **`test_holdout`** | `Coimbatore_Tiruppur` (`Agri`) | `141.68` | **`142.55`** (`144.02` / `141.09`) | `-0.87` | `83.39` | `Region=+52.71`, `pH=+2.70` (`8.63`), `SOC=+2.40` (`0.88%`) | Accurate industrial-zone prediction (`142.55` vs `141.68`); both base learners agree closely (`144.0` vs `141.1`). |
| **Cd** | `TN_SOIL_0130` | **`test_holdout`** | `Ranipet_Vellore` (`Veg/Fallow`) | `0.21` | **`1.11`** (`1.21` / `1.01`) | **`-0.90`** | `0.69` | `Region=+0.41`, `SOC=-0.01`, `Clay=+0.01` | Clean uncontaminated spot inside `Ranipet_Vellore`; demonstrates over-prediction risk when coarse regional baseline dominates. |
| **As** | `TN_SOIL_0044` | **`test_holdout`** | `Coimbatore_Tiruppur` (`Agri`) | `13.22` | **`4.75`** (`5.19` / `4.32`) | `+8.47` | `4.76` | `Region=+0.33`, `pH=-0.12`, `EC=-0.08` | Every feature contribution is `< 0.35 mg/kg`, explaining why high-As sites cannot be distinguished from background. |

---

## 6. Cross-Model & Cross-Method Comparison (Tasks 8–9)

Data sources: [`model_explanation_comparison.csv`](../experiments/stage15_explainability/model_explanation_comparison.csv) and [`intrinsic_extratrees_mdi.csv`](../experiments/stage15_explainability/intrinsic_extratrees_mdi.csv).

![Cross-Model and Cross-Method Explainability Comparison](../reports/figures/stage15_explainability/07_model_explanation_comparison.png)

**Table 5 — Cross-Method & Cross-Model Agreement on Development Set (`train_dev`)**

| Metal | `Primary` Dev Perm vs. Test Perm ($\rho$) | `Primary` Dev Perm vs. Dev SHAP ($\rho$) | `ExtraTrees` SHAP vs. `Huber_Log1p` SHAP ($\rho$) | `ExtraTrees` MDI vs. `ExtraTrees` SHAP ($\rho$) | `ExtraTrees` Region SHAP Share | `Huber_Log1p` Region SHAP Share | `ExtraTrees` MDI Region Share |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Pb** | `0.250` | `0.750` | `0.321` | `0.893` | `88.3%` | `83.9%` | `89.5%` |
| **Cd** | `0.286` | `0.964` | `0.750` | `0.857` | `89.5%` | `77.4%` | `94.1%` |
| **Cr** | `0.321` | `0.714` | **`-0.036`** | `0.964` | `88.0%` | **`71.1%`** | `94.6%` |
| **Ni** | `0.714` | `0.964` | `0.821` | `0.964` | `79.0%` | `73.1%` | `87.2%` |
| **Zn** | `0.857` | `0.929` | `0.750` | `1.000` | `88.7%` | `75.4%` | `93.7%` |
| **Cu** | `0.429` | `0.821` | `0.893` | `0.893` | `78.4%` | `63.9%` | `86.2%` |
| **As*** | `0.393` | `0.893` | `0.071` | `0.964` | `57.8%` | `40.1%` | **`49.0%`** |

### Key Cross-Model Insights

1. **`ExtraTrees_Raw` vs. `Huber_Log1p` Inductive-Bias Contrast:**
   - Across **all 7 metals**, `ExtraTrees_Raw` concentrates a higher share of its Mean $|\text{SHAP}|$ in `region_cluster` (`78.4%–89.5%` for the 6 predictive metals) than `Huber_Log1p` (`63.9%–83.9%`). Why? In raw `mg/kg` space with `min_samples_leaf=3..12` and shallow depths (`Cd`/`As` `max_depth=6`), trees spend their primary variance-reducing splits partitioning regional hotspots, whereas `Huber_Log1p` learns smooth multiplicative log-linear slopes across continuous soil properties (`soc_pct` on `Ni/Zn/Cu`, `soil_ec_dSm` on `Cr`).
   - On **`Cr`**, `ExtraTrees_Raw` vs. `Huber_Log1p` SHAP rank correlation is `-0.036` because `ExtraTrees_Raw` weights `silt_pct` (`2.38`) and `clay_pct` (`1.78`) highest among soil features, whereas `Huber_Log1p` assigns larger log-linear effects to `soil_ec_dSm` (`6.46`) and `soc_pct` (`4.53`). Averaging the two explains why `Primary_Ensemble` outperforms both individual models on unseen test $R^2$ (`0.4905` for `Cr`; `0.4169` 6-metal mean)!
   - On **`Ni`** and **`Cu`**, both models strongly agree (`rho_et_vs_huber = 0.821` and `0.893`), reinforcing why Stage 13 observed strong ensemble synergy on `Ni` (`4/5` folds $R^2$, `5/5` folds MAE).
2. **Exposing MDI (Gini) Bias on Noise (`As`) vs. OOF Permutation Importance (`Figure 7B`):**
   - On `As`, `ExtraTrees_Raw` MDI assigns **`51.0%` of total impurity reduction** to continuous soil properties (`silt_pct 15.0%`, `soil_ph 9.3%`, `soc_pct 8.7%`, `clay_pct 8.1%`, `sand_pct 6.3%`, `soil_ec_dSm 3.6%`), which could mislead an analyst into believing soil chemistry predicts Arsenic.
   - **Dev 5-Fold OOF Permutation Importance exposes this artifact:** permuting all 6 soil properties jointly yields $\Delta R^2 = -0.0024$ (`0` out-of-sample signal), proving those `As` MDI splits were fitting random training noise!

---

## 7. Scientific Plausibility Assessment (Task 10)

Evaluating our XAI findings against soil geochemistry and Tamil Nadu environmental studies confirms high physical plausibility—alongside specific dataset boundary caveats:

1. **Regional Geochemical & Industrial Signatures (`region_cluster`):**
   - **`Ranipet_Vellore` (`+Cr`, `+Cd`):** Directly reflects Ranipet's well-documented legacy of chromate chemical manufacturing and leather tanning effluent contamination (`Cr` hotspot `TN_SOIL_0142 = 896.82 mg/kg` in dev; `TN_SOIL_0147 = 438.92 mg/kg` in test).
   - **`Chennai_Ennore` (`+Pb`, `+Cd`, `+Ni`):** Reflects dense urban traffic emissions, industrial estates, petrochemical/port corridors, and legacy leaded fuel/industrial deposition.
   - **`Salem_Dharmapuri` (`+Ni`):** Geochemically consistent with mafic/ultramafic and magnesite bedrock formations in the Salem belt that naturally enrich soil Ni (`TN_SOIL_0330 = 255.27 mg/kg`).
   - **`Coimbatore_Tiruppur` (`+Zn`, `+Cu`, `+Cr`):** Consistent with foundry, electroplating, machinery, and textile-dyeing industrial clusters.
   - **`Cauvery_Delta` (baseline):** Predominantly agricultural alluvial plain with lower industrial point-source loading.
2. **Positive `soc_pct` Complexation for Divalent Transition Metals (`Ni`, `Cu`, `Zn`):**
   - Humic and fulvic functional groups (carboxyl, phenolic) in soil organic matter strongly bind $\text{Cu}^{2+}$, $\text{Ni}^{2+}$, and $\text{Zn}^{2+}$ via inner-sphere complexation and cation exchange, increasing metal retention in topsoil. Our finding that `soc_pct` increases predicted `Ni` (`+12.7 mg/kg` PDP span), `Zn` (`+15.2 mg/kg`), and `Cu` (`+7.8 mg/kg`)—and aligns across both tree and log-linear models—is geochemically sound.
3. **Fine Texture (`clay_pct` $+$, `silt_pct` $-$) on `Cu` and `Ni`:**
   - Phyllosilicate clay minerals provide high specific surface area and permanent negative surface charge (Cation Exchange Capacity), enhancing retention of $\text{Cu}^{2+}$ and $\text{Ni}^{2+}$ relative to coarser fractions. Note, however, that because `clay + silt + sand = 100%`, opposing signs between `clay_pct` and `silt_pct` partly reflect compositional trade-offs.
4. **Why `soil_ph` Has Modest Importance for Total Metal Concentration (`mg/kg`):**
   - In soil science, `soil_ph` is a master variable controlling **metal solubility, speciation, and plant bioavailability** (e.g., pore-water or DTPA-extractable fraction), whereas **total soil metal concentration (`mg/kg`)** is primarily governed by source input (geogenic parent material + anthropogenic deposition) and long-term sorption capacity (`SOC`, `clay`). Thus, weak global `soil_ph` importance for total `mg/kg`—with only a modest negative association on `Pb`—is physically reasonable.
5. **Why Arsenic (`As`) Is Unpredictable from Bulk Topsoil Properties:**
   - Unlike cationic divalent metals (`Pb`, `Cd`, `Cu`, `Zn`, `Ni`), Arsenic exists primarily as oxyanions ($\text{H}_2\text{AsO}_4^-$, $\text{HAsO}_4^{2-}$) controlled by iron/aluminum oxyhydroxide mineralogy, redox potential (Eh), and local aquifer/geological anomalies—none of which are measured here.
6. **Dataset Structural Caveats (from Stage 2 EDA):**
   - The `soc_pct = 0.15%` lower-bound spike (`7.8%` of rows), `silt_pct < 5%` spike (`20.2%` of rows), and near-zero within-region Moran's $I$ ($\approx 0$) explain why local soil effects are smooth rather than spatially autocorrelated plumes, and why extreme hotspots (`Top 10%`) remain uncaptured by bulk physicochemical covariates.

---

## 8. Methodological Limitations & Causal Caution (Tasks 11–12)

### 8.1 Limitations of the Interpretation Methods (Task 11)

1. **Compositional Collinearity (`clay_pct + silt_pct + sand_pct = 100%`):**
   - Standard single-feature permutation and interventional SHAP vary `clay_pct` independently of `silt_pct` and `sand_pct`, creating unphysical soil textures (`sum != 100%`) and splitting credit arbitrarily among correlated texture columns. We mitigated this by reporting **joint `texture_group` block permutation importance** (`Table 1`), which shows true joint texture impact (`+0.0397` $\Delta R^2$ on `Cu`, `+0.0214` on `Ni`).
2. **Interventional vs. Conditional SHAP:**
   - Exact interventional SHAP replaces out-of-coalition features independently from `train_dev` marginals. While Stage 2 EDA showed the 6 soil features are nearly independent of `region_cluster` (Kruskal-Wallis $p \ge 0.066$ for 5 of 6), `clay/silt/sand` remain strongly negatively correlated (`r = -0.59 to -0.72`). Conditional SHAP would attribute shared texture variance differently.
3. **Tree MDI (Gini) Inflation:**
   - `ExtraTrees` MDI reflects in-sample impurity splits across continuous thresholds and assigns `51.0%` credit to soil features on pure-noise `As`; OOF CV permutation importance is essential to filter spurious splits.
4. **`Huber_Log1p` Collinearity & Multiplicative Scale:**
   - Because `Huber_Log1p` includes all three texture columns under L2 regularization (`alpha`), individual texture coefficients are only regularized compromises, and `expm1` back-transformation makes effects multiplicative (larger in `mg/kg` inside high-concentration regions than low-concentration regions).
5. **Right-Tail Leverage on $\Delta R^2$:**
   - Because $R^2$ is variance-based, a few extreme hotspots (`Cr = 896.82` in `train_dev`, `438.92` in `test_holdout`) can inflate/deflate $\Delta R^2$ relative to $\Delta\text{MAE}$, which is why we report both metrics.
6. **Coarse Regional Proxy Confounding & Within-Region Applicability Domain:**
   - `region_cluster` aggregates unmeasured geogenic mineralogy and localized industrial point sources into five regional step levels. Furthermore, as established by Stages 7/8/10 LORO CV, these explanations apply **strictly within the 5 studied Tamil Nadu clusters** and must not be extrapolated to new regions.

### 8.2 Predictive Associations vs. Causal Relationships (Task 12)

Feature importance, permutation drops, PDP curves, and SHAP values describe **how the statistical model maps observed covariates to predicted concentrations**, **not causal laws**:

- **Geographic Proxy Non-Causality:** A `+87.35 mg/kg` `region_cluster = Ranipet_Vellore` SHAP value does *not* mean geography itself generates chromium; it reflects historical chromate/tannery industrial loading concentrated in Ranipet.
- **Confounding in Soil Chemistry (`soc_pct`):** Although positive `soc_pct` slopes for `Ni`, `Zn`, and `Cu` are consistent with organic complexation, observational associations can equally reflect co-deposition of organic waste/biosolids with metals or unmeasured agricultural management practices. **Amending soil organic carbon or adjusting soil pH in the field will not cause total soil heavy metal concentration (`mg/kg`) to follow a PDP curve.**
- **Policy Implication:** Explainability confirms that bulk soil properties alone cannot replace localized spatial/industrial monitoring for hotspot screening—detecting extreme intra-cluster contamination (`Top 10%`) requires explicit point-source proximity, land-history, and proximal sensing covariates.

---

## 9. Saved Artifacts & Reproducibility Record (Task 13)

- **Explainability Script:** [`src/stage15_explainability.py`](../src/stage15_explainability.py) (supports full execution or `--from-saved` figure/config regeneration; `random_state = 42`).
- **Experiment Outputs (`experiments/stage15_explainability/`):**
  - [`intrinsic_extratrees_mdi.csv`](../experiments/stage15_explainability/intrinsic_extratrees_mdi.csv)
  - [`intrinsic_huber_log1p_coefficients.csv`](../experiments/stage15_explainability/intrinsic_huber_log1p_coefficients.csv)
  - [`permutation_importance_dev_oof_vs_test.csv`](../experiments/stage15_explainability/permutation_importance_dev_oof_vs_test.csv)
  - [`permutation_importance_grouped_blocks.csv`](../experiments/stage15_explainability/permutation_importance_grouped_blocks.csv)
  - [`shap_global_summary_dev_and_test.csv`](../experiments/stage15_explainability/shap_global_summary_dev_and_test.csv)
  - [`shap_region_cluster_shifts.csv`](../experiments/stage15_explainability/shap_region_cluster_shifts.csv)
  - [`shap_values_dev_primary.csv`](../experiments/stage15_explainability/shap_values_dev_primary.csv)
  - [`shap_values_test_primary.csv`](../experiments/stage15_explainability/shap_values_test_primary.csv)
  - [`pdp_and_directional_effects_dev.csv`](../experiments/stage15_explainability/pdp_and_directional_effects_dev.csv)
  - [`individual_sample_explanations.json`](../experiments/stage15_explainability/individual_sample_explanations.json)
  - [`model_explanation_comparison.csv`](../experiments/stage15_explainability/model_explanation_comparison.csv)
  - [`experiment_config.json`](../experiments/stage15_explainability/experiment_config.json) (includes SHA-256 verification of all 4 dataset splits and all 21 `.joblib` models + exact SHAP efficiency errors $\le 5.68 \times 10^{-14}$).
- **Diagnostic Figures (`reports/figures/stage15_explainability/`):**
  1. [`01_global_permutation_importance_dev_vs_test.png`](../reports/figures/stage15_explainability/01_global_permutation_importance_dev_vs_test.png)
  2. [`02_intrinsic_soil_feature_importance_zoom.png`](../reports/figures/stage15_explainability/02_intrinsic_soil_feature_importance_zoom.png)
  3. [`03_shap_summary_beeswarm_dev.png`](../reports/figures/stage15_explainability/03_shap_summary_beeswarm_dev.png)
  4. [`04_shap_regional_baseline_shifts.png`](../reports/figures/stage15_explainability/04_shap_regional_baseline_shifts.png)
  5. [`05_feature_effect_direction_and_pdp.png`](../reports/figures/stage15_explainability/05_feature_effect_direction_and_pdp.png)
  6. [`06_individual_waterfall_explanations.png`](../reports/figures/stage15_explainability/06_individual_waterfall_explanations.png)
  7. [`07_model_explanation_comparison.png`](../reports/figures/stage15_explainability/07_model_explanation_comparison.png)

---

*Stage 15 Explainable AI Analysis complete. No models were modified or retuned. Awaiting further instructions.*
