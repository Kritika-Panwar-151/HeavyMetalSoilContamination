# Stage 4: Machine Learning Prediction Task Definition

**Project:** Machine Learning for Heavy Metal Soil Contamination Prediction  
**Stage:** 4 — Finalization of Prediction Targets, Input Features, and Problem Formulation  
**Cleaned Input Dataset:** `data/processed/cleaned_soil_dataset.csv` (`448 rows × 19 columns`; unmodified)  
**Machine-Readable Specification:** `configs/task_definition.json`

> **Stage 4 Scope:** No models were trained, no train/test split was created, no dataset files were modified, and no artificial classification labels were fabricated. Every design choice below is grounded directly in the Stage 1–3 empirical findings.

---

## 1. Available Heavy Metal Target Variables

Seven continuous topsoil (`0–15 cm`) heavy metal / metalloid concentrations, all measured uniformly in **`mg/kg`** (`ICP-MS / AAS, EPA 3050B`):

| # | Target Column | Element | Valid *n* | Missing *n* (%) | Range (mg/kg) | Median (mg/kg) | Raw Skewness | Regional $\eta^2_H$ (Stage 2) | Global Moran's *I* |
|---:|---|---|---:|---:|---|---:|---:|---:|---:|
| 1 | `lead_mg_kg` | Lead (Pb) | 448 | 0 (0.00%) | 4.78 – 171.57 | 29.56 | +1.79 | 0.492 | +0.504 (*p*=0.001) |
| 2 | `cadmium_mg_kg` | Cadmium (Cd) | 448 | 0 (0.00%) | 0.074 – 4.430 | 0.569 | +2.43 | 0.340 | +0.293 (*p*=0.001) |
| 3 | `chromium_mg_kg` | Chromium (Cr) | 448 | 0 (0.00%) | 9.98 – 896.82 | 85.48 | +2.31 | 0.586 | +0.341 (*p*=0.001) |
| 4 | `nickel_mg_kg` | Nickel (Ni) | 448 | 0 (0.00%) | 10.86 – 255.27 | 35.79 | +2.08 | 0.469 | +0.429 (*p*=0.001) |
| 5 | `zinc_mg_kg` | Zinc (Zn) | 448 | 0 (0.00%) | 14.07 – 492.45 | 69.70 | +2.15 | 0.315 | +0.267 (*p*=0.001) |
| 6 | `copper_mg_kg` | Copper (Cu) | 448 | 0 (0.00%) | 9.12 – 159.73 | 41.63 | +1.39 | 0.369 | +0.297 (*p*=0.001) |
| 7 | `arsenic_mg_kg` | Arsenic (As) | 434 | 14 (3.12%) | 1.03 – 16.53 | 4.36 | +1.58 | 0.026 | +0.011 (*p*=0.551) |

---

## 2. Candidate Input Features & Structured Feature-Set Tiers

Out of the 19 columns in `cleaned_soil_dataset.csv`, 1 is an identifier (`sample_id`) and 7 are heavy metal targets, leaving **11 candidate predictor columns** grouped into 4 scientific categories:

| Group | Columns | Type | Empirical Status (Stages 1–3) | Finalized Inclusion Decision |
|---|---|---|---|---|
| **A. Soil Physicochemical (`6`)** | `soil_ph`, `soil_ec_dSm` (6 NaN), `soc_pct`, `clay_pct`, `silt_pct`, `sand_pct` | Continuous | `soc_pct` shows consistent positive within-region association with Ni, Cu, Zn, Cr; `clay_pct + silt_pct + sand_pct = 100%` exact closure. | **Include in all feature sets** (handle `soil_ec_dSm` imputation & texture collinearity inside Stage 6 pipelines). |
| **B. Land-Use Context (`1`)** | `land_use` (4 categories) | Categorical | Weak univariate signal in EDA (*p* ≥ 0.063), but retained to test nonlinear/region interactions without premature data-driven exclusion. | **Include in all feature sets** (one-hot encoded inside Stage 6 pipelines). |
| **C. Spatial Context (`3`)** | `region_cluster` (5 regions), `latitude`, `longitude` | Categorical + Continuous | Strongest explanatory signal for 6 of 7 metals ($\eta^2_H = 0.315–0.586$); within-region Moran's *I* ≈ 0; 28 longitudes clamped at `80.3°E`. | **Include in primary feature set (`F_full`) AND isolate via explicit ablations (`F_soil_region`, `F_soil_only`).** |
| **D. Temporal Context (`1`)** | `sampling_year` (`2021–2024`) | Discrete integer | Completely stationary across all 7 metals (all Kruskal-Wallis *p* ≥ 0.318, $\eta^2_H \le 0.0012$); soil heavy metals persist over decades. | **Exclude from primary feature set** to prevent campaign-year noise and avoid out-of-range extrapolation for future samples (2025+). *(May be tested as an optional diagnostic check if desired.)* |

### Finalized Feature-Set Configurations for Rigorous Research Comparison
1. **`F_full` (Primary — 10 features):** `soil_ph`, `soil_ec_dSm`, `soc_pct`, `clay_pct`, `silt_pct`, `sand_pct`, `land_use`, `region_cluster`, `latitude`, `longitude`. Evaluates full predictive capability within the 5 studied Tamil Nadu regions.
2. **`F_soil_region` (Ablation — 8 features):** Same as `F_full` **without** `latitude` and `longitude`. Directly tests the Stage 2 hypothesis that `region_cluster` captures nearly all spatial signal (given within-region Moran's *I* ≈ 0 and coastal coordinate clamping at `80.3°E`).
3. **`F_soil_only` (Ablation — 7 features):** Intrinsic soil physicochemical properties (`6`) + `land_use` (`1`), **without** any spatial identifiers. Quantifies pure soil-chemistry predictability and serves as the physically transferable model for locations outside the 5 studied Tamil Nadu clusters.

---

## 3. Problem Formulation & Evaluation of Simultaneous Multi-Metal Prediction

### Problem Type: Continuous Regression (Primary)
All 7 contamination variables are continuous concentrations (`mg/kg`), and no ground-truth contamination classes exist in the dataset. Continuous regression preserves quantitative precision, avoids arbitrary cutoff distortion, and supports flexible downstream environmental risk interpretation.

### Is Predicting Multiple Heavy Metals Simultaneously Appropriate?
Our Stage 2 EDA provides a direct, data-driven answer:
- Although global inter-metal correlations appear moderate (e.g., `Zn–Cu` *ρ* = +0.34, `Pb–Zn` *ρ* = -0.33, `Pb–Cu` *ρ* = -0.31), **all inter-metal correlations collapse to near zero (`|ρ| ≤ 0.11`) within each `region_cluster`** (e.g., `Zn–Cu` drops to `-0.02`, `Pb–Zn` to `-0.04`).
- The 7 metals span **vastly different scales** (`Cd`: 0.07–4.43 mg/kg vs. `Cr`: 10.0–896.8 mg/kg — >200× scale difference) and **vastly different signal-to-noise regimes** (`Cr` $\eta^2_H = 0.586$ vs. `As` $\eta^2_H = 0.026$).
- `arsenic_mg_kg` has 14 missing values (`3.12%`), whereas the other 6 metals are 100% complete (`n = 448`).

Therefore, **simultaneous multi-output regression is NOT expected to be the optimal primary formulation**, because there is minimal residual inter-metal covariance left to exploit once spatial context is provided, and forcing one shared model/hyperparameter configuration across heterogeneous metals risks degrading individual metal accuracy. However, evaluating a **multi-output regression benchmark** alongside separate per-metal models is scientifically valuable so that this hypothesis is confirmed **empirically** rather than assumed.

---

## 4. Comparative Analysis of Candidate Modeling Paradigms

| Paradigm | Advantages | Disadvantages | Suitability for This Project |
|---|---|---|---|
| **A. Separate Single-Target Regression Models (1 per metal, 7 total)** | • Allows different algorithms, hyperparameters, and target transforms (`raw` vs. `log1p`) per metal.<br>• Uses full `n = 448` for Pb, Cd, Cr, Ni, Zn, Cu and cleanly uses `n = 434` observed rows for As with zero target imputation.<br>• Handles 200× scale differences cleanly without multi-task loss weighting distortion.<br>• Produces crisp, metal-specific SHAP / feature-importance explanations.<br>• Directly answers whether different metals require different models. | • Requires training, tuning, and maintaining 7 models per algorithm family (computationally light here since *n* = 448).<br>• Does not exploit potential nonlinear cross-metal dependencies (though Stage 2 shows within-region `|ρ| ≤ 0.11`). | **Recommended Primary Approach** — best aligned with dataset structure, missingness, and research objectives. |
| **B. Single Multi-Output Regression Model (Joint 6- or 7-metal prediction)** | • Single unified model artifact and single inference pass.<br>• Could share latent representations if nonlinear cross-target structure exists.<br>• Clean benchmark for testing multi-task learning value. | • Forces shared hyperparameters/regularization across both high-signal (`Cr`, `Pb`, `Ni`) and near-noise (`As`) metals.<br>• Requires dropping 14 complete rows for the other 6 metals (`448 → 434`) or custom masked loss.<br>• Sensitive to 200× target scale mismatch unless targets are standardized/log-transformed jointly.<br>• Less transparent per-metal explainability. | **Recommended Secondary Comparative Benchmark** — test empirically on the same split against Paradigm A. |
| **C. Contamination Classification (Exceedance / Risk Tiers)** | • Intuitive categorical output (e.g., Low / Moderate / High risk) for non-technical audiences. | • **No ground-truth class labels exist in `DataSet.csv`.**<br>• Requires choosing external regulatory thresholds (Indian Awashthi, WHO/FAO, USEPA, etc.), which vary widely by jurisdiction and land use.<br>• Discards continuous concentration precision (e.g., conflating `Cr = 105` and `Cr = 897 mg/kg`).<br>• Introduces arbitrary threshold-dependent class imbalance. | **Not Recommended as an ML Target.** Instead, continuous regression outputs can be compared *post-hoc* against clearly cited published regulatory guidelines as an interpretive overlay in the Stage 16 dashboard. |

---

## 5. Data Leakage Identification & Safeguards

| Potential Leakage Vector | Status / Risk Level | Mandatory Safeguard |
|---|---|---|
| **`sample_id` & raw row order** | **Severe Leakage** — `sample_id` (`TN_SOIL_0001`–`0448`) is 100% block-ordered by `region_cluster`. | Strictly exclude `sample_id` and row index from all feature matrices `X`; shuffle reproducibly before splitting (Stage 5). |
| **Cross-target metal features** | **Severe Target Leakage** — other 6 metals are co-measured in the same lab ICP-MS/AAS assay (`EPA 3050B`). | Strictly prohibit using any heavy metal column as an input predictor when modeling another heavy metal. |
| **Exact duplicate rows** | **Resolved in Stage 3** — 3 exact duplicate rows (`TN_SOIL_0006`–`0008`) removed prior to splitting. | Use `data/processed/cleaned_soil_dataset.csv` (`448` unique rows) exclusively. |
| **Preprocessing fitted on full data** | **High Leakage Risk** — global imputation of `soil_ec_dSm`, scaling, encoding, feature selection, or target transforms. | Fit all imputers, scalers, encoders, feature selectors, and target transformers strictly inside training folds (Stage 6). |
| **Spatial / Regional context nuance** | **Context-Dependent Risk** — `region_cluster`, `latitude`, `longitude` are valid for within-region prediction across the 5 Tamil Nadu zones, but constitute spatial leakage if claiming pure soil-chemistry or unseen-region transferability. | Evaluate explicitly across feature tiers (`F_full`, `F_soil_region`, `F_soil_only`) AND contrast stratified within-region CV against Leave-One-Region-Out (LORO) spatial CV. |

---

## 6. Recommended Target & Evaluation Configuration

### Target Configuration
- **Primary Task:** **7 independent continuous regression tasks** predicting `lead_mg_kg`, `cadmium_mg_kg`, `chromium_mg_kg`, `nickel_mg_kg`, `zinc_mg_kg`, `copper_mg_kg`, and `arsenic_mg_kg` in `mg/kg`.
- **Unified Master Split Policy (For Stage 5):** A single reproducible master train/test split will be defined on the `448` unique `sample_id`s so all 7 metals and all model families are evaluated on the exact same held-out samples. For `arsenic_mg_kg`, the 14 rows with `NaN` target values will be filtered out strictly within the training partition and within the test partition (never imputed, and never causing rows to be dropped from the other 6 metals).
- **Secondary Benchmark:** Compare a unified **multi-output regression** model (evaluated on the 6 complete metals on `n = 448`, and on all 7 metals on the `n = 434` complete-target subset within the same master split) against the 7 independent models.

### Evaluation Metrics (Reported Consistently on Original `mg/kg` Scale)
- **Primary Metrics:**
  - **RMSE (`mg/kg`):** Captures large errors including contamination hotspots.
  - **MAE (`mg/kg`):** Robust complement to RMSE, reducing single-point leverage (e.g., `Cr = 896.82 mg/kg`).
  - **$R^2$ (Coefficient of Determination):** Scale-independent variance explained, enabling fair cross-metal comparison across Cd (`0.07–4.43`) through Cr (`10–897`).
- **Secondary Diagnostic Metrics:**
  - **MedAE (`mg/kg`):** Typical (median) error insensitive to extreme upper tails.
  - **Spearman $\rho$:** Rank-order correlation between predicted and observed concentrations (important for prioritizing high-risk sampling sites).
- **Target Transformation Rule:** When testing `log1p` target modeling (`TransformedTargetRegressor`) inside CV, predictions will always be inverted back to `mg/kg` before computing RMSE, MAE, $R^2$, MedAE, and Spearman $\rho$ for exact apples-to-apples comparison.

---

## 7. Prediction System Inputs & Outputs Specification

Designed to ensure smooth continuity from research experiments to the eventual Stage 16 interactive dashboard:

### System Inputs (New Topsoil `0–15 cm` Sample)
- **Soil Physicochemical Inputs:**
  - `soil_ph` (unitless; domain reference `4.8–9.2`)
  - `soil_ec_dSm` (`dS/m`; optional — handled by trained pipeline imputer if unavailable)
  - `soc_pct` (`%`)
  - `clay_pct`, `silt_pct`, `sand_pct` (`%`; validated so `clay + silt + sand = 100%`)
- **Environmental Context:**
  - `land_use` (`Agricultural`, `Industrial-Adjacent`, `Urban/Peri-Urban`, `Vegetation/Fallow`)
- **Spatial Context (Mode-Dependent):**
  - *Within-Study-Area Mode (`F_full` / `F_soil_region`):* `region_cluster` (`Cauvery_Delta`, `Chennai_Ennore`, `Coimbatore_Tiruppur`, `Ranipet_Vellore`, `Salem_Dharmapuri`) and optional `(latitude, longitude)` within Tamil Nadu.
  - *Out-of-Region / Soil-Only Mode (`F_soil_only`):* Uses intrinsic soil + land-use inputs only, displaying an explicit applicability-domain notice and the true validated performance of the soil-only model.

### System Outputs
- **Continuous Point Predictions (`mg/kg`):** Predicted concentrations for `Pb`, `Cd`, `Cr`, `Ni`, `Zn`, `Cu`, and `As`.
- **Reliability & Validation Transparency:** Per-metal validation and held-out test metrics (`RMSE`, `MAE`, `$R^2$`) surfaced alongside predictions — explicitly flagging low-predictability targets (e.g., if `As` remains near baseline).
- **Explainability Output (Stage 15–16):** Per-sample feature contributions (SHAP / feature attributions) explaining why the model predicted a given concentration.
- **Optional Interpretive Screening Context (Dashboard Overlay Only):** Side-by-side comparison of predicted `mg/kg` values against clearly cited published soil reference guidelines (not used as ML training labels).

---

## 8. Research Questions Grounded in the Finalized Task

1. **RQ1 — Metal-Specific Predictability & Model Suitability:** How accurately can machine learning algorithms predict individual topsoil heavy metal concentrations (`Pb`, `Cd`, `Cr`, `Ni`, `Zn`, `Cu`, `As`), and do optimal model families, hyperparameters, and target transformations (`raw` vs. `log1p`) differ across metals?
2. **RQ2 — Soil Chemistry vs. Spatial Context Contribution:** How much predictive performance is attributable to intrinsic soil physicochemical properties (`pH`, `EC`, `SOC`, texture) and `land_use` compared to macro-scale spatial context (`region_cluster`, `latitude`, `longitude`), and do raw coordinates improve accuracy over `region_cluster` alone?
3. **RQ3 — Within-Region Interpolation vs. Out-of-Region Spatial Generalization:** How does model performance under stratified within-region cross-validation compare against Leave-One-Region-Out (LORO) spatial cross-validation, and what limitations does this reveal for transferring soil contamination models to unseen regions?
4. **RQ4 — Single-Target vs. Multi-Output & Ensemble Effectiveness:** Given near-zero within-region inter-metal correlation, do independent per-metal models outperform joint multi-output regressors, and do ensemble methods (stacking/voting/blending) yield statistically meaningful gains over well-tuned individual algorithms?
5. **RQ5 — Scientific Interpretability, Hotspot Robustness & Failure Modes:** Do explainable AI analyses (SHAP and permutation importance) reflect geochemically meaningful drivers (regional industrial/geogenic profiles and `soc_pct` associations with `Ni`, `Cu`, `Zn`, `Cr`), how sensitive are models to high-leverage hotspots (e.g., Ranipet `Cr = 896.82 mg/kg`), and why do poorly structured targets such as `As` resist prediction from standard topsoil parameters?

---

## 9. Finalized Stage 4 Specification Checklist
- Primary task: **7 independent continuous regressions (`mg/kg`)** with a controlled **multi-output regression benchmark**.
- Primary feature set (`F_full`, 10 features) plus two structured ablations (`F_soil_region`, 8 features; `F_soil_only`, 7 features).
- Strict leakage safeguards documented (`sample_id`, `sampling_year`, cross-metal targets, global preprocessing excluded).
- No artificial classification labels fabricated.
- Ready for **Stage 5: Reproducible Train/Test Data Splitting** upon user instruction.
