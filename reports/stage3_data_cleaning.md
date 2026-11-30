# Stage 3: Data Cleaning Report

**Project:** Machine Learning for Heavy Metal Soil Contamination Prediction  
**Stage:** 3 — Data Cleaning (Model-Independent, Leakage-Safe)  
**Original Dataset (Preserved Untouched):** `DataSet.csv` (`SHA-256: 0b9d55a35de0b78e2b721f1dfb7fd140a87ec3169938965e1afecd246cd084d5`)  
**Cleaned Dataset (Separate File):** `data/processed/cleaned_soil_dataset.csv` (`SHA-256: e1ada8c30e776c42a6a8f3a8e74b9a968d2d85915df2ad1265ca6d7c9e02abfc`)  
**Reproducible Cleaning Script:** `src/stage3_clean_data.py`  
**Structured Audit Manifest:** `reports/stage3_cleaning_manifest.json`

---

## 1. Before-and-After Dataset Summary

| Metric | Before Cleaning (`DataSet.csv`) | After Cleaning (`cleaned_soil_dataset.csv`) | Change |
|---|---:|---:|---|
| **Rows** | 451 | **448** | `-3` exact duplicate rows removed |
| **Columns** | 22 | **19** | `-3` zero-variance constant metadata columns removed |
| **Unique `sample_id`s** | 448 | **448** | 100% unique (`TN_SOIL_0001`–`TN_SOIL_0448`) |
| **Exact Duplicate Rows** | 3 | **0** | Eliminated |
| **Missing Values (`soil_ec_dSm`)** | 6 (1.33%) | **6 (1.34%)** | Preserved as `NaN` (deferred to training-fold imputation in Stage 6) |
| **Missing Values (`arsenic_mg_kg`)** | 14 (3.10%) | **14 (3.12%)** | Preserved as `NaN` (never impute target values) |
| **Outliers Deleted** | — | **0** | All extreme hotspots verified environmentally plausible & retained |
| **Unit Conversions** | — | **0** | All units verified internally consistent |
| **Raw Dataset Integrity** | SHA-256 verified | **Unmodified** | Identical hash before and after execution |

---

## 2. Methodological Separation: Model-Independent Cleaning vs. Training-Only Preprocessing

To guarantee zero data leakage before Stage 5 (train/test splitting), Stage 3 strictly separates **model-independent cleaning** from **model-dependent preprocessing**:

| Operation | Category | Action Taken in Stage 3 | Reason |
|---|---|---|---|
| Exact duplicate removal (3 rows) | Model-independent | **Executed** | Identical copies cause direct train/test leakage if retained before splitting. |
| Zero-variance constant metadata removal (3 cols) | Model-independent | **Executed** | Single identical value across 100% of rows; carries zero statistical information (values archived in manifest/report). |
| String whitespace hygiene & dtype validation | Model-independent | **Executed** | Deterministic schema verification; 0 whitespace issues found. |
| Unit consistency & physical validity audit | Model-independent | **Executed** | Confirmed valid ranges and consistent units across all columns. |
| Imputing `soil_ec_dSm` (6 missing values) | **Model-dependent** | **Deferred to Stage 6** | Fitting an imputer (median/iterative/KNN) on the full dataset leaks test-set distribution statistics into training. |
| Handling `arsenic_mg_kg` missing targets (14 rows) | **Target-specific** | **Preserved as `NaN`** | Ground-truth targets must never be imputed; Arsenic models will filter/mask missing targets while all 448 rows remain usable for the other 6 metals. |
| Feature scaling (`StandardScaler`/`RobustScaler`) | **Model-dependent** | **Deferred to Stage 6** | Must be fitted strictly on training folds inside CV/pipelines. |
| Categorical encoding (`OneHotEncoder`) | **Model-dependent** | **Deferred to Stage 6** | Must be fitted strictly on training folds inside CV/pipelines. |
| Texture collinearity handling (`clay+silt+sand=100%`) | **Model-dependent** | **Deferred to Stage 6** | Model-family dependent (required for linear models; not required for trees). |
| Target transformation (`log1p` / `expm1`) | **Model-dependent** | **Deferred to Stage 6** | Must be wrapped inside `TransformedTargetRegressor` and evaluated in CV. |

---

## 3. Detailed Cleaning Decisions & Verification Audit

### 3.1 Confirmed Duplicate Records (Task 1)
- **Finding:** Rows at 0-based indices `448`, `449`, and `450` (CSV lines `450`, `451`, `452`) were exact byte-for-byte duplicates of rows `5`, `6`, and `7`:
  - `TN_SOIL_0006` (`Coimbatore_Tiruppur`, 2023, `Agricultural`)
  - `TN_SOIL_0007` (`Coimbatore_Tiruppur`, 2021, `Industrial-Adjacent`)
  - `TN_SOIL_0008` (`Coimbatore_Tiruppur`, 2023, `Agricultural`)
- **Action Taken:** Dropped the 3 trailing duplicate rows (`keep="first"`), reducing the dataset from `451` to `448` unique rows (`TN_SOIL_0001` through `TN_SOIL_0448`, zero gaps).
- **Non-Duplicate Shared Coordinates Preserved:** 3 distinct samples in `Chennai_Ennore` (`TN_SOIL_0390`, `TN_SOIL_0439`, `TN_SOIL_0447`) share coordinates `(13.5, 80.3)` due to eastern/northern boundary clamping, but have completely distinct soil chemistry and heavy metal values (e.g., `lead_mg_kg` = `31.38`, `101.14`, `109.50` mg/kg). These are **not** duplicates and were retained intact.

### 3.2 Missing Value Investigation & Strategy (Tasks 2–3)
No automatic mean imputation was applied. Missingness occurs in only two columns out of 19:

1. **`soil_ec_dSm` (Feature) — 6 missing values (`1.34%` of 448 rows):**
   - Sample IDs: `TN_SOIL_0114`, `TN_SOIL_0129`, `TN_SOIL_0130`, `TN_SOIL_0172`, `TN_SOIL_0220`, `TN_SOIL_0440`.
   - Missingness diagnostics: Independent of `land_use` ($\chi^2 = 1.65, p = 0.647$) and all numerical soil/metal variables (Mann-Whitney $p \ge 0.142$); mild borderline concentration in `Ranipet_Vellore` (4 of 6 rows, $\chi^2 = 9.18, p = 0.057$).
   - **Recommended Strategy (Stage 6):** Leave as `NaN` in Stage 3. Inside leakage-safe training pipelines (Stage 6), impute strictly on training folds using **median imputation** (preferred over mean because `soil_ec_dSm` is strongly right-skewed, `skew = +2.75`) or iterative/KNN imputation evaluated via CV, optionally with a missingness indicator check.
2. **`arsenic_mg_kg` (Target) — 14 missing values (`3.12%` of 448 rows):**
   - Sample IDs: `TN_SOIL_0020`, `TN_SOIL_0023`, `TN_SOIL_0075`, `TN_SOIL_0118`, `TN_SOIL_0148`, `TN_SOIL_0190`, `TN_SOIL_0216`, `TN_SOIL_0225`, `TN_SOIL_0298`, `TN_SOIL_0299`, `TN_SOIL_0306`, `TN_SOIL_0313`, `TN_SOIL_0330`, `TN_SOIL_0418`.
   - Missingness diagnostics: Completely consistent with MCAR — independent of `region_cluster` ($\chi^2 = 3.11, p = 0.540$), `land_use` ($\chi^2 = 1.45, p = 0.695$), and all numerical soil/metal properties ($p > 0.15$).
   - **Recommended Strategy (Stage 5/6):** **Never impute target values.** Retain all 448 rows in `cleaned_soil_dataset.csv` so the 6 complete heavy metal targets (`Pb`, `Cd`, `Cr`, `Ni`, `Zn`, `Cu`) utilize the full sample size (`n = 448`), while Arsenic models drop or mask only the 14 rows with missing `arsenic_mg_kg` (`n = 434`) within the established train and test partitions.

### 3.3 Validity, Impossible Values & Flagged Unverifiable Artifacts (Task 4)
All 448 cleaned records passed strict automated domain validity assertions:
- **No negative or zero measurements** in any continuous soil or heavy metal column.
- **`soil_ph`** ranges from `4.80` to `9.20` (within valid agronomic soil range `3.0–11.0`).
- **Soil texture closure:** `clay_pct + silt_pct + sand_pct = 100.000%` within `1e-6` on all 448 rows.
- **Coordinates:** All points fall within Tamil Nadu's geographic extent (`10.21°–13.50° N`, `76.51°–80.30° E`).
- **String hygiene:** Zero leading/trailing whitespace or inconsistent category spellings.

**Flagged Artifacts Preserved Without Unjustified Modification:**
Because the underlying field logs / data-generation scripts are unavailable, altering the following patterns would require unverifiable assumptions; they are therefore **flagged and preserved unmodified**:
- **Eastern/northern coordinate clamping:** `28` rows sit exactly at `longitude = 80.3000°E`, `6` rows at `latitude = 13.5000°N`, and `3` distinct samples stack at `(13.5, 80.3)`.
- **Soil property boundary pile-ups:** `35` rows sit at `soc_pct = 0.15%`; `91` rows have `silt_pct` in `[3.94, 5.0)%`; `6` rows sit at `soil_ph` endpoints (`4.80` or `9.20`).
- **Regional coordinate overlap:** `24` boundary samples lie geometrically closer to an adjacent region's centroid (e.g., `Chennai_Ennore`/`Ranipet_Vellore` and `Coimbatore_Tiruppur`/`Salem_Dharmapuri` margins). These reflect overlapping regional sampling envelopes and were **not** relabeled.

### 3.4 Unit Consistency Check (Task 5)
All measurement units are internally consistent across all 448 records; **no unit conversions were required**:
- Heavy metals (`Pb`, `Cd`, `Cr`, `Ni`, `Zn`, `Cu`, `As`): `mg/kg`
- Soil electrical conductivity (`soil_ec_dSm`): `dS/m`
- Soil organic carbon & particle fractions (`soc_pct`, `clay_pct`, `silt_pct`, `sand_pct`): `%`
- Soil acidity (`soil_ph`): standard unitless pH scale
- Coordinates (`latitude`, `longitude`): decimal degrees (WGS84)
- Topsoil depth (archived metadata `soil_depth_cm`): `0-15 cm`

### 3.5 Data Types Standardized (Task 6)
Explicit deterministic schema enforced on `cleaned_soil_dataset.csv`:
- `string`: `sample_id`, `region_cluster`, `land_use`
- `int64`: `sampling_year`
- `float64`: `latitude`, `longitude`, `soil_ph`, `soil_ec_dSm`, `soc_pct`, `clay_pct`, `silt_pct`, `sand_pct`, `lead_mg_kg`, `cadmium_mg_kg`, `chromium_mg_kg`, `nickel_mg_kg`, `zinc_mg_kg`, `copper_mg_kg`, `arsenic_mg_kg`

### 3.6 Outlier Investigation & Retention Justification (Tasks 7–8)
All extreme upper-tail records (`> Q3 + 3×IQR`) identified in Stage 2 were inspected in full across all columns:

| Sample ID | Region | Land Use | Extreme Value | Companion Measurements | Decision & Scientific Justification |
|---|---|---|---|---|---|
| `TN_SOIL_0142` | `Ranipet_Vellore` | Urban/Peri-Urban | `Cr = 896.82 mg/kg` | `Cd = 2.62`, `pH = 7.68`, `EC = 0.65`, `Pb = 44.17` | **Retain.** Ranipet is a historically severe chromate/tannery site; co-elevated Cd supports genuine hotspot. Flagged for RMSE sensitivity check during modeling. |
| `TN_SOIL_0154` | `Ranipet_Vellore` | Agricultural | `Cd = 4.430 mg/kg` | `Cr = 353.88`, `pH = 7.32`, `EC = 0.67` | **Retain.** Co-elevated Cr/Cd within Ranipet belt; all soil properties normal. |
| `TN_SOIL_0100` | `Coimbatore_Tiruppur` | Urban/Peri-Urban | `Zn = 492.45 mg/kg` | `Cr = 109.41`, `Cu = 69.76`, `pH = 8.19` | **Retain.** Consistent with Coimbatore–Tiruppur foundry/textile/electroplating Zn enrichment. |
| `TN_SOIL_0330` | `Salem_Dharmapuri` | Agricultural | `Ni = 255.27 mg/kg` | `Cr = 132.07`, `pH = 5.64`, `SOC = 1.21%` | **Retain.** Classic ultramafic/magnesite Ni-Cr geological enrichment in Salem. |
| `TN_SOIL_0415` | `Chennai_Ennore` | Agricultural | `Pb = 171.57 mg/kg` | `Zn = 134.39`, `pH = 8.95`, `lon = 80.30` | **Retain.** Continuous upper tail of Chennai–Ennore Pb hotspot distribution. |
| `TN_SOIL_0016` | `Coimbatore_Tiruppur` | Agricultural | `Cu = 159.73 mg/kg` | `Zn = 195.31`, `Cr = 153.78`, `Clay = 44.61%` | **Retain.** Co-elevated Cu/Zn/Cr industrial triad; physically valid. |
| `TN_SOIL_0423` | `Chennai_Ennore` | Vegetation/Fallow | `EC = 4.500 dS/m` | `pH = 8.06`, coastal Chennai (`80.17°E`) | **Retain.** Classic moderately saline coastal alkaline soil (EC > 4 dS/m). |

**Conclusion:** **Zero outliers were removed.** Removing legitimate environmental hotspots would artificially deflate prediction error while biasing models away from the exact high-contamination cases that matter most in environmental monitoring.

### 3.7 Irrelevant Metadata, Identifiers & Non-Model-Input Columns (Task 9)
- **Removed from `cleaned_soil_dataset.csv` (Zero-Variance Metadata, Archived Here):**
  1. `soil_depth_cm`: `"0-15"` on 448/448 rows (100%)
  2. `analytical_method`: `"ICP-MS / AAS (EPA 3050B)"` on 448/448 rows (100%)
  3. `qc_status`: `"PASSED"` on 448/448 rows (100%)
- **Retained in `cleaned_soil_dataset.csv` for Traceability Only (Must NOT Be Used as Model Input):**
  - `sample_id`: Retained solely as the unique sample key for reproducible train/test split manifests, residual inspection, and dashboard record lookup. Must be dropped from feature matrix `X` prior to modeling.
- **Columns Flagged for Formal Stage 4 Feature Finalization (Not Dropped Prematurely):**
  - `sampling_year` (EDA showed stationary distributions across 2021–2024, all *p* ≥ 0.318) and spatial variables (`region_cluster`, `latitude`, `longitude`) are retained in `cleaned_soil_dataset.csv` so Stage 4 can formally document and finalize feature sets.

### 3.8 Potential Data Leakage Columns & Safeguards (Task 10)
1. **Identifier / Row-Order Leakage (`sample_id` & row index):** `sample_id` is strictly block-ordered by `region_cluster`:
   - `TN_SOIL_0001`–`0112`: `Coimbatore_Tiruppur`
   - `TN_SOIL_0113`–`0202`: `Ranipet_Vellore`
   - `TN_SOIL_0203`–`0314`: `Cauvery_Delta`
   - `TN_SOIL_0315`–`0381`: `Salem_Dharmapuri`
   - `TN_SOIL_0382`–`0448`: `Chennai_Ennore`  
   Using `sample_id` or unshuffled row order directly leaks `region_cluster`.
2. **Cross-Target Leakage (Other Heavy Metals):** Predicting one heavy metal using the other 6 heavy metals from the same ICP-MS/AAS assay constitutes target leakage for standard soil-property prediction and must be prohibited unless explicitly framed as a separate cross-metal proxy experiment.
3. **Duplicate-Row Leakage:** Resolved in Stage 3 by dropping the 3 exact duplicate rows before splitting.
4. **Spatial Leakage Context:** Including `region_cluster`, `latitude`, and `longitude` is valid for within-region spatial prediction, but would constitute spatial leakage if claiming soil-chemistry-only or unseen-region generalization—reinforcing the need for explicit feature-set ablation and spatial validation in later stages.
5. **Preprocessing Leakage:** Prevented by deferring imputation, scaling, encoding, and target transformations until after Stage 5 train/test splitting.

---

## 4. Cleaned Dataset Schema (`data/processed/cleaned_soil_dataset.csv`)

- **Shape:** `448 rows × 19 columns`
- **Columns (19):** `sample_id`, `region_cluster`, `latitude`, `longitude`, `sampling_year`, `land_use`, `soil_ph`, `soil_ec_dSm`, `soc_pct`, `clay_pct`, `silt_pct`, `sand_pct`, `lead_mg_kg`, `cadmium_mg_kg`, `chromium_mg_kg`, `nickel_mg_kg`, `zinc_mg_kg`, `copper_mg_kg`, `arsenic_mg_kg`
- **Ready For:** Stage 4 (Finalization of Prediction Targets and Input Features).
