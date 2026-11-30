# Stage 1: Dataset Inspection Report

**Project:** Machine Learning for Heavy Metal Soil Contamination Prediction  
**Stage:** 1 — Dataset Inspection (Read-Only)  
**Source Dataset:** `DataSet.csv` (preserved unmodified)

---

## 1. Dataset Identification & File Metadata

| Property | Value |
|---|---|
| File Name | `DataSet.csv` |
| File Path | `C:\LOCAL DISK-D\Projects\HeavyMetal\HeavyMetalSoilContamination\DataSet.csv` |
| File Size | 82,155 bytes (~80.2 KB) |
| Format / Delimiter | CSV (comma-separated) |
| Encoding | UTF-8 (no BOM) |
| Line Endings | LF (`\n`), 452 lines total (1 header + 451 data rows) |
| Row Width Consistency | Uniform — all 451 data rows contain exactly 22 fields |
| Header Whitespace Issues | None |
| Non-Standard Missing / Censored Tokens | None detected (no `"NA"`, `"N/A"`, `"null"`, `"-"`, `"<LOD"`, `"BDL"`, etc.; missing values appear strictly as empty fields) |

---

## 2. Dataset Dimensions

- **Total Rows:** `451` (comprising `448` unique `sample_id` values + `3` exact duplicate rows)
- **Total Columns:** `22`

### Complete Column List (In Order)
1. `sample_id`
2. `region_cluster`
3. `latitude`
4. `longitude`
5. `soil_depth_cm`
6. `sampling_year`
7. `land_use`
8. `soil_ph`
9. `soil_ec_dSm`
10. `soc_pct`
11. `clay_pct`
12. `silt_pct`
13. `sand_pct`
14. `lead_mg_kg`
15. `cadmium_mg_kg`
16. `chromium_mg_kg`
17. `nickel_mg_kg`
18. `zinc_mg_kg`
19. `copper_mg_kg`
20. `arsenic_mg_kg`
21. `analytical_method`
22. `qc_status`

---

## 3. Data Types & Missing Values

| # | Column Name | Inferred Dtype | Semantic Type | Non-Null | Missing Count | Missing % | Unique Values |
|---:|---|---|---|---:|---:|---:|---:|
| 1 | `sample_id` | `str` | Sample identifier | 451 | 0 | 0.00% | 448 |
| 2 | `region_cluster` | `str` | Categorical (spatial region) | 451 | 0 | 0.00% | 5 |
| 3 | `latitude` | `float64` | Continuous (geographic coord) | 451 | 0 | 0.00% | 443 |
| 4 | `longitude` | `float64` | Continuous (geographic coord) | 451 | 0 | 0.00% | 421 |
| 5 | `soil_depth_cm` | `str` | Constant metadata | 451 | 0 | 0.00% | 1 |
| 6 | `sampling_year` | `int64` | Discrete numeric (temporal) | 451 | 0 | 0.00% | 4 |
| 7 | `land_use` | `str` | Categorical | 451 | 0 | 0.00% | 4 |
| 8 | `soil_ph` | `float64` | Continuous (soil property) | 451 | 0 | 0.00% | 237 |
| 9 | `soil_ec_dSm` | `float64` | Continuous (soil property) | 445 | **6** | **1.33%** | 370 |
| 10 | `soc_pct` | `float64` | Continuous (soil property) | 451 | 0 | 0.00% | 358 |
| 11 | `clay_pct` | `float64` | Continuous (compositional %) | 451 | 0 | 0.00% | 420 |
| 12 | `silt_pct` | `float64` | Continuous (compositional %) | 451 | 0 | 0.00% | 406 |
| 13 | `sand_pct` | `float64` | Continuous (compositional %) | 451 | 0 | 0.00% | 413 |
| 14 | `lead_mg_kg` | `float64` | Continuous (heavy metal) | 451 | 0 | 0.00% | 428 |
| 15 | `cadmium_mg_kg` | `float64` | Continuous (heavy metal) | 451 | 0 | 0.00% | 374 |
| 16 | `chromium_mg_kg` | `float64` | Continuous (heavy metal) | 451 | 0 | 0.00% | 442 |
| 17 | `nickel_mg_kg` | `float64` | Continuous (heavy metal) | 451 | 0 | 0.00% | 441 |
| 18 | `zinc_mg_kg` | `float64` | Continuous (heavy metal) | 451 | 0 | 0.00% | 445 |
| 19 | `copper_mg_kg` | `float64` | Continuous (heavy metal) | 451 | 0 | 0.00% | 429 |
| 20 | `arsenic_mg_kg` | `float64` | Continuous (heavy metal) | 437 | **14** | **3.10%** | 337 |
| 21 | `analytical_method` | `str` | Constant metadata | 451 | 0 | 0.00% | 1 |
| 22 | `qc_status` | `str` | Constant metadata | 451 | 0 | 0.00% | 1 |

### Row-Level Missingness Profile
- **Complete cases (0 missing values):** `431` rows (`95.57%`)
- **Rows with exactly 1 missing value:** `20` rows (`4.43%`)
- **Rows with ≥ 2 missing values:** `0` rows (`0.00%`)
- **Samples missing `soil_ec_dSm` (6):** `TN_SOIL_0114`, `TN_SOIL_0129`, `TN_SOIL_0130`, `TN_SOIL_0172`, `TN_SOIL_0220`, `TN_SOIL_0440`
- **Samples missing `arsenic_mg_kg` (14):** `TN_SOIL_0020`, `TN_SOIL_0023`, `TN_SOIL_0075`, `TN_SOIL_0118`, `TN_SOIL_0148`, `TN_SOIL_0190`, `TN_SOIL_0216`, `TN_SOIL_0225`, `TN_SOIL_0298`, `TN_SOIL_0299`, `TN_SOIL_0306`, `TN_SOIL_0313`, `TN_SOIL_0330`, `TN_SOIL_0418`

### Missingness Breakdown by Group

| `region_cluster` | Missing `soil_ec_dSm` | Missing `arsenic_mg_kg` |
|---|---:|---:|
| `Cauvery_Delta` | 1 | 6 |
| `Chennai_Ennore` | 1 | 1 |
| `Coimbatore_Tiruppur` | 0 | 3 |
| `Ranipet_Vellore` | 4 | 3 |
| `Salem_Dharmapuri` | 0 | 1 |

| `land_use` | Missing `soil_ec_dSm` | Missing `arsenic_mg_kg` |
|---|---:|---:|
| `Agricultural` | 4 | 7 |
| `Industrial-Adjacent` | 0 | 2 |
| `Urban/Peri-Urban` | 1 | 4 |
| `Vegetation/Fallow` | 1 | 1 |

| `sampling_year` | Missing `soil_ec_dSm` | Missing `arsenic_mg_kg` |
|---|---:|---:|
| `2021` | 0 | 1 |
| `2022` | 2 | 7 |
| `2023` | 3 | 5 |
| `2024` | 1 | 1 |

---

## 4. Duplicate Rows Analysis

- **Exact full-row duplicates:** **3 rows**
  - 0-based row indices `448`, `449`, and `450` (CSV lines 450, 451, and 452 — the last 3 lines of the file) are exact byte-for-byte duplicates of rows `5`, `6`, and `7`:
    - `TN_SOIL_0006` (`Coimbatore_Tiruppur`, 2023, `Agricultural`)
    - `TN_SOIL_0007` (`Coimbatore_Tiruppur`, 2021, `Industrial-Adjacent`)
    - `TN_SOIL_0008` (`Coimbatore_Tiruppur`, 2023, `Agricultural`)
- **Duplicate rows ignoring `sample_id`:** **3 rows** (identical set to above)
- **Duplicate `sample_id` values:** **3** (`TN_SOIL_0006`, `TN_SOIL_0007`, `TN_SOIL_0008`). All `sample_id` values follow `TN_SOIL_####` and span `TN_SOIL_0001` through `TN_SOIL_0448` contiguously with zero missing IDs in the sequence.
- **Duplicate `(latitude, longitude)` pairs:** **5 duplicate pairs** total:
  - 3 from the exact duplicate rows above.
  - 2 additional pairs caused by **3 distinct samples** in `Chennai_Ennore` (`TN_SOIL_0390`, `TN_SOIL_0439`, `TN_SOIL_0447`) sharing the exact boundary coordinate `(13.5000, 80.3000)` despite having distinct soil chemistry and heavy metal concentrations (e.g., `lead_mg_kg` = `31.38`, `101.14`, `109.50` mg/kg respectively).

---

## 5. Descriptive Statistics for Numerical Columns

No numerical column contains zero (`0`) or negative (`< 0`) values.

### Core Summary Statistics

| Column | Count | Mean | Std | Min | 25% (Q1) | 50% (Median) | 75% (Q3) | Max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `latitude` | 451 | 11.7658 | 0.9738 | 10.2108 | 10.9411 | 11.4547 | 12.8219 | 13.5000 |
| `longitude` | 451 | 78.6689 | 1.0681 | 76.5081 | 77.7083 | 78.9412 | 79.5033 | 80.3000 |
| `sampling_year` | 451 | 2022.4545 | 0.8992 | 2021.0000 | 2022.0000 | 2022.0000 | 2023.0000 | 2024.0000 |
| `soil_ph` | 451 | 7.1542 | 0.8139 | 4.8000 | 6.6000 | 7.1800 | 7.7250 | 9.2000 |
| `soil_ec_dSm` | 445 | 0.7013 | 0.4658 | 0.1050 | 0.3970 | 0.6070 | 0.8850 | 4.5000 |
| `soc_pct` | 451 | 0.6952 | 0.4767 | 0.1500 | 0.3485 | 0.5810 | 0.9270 | 2.8000 |
| `clay_pct` | 451 | 27.4201 | 9.3593 | 5.0000 | 20.8150 | 27.8600 | 33.8300 | 54.9300 |
| `silt_pct` | 451 | 20.5312 | 13.2945 | 3.9400 | 7.6050 | 19.5500 | 30.4300 | 58.9300 |
| `sand_pct` | 451 | 52.0487 | 10.8123 | 19.8400 | 45.1450 | 52.4100 | 59.5950 | 79.2000 |
| `lead_mg_kg` | 451 | 36.9361 | 26.0039 | 4.7800 | 19.1450 | 29.5600 | 44.1400 | 171.5700 |
| `cadmium_mg_kg` | 451 | 0.7014 | 0.5432 | 0.0740 | 0.3375 | 0.5690 | 0.9030 | 4.4300 |
| `chromium_mg_kg` | 451 | 114.6584 | 94.8886 | 9.9800 | 47.4750 | 85.4800 | 158.1350 | 896.8200 |
| `nickel_mg_kg` | 451 | 46.7781 | 32.3362 | 10.8600 | 25.5300 | 35.7900 | 58.1850 | 255.2700 |
| `zinc_mg_kg` | 451 | 86.2843 | 55.1345 | 14.0700 | 49.8450 | 69.7000 | 107.6500 | 492.4500 |
| `copper_mg_kg` | 451 | 46.7210 | 24.4735 | 9.1200 | 29.7000 | 41.6300 | 57.2900 | 159.7300 |
| `arsenic_mg_kg` | 437 | 5.0567 | 2.7585 | 1.0300 | 3.2200 | 4.3600 | 6.1000 | 16.5300 |

### Extended Distribution & Tail Diagnostics

| Column | 1% | 5% | 95% | 99% | Skewness | Kurtosis | IQR Low Outliers | IQR High Outliers | Min Freq | Max Freq |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `latitude` | 10.2831 | 10.5269 | 13.3054 | 13.5000 | 0.3373 | -1.3640 | 0 | 0 | 1 | **6** |
| `longitude` | 76.6527 | 76.9771 | 80.3000 | 80.3000 | -0.2759 | -1.1181 | 0 | 0 | 1 | **28** |
| `sampling_year` | 2021 | 2021 | 2024 | 2024 | 0.0446 | -0.7589 | 0 | 0 | 68 | 58 |
| `soil_ph` | 5.2500 | 5.8350 | 8.5350 | 9.0800 | -0.0384 | -0.0551 | 3 | 0 | **3** | **3** |
| `soil_ec_dSm` | 0.1300 | 0.2066 | 1.5036 | 2.2827 | **2.7512** | **14.5702** | 0 | 16 | 1 | 1 |
| `soc_pct` | 0.1500 | 0.1500 | 1.6980 | 2.1050 | 1.3153 | 1.9339 | 0 | 19 | **35** | 1 |
| `clay_pct` | 6.7750 | 12.2050 | 42.5600 | 47.8500 | -0.0126 | -0.4248 | 0 | 1 | 1 | 1 |
| `silt_pct` | 4.0750 | 4.4700 | 44.7350 | 49.5700 | 0.4602 | -0.8067 | 0 | 0 | 1 | 1 |
| `sand_pct` | 26.9150 | 33.1350 | 68.9800 | 72.7500 | -0.2184 | -0.3579 | 1 | 0 | 1 | 1 |
| `lead_mg_kg` | 8.4750 | 11.8400 | 93.7500 | 121.3850 | **1.7871** | 3.6191 | 0 | 35 | 1 | 1 |
| `cadmium_mg_kg` | 0.1210 | 0.1925 | 1.7015 | 2.7460 | **2.4258** | **9.0818** | 0 | 22 | 1 | 1 |
| `chromium_mg_kg` | 16.7900 | 25.6900 | 300.4100 | 410.0350 | **2.3143** | **10.8203** | 0 | 17 | 1 | 1 |
| `nickel_mg_kg` | 12.6700 | 15.9000 | 114.1800 | 164.0250 | **2.0781** | **6.1018** | 0 | 26 | 1 | 1 |
| `zinc_mg_kg` | 21.8100 | 30.0250 | 194.5650 | 266.8850 | **2.1459** | **8.2107** | 0 | 23 | 1 | 1 |
| `copper_mg_kg` | 14.3150 | 17.7150 | 92.0150 | 123.9800 | **1.3876** | 2.5537 | 0 | 19 | 1 | 1 |
| `arsenic_mg_kg` | 1.2360 | 2.1060 | 10.8580 | 14.9608 | **1.5797** | 2.8957 | 0 | 26 | 1 | 1 |

---

## 6. Categorical & Discrete Column Distributions

### `region_cluster` (5 unique values, 0 missing)
| Value | Count | Percentage |
|---|---:|---:|
| `Coimbatore_Tiruppur` | 115 *(112 excluding exact duplicates)* | 25.50% |
| `Cauvery_Delta` | 112 | 24.83% |
| `Ranipet_Vellore` | 90 | 19.96% |
| `Salem_Dharmapuri` | 67 | 14.86% |
| `Chennai_Ennore` | 67 | 14.86% |

### `land_use` (4 unique values, 0 missing)
| Value | Count | Percentage |
|---|---:|---:|
| `Agricultural` | 221 | 49.00% |
| `Industrial-Adjacent` | 89 | 19.73% |
| `Urban/Peri-Urban` | 82 | 18.18% |
| `Vegetation/Fallow` | 59 | 13.08% |

### `sampling_year` (4 unique values, discrete integer, 0 missing)
| Year | Count | Percentage |
|---|---:|---:|
| `2021` | 68 | 15.08% |
| `2022` | 168 | 37.25% |
| `2023` | 157 | 34.81% |
| `2024` | 58 | 12.86% |

### Zero-Variance (Constant) Categorical Columns
| Column | Sole Unique Value | Count | Percentage |
|---|---|---:|---:|
| `soil_depth_cm` | `0-15` | 451 | 100.00% |
| `analytical_method` | `ICP-MS / AAS (EPA 3050B)` | 451 | 100.00% |
| `qc_status` | `PASSED` | 451 | 100.00% |

### Identifier Column
- `sample_id`: `448` unique string identifiers (`TN_SOIL_0001` through `TN_SOIL_0448`, with 3 duplicated IDs).

---

## 7. Possible Target Variables (Heavy Metal Contamination)

Seven continuous heavy metal / metalloid concentration columns, all consistently expressed in **`mg/kg`**:

1. `lead_mg_kg` (Pb) — 0 missing
2. `cadmium_mg_kg` (Cd) — 0 missing
3. `chromium_mg_kg` (Cr) — 0 missing
4. `nickel_mg_kg` (Ni) — 0 missing
5. `zinc_mg_kg` (Zn) — 0 missing
6. `copper_mg_kg` (Cu) — 0 missing
7. `arsenic_mg_kg` (As) — **14 missing (`3.10%`)**

*Important note on targets:* Ground-truth target values should not be imputed for test evaluation; for Arsenic, rows with missing `arsenic_mg_kg` will require dedicated handling (e.g., filtering for As-specific training/evaluation or masked loss in multi-output settings). In addition, other heavy metals should **not** be used as predictors of a target heavy metal unless an experiment is explicitly designed and documented as a cross-metal proxy study.

---

## 8. Possible Input Features vs. Identifiers / Metadata / Restricted Columns

### Candidate Input Features (Pending EDA & Scientific Justification)
- **Soil physicochemical properties:** `soil_ph`, `soil_ec_dSm`, `soc_pct`, `clay_pct`, `silt_pct`, `sand_pct`
- **Land-use context:** `land_use`
- **Spatial & temporal context (requires deliberate experimental framing):** `region_cluster`, `latitude`, `longitude`, `sampling_year`

### Identifiers, Metadata & Columns Requiring Caution

| Column(s) | Classification | Modeling Considerations |
|---|---|---|
| `sample_id` | Identifier | Unique row key (`TN_SOIL_0001`–`0448`). Ordered sequentially by `region_cluster`, so inclusion would leak regional grouping. Must be excluded from modeling. |
| `soil_depth_cm`, `analytical_method`, `qc_status` | Constant metadata | 100% constant (zero variance). Provide zero predictive information; keep only for dataset documentation and provenance. |
| `latitude`, `longitude`, `region_cluster` | Spatial descriptors | Directly encode geographic location. Useful for within-region spatial interpolation across the 5 Tamil Nadu regions, but risk memorization of regional means and poor transfer to unseen areas. Should be tested deliberately (e.g., comparing soil-only vs. soil+spatial feature sets). |
| `sampling_year` | Temporal metadata | Narrow 4-year window (2021–2024). Soil heavy metals persist over decades; unless EDA reveals genuine temporal trends or campaign effects, this may act as noise or a sampling confounder. |
| `clay_pct`, `silt_pct`, `sand_pct` | Compositional triplet | Sum to **exactly `100.000000%`** on all 451 rows (`std = 0.0`). Exact linear collinearity creates rank deficiency for linear models and requires careful treatment during preprocessing/feature engineering. |

---

## 9. Potential Data Quality Issues, Suspicious Values & Distribution Anomalies

1. **Exact Duplicate Rows (Leakage Risk):**
   - Three rows (`TN_SOIL_0006`, `TN_SOIL_0007`, `TN_SOIL_0008`) are duplicated identically at the end of `DataSet.csv`. Leaving them in place before splitting would allow identical samples to appear in both training and test partitions.
2. **Coordinate Boundary Clipping / Pile-Up:**
   - `longitude == 80.3000` appears **28 times (`6.21%`)** — 27 in `Chennai_Ennore` and 1 in `Ranipet_Vellore`.
   - `latitude == 13.5000` appears **6 times (`1.33%`)**, all in `Chennai_Ennore`.
   - **3 distinct samples** (`TN_SOIL_0390`, `TN_SOIL_0439`, `TN_SOIL_0447`) pile up at the exact corner `(13.5000, 80.3000)` despite distinct soil and metal values, indicating bounding-box clipping along the northeast Tamil Nadu coast.
3. **Soil Property Boundary Clipping & Silt Distribution Anomaly:**
   - `soc_pct == 0.15` occurs **35 times (`7.76%`)** (hard lower floor), and maximum sits at exactly `2.80` (1 row).
   - `silt_pct` shows a sharp lower-end pile-up: **91 rows (`20.18%`)** fall within `[3.94, 5.0)`, whereas only **6 rows (`1.33%`)** fall within `[5.0, 6.0)`. Combined with `clay_pct + silt_pct + sand_pct == 100.000000%` on every row, this suggests a texture-closure / floor-clamping artifact.
   - `soil_ph` hits exact endpoints `4.80` (3 rows) and `9.20` (3 rows); `clay_pct` hits exact `5.00` (1 row); `soil_ec_dSm` reaches `4.50` (1 row; next highest values are `3.494`, `3.227`, `2.583`).
   - *Provenance note:* These simultaneous boundary pile-ups (`soc_pct = 0.15`, `lon = 80.3`, `lat = 13.5`, `silt_pct` in `[3.94, 5.0)`, exact 100% texture closure) should be examined closely in Stage 2 (EDA) and documented transparently (whether reflecting winsorization/censoring during compilation or synthetic/semi-synthetic generation).
4. **Heavy Right-Skewness & Upper-Tail Hotspots (Do Not Automatically Discard):**
   - All 7 metals and `soil_ec_dSm` exhibit strong right-skewness (`skew = 1.39` to `2.75`) and heavy upper tails.
   - Extreme values align closely with known Tamil Nadu geochemical and industrial hotspots:
     - **Chromium (`max = 896.82 mg/kg`):** `TN_SOIL_0142` (`Ranipet_Vellore`, Urban/Peri-Urban); 3 of the top 5 Cr values are in `Ranipet_Vellore` (known chromate/tannery belt) and 2 in `Coimbatore_Tiruppur`.
     - **Nickel (`max = 255.27 mg/kg`):** All top 5 Ni values (`167.96–255.27 mg/kg`) occur in `Salem_Dharmapuri` (known ultramafic/magnesite geological belt).
     - **Lead (`max = 171.57 mg/kg`):** All top 5 Pb values (`123.17–171.57 mg/kg`) occur in `Chennai_Ennore` (urban/industrial corridor).
     - **Zinc (`max = 492.45 mg/kg`) & Copper (`max = 159.73 mg/kg`):** All top 5 Zn (`269.07–492.45 mg/kg`) and all top 5 Cu (`124.75–159.73 mg/kg`) values occur in `Coimbatore_Tiruppur` (foundry/textile/industrial cluster).
     - **Cadmium (`max = 4.430 mg/kg`):** Top 5 values split between `Ranipet_Vellore` and `Chennai_Ennore`.
     - **Arsenic (`max = 16.53 mg/kg`):** Distributed more evenly across regions (`Coimbatore_Tiruppur`, `Chennai_Ennore`, `Cauvery_Delta`).
   - Therefore, high concentrations represent plausible domain hotspots rather than obvious data-entry errors and must **not** be automatically dropped.
5. **Unit Consistency:**
   - All heavy metals are consistently reported in `mg/kg`, EC in `dS/m`, SOC and soil texture in `%`, depth in `cm`, and pH in standard pH units. No unit mismatches were detected.
6. **Sample Size Limitation:**
   - With `448` unique samples (`434` complete for Arsenic), the sample size is modest; rigorous cross-validation and regularization will be essential to avoid overfitting.

---

## 10. Task Suitability Assessment

- **Primary Task — Continuous Regression (Single-Target per Metal & Multi-Output Regression):**
  - All 7 target variables are continuous concentrations (`mg/kg`), making regression the most scientifically appropriate and information-preserving formulation.
  - Because each metal displays distinct regional and geochemical signatures, comparing **single-target regression** (independent models per metal, enabling metal-specific algorithm selection and tuning) against **multi-output regression** (leveraging inter-metal covariance, while handling the 14 missing `arsenic_mg_kg` values) is a strong research design.
- **Secondary / Optional Task — Classification (Only If Domain-Justified):**
  - No pre-existing contamination class labels exist in `DataSet.csv`.
  - Classification (e.g., regulatory exceedance or risk-tier categorization based on WHO/FAO/Indian soil standards) could be explored only as a downstream or secondary task derived from continuous predictions or established external guidelines—never as a substitute for continuous regression.

---

## 11. Spatial Structure & Need for Spatial Validation

**Yes — strong spatial structure is present, and spatial validation should be explicitly evaluated alongside standard validation.**

### Spatial Extent & Clustering

| `region_cluster` | n | Lat Min | Lat Mean | Lat Max | Lon Min | Lon Mean | Lon Max |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Cauvery_Delta` | 112 | 10.2108 | 10.7890 | 11.6415 | 78.2237 | 79.0550 | 79.8060 |
| `Chennai_Ennore` | 67 | 12.3867 | 13.0941 | 13.5000 | 79.2770 | 80.1000 | 80.3000 |
| `Coimbatore_Tiruppur` | 115 | 10.2960 | 11.1134 | 11.7481 | 76.5081 | 77.1937 | 78.0287 |
| `Ranipet_Vellore` | 90 | 12.3220 | 12.8991 | 13.4680 | 78.6580 | 79.3994 | 80.3000 |
| `Salem_Dharmapuri` | 67 | 11.0148 | 11.6679 | 12.2520 | 77.3704 | 78.1434 | 78.8541 |

- **Nearest-neighbor Haversine distance:** Median = `5.250 km`, Mean = `6.371 km`, Q1 = `3.071 km`, Q3 = `8.073 km`, 5th percentile = `0.799 km`, 95th percentile = `16.590 km`, Max = `36.125 km`.

### Regional Heavy Metal Shifts (Mean / Median in `mg/kg`)

| `region_cluster` | Pb (Mean / Med) | Cd (Mean / Med) | Cr (Mean / Med) | Ni (Mean / Med) | Zn (Mean / Med) | Cu (Mean / Med) | As (Mean / Med) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Cauvery_Delta` | 22.90 / 20.94 | 0.72 / 0.60 | 49.67 / 45.77 | 33.38 / 30.02 | 84.30 / 72.64 | 45.30 / 43.42 | 4.52 / 3.93 |
| `Chennai_Ennore` | **76.98 / 76.34** | 0.88 / 0.78 | 49.46 / 39.21 | 66.99 / 64.88 | 60.97 / 52.89 | 35.09 / 32.83 | 5.15 / 4.55 |
| `Coimbatore_Tiruppur` | 22.89 / 21.13 | 0.42 / 0.38 | 147.87 / 131.93 | 31.86 / 28.41 | **136.54 / 130.68** | **71.69 / 69.16** | 5.69 / 4.80 |
| `Ranipet_Vellore` | 47.77 / 42.60 | **1.13 / 0.90** | **210.77 / 177.55** | 31.95 / 28.42 | 62.03 / 57.40 | 34.50 / 33.30 | 4.64 / 3.94 |
| `Salem_Dharmapuri` | 29.92 / 28.90 | 0.40 / 0.30 | 102.37 / 90.85 | **94.49 / 89.79** | 61.24 / 56.74 | 34.29 / 30.30 | 5.30 / 4.70 |

### Validation Implications
- **Random / Stratified Splitting** evaluates *within-region interpolation* (predicting at new locations inside the 5 sampled regions). Because points are spatially clustered (median 5.25 km spacing) and strongly differentiated by region, random splits can appear optimistic if spatial autocorrelation is exploited.
- **Spatial Validation (Spatial Block CV and/or Leave-One-Region-Out CV)** evaluates *spatial extrapolation* to unvisited locations or unseen regions. Comparing standard stratified CV against spatial CV will clarify how much predictive power comes from soil physicochemical properties versus geographic location.

---

## 12. Executive Summary of Stage 1 Findings

1. **Structure:** `DataSet.csv` contains **451 rows × 22 columns** (`448` unique samples + `3` exact duplicates), spanning 5 Tamil Nadu regions (`0–15 cm` topsoil, 2021–2024, uniform `ICP-MS / AAS (EPA 3050B)`, 100% `PASSED` QC).
2. **Targets & Features:** 7 continuous heavy metal targets (`Pb`, `Cd`, `Cr`, `Ni`, `Zn`, `Cu`, `As` in `mg/kg`), 6 continuous soil physicochemical properties (including an exact 100% clay/silt/sand composition), `land_use`, spatial/temporal fields, 1 ID column, and 3 constant metadata columns.
3. **Critical Quality Flags:** 3 exact duplicate rows at the end of the file (`TN_SOIL_0006`–`0008`), low missingness in `arsenic_mg_kg` (`3.10%`) and `soil_ec_dSm` (`1.33%`), boundary clipping/pile-up artifacts (`longitude = 80.3`, `latitude = 13.5`, `soc_pct = 0.15`, `silt_pct` in `[3.94, 5.0)`), exact texture collinearity, and strong right-skewness with domain-consistent regional contamination hotspots.
4. **Modeling Direction:** Well-suited for continuous regression (comparing per-metal single-target and multi-output approaches), with explicit evaluation of both within-region stratified validation and spatial validation.
