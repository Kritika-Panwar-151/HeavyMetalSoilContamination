# Stage 5: Train/Test Data Splitting Report

**Project:** Machine Learning for Heavy Metal Soil Contamination Prediction  
**Stage:** 5 — Reproducible 70:30 Development / Final Test Splitting  
**Input Dataset (Verified Unmodified):** `data/processed/cleaned_soil_dataset.csv` (`448 rows × 19 columns`)  
**Raw Dataset (Verified Unmodified):** `DataSet.csv` (`451 rows × 22 columns`)  
**Reproducible Splitting Script & Loader:** `src/stage5_split_data.py`  
**Split Manifest:** `data/splits/split_manifest.json`

> **Strict Leakage-Prevention Policy:** No imputers, scalers, encoders, feature selectors, target transformers, or models were fitted during Stage 5. The 30% `test_holdout` partition (`135` samples) is strictly locked for final unseen evaluation in Stage 14 and must never be used for feature selection, hyperparameter tuning, model comparison, or ensemble selection.

---

## 1. Split Strategy & Spatial Leakage Assessment

### Chosen Master Split Method
- **Function:** `sklearn.model_selection.train_test_split`
- **Split Ratio:** `70%` Development/Training (`test_size=0.30`) / `30%` Final Unseen Test
- **Random Seed:** `random_state=42`, `shuffle=True`
- **Stratification Variable:** `region_cluster` (5 Tamil Nadu regional clusters)

### Why Stratified 70:30 Splitting + Inner LORO Spatial CV Is Methodologically Optimal Here
1. **Why stratify by `region_cluster` (for a regression task):**
   - Although the targets are continuous regressions (not classification), Stage 2 established that `region_cluster` drives `31.5%–58.6%` of rank variance ($\eta^2_H$) across 6 of the 7 heavy metals, with unequal regional sample sizes (`67` to `112` samples per region).
   - An unstratified random split risks distorting the regional composition of the 30% test set (e.g., over- or under-representing `Ranipet_Vellore` Cr hotspots or `Chennai_Ennore` Pb hotspots). Stratifying by `region_cluster` guarantees balanced ~70:30 representation of every Tamil Nadu region in both partitions.
2. **Spatial leakage assessment (within-region vs. between-region):**
   - **Within-region spatial autocorrelation is zero:** Stage 2 proved that within each of the 5 regions, nearest-neighbor Moran's *I* (`k = 5`) collapses to `-0.039` to `+0.004` (non-significant across all 7 metals). Therefore, nearby samples *within the same region* are not spatially autocorrelated in target concentration, and a within-region stratified random split does **not** suffer from local spatial interpolation leakage.
   - **Repeated-coordinate edge case (`(13.5, 80.3)`):** As documented in Stage 3, 3 distinct `Chennai_Ennore` samples (`TN_SOIL_0390`, `TN_SOIL_0439`, `TN_SOIL_0447`) share exact corner coordinates `(13.5, 80.3)` solely due to coastal bounding-box clamping—they are distinct physical samples with very different soil and heavy metal measurements (`lead_mg_kg` = `31.38`, `101.14`, `109.50`). Under `random_state=42`, `TN_SOIL_0439` and `TN_SOIL_0447` fall in `train_dev` and `TN_SOIL_0390` falls in `test_holdout`; given zero within-region Moran's *I* and contrasting target values, this does not leak target information.
   - **Why NOT hold out 1–2 entire regions as the sole 30% test set:** Holding out entire regions in the 30% test set would make it impossible to evaluate within-study-area models (`F_full`, `F_soil_region`) on unseen test data because test `region_cluster` levels would never appear during training.
   - **Complementary Out-of-Region Spatial Validation (Strictly Inside the 70% Dev Set):** To rigorously evaluate spatial extrapolation to *unseen* regions without touching the 30% test set, all development experiments will support two deterministic inner CV protocols on the `313` `train_dev` samples:
     1. **Primary CV:** `5-fold StratifiedKFold` by `region_cluster` (`shuffle=True, random_state=42`) — evaluates within-region generalization across all feature tiers.
     2. **Spatial Extrapolation CV:** `5-fold LeaveOneGroupOut` (LORO) grouped by `region_cluster` — evaluates out-of-region transferability (especially for `F_soil_only`).

---

## 2. Feature & Target Separation

- **Separated Primary Input Features (`X`, 10 columns — `F_full_primary`):**  
  `soil_ph`, `soil_ec_dSm`, `soc_pct`, `clay_pct`, `silt_pct`, `sand_pct`, `latitude`, `longitude`, `land_use`, `region_cluster`
- **Separated Heavy Metal Targets (`y`, 7 columns, `mg/kg`):**  
  `lead_mg_kg`, `cadmium_mg_kg`, `chromium_mg_kg`, `nickel_mg_kg`, `zinc_mg_kg`, `copper_mg_kg`, `arsenic_mg_kg`
- **Excluded from `X`:** `sample_id` (retained only in `train_dev.csv` / `test_holdout.csv` and `split_manifest.json` for traceability), `sampling_year`, and cross-metal targets.

---

## 3. Split Counts, Proportions & Structural Balance

### Overall Split Summary

| Partition | Samples | Proportion | `X` Shape (`F_full`) | `y` Shape (7 Metals) |
|---|---:|---:|---|---|
| **Development / Training (`train_dev`)** | **313** | **69.87%** | `(313, 10)` | `(313, 7)` |
| **Final Unseen Test (`test_holdout`)** | **135** | **30.13%** | `(135, 10)` | `(135, 7)` |
| **Total (`cleaned_soil_dataset.csv`)** | **448** | **100.00%** | `(448, 10)` | `(448, 7)` |

### Regional Stratification Verification (`region_cluster`)

| `region_cluster` | Total | `train_dev` | `train_dev` % | `test_holdout` | `test_holdout` % |
|---|---:|---:|---:|---:|---:|
| `Cauvery_Delta` | 112 | 78 | 69.64% | 34 | 30.36% |
| `Chennai_Ennore` | 67 | 47 | 70.15% | 20 | 29.85% |
| `Coimbatore_Tiruppur` | 112 | 78 | 69.64% | 34 | 30.36% |
| `Ranipet_Vellore` | 90 | 63 | 70.00% | 27 | 30.00% |
| `Salem_Dharmapuri` | 67 | 47 | 70.15% | 20 | 29.85% |

### Land-Use Balance Check (`land_use`)

| `land_use` | Total | `train_dev` | `train_dev` % | `test_holdout` | `test_holdout` % |
|---|---:|---:|---:|---:|---:|
| `Agricultural` | 219 | 156 | 71.23% | 63 | 28.77% |
| `Industrial-Adjacent` | 88 | 61 | 69.32% | 27 | 30.68% |
| `Urban/Peri-Urban` | 82 | 57 | 69.51% | 25 | 30.49% |
| `Vegetation/Fallow` | 59 | 39 | 66.10% | 20 | 33.90% |

### Feature Missingness & Per-Metal Target Availability

| Variable | Total Valid (Missing) | `train_dev` Valid (Missing) | `test_holdout` Valid (Missing) | Valid Split Ratio |
|---|---:|---:|---:|---|
| `soil_ec_dSm` (feature) | 442 (6) | 309 (4) | 133 (2) | 69.91% / 30.09% |
| `Pb`, `Cd`, `Cr`, `Ni`, `Zn`, `Cu` (targets) | 448 (0) | **313** (0) | **135** (0) | 69.87% / 30.13% |
| `arsenic_mg_kg` (target) | 434 (14) | **305** (8) | **129** (6) | 70.28% / 29.72% |

---

## 4. Integrity Verification & Saved Reproducible Artifacts

### Automated Verification Checks Passed
- **Zero sample overlap:** `len(train_dev_ids ∩ test_holdout_ids) == 0`.
- **Complete disjoint union:** `train_dev_ids ∪ test_holdout_ids == all 448 cleaned sample_ids`.
- **Exact reproducibility verified:** Re-executing `train_test_split(..., test_size=0.30, random_state=42, stratify=region_cluster)` reproduces the exact index arrays identically.
- **Upstream datasets untouched:** SHA-256 checksums of both `DataSet.csv` and `data/processed/cleaned_soil_dataset.csv` verified unchanged.
- **Shared access guardrail:** All downstream stages (Stages 6–15) will load data exclusively via `src.stage5_split_data.load_master_split()`, which defaults to `include_test=False` so the 30% test holdout cannot be accidentally accessed during model development.

### Saved Split Artifacts (`data/splits/`)

| File | Shape | Purpose |
|---|---|---|
| `data/splits/train_dev.csv` | `313 × 19` | Master 70% development split (retains `sample_id` and all ablation columns) |
| `data/splits/test_holdout.csv` | `135 × 19` | Master 30% final unseen test split (locked until Stage 14) |
| `data/splits/X_train_dev.csv` | `313 × 10` | Separated primary input features (`F_full_primary`) for development |
| `data/splits/y_train_dev.csv` | `313 × 7` | Separated heavy metal targets for development |
| `data/splits/X_test_holdout.csv` | `135 × 10` | Separated primary input features (`F_full_primary`) for final testing |
| `data/splits/y_test_holdout.csv` | `135 × 7` | Separated heavy metal targets for final testing |
| `data/splits/split_manifest.json` | JSON | Complete split parameters, SHA-256 hashes, balance stats, CV protocols, and full sorted `sample_id` lists |
