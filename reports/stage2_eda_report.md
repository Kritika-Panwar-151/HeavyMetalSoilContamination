# Stage 2: Exploratory Data Analysis (EDA) Report

**Project:** Machine Learning for Heavy Metal Soil Contamination Prediction  
**Stage:** 2 — Exploratory Data Analysis (Strictly Read-Only)  
**Source Dataset:** `DataSet.csv` (451 rows × 22 columns; unmodified)  
**Reproducible EDA Script:** `src/stage2_eda.py`  
**Computed Statistics Artifact:** `reports/stage2_eda_stats.json`  
**Figures Directory:** `reports/figures/stage2_eda/`

> **Methodological Note:** All analyses and visualizations in this report were computed directly on the unmodified raw dataset. No rows or outliers were removed, no missing values were imputed, no transformations were applied to the data, and no train/test split or model training was performed. All reported relationships represent statistical associations and do not imply causation.

---

## 1. Distributions of Soil Physicochemical Features

**Figure:** `reports/figures/stage2_eda/01_soil_feature_histograms.png`  
![Soil Feature Histograms](figures/stage2_eda/01_soil_feature_histograms.png)

### Key Observations
| Feature | Unit | n | Mean | Median | Std | Skewness | Kurtosis | Shapiro-Wilk *W* (*p*) | Distribution Shape |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `soil_ph` | unitless | 451 | 7.15 | 7.18 | 0.81 | -0.04 | -0.06 | 0.997 (*p* = 0.48) | Approximately normal, neutral-to-mildly alkaline; minor boundary hits at 4.80 and 9.20 |
| `soil_ec_dSm` | dS/m | 445 | 0.70 | 0.61 | 0.47 | **+2.75** | **+14.57** | 0.804 (*p* < 10⁻²²) | Strongly right-skewed; heavy upper tail up to 4.50 dS/m (saline spots); 6 missing values |
| `soc_pct` | % | 451 | 0.70 | 0.58 | 0.48 | **+1.32** | +1.93 | 0.891 (*p* < 10⁻¹⁶) | Right-skewed with a prominent spike at the lower boundary `0.15%` (35 samples = 7.8%) |
| `clay_pct` | % | 451 | 27.42 | 27.86 | 9.36 | -0.01 | -0.42 | 0.995 (*p* = 0.18) | Approximately normal (5.0%–54.9%) |
| `silt_pct` | % | 451 | 20.53 | 19.55 | 13.29 | +0.46 | -0.81 | 0.931 (*p* < 10⁻¹²) | **Bimodal/clamped:** sharp spike of 91 samples (20.2%) in `[3.94, 5.0)%`, then broad plateau from 6% to 50% |
| `sand_pct` | % | 451 | 52.05 | 52.41 | 10.81 | -0.22 | -0.36 | 0.993 (*p* = 0.035) | Mildly left-skewed unimodal (19.8%–79.2%) |

**Plot Explanation:** `soil_ph`, `clay_pct`, and `sand_pct` behave like smooth unimodal distributions where mean and median nearly coincide. In contrast, `soil_ec_dSm` and `soc_pct` exhibit substantial positive skewness (mean > median), and both `soc_pct` and `silt_pct` show sharp spikes at their lower bounds that are not typical of smooth continuous field measurements.

---

## 2. Distributions & Skewness of Heavy Metal Targets

**Figure:** `reports/figures/stage2_eda/02_heavy_metal_target_histograms.png`  
![Heavy Metal Target Histograms](figures/stage2_eda/02_heavy_metal_target_histograms.png)

### Skewness, Normality & Log-Scale Diagnostic (Read-Only)
| Target Metal | n | Mean (mg/kg) | Median (mg/kg) | 95th Pct | Max (mg/kg) | Raw Skewness | Raw Kurtosis | Shapiro-Wilk *p* | Diagnostic `log1p` Skewness* |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `lead_mg_kg` (Pb) | 451 | 36.94 | 29.56 | 93.75 | 171.57 | **+1.79** | +3.62 | 7.8 × 10⁻²² | +0.28 |
| `cadmium_mg_kg` (Cd) | 451 | 0.70 | 0.57 | 1.70 | 4.43 | **+2.43** | +9.08 | 1.2 × 10⁻²³ | +1.16 |
| `chromium_mg_kg` (Cr) | 451 | 114.66 | 85.48 | 300.41 | 896.82 | **+2.31** | **+10.82** | 1.2 × 10⁻²² | **+0.005** |
| `nickel_mg_kg` (Ni) | 451 | 46.78 | 35.79 | 114.18 | 255.27 | **+2.08** | +6.10 | 6.7 × 10⁻²³ | +0.43 |
| `zinc_mg_kg` (Zn) | 451 | 86.28 | 69.70 | 194.57 | 492.45 | **+2.15** | +8.21 | 1.6 × 10⁻²¹ | +0.19 |
| `copper_mg_kg` (Cu) | 451 | 46.72 | 41.63 | 92.02 | 159.73 | **+1.39** | +2.55 | 1.4 × 10⁻¹⁶ | **+0.03** |
| `arsenic_mg_kg` (As) | 437 | 5.06 | 4.36 | 10.86 | 16.53 | **+1.58** | +2.90 | 7.6 × 10⁻¹⁹ | +0.41 |

*\*Diagnostic `log1p` skewness was computed solely in memory to assess log-normality; the dataset itself was not transformed.*

**Plot Explanation:** Every heavy metal target follows a strongly right-skewed, heavy-tailed distribution (all Shapiro-Wilk *p* < 10⁻¹⁵; skewness +1.39 to +2.43), characteristic of geochemical trace-element concentrations (often approximately log-normal). Mean concentrations consistently exceed medians by 12%–34%. Notice how diagnostically applying `log1p` reduces skewness near zero for Cr (+0.005), Cu (+0.03), Zn (+0.19), and Pb (+0.28), indicating that log-target modeling (`TransformedTargetRegressor` inside leakage-safe pipelines) is a strong candidate to evaluate during modeling stages.

---

## 3. Outlier & Extreme-Value Investigation (Boxplots)

**Figure:** `reports/figures/stage2_eda/03_numerical_boxplots.png`  
![Numerical Boxplots](figures/stage2_eda/03_numerical_boxplots.png)

### Assessment of Extreme Values (1.5×IQR and 3×IQR Diagnostics)

| Variable | 1.5×IQR Outliers (Low / High) | Extreme > Q3 + 3×IQR | Highest Sample(s) & Context | Likely Interpretation |
|---|---:|---:|---|---|
| `soil_ec_dSm` | 0 / 16 | 4 | Max `4.50 dS/m` (next: `3.49`, `3.23`, `2.58`) | Plausible localized soil salinity (EC > 4 dS/m is the standard threshold for saline soils); verify `4.50` as possible upper cap. |
| `soc_pct` | 0 / 19 | 2 | Max `2.80%` | Plausible organic-rich soil; however, lower bound `0.15%` (35 rows) is clearly floor-clamped. |
| `lead_mg_kg` | 0 / 35 | 7 | `TN_SOIL_0415` (`171.57`), `TN_SOIL_0419` (`148.59`), all 7 in `Chennai_Ennore` | **Legitimate regional contamination tail** — Chennai–Ennore is a major urban/industrial/port corridor where elevated Pb (>100 mg/kg) is well-documented. |
| `cadmium_mg_kg` | 0 / 22 | 6 | `TN_SOIL_0154` (`4.43`), `TN_SOIL_0158` (`3.70`), `TN_SOIL_0420` (`3.10`); all 6 in `Ranipet_Vellore` or `Chennai_Ennore` | **Legitimate hotspot tail** — localized industrial/tannery/urban Cd enrichment; notably `TN_SOIL_0142` is simultaneously extreme in both Cd (`2.62`) and Cr (`896.82`). |
| `chromium_mg_kg` | 0 / 17 | 1 | `TN_SOIL_0142` (`896.82 mg/kg`, `Ranipet_Vellore`, Urban/Peri-Urban); next highest `442.40` | **High-leverage hotspot (preserve, inspect sensitivity)** — Ranipet is historically one of India's most severe chromate/tannery Cr contamination sites, so ~900 mg/kg is environmentally realistic, though as a single point >2× the next highest value it will heavily influence squared-error (RMSE) models. |
| `nickel_mg_kg` | 0 / 26 | 6 | `TN_SOIL_0330` (`255.27`), `TN_SOIL_0357` (`187.63`), 5 of 6 in `Salem_Dharmapuri` | **Legitimate geogenic/industrial tail** — Salem–Dharmapuri hosts ultramafic/magnesite formations naturally enriched in Ni. |
| `zinc_mg_kg` | 0 / 23 | 3 | `TN_SOIL_0100` (`492.45`), `TN_SOIL_0023` (`350.95`), `TN_SOIL_0015` (`285.38`); all 3 in `Coimbatore_Tiruppur` | **Legitimate industrial hotspot tail** — consistent with Coimbatore–Tiruppur foundry, electroplating, and textile-dyeing activities. |
| `copper_mg_kg` | 0 / 19 | 3 | `TN_SOIL_0016` (`159.73`), `TN_SOIL_0053` (`146.75`), `TN_SOIL_0064` (`146.73`); all 3 in `Coimbatore_Tiruppur` | **Legitimate regional tail** — continuous extension of Coimbatore–Tiruppur's elevated Cu distribution. |
| `arsenic_mg_kg` | 0 / 26 | 5 | `TN_SOIL_0090` (`16.53`), `TN_SOIL_0076` (`16.35`), `TN_SOIL_0424` (`16.19`) | **Plausible natural/anthropogenic tail** — 15–17 mg/kg falls well within realistic soil As ranges globally. |

**Plot Explanation:** Boxplots confirm that every metal's "outliers" under the symmetric 1.5×IQR rule occur exclusively in the upper tail and reflect right-skewed regional contamination hotspots rather than impossible measurements or negative/corrupted entries. **Outliers should NOT be deleted**; instead, log-target modeling, tree/boosting methods, and robust loss/evaluation metrics (MAE alongside RMSE) should be considered.

---

## 4. Correlation Analysis Across Numerical Variables

**Figure:** `reports/figures/stage2_eda/04_correlation_heatmaps.png`  
![Correlation Heatmaps](figures/stage2_eda/04_correlation_heatmaps.png)

### Key Observations
1. **Exact Compositional Collinearity in Soil Texture:**
   - `silt_pct` vs `sand_pct`: *r* = **-0.72** (*ρ* = -0.70)
   - `clay_pct` vs `silt_pct`: *r* = **-0.59** (*ρ* = -0.60)
   - Because `clay_pct + silt_pct + sand_pct = 100.000%` on every row, these correlations are mathematically induced by compositional closure.
2. **Geographic Coordinates Dominate Global Correlations with Heavy Metals:**
   - `latitude` and `longitude` are themselves correlated (*r* = +0.58) due to Tamil Nadu's SW-to-NE geographic geometry across the 5 sampled clusters.
   - Strongest coordinate–metal associations: `latitude–Pb` (*r* = **+0.65**, *ρ* = +0.62), `longitude–Pb` (*r* = **+0.53**, *ρ* = +0.52), `longitude–Cd` (*ρ* = **+0.48**), `longitude–Cu` (*r* = **-0.48**, *ρ* = -0.45), `longitude–Zn` (*r* = **-0.44**, *ρ* = -0.42), `latitude–Zn` (*ρ* = -0.38), `latitude–Cu` (*ρ* = -0.36), `latitude–Ni` (*ρ* = +0.29), `longitude–Cr` (*ρ* = -0.28).
3. **Weak Global Correlations Between Soil Physicochemical Properties and Heavy Metals:**
   - Globally, all pairwise correlations between `soil_ph`, `soil_ec_dSm`, `soc_pct`, `clay_pct`, `silt_pct`, `sand_pct` and the 7 metals fall within `|r| ≤ 0.20` and `|ρ| ≤ 0.17`.
   - `sampling_year` exhibits near-zero correlation (`|ρ| ≤ 0.09`) with every soil property and every heavy metal.
   - `arsenic_mg_kg` shows near-zero correlation (`|ρ| ≤ 0.12`) with every numerical variable in the dataset, including coordinates.

---

## 5. Relationships Among Heavy Metals (Global vs. Within-Region)

**Figure:** `reports/figures/stage2_eda/05_metal_metal_relationships.png`  
![Inter-Metal Relationships](figures/stage2_eda/05_metal_metal_relationships.png)

### Critical Finding: Ecological Confounding by Region
- **Global inter-metal correlations appear moderate:** `Zn–Cu` (*r* = +0.37, *ρ* = +0.34), `Pb–Zn` (*ρ* = -0.33), `Pb–Cu` (*ρ* = -0.31), `Pb–Cd` (*ρ* = +0.24), `Cr–Ni` (*ρ* = -0.21), `Cd–Zn` (*ρ* = -0.21).
- **Within-region inter-metal correlations collapse to near zero:** When averaged within each of the 5 `region_cluster` groups, **every single metal pair drops to `|ρ| ≤ 0.11`** — specifically:
  - `Zn–Cu`: global *ρ* = **+0.34** → within-region mean *ρ* = **-0.02**
  - `Pb–Zn`: global *ρ* = **-0.33** → within-region mean *ρ* = **-0.04**
  - `Pb–Cu`: global *ρ* = **-0.31** → within-region mean *ρ* = **-0.01**
  - `Pb–Cd`: global *ρ* = **+0.24** → within-region mean *ρ* = **-0.05**
  - `Cr–Ni`: global *ρ* = **-0.21** → within-region mean *ρ* = **+0.004**

**Plot Explanation:** The scatter plots in the bottom row make the mechanism unmistakable: the global positive correlation between Zn and Cu occurs because `Coimbatore_Tiruppur` (green) sits simultaneously high on both axes, whereas `Chennai_Ennore` (red) sits high on Pb and low on Zn/Cu (producing the apparent negative global `Pb–Zn` and `Pb–Cu` correlations). Within each regional cloud, the points are scattered nearly independently. This is a textbook illustration of why global correlation does not imply a direct physical/chemical co-variation mechanism—and it strongly suggests that once regional identity is controlled for, multi-output models have limited residual cross-target covariance to exploit.

---

## 6. Relationships Between Soil/Environmental Features and Heavy Metals

**Figures:**  
- `reports/figures/stage2_eda/06a_soil_metal_correlation_comparison.png`  
- `reports/figures/stage2_eda/06b_soil_vs_metals_scatter.png`

![Soil vs Metal Correlation Comparison](figures/stage2_eda/06a_soil_metal_correlation_comparison.png)
![Soil vs Metal Scatter Plots](figures/stage2_eda/06b_soil_vs_metals_scatter.png)

### Key Observations (Global vs. Within-Region Suppression Effect)
1. **Soil Organic Carbon (`soc_pct`) Shows Consistent Positive Within-Region Associations:**
   - Conditioning on `region_cluster` *strengthens* the monotonic association of `soc_pct` with multiple divalent/transition metals (regional variance previously masked this signal):
     - `soc_pct` vs `Ni`: global *ρ* = +0.15 → within-region mean *ρ* = **+0.26** (positive in all 5 regions: +0.15 to +0.46)
     - `soc_pct` vs `Cu`: global *ρ* = +0.17 → within-region mean *ρ* = **+0.21** (positive in all 5 regions: +0.06 to +0.40)
     - `soc_pct` vs `Zn`: global *ρ* = +0.11 → within-region mean *ρ* = **+0.12** (positive in all 5 regions: +0.03 to +0.21)
     - `soc_pct` vs `Cr`: global *ρ* = +0.06 → within-region mean *ρ* = **+0.11** (positive in all 5 regions: +0.05 to +0.18)
   - This is geochemically plausible (organic matter provides ligands that complex/retain metal ions in topsoil), though association alone does not establish causation.
2. **Modest Texture Associations:**
   - `clay_pct` shows weak positive association with `Cu` (global *ρ* = +0.16, within-region *ρ* = +0.10) and `Ni` (within-region *ρ* = +0.11).
   - `silt_pct` shows weak negative association with `Cu` (global *ρ* = -0.16, within-region *ρ* = -0.11) and `Cr` (within-region *ρ* = -0.11, negative in all 5 regions).
3. **Minimal Monotonic Signal from `soil_ph`, `soil_ec_dSm`, and `sand_pct`:**
   - Across all 7 metals, both global and within-region Spearman correlations for `soil_ph`, `soil_ec_dSm`, and `sand_pct` remain very small (`|ρ| ≤ 0.10`). Nonlinear or interaction effects (e.g., pH × SOC) cannot be ruled out by rank correlations alone and should be checked with tree-based models in later stages.
4. **Soil Properties Are Nearly Identical Across Regions:**
   - Kruskal-Wallis tests of the 6 soil features across `region_cluster` show *p* > 0.05 for `soil_ph` (*p* = 0.31), `soil_ec_dSm` (*p* = 0.77), `soc_pct` (*p* = 0.47), `silt_pct` (*p* = 0.066), and `sand_pct` (*p* = 0.097), with only a tiny effect on `clay_pct` (*p* = 0.026, $\eta^2_H = 0.016$). Thus, soil properties do **not** act as proxies for region.

---

## 7. Categorical & Temporal Relationships (`region_cluster`, `land_use`, `sampling_year`)

**Figures:**  
- `reports/figures/stage2_eda/07a_metals_by_region.png`  
- `reports/figures/stage2_eda/07b_metals_by_land_use.png`  
- `reports/figures/stage2_eda/07c_metals_by_sampling_year.png`

![Metals by Region](figures/stage2_eda/07a_metals_by_region.png)
![Metals by Land Use](figures/stage2_eda/07b_metals_by_land_use.png)
![Metals by Sampling Year](figures/stage2_eda/07c_metals_by_sampling_year.png)

### Non-Parametric Group Comparison Summary (Kruskal-Wallis *H*, *p*-value, Effect Size $\eta^2_H$)

| Target Metal | `region_cluster` (*H*, *p*, $\eta^2_H$) | `land_use` (*H*, *p*, $\eta^2_H$) | `sampling_year` (*H*, *p*, $\eta^2_H$) |
|---|---|---|---|
| `chromium_mg_kg` (Cr) | **265.47**, *p* = 3.0×10⁻⁵⁶, **$\eta^2_H$ = 0.586** | 3.13, *p* = 0.372, $\eta^2_H$ = 0.000 | 3.42, *p* = 0.331, $\eta^2_H$ = 0.001 |
| `lead_mg_kg` (Pb) | **223.46**, *p* = 3.4×10⁻⁴⁷, **$\eta^2_H$ = 0.492** | 1.84, *p* = 0.606, $\eta^2_H$ = 0.000 | 1.50, *p* = 0.683, $\eta^2_H$ = 0.000 |
| `nickel_mg_kg` (Ni) | **213.09**, *p* = 5.7×10⁻⁴⁵, **$\eta^2_H$ = 0.469** | 2.03, *p* = 0.567, $\eta^2_H$ = 0.000 | 3.52, *p* = 0.318, $\eta^2_H$ = 0.001 |
| `copper_mg_kg` (Cu) | **168.63**, *p* = 2.1×10⁻³⁵, **$\eta^2_H$ = 0.369** | 1.76, *p* = 0.624, $\eta^2_H$ = 0.000 | 0.99, *p* = 0.804, $\eta^2_H$ = 0.000 |
| `cadmium_mg_kg` (Cd) | **155.55**, *p* = 1.3×10⁻³², **$\eta^2_H$ = 0.340** | 7.31, *p* = 0.063, $\eta^2_H$ = 0.010 | 1.06, *p* = 0.786, $\eta^2_H$ = 0.000 |
| `zinc_mg_kg` (Zn) | **144.51**, *p* = 3.1×10⁻³⁰, **$\eta^2_H$ = 0.315** | 0.46, *p* = 0.927, $\eta^2_H$ = 0.000 | 1.99, *p* = 0.574, $\eta^2_H$ = 0.000 |
| `arsenic_mg_kg` (As) | 15.27, *p* = 0.0042, **$\eta^2_H$ = 0.026** | 2.23, *p* = 0.527, $\eta^2_H$ = 0.000 | 2.78, *p* = 0.426, $\eta^2_H$ = 0.000 |

**Plot Explanations:**
- **Figure 7a (`region_cluster`):** Regional cluster is by far the single strongest explanatory variable in the dataset for 6 of the 7 metals ($\eta^2_H = 0.315$ to $0.586$). Each region exhibits a distinct contamination signature: `Ranipet_Vellore` peaks in Cr and Cd; `Chennai_Ennore` peaks in Pb (and is second-highest in Ni and Cd); `Salem_Dharmapuri` peaks sharply in Ni; `Coimbatore_Tiruppur` peaks in Zn and Cu (and is second-highest in Cr); `Cauvery_Delta` shows lower-to-moderate baseline concentrations. `As` is the clear exception ($\eta^2_H = 0.026$).
- **Figure 7b (`land_use`):** Surprisingly, **no heavy metal differs significantly across `land_use` categories** (all *p* ≥ 0.063, $\eta^2_H \le 0.010$). `Industrial-Adjacent` soils do not show systematically higher medians than `Agricultural` or `Vegetation/Fallow` soils, and `region_cluster` × `land_use` are statistically independent ($\chi^2 = 13.48$, *p* = 0.335). Even when tested within each region separately (35 region×metal Kruskal-Wallis tests), only 3 cells reach unadjusted *p* < 0.05 (`Cr` in `Coimbatore_Tiruppur` *p* = 0.0085; `Cd` in `Chennai_Ennore` *p* = 0.026; `As` in `Coimbatore_Tiruppur` *p* = 0.041), near the ~1.8 false positives expected by chance.
- **Figure 7c (`sampling_year`):** All 7 heavy metals are completely stationary across 2021–2024 (all *p* ≥ 0.318, $\eta^2_H \le 0.0012$), showing neither a temporal drift nor an inter-annual laboratory/campaign shift.

---

## 8. Target Imbalance Assessment

- **Targets Are Continuous, Not Categorical:** All 7 candidate target variables (`Pb`, `Cd`, `Cr`, `Ni`, `Zn`, `Cu`, `As`) are continuous numerical concentrations (`mg/kg`). Therefore, classical categorical class imbalance does not directly apply.
- **Continuous Tail Imbalance (Rare High-Contamination Regime):** Because all 7 targets are heavily right-skewed, the vast majority of observations occupy low-to-moderate concentrations while severe contamination hotspots (above the 95th percentile or 3×IQR) represent only 1%–5% of rows. Under standard MSE/RMSE loss, models can either under-predict rare hotspots or over-react to a single extreme point (such as `Cr = 896.82 mg/kg`). If any secondary regulatory-threshold classification task is later explored, class imbalance will need to be quantified explicitly per threshold.
- **Covariate Distribution Balance:** Among categorical predictors, `land_use` is moderately imbalanced (`Agricultural` 49.0% vs. `Vegetation/Fallow` 13.1%), while `region_cluster` is fairly balanced (14.9%–25.5% per cluster).

---

## 9. Spatial Distribution, Geographic Clustering & Autocorrelation

**Figures:**  
- `reports/figures/stage2_eda/08_spatial_distribution_clusters.png`  
- `reports/figures/stage2_eda/09_spatial_metal_hotspots.png`

![Spatial Distribution and Clusters](figures/stage2_eda/08_spatial_distribution_clusters.png)
![Spatial Metal Hotspots](figures/stage2_eda/09_spatial_metal_hotspots.png)

### Spatial Autocorrelation Decomposition (Global vs. Within-Region Moran's *I*)

| Variable | Global Moran's *I* (*k* = 8 NN) | Global *z*-score | Global *p* (999 perm) | Mean Within-Region Moran's *I* (*k* = 5 NN) | Spatial Interpretation |
|---|---:|---:|---:|---:|---|
| `lead_mg_kg` (Pb) | **+0.504** | +23.27 | **0.001** | -0.016 | Strong regional clustering; spatially white-noise inside regions |
| `nickel_mg_kg` (Ni) | **+0.429** | +19.88 | **0.001** | -0.033 | Strong regional clustering; no positive local spatial gradient |
| `chromium_mg_kg` (Cr) | **+0.341** | +16.00 | **0.001** | -0.039 | Strong regional clustering; no positive local spatial gradient |
| `copper_mg_kg` (Cu) | **+0.297** | +13.42 | **0.001** | -0.022 | Strong regional clustering; no positive local spatial gradient |
| `cadmium_mg_kg` (Cd) | **+0.293** | +13.65 | **0.001** | +0.004 | Strong regional clustering; no positive local spatial gradient |
| `zinc_mg_kg` (Zn) | **+0.267** | +12.66 | **0.001** | -0.034 | Strong regional clustering; no positive local spatial gradient |
| `arsenic_mg_kg` (As) | +0.011 | +0.60 | 0.551 | -0.025 | No spatial autocorrelation globally or locally |
| All 6 soil features | -0.023 to +0.016 | -0.97 to +0.77 | ≥ 0.337 | — | Spatially unstructured across the study area |

**Plot Explanations:**
- **Figure 8:** Reveals 5 well-defined geographic clusters across Tamil Nadu (`Coimbatore_Tiruppur` in the west, `Salem_Dharmapuri` in the central-west, `Cauvery_Delta` in the south-central, `Ranipet_Vellore` in the north, and `Chennai_Ennore` on the northeast coast). The northeast zoom exposes substantial coordinate overlap between `Ranipet_Vellore` and `Chennai_Ennore` (~79.25°–80.30°E, 12.4°–13.5°N) and a sharp artificial wall of **28 samples clamped onto `longitude = 80.30°E`** plus **6 samples at `latitude = 13.50°N`** (including 3 distinct samples stacked at `(13.5, 80.3)`).
- **Figure 9:** Visually confirms every regional hotspot and reveals a **pivotal structural insight** backed by the Moran's *I* decomposition: global spatial autocorrelation is very high for 6 metals (`I = 0.27` to `0.50`, *p* = 0.001), yet **within-region Moran's *I* drops to ~0 (`-0.039` to `+0.004`) across all 7 metals**. In other words, spatial variation in this dataset is overwhelmingly a **macro-scale regional-cluster step effect**, not a smooth local spatial plume within clusters.

---

## 10. Data Quality & Boundary Clamping Diagnostics

**Figure:** `reports/figures/stage2_eda/10_data_quality_anomalies.png`  
![Data Quality Anomalies](figures/stage2_eda/10_data_quality_anomalies.png)

**Plot Explanation:** Four distinct structural artifacts are visible in the raw data:
1. **Sub-5% `silt_pct` pile-up (top-left):** 91 rows (20.2%) cluster tightly in `[3.94, 5.0)%`, while only 6 rows (1.3%) occur in `[5.0, 6.0)%`.
2. **`soc_pct` lower-bound pile-up (top-right):** 35 rows (7.8%) sit at exactly `0.15%`, creating an artificial spike at the left edge.
3. **Exact 100.000% texture closure (bottom-left):** Every sample lies exactly on the line `silt_pct = 100 - (clay_pct + sand_pct)` with zero rounding residual (`std = 0.0`).
4. **Eastern coordinate clamping (bottom-right):** 28 rows (6.2%) sit exactly on `longitude = 80.30°E` (and 6 rows on `latitude = 13.50°N`), creating a sharp spike at the eastern edge.

Collectively, these boundary clampings—together with the exact 3 appended duplicate rows (`TN_SOIL_0006`–`0008`), zero spatial autocorrelation of soil properties, and flat `land_use`/`sampling_year` distributions—indicate that the dataset was likely winsorized/post-processed or synthetically/semi-synthetically constructed around real Tamil Nadu regional geochemical baselines. Documenting these structural properties transparently is essential for scientific integrity.

---

## 11. Patterns Guiding Feature Engineering & Model Selection

1. **Per-Metal Modeling Strategy:** Each heavy metal responds to different drivers (e.g., Cr/Pb/Ni/Cu/Cd/Zn are strongly region-driven, with Ni/Cu/Zn/Cr additionally showing consistent positive within-region associations with `soc_pct`; `As` appears nearly unexplainable by available features). Training dedicated models per metal (while comparing against multi-output baselines) is strongly justified.
2. **Target Scale & Loss Sensitivity:** Because all 7 targets are strongly right-skewed (`skew = 1.39–2.43`) with high-leverage hotspots (e.g., `Cr = 896.82`), evaluating **log-transformed target regression (`log1p` / `expm1`)** inside CV pipelines—and reporting both RMSE and MAE/$R^2$ on the original `mg/kg` scale—is strongly motivated.
3. **Tree/Ensemble vs. Linear/Regularized Models:**
   - Linear models require handling exact texture collinearity (`clay + silt + sand = 100%`), one-hot encoding `region_cluster`/`land_use`, scaling skewed predictors (`soil_ec_dSm`, `soc_pct`), and potentially adding interaction terms (e.g., `region_cluster × soc_pct` or `region_cluster × land_use`).
   - Tree-based models (Random Forest, Gradient Boosting, Extra Trees) naturally capture non-monotonic coordinate splits, threshold effects (like `soc_pct = 0.15` or `silt_pct < 5%`), and region × soil interactions without being disrupted by exact collinearity.
4. **Feature Set Ablation Is Essential:** Because `region_cluster` and `(latitude, longitude)` carry vastly more variance than soil physicochemical features alone, models should be evaluated under **explicitly contrasted feature configurations** (e.g., *Soil-Only* vs. *Soil + Region* vs. *Soil + Coordinates + Region*) to quantify how much predictive accuracy comes from soil chemistry versus geographic location.
5. **Candidate Domain-Informed Features (To Test Rigorously in Stage 10, Not Assume):**
   - Compositional soil ratios (e.g., `clay / sand`, `clay / (clay + silt + sand)` or centered log-ratios for linear models) and `soc_pct × clay_pct` (cation-exchange / metal-retention proxy).
   - Coordinate features such as distance to regional centroids or cluster-boundary indicators (carefully checked for leakage and overfitting, given within-region Moran's *I* ≈ 0).
   - Binary boundary-indicator flags only if justified (e.g., `soc_at_floor` or `silt_below_5`), tested strictly via cross-validation.
6. **Expected Performance Ceiling Awareness:** Given modest sample size (*n* = 448 unique rows), near-zero within-region spatial autocorrelation, weak soil-property correlations, and flat `land_use`/`sampling_year` effects, realistic $R^2$ values will vary markedly across metals (moderate-to-strong within-region $R^2$ for Pb, Cr, Ni, Cu, Zn, Cd when spatial context is included; likely very low $R^2$ for As, and low $R^2$ for all metals under soil-only or unseen-region extrapolation).

---

## 12. Summary of Major Observations

1. **Strong Regional Geochemical Signal:** `region_cluster` accounts for 31.5%–58.6% of rank variance ($\eta^2_H$) across Cr, Pb, Ni, Cu, Cd, and Zn, aligning with known Tamil Nadu industrial and geogenic zones.
2. **Macro-Scale vs. Micro-Scale Spatial Structure:** Global spatial autocorrelation is high for 6 metals (Moran's *I* = 0.27–0.50, *p* = 0.001), but within-region Moran's *I* is ~0 across all 7 metals—spatial dependence is predominantly between clusters, not local gradients.
3. **Ecological Confounding in Inter-Metal Correlations:** Moderate global metal–metal correlations (e.g., `Zn–Cu` *ρ* = +0.34, `Pb–Zn` *ρ* = -0.33) vanish inside regions (`|ρ| ≤ 0.11`).
4. **Consistent Within-Region `soc_pct` Association:** Controlling for region reveals consistent positive associations between `soc_pct` and `Ni` (*ρ* = +0.26), `Cu` (*ρ* = +0.21), `Zn` (*ρ* = +0.12), and `Cr` (*ρ* = +0.11) across all 5 regions.
5. **Weak/Null Predictors:** `land_use` (*p* ≥ 0.063), `sampling_year` (*p* ≥ 0.318), and all 3 constant metadata columns show negligible univariate association with heavy metal concentrations.
6. **Arsenic Is Distinctly Hard to Predict:** `arsenic_mg_kg` shows near-zero spatial autocorrelation (*I* = 0.011, *p* = 0.551), tiny regional effect ($\eta^2_H = 0.026$), near-zero soil correlations (`|ρ| ≤ 0.056`), and 14 missing values (3.10%).
7. **Right-Skewed Heavy-Tailed Targets & Quality Artifacts:** All 7 targets are strongly right-skewed with plausible regional hotspots; raw data also exhibits 3 exact duplicates and boundary clampings in `longitude`, `latitude`, `soc_pct`, and `silt_pct`.

---

## 13. Potential Data Cleaning Recommendations (For Stage 3 Discussion)

*Note: None of these actions have been executed in Stage 2.*

1. **Remove the 3 Exact Duplicate Rows Before Splitting:** Drop the 3 duplicated rows at the bottom of `DataSet.csv` (`TN_SOIL_0006`, `TN_SOIL_0007`, `TN_SOIL_0008`), yielding **448 unique soil samples** and eliminating guaranteed train/test leakage.
2. **Exclude Identifier and Zero-Variance Metadata from Modeling Features:** Exclude `sample_id`, `soil_depth_cm`, `analytical_method`, and `qc_status` from model inputs (retain `sample_id` only for row traceability).
3. **Handle Missing Values Without Leakage (In Stage 6, Not Globally Before Splitting):**
   - `soil_ec_dSm` (6 missing = 1.33%): Impute inside the training pipeline/CV folds (e.g., median or iterative imputer fitted strictly on training folds).
   - `arsenic_mg_kg` (14 missing = 3.10%): **Do not impute target values** for evaluation; exclude missing-target rows specifically when training/evaluating Arsenic models (or mask during multi-output loss), keeping all 448 samples available for the other 6 metals.
4. **Retain Heavy Metal Extreme Values:** Do **not** delete high-concentration samples (`Cr = 896.82`, `Pb = 171.57`, `Ni = 255.27`, `Zn = 492.45`, etc.); handle skewness via target transformations and robust diagnostics, and run sensitivity checks (e.g., influence of `TN_SOIL_0142` on Cr RMSE).
5. **Document and Retain Boundary-Clamped Features:** Keep `soc_pct`, `silt_pct`, `latitude`, and `longitude` intact rather than fabricating unclipped values, while clearly documenting the clamping artifacts (`lon = 80.3`, `lat = 13.5`, `soc_pct = 0.15`, `silt_pct < 5%`) and resolving exact `clay + silt + sand = 100%` collinearity inside model-specific preprocessing pipelines.

---

## 14. Potential Research Directions Suggested by the Dataset

1. **Spatial Context vs. Soil Chemistry Attribution:** Quantify how much heavy metal predictability stems from regional/spatial location versus intrinsic soil physicochemical properties (`pH`, `EC`, `SOC`, texture) by systematically comparing *Soil-Only*, *Spatial-Only*, and *Combined* feature sets.
2. **Within-Region Interpolation vs. Out-of-Region Extrapolation (Validation Design):** Contrast standard stratified cross-validation (within the 5 Tamil Nadu regions) against Leave-One-Region-Out (LORO) spatial cross-validation to demonstrate the generalization gap and avoid overstating model transferability.
3. **Metal-Specific Predictability & Algorithm Suitability:** Investigate why metals with strong regional industrial/geogenic signatures (`Cr`, `Pb`, `Ni`, `Cu`, `Zn`, `Cd`) achieve substantially higher predictive accuracy than `As`, and whether different metals benefit from different algorithms or target transformations (`raw` vs. `log1p`).
4. **Single-Target vs. Multi-Output Regression Under Weak Residual Covariance:** Empirically test whether multi-output models outperform independent single-target models when inter-metal correlations are largely explained by regional clustering rather than within-region co-variation.
5. **Explainability & Domain Alignment (SHAP / Permutation Importance):** Verify whether explainable AI methods recover both the macro-scale regional contamination signatures and the subtle, consistent `soc_pct` retention effect on `Ni`, `Cu`, `Zn`, and `Cr`, while honestly reporting the null findings for `land_use`, `sampling_year`, and `As`.
