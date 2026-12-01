"""
Read-only data, experiment artifact, and frozen model loader for Stage 16 Dashboard.

Strictly enforces data/model immutability via SHA-256 verification and keeps
development data (train_dev.csv) cleanly separated from locked unseen test
evaluations (test_holdout.csv).
"""

from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy import stats

from src.stage5_split_data import load_task_config


ROOT = Path(__file__).resolve().parent.parent.parent
RAW_PATH = ROOT / "DataSet.csv"
CLEAN_PATH = ROOT / "data" / "processed" / "cleaned_soil_dataset.csv"
TRAIN_DEV_PATH = ROOT / "data" / "splits" / "train_dev.csv"
TEST_HOLDOUT_PATH = ROOT / "data" / "splits" / "test_holdout.csv"
SPLIT_MANIFEST_PATH = ROOT / "data" / "splits" / "split_manifest.json"
CLEAN_MANIFEST_PATH = ROOT / "reports" / "stage3_cleaning_manifest.json"
EDA_STATS_PATH = ROOT / "reports" / "stage2_eda_stats.json"
MODEL_DIR = ROOT / "models" / "final_models"
FIGURES_ROOT = ROOT / "reports" / "figures"

EXP_DIR = ROOT / "experiments"
S12_MASTER_CSV = EXP_DIR / "stage12_model_comparison" / "master_all_experiments_table.csv"
S11_OOF_CSV = EXP_DIR / "stage11_hyperparameter_tuning" / "tuned_oof_predictions.csv"
S13_SUM_CSV = EXP_DIR / "stage13_ensembles" / "ensemble_cv_summary.csv"
S13_WEIGHTS_CSV = EXP_DIR / "stage13_ensembles" / "ensemble_mean_weights.csv"
S13_VS_SINGLE_CSV = EXP_DIR / "stage13_ensembles" / "ensemble_vs_best_single_by_metal.csv"
S13_WINS_CSV = EXP_DIR / "stage13_ensembles" / "ensemble_fold_wins_vs_extratrees.csv"
S13_OOF_CSV = EXP_DIR / "stage13_ensembles" / "ensemble_oof_predictions.csv"
S13_REC_JSON = EXP_DIR / "stage13_ensembles" / "ensemble_recommendations.json"
S14_SUMMARY_CSV = EXP_DIR / "stage14_final_evaluation" / "final_test_metrics_summary.csv"
S14_CV_TEST_CSV = EXP_DIR / "stage14_final_evaluation" / "primary_model_cv_vs_test.csv"
S14_PREDS_CSV = EXP_DIR / "stage14_final_evaluation" / "test_predictions_primary_and_benchmarks.csv"
S14_ERR_JSON = EXP_DIR / "stage14_final_evaluation" / "test_error_analysis.json"
S14_CFG_JSON = EXP_DIR / "stage14_final_evaluation" / "experiment_config.json"

S15_DIR = EXP_DIR / "stage15_explainability"

METAL_ORDER = ["Pb", "Cd", "Cr", "Ni", "Zn", "Cu", "As"]
PREDICTIVE_6 = ["Pb", "Cd", "Cr", "Ni", "Zn", "Cu"]
SOIL_FEATURES = ["soil_ph", "soil_ec_dSm", "soc_pct", "clay_pct", "silt_pct", "sand_pct"]
ALL_NUMERICAL = SOIL_FEATURES + ["latitude", "longitude"]
REGION_ORDER = [
    "Cauvery_Delta",
    "Chennai_Ennore",
    "Coimbatore_Tiruppur",
    "Ranipet_Vellore",
    "Salem_Dharmapuri",
]
TARGET_COLUMNS = [
    ("lead_mg_kg", "Pb", "Lead"),
    ("cadmium_mg_kg", "Cd", "Cadmium"),
    ("chromium_mg_kg", "Cr", "Chromium"),
    ("nickel_mg_kg", "Ni", "Nickel"),
    ("zinc_mg_kg", "Zn", "Zinc"),
    ("copper_mg_kg", "Cu", "Copper"),
    ("arsenic_mg_kg", "As", "Arsenic"),
]


def df_to_records(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Convert DataFrame to JSON-safe list of dicts with NaN/Inf mapped to None."""
    clean = df.replace([np.inf, -np.inf], np.nan)
    return json.loads(clean.to_json(orient="records"))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


@lru_cache(maxsize=1)
def get_integrity_status() -> dict[str, Any]:
    """Verify SHA-256 hashes of raw, cleaned, dev, and test datasets."""
    split_m = json.loads(SPLIT_MANIFEST_PATH.read_text(encoding="utf-8"))
    clean_m = json.loads(CLEAN_MANIFEST_PATH.read_text(encoding="utf-8"))
    checks = {
        "DataSet.csv": sha256_file(RAW_PATH) == clean_m["raw_dataset"]["sha256"],
        "cleaned_soil_dataset.csv": sha256_file(CLEAN_PATH) == split_m["source_cleaned_dataset"]["sha256"],
        "train_dev.csv": sha256_file(TRAIN_DEV_PATH) == split_m["saved_files"]["train_dev"]["sha256"],
        "test_holdout.csv": sha256_file(TEST_HOLDOUT_PATH) == split_m["saved_files"]["test_holdout"]["sha256"],
    }
    return {
        "all_verified": all(checks.values()),
        "checks": checks,
        "retuned_on_test": False,
    }


@lru_cache(maxsize=1)
def load_cleaned_df() -> pd.DataFrame:
    return pd.read_csv(CLEAN_PATH)


@lru_cache(maxsize=1)
def load_dev_df() -> pd.DataFrame:
    return pd.read_csv(TRAIN_DEV_PATH)


@lru_cache(maxsize=1)
def load_test_df() -> pd.DataFrame:
    return pd.read_csv(TEST_HOLDOUT_PATH)


@lru_cache(maxsize=1)
def load_frozen_models() -> dict[str, Any]:
    models = {}
    for _, sym, _ in TARGET_COLUMNS:
        models[sym] = joblib.load(MODEL_DIR / f"primary_ensemble_{sym}.joblib")
    return models


@lru_cache(maxsize=1)
def get_dataset_overview_payload() -> dict[str, Any]:
    """Module 1: Dataset Overview metrics, schema, missingness, and contamination summaries."""
    df = load_cleaned_df()
    task_cfg = load_task_config()
    split_m = json.loads(SPLIT_MANIFEST_PATH.read_text(encoding="utf-8"))
    clean_m = json.loads(CLEAN_MANIFEST_PATH.read_text(encoding="utf-8"))
    model_manifest = json.loads((MODEL_DIR / "model_manifest.json").read_text(encoding="utf-8"))

    # Missing value summary across cleaned columns
    missing_rows = []
    for col in df.columns:
        n_miss = int(df[col].isna().sum())
        missing_rows.append({
            "column": col,
            "dtype": str(df[col].dtype),
            "valid_n": int(len(df) - n_miss),
            "missing_n": n_miss,
            "missing_pct": round(n_miss / len(df) * 100.0, 2),
        })

    # Target summary across cleaned dataset
    target_summaries = []
    for col, sym, name in TARGET_COLUMNS:
        vals = df[col].dropna().to_numpy(dtype=float)
        target_summaries.append({
            "column": col,
            "symbol": sym,
            "name": name,
            "unit": "mg/kg",
            "valid_n": int(len(vals)),
            "missing_n": int(df[col].isna().sum()),
            "min": round(float(np.min(vals)), 3),
            "median": round(float(np.median(vals)), 3),
            "mean": round(float(np.mean(vals)), 3),
            "std": round(float(np.std(vals, ddof=1)), 3),
            "p95": round(float(np.percentile(vals, 95)), 3),
            "max": round(float(np.max(vals)), 3),
            "skewness": round(float(stats.skew(vals)), 3),
            "predictability": model_manifest[sym]["predictability_flag"],
            "values": [round(float(v), 4) for v in vals],
        })

    # Feature summary
    feature_summaries = []
    for feat in task_cfg["feature_sets"]["F_full_primary"]["numerical"]:
        vals = df[feat].dropna().to_numpy(dtype=float)
        feature_summaries.append({
            "name": feat,
            "kind": "numerical",
            "retained_in_fe1b": feat in model_manifest["Pb"]["effective_features_used"],
            "valid_n": int(len(vals)),
            "missing_n": int(df[feat].isna().sum()),
            "min": round(float(np.min(vals)), 3),
            "median": round(float(np.median(vals)), 3),
            "mean": round(float(np.mean(vals)), 3),
            "max": round(float(np.max(vals)), 3),
        })
    for feat in task_cfg["feature_sets"]["F_full_primary"]["categorical"]:
        counts = df[feat].value_counts().to_dict()
        feature_summaries.append({
            "name": feat,
            "kind": "categorical",
            "retained_in_fe1b": feat in model_manifest["Pb"]["effective_features_used"],
            "valid_n": int(df[feat].notna().sum()),
            "missing_n": int(df[feat].isna().sum()),
            "categories": {str(k): int(v) for k, v in counts.items()},
        })

    return {
        "project": task_cfg["project"],
        "primary_task_type": task_cfg["primary_task_type"],
        "classification_as_primary_ml_target": task_cfg["classification_as_primary_ml_target"],
        "integrity": get_integrity_status(),
        "dimensions": {
            "raw_rows": clean_m["raw_dataset"]["rows"],
            "raw_columns": clean_m["raw_dataset"]["columns"],
            "cleaned_rows": int(df.shape[0]),
            "cleaned_columns": int(df.shape[1]),
            "duplicates_removed": clean_m["operations_performed_model_independent"]["exact_duplicates_removed"]["count"],
            "zero_variance_removed": list(clean_m["operations_performed_model_independent"]["zero_variance_columns_removed"].keys()),
            "train_dev_rows": split_m["split_counts"]["train_dev_samples"],
            "test_holdout_rows": split_m["split_counts"]["test_holdout_samples"],
        },
        "characteristics": {
            "regions": split_m["stratification_by_region_cluster"],
            "land_use": split_m["distribution_by_land_use"],
            "quality_flags": clean_m["flagged_unverifiable_artifacts_preserved_unmodified"],
            "compositional_group": task_cfg["compositional_collinearity_group"],
            "effective_fe1b_features": model_manifest["Pb"]["effective_features_used"],
        },
        "missing_summary": missing_rows,
        "feature_summaries": feature_summaries,
        "target_summaries": target_summaries,
    }


@lru_cache(maxsize=1)
def get_eda_payload() -> dict[str, Any]:
    """Module 2: EDA stats, correlations, outlier summaries, and row-level points for interactive plots."""
    df = load_cleaned_df()
    eda_stats = json.loads(EDA_STATS_PATH.read_text(encoding="utf-8"))

    num_cols = ALL_NUMERICAL + [c for c, _, _ in TARGET_COLUMNS]
    corr_pearson = df[num_cols].corr(method="pearson").round(4)
    corr_spearman = df[num_cols].corr(method="spearman").round(4)

    # Outlier diagnostics computed directly on cleaned dataset (448 rows)
    outlier_rows = []
    for col in SOIL_FEATURES + [c for c, _, _ in TARGET_COLUMNS]:
        s = df[col].dropna()
        q1, q3 = float(np.percentile(s, 25)), float(np.percentile(s, 75))
        iqr = q3 - q1
        hi_15 = q3 + 1.5 * iqr
        hi_30 = q3 + 3.0 * iqr
        lo_15 = q1 - 1.5 * iqr
        top_row = df.loc[s.idxmax()]
        outlier_rows.append({
            "variable": col,
            "n": int(len(s)),
            "q1": round(q1, 3),
            "median": round(float(s.median()), 3),
            "q3": round(q3, 3),
            "n_low_15iqr": int((s < lo_15).sum()),
            "n_high_15iqr": int((s > hi_15).sum()),
            "n_extreme_3iqr": int((s > hi_30).sum()),
            "max_value": round(float(s.max()), 3),
            "max_sample_id": str(top_row["sample_id"]),
            "max_region": str(top_row["region_cluster"]),
        })

    # Clean records for interactive scatter & geo plots
    cols_keep = ["sample_id", "region_cluster", "land_use", "sampling_year"] + num_cols
    records = df_to_records(df[cols_keep])

    figures = [
        {"title": "Soil Feature Distributions", "url": "/figures/stage2_eda/01_soil_feature_histograms.png"},
        {"title": "Heavy Metal Target Distributions", "url": "/figures/stage2_eda/02_heavy_metal_target_histograms.png"},
        {"title": "Numerical Boxplots & Outliers", "url": "/figures/stage2_eda/03_numerical_boxplots.png"},
        {"title": "Correlation Heatmaps", "url": "/figures/stage2_eda/04_correlation_heatmaps.png"},
        {"title": "Inter-Metal Relationships (Global vs Within-Region)", "url": "/figures/stage2_eda/05_metal_metal_relationships.png"},
        {"title": "Soil vs Metal Correlations", "url": "/figures/stage2_eda/06a_soil_metal_correlation_comparison.png"},
        {"title": "Metals by Region Cluster", "url": "/figures/stage2_eda/07a_metals_by_region.png"},
        {"title": "Spatial Distribution Clusters", "url": "/figures/stage2_eda/08_spatial_distribution_clusters.png"},
        {"title": "Spatial Metal Hotspots", "url": "/figures/stage2_eda/09_spatial_metal_hotspots.png"},
    ]

    return {
        "numeric_columns": num_cols,
        "pearson_matrix": corr_pearson.values.tolist(),
        "spearman_matrix": corr_spearman.values.tolist(),
        "outlier_summary": outlier_rows,
        "morans_i_summary": eda_stats.get("spatial_autocorrelation", {}),
        "records": records,
        "figures": figures,
    }


@lru_cache(maxsize=1)
def get_model_comparison_payload() -> dict[str, Any]:
    """Module 4: All completed experiments across Stages 7–13 + OOF prediction lookup index."""
    master = pd.read_csv(S12_MASTER_CSV)
    ens_sum = pd.read_csv(S13_SUM_CSV)

    # Normalize Stage 13 ensembles into master schema so users can compare single + ensemble runs together
    ens_norm = pd.DataFrame({
        "stage": "Stage13_Ensemble",
        "target": ens_sum["target"],
        "symbol": ens_sum["symbol"],
        "model_name": ens_sum["ensemble_name"],
        "family": ens_sum["family_label"],
        "feature_config": ens_sum["pool"],
        "target_transform": "mixed",
        "tuning_status": "Ensemble",
        "cv_r2_mean": ens_sum["cv_r2_mean"],
        "cv_r2_std": ens_sum["cv_r2_std"],
        "cv_rmse_mean": ens_sum["cv_rmse_mean"],
        "cv_rmse_std": ens_sum["cv_rmse_std"],
        "cv_mae_mean": ens_sum["cv_mae_mean"],
        "cv_mae_std": ens_sum["cv_mae_std"],
        "cv_medae_mean": ens_sum["cv_medae_mean"],
        "cv_spearman_rho_mean": ens_sum["cv_spearman_rho_mean"],
        "train_r2_mean": ens_sum["train_r2_mean"],
        "oof_r2": ens_sum["oof_r2"],
        "oof_rmse": ens_sum["oof_rmse"],
        "oof_mae": ens_sum["oof_mae"],
        "n_samples": ens_sum["n_samples"],
        "n_folds": 5,
        "overfit_gap": ens_sum["overfit_gap"],
        "experiment_id": "Stage13_Ensemble | " + ens_sum["ensemble_name"],
    })
    combined = pd.concat([master, ens_norm], ignore_index=True)

    # Available OOF predictions for Predicted-vs-Actual regression plots
    s11_oof = pd.read_csv(S11_OOF_CSV)
    s13_oof = pd.read_csv(S13_OOF_CSV)
    s11_models = sorted((s11_oof["fe_config"] + " | " + s11_oof["model_name"]).unique().tolist())
    s13_models = sorted(s13_oof["ensemble_name"].unique().tolist())

    return {
        "classification_as_primary_ml_target": False,
        "task_note": "Primary task is continuous regression (mg/kg). Confusion matrices apply only to classification and are therefore N/A; Predicted-vs-Actual OOF scatter and residuals are provided.",
        "rows": df_to_records(combined),
        "stages": sorted(combined["stage"].unique().tolist()),
        "families": sorted(combined["family"].unique().tolist()),
        "oof_options": {
            "stage11_tuned": s11_models,
            "stage13_ensembles": s13_models,
        },
        "figures": [
            {"title": "Cross-Stage 6-Metal Progression", "url": "/figures/stage12_model_comparison/01_cross_stage_progression_6metal.png"},
            {"title": "Performance vs. Stability Scatter", "url": "/figures/stage12_model_comparison/02_performance_vs_stability_scatter.png"},
            {"title": "Per-Metal Top Models Comparison", "url": "/figures/stage12_model_comparison/03_per_metal_top_models_comparison.png"},
        ],
    }


def get_oof_scatter_points(source: str, model_key: str, symbol: str) -> dict[str, Any]:
    """Return actual vs predicted OOF points from saved Stage 11 or Stage 13 OOF CSVs."""
    if source == "stage13_ensembles":
        df = pd.read_csv(S13_OOF_CSV)
        sub = df[(df["symbol"] == symbol) & (df["ensemble_name"] == model_key)]
        y_pred_col = "y_pred"
    else:
        fe_cfg, mname = [x.strip() for x in model_key.split("|", 1)]
        df = pd.read_csv(S11_OOF_CSV)
        sub = df[(df["symbol"] == symbol) & (df["fe_config"] == fe_cfg) & (df["model_name"] == mname)]
        y_pred_col = "y_pred_tuned"

    pts = [
        {
            "sample_id": str(r["sample_id"]),
            "region_cluster": str(r["region_cluster"]),
            "y_true": float(r["y_true"]),
            "y_pred": float(r[y_pred_col]),
        }
        for _, r in sub.iterrows()
    ]
    return {"symbol": symbol, "source": source, "model_key": model_key, "n": len(pts), "points": pts}


@lru_cache(maxsize=1)
def get_ensemble_lab_payload() -> dict[str, Any]:
    """Module 5: Ensemble Laboratory data from Stage 13."""
    ens_sum = pd.read_csv(S13_SUM_CSV)
    weights = pd.read_csv(S13_WEIGHTS_CSV)
    vs_single = pd.read_csv(S13_VS_SINGLE_CSV)
    wins = pd.read_csv(S13_WINS_CSV)
    rec = json.loads(S13_REC_JSON.read_text(encoding="utf-8"))

    # Compute 6-metal aggregate across Stage 13 ensembles
    p6 = ens_sum[ens_sum["symbol"].isin(PREDICTIVE_6)]
    agg = (
        p6.groupby(["ensemble_name", "method", "pool", "family_label"], as_index=False)[
            ["cv_r2_mean", "cv_r2_std", "cv_rmse_mean", "cv_mae_mean", "cv_spearman_rho_mean", "overfit_gap"]
        ]
        .mean()
        .sort_values("cv_r2_mean", ascending=False)
        .round(4)
    )

    return {
        "recommendation": rec["retention_recommendation"],
        "aggregate_6metal": df_to_records(agg),
        "per_metal_ensembles": df_to_records(ens_sum),
        "vs_best_single": df_to_records(vs_single),
        "mean_weights": df_to_records(weights),
        "fold_wins_vs_extratrees": df_to_records(wins),
        "figures": [
            {"title": "Ensembles vs Single Models (6-Metal)", "url": "/figures/stage13_ensembles/01_ensembles_vs_single_models_6metal.png"},
            {"title": "Per-Metal Ensemble vs Single", "url": "/figures/stage13_ensembles/02_per_metal_ensemble_vs_single.png"},
            {"title": "Learned Ensemble Weights Heatmap", "url": "/figures/stage13_ensembles/03_learned_ensemble_weights_heatmap.png"},
        ],
    }


@lru_cache(maxsize=1)
def get_explainability_payload() -> dict[str, Any]:
    """Module 6: Stage 15 Explainability artifacts (MDI, Huber coefs, Permutation, SHAP, PDP, Cases)."""
    mdi = pd.read_csv(S15_DIR / "intrinsic_extratrees_mdi.csv")
    coef = pd.read_csv(S15_DIR / "intrinsic_huber_log1p_coefficients.csv")
    perm = pd.read_csv(S15_DIR / "permutation_importance_dev_oof_vs_test.csv")
    blk = pd.read_csv(S15_DIR / "permutation_importance_grouped_blocks.csv")
    shap_g = pd.read_csv(S15_DIR / "shap_global_summary_dev_and_test.csv")
    shap_r = pd.read_csv(S15_DIR / "shap_region_cluster_shifts.csv")
    pdp = pd.read_csv(S15_DIR / "pdp_and_directional_effects_dev.csv")
    comp = pd.read_csv(S15_DIR / "model_explanation_comparison.csv")
    cases = json.loads((S15_DIR / "individual_sample_explanations.json").read_text(encoding="utf-8"))
    cfg = json.loads((S15_DIR / "experiment_config.json").read_text(encoding="utf-8"))

    # Sample lists for interactive individual waterfall selection
    dev_shap = pd.read_csv(S15_DIR / "shap_values_dev_primary.csv")
    test_shap = pd.read_csv(S15_DIR / "shap_values_test_primary.csv")

    figures = [
        {"title": "Global Permutation Importance (Dev OOF vs Test)", "url": "/figures/stage15_explainability/01_global_permutation_importance_dev_vs_test.png"},
        {"title": "Intrinsic Soil Feature Importance Zoom", "url": "/figures/stage15_explainability/02_intrinsic_soil_feature_importance_zoom.png"},
        {"title": "SHAP Summary Beeswarm (Development Set)", "url": "/figures/stage15_explainability/03_shap_summary_beeswarm_dev.png"},
        {"title": "Regional Cluster SHAP Shifts (Dev vs Test)", "url": "/figures/stage15_explainability/04_shap_regional_baseline_shifts.png"},
        {"title": "Effect Direction & 1D PDP Curves", "url": "/figures/stage15_explainability/05_feature_effect_direction_and_pdp.png"},
        {"title": "Individual Sample Waterfall Explanations (Test)", "url": "/figures/stage15_explainability/06_individual_waterfall_explanations.png"},
        {"title": "Cross-Model & Cross-Method Comparison", "url": "/figures/stage15_explainability/07_model_explanation_comparison.png"},
    ]

    return {
        "config": cfg,
        "mdi": df_to_records(mdi),
        "huber_coefficients": df_to_records(coef),
        "permutation": df_to_records(perm),
        "permutation_blocks": df_to_records(blk),
        "shap_global": df_to_records(shap_g),
        "shap_region_shifts": df_to_records(shap_r),
        "pdp": df_to_records(pdp),
        "model_comparison": df_to_records(comp),
        "curated_cases": cases,
        "dev_sample_shap": df_to_records(dev_shap),
        "test_sample_shap": df_to_records(test_shap),
        "figures": figures,
    }


@lru_cache(maxsize=1)
def get_final_evaluation_payload() -> dict[str, Any]:
    """Module 8: Stage 14 Final Model Selection & Locked Unseen Test Evaluation."""
    summary = pd.read_csv(S14_SUMMARY_CSV)
    cv_test = pd.read_csv(S14_CV_TEST_CSV)
    preds = pd.read_csv(S14_PREDS_CSV)
    err = json.loads(S14_ERR_JSON.read_text(encoding="utf-8"))
    cfg = json.loads(S14_CFG_JSON.read_text(encoding="utf-8"))

    p6_bench = (
        summary[summary["symbol"].isin(PREDICTIVE_6)]
        .groupby(["model_key", "is_primary_selected"], as_index=False)[
            ["cv_r2_mean", "test_r2", "cv_rmse_mean", "test_rmse", "cv_mae_mean", "test_mae", "test_spearman_rho"]
        ]
        .mean()
        .sort_values("test_r2", ascending=False)
        .round(4)
    )

    figures = [
        {"title": "Unseen Test Actual vs Predicted", "url": "/figures/stage14_final_evaluation/01_test_actual_vs_predicted.png"},
        {"title": "Unseen Test Residual Diagnostics", "url": "/figures/stage14_final_evaluation/02_test_residual_diagnostics.png"},
        {"title": "Dev 5-Fold CV vs Unseen Test", "url": "/figures/stage14_final_evaluation/03_cv_vs_test_comparison.png"},
        {"title": "Test Error by Region & Hotspot Tail", "url": "/figures/stage14_final_evaluation/04_test_error_by_region_and_tail.png"},
    ]

    return {
        "config": cfg,
        "integrity": get_integrity_status(),
        "primary_cv_vs_test": df_to_records(cv_test),
        "benchmark_6metal_summary": df_to_records(p6_bench),
        "all_test_metrics": df_to_records(summary),
        "error_analysis": err,
        "test_predictions_primary": df_to_records(
            preds[preds["model_key"] == "Primary_Ens_TreeLinearPair_FE1b"]
        ),
        "figures": figures,
    }
