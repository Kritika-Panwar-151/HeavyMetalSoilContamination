"""
Stage 12: Comprehensive Model Comparison (Strictly on Development / CV Results).

Consolidates, normalizes, and compares all ML experiments conducted in Stages 7–11:
  - Stage 7: Baselines (Dummy_Mean, Dummy_Median, LinearRegression, DecisionTree)
  - Stage 8: Random Forest (Default, Leaf5_Sqrt, Multi-Output 6-Metal ScaledY)
  - Stage 9: Multi-Model Untuned Suite (9 families x Raw/Log1p on F_full_primary)
  - Stage 10: Feature Engineering Variants (14 configs, highlighting FE1b & FE8)
  - Stage 11: Hyperparameter Optimization (Untuned vs. Tuned + 5x4 Nested CV)

Strictly leakage-safe:
  - Uses ONLY development CV metrics and OOF predictions from train_dev.csv.
  - Does NOT access test_holdout.csv for model comparison or ranking.
  - Does NOT build or train ensembles yet (recommends candidates & criteria for Stage 13).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


ROOT = Path(__file__).resolve().parent.parent
RAW_PATH = ROOT / "DataSet.csv"
CLEAN_PATH = ROOT / "data" / "processed" / "cleaned_soil_dataset.csv"
TRAIN_DEV_PATH = ROOT / "data" / "splits" / "train_dev.csv"
TEST_HOLDOUT_PATH = ROOT / "data" / "splits" / "test_holdout.csv"

EXP_DIR = ROOT / "experiments"
OUT_DIR = EXP_DIR / "stage12_model_comparison"
FIG_DIR = ROOT / "reports" / "figures" / "stage12_model_comparison"

METAL_ORDER = ["Pb", "Cd", "Cr", "Ni", "Zn", "Cu", "As"]
PREDICTIVE_6 = ["Pb", "Cd", "Cr", "Ni", "Zn", "Cu"]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_upstream_unchanged() -> dict[str, bool]:
    m = json.loads((ROOT / "data" / "splits" / "split_manifest.json").read_text(encoding="utf-8"))
    c = json.loads((ROOT / "reports" / "stage3_cleaning_manifest.json").read_text(encoding="utf-8"))
    checks = {
        "DataSet.csv": sha256_file(RAW_PATH) == c["raw_dataset"]["sha256"],
        "cleaned_soil_dataset.csv": sha256_file(CLEAN_PATH) == m["source_cleaned_dataset"]["sha256"],
        "train_dev.csv": sha256_file(TRAIN_DEV_PATH) == m["saved_files"]["train_dev"]["sha256"],
        "test_holdout.csv": sha256_file(TEST_HOLDOUT_PATH) == m["saved_files"]["test_holdout"]["sha256"],
    }
    assert all(checks.values()), f"CRITICAL: Upstream dataset integrity check failed: {checks}"
    return checks


def _infer_family(model_name: str) -> str:
    for prefix in [
        "Dummy",
        "LinearRegression",
        "DecisionTree",
        "RF_MultiOutput",
        "RF",
        "RandomForest",
        "ExtraTrees",
        "Ridge",
        "Huber",
        "GradientBoosting",
        "HistGradientBoosting",
        "XGBoost",
        "SVR_RBF",
        "KNN",
    ]:
        if model_name.startswith(prefix):
            return "RandomForest" if prefix in ("RF", "RandomForest") else prefix
    return model_name


def _normalize_frame(
    df: pd.DataFrame,
    stage: str,
    feature_config_col: str | None = None,
    default_feature_config: str = "F_full_primary",
    tuning_status: str = "Untuned",
) -> pd.DataFrame:
    out = pd.DataFrame()
    out["stage"] = [stage] * len(df)
    out["target"] = df["target"]
    out["symbol"] = df["symbol"]
    out["model_name"] = df["model_name"]
    out["family"] = df["family"] if "family" in df.columns else df["model_name"].map(_infer_family)
    out["feature_config"] = df[feature_config_col] if (feature_config_col and feature_config_col in df.columns) else default_feature_config

    if "target_transform" in df.columns:
        out["target_transform"] = df["target_transform"]
    elif "log_target" in df.columns:
        out["target_transform"] = df["log_target"].map({True: "log1p", False: "raw"})
    else:
        out["target_transform"] = df["model_name"].map(lambda s: "log1p" if "Log1p" in str(s) else "raw")

    out["tuning_status"] = df["tuning_status"] if "tuning_status" in df.columns else tuning_status
    for col in [
        "cv_r2_mean",
        "cv_r2_std",
        "cv_rmse_mean",
        "cv_rmse_std",
        "cv_mae_mean",
        "cv_mae_std",
        "cv_medae_mean",
        "cv_spearman_rho_mean",
        "train_r2_mean",
        "oof_r2",
        "oof_rmse",
        "oof_mae",
        "n_samples",
        "n_folds",
    ]:
        out[col] = df[col] if col in df.columns else np.nan
    out["overfit_gap"] = out["train_r2_mean"] - out["cv_r2_mean"]
    return out


def build_consolidated_table() -> pd.DataFrame:
    s7 = pd.read_csv(EXP_DIR / "stage7_baselines" / "baseline_cv_results.csv")
    s8 = pd.read_csv(EXP_DIR / "stage8_random_forest" / "rf_cv_summary.csv")
    s8_mo = pd.read_csv(EXP_DIR / "stage8_random_forest" / "rf_multioutput_benchmark.csv")
    s8_mo["n_samples"] = 313
    s8_mo["n_folds"] = 5
    s9 = pd.read_csv(EXP_DIR / "stage9_multi_model" / "multi_model_cv_summary.csv")
    s10 = pd.read_csv(EXP_DIR / "stage10_feature_engineering" / "fe_cv_summary.csv")
    s11 = pd.read_csv(EXP_DIR / "stage11_hyperparameter_tuning" / "tuned_vs_untuned_cv_summary.csv")

    frames = [
        _normalize_frame(s7, "Stage07_Baseline", "feature_set", "F_full_primary", "Baseline"),
        _normalize_frame(s8, "Stage08_RandomForest", "feature_set", "F_full_primary", "Untuned"),
        _normalize_frame(s8_mo, "Stage08_MultiOutput_RF", None, "F_full_primary", "Untuned"),
        _normalize_frame(s9, "Stage09_MultiModel", "feature_set", "F_full_primary", "Untuned"),
        _normalize_frame(s10, "Stage10_FeatureEng", "fe_config", "FE0_Baseline_F_full", "Untuned"),
        _normalize_frame(s11, "Stage11_Tuning", "fe_config", "FE1b_Prune_Coords_And_LandUse", "Tuned"),
    ]
    master = pd.concat(frames, ignore_index=True)
    master["experiment_id"] = (
        master["stage"] + " | " + master["feature_config"] + " | " + master["model_name"] + " | " + master["tuning_status"]
    )
    return master


def build_stage_progression_summary(master: pd.DataFrame, nested_df: pd.DataFrame) -> pd.DataFrame:
    """Summarize 6-metal mean performance, fold SD, and overfit gap across all key experiment milestones."""
    # Deduplicate cleanly by selecting meaningful stage slices (exclude redundant Stage 11 Untuned rows that mirror Stage 10)
    keep_mask = (
        (master["stage"].isin(["Stage07_Baseline", "Stage08_RandomForest", "Stage08_MultiOutput_RF", "Stage09_MultiModel"]))
        | ((master["stage"] == "Stage10_FeatureEng") & (master["feature_config"].isin(["FE1b_Prune_Coords_And_LandUse", "FE8_Pruned_SoilRegion_Plus_Chem", "FE3_Soil_Chemistry_Indices"])))
        | ((master["stage"] == "Stage11_Tuning") & (master["tuning_status"] == "Tuned"))
    )
    sub = master[keep_mask & master["symbol"].isin(PREDICTIVE_6)].copy()

    agg = sub.groupby(["stage", "feature_config", "model_name", "family", "target_transform", "tuning_status"], as_index=False).agg(
        mean6_cv_r2=("cv_r2_mean", "mean"),
        mean6_cv_r2_std=("cv_r2_std", "mean"),
        mean6_cv_rmse=("cv_rmse_mean", "mean"),
        mean6_cv_rmse_std=("cv_rmse_std", "mean"),
        mean6_cv_mae=("cv_mae_mean", "mean"),
        mean6_cv_mae_std=("cv_mae_std", "mean"),
        mean6_cv_medae=("cv_medae_mean", "mean"),
        mean6_spearman_rho=("cv_spearman_rho_mean", "mean"),
        mean6_train_r2=("train_r2_mean", "mean"),
        mean6_overfit_gap=("overfit_gap", "mean"),
    )

    n6 = nested_df[nested_df["symbol"].isin(PREDICTIVE_6)].groupby(["fe_config", "model_name"], as_index=False).agg(
        mean6_nested_cv_r2=("nested_cv_r2_mean", "mean"),
        mean6_nested_cv_r2_std=("nested_cv_r2_std", "mean"),
    ).rename(columns={"fe_config": "feature_config"})

    agg["is_s11_tuned"] = agg["stage"] == "Stage11_Tuning"
    agg = agg.merge(n6, on=["feature_config", "model_name"], how="left")
    agg.loc[~agg["is_s11_tuned"], ["mean6_nested_cv_r2", "mean6_nested_cv_r2_std"]] = np.nan
    agg = agg.drop(columns=["is_s11_tuned"])

    for c in [
        "mean6_cv_r2", "mean6_cv_r2_std", "mean6_cv_rmse", "mean6_cv_rmse_std",
        "mean6_cv_mae", "mean6_cv_mae_std", "mean6_cv_medae", "mean6_spearman_rho",
        "mean6_train_r2", "mean6_overfit_gap", "mean6_nested_cv_r2", "mean6_nested_cv_r2_std",
    ]:
        agg[c] = agg[c].round(4)

    return agg.sort_values("mean6_cv_r2", ascending=False).reset_index(drop=True)


def build_fold_inconsistency_diagnostics() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Inspect fold-level R2 dispersion, negative-R2 folds, and single-fold hotspot leverage."""
    f8 = pd.read_csv(EXP_DIR / "stage8_random_forest" / "rf_fold_metrics.csv")
    f8["stage"] = "Stage08_RF"
    f8["fe_config"] = "F_full_primary"
    f8["tuning_status"] = "Untuned"

    f9 = pd.read_csv(EXP_DIR / "stage9_multi_model" / "multi_model_fold_metrics.csv")
    f9["stage"] = "Stage09_MultiModel"
    f9["fe_config"] = "F_full_primary"
    f9["tuning_status"] = "Untuned"

    f11 = pd.read_csv(EXP_DIR / "stage11_hyperparameter_tuning" / "tuned_fold_metrics.csv")
    f11["stage"] = "Stage11_Tuning"
    f11_tu = f11[f11["tuning_status"] == "Tuned"].copy()

    all_f = pd.concat([
        f8[["stage", "fe_config", "model_name", "symbol", "fold", "r2", "rmse", "mae", "spearman_rho"]],
        f9[["stage", "fe_config", "model_name", "symbol", "fold", "r2", "rmse", "mae", "spearman_rho"]],
        f11_tu[["stage", "fe_config", "model_name", "symbol", "fold", "r2", "rmse", "mae", "spearman_rho"]],
    ], ignore_index=True)

    diag = all_f.groupby(["stage", "fe_config", "model_name", "symbol"], as_index=False).agg(
        r2_mean=("r2", "mean"),
        r2_std=("r2", "std"),
        r2_min=("r2", "min"),
        r2_max=("r2", "max"),
        r2_range=("r2", lambda s: float(s.max() - s.min())),
        n_negative_r2_folds=("r2", lambda s: int((s < 0).sum())),
        rmse_mean=("rmse", "mean"),
        rmse_std=("rmse", "std"),
        mae_mean=("mae", "mean"),
        mae_std=("mae", "std"),
    )
    for col in ["r2_mean", "r2_std", "r2_min", "r2_max", "r2_range", "rmse_mean", "rmse_std", "mae_mean", "mae_std"]:
        diag[col] = diag[col].round(4)

    return all_f, diag


def build_per_metal_top_candidates(master: pd.DataFrame) -> pd.DataFrame:
    """Extract top 6 distinct model-family configurations per metal (from Stages 7-11)."""
    sub = master[~((master["stage"] == "Stage11_Tuning") & (master["tuning_status"] == "Untuned"))].copy()
    rows = []
    for sym in METAL_ORDER:
        m_sub = sub[sub["symbol"] == sym].sort_values("cv_r2_mean", ascending=False)
        # Keep top 8 unique (stage, feature_config, model_name) entries by R2 plus top 3 by MAE
        top_r2 = m_sub.head(8).copy()
        top_r2["ranking_criterion"] = "Top_CV_R2"
        top_mae = m_sub.sort_values("cv_mae_mean", ascending=True).head(3).copy()
        top_mae["ranking_criterion"] = "Top_CV_MAE"
        comb = pd.concat([top_r2, top_mae], ignore_index=True).drop_duplicates(
            subset=["stage", "feature_config", "model_name", "tuning_status"]
        )
        rows.append(comb)
    return pd.concat(rows, ignore_index=True)


def compute_oof_residual_correlations() -> pd.DataFrame:
    """Compute pairwise OOF residual correlations among tuned diverse candidates on FE1b (for Stage 13 selection)."""
    oof = pd.read_csv(EXP_DIR / "stage11_hyperparameter_tuning" / "tuned_oof_predictions.csv")
    fe1b = oof[oof["fe_config"] == "FE1b_Prune_Coords_And_LandUse"].copy()
    fe1b["resid"] = fe1b["y_true"] - fe1b["y_pred_tuned"]

    candidates = [
        "ExtraTrees_Raw",
        "ExtraTrees_Log1p",
        "Huber_Raw",
        "Huber_Log1p",
        "Ridge_Raw",
        "RandomForest_Raw",
        "GradientBoosting_Raw",
        "XGBoost_Raw",
        "SVR_RBF_Log1p",
    ]
    corrs = []
    for sym in PREDICTIVE_6:
        sub = fe1b[(fe1b["symbol"] == sym) & (fe1b["model_name"].isin(candidates))]
        piv = sub.pivot(index="sample_id", columns="model_name", values="resid")[candidates]
        corrs.append(piv.corr())
    mean_corr = sum(corrs) / len(corrs)
    return mean_corr.round(4)


def generate_plots(
    prog_df: pd.DataFrame,
    master: pd.DataFrame,
    all_folds: pd.DataFrame,
    resid_corr: pd.DataFrame,
) -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update({
        "figure.dpi": 150,
        "savefig.dpi": 200,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.0,
        "figure.titlesize": 12.5,
        "figure.titleweight": "bold",
    })
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    # Plot 1: Cross-Stage Progression (Stage 7 -> 8 -> 9 -> 10 -> 11)
    milestones = [
        ("Stage07_Baseline", "F_full_primary", "DecisionTree_Shallow_d4", "S7: DecisionTree (d=4)"),
        ("Stage07_Baseline", "F_full_primary", "LinearRegression_Raw", "S7: LinearReg (Raw)"),
        ("Stage08_RandomForest", "F_full_primary", "RF_Default_Raw", "S8: RF Default (Raw)"),
        ("Stage08_RandomForest", "F_full_primary", "RF_Leaf5_Sqrt_Raw", "S8: RF Leaf5 Sqrt (Raw)"),
        ("Stage09_MultiModel", "F_full_primary", "GradientBoosting_Raw", "S9: GradBoost Untuned (FE0)"),
        ("Stage09_MultiModel", "F_full_primary", "SVR_RBF_Raw", "S9: SVR_RBF Untuned (FE0)"),
        ("Stage09_MultiModel", "F_full_primary", "Ridge_Raw", "S9: Ridge Untuned (FE0)"),
        ("Stage09_MultiModel", "F_full_primary", "ExtraTrees_Raw", "S9: ExtraTrees Untuned (FE0)"),
        ("Stage10_FeatureEng", "FE1b_Prune_Coords_And_LandUse", "Huber_Log1p", "S10: Huber Log1p (FE1b)"),
        ("Stage10_FeatureEng", "FE1b_Prune_Coords_And_LandUse", "ExtraTrees_Raw", "S10: ExtraTrees Raw (FE1b)"),
        ("Stage11_Tuning", "FE1b_Prune_Coords_And_LandUse", "GradientBoosting_Raw", "S11: GradBoost Tuned (FE1b)"),
        ("Stage11_Tuning", "FE1b_Prune_Coords_And_LandUse", "SVR_RBF_Log1p", "S11: SVR_RBF Log1p Tuned (FE1b)"),
        ("Stage11_Tuning", "FE1b_Prune_Coords_And_LandUse", "RandomForest_Raw", "S11: RF Tuned (FE1b)"),
        ("Stage11_Tuning", "FE1b_Prune_Coords_And_LandUse", "Ridge_Raw", "S11: Ridge Tuned (FE1b)"),
        ("Stage11_Tuning", "FE1b_Prune_Coords_And_LandUse", "Huber_Log1p", "S11: Huber Log1p Tuned (FE1b)"),
        ("Stage11_Tuning", "FE1b_Prune_Coords_And_LandUse", "Huber_Raw", "S11: Huber Raw Tuned (FE1b)"),
        ("Stage11_Tuning", "FE1b_Prune_Coords_And_LandUse", "ExtraTrees_Raw", "S11: ExtraTrees Raw Tuned (FE1b)"),
    ]
    rows_m = []
    for st, fc, mn, lbl in milestones:
        r = prog_df[(prog_df["stage"] == st) & (prog_df["feature_config"] == fc) & (prog_df["model_name"] == mn)]
        if not r.empty:
            row = r.iloc[0].to_dict()
            row["label"] = lbl
            rows_m.append(row)
    m_df = pd.DataFrame(rows_m)

    fig, axes = plt.subplots(1, 2, figsize=(16.0, 6.8), sharey=True)
    y_idx = np.arange(len(m_df))
    stage_colors = {
        "Stage07_Baseline": "#969696",
        "Stage08_RandomForest": "#6baed6",
        "Stage09_MultiModel": "#fd8d3c",
        "Stage10_FeatureEng": "#74c476",
        "Stage11_Tuning": "#006d2c",
    }
    colors = [stage_colors[s] for s in m_df["stage"]]
    axes[0].barh(y_idx, m_df["mean6_cv_r2"], color=colors, edgecolor="black", linewidth=0.5)
    axes[0].set_yticks(y_idx)
    axes[0].set_yticklabels(m_df["label"])
    axes[0].invert_yaxis()
    axes[0].set_xlabel("6-Metal Mean 5-Fold CV R² (Higher Is Better)")
    axes[0].set_title("CV R² Progression Across Research Stages")
    axes[0].set_xlim(0.15, 0.44)
    for i, v in enumerate(m_df["mean6_cv_r2"]):
        axes[0].text(v + 0.003, i, f"{v:.3f}", va="center", fontsize=8)

    axes[1].barh(y_idx, m_df["mean6_cv_mae"], color=colors, edgecolor="black", linewidth=0.5)
    axes[1].set_xlabel("6-Metal Mean 5-Fold CV MAE in mg/kg (Lower Is Better)")
    axes[1].set_title("CV MAE Progression Across Research Stages")
    axes[1].set_xlim(18.5, 24.0)
    for i, v in enumerate(m_df["mean6_cv_mae"]):
        axes[1].text(v + 0.08, i, f"{v:.2f}", va="center", fontsize=8)

    fig.suptitle("Stage 12 Cross-Stage Benchmark Progression: Stages 7 → 8 → 9 → 10 → 11 (Dev Set Only)", y=1.01)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "01_cross_stage_progression_6metal.png", bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)

    # Plot 2: Performance vs. Stability & Overfitting Trade-Off Scatter
    p_plot = prog_df[prog_df["mean6_cv_r2"] > 0.10].copy()
    p_plot["Stage Group"] = p_plot["stage"].replace({
        "Stage07_Baseline": "Stage 7 Baseline",
        "Stage08_RandomForest": "Stage 8 RF",
        "Stage08_MultiOutput_RF": "Stage 8 MultiOutput RF",
        "Stage09_MultiModel": "Stage 9 Untuned (FE0)",
        "Stage10_FeatureEng": "Stage 10 FE (Untuned)",
        "Stage11_Tuning": "Stage 11 Tuned",
    })
    fig, axes = plt.subplots(1, 2, figsize=(15.0, 6.0))
    sns.scatterplot(
        data=p_plot, x="mean6_cv_r2_std", y="mean6_cv_r2",
        hue="Stage Group", style="target_transform", s=85, alpha=0.88, edgecolor="black", ax=axes[0],
    )
    axes[0].invert_xaxis()
    axes[0].set_title("Performance vs. Cross-Fold Stability\n(Top-Right = Higher R², Lower Fold SD)")
    axes[0].set_xlabel("6-Metal Mean Fold SD of CV R² (inverted → lower SD is right)")
    axes[0].set_ylabel("6-Metal Mean CV R²")

    sns.scatterplot(
        data=p_plot, x="mean6_overfit_gap", y="mean6_cv_r2",
        hue="Stage Group", style="target_transform", s=85, alpha=0.88, edgecolor="black", ax=axes[1], legend=False,
    )
    axes[1].invert_xaxis()
    axes[1].set_title("Performance vs. Generalization Overfit Gap\n(Top-Right = Higher R², Tighter Train–CV Gap)")
    axes[1].set_xlabel("Mean Train R² − CV R² Overfit Gap (inverted → tighter is right)")
    axes[1].set_ylabel("6-Metal Mean CV R²")

    # Annotate key Stage 11 leaders on panel 2 with clean staggered offsets
    label_offsets = {
        "ExtraTrees_Raw": (-68, 8),
        "Huber_Raw": (-58, 4),
        "Ridge_Raw": (-60, -10),
        "Huber_Log1p": (-75, -18),
        "RandomForest_Raw": (-82, 6),
        "GradientBoosting_Raw": (-96, -14),
    }
    for _, r in p_plot[(p_plot["stage"] == "Stage11_Tuning") & (p_plot["feature_config"] == "FE1b_Prune_Coords_And_LandUse") &
                       (p_plot["model_name"].isin(label_offsets.keys()))].iterrows():
        dx, dy = label_offsets[r["model_name"]]
        axes[1].annotate(
            r["model_name"],
            (r["mean6_overfit_gap"], r["mean6_cv_r2"]),
            textcoords="offset points",
            xytext=(dx, dy),
            fontsize=7.5,
            arrowprops=dict(arrowstyle="-", color="#555555", lw=0.7),
        )

    fig.suptitle("Stage 12 Trade-Off Analysis: Accuracy vs. Fold Stability & Overfitting Across All Experiments", y=1.02)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "02_performance_vs_stability_scatter.png", bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)

    # Plot 3: Per-Metal Comparison Across Top Diverse Tuned Models + Baselines (with ±1 SD)
    selected_bars = [
        ("Stage07_Baseline", "F_full_primary", "LinearRegression_Raw", "S7 OLS Raw"),
        ("Stage08_RandomForest", "F_full_primary", "RF_Leaf5_Sqrt_Raw", "S8 RF Anchor"),
        ("Stage11_Tuning", "FE1b_Prune_Coords_And_LandUse", "Ridge_Raw", "S11 Ridge (FE1b)"),
        ("Stage11_Tuning", "FE1b_Prune_Coords_And_LandUse", "Huber_Log1p", "S11 Huber Log1p (FE1b)"),
        ("Stage11_Tuning", "FE1b_Prune_Coords_And_LandUse", "ExtraTrees_Raw", "S11 ExtraTrees (FE1b)"),
        ("Stage11_Tuning", "FE8_Pruned_SoilRegion_Plus_Chem", "ExtraTrees_Raw", "S11 ExtraTrees (FE8)"),
        ("Stage11_Tuning", "FE0_Baseline_F_full", "RandomForest_Raw", "S11 RF (FE0)"),
        ("Stage11_Tuning", "FE1b_Prune_Coords_And_LandUse", "GradientBoosting_Raw", "S11 GradBoost (FE1b)"),
        ("Stage11_Tuning", "FE1b_Prune_Coords_And_LandUse", "SVR_RBF_Log1p", "S11 SVR_RBF Log1p (FE1b)"),
    ]
    bar_rows = []
    for st, fc, mn, lbl in selected_bars:
        sub = master[(master["stage"] == st) & (master["feature_config"] == fc) & (master["model_name"] == mn)]
        if st == "Stage11_Tuning":
            sub = sub[sub["tuning_status"] == "Tuned"]
        sub = sub.copy()
        sub["short_label"] = lbl
        bar_rows.append(sub)
    b_df = pd.concat(bar_rows, ignore_index=True)

    fig, axes = plt.subplots(2, 4, figsize=(18.0, 9.2))
    axes = axes.ravel()
    lbl_order = [x[3] for x in selected_bars]
    pal = sns.color_palette("viridis", n_colors=len(lbl_order))
    for ax, sym in zip(axes[:7], METAL_ORDER):
        sub = b_df[b_df["symbol"] == sym].set_index("short_label").reindex(lbl_order).reset_index()
        x_pos = np.arange(len(sub))
        ax.bar(x_pos, sub["cv_r2_mean"], yerr=sub["cv_r2_std"], capsize=3, color=pal, edgecolor="black", linewidth=0.5, alpha=0.9)
        ax.axhline(0.0, color="black", linewidth=0.8)
        ax.set_title(f"{sym}: 5-Fold CV R² (±1 SD)")
        ax.set_xticks(x_pos)
        ax.set_xticklabels(sub["short_label"], rotation=38, ha="right", fontsize=7.5)
        ax.set_ylabel("CV R²")
    axes[7].axis("off")
    axes[7].text(
        0.05, 0.5,
        "Per-Metal Insights (Stages 7–11):\n\n"
        "• Ni & Pb reach R² ≈ 0.53–0.55\n  across multiple families.\n"
        "• Cr peaks with RF_Raw (FE0)\n  at 0.413, while SVR_RBF_Log1p\n  & Huber_Log1p lead Cr MAE.\n"
        "• FE8 (Soil Chem) lifts ExtraTrees\n  on Ni (0.551), Cu (0.384),\n  and Zn (0.345).\n"
        "• As remains < 0 across ALL\n  baselines, FE sets & tuned models.",
        fontsize=9.2, va="center",
        bbox=dict(boxstyle="round,pad=0.6", facecolor="#f7f7f7", edgecolor="#cccccc"),
    )
    fig.suptitle("Stage 12 Metal-by-Metal CV R² (±1 Fold SD): Stage 7/8 Anchors vs. Stage 11 Tuned Leaders", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(FIG_DIR / "03_per_metal_top_models_comparison.png", bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)

    # Plot 4: OOF Residual Correlation Heatmap + Per-Fold Stability Across Folds 1-5
    fig, axes = plt.subplots(1, 2, figsize=(16.5, 6.6))
    sns.heatmap(
        resid_corr, annot=True, fmt=".3f", cmap="YlOrRd", vmin=0.965, vmax=1.000,
        linewidths=0.5, cbar_kws={"label": "Mean 6-Metal OOF Residual Correlation"}, ax=axes[0],
    )
    axes[0].set_title("OOF Residual Correlation Among Tuned Families (FE1b)\n(Lower Correlation = Higher Ensemble Complementarity)")

    # Right panel: Fold-by-fold R2 for Cr and Cd (most fold-variable predictive metals) comparing Tuned vs Untuned
    f_sub = all_folds[
        (all_folds["symbol"].isin(["Cr", "Cd"]))
        & (
            ((all_folds["stage"] == "Stage08_RF") & (all_folds["model_name"] == "RF_Default_Raw"))
            | ((all_folds["stage"] == "Stage09_MultiModel") & (all_folds["model_name"] == "GradientBoosting_Raw"))
            | ((all_folds["stage"] == "Stage11_Tuning") & (all_folds["fe_config"] == "FE1b_Prune_Coords_And_LandUse") &
               (all_folds["model_name"].isin(["ExtraTrees_Raw", "GradientBoosting_Raw", "Huber_Log1p"])))
        )
    ].copy()
    f_sub["Series"] = f_sub["stage"].replace({"Stage08_RF": "S8", "Stage09_MultiModel": "S9", "Stage11_Tuning": "S11"}) + ": " + f_sub["model_name"]
    f_sub["Metal_Fold"] = f_sub["symbol"] + " F" + f_sub["fold"].astype(str)
    sns.lineplot(data=f_sub, x="fold", y="r2", hue="Series", style="symbol", markers=True, linewidth=2.0, ax=axes[1])
    axes[1].axhline(0.0, color="crimson", linestyle="--", linewidth=1.0)
    axes[1].set_xticks([1, 2, 3, 4, 5])
    axes[1].set_xlabel("CV Fold Index (StratifiedKFold, random_state=42)")
    axes[1].set_ylabel("Validation Fold R²")
    axes[1].set_title("Fold-by-Fold Stability on Volatile Metals (Cr & Cd)\n(S11 Tuning Eliminates Negative Fold Collapses)")
    axes[1].legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=7.8)

    fig.suptitle("Stage 12 Ensemble Complementarity & Fold-Level Inconsistency Diagnostics (Dev Set Only)", y=1.01)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "04_oof_residual_correlation_and_fold_stability.png", bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def main() -> None:
    checks = verify_upstream_unchanged()
    print("Upstream SHA-256 verified unmodified:", checks)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    nested_df = pd.read_csv(EXP_DIR / "stage11_hyperparameter_tuning" / "nested_cv_verification.csv")

    master = build_consolidated_table()
    prog_df = build_stage_progression_summary(master, nested_df)
    all_folds, diag_df = build_fold_inconsistency_diagnostics()
    top_metal_df = build_per_metal_top_candidates(master)
    resid_corr = compute_oof_residual_correlations()

    master.to_csv(OUT_DIR / "master_all_experiments_table.csv", index=False)
    prog_df.to_csv(OUT_DIR / "stage_progression_6metal_summary.csv", index=False)
    diag_df.to_csv(OUT_DIR / "fold_inconsistency_diagnostics.csv", index=False)
    top_metal_df.to_csv(OUT_DIR / "per_metal_top_candidates.csv", index=False)
    resid_corr.to_csv(OUT_DIR / "oof_residual_correlations.csv")

    generate_plots(prog_df, master, all_folds, resid_corr)

    # Document selection criteria & recommended ensemble pool for Stage 13
    recommendations = {
        "stage": "Stage 12: Comprehensive Model Comparison",
        "data_used": "Development 5-fold StratifiedKFold CV (train_dev.csv, n=313) ONLY; test_holdout.csv untouched.",
        "selection_criteria": [
            "1. Predictive performance across 6 predictive metals (mean CV R2, RMSE, MAE, MedAE, Spearman rho) without relying on a single metric.",
            "2. Fold-to-fold stability (low CV R2 SD across 5 folds, zero negative-R2 fold collapses on predictive metals).",
            "3. Low overfitting gap (Train R2 - CV R2 <= ~0.13) verified by Stage 11 5x4 Nested CV.",
            "4. Architectural & error-scale diversity (lowest OOF residual correlations across randomized trees, robust/regularized linear models, boosted trees, and RBF kernel SVR; combining Raw + Log1p formulations).",
            "5. Parsimony & scientific interpretability (preferring FE1b / FE8 over noisy coordinate/land_use features).",
        ],
        "recommended_ensemble_pool_stage13": {
            "core_diverse_base_learners_FE1b": [
                {"model": "ExtraTrees_Raw", "role": "Primary nonlinear randomized-tree anchor (highest 6-metal R2=0.4051, RMSE=29.44, low overfit gap=0.0784)."},
                {"model": "ExtraTrees_Log1p", "role": "Log-scale tree anchor (MAE=19.89, strong Cd/Zn/Cu performance, verified +0.0070 Nested CV gain)."},
                {"model": "Huber_Log1p", "role": "Outlier-robust log-linear anchor (lowest 6-metal MAE=19.77, tightest overfit gap=0.0237, strong Pb/Cr/Ni)."},
                {"model": "Huber_Raw_or_Ridge_Raw", "role": "Raw-scale regularized linear anchor (Huber_Raw R2=0.3978, Spearman=0.6169; Ridge_Raw R2=0.3969, Nested=0.3946)."},
                {"model": "GradientBoosting_Raw", "role": "Regularized shallow boosting anchor (+0.0764 Nested CV gain, lowest residual correlation with ExtraTrees=0.978)."},
                {"model": "XGBoost_Raw", "role": "Regularized L1/L2 gradient boosting anchor (R2=0.3879, lowest residual correlation with ExtraTrees=0.976)."},
                {"model": "SVR_RBF_Log1p", "role": "Smooth RBF kernel anchor (MAE=19.79, #1 Cr MAE=44.02, lowest residual correlation with ExtraTrees_Raw=0.972)."},
            ],
            "metal_specific_additions": {
                "Cr": "Include tuned RandomForest_Raw (FE0_Baseline_F_full, R2=0.4133) alongside SVR_RBF_Log1p & Huber_Log1p.",
                "Ni_Zn_Cu": "Include tuned ExtraTrees_Raw / ExtraTrees_Log1p on FE8_Pruned_SoilRegion_Plus_Chem (Ni=0.5508, Zn=0.3451, Cu=0.3835).",
            },
            "excluded_from_ensemble_pool": [
                "DecisionTree_Default / Shallow_d4 (severe variance / negative R2)",
                "KNN_Raw / Log1p (train R2=1.000, distance dilution)",
                "Untuned GradientBoosting / HistGradientBoosting / RF_Default (high overfit gaps 0.45-0.60)",
                "Arsenic (As) models for deployment claiming skill: As remains below Dummy_Mean across every paradigm (report transparently).",
            ],
        },
        "expected_ensemble_behavior_hypothesis": (
            "Pairwise OOF residual correlations across diverse tuned models remain high (0.972-0.989) because ~45-80% of variance "
            "is unmeasured within-region point-source variability; therefore Stage 13 ensembles should be rigorously tested against "
            "the best single tuned model per metal rather than assumed to outperform automatically."
        ),
    }
    with open(OUT_DIR / "ensemble_candidate_recommendations.json", "w", encoding="utf-8") as f:
        json.dump(recommendations, f, indent=2)

    verify_upstream_unchanged()

    print("\n=== STAGE 12 TOP 15 CONFIGS (6-METAL MEAN CV R2) ===")
    print(prog_df.head(15)[["stage", "feature_config", "model_name", "tuning_status", "mean6_cv_r2", "mean6_cv_r2_std", "mean6_cv_mae", "mean6_cv_rmse", "mean6_overfit_gap", "mean6_nested_cv_r2"]].to_string(index=False))
    print("\n=== STAGE 12 COMPLETED SUCCESSFULLY ===")


if __name__ == "__main__":
    main()
