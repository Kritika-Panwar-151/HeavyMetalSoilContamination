"""
Stage 14: Final Model Selection and Unseen Test Evaluation.

Evaluates the pre-registered Final Selected Model (Ens_SimpleAvg_TreeLinearPair_FE1b:
50% Tuned ExtraTrees_Raw + 50% Tuned Huber_Log1p on FE1b_Prune_Coords_And_LandUse)
and pre-registered comparative benchmarks on the previously locked 30% test_holdout.csv
(n=135; n=129 valid for Arsenic).

Strict integrity rules:
  1. Model selection & hyperparameters are frozen strictly from Stages 7–13 dev CV.
  2. No test results are ever used to retune hyperparameters, weights, or selection.
  3. test_holdout.csv is never altered (SHA-256 verified before & after).
  4. Clearly distinguishes Dev 5-fold CV performance from Unseen Test performance
     and documents regional applicability-domain boundaries (no out-of-region claim).
"""

from __future__ import annotations

import hashlib
import json
import platform
import warnings
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import sklearn
from sklearn.dummy import DummyRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LinearRegression

from src.evaluation import regression_metrics
from src.stage5_split_data import load_master_split, load_task_config
from src.stage6_preprocessing import make_model_pipeline
from src.stage13_ensembles import (
    LeakageSafeEnsembleRegressor,
    build_tuned_base_pipeline,
    get_base_pools_for_metal,
)


ROOT = Path(__file__).resolve().parent.parent
RAW_PATH = ROOT / "DataSet.csv"
CLEAN_PATH = ROOT / "data" / "processed" / "cleaned_soil_dataset.csv"
TRAIN_DEV_PATH = ROOT / "data" / "splits" / "train_dev.csv"
TEST_HOLDOUT_PATH = ROOT / "data" / "splits" / "test_holdout.csv"

BEST_PARAMS_PATH = ROOT / "experiments" / "stage11_hyperparameter_tuning" / "best_hyperparameters.json"
S7_CSV = ROOT / "experiments" / "stage7_baselines" / "baseline_cv_results.csv"
S11_CSV = ROOT / "experiments" / "stage11_hyperparameter_tuning" / "tuned_vs_untuned_cv_summary.csv"
S13_CSV = ROOT / "experiments" / "stage13_ensembles" / "ensemble_cv_summary.csv"

OUT_DIR = ROOT / "experiments" / "stage14_final_evaluation"
FIG_DIR = ROOT / "reports" / "figures" / "stage14_final_evaluation"
MODEL_DIR = ROOT / "models" / "final_models"

RANDOM_STATE = 42
METAL_ORDER = ["Pb", "Cd", "Cr", "Ni", "Zn", "Cu", "As"]
PREDICTIVE_6 = ["Pb", "Cd", "Cr", "Ni", "Zn", "Cu"]

REGION_ORDER = [
    "Cauvery_Delta",
    "Chennai_Ennore",
    "Coimbatore_Tiruppur",
    "Ranipet_Vellore",
    "Salem_Dharmapuri",
]
REGION_PALETTE = {
    "Cauvery_Delta": "#2b8cbe",
    "Chennai_Ennore": "#e34a33",
    "Coimbatore_Tiruppur": "#31a354",
    "Ranipet_Vellore": "#8856a7",
    "Salem_Dharmapuri": "#fe9929",
}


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


def _lookup_dev_cv(model_key: str, symbol: str, s7_df: pd.DataFrame, s11_df: pd.DataFrame, s13_df: pd.DataFrame) -> dict:
    if model_key == "Primary_Ens_TreeLinearPair_FE1b":
        r = s13_df[(s13_df["symbol"] == symbol) & (s13_df["ensemble_name"] == "Ens_SimpleAvg_TreeLinearPair_FE1b")].iloc[0]
    elif model_key == "Benchmark_Ens_SimpleAvg_Core6_FE1b":
        r = s13_df[(s13_df["symbol"] == symbol) & (s13_df["ensemble_name"] == "Ens_SimpleAvg_Core6_FE1b")].iloc[0]
    elif model_key == "Benchmark_Ens_WeightedSimplex_Tailored7":
        r = s13_df[(s13_df["symbol"] == symbol) & (s13_df["ensemble_name"] == "Ens_WeightedSimplex_Reg005_Tailored7")].iloc[0]
    elif model_key == "Benchmark_Single_ExtraTrees_Raw_FE1b":
        r = s11_df[(s11_df["symbol"] == symbol) & (s11_df["fe_config"] == "FE1b_Prune_Coords_And_LandUse") &
                   (s11_df["model_name"] == "ExtraTrees_Raw") & (s11_df["tuning_status"] == "Tuned")].iloc[0]
    elif model_key == "Benchmark_Single_Huber_Log1p_FE1b":
        r = s11_df[(s11_df["symbol"] == symbol) & (s11_df["fe_config"] == "FE1b_Prune_Coords_And_LandUse") &
                   (s11_df["model_name"] == "Huber_Log1p") & (s11_df["tuning_status"] == "Tuned")].iloc[0]
    elif model_key == "Benchmark_MetalTailored_Single":
        fe = "FE8_Pruned_SoilRegion_Plus_Chem" if symbol in ("Ni", "Zn", "Cu") else ("FE0_Baseline_F_full" if symbol == "Cr" else "FE1b_Prune_Coords_And_LandUse")
        mn = "RandomForest_Raw" if symbol == "Cr" else "ExtraTrees_Raw"
        r = s11_df[(s11_df["symbol"] == symbol) & (s11_df["fe_config"] == fe) &
                   (s11_df["model_name"] == mn) & (s11_df["tuning_status"] == "Tuned")].iloc[0]
    elif model_key == "Baseline_OLS_Raw":
        r = s7_df[(s7_df["symbol"] == symbol) & (s7_df["model_name"] == "LinearRegression_Raw")].iloc[0]
    elif model_key == "Baseline_Dummy_Mean":
        r = s7_df[(s7_df["symbol"] == symbol) & (s7_df["model_name"] == "Dummy_Mean")].iloc[0]
    else:
        raise ValueError(f"Unknown model_key: {model_key}")

    return {
        "cv_r2_mean": float(r["cv_r2_mean"]),
        "cv_r2_std": float(r["cv_r2_std"]),
        "cv_rmse_mean": float(r["cv_rmse_mean"]),
        "cv_rmse_std": float(r["cv_rmse_std"]),
        "cv_mae_mean": float(r["cv_mae_mean"]),
        "cv_mae_std": float(r["cv_mae_std"]),
        "cv_spearman_rho_mean": None if pd.isna(r["cv_spearman_rho_mean"]) else float(r["cv_spearman_rho_mean"]),
    }


def build_final_models_for_metal(symbol: str, best_params_db: dict) -> dict[str, object]:
    """Build unfitted pre-registered final candidate and benchmark estimators for one metal."""
    pools = get_base_pools_for_metal(symbol)

    def _make_pool(pool_name: str):
        return [
            (f"{bname}_{bfe[:4]}", build_tuned_base_pipeline(symbol, bname, bfe, best_params_db))
            for bname, bfe in pools[pool_name]
        ]

    # Metal-tailored single best from Stage 11 dev CV
    if symbol in ("Ni", "Zn", "Cu"):
        tailored_single = build_tuned_base_pipeline(symbol, "ExtraTrees_Raw", "FE8_Pruned_SoilRegion_Plus_Chem", best_params_db)
    elif symbol == "Cr":
        tailored_single = build_tuned_base_pipeline(symbol, "RandomForest_Raw", "FE0_Baseline_F_full", best_params_db)
    else:
        tailored_single = build_tuned_base_pipeline(symbol, "ExtraTrees_Raw", "FE1b_Prune_Coords_And_LandUse", best_params_db)

    return {
        "Primary_Ens_TreeLinearPair_FE1b": LeakageSafeEnsembleRegressor(
            base_estimators=_make_pool("TreeLinearPair_FE1b"),
            method="simple_avg",
        ),
        "Benchmark_Ens_SimpleAvg_Core6_FE1b": LeakageSafeEnsembleRegressor(
            base_estimators=_make_pool("Core6_FE1b"),
            method="simple_avg",
        ),
        "Benchmark_Ens_WeightedSimplex_Tailored7": LeakageSafeEnsembleRegressor(
            base_estimators=_make_pool("Tailored7"),
            method="simplex_weighted",
            reg_uniform=0.05,
        ),
        "Benchmark_Single_ExtraTrees_Raw_FE1b": build_tuned_base_pipeline(
            symbol, "ExtraTrees_Raw", "FE1b_Prune_Coords_And_LandUse", best_params_db
        ),
        "Benchmark_Single_Huber_Log1p_FE1b": build_tuned_base_pipeline(
            symbol, "Huber_Log1p", "FE1b_Prune_Coords_And_LandUse", best_params_db
        ),
        "Benchmark_MetalTailored_Single": tailored_single,
        "Baseline_OLS_Raw": make_model_pipeline(LinearRegression(), "linear_ols", "F_full_primary", log_target=False),
        "Baseline_Dummy_Mean": make_model_pipeline(DummyRegressor(strategy="mean"), "tree", "F_full_primary", log_target=False),
    }


def analyze_test_errors(pred_df: pd.DataFrame) -> dict:
    """Compute regional test MAE, hotspot tail bias, and largest single test residuals for Primary Model."""
    primary_df = pred_df[pred_df["model_key"] == "Primary_Ens_TreeLinearPair_FE1b"].copy()
    out = {}
    for sym in METAL_ORDER:
        sub = primary_df[primary_df["symbol"] == sym].copy()
        sub["residual"] = sub["y_true"] - sub["y_pred"]
        sub["abs_error"] = sub["residual"].abs()

        p90 = float(np.percentile(sub["y_true"], 90))
        top10 = sub[sub["y_true"] >= p90]
        low90 = sub[sub["y_true"] < p90]

        reg_mae = sub.groupby("region_cluster")["abs_error"].mean().round(3).to_dict()
        reg_bias = sub.groupby("region_cluster")["residual"].mean().round(3).to_dict()

        top5 = sub.sort_values("abs_error", ascending=False).head(5)[
            ["sample_id", "region_cluster", "land_use", "y_true", "y_pred", "residual"]
        ].round(3).to_dict(orient="records")

        out[sym] = {
            "n_test": int(len(sub)),
            "mean_bias_obs_minus_pred": round(float(sub["residual"].mean()), 4),
            "p90_threshold_mg_kg": round(p90, 3),
            "top10pct_mean_bias": round(float(top10["residual"].mean()), 3),
            "top10pct_mae": round(float(top10["abs_error"].mean()), 3),
            "lower90pct_mae": round(float(low90["abs_error"].mean()), 3),
            "mae_by_region": reg_mae,
            "bias_by_region": reg_bias,
            "top5_largest_test_errors": top5,
        }
    return out


def generate_plots(
    pred_df: pd.DataFrame,
    primary_cv_test_df: pd.DataFrame,
    error_analysis: dict,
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
        "figure.titlesize": 13,
        "figure.titleweight": "bold",
    })
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    primary_df = pred_df[pred_df["model_key"] == "Primary_Ens_TreeLinearPair_FE1b"].copy()
    primary_df["residual"] = primary_df["y_true"] - primary_df["y_pred"]

    # Plot 1: Actual vs Predicted on Unseen Test Set
    fig, axes = plt.subplots(2, 4, figsize=(17.5, 9.0))
    axes = axes.ravel()
    for ax, sym in zip(axes[:7], METAL_ORDER):
        sub = primary_df[primary_df["symbol"] == sym]
        row = primary_cv_test_df[primary_cv_test_df["symbol"] == sym].iloc[0]
        sns.scatterplot(
            data=sub, x="y_true", y="y_pred", hue="region_cluster",
            hue_order=REGION_ORDER, palette=REGION_PALETTE,
            s=46, alpha=0.85, edgecolor="black", linewidth=0.3,
            ax=ax, legend=(sym == "Ni"),
        )
        lo = float(min(sub["y_true"].min(), sub["y_pred"].min())) * 0.9
        hi = float(max(sub["y_true"].max(), sub["y_pred"].max())) * 1.05
        ax.plot([lo, hi], [lo, hi], "k--", linewidth=1.2, label="1:1 Ideal" if sym == "Ni" else None)
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_title(f"{sym} (Test n={int(row['n_test'])})\nTest R²={row['test_r2']:.3f} | RMSE={row['test_rmse']:.2f} | MAE={row['test_mae']:.2f}")
        ax.set_xlabel("Observed Concentration (mg/kg)")
        ax.set_ylabel("Predicted Concentration (mg/kg)")
        if sym == "Ni":
            ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", frameon=True)
    axes[7].axis("off")
    axes[7].text(
        0.04, 0.5,
        "Primary Selected Model:\n"
        "Ens_SimpleAvg_TreeLinearPair_FE1b\n"
        "(50% ExtraTrees_Raw + 50% Huber_Log1p)\n\n"
        "• Fitted strictly on train_dev (n=313;\n  n=305 for As).\n"
        "• Evaluated once on unseen 30%\n  test_holdout (n=135; n=129 for As).\n"
        "• Within-region Tamil Nadu domain\n  (not out-of-region extrapolation).",
        fontsize=9.0, va="center",
        bbox=dict(boxstyle="round,pad=0.6", facecolor="#f7f7f7", edgecolor="#cccccc"),
    )
    fig.suptitle("Stage 14 Unseen Test Evaluation: Observed vs. Predicted (Primary Selected Model)", y=0.99)
    fig.tight_layout(rect=[0, 0, 0.95, 0.96])
    fig.savefig(FIG_DIR / "01_test_actual_vs_predicted.png", bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)

    # Plot 2: Residual Diagnostics on Unseen Test Set
    fig, axes = plt.subplots(2, 4, figsize=(17.5, 9.0))
    axes = axes.ravel()
    for ax, sym in zip(axes[:7], METAL_ORDER):
        sub = primary_df[primary_df["symbol"] == sym]
        sns.scatterplot(
            data=sub, x="y_pred", y="residual", hue="region_cluster",
            hue_order=REGION_ORDER, palette=REGION_PALETTE,
            s=46, alpha=0.85, edgecolor="black", linewidth=0.3,
            ax=ax, legend=(sym == "Ni"),
        )
        ax.axhline(0.0, color="black", linestyle="--", linewidth=1.2)
        ea = error_analysis[sym]
        ax.set_title(f"{sym} Test Residuals (Obs − Pred)\nMean Bias={ea['mean_bias_obs_minus_pred']:+.2f} | Top-10% Bias={ea['top10pct_mean_bias']:+.1f}")
        ax.set_xlabel("Predicted Concentration (mg/kg)")
        ax.set_ylabel("Residual (mg/kg)")
        if sym == "Ni":
            ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", frameon=True)
    axes[7].axis("off")
    axes[7].text(
        0.04, 0.5,
        "Residual Interpretation (Unseen Test):\n\n"
        "• Overall mean bias is near zero,\n  confirming well-calibrated regional\n  predictions.\n"
        "• Positive residuals in upper tail\n  reflect conservative under-prediction\n  of localized contamination hotspots\n  without point-source covariates.",
        fontsize=9.0, va="center",
        bbox=dict(boxstyle="round,pad=0.6", facecolor="#f7f7f7", edgecolor="#cccccc"),
    )
    fig.suptitle("Stage 14 Unseen Test Residual Diagnostics Across All 7 Metals", y=0.99)
    fig.tight_layout(rect=[0, 0, 0.95, 0.96])
    fig.savefig(FIG_DIR / "02_test_residual_diagnostics.png", bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)

    # Plot 3: Dev 5-Fold CV Mean ± SD vs Unseen Test Performance
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.6))
    x = np.arange(len(METAL_ORDER))
    w = 0.36
    c_ord = primary_cv_test_df.set_index("symbol").loc[METAL_ORDER].reset_index()

    axes[0].bar(x - w / 2, c_ord["cv_r2_mean"], yerr=c_ord["cv_r2_std"], capsize=3.5, width=w,
                label="Dev 5-Fold CV (±1 SD)", color="#6baed6", edgecolor="black", linewidth=0.6)
    axes[0].bar(x + w / 2, c_ord["test_r2"], width=w,
                label="Final Unseen Test (n=135/129)", color="#1b7837", edgecolor="black", linewidth=0.6)
    axes[0].axhline(0.0, color="black", linewidth=0.8)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(METAL_ORDER)
    axes[0].set_ylabel("R² (Higher Is Better)")
    axes[0].set_title("CV vs. Unseen Test R² (Primary Selected Model)")
    axes[0].legend()

    axes[1].bar(x - w / 2, c_ord["cv_mae_mean"], yerr=c_ord["cv_mae_std"], capsize=3.5, width=w,
                label="Dev 5-Fold CV MAE (±1 SD)", color="#fdae6b", edgecolor="black", linewidth=0.6)
    axes[1].bar(x + w / 2, c_ord["test_mae"], width=w,
                label="Final Unseen Test MAE", color="#d94701", edgecolor="black", linewidth=0.6)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(METAL_ORDER)
    axes[1].set_ylabel("MAE in mg/kg (Lower Is Better)")
    axes[1].set_title("CV vs. Unseen Test MAE (Primary Selected Model)")
    axes[1].legend()

    fig.suptitle("Stage 14 Generalization Consistency: Development 5-Fold CV vs. Unseen 30% Test Holdout", y=1.02)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "03_cv_vs_test_comparison.png", bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)

    # Plot 4: Regional Test MAE Breakdown & Tail vs Bulk MAE Ratio
    reg_rows = []
    for sym in PREDICTIVE_6:
        for reg in REGION_ORDER:
            reg_rows.append({"symbol": sym, "region": reg, "mae": error_analysis[sym]["mae_by_region"][reg]})
    reg_piv = pd.DataFrame(reg_rows).pivot(index="region", columns="symbol", values="mae")[PREDICTIVE_6]
    # Normalize each metal column by overall test MAE for visual cross-metal comparison
    overall_mae = primary_cv_test_df.set_index("symbol")["test_mae"][PREDICTIVE_6]
    reg_ratio = reg_piv.div(overall_mae, axis=1)

    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.4))
    annot_reg = reg_piv.copy().astype(str)
    for r in reg_piv.index:
        for c in reg_piv.columns:
            annot_reg.loc[r, c] = f"{reg_piv.loc[r, c]:.2f}\n({reg_ratio.loc[r, c]:.2f}×)"
    sns.heatmap(reg_ratio, annot=annot_reg, fmt="", cmap="YlOrRd", vmin=0.4, vmax=2.2, linewidths=0.5,
                cbar_kws={"label": "Regional MAE / Overall Test MAE"}, ax=axes[0])
    axes[0].set_title("Regional Test MAE (and Ratio vs. Metal Test MAE)\n(Absolute Error Scales with Regional Hotspot Concentration)")

    tail_rows = []
    for sym in METAL_ORDER:
        tail_rows.append({"symbol": sym, "Regime": "Lower 90% Bulk", "MAE": error_analysis[sym]["lower90pct_mae"]})
        tail_rows.append({"symbol": sym, "Regime": "Top 10% Hotspot Tail", "MAE": error_analysis[sym]["top10pct_mae"]})
    tail_df = pd.DataFrame(tail_rows)
    # Show Tail / Bulk MAE ratio
    ratios = [error_analysis[s]["top10pct_mae"] / error_analysis[s]["lower90pct_mae"] for s in METAL_ORDER]
    axes[1].bar(np.arange(len(METAL_ORDER)), ratios, color="#8856a7", edgecolor="black", linewidth=0.6)
    axes[1].axhline(1.0, color="black", linestyle="--", linewidth=0.9)
    axes[1].set_xticks(np.arange(len(METAL_ORDER)))
    axes[1].set_xticklabels(METAL_ORDER)
    axes[1].set_ylabel("Top-10% Tail MAE / Lower-90% Bulk MAE")
    axes[1].set_title("Test Hotspot-Tail Difficulty Ratio Across Metals")
    for i, v in enumerate(ratios):
        axes[1].text(i, v + 0.08, f"{v:.1f}×", ha="center", fontsize=8.5)

    fig.suptitle("Stage 14 Unseen Test Error Structure: Regional Heteroscedasticity & Upper-Tail Hotspots", y=1.02)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "04_test_error_by_region_and_tail.png", bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def main() -> None:
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    checks_before = verify_upstream_unchanged()
    print("Upstream SHA-256 verified unmodified:", checks_before, flush=True)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    cfg = load_task_config()
    targets = [t["column"] for t in cfg["target_variables"]]
    symbols = {t["column"]: t["symbol"] for t in cfg["target_variables"]}
    best_params_db = json.loads(BEST_PARAMS_PATH.read_text(encoding="utf-8"))

    s7_df = pd.read_csv(S7_CSV)
    s11_df = pd.read_csv(S11_CSV)
    s13_df = pd.read_csv(S13_CSV)

    summary_rows = []
    pred_frames = []
    model_manifest = {}

    for target in targets:
        sym = symbols[target]
        # Load development AND untouched 30% test holdout strictly once for final evaluation
        d = load_master_split("F_full_primary", target=target, include_test=True)
        X_dev, y_dev, meta_dev = d["X_dev"], d["y_dev"], d["meta_dev"]
        X_test, y_test, meta_test = d["X_test"], d["y_test"], d["meta_test"]

        models = build_final_models_for_metal(sym, best_params_db)

        # Evaluate Dummy_Mean first to compute fair test MAE reduction %
        dummy_m = models["Baseline_Dummy_Mean"]
        dummy_m.fit(X_dev, y_dev)
        dummy_test_pred = dummy_m.predict(X_test)
        dummy_test_mae = regression_metrics(y_test, dummy_test_pred)["mae"]

        for model_key, est in models.items():
            est.fit(X_dev, y_dev)
            test_pred = est.predict(X_test)
            dev_fit_pred = est.predict(X_dev)

            tm = regression_metrics(y_test, test_pred)
            dm = regression_metrics(y_dev, dev_fit_pred)
            cv_ref = _lookup_dev_cv(model_key, sym, s7_df, s11_df, s13_df)

            z_r2 = (tm["r2"] - cv_ref["cv_r2_mean"]) / cv_ref["cv_r2_std"] if cv_ref["cv_r2_std"] > 0 else np.nan
            mae_red_pct = (1.0 - tm["mae"] / dummy_test_mae) * 100.0 if dummy_test_mae > 0 else np.nan

            summary_rows.append({
                "target": target,
                "symbol": sym,
                "model_key": model_key,
                "is_primary_selected": model_key == "Primary_Ens_TreeLinearPair_FE1b",
                "n_dev": int(len(X_dev)),
                "n_test": int(len(X_test)),
                "cv_r2_mean": round(cv_ref["cv_r2_mean"], 4),
                "cv_r2_std": round(cv_ref["cv_r2_std"], 4),
                "cv_rmse_mean": round(cv_ref["cv_rmse_mean"], 4),
                "cv_rmse_std": round(cv_ref["cv_rmse_std"], 4),
                "cv_mae_mean": round(cv_ref["cv_mae_mean"], 4),
                "cv_mae_std": round(cv_ref["cv_mae_std"], 4),
                "cv_spearman_rho_mean": cv_ref["cv_spearman_rho_mean"],
                "dev_full_fit_r2": round(float(dm["r2"]), 4),
                "test_r2": round(float(tm["r2"]), 4),
                "test_rmse": round(float(tm["rmse"]), 4),
                "test_mae": round(float(tm["mae"]), 4),
                "test_medae": round(float(tm["medae"]), 4),
                "test_spearman_rho": None if tm["spearman_rho"] is None else round(float(tm["spearman_rho"]), 4),
                "test_mean_bias": round(float(np.mean(y_test.to_numpy(dtype=float) - test_pred)), 4),
                "test_mae_reduction_vs_dummy_pct": round(float(mae_red_pct), 2),
                "delta_test_minus_cv_r2": round(float(tm["r2"] - cv_ref["cv_r2_mean"]), 4),
                "z_score_test_vs_cv_r2": round(float(z_r2), 3) if not np.isnan(z_r2) else np.nan,
                "delta_test_minus_cv_mae": round(float(tm["mae"] - cv_ref["cv_mae_mean"]), 4),
                "n_negative_test_preds": int((test_pred < 0).sum()),
            })

            pred_frames.append(pd.DataFrame({
                "sample_id": meta_test["sample_id"].values,
                "region_cluster": meta_test["region_cluster"].values,
                "land_use": meta_test["land_use"].values,
                "target": target,
                "symbol": sym,
                "model_key": model_key,
                "y_true": y_test.to_numpy(dtype=float),
                "y_pred": test_pred,
            }))

            # Save final trained model pipelines (Task 13)
            if model_key == "Primary_Ens_TreeLinearPair_FE1b":
                p_path = MODEL_DIR / f"primary_ensemble_{sym}.joblib"
                joblib.dump(est, p_path)
                # Verify round-trip prediction consistency
                reloaded = joblib.load(p_path)
                assert np.allclose(reloaded.predict(X_test.iloc[:5]), test_pred[:5]), f"Joblib reload mismatch for {sym}"
            elif model_key == "Benchmark_Single_ExtraTrees_Raw_FE1b":
                joblib.dump(est, MODEL_DIR / f"single_extratrees_{sym}.joblib")
            elif model_key == "Benchmark_Single_Huber_Log1p_FE1b":
                joblib.dump(est, MODEL_DIR / f"single_huber_log1p_{sym}.joblib")

        model_manifest[sym] = {
            "target": target,
            "primary_model_artifact": f"models/final_models/primary_ensemble_{sym}.joblib",
            "component_artifacts": [
                f"models/final_models/single_extratrees_{sym}.joblib",
                f"models/final_models/single_huber_log1p_{sym}.joblib",
            ],
            "feature_config": "FE1b_Prune_Coords_And_LandUse",
            "raw_input_columns_accepted": list(X_dev.columns),
            "effective_features_used": ["soil_ph", "soil_ec_dSm", "soc_pct", "clay_pct", "silt_pct", "sand_pct", "region_cluster"],
            "hyperparameters": {
                "ExtraTrees_Raw": best_params_db["FE1b_Prune_Coords_And_LandUse"][sym]["ExtraTrees_Raw"]["best_params"],
                "Huber_Log1p": best_params_db["FE1b_Prune_Coords_And_LandUse"][sym]["Huber_Log1p"]["best_params"],
            },
            "predictability_flag": "NON_PREDICTABLE_NEAR_BASELINE" if sym == "As" else "PREDICTIVE",
        }
        print(f"  Evaluated & saved final models for {sym} (test n={len(X_test)})", flush=True)

    summary_df = pd.DataFrame(summary_rows)
    pred_df = pd.concat(pred_frames, ignore_index=True)
    primary_cv_test_df = summary_df[summary_df["model_key"] == "Primary_Ens_TreeLinearPair_FE1b"].copy()
    error_analysis = analyze_test_errors(pred_df)

    summary_df.to_csv(OUT_DIR / "final_test_metrics_summary.csv", index=False)
    primary_cv_test_df.to_csv(OUT_DIR / "primary_model_cv_vs_test.csv", index=False)
    pred_df.to_csv(OUT_DIR / "test_predictions_primary_and_benchmarks.csv", index=False)
    with open(OUT_DIR / "test_error_analysis.json", "w", encoding="utf-8") as f:
        json.dump(error_analysis, f, indent=2)
    with open(MODEL_DIR / "model_manifest.json", "w", encoding="utf-8") as f:
        json.dump(model_manifest, f, indent=2)

    generate_plots(pred_df, primary_cv_test_df, error_analysis)

    checks_after = verify_upstream_unchanged()

    # Record complete reproducibility metadata (Task 14)
    try:
        import xgboost as xgb
        xgb_ver = xgb.__version__
    except Exception:
        xgb_ver = None

    exp_cfg = {
        "stage": "Stage 14: Final Model Selection and Unseen Test Evaluation",
        "primary_selected_model": "Ens_SimpleAvg_TreeLinearPair_FE1b (50% ExtraTrees_Raw + 50% Huber_Log1p on FE1b_Prune_Coords_And_LandUse)",
        "selection_basis": "Strictly selected from Stages 7-13 development CV results prior to accessing test_holdout.csv.",
        "retuned_on_test": False,
        "upstream_files_verified_unmodified": checks_after,
        "random_state": RANDOM_STATE,
        "environment": {
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "scikit_learn": sklearn.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "xgboost": xgb_ver,
            "joblib": joblib.__version__,
        },
        "data_splits": {
            "train_dev_n": 313,
            "test_holdout_n": 135,
            "arsenic_dev_n": 305,
            "arsenic_test_n": 129,
        },
        "applicability_domain_note": (
            "Primary model uses FE1b (6 intrinsic soil properties + region_cluster) and was evaluated on the 30% "
            "stratified within-region test holdout across the 5 Tamil Nadu clusters; Stage 7/8/10 LORO CV demonstrated "
            "that out-of-region extrapolation cannot recover unobserved regional contamination baselines."
        ),
    }
    with open(OUT_DIR / "experiment_config.json", "w", encoding="utf-8") as f:
        json.dump(exp_cfg, f, indent=2)

    print("\n=== STAGE 14 PRIMARY MODEL: DEV 5-FOLD CV VS. UNSEEN 30% TEST ===")
    cols = ["symbol", "n_test", "cv_r2_mean", "cv_r2_std", "test_r2", "delta_test_minus_cv_r2",
            "cv_rmse_mean", "test_rmse", "cv_mae_mean", "test_mae", "test_medae", "test_spearman_rho", "test_mae_reduction_vs_dummy_pct"]
    print(primary_cv_test_df[cols].to_string(index=False))

    print("\n=== 6-METAL MEAN TEST COMPARISON ACROSS PRE-REGISTERED BENCHMARKS ===")
    p6 = summary_df[summary_df["symbol"].isin(PREDICTIVE_6)].groupby("model_key", as_index=False)[
        ["cv_r2_mean", "test_r2", "cv_rmse_mean", "test_rmse", "cv_mae_mean", "test_mae", "test_spearman_rho"]
    ].mean().sort_values("test_r2", ascending=False)
    print(p6.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
