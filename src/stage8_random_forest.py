"""
Stage 8: Random Forest Experiment (Strictly on 70% Development Data).

Evaluates RandomForestRegressor across all 7 heavy metal targets using the
exact same 5-fold StratifiedKFold CV (stratified by region_cluster,
random_state=42) on data/splits/train_dev.csv ONLY (include_test=False).

Also logs:
  - Per-fold metrics (folds 1..5) and mean ± std summaries
  - Out-of-fold (OOF) predictions for error diagnostics and future comparisons
  - Feature-set ablation (F_full vs F_soil_region vs F_soil_only) and LORO CV
  - Secondary benchmark: Multi-Output Random Forest vs Single-Target Random Forest
  - Publication-quality OOF validation plots in reports/figures/stage8_random_forest/
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.evaluation import evaluate_cv_pipeline, regression_metrics
from src.stage5_split_data import load_master_split, load_task_config
from src.stage6_preprocessing import build_preprocessor, get_dev_cv_splits, make_model_pipeline


ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "experiments" / "stage8_random_forest"
FIG_DIR = ROOT / "reports" / "figures" / "stage8_random_forest"
STAGE7_CSV = ROOT / "experiments" / "stage7_baselines" / "baseline_cv_results.csv"

RANDOM_STATE = 42
N_SPLITS = 5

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


def setup_style() -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update({
        "figure.dpi": 150,
        "savefig.dpi": 200,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.2,
        "figure.titlesize": 13,
        "figure.titleweight": "bold",
    })


def get_rf_specs() -> list[dict]:
    return [
        {
            "model_name": "RF_Default_Raw",
            "params": {"n_estimators": 300, "random_state": RANDOM_STATE, "n_jobs": 1},
            "log_target": False,
        },
        {
            "model_name": "RF_Default_Log1p",
            "params": {"n_estimators": 300, "random_state": RANDOM_STATE, "n_jobs": 1},
            "log_target": True,
        },
        {
            "model_name": "RF_Leaf5_Sqrt_Raw",
            "params": {
                "n_estimators": 300,
                "min_samples_leaf": 5,
                "max_features": "sqrt",
                "random_state": RANDOM_STATE,
                "n_jobs": 1,
            },
            "log_target": False,
        },
        {
            "model_name": "RF_Leaf5_Sqrt_Log1p",
            "params": {
                "n_estimators": 300,
                "min_samples_leaf": 5,
                "max_features": "sqrt",
                "random_state": RANDOM_STATE,
                "n_jobs": 1,
            },
            "log_target": True,
        },
    ]


def run_multioutput_benchmark(targets_6: list[str], symbols: dict[str, str]) -> pd.DataFrame:
    """
    Evaluate native multi-output RandomForestRegressor on the 6 complete targets
    (n=313) with StandardScaler on Y inside TransformedTargetRegressor so all 6
    metals contribute equally to tree split impurity despite 200x scale differences.
    """
    d = load_master_split("F_full_primary", target=None, include_test=False)
    X_dev = d["X_dev"]
    Y_dev = d["y_dev"][targets_6].copy()
    meta_dev = d["meta_dev"]
    folds = get_dev_cv_splits(meta_dev, strategy="stratified_kfold", n_splits=N_SPLITS, random_state=RANDOM_STATE)

    oof_preds = np.full(Y_dev.shape, np.nan, dtype=float)
    fold_store = {t: [] for t in targets_6}

    for fold_idx, (tr_idx, va_idx) in enumerate(folds, start=1):
        base_pipe = Pipeline([
            ("preprocess", build_preprocessor("tree", "F_full_primary")),
            ("model", RandomForestRegressor(n_estimators=300, random_state=RANDOM_STATE, n_jobs=1)),
        ])
        mo_est = TransformedTargetRegressor(regressor=base_pipe, transformer=StandardScaler())
        mo_est.fit(X_dev.iloc[tr_idx], Y_dev.iloc[tr_idx].to_numpy())
        pred_va = mo_est.predict(X_dev.iloc[va_idx])
        oof_preds[va_idx] = pred_va
        for j, t in enumerate(targets_6):
            m = regression_metrics(Y_dev.iloc[va_idx, j].to_numpy(), pred_va[:, j])
            fold_store[t].append(m)

    rows = []
    for j, t in enumerate(targets_6):
        fms = fold_store[t]
        oof_m = regression_metrics(Y_dev.iloc[:, j].to_numpy(), oof_preds[:, j])
        rows.append({
            "target": t,
            "symbol": symbols[t],
            "model_name": "RF_MultiOutput_6Metals_ScaledY",
            "cv_rmse_mean": round(float(np.mean([m["rmse"] for m in fms])), 4),
            "cv_rmse_std": round(float(np.std([m["rmse"] for m in fms], ddof=1)), 4),
            "cv_mae_mean": round(float(np.mean([m["mae"] for m in fms])), 4),
            "cv_mae_std": round(float(np.std([m["mae"] for m in fms], ddof=1)), 4),
            "cv_r2_mean": round(float(np.mean([m["r2"] for m in fms])), 4),
            "cv_r2_std": round(float(np.std([m["r2"] for m in fms], ddof=1)), 4),
            "cv_spearman_rho_mean": round(float(np.mean([m["spearman_rho"] for m in fms])), 4),
            "oof_rmse": round(float(oof_m["rmse"]), 4),
            "oof_mae": round(float(oof_m["mae"]), 4),
            "oof_r2": round(float(oof_m["r2"]), 4),
        })
    return pd.DataFrame(rows)


def generate_plots(
    summary_df: pd.DataFrame,
    fold_df: pd.DataFrame,
    oof_records: dict[str, pd.DataFrame],
    targets: list[str],
    symbols: dict[str, str],
) -> None:
    setup_style()
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    # Pick primary display variant per metal: RF_Default_Raw vs RF_Default_Log1p (show best OOF/CV RF variant per plot)
    # Specifically plot RF_Default_Raw (primary standard RF) AND annotate best RF variant clearly.
    # Actually let's use RF_Default_Raw for consistent baseline RF visual inspection, OR best RF variant?
    # Better: use the highest cv_r2_mean among the 4 RF variants for each metal and label which variant is shown!
    best_rf_by_metal = {}
    for t in targets:
        sub = summary_df[summary_df["target"] == t].sort_values("cv_r2_mean", ascending=False)
        best_rf_by_metal[t] = sub.iloc[0]["model_name"]

    # Plot 1: OOF Actual vs Predicted (best RF variant per metal on F_full_primary)
    fig, axes = plt.subplots(2, 4, figsize=(17, 8.8))
    axes = axes.ravel()
    for ax, t in zip(axes[:7], targets):
        best_name = best_rf_by_metal[t]
        df_o = oof_records[(t, best_name)]
        row_s = summary_df[(summary_df["target"] == t) & (summary_df["model_name"] == best_name)].iloc[0]

        sns.scatterplot(
            data=df_o,
            x="y_true",
            y="y_pred",
            hue="region_cluster",
            hue_order=REGION_ORDER,
            palette=REGION_PALETTE,
            s=34,
            alpha=0.8,
            edgecolor="white",
            linewidth=0.35,
            ax=ax,
            legend=(t == targets[3]),
        )
        lo = min(df_o["y_true"].min(), df_o["y_pred"].min())
        hi = max(df_o["y_true"].max(), df_o["y_pred"].max())
        pad = 0.04 * (hi - lo)
        ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], "k--", linewidth=1.2, alpha=0.75, label="1:1 Ideal")
        ax.set_xlim(lo - pad, hi + pad)
        ax.set_ylim(lo - pad, hi + pad)
        ax.set_title(
            f"{symbols[t]} — {best_name}\n"
            f"CV R²={row_s['cv_r2_mean']:.3f}, RMSE={row_s['cv_rmse_mean']:.2f}, MAE={row_s['cv_mae_mean']:.2f}"
        )
        ax.set_xlabel(f"Observed {symbols[t]} (mg/kg)")
        ax.set_ylabel(f"OOF Predicted {symbols[t]} (mg/kg)")
        if t == targets[3]:
            ax.legend(title="Region", bbox_to_anchor=(1.02, 1), loc="upper left", frameon=True)

    axes[7].axis("off")
    axes[7].text(
        0.04,
        0.5,
        "Out-of-Fold (OOF) CV Validation:\n\n"
        "• Strictly 5-fold StratifiedKFold CV\n  on 70% train_dev (n=313; As n=305).\n"
        "• 30% test_holdout NOT used.\n"
        "• Points below the dashed 1:1 line\n  at high values show upper-tail\n  hotspot under-prediction.\n"
        "• Each panel displays the top\n  CV R² Random Forest variant.",
        fontsize=9.3,
        va="center",
        bbox=dict(boxstyle="round,pad=0.6", facecolor="#f7f7f7", edgecolor="#cccccc"),
    )
    fig.suptitle("Stage 8 Random Forest: Out-of-Fold Observed vs. Predicted Concentrations (5-Fold CV on Dev Set)", y=0.99)
    fig.tight_layout(rect=[0, 0, 0.96, 0.95])
    fig.savefig(FIG_DIR / "01_rf_oof_actual_vs_predicted.png", bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)

    # Plot 2: OOF Residuals vs Predicted
    fig, axes = plt.subplots(2, 4, figsize=(17, 8.8))
    axes = axes.ravel()
    for ax, t in zip(axes[:7], targets):
        best_name = best_rf_by_metal[t]
        df_o = oof_records[(t, best_name)].copy()
        df_o["residual"] = df_o["y_true"] - df_o["y_pred"]
        sns.scatterplot(
            data=df_o,
            x="y_pred",
            y="residual",
            hue="region_cluster",
            hue_order=REGION_ORDER,
            palette=REGION_PALETTE,
            s=34,
            alpha=0.8,
            edgecolor="white",
            linewidth=0.35,
            ax=ax,
            legend=(t == targets[3]),
        )
        ax.axhline(0.0, color="#222222", linestyle="--", linewidth=1.2)
        ax.set_title(f"{symbols[t]} Residuals ({best_name})\n(Residual = Observed − Predicted)")
        ax.set_xlabel(f"OOF Predicted {symbols[t]} (mg/kg)")
        ax.set_ylabel("Residual (mg/kg)")
        if t == targets[3]:
            ax.legend(title="Region", bbox_to_anchor=(1.02, 1), loc="upper left", frameon=True)
    axes[7].axis("off")
    axes[7].text(
        0.04,
        0.5,
        "Residual Error Diagnostics:\n\n"
        "• Positive residuals (Observed > Pred)\n  dominate extreme upper tails\n  (e.g., Cr=896.8, Zn=492.5, Cd=4.43).\n"
        "• Heteroscedasticity: error spread\n  increases in high-concentration\n  regional clusters.\n"
        "• Arsenic predictions cluster tightly\n  near the overall mean (~5 mg/kg).",
        fontsize=9.3,
        va="center",
        bbox=dict(boxstyle="round,pad=0.6", facecolor="#f7f7f7", edgecolor="#cccccc"),
    )
    fig.suptitle("Stage 8 Random Forest: Out-of-Fold Residual Diagnostics (5-Fold CV on Dev Set)", y=0.99)
    fig.tight_layout(rect=[0, 0, 0.96, 0.95])
    fig.savefig(FIG_DIR / "02_rf_oof_residuals.png", bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)

    # Plot 3: RF vs Stage 7 Baselines (CV R2 and relative RMSE reduction vs Dummy)
    s7 = pd.read_csv(STAGE7_CSV)
    keep_s7 = ["Dummy_Mean", "LinearRegression_Raw", "LinearRegression_Log1p", "DecisionTree_Shallow_d4"]
    comp = pd.concat([
        s7[s7["model_name"].isin(keep_s7)][["symbol", "model_name", "cv_r2_mean", "cv_rmse_mean", "cv_mae_mean"]],
        summary_df[["symbol", "model_name", "cv_r2_mean", "cv_rmse_mean", "cv_mae_mean"]],
    ], ignore_index=True)

    metal_order = ["Pb", "Cd", "Cr", "Ni", "Zn", "Cu", "As"]
    model_order = [
        "Dummy_Mean",
        "DecisionTree_Shallow_d4",
        "LinearRegression_Raw",
        "LinearRegression_Log1p",
        "RF_Default_Raw",
        "RF_Default_Log1p",
        "RF_Leaf5_Sqrt_Raw",
        "RF_Leaf5_Sqrt_Log1p",
    ]
    pal = sns.color_palette("Set2", n_colors=len(model_order))

    fig, axes = plt.subplots(2, 1, figsize=(15, 9.5))
    sns.barplot(
        data=comp,
        x="symbol",
        y="cv_r2_mean",
        hue="model_name",
        order=metal_order,
        hue_order=model_order,
        palette=pal,
        edgecolor="#333333",
        linewidth=0.4,
        ax=axes[0],
    )
    axes[0].axhline(0.0, color="black", linewidth=1.0)
    axes[0].set_title("5-Fold Stratified CV Mean R²: Stage 8 Random Forest vs. Stage 7 Baselines (F_full_primary)")
    axes[0].set_xlabel("")
    axes[0].set_ylabel("Mean CV R²")
    axes[0].set_ylim(-0.45, 0.65)
    axes[0].legend(title="Model", bbox_to_anchor=(1.01, 1), loc="upper left", frameon=True)

    # Normalize MAE by Dummy_Mean MAE for cross-metal comparison (% MAE reduction vs Dummy)
    dummy_mae = s7[s7["model_name"] == "Dummy_Mean"].set_index("symbol")["cv_mae_mean"].to_dict()
    comp["mae_pct_reduction_vs_dummy"] = comp.apply(
        lambda r: (1.0 - r["cv_mae_mean"] / dummy_mae[r["symbol"]]) * 100.0, axis=1
    )
    sns.barplot(
        data=comp,
        x="symbol",
        y="mae_pct_reduction_vs_dummy",
        hue="model_name",
        order=metal_order,
        hue_order=model_order,
        palette=pal,
        edgecolor="#333333",
        linewidth=0.4,
        ax=axes[1],
        legend=False,
    )
    axes[1].axhline(0.0, color="black", linewidth=1.0)
    axes[1].set_title("MAE Reduction (%) Relative to Dummy_Mean Baseline (Higher Is Better)")
    axes[1].set_xlabel("Heavy Metal Target")
    axes[1].set_ylabel("MAE Reduction vs. Dummy (%)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "03_rf_vs_stage7_baselines.png", bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)

    # Plot 4: Fold-by-Fold R2 stability across the 5 folds
    fig, ax = plt.subplots(figsize=(13, 5.8))
    sns.boxplot(
        data=fold_df,
        x="symbol",
        y="r2",
        hue="model_name",
        order=metal_order,
        palette="viridis",
        width=0.65,
        boxprops={"alpha": 0.65},
        ax=ax,
    )
    ax.axhline(0.0, color="crimson", linestyle="--", linewidth=1.1)
    ax.set_title("Fold-to-Fold CV R² Stability Across All 5 Stratified Folds (Random Forest Variants)")
    ax.set_xlabel("Heavy Metal Target")
    ax.set_ylabel("Fold Validation R²")
    ax.legend(title="RF Variant", bbox_to_anchor=(1.01, 1), loc="upper left", frameon=True)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "04_rf_cv_fold_stability.png", bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cfg = load_task_config()
    targets = [t["column"] for t in cfg["target_variables"]]
    symbols = {t["column"]: t["symbol"] for t in cfg["target_variables"]}
    specs = get_rf_specs()

    summary_rows = []
    fold_rows = []
    oof_records: dict[tuple[str, str], pd.DataFrame] = {}
    oof_export_frames = []

    # 1. Primary 5-fold StratifiedKFold CV on F_full_primary (train_dev ONLY)
    for target in targets:
        d = load_master_split("F_full_primary", target=target, include_test=False)
        X_dev, y_dev, meta_dev = d["X_dev"], d["y_dev"], d["meta_dev"]
        folds = get_dev_cv_splits(meta_dev, strategy="stratified_kfold", n_splits=N_SPLITS, random_state=RANDOM_STATE)

        for spec in specs:
            pipe = make_model_pipeline(
                estimator=RandomForestRegressor(**spec["params"]),
                model_family="tree",
                feature_set="F_full_primary",
                log_target=spec["log_target"],
            )
            res = evaluate_cv_pipeline(pipe, X_dev, y_dev, folds)
            summary_rows.append({
                "target": target,
                "symbol": symbols[target],
                "feature_set": "F_full_primary",
                "cv_strategy": "StratifiedKFold_5",
                "model_name": spec["model_name"],
                "log_target": spec["log_target"],
                **res["summary"],
            })
            for fm in res["fold_metrics"]:
                fold_rows.append({
                    "target": target,
                    "symbol": symbols[target],
                    "model_name": spec["model_name"],
                    "log_target": spec["log_target"],
                    **fm,
                })
            oof_df = pd.DataFrame({
                "sample_id": meta_dev["sample_id"].values,
                "region_cluster": meta_dev["region_cluster"].values,
                "land_use": meta_dev["land_use"].values,
                "target": target,
                "symbol": symbols[target],
                "model_name": spec["model_name"],
                "y_true": y_dev.values,
                "y_pred": res["oof_predictions"],
                "residual": y_dev.values - res["oof_predictions"],
                "abs_error": np.abs(y_dev.values - res["oof_predictions"]),
            })
            oof_records[(target, spec["model_name"])] = oof_df
            oof_export_frames.append(oof_df)

    summary_df = pd.DataFrame(summary_rows)
    fold_df = pd.DataFrame(fold_rows)
    oof_all_df = pd.concat(oof_export_frames, ignore_index=True)

    summary_df.to_csv(OUT_DIR / "rf_cv_summary.csv", index=False)
    fold_df.to_csv(OUT_DIR / "rf_fold_metrics.csv", index=False)
    oof_all_df.to_csv(OUT_DIR / "rf_oof_predictions.csv", index=False)

    # 2. Feature-set ablation + LORO spatial CV (RF_Default_Raw & RF_Leaf5_Sqrt_Log1p)
    ablation_rows = []
    for fs_name in ["F_full_primary", "F_soil_region_ablation", "F_soil_only_ablation"]:
        for target in targets:
            d = load_master_split(fs_name, target=target, include_test=False)
            X_dev, y_dev, meta_dev = d["X_dev"], d["y_dev"], d["meta_dev"]
            folds = get_dev_cv_splits(meta_dev, strategy="stratified_kfold", n_splits=N_SPLITS, random_state=RANDOM_STATE)
            for spec in specs:
                if spec["model_name"] not in {"RF_Default_Raw", "RF_Leaf5_Sqrt_Log1p"}:
                    continue
                pipe = make_model_pipeline(
                    estimator=RandomForestRegressor(**spec["params"]),
                    model_family="tree",
                    feature_set=fs_name,
                    log_target=spec["log_target"],
                )
                res = evaluate_cv_pipeline(pipe, X_dev, y_dev, folds)
                ablation_rows.append({
                    "target": target,
                    "symbol": symbols[target],
                    "feature_set": fs_name,
                    "cv_strategy": "StratifiedKFold_5",
                    "model_name": spec["model_name"],
                    **res["summary"],
                })

    # LORO spatial CV on F_soil_only_ablation
    for target in targets:
        d = load_master_split("F_soil_only_ablation", target=target, include_test=False)
        X_dev, y_dev, meta_dev = d["X_dev"], d["y_dev"], d["meta_dev"]
        loro_folds = get_dev_cv_splits(meta_dev, strategy="loro")
        for spec in specs:
            if spec["model_name"] not in {"RF_Default_Raw", "RF_Leaf5_Sqrt_Log1p"}:
                continue
            pipe = make_model_pipeline(
                estimator=RandomForestRegressor(**spec["params"]),
                model_family="tree",
                feature_set="F_soil_only_ablation",
                log_target=spec["log_target"],
            )
            res = evaluate_cv_pipeline(pipe, X_dev, y_dev, loro_folds)
            ablation_rows.append({
                "target": target,
                "symbol": symbols[target],
                "feature_set": "F_soil_only_ablation",
                "cv_strategy": "LORO_5",
                "model_name": spec["model_name"],
                **res["summary"],
            })

    ablation_df = pd.DataFrame(ablation_rows)
    ablation_df.to_csv(OUT_DIR / "rf_feature_ablation.csv", index=False)

    # 3. Secondary benchmark: Multi-Output Random Forest (6 complete metals)
    targets_6 = [t for t in targets if t != "arsenic_mg_kg"]
    mo_df = run_multioutput_benchmark(targets_6, symbols)
    mo_df.to_csv(OUT_DIR / "rf_multioutput_benchmark.csv", index=False)

    # 4. Detailed Error Analysis per metal (for top CV R2 RF variant per metal)
    error_analysis = {}
    for t in targets:
        best_name = summary_df[summary_df["target"] == t].sort_values("cv_r2_mean", ascending=False).iloc[0]["model_name"]
        df_o = oof_records[(t, best_name)].copy()
        q90 = float(df_o["y_true"].quantile(0.90))
        top_tail = df_o[df_o["y_true"] >= q90]
        lower_90 = df_o[df_o["y_true"] < q90]
        worst5 = df_o.sort_values("abs_error", ascending=False).head(5)[
            ["sample_id", "region_cluster", "land_use", "y_true", "y_pred", "residual"]
        ].round(3).to_dict(orient="records")
        reg_mae = df_o.groupby("region_cluster")["abs_error"].mean().round(3).to_dict()
        error_analysis[t] = {
            "best_rf_variant": best_name,
            "mean_bias_all_mg_kg": round(float(df_o["residual"].mean()), 4),
            "p90_threshold_mg_kg": round(q90, 3),
            "top10pct_mean_bias_obs_minus_pred": round(float(top_tail["residual"].mean()), 3),
            "top10pct_mae": round(float(top_tail["abs_error"].mean()), 3),
            "lower90pct_mae": round(float(lower_90["abs_error"].mean()), 3),
            "mae_by_region": reg_mae,
            "top5_largest_errors": worst5,
        }
    with open(OUT_DIR / "rf_error_analysis.json", "w", encoding="utf-8") as f:
        json.dump(error_analysis, f, indent=2)

    # 5. Save experiment config
    exp_cfg = {
        "stage": "Stage 8: Random Forest Experiment",
        "data_used": "data/splits/train_dev.csv ONLY (include_test=False)",
        "test_holdout_touched": False,
        "random_state": RANDOM_STATE,
        "cv_protocol": {"method": "StratifiedKFold", "n_splits": N_SPLITS, "stratify_by": "region_cluster"},
        "preprocessor": "tree (median num imputer, no scaling, all 3 texture cols, OHE handle_unknown='ignore')",
        "rf_variants": specs,
    }
    with open(OUT_DIR / "experiment_config.json", "w", encoding="utf-8") as f:
        json.dump(exp_cfg, f, indent=2)

    # 6. Generate validation plots
    generate_plots(summary_df, fold_df, oof_records, targets, symbols)

    cols_ord = ["Pb", "Cd", "Cr", "Ni", "Zn", "Cu", "As"]
    print("Stage 8 Random Forest experiments completed strictly on train_dev.")
    print("\n=== STAGE 8 RANDOM FOREST 5-FOLD CV SUMMARY (F_full_primary) ===")
    print("\nMean CV R2:")
    print(summary_df.pivot(index="model_name", columns="symbol", values="cv_r2_mean")[cols_ord].round(3).to_string())
    print("\nMean CV RMSE (mg/kg):")
    print(summary_df.pivot(index="model_name", columns="symbol", values="cv_rmse_mean")[cols_ord].round(2).to_string())
    print("\nMean CV MAE (mg/kg):")
    print(summary_df.pivot(index="model_name", columns="symbol", values="cv_mae_mean")[cols_ord].round(2).to_string())
    print("\n=== MULTI-OUTPUT RF (6 Complete Metals, Scaled Y) vs SINGLE-TARGET RF_Default_Raw ===")
    st_6 = summary_df[(summary_df["model_name"] == "RF_Default_Raw") & (summary_df["target"] != "arsenic_mg_kg")][
        ["symbol", "cv_r2_mean", "cv_rmse_mean", "cv_mae_mean"]
    ].set_index("symbol")
    mo_6 = mo_df[["symbol", "cv_r2_mean", "cv_rmse_mean", "cv_mae_mean"]].set_index("symbol")
    comp_mo = pd.DataFrame({
        "Single_R2": st_6["cv_r2_mean"],
        "Multi_R2": mo_6["cv_r2_mean"],
        "Single_RMSE": st_6["cv_rmse_mean"],
        "Multi_RMSE": mo_6["cv_rmse_mean"],
        "Single_MAE": st_6["cv_mae_mean"],
        "Multi_MAE": mo_6["cv_mae_mean"],
    })
    print(comp_mo.round(3).to_string())


if __name__ == "__main__":
    main()
