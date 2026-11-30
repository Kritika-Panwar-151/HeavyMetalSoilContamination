"""
Stage 9: Multi-Model Experimentation (Strictly on 70% Development Data).

Systematically compares 9 diverse ML model families (both Raw and Log1p target
formulations = 18 model configurations) across all 7 heavy metal targets using
the exact same 5-fold StratifiedKFold CV (stratified by region_cluster,
random_state=42) on data/splits/train_dev.csv ONLY (include_test=False).

Model families evaluated (with family-appropriate Stage 6 preprocessors):
  1. Ridge (linear_regularized)
  2. HuberRegressor (linear_regularized)
  3. RandomForestRegressor (tree)
  4. ExtraTreesRegressor (tree)
  5. GradientBoostingRegressor (tree)
  6. HistGradientBoostingRegressor (tree)
  7. XGBRegressor (tree, when xgboost is installed)
  8. SVR (RBF kernel, distance_kernel_nn, scale-normalized target wrapper)
  9. KNeighborsRegressor (distance_kernel_nn)

Does NOT access test_holdout.csv, does NOT perform hyperparameter grid search,
and reports R2, RMSE, MAE, MedAE, and Spearman rho consistently on mg/kg scale.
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
from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import HuberRegressor, Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.svm import SVR

try:
    import xgboost as xgb
    HAS_XGBOOST = True
except ImportError:
    xgb = None
    HAS_XGBOOST = False

from src.evaluation import evaluate_cv_pipeline
from src.stage5_split_data import load_master_split, load_task_config
from src.stage6_preprocessing import build_preprocessor, get_dev_cv_splits, make_model_pipeline


ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "experiments" / "stage9_multi_model"
FIG_DIR = ROOT / "reports" / "figures" / "stage9_multi_model"
STAGE7_CSV = ROOT / "experiments" / "stage7_baselines" / "baseline_cv_results.csv"

RANDOM_STATE = 42
N_SPLITS = 5
METAL_ORDER = ["Pb", "Cd", "Cr", "Ni", "Zn", "Cu", "As"]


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
        "legend.fontsize": 8.0,
        "figure.titlesize": 13,
        "figure.titleweight": "bold",
    })


def build_svr_pipeline(feature_set: str, log_target: bool) -> TransformedTargetRegressor:
    """
    Wrap SVR(RBF) with a leakage-safe target transformer so C=1.0 and epsilon=0.1
    behave consistently across >200x target scale differences (Cd vs Cr).
    """
    reg_pipe = Pipeline([
        ("preprocess", build_preprocessor("distance_kernel_nn", feature_set=feature_set)),
        ("model", SVR(kernel="rbf", C=1.0, epsilon=0.1, gamma="scale")),
    ])
    if log_target:
        y_pipe = Pipeline([
            ("log1p", FunctionTransformer(np.log1p, inverse_func=np.expm1, check_inverse=True)),
            ("scale", StandardScaler()),
        ])
        return TransformedTargetRegressor(regressor=reg_pipe, transformer=y_pipe, check_inverse=False)
    return TransformedTargetRegressor(regressor=reg_pipe, transformer=StandardScaler())


def get_candidate_specs() -> list[dict]:
    base_families = [
        {
            "family": "Ridge",
            "preprocessor": "linear_regularized",
            "config_str": "Ridge(alpha=10.0)",
            "builder": lambda: Ridge(alpha=10.0),
        },
        {
            "family": "Huber",
            "preprocessor": "linear_regularized",
            "config_str": "HuberRegressor(alpha=1.0, epsilon=1.35, max_iter=1000)",
            "builder": lambda: HuberRegressor(alpha=1.0, epsilon=1.35, max_iter=1000),
        },
        {
            "family": "RandomForest",
            "preprocessor": "tree",
            "config_str": "RandomForestRegressor(n_estimators=300, min_samples_leaf=5, max_features='sqrt', random_state=42)",
            "builder": lambda: RandomForestRegressor(
                n_estimators=300, min_samples_leaf=5, max_features="sqrt", random_state=RANDOM_STATE, n_jobs=1
            ),
        },
        {
            "family": "ExtraTrees",
            "preprocessor": "tree",
            "config_str": "ExtraTreesRegressor(n_estimators=300, min_samples_leaf=5, max_features='sqrt', random_state=42)",
            "builder": lambda: ExtraTreesRegressor(
                n_estimators=300, min_samples_leaf=5, max_features="sqrt", random_state=RANDOM_STATE, n_jobs=1
            ),
        },
        {
            "family": "GradientBoosting",
            "preprocessor": "tree",
            "config_str": "GradientBoostingRegressor(n_estimators=100, learning_rate=0.05, max_depth=3, min_samples_leaf=5, subsample=0.8, random_state=42)",
            "builder": lambda: GradientBoostingRegressor(
                n_estimators=100,
                learning_rate=0.05,
                max_depth=3,
                min_samples_leaf=5,
                subsample=0.8,
                random_state=RANDOM_STATE,
            ),
        },
        {
            "family": "HistGradientBoosting",
            "preprocessor": "tree",
            "config_str": "HistGradientBoostingRegressor(max_iter=100, learning_rate=0.05, max_depth=4, min_samples_leaf=10, l2_regularization=1.0, random_state=42)",
            "builder": lambda: HistGradientBoostingRegressor(
                max_iter=100,
                learning_rate=0.05,
                max_depth=4,
                min_samples_leaf=10,
                l2_regularization=1.0,
                random_state=RANDOM_STATE,
            ),
        },
    ]

    if HAS_XGBOOST:
        base_families.append({
            "family": "XGBoost",
            "preprocessor": "tree",
            "config_str": "XGBRegressor(n_estimators=100, learning_rate=0.05, max_depth=3, min_child_weight=5, subsample=0.8, colsample_bytree=0.8, reg_lambda=2.0, random_state=42)",
            "builder": lambda: xgb.XGBRegressor(
                n_estimators=100,
                learning_rate=0.05,
                max_depth=3,
                min_child_weight=5,
                subsample=0.8,
                colsample_bytree=0.8,
                reg_lambda=2.0,
                random_state=RANDOM_STATE,
                n_jobs=1,
                verbosity=0,
            ),
        })

    base_families.extend([
        {
            "family": "SVR_RBF",
            "preprocessor": "distance_kernel_nn",
            "config_str": "SVR(kernel='rbf', C=1.0, epsilon=0.1, gamma='scale') with fold-fitted target StandardScaler",
            "builder": None,  # Handled via build_svr_pipeline
        },
        {
            "family": "KNN",
            "preprocessor": "distance_kernel_nn",
            "config_str": "KNeighborsRegressor(n_neighbors=9, weights='distance', p=2)",
            "builder": lambda: KNeighborsRegressor(n_neighbors=9, weights="distance", p=2),
        },
    ])

    specs = []
    for bf in base_families:
        for log_t in (False, True):
            suffix = "Log1p" if log_t else "Raw"
            specs.append({
                "model_name": f"{bf['family']}_{suffix}",
                "family": bf["family"],
                "preprocessor": bf["preprocessor"],
                "log_target": log_t,
                "config_str": bf["config_str"],
                "builder": bf["builder"],
            })
    return specs


def generate_plots(summary_df: pd.DataFrame, s7_df: pd.DataFrame) -> None:
    setup_style()
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    # Combine Stage 7 baselines (Dummy_Mean, LinearRegression_Raw, LinearRegression_Log1p) + Stage 9 models
    s7_keep = s7_df[s7_df["model_name"].isin(["Dummy_Mean", "LinearRegression_Raw", "LinearRegression_Log1p"])].copy()
    s7_keep["family"] = s7_keep["model_name"].replace({
        "Dummy_Mean": "Baseline_Dummy",
        "LinearRegression_Raw": "Baseline_OLS",
        "LinearRegression_Log1p": "Baseline_OLS",
    })
    combined = pd.concat([
        s7_keep[["symbol", "model_name", "family", "log_target", "cv_r2_mean", "cv_rmse_mean", "cv_mae_mean", "train_r2_mean", "cv_spearman_rho_mean"]],
        summary_df[["symbol", "model_name", "family", "log_target", "cv_r2_mean", "cv_rmse_mean", "cv_mae_mean", "train_r2_mean", "cv_spearman_rho_mean"]],
    ], ignore_index=True)

    # Order models by mean CV R2 across the 6 predictive metals (excluding As)
    pred6 = combined[combined["symbol"] != "As"]
    order_models = pred6.groupby("model_name")["cv_r2_mean"].mean().sort_values(ascending=False).index.tolist()

    # Plot 1: Heatmap of CV Mean R2 across all models x metals
    piv_r2 = combined.pivot(index="model_name", columns="symbol", values="cv_r2_mean").loc[order_models, METAL_ORDER]
    piv_r2["Mean (6 Metals)"] = piv_r2[["Pb", "Cd", "Cr", "Ni", "Zn", "Cu"]].mean(axis=1)

    fig, ax = plt.subplots(figsize=(11.5, 9.2))
    sns.heatmap(
        piv_r2,
        annot=True,
        fmt=".3f",
        cmap="YlGnBu",
        vmin=-0.10,
        vmax=0.58,
        linewidths=0.5,
        cbar_kws={"label": "Mean 5-Fold CV R²"},
        ax=ax,
    )
    ax.axvline(6, color="black", linewidth=1.8)
    ax.axvline(7, color="crimson", linewidth=1.8)
    ax.set_title("Stage 9 Multi-Model Comparison: 5-Fold Stratified CV Mean R² (F_full_primary, Dev Set Only)")
    ax.set_xlabel("Heavy Metal Target (and 6-Metal Mean Excluding As)")
    ax.set_ylabel("Model Configuration (Ordered by 6-Metal Mean CV R²)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "01_cv_r2_heatmap_models_x_metals.png", bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)

    # Plot 2: Heatmap of % MAE Reduction vs Dummy_Mean
    dummy_mae = s7_df[s7_df["model_name"] == "Dummy_Mean"].set_index("symbol")["cv_mae_mean"].to_dict()
    combined["mae_red_pct"] = combined.apply(lambda r: (1.0 - r["cv_mae_mean"] / dummy_mae[r["symbol"]]) * 100.0, axis=1)
    order_mae = combined[combined["symbol"] != "As"].groupby("model_name")["mae_red_pct"].mean().sort_values(ascending=False).index.tolist()
    piv_mae = combined.pivot(index="model_name", columns="symbol", values="mae_red_pct").loc[order_mae, METAL_ORDER]
    piv_mae["Mean (6 Metals)"] = piv_mae[["Pb", "Cd", "Cr", "Ni", "Zn", "Cu"]].mean(axis=1)

    fig, ax = plt.subplots(figsize=(11.5, 9.2))
    sns.heatmap(
        piv_mae,
        annot=True,
        fmt=".1f",
        cmap="RdYlGn",
        center=15.0,
        vmin=-5.0,
        vmax=40.0,
        linewidths=0.5,
        cbar_kws={"label": "MAE Reduction vs. Dummy_Mean (%)"},
        ax=ax,
    )
    ax.axvline(6, color="black", linewidth=1.8)
    ax.axvline(7, color="crimson", linewidth=1.8)
    ax.set_title("Stage 9 Multi-Model Comparison: % MAE Reduction Relative to Dummy_Mean (Higher Is Better)")
    ax.set_xlabel("Heavy Metal Target (and 6-Metal Mean Excluding As)")
    ax.set_ylabel("Model Configuration (Ordered by 6-Metal Mean MAE Reduction)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "02_cv_mae_reduction_heatmap.png", bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)

    # Plot 3: Multi-metric trade-off (CV R2 vs CV MAE) per metal for Stage 9 families
    fig, axes = plt.subplots(2, 4, figsize=(17, 8.8))
    axes = axes.ravel()
    fam_palette = sns.color_palette("tab10", n_colors=summary_df["family"].nunique())
    fam_order = sorted(summary_df["family"].unique())

    for ax, sym in zip(axes[:7], METAL_ORDER):
        sub = summary_df[summary_df["symbol"] == sym].copy()
        sub["Target Scale"] = sub["log_target"].map({False: "Raw", True: "Log1p"})
        sns.scatterplot(
            data=sub,
            x="cv_mae_mean",
            y="cv_r2_mean",
            hue="family",
            hue_order=fam_order,
            style="Target Scale",
            palette=fam_palette,
            s=80,
            alpha=0.9,
            edgecolor="black",
            linewidth=0.5,
            ax=ax,
            legend=(sym == "Ni"),
        )
        # Overlay Stage 7 OLS best reference point
        ols_sub = s7_df[(s7_df["symbol"] == sym) & (s7_df["model_name"].isin(["LinearRegression_Raw", "LinearRegression_Log1p"]))]
        ax.scatter(
            ols_sub["cv_mae_mean"],
            ols_sub["cv_r2_mean"],
            marker="*",
            s=170,
            color="black",
            zorder=5,
            label="Stage 7 OLS" if sym == "Ni" else None,
        )
        ax.invert_xaxis()  # Top-right is strictly better (higher R2, lower MAE)
        ax.set_title(f"{sym}: CV R² vs. CV MAE\n(Top-Right = Better on Both Metrics)")
        ax.set_xlabel("Mean CV MAE (mg/kg, inverted → lower is right)")
        ax.set_ylabel("Mean CV R² (higher is up)")
        if sym == "Ni":
            ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", frameon=True, fontsize=7.8)

    axes[7].axis("off")
    axes[7].text(
        0.04,
        0.5,
        "Reading Metric Trade-Offs:\n\n"
        "• X-axis (MAE) is inverted so\n  TOP-RIGHT is better on both\n  R² and MAE.\n"
        "• Circles = Raw target;\n  Crosses = Log1p target.\n"
        "• Black stars = Stage 7 OLS\n  (Raw & Log1p) baselines.\n"
        "• Notice Log1p systematically\n  shifts models right (lower MAE)\n  while Raw often scores slightly\n  higher on R²/RMSE.",
        fontsize=9.2,
        va="center",
        bbox=dict(boxstyle="round,pad=0.6", facecolor="#f7f7f7", edgecolor="#cccccc"),
    )
    fig.suptitle("Stage 9 Multi-Metric Trade-Off Analysis: CV R² vs. CV MAE Across Model Families", y=0.99)
    fig.tight_layout(rect=[0, 0, 0.95, 0.95])
    fig.savefig(FIG_DIR / "03_r2_vs_mae_tradeoff_by_metal.png", bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)

    # Plot 4: Bias-Variance Diagnostic (6-metal Mean Train R2 vs Mean CV R2)
    bv = pred6.groupby(["model_name", "family", "log_target"])[["train_r2_mean", "cv_r2_mean"]].mean().reset_index()
    bv = bv.sort_values("cv_r2_mean", ascending=True)
    y_pos = np.arange(len(bv))

    fig, ax = plt.subplots(figsize=(11.5, 7.5))
    ax.hlines(y=y_pos, xmin=bv["cv_r2_mean"], xmax=bv["train_r2_mean"], color="#bbbbbb", linewidth=2.2, zorder=1)
    ax.scatter(bv["cv_r2_mean"], y_pos, color="#1f78b4", s=70, label="Mean 5-Fold CV R² (6 Metals)", zorder=3)
    ax.scatter(bv["train_r2_mean"], y_pos, color="#e31a1c", s=70, marker="D", label="Mean Training-Fold R² (6 Metals)", zorder=3)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(bv["model_name"])
    ax.set_xlabel("Mean R² Across the 6 Predictive Metals (Pb, Cd, Cr, Ni, Zn, Cu)")
    ax.set_title("Bias–Variance Profile: Training-Fold R² vs. 5-Fold CV R² Across Candidate Models")
    ax.legend(loc="lower right", frameon=True)
    ax.set_xlim(-0.05, 1.05)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "04_overfitting_train_vs_cv_r2.png", bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cfg = load_task_config()
    targets = [t["column"] for t in cfg["target_variables"]]
    symbols = {t["column"]: t["symbol"] for t in cfg["target_variables"]}
    specs = get_candidate_specs()

    summary_rows = []
    fold_rows = []
    oof_frames = []

    for target in targets:
        d = load_master_split("F_full_primary", target=target, include_test=False)
        X_dev, y_dev, meta_dev = d["X_dev"], d["y_dev"], d["meta_dev"]
        folds = get_dev_cv_splits(meta_dev, strategy="stratified_kfold", n_splits=N_SPLITS, random_state=RANDOM_STATE)

        for spec in specs:
            if spec["family"] == "SVR_RBF":
                pipe = build_svr_pipeline("F_full_primary", log_target=spec["log_target"])
            else:
                pipe = make_model_pipeline(
                    estimator=spec["builder"](),
                    model_family=spec["preprocessor"],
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
                "family": spec["family"],
                "preprocessor": spec["preprocessor"],
                "log_target": spec["log_target"],
                **res["summary"],
            })
            for fm in res["fold_metrics"]:
                fold_rows.append({
                    "target": target,
                    "symbol": symbols[target],
                    "model_name": spec["model_name"],
                    "family": spec["family"],
                    "log_target": spec["log_target"],
                    **fm,
                })
            oof_frames.append(pd.DataFrame({
                "sample_id": meta_dev["sample_id"].values,
                "region_cluster": meta_dev["region_cluster"].values,
                "target": target,
                "symbol": symbols[target],
                "model_name": spec["model_name"],
                "y_true": y_dev.values,
                "y_pred": res["oof_predictions"],
            }))

    summary_df = pd.DataFrame(summary_rows)
    fold_df = pd.DataFrame(fold_rows)
    oof_df = pd.concat(oof_frames, ignore_index=True)

    summary_df.to_csv(OUT_DIR / "multi_model_cv_summary.csv", index=False)
    fold_df.to_csv(OUT_DIR / "multi_model_fold_metrics.csv", index=False)
    oof_df.to_csv(OUT_DIR / "multi_model_oof_predictions.csv", index=False)

    # Build multi-metric ranking table per metal
    rank_rows = []
    for sym in METAL_ORDER:
        sub = summary_df[summary_df["symbol"] == sym].copy()
        best_r2 = sub.sort_values("cv_r2_mean", ascending=False).iloc[0]
        best_rmse = sub.sort_values("cv_rmse_mean", ascending=True).iloc[0]
        best_mae = sub.sort_values("cv_mae_mean", ascending=True).iloc[0]
        best_rho = sub.sort_values("cv_spearman_rho_mean", ascending=False).iloc[0]
        rank_rows.append({
            "symbol": sym,
            "best_by_R2": f"{best_r2['model_name']} ({best_r2['cv_r2_mean']:.3f})",
            "best_by_RMSE": f"{best_rmse['model_name']} ({best_rmse['cv_rmse_mean']:.2f})",
            "best_by_MAE": f"{best_mae['model_name']} ({best_mae['cv_mae_mean']:.2f})",
            "best_by_Spearman": f"{best_rho['model_name']} ({best_rho['cv_spearman_rho_mean']:.3f})",
        })
    rank_df = pd.DataFrame(rank_rows)
    rank_df.to_csv(OUT_DIR / "model_ranking_by_metal.csv", index=False)

    # Save experiment config
    exp_cfg = {
        "stage": "Stage 9: Multi-Model Experimentation",
        "data_used": "data/splits/train_dev.csv ONLY (include_test=False)",
        "test_holdout_touched": False,
        "random_state": RANDOM_STATE,
        "cv_protocol": {"method": "StratifiedKFold", "n_splits": N_SPLITS, "stratify_by": "region_cluster"},
        "xgboost_available": HAS_XGBOOST,
        "xgboost_version": getattr(xgb, "__version__", None) if HAS_XGBOOST else None,
        "n_model_configs": len(specs),
        "models": [
            {
                "model_name": s["model_name"],
                "family": s["family"],
                "preprocessor": s["preprocessor"],
                "log_target": s["log_target"],
                "config": s["config_str"],
            }
            for s in specs
        ],
    }
    with open(OUT_DIR / "experiment_config.json", "w", encoding="utf-8") as f:
        json.dump(exp_cfg, f, indent=2)

    s7_df = pd.read_csv(STAGE7_CSV)
    generate_plots(summary_df, s7_df)

    print(f"Stage 9 multi-model experiments completed (XGBoost available={HAS_XGBOOST}, configs={len(specs)}).")
    print("\n=== MEAN 5-FOLD CV R2 (Ordered by 6-Metal Mean) ===")
    piv_r2 = summary_df.pivot(index="model_name", columns="symbol", values="cv_r2_mean")[METAL_ORDER]
    piv_r2["Mean6"] = piv_r2[["Pb", "Cd", "Cr", "Ni", "Zn", "Cu"]].mean(axis=1)
    print(piv_r2.sort_values("Mean6", ascending=False).round(3).to_string())

    print("\n=== MEAN 5-FOLD CV MAE (mg/kg) ===")
    piv_mae = summary_df.pivot(index="model_name", columns="symbol", values="cv_mae_mean")[METAL_ORDER]
    print(piv_mae.loc[piv_r2.sort_values("Mean6", ascending=False).index].round(2).to_string())

    print("\n=== BEST MODEL PER METAL BY METRIC ===")
    print(rank_df.to_string(index=False))


if __name__ == "__main__":
    main()
