"""
Stage 11: Hyperparameter Optimization (Strictly on 70% Development Data).

Performs systematic, reproducible hyperparameter optimization for the promising
model families identified in Stages 7–10 across all 7 heavy metal targets on
data/splits/train_dev.csv ONLY (include_test=False).

Methodological safeguards:
  1. Never accesses test_holdout.csv (SHA-256 verified untouched before & after).
  2. Primary search uses exact GridSearchCV (linear/kernel) and RandomizedSearchCV
     (tree ensembles & boosting) on the exact same 5-fold StratifiedKFold CV
     (random_state=42, stratified by region_cluster) established in Stages 5–10.
  3. All preprocessing and feature engineering steps (Stage 10 FE1b / FE8 / FE0)
     remain inside the sklearn Pipeline so each CV fold fits independently.
  4. Scoring optimizes R2 on the original physical mg/kg scale while also logging
     RMSE and MAE across all search candidates.
  5. Evaluates Tuned vs. Untuned apples-to-apples across all 5 folds (checking
     multi-fold consistency, train-CV overfit gap, and multi-metric trade-offs).
  6. Runs a strict 5x4 Nested Cross-Validation audit on train_dev to quantify
     hyperparameter selection optimism and verify genuine generalization gains.
"""

from __future__ import annotations

import hashlib
import json
import time
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import HuberRegressor, Ridge
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.svm import SVR

try:
    import xgboost as xgb
    HAS_XGBOOST = True
except (ImportError, Exception):
    xgb = None
    HAS_XGBOOST = False

from src.evaluation import evaluate_cv_pipeline, regression_metrics
from src.stage5_split_data import load_master_split, load_task_config
from src.stage6_preprocessing import get_dev_cv_splits
from src.stage10_feature_engineering import (
    build_fe_preprocessor,
    make_fe_model_pipeline,
    make_fe_svr_pipeline,
)


ROOT = Path(__file__).resolve().parent.parent
RAW_PATH = ROOT / "DataSet.csv"
CLEAN_PATH = ROOT / "data" / "processed" / "cleaned_soil_dataset.csv"
TRAIN_DEV_PATH = ROOT / "data" / "splits" / "train_dev.csv"
TEST_HOLDOUT_PATH = ROOT / "data" / "splits" / "test_holdout.csv"

OUT_DIR = ROOT / "experiments" / "stage11_hyperparameter_tuning"
FIG_DIR = ROOT / "reports" / "figures" / "stage11_hyperparameter_tuning"

RANDOM_STATE = 42
N_SPLITS = 5
INNER_SPLITS = 4
METAL_ORDER = ["Pb", "Cd", "Cr", "Ni", "Zn", "Cu", "As"]
PREDICTIVE_6 = ["Pb", "Cd", "Cr", "Ni", "Zn", "Cu"]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _prefix_params(raw_grid: dict, target_transform: str, is_svr: bool = False) -> dict:
    """Prefix estimator parameter names for Pipeline or TransformedTargetRegressor."""
    prefix = "regressor__model__" if (target_transform == "log1p" or is_svr) else "model__"
    return {f"{prefix}{k}": v for k, v in raw_grid.items()}


def _strip_param_prefix(params: dict) -> dict:
    out = {}
    for k, v in params.items():
        clean_k = k.replace("regressor__model__", "").replace("model__", "")
        out[clean_k] = v
    return out


def get_tuning_specs() -> list[dict]:
    """
    Define untuned anchors, compact scientifically justified search spaces,
    and search strategies for all Stage 11 candidate models.
    """
    specs = []

    def _add_pair(
        family: str,
        model_family_preset: str,
        search_type: str,
        n_iter: int | None,
        param_grid: dict,
        nested_param_grid: dict,
        untuned_builder,
        base_builder,
        is_svr: bool = False,
    ):
        for tt in ("raw", "log1p"):
            suffix = "Log1p" if tt == "log1p" else "Raw"
            specs.append({
                "model_name": f"{family}_{suffix}",
                "family": family,
                "model_family_preset": model_family_preset,
                "target_transform": tt,
                "is_svr": is_svr,
                "search_type": search_type,
                "n_iter": n_iter,
                "raw_param_grid": param_grid,
                "param_grid": _prefix_params(param_grid, tt, is_svr=is_svr),
                "nested_param_grid": _prefix_params(nested_param_grid, tt, is_svr=is_svr),
                "untuned_builder": untuned_builder,
                "base_builder": base_builder,
            })

    # 1. Ridge (Exact GridSearchCV)
    _add_pair(
        family="Ridge",
        model_family_preset="linear_regularized",
        search_type="GridSearchCV",
        n_iter=None,
        param_grid={"alpha": [0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 40.0, 80.0, 150.0, 300.0]},
        nested_param_grid={"alpha": [0.5, 2.0, 5.0, 10.0, 20.0, 40.0, 80.0, 150.0]},
        untuned_builder=lambda: Ridge(alpha=10.0),
        base_builder=lambda: Ridge(),
    )

    # 2. HuberRegressor (Exact GridSearchCV)
    _add_pair(
        family="Huber",
        model_family_preset="linear_regularized",
        search_type="GridSearchCV",
        n_iter=None,
        param_grid={
            "alpha": [0.01, 0.1, 0.5, 1.0, 5.0, 15.0, 40.0],
            "epsilon": [1.1, 1.25, 1.35, 1.5, 1.75, 2.0],
        },
        nested_param_grid={
            "alpha": [0.1, 0.5, 1.0, 5.0, 15.0],
            "epsilon": [1.25, 1.35, 1.5, 1.75],
        },
        untuned_builder=lambda: HuberRegressor(alpha=1.0, epsilon=1.35, max_iter=3000),
        base_builder=lambda: HuberRegressor(max_iter=3000),
    )

    # 3. ExtraTreesRegressor (RandomizedSearchCV)
    _add_pair(
        family="ExtraTrees",
        model_family_preset="tree",
        search_type="RandomizedSearchCV",
        n_iter=36,
        param_grid={
            "n_estimators": [300, 500],
            "max_depth": [None, 6, 10, 14],
            "min_samples_leaf": [3, 5, 8, 12],
            "min_samples_split": [2, 6, 10],
            "max_features": ["sqrt", 0.5, 0.7, 1.0],
        },
        nested_param_grid={
            "n_estimators": [300],
            "max_depth": [None, 8, 12],
            "min_samples_leaf": [3, 5, 8],
            "max_features": ["sqrt", 0.6, 1.0],
        },
        untuned_builder=lambda: ExtraTreesRegressor(
            n_estimators=300, min_samples_leaf=5, max_features="sqrt", random_state=RANDOM_STATE, n_jobs=1
        ),
        base_builder=lambda: ExtraTreesRegressor(random_state=RANDOM_STATE, n_jobs=1),
    )

    # 4. RandomForestRegressor (RandomizedSearchCV — Task 7)
    _add_pair(
        family="RandomForest",
        model_family_preset="tree",
        search_type="RandomizedSearchCV",
        n_iter=36,
        param_grid={
            "n_estimators": [300, 500],
            "max_depth": [None, 6, 10, 14],
            "min_samples_leaf": [2, 4, 5, 8, 12],
            "min_samples_split": [2, 5, 10],
            "max_features": ["sqrt", 0.4, 0.6, 0.8, 1.0],
        },
        nested_param_grid={
            "n_estimators": [300],
            "max_depth": [None, 8, 12],
            "min_samples_leaf": [3, 5, 8],
            "max_features": ["sqrt", 0.6, 1.0],
        },
        untuned_builder=lambda: RandomForestRegressor(
            n_estimators=300, min_samples_leaf=5, max_features="sqrt", random_state=RANDOM_STATE, n_jobs=1
        ),
        base_builder=lambda: RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=1),
    )

    # 5. GradientBoostingRegressor (RandomizedSearchCV)
    _add_pair(
        family="GradientBoosting",
        model_family_preset="tree",
        search_type="RandomizedSearchCV",
        n_iter=36,
        param_grid={
            "n_estimators": [60, 100, 150, 250],
            "learning_rate": [0.02, 0.03, 0.05, 0.08],
            "max_depth": [1, 2, 3],
            "min_samples_leaf": [5, 10, 15, 20],
            "subsample": [0.65, 0.8, 0.95],
            "max_features": ["sqrt", 0.6, 1.0],
            "loss": ["squared_error", "huber"],
        },
        nested_param_grid={
            "n_estimators": [60, 100, 150],
            "learning_rate": [0.03, 0.05],
            "max_depth": [1, 2, 3],
            "min_samples_leaf": [5, 10, 15],
            "subsample": [0.8],
        },
        untuned_builder=lambda: GradientBoostingRegressor(
            n_estimators=100,
            learning_rate=0.05,
            max_depth=3,
            min_samples_leaf=5,
            subsample=0.8,
            random_state=RANDOM_STATE,
        ),
        base_builder=lambda: GradientBoostingRegressor(random_state=RANDOM_STATE),
    )

    # 6. XGBRegressor (RandomizedSearchCV)
    if HAS_XGBOOST:
        _add_pair(
            family="XGBoost",
            model_family_preset="tree",
            search_type="RandomizedSearchCV",
            n_iter=36,
            param_grid={
                "n_estimators": [60, 100, 150, 250],
                "learning_rate": [0.02, 0.03, 0.05, 0.08],
                "max_depth": [2, 3, 4],
                "min_child_weight": [3, 5, 10, 15, 20],
                "subsample": [0.65, 0.8, 0.95],
                "colsample_bytree": [0.5, 0.7, 0.9],
                "reg_lambda": [1.0, 2.0, 5.0, 10.0, 25.0],
                "reg_alpha": [0.0, 0.1, 0.5, 2.0],
            },
            nested_param_grid={
                "n_estimators": [80, 120],
                "learning_rate": [0.03, 0.05],
                "max_depth": [2, 3],
                "min_child_weight": [5, 10, 15],
                "reg_lambda": [2.0, 10.0],
                "subsample": [0.8],
                "colsample_bytree": [0.7],
            },
            untuned_builder=lambda: xgb.XGBRegressor(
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
            base_builder=lambda: xgb.XGBRegressor(
                random_state=RANDOM_STATE,
                n_jobs=1,
                verbosity=0,
            ),
        )

    # 7. SVR_RBF (Exact GridSearchCV with fold-fitted target StandardScaler)
    _add_pair(
        family="SVR_RBF",
        model_family_preset="distance_kernel_nn",
        search_type="GridSearchCV",
        n_iter=None,
        param_grid={
            "C": [0.25, 0.5, 1.0, 2.5, 5.0, 10.0],
            "gamma": ["scale", 0.01, 0.03, 0.1, 0.3],
            "epsilon": [0.02, 0.05, 0.1, 0.2],
        },
        nested_param_grid={
            "C": [0.5, 1.0, 2.5, 5.0],
            "gamma": ["scale", 0.03, 0.1],
            "epsilon": [0.05, 0.1],
        },
        untuned_builder=lambda: SVR(kernel="rbf", C=1.0, epsilon=0.1, gamma="scale"),
        base_builder=lambda: SVR(kernel="rbf"),
        is_svr=True,
    )

    return specs


def build_pipeline(spec: dict, fe_config: str, use_untuned: bool):
    builder = spec["untuned_builder"] if use_untuned else spec["base_builder"]
    if spec["is_svr"]:
        reg_pipe = Pipeline([
            ("preprocess", build_fe_preprocessor(fe_config=fe_config, model_family="distance_kernel_nn", feature_set="F_full_primary")),
            ("model", builder()),
        ])
        if spec["target_transform"] == "log1p":
            y_pipe = Pipeline([
                ("log1p", FunctionTransformer(np.log1p, inverse_func=np.expm1, check_inverse=True)),
                ("scale", StandardScaler()),
            ])
            return TransformedTargetRegressor(regressor=reg_pipe, transformer=y_pipe, check_inverse=False)
        return TransformedTargetRegressor(regressor=reg_pipe, transformer=StandardScaler())

    return make_fe_model_pipeline(
        estimator=builder(),
        fe_config=fe_config,
        model_family=spec["model_family_preset"],
        feature_set="F_full_primary",
        target_transform=spec["target_transform"],
    )


def run_single_search(spec: dict, fe_config: str, X_dev: pd.DataFrame, y_dev: pd.Series, folds: list, use_nested_grid: bool = False):
    pipe = build_pipeline(spec, fe_config=fe_config, use_untuned=False)
    grid = spec["nested_param_grid"] if use_nested_grid else spec["param_grid"]
    scoring = {
        "r2": "r2",
        "neg_rmse": "neg_root_mean_squared_error",
        "neg_mae": "neg_mean_absolute_error",
    }

    if spec["search_type"] == "GridSearchCV" or use_nested_grid:
        search = GridSearchCV(
            estimator=pipe,
            param_grid=grid,
            cv=folds,
            scoring=scoring,
            refit="r2",
            n_jobs=-1,
            error_score="raise",
        )
    else:
        search = RandomizedSearchCV(
            estimator=pipe,
            param_distributions=grid,
            n_iter=spec["n_iter"],
            cv=folds,
            scoring=scoring,
            refit="r2",
            n_jobs=-1,
            random_state=RANDOM_STATE,
            error_score="raise",
        )
    search.fit(X_dev, y_dev)
    return search


def evaluate_tuned_suite(
    suite_specs: list[tuple[dict, str]],
    targets: list[str],
    symbols: dict[str, str],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    For each (model_spec, fe_config) and target metal:
      1. Evaluate Untuned baseline via evaluate_cv_pipeline.
      2. Run GridSearchCV / RandomizedSearchCV on the exact same 5-fold CV.
      3. Clone best_estimator_ (fresh unfitted clone) and evaluate via evaluate_cv_pipeline.
      4. Record per-fold metrics, OOF predictions, best params, and paired fold deltas.
    """
    summary_rows = []
    fold_rows = []
    best_param_rows = []
    oof_frames = []

    for target in targets:
        sym = symbols[target]
        d = load_master_split("F_full_primary", target=target, include_test=False)
        X_dev, y_dev, meta_dev = d["X_dev"], d["y_dev"], d["meta_dev"]
        folds = get_dev_cv_splits(meta_dev, strategy="stratified_kfold", n_splits=N_SPLITS, random_state=RANDOM_STATE)

        t0_metal = time.time()
        for spec, fe_config in suite_specs:
            # 1. Untuned evaluation on exact same FE config & folds
            untuned_pipe = build_pipeline(spec, fe_config=fe_config, use_untuned=True)
            res_un = evaluate_cv_pipeline(untuned_pipe, X_dev, y_dev, folds)

            # 2. Hyperparameter search on exact same 5-fold CV
            search = run_single_search(spec, fe_config=fe_config, X_dev=X_dev, y_dev=y_dev, folds=folds)
            best_est_unfitted = clone(search.best_estimator_)

            # 3. Leakage-safe independent per-fold evaluation of tuned configuration
            res_tu = evaluate_cv_pipeline(best_est_unfitted, X_dev, y_dev, folds)

            clean_best_params = _strip_param_prefix(search.best_params_)
            n_candidates = len(search.cv_results_["params"])

            for status, res in [("Untuned", res_un), ("Tuned", res_tu)]:
                summary_rows.append({
                    "target": target,
                    "symbol": sym,
                    "fe_config": fe_config,
                    "model_name": spec["model_name"],
                    "family": spec["family"],
                    "target_transform": spec["target_transform"],
                    "tuning_status": status,
                    "search_type": spec["search_type"] if status == "Tuned" else "None",
                    "n_candidates": n_candidates if status == "Tuned" else 1,
                    "best_params_json": json.dumps(clean_best_params) if status == "Tuned" else "default",
                    **res["summary"],
                })
                for fm in res["fold_metrics"]:
                    fold_rows.append({
                        "target": target,
                        "symbol": sym,
                        "fe_config": fe_config,
                        "model_name": spec["model_name"],
                        "family": spec["family"],
                        "tuning_status": status,
                        **fm,
                    })

            oof_frames.append(pd.DataFrame({
                "sample_id": meta_dev["sample_id"].values,
                "region_cluster": meta_dev["region_cluster"].values,
                "target": target,
                "symbol": sym,
                "fe_config": fe_config,
                "model_name": spec["model_name"],
                "y_true": y_dev.values,
                "y_pred_untuned": res_un["oof_predictions"],
                "y_pred_tuned": res_tu["oof_predictions"],
            }))

            best_param_rows.append({
                "target": target,
                "symbol": sym,
                "fe_config": fe_config,
                "model_name": spec["model_name"],
                "family": spec["family"],
                "target_transform": spec["target_transform"],
                "search_type": spec["search_type"],
                "n_candidates": n_candidates,
                "untuned_cv_r2": res_un["summary"]["cv_r2_mean"],
                "tuned_cv_r2": res_tu["summary"]["cv_r2_mean"],
                "delta_cv_r2": round(res_tu["summary"]["cv_r2_mean"] - res_un["summary"]["cv_r2_mean"], 4),
                "untuned_cv_rmse": res_un["summary"]["cv_rmse_mean"],
                "tuned_cv_rmse": res_tu["summary"]["cv_rmse_mean"],
                "untuned_cv_mae": res_un["summary"]["cv_mae_mean"],
                "tuned_cv_mae": res_tu["summary"]["cv_mae_mean"],
                "untuned_train_r2": res_un["summary"]["train_r2_mean"],
                "tuned_train_r2": res_tu["summary"]["train_r2_mean"],
                "best_params": json.dumps(clean_best_params),
            })

        print(f"  Completed tuning for {sym} ({len(suite_specs)} configs) in {time.time()-t0_metal:.1f}s", flush=True)

    summary_df = pd.DataFrame(summary_rows)
    fold_df = pd.DataFrame(fold_rows)
    best_params_df = pd.DataFrame(best_param_rows)
    oof_df = pd.concat(oof_frames, ignore_index=True)

    # Fold-by-fold consistency deltas (Tuned vs Untuned on exact same fold, model, fe_config)
    un_f = fold_df[fold_df["tuning_status"] == "Untuned"][
        ["target", "symbol", "fe_config", "model_name", "family", "fold", "r2", "rmse", "mae", "spearman_rho"]
    ].rename(columns={"r2": "un_r2", "rmse": "un_rmse", "mae": "un_mae", "spearman_rho": "un_rho"})
    tu_f = fold_df[fold_df["tuning_status"] == "Tuned"]
    merged_f = tu_f.merge(un_f, on=["target", "symbol", "fe_config", "model_name", "family", "fold"])
    merged_f["delta_r2"] = merged_f["r2"] - merged_f["un_r2"]
    merged_f["delta_rmse"] = merged_f["rmse"] - merged_f["un_rmse"]
    merged_f["delta_mae"] = merged_f["mae"] - merged_f["un_mae"]
    merged_f["delta_rho"] = merged_f["spearman_rho"] - merged_f["un_rho"]

    consistency_df = merged_f.groupby(["target", "symbol", "fe_config", "model_name", "family"], as_index=False).agg(
        mean_delta_r2=("delta_r2", "mean"),
        std_delta_r2=("delta_r2", "std"),
        folds_improved_r2=("delta_r2", lambda s: int((s > 0).sum())),
        mean_delta_rmse=("delta_rmse", "mean"),
        folds_improved_rmse=("delta_rmse", lambda s: int((s < 0).sum())),
        mean_delta_mae=("delta_mae", "mean"),
        folds_improved_mae=("delta_mae", lambda s: int((s < 0).sum())),
        mean_delta_rho=("delta_rho", "mean"),
        folds_improved_rho=("delta_rho", lambda s: int((s > 0).sum())),
    )
    for col in ["mean_delta_r2", "std_delta_r2", "mean_delta_rmse", "mean_delta_mae", "mean_delta_rho"]:
        consistency_df[col] = consistency_df[col].round(4)

    return summary_df, fold_df, best_params_df, consistency_df, oof_df


def run_nested_cv_audit(
    nested_models: list[dict],
    fe_config: str,
    targets: list[str],
    symbols: dict[str, str],
) -> pd.DataFrame:
    """
    Strict 5x4 Nested Cross-Validation on train_dev ONLY:
      Outer CV: 5-fold StratifiedKFold (exact same folds as Stages 5-11)
      Inner CV: 4-fold StratifiedKFold inside each outer training split
    Quantifies hyperparameter selection optimism vs. true outer-fold generalization.
    """
    rows = []
    for target in targets:
        sym = symbols[target]
        d = load_master_split("F_full_primary", target=target, include_test=False)
        X_dev, y_dev, meta_dev = d["X_dev"], d["y_dev"], d["meta_dev"]
        outer_folds = get_dev_cv_splits(meta_dev, strategy="stratified_kfold", n_splits=N_SPLITS, random_state=RANDOM_STATE)

        for spec in nested_models:
            y_arr = y_dev.to_numpy(dtype=float)
            oof_nested = np.full(len(y_arr), np.nan, dtype=float)
            fold_metrics_nested = []

            for fold_idx, (tr_idx, va_idx) in enumerate(outer_folds, start=1):
                X_tr, y_tr = X_dev.iloc[tr_idx], y_arr[tr_idx]
                X_va, y_va = X_dev.iloc[va_idx], y_arr[va_idx]
                meta_tr = meta_dev.iloc[tr_idx]

                inner_skf = StratifiedKFold(n_splits=INNER_SPLITS, shuffle=True, random_state=RANDOM_STATE)
                inner_folds = list(inner_skf.split(meta_tr, meta_tr["region_cluster"].to_numpy()))

                search = run_single_search(
                    spec, fe_config=fe_config, X_dev=X_tr, y_dev=pd.Series(y_tr), folds=inner_folds, use_nested_grid=True
                )
                pred_va = search.best_estimator_.predict(X_va)
                oof_nested[va_idx] = pred_va
                fold_metrics_nested.append(regression_metrics(y_va, pred_va))

            oof_m = regression_metrics(y_arr, oof_nested)
            rows.append({
                "target": target,
                "symbol": sym,
                "fe_config": fe_config,
                "model_name": spec["model_name"],
                "family": spec["family"],
                "nested_cv_r2_mean": round(float(np.mean([m["r2"] for m in fold_metrics_nested])), 4),
                "nested_cv_r2_std": round(float(np.std([m["r2"] for m in fold_metrics_nested], ddof=1)), 4),
                "nested_cv_rmse_mean": round(float(np.mean([m["rmse"] for m in fold_metrics_nested])), 4),
                "nested_cv_mae_mean": round(float(np.mean([m["mae"] for m in fold_metrics_nested])), 4),
                "nested_cv_spearman_rho_mean": round(float(np.mean([m["spearman_rho"] for m in fold_metrics_nested if m["spearman_rho"] is not None])), 4),
                "nested_oof_r2": round(float(oof_m["r2"]), 4),
            })
    print("  Nested 5x4 CV audit completed.", flush=True)
    return pd.DataFrame(rows)


def generate_plots(
    primary_summary: pd.DataFrame,
    nested_df: pd.DataFrame,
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

    pred6 = primary_summary[primary_summary["symbol"].isin(PREDICTIVE_6)].copy()

    # Plot 1: Tuned vs Untuned 6-metal mean CV R2 & MAE reduction
    agg = pred6.groupby(["model_name", "tuning_status"], as_index=False)[["cv_r2_mean", "cv_mae_mean", "train_r2_mean"]].mean()
    order_m = agg[agg["tuning_status"] == "Tuned"].sort_values("cv_r2_mean", ascending=False)["model_name"].tolist()

    fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.2))
    sns.barplot(data=agg, y="model_name", x="cv_r2_mean", hue="tuning_status", order=order_m,
                hue_order=["Untuned", "Tuned"], palette=["#a6bddb", "#1b7837"], ax=axes[0])
    axes[0].set_title("6-Metal Mean CV R²: Untuned vs. Tuned (FE1b)")
    axes[0].set_xlabel("Mean 5-Fold CV R² (Higher Is Better)")
    axes[0].set_ylabel("Model Configuration")
    axes[0].set_xlim(0.20, 0.44)

    sns.barplot(data=agg, y="model_name", x="cv_mae_mean", hue="tuning_status", order=order_m,
                hue_order=["Untuned", "Tuned"], palette=["#fdae6b", "#d94701"], ax=axes[1])
    axes[1].set_title("6-Metal Mean CV MAE: Untuned vs. Tuned (FE1b)")
    axes[1].set_xlabel("Mean 5-Fold CV MAE in mg/kg (Lower Is Better)")
    axes[1].set_ylabel("")
    axes[1].set_xlim(18.5, 22.5)

    fig.suptitle("Stage 11 Hyperparameter Optimization: Tuned vs. Untuned Across All Candidate Models (Dev Set Only)", y=1.01)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "01_tuned_vs_untuned_r2_and_mae.png", bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)

    # Plot 2: Overfitting gap before vs after tuning (Train R2 vs CV R2)
    piv_tr = agg.pivot(index="model_name", columns="tuning_status", values="train_r2_mean").loc[order_m]
    piv_cv = agg.pivot(index="model_name", columns="tuning_status", values="cv_r2_mean").loc[order_m]
    y_pos = np.arange(len(order_m))

    fig, ax = plt.subplots(figsize=(12.0, 6.5))
    ax.hlines(y=y_pos + 0.14, xmin=piv_cv["Untuned"], xmax=piv_tr["Untuned"], color="#bbbbbb", linewidth=2.2, label="Untuned Train–CV Gap")
    ax.hlines(y=y_pos - 0.14, xmin=piv_cv["Tuned"], xmax=piv_tr["Tuned"], color="#74c476", linewidth=2.5, label="Tuned Train–CV Gap")
    ax.scatter(piv_cv["Untuned"], y_pos + 0.14, color="#3182bd", s=55, label="Untuned CV R²", zorder=3)
    ax.scatter(piv_tr["Untuned"], y_pos + 0.14, color="#de2d26", marker="D", s=45, label="Untuned Train R²", zorder=3)
    ax.scatter(piv_cv["Tuned"], y_pos - 0.14, color="#006d2c", s=70, label="Tuned CV R²", zorder=4)
    ax.scatter(piv_tr["Tuned"], y_pos - 0.14, color="#a50f15", marker="s", s=55, label="Tuned Train R²", zorder=4)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(order_m)
    ax.invert_yaxis()
    ax.set_xlabel("Mean R² Across the 6 Predictive Metals (Pb, Cd, Cr, Ni, Zn, Cu)")
    ax.set_title("Bias–Variance Profile Before vs. After Stage 11 Hyperparameter Tuning (FE1b)")
    ax.legend(loc="lower right", frameon=True, ncol=2)
    ax.set_xlim(0.25, 0.92)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "02_overfitting_gap_before_after_tuning.png", bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)

    # Plot 3: Nested 5x4 CV vs Non-Nested Tuned vs Untuned (Optimism Audit)
    n6 = nested_df[nested_df["symbol"].isin(PREDICTIVE_6)].groupby("model_name", as_index=False)["nested_cv_r2_mean"].mean()
    comp = agg.pivot(index="model_name", columns="tuning_status", values="cv_r2_mean").reset_index().merge(n6, on="model_name")
    comp = comp.sort_values("nested_cv_r2_mean", ascending=False)
    comp_melt = comp.melt(id_vars="model_name", value_vars=["Untuned", "nested_cv_r2_mean", "Tuned"],
                          var_name="Protocol", value_name="R2")
    comp_melt["Protocol"] = comp_melt["Protocol"].replace({
        "Untuned": "Untuned (5-Fold CV)",
        "nested_cv_r2_mean": "Tuned (Unbiased 5x4 Nested CV)",
        "Tuned": "Tuned (5-Fold Search CV)",
    })
    fig, ax = plt.subplots(figsize=(12.0, 5.5))
    sns.barplot(data=comp_melt, x="model_name", y="R2", hue="Protocol", palette=["#a6bddb", "#2b8cbe", "#1b7837"], ax=ax)
    ax.set_title("Hyperparameter Selection Optimism Audit: Untuned vs. 5×4 Nested CV vs. 5-Fold Tuned")
    ax.set_ylabel("6-Metal Mean CV R²")
    ax.set_xlabel("Model Configuration (FE1b)")
    ax.set_ylim(0.25, 0.43)
    plt.xticks(rotation=20, ha="right")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "03_nested_cv_vs_non_nested_optimism.png", bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)

    # Plot 4: Metal-by-Metal Untuned vs Tuned CV R2 heatmap (FE1b)
    un_piv = primary_summary[primary_summary["tuning_status"] == "Untuned"].pivot(index="model_name", columns="symbol", values="cv_r2_mean").loc[order_m, METAL_ORDER]
    tu_piv = primary_summary[primary_summary["tuning_status"] == "Tuned"].pivot(index="model_name", columns="symbol", values="cv_r2_mean").loc[order_m, METAL_ORDER]
    delta_piv = tu_piv - un_piv
    delta_piv["Mean6"] = delta_piv[PREDICTIVE_6].mean(axis=1)
    tu_piv["Mean6"] = tu_piv[PREDICTIVE_6].mean(axis=1)

    annot_m = tu_piv.copy().astype(str)
    for r in tu_piv.index:
        for c in tu_piv.columns:
            annot_m.loc[r, c] = f"{tu_piv.loc[r, c]:.3f}\n({delta_piv.loc[r, c]:+.3f})"

    fig, ax = plt.subplots(figsize=(13.5, 8.2))
    sns.heatmap(
        delta_piv,
        annot=annot_m,
        fmt="",
        cmap="RdBu_r",
        center=0.0,
        vmin=-0.04,
        vmax=0.04,
        linewidths=0.5,
        annot_kws={"fontsize": 7.5},
        cbar_kws={"label": "Δ CV R² (Tuned − Untuned)"},
        ax=ax,
    )
    ax.axvline(6, color="black", linewidth=1.6)
    ax.axvline(7, color="crimson", linewidth=1.6)
    ax.set_title("Stage 11 Tuned CV R² (and Δ vs. Untuned) Across All 14 Models × 7 Metals (FE1b)")
    ax.set_xlabel("Heavy Metal Target (and 6-Metal Mean Excluding As)")
    ax.set_ylabel("Model Configuration (Ordered by 6-Metal Tuned CV R²)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "04_best_model_per_metal_stage11.png", bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def main() -> None:
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    hashes_before = {
        "DataSet.csv": sha256_file(RAW_PATH),
        "cleaned_soil_dataset.csv": sha256_file(CLEAN_PATH),
        "train_dev.csv": sha256_file(TRAIN_DEV_PATH),
        "test_holdout.csv": sha256_file(TEST_HOLDOUT_PATH),
    }

    cfg = load_task_config()
    targets = [t["column"] for t in cfg["target_variables"]]
    symbols = {t["column"]: t["symbol"] for t in cfg["target_variables"]}
    all_specs = get_tuning_specs()
    spec_by_name = {s["model_name"]: s for s in all_specs}

    print("Running Primary Stage 11 Tuning on FE1b_Prune_Coords_And_LandUse...", flush=True)
    primary_suite = [(s, "FE1b_Prune_Coords_And_LandUse") for s in all_specs]
    p_sum, p_fold, p_best, p_cons, p_oof = evaluate_tuned_suite(primary_suite, targets, symbols)

    print("Running Targeted FE-Conditioned Tuning (FE8 for ET/Huber/GB; FE0 for RF/XGB)...", flush=True)
    fe_cond_suite = [
        (spec_by_name["ExtraTrees_Raw"], "FE8_Pruned_SoilRegion_Plus_Chem"),
        (spec_by_name["ExtraTrees_Log1p"], "FE8_Pruned_SoilRegion_Plus_Chem"),
        (spec_by_name["Huber_Log1p"], "FE8_Pruned_SoilRegion_Plus_Chem"),
        (spec_by_name["GradientBoosting_Raw"], "FE8_Pruned_SoilRegion_Plus_Chem"),
        (spec_by_name["RandomForest_Raw"], "FE0_Baseline_F_full"),
        (spec_by_name["RandomForest_Log1p"], "FE0_Baseline_F_full"),
    ]
    if HAS_XGBOOST:
        fe_cond_suite.extend([
            (spec_by_name["XGBoost_Raw"], "FE0_Baseline_F_full"),
            (spec_by_name["XGBoost_Log1p"], "FE0_Baseline_F_full"),
        ])
    c_sum, c_fold, c_best, c_cons, c_oof = evaluate_tuned_suite(fe_cond_suite, targets, symbols)

    print("Running 5x4 Nested CV Optimism Audit on FE1b_Prune_Coords_And_LandUse...", flush=True)
    nested_names = [
        "Ridge_Raw", "Huber_Log1p", "ExtraTrees_Raw", "ExtraTrees_Log1p",
        "RandomForest_Raw", "GradientBoosting_Raw", "SVR_RBF_Raw",
    ]
    if HAS_XGBOOST:
        nested_names.append("XGBoost_Log1p")
    nested_df = run_nested_cv_audit(
        [spec_by_name[n] for n in nested_names],
        fe_config="FE1b_Prune_Coords_And_LandUse",
        targets=targets,
        symbols=symbols,
    )

    # Combine and save structured outputs
    full_sum = pd.concat([p_sum, c_sum], ignore_index=True)
    full_fold = pd.concat([p_fold, c_fold], ignore_index=True)
    full_best = pd.concat([p_best, c_best], ignore_index=True)
    full_cons = pd.concat([p_cons, c_cons], ignore_index=True)
    full_oof = pd.concat([p_oof, c_oof], ignore_index=True)

    full_sum.to_csv(OUT_DIR / "tuned_vs_untuned_cv_summary.csv", index=False)
    full_fold.to_csv(OUT_DIR / "tuned_fold_metrics.csv", index=False)
    full_best.to_csv(OUT_DIR / "best_hyperparameters.csv", index=False)
    full_cons.to_csv(OUT_DIR / "tuned_fold_consistency_deltas.csv", index=False)
    full_oof.to_csv(OUT_DIR / "tuned_oof_predictions.csv", index=False)
    nested_df.to_csv(OUT_DIR / "nested_cv_verification.csv", index=False)

    # Save search space configurations & best params JSON
    search_spaces_doc = {
        s["model_name"]: {
            "family": s["family"],
            "model_family_preset": s["model_family_preset"],
            "target_transform": s["target_transform"],
            "search_type": s["search_type"],
            "n_iter": s["n_iter"],
            "scoring_refit": "r2",
            "scoring_logged": ["r2", "neg_root_mean_squared_error", "neg_mean_absolute_error"],
            "param_space": s["raw_param_grid"],
            "nested_inner_param_space": s["nested_param_grid"],
        }
        for s in all_specs
    }
    with open(OUT_DIR / "search_space_configs.json", "w", encoding="utf-8") as f:
        json.dump(search_spaces_doc, f, indent=2)

    best_params_nested_json = {}
    for _, r in full_best.iterrows():
        best_params_nested_json.setdefault(r["fe_config"], {}).setdefault(r["symbol"], {})[r["model_name"]] = {
            "untuned_cv_r2": r["untuned_cv_r2"],
            "tuned_cv_r2": r["tuned_cv_r2"],
            "delta_cv_r2": r["delta_cv_r2"],
            "untuned_cv_mae": r["untuned_cv_mae"],
            "tuned_cv_mae": r["tuned_cv_mae"],
            "best_params": json.loads(r["best_params"]),
        }
    with open(OUT_DIR / "best_hyperparameters.json", "w", encoding="utf-8") as f:
        json.dump(best_params_nested_json, f, indent=2)

    # Generate plots strictly from primary FE1b summary & nested CV
    generate_plots(p_sum, nested_df)

    hashes_after = {
        "DataSet.csv": sha256_file(RAW_PATH),
        "cleaned_soil_dataset.csv": sha256_file(CLEAN_PATH),
        "train_dev.csv": sha256_file(TRAIN_DEV_PATH),
        "test_holdout.csv": sha256_file(TEST_HOLDOUT_PATH),
    }
    assert hashes_before == hashes_after, "CRITICAL: An upstream dataset file was modified!"

    exp_cfg = {
        "stage": "Stage 11: Hyperparameter Optimization",
        "data_used": "data/splits/train_dev.csv ONLY (include_test=False)",
        "test_holdout_touched": False,
        "upstream_files_verified_unmodified": True,
        "random_state": RANDOM_STATE,
        "cv_protocol": {"method": "StratifiedKFold", "n_splits": N_SPLITS, "stratify_by": "region_cluster"},
        "nested_cv_protocol": {"outer_splits": N_SPLITS, "inner_splits": INNER_SPLITS, "stratify_by": "region_cluster"},
        "xgboost_available": HAS_XGBOOST,
        "primary_fe_config": "FE1b_Prune_Coords_And_LandUse",
        "secondary_fe_configs": ["FE8_Pruned_SoilRegion_Plus_Chem", "FE0_Baseline_F_full"],
        "n_primary_model_configs": len(all_specs),
    }
    with open(OUT_DIR / "experiment_config.json", "w", encoding="utf-8") as f:
        json.dump(exp_cfg, f, indent=2)

    # Print executive summary
    p6 = p_sum[p_sum["symbol"].isin(PREDICTIVE_6)]
    agg = p6.groupby(["model_name", "tuning_status"], as_index=False)[["cv_r2_mean", "cv_rmse_mean", "cv_mae_mean", "train_r2_mean", "cv_spearman_rho_mean"]].mean()
    piv = agg.pivot(index="model_name", columns="tuning_status")
    comp_tbl = pd.DataFrame({
        "Untuned_R2": piv["cv_r2_mean"]["Untuned"],
        "Tuned_R2": piv["cv_r2_mean"]["Tuned"],
        "Delta_R2": piv["cv_r2_mean"]["Tuned"] - piv["cv_r2_mean"]["Untuned"],
        "Untuned_MAE": piv["cv_mae_mean"]["Untuned"],
        "Tuned_MAE": piv["cv_mae_mean"]["Tuned"],
        "Untuned_TrainR2": piv["train_r2_mean"]["Untuned"],
        "Tuned_TrainR2": piv["train_r2_mean"]["Tuned"],
        "Tuned_Rho": piv["cv_spearman_rho_mean"]["Tuned"],
    }).sort_values("Tuned_R2", ascending=False)
    print("\n=== STAGE 11 PRIMARY 6-METAL MEAN COMPARISON (FE1b) ===")
    print(comp_tbl.round(4).to_string())

    n6 = nested_df[nested_df["symbol"].isin(PREDICTIVE_6)].groupby("model_name", as_index=False)["nested_cv_r2_mean"].mean()
    print("\n=== NESTED 5x4 CV OPTIMISM CHECK (6-METAL MEAN R2) ===")
    m_n = comp_tbl.reset_index().merge(n6, on="model_name")[["model_name", "Untuned_R2", "nested_cv_r2_mean", "Tuned_R2"]]
    m_n["Optimism_Gap"] = m_n["Tuned_R2"] - m_n["nested_cv_r2_mean"]
    m_n["Net_Nested_Gain"] = m_n["nested_cv_r2_mean"] - m_n["Untuned_R2"]
    print(m_n.sort_values("nested_cv_r2_mean", ascending=False).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
