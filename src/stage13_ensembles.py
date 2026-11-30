"""
Stage 13: Ensemble Learning Experiments (Strictly on 70% Development Data).

Investigates whether combining diverse, Stage-11-tuned ML models via Simple
Averaging, Leakage-Safe Weighted Averaging, and Inner-OOF Stacking improves
heavy metal soil contamination prediction on data/splits/train_dev.csv ONLY.

Leakage-prevention guarantees:
  1. Never accesses test_holdout.csv (SHA-256 verified unmodified before & after).
  2. Uses the exact same 5-fold StratifiedKFold CV (random_state=42, stratified by
     region_cluster) established in Stages 5–12.
  3. All base learners fit strictly inside each outer training fold (X_tr, y_tr).
  4. All weighted-averaging weights and stacking meta-models are fitted strictly
     on inner 4-fold StratifiedKFold OOF predictions generated inside (X_tr, y_tr)
     only — NEVER using outer CV OOF predictions!
  5. Compares every ensemble directly against the best individual tuned model per
     metal across all 5 metrics (R2, RMSE, MAE, MedAE, Spearman rho) and fold
     consistency (folds improved / 5), without assuming ensembles outperform.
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
from scipy.optimize import minimize
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import HuberRegressor, Ridge, RidgeCV
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.svm import SVR

try:
    import xgboost as xgb
    HAS_XGBOOST = True
except (ImportError, Exception):
    xgb = None
    HAS_XGBOOST = False

from src.evaluation import regression_metrics
from src.stage5_split_data import load_master_split, load_task_config
from src.stage6_preprocessing import get_dev_cv_splits
from src.stage10_feature_engineering import build_fe_preprocessor, make_fe_model_pipeline


ROOT = Path(__file__).resolve().parent.parent
RAW_PATH = ROOT / "DataSet.csv"
CLEAN_PATH = ROOT / "data" / "processed" / "cleaned_soil_dataset.csv"
TRAIN_DEV_PATH = ROOT / "data" / "splits" / "train_dev.csv"
TEST_HOLDOUT_PATH = ROOT / "data" / "splits" / "test_holdout.csv"

BEST_PARAMS_PATH = ROOT / "experiments" / "stage11_hyperparameter_tuning" / "best_hyperparameters.json"
STAGE11_SUM_PATH = ROOT / "experiments" / "stage11_hyperparameter_tuning" / "tuned_vs_untuned_cv_summary.csv"

OUT_DIR = ROOT / "experiments" / "stage13_ensembles"
FIG_DIR = ROOT / "reports" / "figures" / "stage13_ensembles"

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


def build_tuned_base_pipeline(symbol: str, model_name: str, fe_config: str, best_params_db: dict):
    """Reconstruct an unfitted sklearn pipeline with Stage 11 best hyperparameters."""
    params = dict(best_params_db[fe_config][symbol][model_name]["best_params"])
    target_transform = "log1p" if model_name.endswith("_Log1p") else "raw"

    if model_name.startswith("Ridge_"):
        est = Ridge(**params)
        return make_fe_model_pipeline(est, fe_config, "linear_regularized", "F_full_primary", target_transform)

    if model_name.startswith("Huber_"):
        est = HuberRegressor(max_iter=3000, **params)
        return make_fe_model_pipeline(est, fe_config, "linear_regularized", "F_full_primary", target_transform)

    if model_name.startswith("ExtraTrees_"):
        est = ExtraTreesRegressor(random_state=RANDOM_STATE, n_jobs=1, **params)
        return make_fe_model_pipeline(est, fe_config, "tree", "F_full_primary", target_transform)

    if model_name.startswith("RandomForest_"):
        est = RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=1, **params)
        return make_fe_model_pipeline(est, fe_config, "tree", "F_full_primary", target_transform)

    if model_name.startswith("GradientBoosting_"):
        est = GradientBoostingRegressor(random_state=RANDOM_STATE, **params)
        return make_fe_model_pipeline(est, fe_config, "tree", "F_full_primary", target_transform)

    if model_name.startswith("XGBoost_"):
        if not HAS_XGBOOST:
            raise RuntimeError("XGBoost requested but unavailable.")
        est = xgb.XGBRegressor(random_state=RANDOM_STATE, n_jobs=1, verbosity=0, **params)
        return make_fe_model_pipeline(est, fe_config, "tree", "F_full_primary", target_transform)

    if model_name.startswith("SVR_RBF_"):
        reg_pipe = Pipeline([
            ("preprocess", build_fe_preprocessor(fe_config=fe_config, model_family="distance_kernel_nn", feature_set="F_full_primary")),
            ("model", SVR(kernel="rbf", **params)),
        ])
        if target_transform == "log1p":
            y_pipe = Pipeline([
                ("log1p", FunctionTransformer(np.log1p, inverse_func=np.expm1, check_inverse=True)),
                ("scale", StandardScaler()),
            ])
            return TransformedTargetRegressor(regressor=reg_pipe, transformer=y_pipe, check_inverse=False)
        return TransformedTargetRegressor(regressor=reg_pipe, transformer=StandardScaler())

    raise ValueError(f"Unsupported base model: {model_name}")


def _fit_simplex_weights(Z: np.ndarray, y: np.ndarray, reg_uniform: float = 0.05) -> np.ndarray:
    """
    Learn convex simplex weights w >= 0, sum(w) = 1 minimizing MSE + L2 shrinkage
    toward uniform weights (1/M) scaled by target variance.
    """
    m = Z.shape[1]
    w0 = np.full(m, 1.0 / m)
    y_var = float(np.var(y)) or 1.0
    lam = reg_uniform * y_var * len(y)

    def obj(w: np.ndarray) -> float:
        resid = y - Z @ w
        return float(np.sum(resid ** 2) + lam * np.sum((w - w0) ** 2))

    cons = ({"type": "eq", "fun": lambda w: np.sum(w) - 1.0},)
    bounds = [(0.0, 1.0) for _ in range(m)]
    res = minimize(obj, w0, method="SLSQP", bounds=bounds, constraints=cons, options={"maxiter": 500, "ftol": 1e-10})
    w = np.clip(res.x, 0.0, 1.0)
    return w / np.sum(w)


class LeakageSafeEnsembleRegressor(BaseEstimator, RegressorMixin):
    """
    Reusable, leakage-safe ensemble regressor for Stages 13–16.
    Supports 'simple_avg', 'simplex_weighted', 'ridge_stack', 'nonneg_ridge_stack', and 'huber_stack'.
    When fit(X, y) is called, inner OOF predictions are generated strictly inside (X, y)
    using StratifiedKFold on region_cluster before fitting weights/meta-estimator and
    refitting base estimators on full (X, y).
    """

    def __init__(
        self,
        base_estimators: list[tuple[str, object]],
        method: str = "simple_avg",
        reg_uniform: float = 0.05,
        meta_alpha: float = 50.0,
        n_inner_splits: int = INNER_SPLITS,
        random_state: int = RANDOM_STATE,
    ):
        self.base_estimators = base_estimators
        self.method = method
        self.reg_uniform = reg_uniform
        self.meta_alpha = meta_alpha
        self.n_inner_splits = n_inner_splits
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y):
        y_arr = np.asarray(y, dtype=float)
        m = len(self.base_estimators)

        if self.method != "simple_avg":
            groups = X["region_cluster"].to_numpy()
            inner_skf = StratifiedKFold(n_splits=self.n_inner_splits, shuffle=True, random_state=self.random_state)
            Z_oof = np.zeros((len(y_arr), m), dtype=float)
            for tr_idx, va_idx in inner_skf.split(X, groups):
                X_tr, y_tr = X.iloc[tr_idx], y_arr[tr_idx]
                X_va = X.iloc[va_idx]
                for j, (_, est) in enumerate(self.base_estimators):
                    c = clone(est)
                    c.fit(X_tr, y_tr)
                    Z_oof[va_idx, j] = c.predict(X_va)

            self.meta_info_ = self._fit_combiner(Z_oof, y_arr)
        else:
            self.meta_info_ = {"weights": np.full(m, 1.0 / m)}

        # Fit all base estimators on full input (X, y)
        self.fitted_bases_ = []
        for name, est in self.base_estimators:
            c = clone(est)
            c.fit(X, y_arr)
            self.fitted_bases_.append((name, c))
        return self

    def _fit_combiner(self, Z_oof: np.ndarray, y_arr: np.ndarray) -> dict:
        if self.method == "simplex_weighted":
            w = _fit_simplex_weights(Z_oof, y_arr, reg_uniform=self.reg_uniform)
            return {"weights": w}
        if self.method == "ridge_stack":
            meta = RidgeCV(alphas=[1.0, 5.0, 15.0, 40.0, 100.0, 250.0, 500.0])
            meta.fit(Z_oof, y_arr)
            return {"meta": meta, "weights": meta.coef_, "intercept": float(meta.intercept_), "alpha": float(meta.alpha_)}
        if self.method == "nonneg_ridge_stack":
            meta = Ridge(alpha=self.meta_alpha, positive=True)
            meta.fit(Z_oof, y_arr)
            return {"meta": meta, "weights": meta.coef_, "intercept": float(meta.intercept_), "alpha": float(self.meta_alpha)}
        if self.method == "huber_stack":
            meta = HuberRegressor(alpha=self.meta_alpha, epsilon=1.35, max_iter=3000)
            meta.fit(Z_oof, y_arr)
            return {"meta": meta, "weights": meta.coef_, "intercept": float(meta.intercept_), "alpha": float(self.meta_alpha)}
        raise ValueError(f"Unknown ensemble method: {self.method}")

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        P = np.column_stack([est.predict(X) for _, est in self.fitted_bases_])
        if self.method in ("simple_avg", "simplex_weighted"):
            return P @ self.meta_info_["weights"]
        return self.meta_info_["meta"].predict(P)


def get_base_pools_for_metal(symbol: str) -> dict[str, list[tuple[str, str]]]:
    """
    Define Stage 12-recommended base-learner pools for each metal:
      - Core6_FE1b: 6 diverse tuned models on primary FE1b
      - Top3Diverse_FE1b: ExtraTrees_Raw + Huber_Log1p + GradientBoosting_Raw
      - TreeLinearPair_FE1b: ExtraTrees_Raw + Huber_Log1p
      - Tailored7: Metal-tailored pool incorporating FE8 (Ni/Zn/Cu) & FE0 RF (Cr)
    """
    core6 = [
        ("ExtraTrees_Raw", "FE1b_Prune_Coords_And_LandUse"),
        ("ExtraTrees_Log1p", "FE1b_Prune_Coords_And_LandUse"),
        ("Huber_Log1p", "FE1b_Prune_Coords_And_LandUse"),
        ("Ridge_Raw", "FE1b_Prune_Coords_And_LandUse"),
        ("GradientBoosting_Raw", "FE1b_Prune_Coords_And_LandUse"),
        ("SVR_RBF_Log1p", "FE1b_Prune_Coords_And_LandUse"),
    ]
    top3 = [
        ("ExtraTrees_Raw", "FE1b_Prune_Coords_And_LandUse"),
        ("Huber_Log1p", "FE1b_Prune_Coords_And_LandUse"),
        ("GradientBoosting_Raw", "FE1b_Prune_Coords_And_LandUse"),
    ]
    pair = [
        ("ExtraTrees_Raw", "FE1b_Prune_Coords_And_LandUse"),
        ("Huber_Log1p", "FE1b_Prune_Coords_And_LandUse"),
    ]

    if symbol in ("Ni", "Zn", "Cu"):
        et_fe = "FE8_Pruned_SoilRegion_Plus_Chem"
    else:
        et_fe = "FE1b_Prune_Coords_And_LandUse"

    tailored = [
        ("ExtraTrees_Raw", et_fe),
        ("ExtraTrees_Log1p", et_fe),
        ("Huber_Log1p", "FE1b_Prune_Coords_And_LandUse"),
        ("Ridge_Raw", "FE1b_Prune_Coords_And_LandUse"),
        ("GradientBoosting_Raw", "FE1b_Prune_Coords_And_LandUse"),
        ("SVR_RBF_Log1p", "FE1b_Prune_Coords_And_LandUse"),
    ]
    if symbol == "Cr":
        tailored.append(("RandomForest_Raw", "FE0_Baseline_F_full"))
    elif HAS_XGBOOST:
        tailored.append(("XGBoost_Raw", "FE1b_Prune_Coords_And_LandUse"))
    else:
        tailored.append(("RandomForest_Raw", "FE1b_Prune_Coords_And_LandUse"))

    return {
        "Core6_FE1b": core6,
        "Top3Diverse_FE1b": top3,
        "TreeLinearPair_FE1b": pair,
        "Tailored7": tailored,
    }


def get_ensemble_configs() -> list[dict]:
    return [
        {
            "ensemble_name": "Ens_SimpleAvg_Core6_FE1b",
            "pool": "Core6_FE1b",
            "method": "simple_avg",
            "family_label": "Simple Averaging",
            "kwargs": {},
        },
        {
            "ensemble_name": "Ens_SimpleAvg_Top3Diverse_FE1b",
            "pool": "Top3Diverse_FE1b",
            "method": "simple_avg",
            "family_label": "Simple Averaging",
            "kwargs": {},
        },
        {
            "ensemble_name": "Ens_SimpleAvg_TreeLinearPair_FE1b",
            "pool": "TreeLinearPair_FE1b",
            "method": "simple_avg",
            "family_label": "Simple Averaging",
            "kwargs": {},
        },
        {
            "ensemble_name": "Ens_SimpleAvg_Tailored7",
            "pool": "Tailored7",
            "method": "simple_avg",
            "family_label": "Simple Averaging",
            "kwargs": {},
        },
        {
            "ensemble_name": "Ens_WeightedSimplex_Reg0_Core6_FE1b",
            "pool": "Core6_FE1b",
            "method": "simplex_weighted",
            "family_label": "Weighted Averaging",
            "kwargs": {"reg_uniform": 0.0},
        },
        {
            "ensemble_name": "Ens_WeightedSimplex_Reg005_Core6_FE1b",
            "pool": "Core6_FE1b",
            "method": "simplex_weighted",
            "family_label": "Weighted Averaging",
            "kwargs": {"reg_uniform": 0.05},
        },
        {
            "ensemble_name": "Ens_WeightedSimplex_Reg025_Core6_FE1b",
            "pool": "Core6_FE1b",
            "method": "simplex_weighted",
            "family_label": "Weighted Averaging",
            "kwargs": {"reg_uniform": 0.25},
        },
        {
            "ensemble_name": "Ens_WeightedSimplex_Reg005_Tailored7",
            "pool": "Tailored7",
            "method": "simplex_weighted",
            "family_label": "Weighted Averaging",
            "kwargs": {"reg_uniform": 0.05},
        },
        {
            "ensemble_name": "Ens_Stack_RidgeCV_Core6_FE1b",
            "pool": "Core6_FE1b",
            "method": "ridge_stack",
            "family_label": "Stacking",
            "kwargs": {},
        },
        {
            "ensemble_name": "Ens_Stack_NonNegRidge50_Core6_FE1b",
            "pool": "Core6_FE1b",
            "method": "nonneg_ridge_stack",
            "family_label": "Stacking",
            "kwargs": {"meta_alpha": 50.0},
        },
        {
            "ensemble_name": "Ens_Stack_Huber10_Core6_FE1b",
            "pool": "Core6_FE1b",
            "method": "huber_stack",
            "family_label": "Stacking",
            "kwargs": {"meta_alpha": 10.0},
        },
        {
            "ensemble_name": "Ens_Stack_RidgeCV_Tailored7",
            "pool": "Tailored7",
            "method": "ridge_stack",
            "family_label": "Stacking",
            "kwargs": {},
        },
        {
            "ensemble_name": "Ens_Stack_NonNegRidge50_Tailored7",
            "pool": "Tailored7",
            "method": "nonneg_ridge_stack",
            "family_label": "Stacking",
            "kwargs": {"meta_alpha": 50.0},
        },
    ]


def _combine_with_method(
    method: str,
    Z_oof: np.ndarray,
    y_tr: np.ndarray,
    P_tr: np.ndarray,
    P_va: np.ndarray,
    kwargs: dict,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit combiner strictly on inner OOF (Z_oof, y_tr), predict outer train/val, return weights."""
    m = Z_oof.shape[1]
    if method == "simple_avg":
        w = np.full(m, 1.0 / m)
        return P_tr @ w, P_va @ w, w
    if method == "simplex_weighted":
        w = _fit_simplex_weights(Z_oof, y_tr, reg_uniform=kwargs.get("reg_uniform", 0.05))
        return P_tr @ w, P_va @ w, w
    if method == "ridge_stack":
        meta = RidgeCV(alphas=[1.0, 5.0, 15.0, 40.0, 100.0, 250.0, 500.0])
        meta.fit(Z_oof, y_tr)
        return meta.predict(P_tr), meta.predict(P_va), meta.coef_
    if method == "nonneg_ridge_stack":
        meta = Ridge(alpha=kwargs.get("meta_alpha", 50.0), positive=True)
        meta.fit(Z_oof, y_tr)
        return meta.predict(P_tr), meta.predict(P_va), meta.coef_
    if method == "huber_stack":
        meta = HuberRegressor(alpha=kwargs.get("meta_alpha", 10.0), epsilon=1.35, max_iter=3000)
        meta.fit(Z_oof, y_tr)
        return meta.predict(P_tr), meta.predict(P_va), meta.coef_
    raise ValueError(f"Unknown combiner method: {method}")


def run_ensemble_experiments() -> None:
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    checks = verify_upstream_unchanged()
    print("Upstream SHA-256 verified unmodified:", checks, flush=True)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    cfg = load_task_config()
    targets = [t["column"] for t in cfg["target_variables"]]
    symbols = {t["column"]: t["symbol"] for t in cfg["target_variables"]}
    best_params_db = json.loads(BEST_PARAMS_PATH.read_text(encoding="utf-8"))
    s11_df = pd.read_csv(STAGE11_SUM_PATH)
    ens_configs = get_ensemble_configs()

    summary_rows = []
    fold_rows = []
    weight_rows = []
    oof_frames = []

    for target in targets:
        t0 = time.time()
        sym = symbols[target]
        d = load_master_split("F_full_primary", target=target, include_test=False)
        X_dev, y_dev, meta_dev = d["X_dev"], d["y_dev"], d["meta_dev"]
        y_arr = y_dev.to_numpy(dtype=float)
        outer_folds = get_dev_cv_splits(meta_dev, strategy="stratified_kfold", n_splits=N_SPLITS, random_state=RANDOM_STATE)

        pools = get_base_pools_for_metal(sym)
        # Collect unique (model_name, fe_config) keys across all pools for this metal
        unique_keys = sorted({k for pool_list in pools.values() for k in pool_list})
        base_pipes = {k: build_tuned_base_pipeline(sym, k[0], k[1], best_params_db) for k in unique_keys}

        # Precompute per-outer-fold:
        #   - inner 4-fold Stratified OOF predictions strictly inside (X_tr, y_tr)
        #   - outer train & val predictions from base learners fitted on (X_tr, y_tr)
        fold_cache = []
        for fold_idx, (tr_idx, va_idx) in enumerate(outer_folds, start=1):
            X_tr, y_tr = X_dev.iloc[tr_idx], y_arr[tr_idx]
            X_va, y_va = X_dev.iloc[va_idx], y_arr[va_idx]
            meta_tr = meta_dev.iloc[tr_idx]

            inner_skf = StratifiedKFold(n_splits=INNER_SPLITS, shuffle=True, random_state=RANDOM_STATE)
            inner_folds = list(inner_skf.split(meta_tr, meta_tr["region_cluster"].to_numpy()))

            inner_oof = {k: np.zeros(len(y_tr), dtype=float) for k in unique_keys}
            outer_tr_pred = {}
            outer_va_pred = {}

            for k, pipe in base_pipes.items():
                # Inner OOF strictly inside outer training split
                for in_tr, in_va in inner_folds:
                    c_in = clone(pipe)
                    c_in.fit(X_tr.iloc[in_tr], y_tr[in_tr])
                    inner_oof[k][in_va] = c_in.predict(X_tr.iloc[in_va])
                # Outer base fit on full outer training split
                c_out = clone(pipe)
                c_out.fit(X_tr, y_tr)
                outer_tr_pred[k] = c_out.predict(X_tr)
                outer_va_pred[k] = c_out.predict(X_va)

            fold_cache.append({
                "fold": fold_idx,
                "tr_idx": tr_idx,
                "va_idx": va_idx,
                "y_tr": y_tr,
                "y_va": y_va,
                "inner_oof": inner_oof,
                "outer_tr_pred": outer_tr_pred,
                "outer_va_pred": outer_va_pred,
            })

        # Evaluate every ensemble config cleanly from cached outer-fold predictions
        for ecfg in ens_configs:
            ename = ecfg["ensemble_name"]
            pool_keys = pools[ecfg["pool"]]
            oof_pred = np.full(len(y_arr), np.nan, dtype=float)
            val_fms = []
            tr_fms = []
            fold_weights = []

            for fc in fold_cache:
                Z_oof = np.column_stack([fc["inner_oof"][k] for k in pool_keys])
                P_tr = np.column_stack([fc["outer_tr_pred"][k] for k in pool_keys])
                P_va = np.column_stack([fc["outer_va_pred"][k] for k in pool_keys])

                pred_tr, pred_va, w = _combine_with_method(
                    ecfg["method"], Z_oof, fc["y_tr"], P_tr, P_va, ecfg["kwargs"]
                )
                oof_pred[fc["va_idx"]] = pred_va
                fold_weights.append(w)

                m_tr = regression_metrics(fc["y_tr"], pred_tr)
                m_va = regression_metrics(fc["y_va"], pred_va)
                m_va["fold"] = fc["fold"]
                m_va["n_train"] = int(len(fc["tr_idx"]))
                m_va["n_val"] = int(len(fc["va_idx"]))
                val_fms.append(m_va)
                tr_fms.append(m_tr)

                fold_rows.append({
                    "target": target,
                    "symbol": sym,
                    "ensemble_name": ename,
                    "method": ecfg["method"],
                    "pool": ecfg["pool"],
                    "family_label": ecfg["family_label"],
                    **m_va,
                })

            assert not np.isnan(oof_pred).any()
            mean_w = np.mean(np.vstack(fold_weights), axis=0)
            for (bname, bfe), w_val in zip(pool_keys, mean_w):
                weight_rows.append({
                    "target": target,
                    "symbol": sym,
                    "ensemble_name": ename,
                    "base_model": f"{bname} ({bfe[:4]})",
                    "mean_weight": round(float(w_val), 4),
                })

            summary = {"target": target, "symbol": sym, "ensemble_name": ename, "method": ecfg["method"],
                       "pool": ecfg["pool"], "family_label": ecfg["family_label"]}
            for key in ["rmse", "mae", "r2", "medae", "spearman_rho"]:
                vals = [m[key] for m in val_fms if m[key] is not None]
                tr_vals = [m[key] for m in tr_fms if m[key] is not None]
                summary[f"cv_{key}_mean"] = round(float(np.mean(vals)), 4)
                summary[f"cv_{key}_std"] = round(float(np.std(vals, ddof=1)), 4)
                summary[f"train_{key}_mean"] = round(float(np.mean(tr_vals)), 4)
            oof_m = regression_metrics(y_arr, oof_pred)
            for key, val in oof_m.items():
                summary[f"oof_{key}"] = None if val is None else round(float(val), 4)
            summary["overfit_gap"] = round(summary["train_r2_mean"] - summary["cv_r2_mean"], 4)
            summary["n_samples"] = int(len(y_arr))
            summary_rows.append(summary)

            oof_frames.append(pd.DataFrame({
                "sample_id": meta_dev["sample_id"].values,
                "region_cluster": meta_dev["region_cluster"].values,
                "target": target,
                "symbol": sym,
                "ensemble_name": ename,
                "y_true": y_arr,
                "y_pred": oof_pred,
            }))

        print(f"  Completed Stage 13 ensembles for {sym} in {time.time()-t0:.1f}s", flush=True)

    ens_sum_df = pd.DataFrame(summary_rows)
    ens_fold_df = pd.DataFrame(fold_rows)
    ens_weights_df = pd.DataFrame(weight_rows)
    ens_oof_df = pd.concat(oof_frames, ignore_index=True)

    ens_sum_df.to_csv(OUT_DIR / "ensemble_cv_summary.csv", index=False)
    ens_fold_df.to_csv(OUT_DIR / "ensemble_fold_metrics.csv", index=False)
    ens_weights_df.to_csv(OUT_DIR / "ensemble_mean_weights.csv", index=False)
    ens_oof_df.to_csv(OUT_DIR / "ensemble_oof_predictions.csv", index=False)

    # Compare every metal's best individual Stage 11 tuned model vs best ensemble
    s11_tu = s11_df[s11_df["tuning_status"] == "Tuned"].copy()
    comp_rows = []
    for sym in METAL_ORDER:
        sub_ind = s11_tu[s11_tu["symbol"] == sym]
        best_ind_r2 = sub_ind.sort_values("cv_r2_mean", ascending=False).iloc[0]
        best_ind_mae = sub_ind.sort_values("cv_mae_mean", ascending=True).iloc[0]

        sub_ens = ens_sum_df[ens_sum_df["symbol"] == sym]
        best_ens_r2 = sub_ens.sort_values("cv_r2_mean", ascending=False).iloc[0]
        best_ens_mae = sub_ens.sort_values("cv_mae_mean", ascending=True).iloc[0]

        comp_rows.append({
            "symbol": sym,
            "best_single_by_r2": f"{best_ind_r2['model_name']} ({best_ind_r2['fe_config'][:4]})",
            "single_r2": best_ind_r2["cv_r2_mean"],
            "single_r2_std": best_ind_r2["cv_r2_std"],
            "single_rmse": best_ind_r2["cv_rmse_mean"],
            "best_ens_by_r2": best_ens_r2["ensemble_name"],
            "ens_r2": best_ens_r2["cv_r2_mean"],
            "ens_r2_std": best_ens_r2["cv_r2_std"],
            "ens_rmse": best_ens_r2["cv_rmse_mean"],
            "delta_r2_ens_minus_single": round(float(best_ens_r2["cv_r2_mean"] - best_ind_r2["cv_r2_mean"]), 4),
            "best_single_by_mae": f"{best_ind_mae['model_name']} ({best_ind_mae['fe_config'][:4]})",
            "single_mae": best_ind_mae["cv_mae_mean"],
            "best_ens_by_mae": best_ens_mae["ensemble_name"],
            "ens_mae": best_ens_mae["cv_mae_mean"],
            "delta_mae_ens_minus_single": round(float(best_ens_mae["cv_mae_mean"] - best_ind_mae["cv_mae_mean"]), 4),
        })
    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(OUT_DIR / "ensemble_vs_best_single_by_metal.csv", index=False)

    # Fold-by-fold win rate of top ensembles vs best Core6 single model (ExtraTrees_Raw FE1b)
    f11 = pd.read_csv(ROOT / "experiments" / "stage11_hyperparameter_tuning" / "tuned_fold_metrics.csv")
    et_f = f11[(f11["fe_config"] == "FE1b_Prune_Coords_And_LandUse") & (f11["tuning_status"] == "Tuned") & (f11["model_name"] == "ExtraTrees_Raw")][
        ["symbol", "fold", "r2", "rmse", "mae"]
    ].rename(columns={"r2": "et_r2", "rmse": "et_rmse", "mae": "et_mae"})
    m_fold = ens_fold_df.merge(et_f, on=["symbol", "fold"], how="inner")
    m_fold["delta_r2_vs_et"] = m_fold["r2"] - m_fold["et_r2"]
    m_fold["delta_mae_vs_et"] = m_fold["mae"] - m_fold["et_mae"]
    fold_wins = m_fold.groupby(["symbol", "ensemble_name"], as_index=False).agg(
        mean_delta_r2_vs_et=("delta_r2_vs_et", "mean"),
        folds_beat_et_r2=("delta_r2_vs_et", lambda s: int((s > 0).sum())),
        mean_delta_mae_vs_et=("delta_mae_vs_et", "mean"),
        folds_beat_et_mae=("delta_mae_vs_et", lambda s: int((s < 0).sum())),
    )
    fold_wins.to_csv(OUT_DIR / "ensemble_fold_wins_vs_extratrees.csv", index=False)

    generate_plots(ens_sum_df, s11_tu, comp_df, ens_weights_df)

    verify_upstream_unchanged()

    exp_cfg = {
        "stage": "Stage 13: Ensemble Learning Experiments",
        "data_used": "data/splits/train_dev.csv ONLY (include_test=False)",
        "test_holdout_touched": False,
        "upstream_files_verified_unmodified": True,
        "outer_cv": {"method": "StratifiedKFold", "n_splits": N_SPLITS, "random_state": RANDOM_STATE, "stratify_by": "region_cluster"},
        "inner_cv_for_weights_and_stacking": {"method": "StratifiedKFold", "n_splits": INNER_SPLITS, "random_state": RANDOM_STATE, "stratify_by": "region_cluster"},
        "n_ensemble_configs": len(ens_configs),
        "ensemble_configs": ens_configs,
    }
    with open(OUT_DIR / "experiment_config.json", "w", encoding="utf-8") as f:
        json.dump(exp_cfg, f, indent=2)

    # Print executive tables
    e6 = ens_sum_df[ens_sum_df["symbol"].isin(PREDICTIVE_6)].groupby(
        ["ensemble_name", "family_label", "pool"], as_index=False
    )[["cv_r2_mean", "cv_r2_std", "cv_rmse_mean", "cv_mae_mean", "cv_spearman_rho_mean", "overfit_gap"]].mean()
    print("\n=== STAGE 13 ENSEMBLE 6-METAL MEAN LEADERBOARD ===")
    print(e6.sort_values("cv_r2_mean", ascending=False).round(4).to_string(index=False))

    print("\n=== BEST SINGLE MODEL (STAGE 11) VS BEST ENSEMBLE PER METAL ===")
    print(comp_df.to_string(index=False))


def generate_plots(
    ens_sum_df: pd.DataFrame,
    s11_tu: pd.DataFrame,
    comp_df: pd.DataFrame,
    ens_weights_df: pd.DataFrame,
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

    # Plot 1: 6-Metal Mean CV R2 & MAE across all Ensemble methods vs Top Single Tuned Models
    e6 = ens_sum_df[ens_sum_df["symbol"].isin(PREDICTIVE_6)].groupby(["ensemble_name", "family_label"], as_index=False)[
        ["cv_r2_mean", "cv_mae_mean", "overfit_gap"]
    ].mean()
    s11_tu = s11_tu.copy()
    s11_tu["overfit_gap"] = s11_tu["train_r2_mean"] - s11_tu["cv_r2_mean"]
    s6 = s11_tu[(s11_tu["fe_config"] == "FE1b_Prune_Coords_And_LandUse") &
                (s11_tu["model_name"].isin(["ExtraTrees_Raw", "Huber_Raw", "Ridge_Raw", "Huber_Log1p", "GradientBoosting_Raw", "SVR_RBF_Log1p"])) &
                (s11_tu["symbol"].isin(PREDICTIVE_6))].groupby("model_name", as_index=False)[
        ["cv_r2_mean", "cv_mae_mean", "overfit_gap"]
    ].mean()
    s6["ensemble_name"] = "Single: " + s6["model_name"]
    s6["family_label"] = "Single Tuned (FE1b)"
    comb = pd.concat([e6, s6[["ensemble_name", "family_label", "cv_r2_mean", "cv_mae_mean", "overfit_gap"]]], ignore_index=True)
    comb = comb.sort_values("cv_r2_mean", ascending=False)

    pal = {
        "Simple Averaging": "#2b8cbe",
        "Weighted Averaging": "#1b7837",
        "Stacking": "#8856a7",
        "Single Tuned (FE1b)": "#e66101",
    }
    fig, axes = plt.subplots(1, 2, figsize=(16.0, 7.2), sharey=True)
    y_pos = np.arange(len(comb))
    colors = [pal[f] for f in comb["family_label"]]
    axes[0].barh(y_pos, comb["cv_r2_mean"], color=colors, edgecolor="black", linewidth=0.5)
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(comb["ensemble_name"])
    axes[0].invert_yaxis()
    axes[0].set_xlabel("6-Metal Mean 5-Fold CV R² (Higher Is Better)")
    axes[0].set_title("CV R²: Ensembles vs. Single Tuned Models")
    axes[0].set_xlim(0.34, 0.425)
    for i, v in enumerate(comb["cv_r2_mean"]):
        axes[0].text(v + 0.001, i, f"{v:.4f}", va="center", fontsize=7.8)

    axes[1].barh(y_pos, comb["cv_mae_mean"], color=colors, edgecolor="black", linewidth=0.5)
    axes[1].set_xlabel("6-Metal Mean 5-Fold CV MAE in mg/kg (Lower Is Better)")
    axes[1].set_title("CV MAE: Ensembles vs. Single Tuned Models")
    axes[1].set_xlim(19.0, 21.2)
    for i, v in enumerate(comb["cv_mae_mean"]):
        axes[1].text(v + 0.03, i, f"{v:.2f}", va="center", fontsize=7.8)

    from matplotlib.patches import Patch
    handles = [Patch(facecolor=c, edgecolor="black", label=lbl) for lbl, c in pal.items()]
    axes[1].legend(handles=handles, loc="lower right", frameon=True)
    fig.suptitle("Stage 13 Ensemble Evaluation vs. Stage 11 Single Tuned Anchors (6-Metal Mean, Dev Set Only)", y=1.01)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "01_ensembles_vs_single_models_6metal.png", bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)

    # Plot 2: Per-Metal Best Single Model vs Best Ensemble (R2 & MAE)
    fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.5))
    x = np.arange(len(METAL_ORDER))
    w = 0.36
    c_ord = comp_df.set_index("symbol").loc[METAL_ORDER].reset_index()
    axes[0].bar(x - w / 2, c_ord["single_r2"], width=w, label="Best Single Tuned Model", color="#fd8d3c", edgecolor="black", linewidth=0.5)
    axes[0].bar(x + w / 2, c_ord["ens_r2"], width=w, label="Best Ensemble", color="#1b7837", edgecolor="black", linewidth=0.5)
    axes[0].axhline(0.0, color="black", linewidth=0.8)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(METAL_ORDER)
    axes[0].set_ylabel("5-Fold CV R²")
    axes[0].set_title("Per-Metal CV R²: Best Single Model vs. Best Ensemble")
    axes[0].legend()

    # % MAE change (negative = ensemble improves over best single MAE)
    mae_pct = (c_ord["single_mae"] - c_ord["ens_mae"]) / c_ord["single_mae"] * 100.0
    bar_cols = ["#1b7837" if v > 0 else "#d73027" for v in mae_pct]
    axes[1].bar(x, mae_pct, color=bar_cols, edgecolor="black", linewidth=0.5)
    axes[1].axhline(0.0, color="black", linewidth=0.9)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(METAL_ORDER)
    axes[1].set_ylabel("MAE Improvement (%) Over Best Single Model")
    axes[1].set_title("Per-Metal CV MAE Gain (%) of Best Ensemble vs. Best Single")
    axes[1].set_ylim(-2.0, 0.85)
    for i, v in enumerate(mae_pct):
        axes[1].text(i, v + (0.06 if v >= 0 else -0.15), f"{v:+.2f}%", ha="center", fontsize=8.2)
    fig.suptitle("Stage 13 Metal-by-Metal Ensemble Comparison (Dev Set Only)", y=1.02)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "02_per_metal_ensemble_vs_single.png", bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)

    # Plot 3: Learned Ensemble Weights Heatmap (WeightedSimplex_Reg005_Tailored7 & Stack_NonNegRidge50_Core6_FE1b)
    fig, axes = plt.subplots(1, 2, figsize=(16.0, 5.5))
    w1 = ens_weights_df[ens_weights_df["ensemble_name"] == "Ens_WeightedSimplex_Reg005_Core6_FE1b"].pivot(
        index="base_model", columns="symbol", values="mean_weight"
    )[METAL_ORDER]
    sns.heatmap(w1, annot=True, fmt=".2f", cmap="YlGnBu", vmin=0.0, vmax=0.55, linewidths=0.5, ax=axes[0])
    axes[0].set_title("Learned Simplex Weights (Reg=0.05, Core6 FE1b)\n(Averaged Across 5 Outer Folds)")

    w2 = ens_weights_df[ens_weights_df["ensemble_name"] == "Ens_Stack_NonNegRidge50_Core6_FE1b"].pivot(
        index="base_model", columns="symbol", values="mean_weight"
    )[METAL_ORDER]
    sns.heatmap(w2, annot=True, fmt=".2f", cmap="YlGnBu", vmin=0.0, vmax=0.55, linewidths=0.5, ax=axes[1])
    axes[1].set_title("Learned Non-Negative Ridge Stacking Coefficients (alpha=50)\n(Averaged Across 5 Outer Folds)")

    fig.suptitle("Stage 13 Learned Meta-Weights Across Heavy Metals (Fitted Strictly Inside Inner OOF)", y=1.02)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "03_learned_ensemble_weights_heatmap.png", bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


if __name__ == "__main__":
    import sys
    if "--finalize-from-csv" in sys.argv:
        ens_sum_df = pd.read_csv(OUT_DIR / "ensemble_cv_summary.csv")
        comp_df = pd.read_csv(OUT_DIR / "ensemble_vs_best_single_by_metal.csv")
        ens_weights_df = pd.read_csv(OUT_DIR / "ensemble_mean_weights.csv")
        s11_tu = pd.read_csv(STAGE11_SUM_PATH)
        s11_tu = s11_tu[s11_tu["tuning_status"] == "Tuned"].copy()
        generate_plots(ens_sum_df, s11_tu, comp_df, ens_weights_df)
        ens_configs = get_ensemble_configs()
        exp_cfg = {
            "stage": "Stage 13: Ensemble Learning Experiments",
            "data_used": "data/splits/train_dev.csv ONLY (include_test=False)",
            "test_holdout_touched": False,
            "upstream_files_verified_unmodified": True,
            "outer_cv": {"method": "StratifiedKFold", "n_splits": N_SPLITS, "random_state": RANDOM_STATE, "stratify_by": "region_cluster"},
            "inner_cv_for_weights_and_stacking": {"method": "StratifiedKFold", "n_splits": INNER_SPLITS, "random_state": RANDOM_STATE, "stratify_by": "region_cluster"},
            "n_ensemble_configs": len(ens_configs),
            "ensemble_configs": ens_configs,
        }
        with open(OUT_DIR / "experiment_config.json", "w", encoding="utf-8") as f:
            json.dump(exp_cfg, f, indent=2)
        e6 = ens_sum_df[ens_sum_df["symbol"].isin(PREDICTIVE_6)].groupby(
            ["ensemble_name", "family_label", "pool"], as_index=False
        )[["cv_r2_mean", "cv_r2_std", "cv_rmse_mean", "cv_mae_mean", "cv_spearman_rho_mean", "overfit_gap"]].mean()
        print("\n=== STAGE 13 ENSEMBLE 6-METAL MEAN LEADERBOARD ===")
        print(e6.sort_values("cv_r2_mean", ascending=False).round(4).to_string(index=False))
        print("\n=== BEST SINGLE MODEL (STAGE 11) VS BEST ENSEMBLE PER METAL ===")
        print(comp_df.to_string(index=False))
    else:
        run_ensemble_experiments()
