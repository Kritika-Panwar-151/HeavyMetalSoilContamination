"""
Module 3: Leakage-Safe Experiment Laboratory Runner for Stage 16 Dashboard.

Executes custom ML experiments strictly on the 70% development dataset
(`data/splits/train_dev.csv`, include_test=False) using the project's exact
5-fold StratifiedKFold CV (random_state=42, stratified by region_cluster),
and persists reproducible experiment records to
`experiments/stage16_dashboard/lab_experiments.jsonl`.
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import HuberRegressor, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.svm import SVR

from src.dashboard.data_loader import ROOT, TRAIN_DEV_PATH, sha256_file
from src.evaluation import evaluate_cv_pipeline
from src.stage5_split_data import load_master_split, load_task_config
from src.stage6_preprocessing import get_dev_cv_splits
from src.stage10_feature_engineering import build_fe_preprocessor, make_fe_model_pipeline


RANDOM_STATE = 42
LAB_DIR = ROOT / "experiments" / "stage16_dashboard"
LAB_LOG_PATH = LAB_DIR / "lab_experiments.jsonl"

SUPPORTED_FE_CONFIGS = [
    "FE1b_Prune_Coords_And_LandUse",
    "FE0_Baseline_F_full",
    "FE1a_Prune_Coords_SoilRegion",
    "FE2_Compositional_Texture",
    "FE3_Soil_Chemistry_Indices",
    "FE8_Pruned_SoilRegion_Plus_Chem",
    "FE9_Pruned_SoilRegion_Plus_RegInter",
]

MODEL_SPECS: dict[str, dict[str, Any]] = {
    "ExtraTrees": {
        "family": "ExtraTrees",
        "model_family": "tree",
        "params": {
            "n_estimators": {"type": "int", "min": 10, "max": 600, "default": 300},
            "max_depth": {"type": "int_or_none", "min": 2, "max": 30, "default": None},
            "min_samples_leaf": {"type": "int", "min": 1, "max": 30, "default": 5},
            "max_features": {"type": "float_or_sqrt", "min": 0.2, "max": 1.0, "default": "sqrt"},
        },
    },
    "RandomForest": {
        "family": "RandomForest",
        "model_family": "tree",
        "params": {
            "n_estimators": {"type": "int", "min": 10, "max": 600, "default": 300},
            "max_depth": {"type": "int_or_none", "min": 2, "max": 30, "default": None},
            "min_samples_leaf": {"type": "int", "min": 1, "max": 30, "default": 5},
            "max_features": {"type": "float_or_sqrt", "min": 0.2, "max": 1.0, "default": "sqrt"},
        },
    },
    "GradientBoosting": {
        "family": "GradientBoosting",
        "model_family": "tree",
        "params": {
            "n_estimators": {"type": "int", "min": 20, "max": 400, "default": 100},
            "learning_rate": {"type": "float", "min": 0.005, "max": 0.5, "default": 0.05},
            "max_depth": {"type": "int", "min": 1, "max": 8, "default": 3},
            "min_samples_leaf": {"type": "int", "min": 1, "max": 30, "default": 5},
            "subsample": {"type": "float", "min": 0.4, "max": 1.0, "default": 0.8},
        },
    },
    "HuberRegressor": {
        "family": "Huber",
        "model_family": "linear_regularized",
        "params": {
            "alpha": {"type": "float", "min": 0.0001, "max": 100.0, "default": 1.0},
            "epsilon": {"type": "float", "min": 1.01, "max": 3.0, "default": 1.35},
        },
    },
    "Ridge": {
        "family": "Ridge",
        "model_family": "linear_regularized",
        "params": {
            "alpha": {"type": "float", "min": 0.001, "max": 500.0, "default": 10.0},
        },
    },
    "SVR_RBF": {
        "family": "SVR_RBF",
        "model_family": "distance_kernel_nn",
        "params": {
            "C": {"type": "float", "min": 0.01, "max": 100.0, "default": 1.0},
            "epsilon": {"type": "float", "min": 0.001, "max": 2.0, "default": 0.1},
        },
    },
}


def get_lab_options() -> dict[str, Any]:
    """Return supported models, hyperparameter schemas, FE configs, and targets."""
    cfg = load_task_config()
    targets = [{"column": t["column"], "symbol": t["symbol"]} for t in cfg["target_variables"]]
    return {
        "models": MODEL_SPECS,
        "fe_configs": SUPPORTED_FE_CONFIGS,
        "target_transforms": ["raw", "log1p"],
        "targets": targets,
        "cv_protocol": "5-fold StratifiedKFold on train_dev.csv ONLY (random_state=42, stratified by region_cluster)",
    }


def _validate_and_parse_params(model_family_key: str, raw_params: dict[str, Any]) -> dict[str, Any]:
    if model_family_key not in MODEL_SPECS:
        raise ValueError(f"Unsupported model '{model_family_key}'. Valid: {list(MODEL_SPECS.keys())}")
    spec = MODEL_SPECS[model_family_key]["params"]
    parsed: dict[str, Any] = {}
    for pname, pmeta in spec.items():
        val = raw_params.get(pname, pmeta["default"])
        ptype = pmeta["type"]
        if ptype == "int":
            iv = int(val)
            if not (pmeta["min"] <= iv <= pmeta["max"]):
                raise ValueError(f"Parameter '{pname}'={iv} out of range [{pmeta['min']}, {pmeta['max']}].")
            parsed[pname] = iv
        elif ptype == "int_or_none":
            if val is None or str(val).strip().lower() in ("", "none", "null"):
                parsed[pname] = None
            else:
                iv = int(val)
                if not (pmeta["min"] <= iv <= pmeta["max"]):
                    raise ValueError(f"Parameter '{pname}'={iv} out of range [{pmeta['min']}, {pmeta['max']}].")
                parsed[pname] = iv
        elif ptype == "float":
            fv = float(val)
            if not np.isfinite(fv) or not (pmeta["min"] <= fv <= pmeta["max"]):
                raise ValueError(f"Parameter '{pname}'={fv} out of range [{pmeta['min']}, {pmeta['max']}].")
            parsed[pname] = fv
        elif ptype == "float_or_sqrt":
            if str(val).strip().lower() == "sqrt":
                parsed[pname] = "sqrt"
            else:
                fv = float(val)
                if not np.isfinite(fv) or not (pmeta["min"] <= fv <= pmeta["max"]):
                    raise ValueError(f"Parameter '{pname}'={fv} out of range [{pmeta['min']}, {pmeta['max']}] or 'sqrt'.")
                parsed[pname] = fv
    return parsed


def _build_lab_pipeline(
    model_key: str,
    params: dict[str, Any],
    fe_config: str,
    target_transform: str,
):
    if fe_config not in SUPPORTED_FE_CONFIGS:
        raise ValueError(f"Unsupported fe_config '{fe_config}'. Valid: {SUPPORTED_FE_CONFIGS}")
    if target_transform not in ("raw", "log1p"):
        raise ValueError(f"Unsupported target_transform '{target_transform}'. Must be 'raw' or 'log1p'.")

    if model_key == "ExtraTrees":
        est = ExtraTreesRegressor(random_state=RANDOM_STATE, n_jobs=1, **params)
        return make_fe_model_pipeline(est, fe_config, "tree", "F_full_primary", target_transform)

    if model_key == "RandomForest":
        est = RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=1, **params)
        return make_fe_model_pipeline(est, fe_config, "tree", "F_full_primary", target_transform)

    if model_key == "GradientBoosting":
        est = GradientBoostingRegressor(random_state=RANDOM_STATE, **params)
        return make_fe_model_pipeline(est, fe_config, "tree", "F_full_primary", target_transform)

    if model_key == "HuberRegressor":
        est = HuberRegressor(max_iter=3000, **params)
        return make_fe_model_pipeline(est, fe_config, "linear_regularized", "F_full_primary", target_transform)

    if model_key == "Ridge":
        est = Ridge(**params)
        return make_fe_model_pipeline(est, fe_config, "linear_regularized", "F_full_primary", target_transform)

    if model_key == "SVR_RBF":
        reg_pipe = Pipeline([
            ("preprocess", build_fe_preprocessor(fe_config=fe_config, model_family="distance_kernel_nn", feature_set="F_full_primary")),
            ("model", SVR(kernel="rbf", gamma="scale", **params)),
        ])
        if target_transform == "log1p":
            y_pipe = Pipeline([
                ("log1p", FunctionTransformer(np.log1p, inverse_func=np.expm1, check_inverse=True)),
                ("scale", StandardScaler()),
            ])
            return TransformedTargetRegressor(regressor=reg_pipe, transformer=y_pipe, check_inverse=False)
        return TransformedTargetRegressor(regressor=reg_pipe, transformer=StandardScaler())

    raise ValueError(f"Unknown model_key: {model_key}")


def run_dev_experiment(payload: dict[str, Any]) -> dict[str, Any]:
    """
    Validate request, run 5-fold StratifiedKFold CV strictly on train_dev.csv,
    persist structured result to lab_experiments.jsonl, and return summary + OOF points.
    """
    cfg = load_task_config()
    sym_to_col = {t["symbol"]: t["column"] for t in cfg["target_variables"]}
    col_to_sym = {t["column"]: t["symbol"] for t in cfg["target_variables"]}

    target_in = str(payload.get("target", "Pb")).strip()
    if target_in in sym_to_col:
        symbol = target_in
        target_col = sym_to_col[target_in]
    elif target_in in col_to_sym:
        target_col = target_in
        symbol = col_to_sym[target_in]
    else:
        raise ValueError(f"Unknown target '{target_in}'.")

    model_key = str(payload.get("model", "ExtraTrees")).strip()
    fe_config = str(payload.get("fe_config", "FE1b_Prune_Coords_And_LandUse")).strip()
    target_transform = str(payload.get("target_transform", "raw")).strip()
    raw_params = payload.get("hyperparameters", {}) or {}
    if not isinstance(raw_params, dict):
        raise ValueError("hyperparameters must be a JSON object.")

    params = _validate_and_parse_params(model_key, raw_params)
    pipe = _build_lab_pipeline(model_key, params, fe_config, target_transform)

    # STRICT LEAKAGE GUARANTEE: include_test=False!
    d = load_master_split("F_full_primary", target=target_col, include_test=False)
    X_dev, y_dev, meta_dev = d["X_dev"], d["y_dev"], d["meta_dev"]
    folds = get_dev_cv_splits(meta_dev, n_splits=5, random_state=RANDOM_STATE)

    res = evaluate_cv_pipeline(pipe, X_dev, y_dev, folds)
    summary = res["summary"]
    train_r2 = summary.get("train_r2_mean")
    cv_r2 = summary.get("cv_r2_mean")
    overfit_gap = None if (train_r2 is None or cv_r2 is None) else round(float(train_r2 - cv_r2), 4)

    oof_pred = res["oof_predictions"]
    y_true = y_dev.to_numpy(dtype=float)
    oof_points = [
        {
            "sample_id": str(meta_dev.iloc[i]["sample_id"]),
            "region_cluster": str(meta_dev.iloc[i]["region_cluster"]),
            "y_true": round(float(y_true[i]), 4),
            "y_pred": round(float(oof_pred[i]), 4),
        }
        for i in range(len(y_true))
    ]

    run_record = {
        "run_id": f"lab_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "stage": "Stage16_ExperimentLab",
        "data_partition": "train_dev_only",
        "test_holdout_accessed": False,
        "train_dev_sha256": sha256_file(TRAIN_DEV_PATH),
        "random_state": RANDOM_STATE,
        "symbol": symbol,
        "target": target_col,
        "model": model_key,
        "model_name": f"{model_key}_{'Log1p' if target_transform == 'log1p' else 'Raw'}",
        "family": MODEL_SPECS[model_key]["family"],
        "fe_config": fe_config,
        "target_transform": target_transform,
        "hyperparameters": params,
        "summary": {**summary, "overfit_gap": overfit_gap},
        "fold_metrics": res["fold_metrics"],
        "oof_points": oof_points,
    }

    LAB_DIR.mkdir(parents=True, exist_ok=True)
    with open(LAB_LOG_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(run_record) + "\n")

    return run_record


def load_lab_history() -> list[dict[str, Any]]:
    """Load persisted Stage 16 custom laboratory experiment records (newest first)."""
    if not LAB_LOG_PATH.exists():
        return []
    records = []
    with open(LAB_LOG_PATH, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return list(reversed(records))
