"""
Shared leakage-safe cross-validation and regression evaluation utilities
for Stages 7–14.

All metrics are computed strictly on the original physical scale (mg/kg).
"""

from __future__ import annotations

from typing import Callable
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error, median_absolute_error, r2_score, root_mean_squared_error


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float | None]:
    """Compute primary and secondary regression metrics on the original mg/kg scale."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    rmse = float(root_mean_squared_error(y_true, y_pred))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    medae = float(median_absolute_error(y_true, y_pred))

    if np.std(y_pred) < 1e-12 or np.std(y_true) < 1e-12:
        spearman = None
    else:
        rho = stats.spearmanr(y_true, y_pred).statistic
        spearman = None if np.isnan(rho) else float(rho)

    return {
        "rmse": rmse,
        "mae": mae,
        "r2": r2,
        "medae": medae,
        "spearman_rho": spearman,
    }


def evaluate_cv_pipeline(
    pipeline,
    X: pd.DataFrame,
    y: pd.Series | np.ndarray,
    folds: list[tuple[np.ndarray, np.ndarray]],
) -> dict:
    """
    Evaluate an unfitted scikit-learn pipeline/estimator via cross-validation.
    Fits a fresh clone independently on every fold's training split.
    Returns fold-wise mean/std metrics, pooled out-of-fold (OOF) metrics,
    training-fold metrics (for overfitting diagnosis), and OOF predictions.
    """
    y_arr = np.asarray(y, dtype=float)
    oof_pred = np.full(len(y_arr), np.nan, dtype=float)

    val_fold_metrics = []
    train_fold_metrics = []

    for fold_idx, (tr_idx, va_idx) in enumerate(folds, start=1):
        est = clone(pipeline)
        X_tr, y_tr = X.iloc[tr_idx], y_arr[tr_idx]
        X_va, y_va = X.iloc[va_idx], y_arr[va_idx]

        est.fit(X_tr, y_tr)
        pred_tr = est.predict(X_tr)
        pred_va = est.predict(X_va)

        # Heavy metal concentrations are physically non-negative; record raw predictions
        # without clipping so linear model behavior is reported faithfully.
        oof_pred[va_idx] = pred_va

        m_tr = regression_metrics(y_tr, pred_tr)
        m_va = regression_metrics(y_va, pred_va)
        m_va["fold"] = fold_idx
        m_va["n_train"] = int(len(tr_idx))
        m_va["n_val"] = int(len(va_idx))
        val_fold_metrics.append(m_va)
        train_fold_metrics.append(m_tr)

    assert not np.isnan(oof_pred).any(), "Missing out-of-fold predictions!"

    def _agg(metric_list: list[dict], key: str) -> tuple[float | None, float | None]:
        vals = [m[key] for m in metric_list if m[key] is not None]
        if not vals:
            return None, None
        return float(np.mean(vals)), float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0

    summary = {}
    for key in ["rmse", "mae", "r2", "medae", "spearman_rho"]:
        mean_v, std_v = _agg(val_fold_metrics, key)
        tr_mean_v, _ = _agg(train_fold_metrics, key)
        summary[f"cv_{key}_mean"] = None if mean_v is None else round(mean_v, 4)
        summary[f"cv_{key}_std"] = None if std_v is None else round(std_v, 4)
        summary[f"train_{key}_mean"] = None if tr_mean_v is None else round(tr_mean_v, 4)

    oof_m = regression_metrics(y_arr, oof_pred)
    for key, val in oof_m.items():
        summary[f"oof_{key}"] = None if val is None else round(val, 4)

    summary["n_samples"] = int(len(y_arr))
    summary["n_folds"] = int(len(folds))
    summary["n_negative_oof_preds"] = int((oof_pred < 0).sum())

    return {
        "summary": summary,
        "fold_metrics": val_fold_metrics,
        "oof_predictions": oof_pred,
    }
