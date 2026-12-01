"""
Stage 15: Explainable AI (XAI) Analysis for Heavy Metal Soil Contamination Models.

Analyzes and interprets the pre-registered Final Selected Model
(`Primary_Ens_TreeLinearPair_FE1b`: 50% ExtraTrees_Raw + 50% Huber_Log1p on
`FE1b_Prune_Coords_And_LandUse`) alongside its two constituent base learners across
all seven target heavy metals (Pb, Cd, Cr, Ni, Zn, Cu, and As).

Strict scientific & leakage-integrity guarantees:
  1. Never modifies DataSet.csv, cleaned_soil_dataset.csv, train_dev.csv,
     test_holdout.csv, or any frozen model artifact under models/final_models/.
     All upstream data & model SHA-256 checksums are verified before and after.
  2. Never uses explainability findings to retune or alter the final model.
  3. Explicitly separates and labels Development Set (train_dev, n=313; As n=305)
     explanations (5-fold CV OOF permutation importance, intrinsic MDI/coefficients,
     global SHAP, PDP/effect direction) from Unseen Test Holdout (test_holdout,
     n=135; As n=129) explanations (test permutation stability, test SHAP,
     individual unseen sample waterfall diagnostics).
  4. Preserves full reproducibility with fixed random_state=42 and saved artifacts.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import time
import warnings
from itertools import product
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
import seaborn as sns
import sklearn
from scipy import stats
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import mean_absolute_error, r2_score

from src.stage5_split_data import load_master_split, load_task_config
from src.stage6_preprocessing import get_dev_cv_splits


ROOT = Path(__file__).resolve().parent.parent
RAW_PATH = ROOT / "DataSet.csv"
CLEAN_PATH = ROOT / "data" / "processed" / "cleaned_soil_dataset.csv"
TRAIN_DEV_PATH = ROOT / "data" / "splits" / "train_dev.csv"
TEST_HOLDOUT_PATH = ROOT / "data" / "splits" / "test_holdout.csv"
MODEL_DIR = ROOT / "models" / "final_models"
S14_PRED_PATH = ROOT / "experiments" / "stage14_final_evaluation" / "test_predictions_primary_and_benchmarks.csv"

OUT_DIR = ROOT / "experiments" / "stage15_explainability"
FIG_DIR = ROOT / "reports" / "figures" / "stage15_explainability"

RANDOM_STATE = 42
N_PERM_REPEATS_DEV_OOF = 30
N_PERM_REPEATS_TEST = 50
N_PDP_GRID = 25

METAL_ORDER = ["Pb", "Cd", "Cr", "Ni", "Zn", "Cu", "As"]
PREDICTIVE_6 = ["Pb", "Cd", "Cr", "Ni", "Zn", "Cu"]

EFFECTIVE_FEATURES = [
    "soil_ph",
    "soil_ec_dSm",
    "soc_pct",
    "clay_pct",
    "silt_pct",
    "sand_pct",
    "region_cluster",
]
SOIL_FEATURES = ["soil_ph", "soil_ec_dSm", "soc_pct", "clay_pct", "silt_pct", "sand_pct"]
FEATURE_LABELS = {
    "region_cluster": "Region Cluster",
    "soc_pct": "SOC (%)",
    "clay_pct": "Clay (%)",
    "silt_pct": "Silt (%)",
    "sand_pct": "Sand (%)",
    "soil_ph": "Soil pH",
    "soil_ec_dSm": "Soil EC (dS/m)",
}

PERM_BLOCKS = {
    "region_cluster": ["region_cluster"],
    "texture_group": ["clay_pct", "silt_pct", "sand_pct"],
    "soil_chemistry_group": ["soil_ph", "soil_ec_dSm", "soc_pct"],
    "all_intrinsic_soil_group": ["soil_ph", "soil_ec_dSm", "soc_pct", "clay_pct", "silt_pct", "sand_pct"],
}

REGION_ORDER = [
    "Cauvery_Delta",
    "Chennai_Ennore",
    "Coimbatore_Tiruppur",
    "Ranipet_Vellore",
    "Salem_Dharmapuri",
]
REGION_SHORT = {
    "Cauvery_Delta": "Cauvery",
    "Chennai_Ennore": "Chennai",
    "Coimbatore_Tiruppur": "Coimbatore",
    "Ranipet_Vellore": "Ranipet",
    "Salem_Dharmapuri": "Salem",
}
REGION_PALETTE = {
    "Cauvery_Delta": "#2b8cbe",
    "Chennai_Ennore": "#e34a33",
    "Coimbatore_Tiruppur": "#31a354",
    "Ranipet_Vellore": "#8856a7",
    "Salem_Dharmapuri": "#fe9929",
}

INDIVIDUAL_TEST_CASES = [
    ("Pb", "TN_SOIL_0224", "Typical Agricultural Baseline (Well-Predicted)"),
    ("Pb", "TN_SOIL_0418", "Elevated Urban/Port Corridor (Well-Predicted)"),
    ("Pb", "TN_SOIL_0415", "Severe Point-Source Hotspot (Under-Predicted Tail)"),
    ("Cr", "TN_SOIL_0147", "Severe Tannery/Chromate Hotspot (Under-Predicted Tail)"),
    ("Ni", "TN_SOIL_0364", "Elevated Ultramafic + High-SOC (Well-Predicted)"),
    ("Ni", "TN_SOIL_0330", "Extreme Ni Enrichment Tail (Under-Predicted)"),
    ("Zn", "TN_SOIL_0077", "Industrial Foundry/Textile Elevation (Well-Predicted)"),
    ("Cd", "TN_SOIL_0130", "Low-Contamination Site in High-Risk Region (Over-Predicted)"),
    ("As", "TN_SOIL_0044", "Non-Predictable Target Failure Mode (Near-Baseline)"),
]
INDIVIDUAL_DEV_REFERENCE = ("Cr", "TN_SOIL_0142", "Dev-Set Extreme Ranipet Hotspot Reference")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def snapshot_integrity() -> dict[str, str]:
    """Capture SHA-256 digests of all upstream datasets and frozen model artifacts."""
    digests = {
        "DataSet.csv": sha256_file(RAW_PATH),
        "cleaned_soil_dataset.csv": sha256_file(CLEAN_PATH),
        "train_dev.csv": sha256_file(TRAIN_DEV_PATH),
        "test_holdout.csv": sha256_file(TEST_HOLDOUT_PATH),
    }
    for p in sorted(MODEL_DIR.glob("*.joblib")):
        digests[f"models/{p.name}"] = sha256_file(p)
    return digests


def verify_upstream_and_models(before_digests: dict[str, str] | None = None) -> dict[str, str]:
    """Verify upstream datasets match Stage 3/5 manifests and frozen models are untouched."""
    m = json.loads((ROOT / "data" / "splits" / "split_manifest.json").read_text(encoding="utf-8"))
    c = json.loads((ROOT / "reports" / "stage3_cleaning_manifest.json").read_text(encoding="utf-8"))
    now = snapshot_integrity()
    assert now["DataSet.csv"] == c["raw_dataset"]["sha256"], "DataSet.csv modified!"
    assert now["cleaned_soil_dataset.csv"] == m["source_cleaned_dataset"]["sha256"], "cleaned_soil_dataset.csv modified!"
    assert now["train_dev.csv"] == m["saved_files"]["train_dev"]["sha256"], "train_dev.csv modified!"
    assert now["test_holdout.csv"] == m["saved_files"]["test_holdout"]["sha256"], "test_holdout.csv modified!"
    if before_digests is not None:
        assert now == before_digests, "CRITICAL: Upstream files or frozen joblib models changed during Stage 15!"
    return now


def _resolve_feature_column_groups(feature_names_out: list[str]) -> dict[str, list[int]]:
    """Map the 7 domain feature names to their encoded column indices dynamically."""
    groups: dict[str, list[int]] = {f: [] for f in EFFECTIVE_FEATURES}
    for idx, col_name in enumerate(feature_names_out):
        if col_name.startswith("cat__region_cluster_"):
            groups["region_cluster"].append(idx)
        else:
            matched = False
            for f in SOIL_FEATURES:
                if col_name.endswith(f"__{f}"):
                    groups[f].append(idx)
                    matched = True
                    break
            if not matched:
                raise ValueError(f"Unrecognized encoded feature name: {col_name}")
    for f, idxs in groups.items():
        assert len(idxs) > 0, f"No encoded indices resolved for {f}"
    return groups


def _extract_components(primary_est):
    """Unpack ExtraTrees_Raw pipeline and Huber_Log1p TransformedTargetRegressor from primary ensemble."""
    et_pipe = primary_est.fitted_bases_[0][1]
    hb_ttr = primary_est.fitted_bases_[1][1]
    et_prep = et_pipe.named_steps["preprocess"]
    et_mod = et_pipe.named_steps["model"]
    hb_prep = hb_ttr.regressor_.named_steps["preprocess"]
    hb_mod = hb_ttr.regressor_.named_steps["model"]

    et_cols = list(et_prep.named_steps["encode_scale"].get_feature_names_out())
    hb_cols = list(hb_prep.named_steps["encode_scale"].get_feature_names_out())
    et_groups = _resolve_feature_column_groups(et_cols)
    hb_groups = _resolve_feature_column_groups(hb_cols)
    return {
        "et_pipe": et_pipe,
        "hb_ttr": hb_ttr,
        "et_prep": et_prep,
        "et_mod": et_mod,
        "hb_prep": hb_prep,
        "hb_mod": hb_mod,
        "et_cols": et_cols,
        "hb_cols": hb_cols,
        "et_groups": et_groups,
        "hb_groups": hb_groups,
    }


def _predict_fast_from_encoded(comp: dict, Z_et: np.ndarray, Z_hb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fast vectorized prediction in original mg/kg space from preprocessed ET and Huber matrices."""
    p_et = comp["et_mod"].predict(Z_et)
    log_p_hb = Z_hb @ comp["hb_mod"].coef_ + float(comp["hb_mod"].intercept_)
    p_hb = np.expm1(log_p_hb)
    p_prim = 0.5 * (p_et + p_hb)
    return p_prim, p_et, p_hb


def extract_intrinsic_importances(
    sym: str,
    target: str,
    primary_est,
    X_dev: pd.DataFrame,
    y_dev: pd.Series,
    folds: list[tuple[np.ndarray, np.ndarray]],
) -> tuple[list[dict], list[dict]]:
    """
    Task 1: Extract model-specific intrinsic feature importances fitted on train_dev:
      - ExtraTrees_Raw Mean Decrease in Impurity (MDI / Gini) at encoded & domain levels
      - Huber_Log1p standardized log-space coefficients (+ 5-fold dev CV mean/SD stability)
    """
    comp = _extract_components(primary_est)
    et_mod = comp["et_mod"]
    et_cols = comp["et_cols"]
    et_groups = comp["et_groups"]

    mdi_rows = []
    importances = et_mod.feature_importances_
    for feat in EFFECTIVE_FEATURES:
        idxs = et_groups[feat]
        mdi_sum = float(np.sum(importances[idxs]))
        mdi_rows.append({
            "target": target,
            "symbol": sym,
            "data_partition": "train_dev",
            "model_name": "ExtraTrees_Raw",
            "level": "domain_grouped",
            "feature": feat,
            "mdi_importance": round(mdi_sum, 6),
            "mdi_pct": round(mdi_sum * 100.0, 2),
        })
    for idx, cname in enumerate(et_cols):
        mdi_rows.append({
            "target": target,
            "symbol": sym,
            "data_partition": "train_dev",
            "model_name": "ExtraTrees_Raw",
            "level": "encoded_column",
            "feature": cname,
            "mdi_importance": round(float(importances[idx]), 6),
            "mdi_pct": round(float(importances[idx]) * 100.0, 2),
        })

    # Huber_Log1p coefficients on full train_dev + across 5 dev CV folds for stability
    hb_cols = comp["hb_cols"]
    fold_coefs = []
    for tr_idx, _ in folds:
        c_ttr = clone(comp["hb_ttr"])
        c_ttr.fit(X_dev.iloc[tr_idx], y_dev.iloc[tr_idx])
        fold_coefs.append(c_ttr.regressor_.named_steps["model"].coef_.copy())
    fold_coefs_arr = np.vstack(fold_coefs)  # (5, 11)
    full_coef = comp["hb_mod"].coef_

    coef_rows = []
    for idx, cname in enumerate(hb_cols):
        beta = float(full_coef[idx])
        cv_mean = float(np.mean(fold_coefs_arr[:, idx]))
        cv_sd = float(np.std(fold_coefs_arr[:, idx], ddof=1))
        clean_feat = cname.split("__", 1)[1]
        is_region = cname.startswith("cat__region_cluster_")
        scale_note = (
            "Binary OHE indicator (0 vs 1) in log1p(y) space"
            if is_region
            else ("Per 1 SD of log1p(x) in log1p(y) space" if "log1p" in cname else "Per 1 SD of x in log1p(y) space")
        )
        coef_rows.append({
            "target": target,
            "symbol": sym,
            "data_partition": "train_dev",
            "model_name": "Huber_Log1p",
            "encoded_feature": cname,
            "feature_clean": clean_feat,
            "is_region_dummy": is_region,
            "beta_log1p_full_dev": round(beta, 6),
            "abs_beta_full_dev": round(abs(beta), 6),
            "mult_factor_exp_beta": round(float(np.exp(beta)), 4),
            "pct_change_1plusy_approx": round(float((np.exp(beta) - 1.0) * 100.0), 2),
            "beta_cv5_mean": round(cv_mean, 6),
            "beta_cv5_sd": round(cv_sd, 6),
            "intercept_full_dev": round(float(comp["hb_mod"].intercept_), 6),
            "effect_unit": scale_note,
        })

    return mdi_rows, coef_rows


def _run_encoded_block_permutation(
    comp: dict,
    X_df: pd.DataFrame,
    y_arr: np.ndarray,
    feature_blocks: dict[str, list[str]],
    n_repeats: int,
    seed: int,
) -> dict[str, dict]:
    """
    Batched permutation importance over raw feature names or multi-feature blocks.
    Because FE1b preprocessing is row-independent after median imputation, permuting
    a feature's encoded column group in Z_et and Z_hb simultaneously with the same
    row permutation index is mathematically identical to permuting raw columns in X_df.
    """
    Z_et = comp["et_prep"].transform(X_df)
    Z_hb = comp["hb_prep"].transform(X_df)

    # Set temporary multi-threading on in-memory ExtraTrees clone for speed
    orig_n_jobs = comp["et_mod"].n_jobs
    comp["et_mod"].n_jobs = 4

    try:
        p_prim0, p_et0, p_hb0 = _predict_fast_from_encoded(comp, Z_et, Z_hb)
        base_metrics = {
            "Primary_Ensemble": (r2_score(y_arr, p_prim0), mean_absolute_error(y_arr, p_prim0)),
            "ExtraTrees_Raw": (r2_score(y_arr, p_et0), mean_absolute_error(y_arr, p_et0)),
            "Huber_Log1p": (r2_score(y_arr, p_hb0), mean_absolute_error(y_arr, p_hb0)),
        }

        n = len(y_arr)
        rng = np.random.default_rng(seed)
        out = {}

        for block_name, raw_feats in feature_blocks.items():
            et_cols_idx = [i for f in raw_feats for i in comp["et_groups"][f]]
            hb_cols_idx = [i for f in raw_feats for i in comp["hb_groups"][f]]

            # Stack n_repeats permuted copies for single-shot vectorized prediction
            Z_et_batch = np.tile(Z_et, (n_repeats, 1))
            Z_hb_batch = np.tile(Z_hb, (n_repeats, 1))
            for r in range(n_repeats):
                perm = rng.permutation(n)
                sl = slice(r * n, (r + 1) * n)
                Z_et_batch[sl, et_cols_idx] = Z_et[perm][:, et_cols_idx]
                Z_hb_batch[sl, hb_cols_idx] = Z_hb[perm][:, hb_cols_idx]

            p_prim_b, p_et_b, p_hb_b = _predict_fast_from_encoded(comp, Z_et_batch, Z_hb_batch)
            preds_by_model = {
                "Primary_Ensemble": p_prim_b.reshape(n_repeats, n),
                "ExtraTrees_Raw": p_et_b.reshape(n_repeats, n),
                "Huber_Log1p": p_hb_b.reshape(n_repeats, n),
            }

            block_res = {}
            for mname, P_mat in preds_by_model.items():
                r2_0, mae_0 = base_metrics[mname]
                d_r2 = [r2_0 - r2_score(y_arr, P_mat[r]) for r in range(n_repeats)]
                d_mae = [mean_absolute_error(y_arr, P_mat[r]) - mae_0 for r in range(n_repeats)]
                block_res[mname] = {
                    "r2_drop_mean": float(np.mean(d_r2)),
                    "r2_drop_std": float(np.std(d_r2, ddof=1)),
                    "mae_inc_mean": float(np.mean(d_mae)),
                    "mae_inc_std": float(np.std(d_mae, ddof=1)),
                }
            out[block_name] = block_res
    finally:
        comp["et_mod"].n_jobs = orig_n_jobs

    return out


def compute_permutation_importances(
    sym: str,
    target: str,
    primary_est,
    X_dev: pd.DataFrame,
    y_dev: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    folds: list[tuple[np.ndarray, np.ndarray]],
) -> tuple[list[dict], list[dict]]:
    """
    Task 2: Compute both:
      - Dev 5-fold OOF permutation importance (fits clone on each train fold, permutes val fold)
      - Unseen Test permutation importance (evaluates frozen final model on test_holdout)
    for both individual 7 effective features and 4 domain/compositional blocks.
    """
    single_blocks = {f: [f] for f in EFFECTIVE_FEATURES}
    all_blocks = {**single_blocks, **PERM_BLOCKS}

    # 1. Development 5-Fold OOF Permutation Importance
    oof_accum: dict[str, dict[str, list[dict]]] = {
        b: {m: [] for m in ("Primary_Ensemble", "ExtraTrees_Raw", "Huber_Log1p")}
        for b in all_blocks
    }
    for fold_idx, (tr_idx, va_idx) in enumerate(folds, start=1):
        est_fold = clone(primary_est)
        est_fold.fit(X_dev.iloc[tr_idx], y_dev.iloc[tr_idx])
        comp_fold = _extract_components(est_fold)
        fold_res = _run_encoded_block_permutation(
            comp_fold,
            X_dev.iloc[va_idx],
            y_dev.iloc[va_idx].to_numpy(dtype=float),
            all_blocks,
            n_repeats=N_PERM_REPEATS_DEV_OOF,
            seed=RANDOM_STATE + fold_idx,
        )
        for b_name, m_dict in fold_res.items():
            for m_name, vals in m_dict.items():
                oof_accum[b_name][m_name].append(vals)

    # 2. Unseen Test Holdout Permutation Importance (using frozen primary_est)
    comp_final = _extract_components(primary_est)
    test_res = _run_encoded_block_permutation(
        comp_final,
        X_test,
        y_test.to_numpy(dtype=float),
        all_blocks,
        n_repeats=N_PERM_REPEATS_TEST,
        seed=RANDOM_STATE,
    )

    indiv_rows = []
    block_rows = []
    for b_name in all_blocks:
        is_indiv = b_name in single_blocks
        for m_name in ("Primary_Ensemble", "ExtraTrees_Raw", "Huber_Log1p"):
            fold_vals = oof_accum[b_name][m_name]
            dev_r2_means = [v["r2_drop_mean"] for v in fold_vals]
            dev_mae_means = [v["mae_inc_mean"] for v in fold_vals]
            t_vals = test_res[b_name][m_name]

            row_dev = {
                "target": target,
                "symbol": sym,
                "data_partition": "train_dev_5fold_oof",
                "n_samples": int(len(X_dev)),
                "n_repeats": N_PERM_REPEATS_DEV_OOF,
                "model_name": m_name,
                "feature_or_block": b_name,
                "r2_drop_mean": round(float(np.mean(dev_r2_means)), 6),
                "r2_drop_sd_across_folds": round(float(np.std(dev_r2_means, ddof=1)), 6),
                "mae_increase_mean": round(float(np.mean(dev_mae_means)), 6),
                "mae_increase_sd_across_folds": round(float(np.std(dev_mae_means, ddof=1)), 6),
            }
            row_test = {
                "target": target,
                "symbol": sym,
                "data_partition": "test_holdout",
                "n_samples": int(len(X_test)),
                "n_repeats": N_PERM_REPEATS_TEST,
                "model_name": m_name,
                "feature_or_block": b_name,
                "r2_drop_mean": round(t_vals["r2_drop_mean"], 6),
                "r2_drop_sd_across_folds": round(t_vals["r2_drop_std"], 6),
                "mae_increase_mean": round(t_vals["mae_inc_mean"], 6),
                "mae_increase_sd_across_folds": round(t_vals["mae_inc_std"], 6),
            }
            if is_indiv:
                indiv_rows.extend([row_dev, row_test])
            if b_name in PERM_BLOCKS:
                block_rows.extend([row_dev, row_test])

    return indiv_rows, block_rows


def compute_exact_interventional_shap(
    primary_est,
    X_bg: pd.DataFrame,
    X_explain: pd.DataFrame,
) -> dict:
    """
    Task 3: Compute Exact Interventional (Marginal) Shapley Values over all 2^7 = 128
    domain-feature coalitions using the full development set (X_bg) as background.

    Because interventional Shapley values are linear in the prediction function f,
    phi_primary = 0.5 * phi_et + 0.5 * phi_huber holds to machine precision (<1e-10).
    """
    comp = _extract_components(primary_est)
    F = len(EFFECTIVE_FEATURES)  # 7
    n_coal = 1 << F              # 128

    Z_et_bg = comp["et_prep"].transform(X_bg)
    Z_et_exp = comp["et_prep"].transform(X_explain)
    Z_hb_bg = comp["hb_prep"].transform(X_bg)
    Z_hb_exp = comp["hb_prep"].transform(X_explain)

    masks = np.array(list(product([0, 1], repeat=F)), dtype=bool)  # (128, 7)
    subset_sizes = masks.sum(axis=1)

    col_masks_et = np.zeros((n_coal, Z_et_bg.shape[1]), dtype=bool)
    col_masks_hb = np.zeros((n_coal, Z_hb_bg.shape[1]), dtype=bool)
    for j, feat in enumerate(EFFECTIVE_FEATURES):
        col_masks_et[:, comp["et_groups"][feat]] = masks[:, j:j + 1]
        col_masks_hb[:, comp["hb_groups"][feat]] = masks[:, j:j + 1]

    B = len(X_bg)
    N = len(X_explain)
    v_et = np.zeros((N, n_coal), dtype=float)
    v_hb = np.zeros((N, n_coal), dtype=float)

    orig_n_jobs = comp["et_mod"].n_jobs
    comp["et_mod"].n_jobs = 4
    try:
        batch_size = 20
        hb_coef = comp["hb_mod"].coef_
        hb_int = float(comp["hb_mod"].intercept_)
        for start in range(0, N, batch_size):
            end = min(start + batch_size, N)
            nb = end - start

            synth_et = np.where(
                col_masks_et[None, :, None, :],
                Z_et_exp[start:end, None, None, :],
                Z_et_bg[None, None, :, :],
            ).reshape(nb * n_coal * B, Z_et_bg.shape[1])
            v_et[start:end] = comp["et_mod"].predict(synth_et).reshape(nb, n_coal, B).mean(axis=2)

            synth_hb = np.where(
                col_masks_hb[None, :, None, :],
                Z_hb_exp[start:end, None, None, :],
                Z_hb_bg[None, None, :, :],
            ).reshape(nb * n_coal * B, Z_hb_bg.shape[1])
            preds_hb = np.expm1(synth_hb @ hb_coef + hb_int)
            v_hb[start:end] = preds_hb.reshape(nb, n_coal, B).mean(axis=2)
    finally:
        comp["et_mod"].n_jobs = orig_n_jobs

    # Exact Shapley weights
    w_by_s = np.array(
        [math.factorial(s) * math.factorial(F - s - 1) / math.factorial(F) for s in range(F)],
        dtype=float,
    )
    phi_et = np.zeros((N, F), dtype=float)
    phi_hb = np.zeros((N, F), dtype=float)
    for j in range(F):
        idx_without = np.where(~masks[:, j])[0]
        idx_with = idx_without + (1 << (F - 1 - j))
        w = w_by_s[subset_sizes[idx_without]]
        phi_et[:, j] = (v_et[:, idx_with] - v_et[:, idx_without]) @ w
        phi_hb[:, j] = (v_hb[:, idx_with] - v_hb[:, idx_without]) @ w

    phi_primary = 0.5 * (phi_et + phi_hb)
    base_et = float(v_et[0, 0])
    base_hb = float(v_hb[0, 0])
    base_primary = 0.5 * (base_et + base_hb)

    pred_et = v_et[:, -1]
    pred_hb = v_hb[:, -1]
    pred_primary = 0.5 * (pred_et + pred_hb)

    err_et = float(np.max(np.abs(phi_et.sum(axis=1) + base_et - pred_et)))
    err_hb = float(np.max(np.abs(phi_hb.sum(axis=1) + base_hb - pred_hb)))
    err_prim = float(np.max(np.abs(phi_primary.sum(axis=1) + base_primary - pred_primary)))
    assert max(err_et, err_hb, err_prim) < 1e-8, f"Shapley efficiency check failed: {err_et}, {err_hb}, {err_prim}"

    return {
        "phi_primary": phi_primary,
        "phi_et": phi_et,
        "phi_hb": phi_hb,
        "base_primary": base_primary,
        "base_et": base_et,
        "base_hb": base_hb,
        "pred_primary": pred_primary,
        "pred_et": pred_et,
        "pred_hb": pred_hb,
        "max_efficiency_error": max(err_et, err_hb, err_prim),
    }


def summarize_shap_results(
    sym: str,
    target: str,
    partition_label: str,
    X_explain: pd.DataFrame,
    shap_res: dict,
) -> tuple[list[dict], list[dict]]:
    """Aggregate sample-level SHAP values into global importance, directionality, and regional shifts."""
    global_rows = []
    region_rows = []
    model_map = [
        ("Primary_Ensemble", shap_res["phi_primary"]),
        ("ExtraTrees_Raw", shap_res["phi_et"]),
        ("Huber_Log1p", shap_res["phi_hb"]),
    ]
    for mname, phi in model_map:
        mean_abs = np.mean(np.abs(phi), axis=0)
        total_mean_abs = float(np.sum(mean_abs)) or 1.0
        for j, feat in enumerate(EFFECTIVE_FEATURES):
            vals = phi[:, j]
            if feat == "region_cluster":
                rho, pval = np.nan, np.nan
                direction_str = "Categorical (5 region shifts)"
            else:
                x_num = X_explain[feat].to_numpy(dtype=float)
                valid = ~np.isnan(x_num)
                if np.std(x_num[valid]) > 1e-12 and np.std(vals[valid]) > 1e-12:
                    sp = stats.spearmanr(x_num[valid], vals[valid])
                    rho, pval = float(sp.statistic), float(sp.pvalue)
                    direction_str = "Positive (+)" if rho > 0.15 else ("Negative (-)" if rho < -0.15 else "Weak/Non-monotonic")
                else:
                    rho, pval = 0.0, 1.0
                    direction_str = "Near-Zero"

            global_rows.append({
                "target": target,
                "symbol": sym,
                "data_partition": partition_label,
                "n_samples": int(len(X_explain)),
                "model_name": mname,
                "feature": feat,
                "mean_abs_shap_mg_kg": round(float(mean_abs[j]), 6),
                "share_of_total_abs_shap_pct": round(float(mean_abs[j] / total_mean_abs * 100.0), 2),
                "mean_shap_mg_kg": round(float(np.mean(vals)), 6),
                "std_shap_mg_kg": round(float(np.std(vals, ddof=1)), 6),
                "p05_shap_mg_kg": round(float(np.percentile(vals, 5)), 6),
                "p95_shap_mg_kg": round(float(np.percentile(vals, 95)), 6),
                "spearman_feat_vs_shap": None if np.isnan(rho) else round(rho, 4),
                "spearman_pval": None if np.isnan(pval) else float(f"{pval:.3e}"),
                "directional_summary": direction_str,
            })

        reg_idx = EFFECTIVE_FEATURES.index("region_cluster")
        reg_phi = phi[:, reg_idx]
        regs = X_explain["region_cluster"].to_numpy()
        for reg in REGION_ORDER:
            mask = regs == reg
            region_rows.append({
                "target": target,
                "symbol": sym,
                "data_partition": partition_label,
                "model_name": mname,
                "region_cluster": reg,
                "n_in_region": int(mask.sum()),
                "mean_region_shap_mg_kg": round(float(np.mean(reg_phi[mask])), 4),
                "std_region_shap_mg_kg": round(float(np.std(reg_phi[mask], ddof=1)), 4) if mask.sum() > 1 else 0.0,
            })

    return global_rows, region_rows


def compute_pdp_dev(sym: str, target: str, primary_est, X_dev: pd.DataFrame) -> list[dict]:
    """Task 6: Compute 1D Partial Dependence curves on train_dev for all 6 numeric soil features."""
    comp = _extract_components(primary_est)
    Z_et_base = comp["et_prep"].transform(X_dev)
    Z_hb_base = comp["hb_prep"].transform(X_dev)
    p0_prim, p0_et, p0_hb = _predict_fast_from_encoded(comp, Z_et_base, Z_hb_base)
    mean0 = {
        "Primary_Ensemble": float(np.mean(p0_prim)),
        "ExtraTrees_Raw": float(np.mean(p0_et)),
        "Huber_Log1p": float(np.mean(p0_hb)),
    }

    rows = []
    orig_n_jobs = comp["et_mod"].n_jobs
    comp["et_mod"].n_jobs = 4
    try:
        for feat in SOIL_FEATURES:
            vals = X_dev[feat].dropna().to_numpy(dtype=float)
            grid = np.linspace(np.percentile(vals, 2), np.percentile(vals, 98), N_PDP_GRID)
            X_tmp = X_dev.copy()
            # Ensure imputed base once so modifying `feat` works cleanly
            med_ec = float(X_dev["soil_ec_dSm"].median())
            if X_tmp["soil_ec_dSm"].isna().any():
                X_tmp["soil_ec_dSm"] = X_tmp["soil_ec_dSm"].fillna(med_ec)

            for g_val in grid:
                X_tmp[feat] = g_val
                Z_et = comp["et_prep"].transform(X_tmp)
                Z_hb = comp["hb_prep"].transform(X_tmp)
                pp, pe, ph = _predict_fast_from_encoded(comp, Z_et, Z_hb)
                for mname, arr in [("Primary_Ensemble", pp), ("ExtraTrees_Raw", pe), ("Huber_Log1p", ph)]:
                    m_pred = float(np.mean(arr))
                    rows.append({
                        "target": target,
                        "symbol": sym,
                        "data_partition": "train_dev",
                        "model_name": mname,
                        "feature": feat,
                        "grid_value": round(float(g_val), 5),
                        "pdp_mean_pred_mg_kg": round(m_pred, 5),
                        "pdp_centered_shift_mg_kg": round(m_pred - mean0[mname], 5),
                    })
    finally:
        comp["et_mod"].n_jobs = orig_n_jobs
    return rows


def build_individual_case_record(
    sym: str,
    target: str,
    sample_id: str,
    role_label: str,
    partition_label: str,
    X_df: pd.DataFrame,
    y_ser: pd.Series,
    meta_df: pd.DataFrame,
    shap_res: dict,
) -> dict:
    """Extract additive SHAP waterfall record for one selected sample."""
    matches = meta_df.index[meta_df["sample_id"] == sample_id].tolist()
    assert len(matches) == 1, f"Expected unique sample_id {sample_id} in {partition_label} for {sym}, got {matches}"
    idx = matches[0]
    row_x = X_df.iloc[idx]
    y_true = float(y_ser.iloc[idx])

    y_pred_p = float(shap_res["pred_primary"][idx])
    y_pred_et = float(shap_res["pred_et"][idx])
    y_pred_hb = float(shap_res["pred_hb"][idx])

    contribs = []
    for j, feat in enumerate(EFFECTIVE_FEATURES):
        raw_val = row_x[feat]
        val_clean = str(raw_val) if feat == "region_cluster" else (None if pd.isna(raw_val) else round(float(raw_val), 4))
        contribs.append({
            "feature": feat,
            "feature_label": FEATURE_LABELS[feat],
            "raw_value": val_clean,
            "phi_primary_mg_kg": round(float(shap_res["phi_primary"][idx, j]), 4),
            "phi_extratrees_mg_kg": round(float(shap_res["phi_et"][idx, j]), 4),
            "phi_huber_log1p_mg_kg": round(float(shap_res["phi_hb"][idx, j]), 4),
        })

    return {
        "symbol": sym,
        "target": target,
        "sample_id": sample_id,
        "data_partition": partition_label,
        "role": role_label,
        "region_cluster": str(meta_df.loc[idx, "region_cluster"]),
        "land_use": str(meta_df.loc[idx, "land_use"]),
        "y_true_mg_kg": round(y_true, 4),
        "y_pred_primary_mg_kg": round(y_pred_p, 4),
        "y_pred_extratrees_mg_kg": round(y_pred_et, 4),
        "y_pred_huber_log1p_mg_kg": round(y_pred_hb, 4),
        "residual_obs_minus_pred_mg_kg": round(y_true - y_pred_p, 4),
        "base_value_primary_mg_kg": round(float(shap_res["base_primary"]), 4),
        "base_value_extratrees_mg_kg": round(float(shap_res["base_et"]), 4),
        "base_value_huber_log1p_mg_kg": round(float(shap_res["base_hb"]), 4),
        "contributions": contribs,
    }


# ---------------------------------------------------------------------------
# Visualization Suite (Tasks 4, 5, 6, 7, 9)
# ---------------------------------------------------------------------------

def _configure_plot_style() -> None:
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
        "figure.titlesize": 13.0,
        "figure.titleweight": "bold",
    })


def plot_01_global_perm_dev_vs_test(perm_df: pd.DataFrame, block_df: pd.DataFrame) -> None:
    """Plot 1: Global Permutation Importance (Dev 5-Fold OOF vs Unseen Test + Block Comparison)."""
    sub = perm_df[perm_df["model_name"] == "Primary_Ensemble"].copy()
    feat_order = EFFECTIVE_FEATURES[::-1]

    fig = plt.figure(figsize=(18.0, 9.6))
    gs = fig.add_gridspec(2, 4, hspace=0.38, wspace=0.32)

    for idx, sym in enumerate(METAL_ORDER):
        ax = fig.add_subplot(gs[idx // 4, idx % 4])
        s_dev = sub[(sub["symbol"] == sym) & (sub["data_partition"] == "train_dev_5fold_oof")].set_index("feature_or_block").loc[feat_order]
        s_tst = sub[(sub["symbol"] == sym) & (sub["data_partition"] == "test_holdout")].set_index("feature_or_block").loc[feat_order]

        y = np.arange(len(feat_order))
        h = 0.36
        ax.barh(y + h / 2, s_dev["r2_drop_mean"], xerr=s_dev["r2_drop_sd_across_folds"], height=h,
                color="#3182bd", edgecolor="black", linewidth=0.5, capsize=2.5,
                label="Dev 5-Fold OOF (±SD)" if idx == 0 else None)
        ax.barh(y - h / 2, s_tst["r2_drop_mean"], height=h,
                color="#e6550d", edgecolor="black", linewidth=0.5, alpha=0.88,
                label="Unseen Test (n=135/129)" if idx == 0 else None)
        ax.axvline(0.0, color="black", linewidth=0.8)
        ax.set_yticks(y)
        ax.set_yticklabels([FEATURE_LABELS[f] for f in feat_order])
        tag = " (Near-Baseline)" if sym == "As" else ""
        ax.set_title(f"{sym}{tag}")
        ax.set_xlabel("Permutation $\\Delta R^2$ (Higher = More Important)")
        if idx == 0:
            ax.legend(loc="center right", frameon=True)

    # Panel 8: Block Permutation Importance on Dev 5-Fold OOF across 6 predictive metals
    ax_blk = fig.add_subplot(gs[1, 3])
    blk_comb = pd.concat([sub[sub["feature_or_block"] == "region_cluster"], block_df], ignore_index=True).drop_duplicates(
        subset=["symbol", "data_partition", "model_name", "feature_or_block"]
    )
    blk_sub = blk_comb[
        (blk_comb["model_name"] == "Primary_Ensemble")
        & (blk_comb["data_partition"] == "train_dev_5fold_oof")
        & (blk_comb["symbol"].isin(PREDICTIVE_6))
    ].copy()
    blk_order = ["region_cluster", "all_intrinsic_soil_group", "texture_group", "soil_chemistry_group"]
    blk_labels = {
        "region_cluster": "Region Cluster",
        "all_intrinsic_soil_group": "All 6 Soil Props (Joint)",
        "texture_group": "Texture {Clay,Silt,Sand}",
        "soil_chemistry_group": "Chemistry {pH,EC,SOC}",
    }
    piv_blk = blk_sub.pivot(index="symbol", columns="feature_or_block", values="r2_drop_mean").loc[PREDICTIVE_6, blk_order]
    x = np.arange(len(PREDICTIVE_6))
    w = 0.2
    colors_blk = ["#756bb1", "#31a354", "#74c476", "#fd8d3c"]
    for j, b in enumerate(blk_order):
        ax_blk.bar(x + (j - 1.5) * w, piv_blk[b], width=w, label=blk_labels[b], color=colors_blk[j], edgecolor="black", linewidth=0.4)
    ax_blk.axhline(0.0, color="black", linewidth=0.8)
    ax_blk.set_ylim(top=float(piv_blk.max().max()) * 1.24)
    ax_blk.set_xticks(x)
    ax_blk.set_xticklabels(PREDICTIVE_6)
    ax_blk.set_ylabel("Dev OOF $\\Delta R^2$")
    ax_blk.set_title("Block Permutation (Dev OOF)\nRegion vs. Joint Soil Blocks")
    ax_blk.legend(loc="upper right", fontsize=7.2, frameon=True)

    fig.suptitle(
        "Stage 15 Global Permutation Importance (Primary_Ens_TreeLinearPair_FE1b): Dev 5-Fold OOF vs. Unseen Test",
        y=0.98,
    )
    fig.savefig(FIG_DIR / "01_global_permutation_importance_dev_vs_test.png", bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def plot_02_soil_feature_zoom(perm_df: pd.DataFrame, shap_global_df: pd.DataFrame) -> None:
    """Plot 2: Zoom-in on the 6 Intrinsic Soil Features (Excluding Dominant region_cluster)."""
    p_dev = perm_df[
        (perm_df["model_name"] == "Primary_Ensemble")
        & (perm_df["data_partition"] == "train_dev_5fold_oof")
        & (perm_df["feature_or_block"].isin(SOIL_FEATURES))
    ].copy()
    s_dev = shap_global_df[
        (shap_global_df["model_name"] == "Primary_Ensemble")
        & (shap_global_df["data_partition"] == "train_dev")
        & (shap_global_df["feature"].isin(SOIL_FEATURES))
    ].copy()

    piv_perm = p_dev.pivot(index="feature_or_block", columns="symbol", values="r2_drop_mean").loc[SOIL_FEATURES, METAL_ORDER]
    piv_mae = p_dev.pivot(index="feature_or_block", columns="symbol", values="mae_increase_mean").loc[SOIL_FEATURES, METAL_ORDER]
    piv_shap = s_dev.pivot(index="feature", columns="symbol", values="share_of_total_abs_shap_pct").loc[SOIL_FEATURES, METAL_ORDER]
    piv_shap_raw = s_dev.pivot(index="feature", columns="symbol", values="mean_abs_shap_mg_kg").loc[SOIL_FEATURES, METAL_ORDER]

    fig, axes = plt.subplots(1, 2, figsize=(16.5, 5.6))

    annot_p = piv_perm.copy().astype(str)
    for r in piv_perm.index:
        for c in piv_perm.columns:
            annot_p.loc[r, c] = f"{piv_perm.loc[r, c]:+.4f}\n({piv_mae.loc[r, c]:+.2f})"
    sns.heatmap(
        piv_perm, annot=annot_p, fmt="", cmap="RdBu_r", center=0.0, vmin=-0.015, vmax=0.035,
        linewidths=0.5, cbar_kws={"label": "Dev OOF Permutation ΔR²"}, ax=axes[0],
    )
    axes[0].set_yticklabels([FEATURE_LABELS[f] for f in SOIL_FEATURES], rotation=0)
    axes[0].set_xlabel("Target Metal")
    axes[0].set_ylabel("Intrinsic Soil Property")
    axes[0].set_title("Dev 5-Fold OOF Permutation Importance (Soil Features Only)\nCell: ΔR² (ΔMAE in mg/kg)")

    annot_s = piv_shap.copy().astype(str)
    for r in piv_shap.index:
        for c in piv_shap.columns:
            annot_s.loc[r, c] = f"{piv_shap.loc[r, c]:.1f}%\n({piv_shap_raw.loc[r, c]:.2f})"
    sns.heatmap(
        piv_shap, annot=annot_s, fmt="", cmap="YlGnBu", vmin=0.0, vmax=25.0,
        linewidths=0.5, cbar_kws={"label": "% Share of Total Mean |SHAP|"}, ax=axes[1],
    )
    axes[1].set_yticklabels([FEATURE_LABELS[f] for f in SOIL_FEATURES], rotation=0)
    axes[1].set_xlabel("Target Metal")
    axes[1].set_ylabel("")
    axes[1].set_title("Dev Set Exact Interventional Mean |SHAP| (Soil Features Only)\nCell: % Share of Total |SHAP| (Mean |SHAP| in mg/kg)")

    fig.suptitle(
        "Stage 15 Intrinsic Soil Physicochemical Signal (Development Set train_dev, n=313; As n=305)",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(FIG_DIR / "02_intrinsic_soil_feature_importance_zoom.png", bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def plot_03_shap_beeswarm_dev(dev_shap_store: dict[str, tuple[pd.DataFrame, dict]]) -> None:
    """Plot 3: SHAP Summary Beeswarm Plots Across All 7 Metals (Development Set train_dev)."""
    fig = plt.figure(figsize=(18.5, 10.0))
    gs = fig.add_gridspec(2, 4, hspace=0.35, wspace=0.34)
    rng = np.random.default_rng(RANDOM_STATE)
    cmap = plt.get_cmap("coolwarm")

    for idx, sym in enumerate(METAL_ORDER):
        ax = fig.add_subplot(gs[idx // 4, idx % 4])
        X_dev, shap_res = dev_shap_store[sym]
        phi = shap_res["phi_primary"]
        mean_abs = np.mean(np.abs(phi), axis=0)
        order = np.argsort(mean_abs)  # ascending so top feature sits at top row

        for y_pos, j in enumerate(order):
            feat = EFFECTIVE_FEATURES[j]
            vals_phi = phi[:, j]
            jitter = rng.uniform(-0.24, 0.24, size=len(vals_phi))
            if feat == "region_cluster":
                regs = X_dev["region_cluster"].to_numpy()
                colors = [REGION_PALETTE[r] for r in regs]
                ax.scatter(vals_phi, y_pos + jitter, c=colors, s=13, alpha=0.78, edgecolors="none")
            else:
                x_raw = X_dev[feat].to_numpy(dtype=float)
                med = np.nanmedian(x_raw)
                x_fill = np.where(np.isnan(x_raw), med, x_raw)
                lo, hi = np.percentile(x_fill, 2), np.percentile(x_fill, 98)
                norm = np.clip((x_fill - lo) / (hi - lo + 1e-12), 0.0, 1.0)
                ax.scatter(vals_phi, y_pos + jitter, c=cmap(norm), s=13, alpha=0.78, edgecolors="none")

        ax.axvline(0.0, color="black", linestyle="--", linewidth=0.9)
        ax.set_yticks(np.arange(len(order)))
        ax.set_yticklabels([FEATURE_LABELS[EFFECTIVE_FEATURES[j]] for j in order])
        tag = " (Near-Baseline)" if sym == "As" else ""
        ax.set_title(f"{sym}{tag} | Base={shap_res['base_primary']:.1f} mg/kg")
        ax.set_xlabel("SHAP Value (mg/kg impact on prediction)")

    # Panel 8: Legend explaining color encoding for numeric features and region_cluster
    ax_leg = fig.add_subplot(gs[1, 3])
    ax_leg.axis("off")
    handles = [
        Line2D([0], [0], marker="o", color="w", label=REGION_SHORT[r], markerfacecolor=REGION_PALETTE[r], markersize=8)
        for r in REGION_ORDER
    ]
    ax_leg.legend(handles=handles, title="Region Cluster Color Key", loc="upper left", bbox_to_anchor=(0.02, 1.00), frameon=True, fontsize=8.3)

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=mcolors.Normalize(vmin=0, vmax=1))
    sm.set_array([])
    cax = ax_leg.inset_axes([0.06, 0.36, 0.84, 0.06])
    cbar = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cbar.set_ticks([0.0, 0.5, 1.0])
    cbar.set_ticklabels(["Low Value", "Median", "High Value"])
    cbar.set_label("Numeric Soil Feature Value (2nd–98th pct)", fontsize=8.3)
    ax_leg.text(
        0.04, 0.01,
        "Method: Exact Interventional Shapley\n"
        "over all 2^7 = 128 feature coalitions.\n"
        "Partition: train_dev (n=313; As n=305).",
        fontsize=8.1, va="bottom",
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#f7f7f7", edgecolor="#cccccc"),
    )

    fig.suptitle(
        "Stage 15 SHAP Summary Beeswarm (Primary_Ens_TreeLinearPair_FE1b — Development Set train_dev)",
        y=0.98,
    )
    fig.savefig(FIG_DIR / "03_shap_summary_beeswarm_dev.png", bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def plot_04_regional_shap_shifts(shap_region_df: pd.DataFrame) -> None:
    """Plot 4: Regional Baseline SHAP Shifts Across All 7 Metals (Dev vs Unseen Test)."""
    sub = shap_region_df[shap_region_df["model_name"] == "Primary_Ensemble"].copy()
    fig, axes = plt.subplots(2, 4, figsize=(17.5, 8.6))
    axes = axes.ravel()

    x = np.arange(len(REGION_ORDER))
    w = 0.36
    for idx, sym in enumerate(METAL_ORDER):
        ax = axes[idx]
        s_dev = sub[(sub["symbol"] == sym) & (sub["data_partition"] == "train_dev")].set_index("region_cluster").loc[REGION_ORDER]
        s_tst = sub[(sub["symbol"] == sym) & (sub["data_partition"] == "test_holdout")].set_index("region_cluster").loc[REGION_ORDER]

        ax.bar(x - w / 2, s_dev["mean_region_shap_mg_kg"], width=w, color="#4292c6", edgecolor="black", linewidth=0.5,
               label="Dev (train_dev)" if idx == 0 else None)
        ax.bar(x + w / 2, s_tst["mean_region_shap_mg_kg"], width=w, color="#ef6548", edgecolor="black", linewidth=0.5,
               label="Unseen Test (test_holdout)" if idx == 0 else None)
        ax.axhline(0.0, color="black", linewidth=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels([REGION_SHORT[r] for r in REGION_ORDER], rotation=28, ha="right")
        ax.set_ylabel("Mean Region SHAP (mg/kg)")
        ax.set_title(f"{sym}" + (" (Near-Baseline)" if sym == "As" else ""))
        if idx == 0:
            ax.legend(loc="best", frameon=True)

    axes[7].axis("off")
    axes[7].text(
        0.04, 0.5,
        "Regional Geochemical Signatures:\n\n"
        "• Ranipet_Vellore: +Cr, +Cd\n"
        "• Chennai_Ennore: +Pb, +Cd, +Ni\n"
        "• Salem_Dharmapuri: +Ni\n"
        "• Coimbatore_Tiruppur: +Zn, +Cu, +Cr\n"
        "• Cauvery_Delta: Agricultural baseline\n"
        "  (negative shift on Cr, Pb, Ni, Cd)\n"
        "• As: Near-zero shift everywhere.",
        fontsize=9.0, va="center",
        bbox=dict(boxstyle="round,pad=0.6", facecolor="#f7f7f7", edgecolor="#cccccc"),
    )

    fig.suptitle(
        "Stage 15 Regional Cluster SHAP Contribution (mg/kg Shift vs. Background Expectation): Dev vs. Unseen Test",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(FIG_DIR / "04_shap_regional_baseline_shifts.png", bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def plot_05_direction_and_pdp(coef_df: pd.DataFrame, pdp_df: pd.DataFrame) -> None:
    """Plot 5: Direction & Magnitude — Huber_Log1p Standardized Coefficients + Centered 1D PDP Curves (train_dev)."""
    fig = plt.figure(figsize=(18.5, 11.4))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.48, 1.0], hspace=0.35, wspace=0.28)

    # Top-left & Top-middle spanning: Huber_Log1p standardized log-space coefficients heatmap (all 11 features)
    ax_coef = fig.add_subplot(gs[0, :2])
    feat_order = [
        "soil_ph", "soil_ec_dSm", "soc_pct", "clay_pct", "silt_pct", "sand_pct",
        "region_cluster_Cauvery_Delta", "region_cluster_Chennai_Ennore",
        "region_cluster_Coimbatore_Tiruppur", "region_cluster_Ranipet_Vellore",
        "region_cluster_Salem_Dharmapuri",
    ]
    piv_b = coef_df.pivot(index="feature_clean", columns="symbol", values="beta_log1p_full_dev").loc[feat_order, METAL_ORDER]
    piv_sd = coef_df.pivot(index="feature_clean", columns="symbol", values="beta_cv5_sd").loc[feat_order, METAL_ORDER]
    annot_b = piv_b.copy().astype(str)
    for r in piv_b.index:
        for c in piv_b.columns:
            annot_b.loc[r, c] = f"{piv_b.loc[r, c]:+.3f}\n(±{piv_sd.loc[r, c]:.3f})"
    sns.heatmap(
        piv_b, annot=annot_b, fmt="", annot_kws={"size": 7.4}, cmap="RdBu_r", center=0.0, vmin=-0.6, vmax=0.6,
        linewidths=0.5, cbar_kws={"label": "Huber Coefficient β in log1p(y) Space"}, ax=ax_coef,
    )
    pretty_names = [
        FEATURE_LABELS[f] if f in FEATURE_LABELS else f.replace("region_cluster_", "Region: ")
        for f in feat_order
    ]
    ax_coef.set_yticklabels(pretty_names, rotation=0)
    ax_coef.set_xlabel("Target Metal")
    ax_coef.set_ylabel("")
    ax_coef.set_title("A. Huber_Log1p Standardized Log-Space Coefficients (Full train_dev ± 5-Fold CV SD)")

    # Selected high-signal PDP comparisons (Ni-SOC, Cu-SOC, Pb-SOC, Cr-Silt/Clay)
    pdp_pairs = [
        (0, 2, "Ni", "soc_pct", "B. Ni vs. SOC (%) — Strongest Organo-Mineral Effect"),
        (1, 0, "Cu", "soc_pct", "C. Cu vs. SOC (%) — Positive Organic Complexation"),
        (1, 1, "Zn", "soc_pct", "D. Zn vs. SOC (%) — Moderate Positive Slope"),
        (1, 2, "Cr", "silt_pct", "E. Cr vs. Silt (%) — Subtle Texture Gradient"),
    ]
    model_styles = {
        "Primary_Ensemble": ("#1b7837", "-", 2.3),
        "ExtraTrees_Raw": ("#3182bd", "--", 1.7),
        "Huber_Log1p": ("#d95f02", ":", 1.9),
    }
    for r_i, c_i, sym, feat, title in pdp_pairs:
        ax = fig.add_subplot(gs[r_i, c_i])
        sub = pdp_df[(pdp_df["symbol"] == sym) & (pdp_df["feature"] == feat)]
        for mname, (col, ls, lw) in model_styles.items():
            msub = sub[sub["model_name"] == mname]
            ax.plot(msub["grid_value"], msub["pdp_centered_shift_mg_kg"], color=col, linestyle=ls, linewidth=lw, label=mname)
        ax.axhline(0.0, color="black", linewidth=0.7, alpha=0.6)
        ax.set_xlabel(FEATURE_LABELS[feat])
        ax.set_ylabel("Centered PDP Shift (mg/kg)")
        ax.set_title(title)
        if sym == "Ni":
            ax.legend(loc="upper left", frameon=True, fontsize=8.0)

    fig.suptitle(
        "Stage 15 Feature Effect Direction & Magnitude (Development Set train_dev, n=313; As n=305)",
        y=0.99,
    )
    fig.savefig(FIG_DIR / "05_feature_effect_direction_and_pdp.png", bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def plot_06_individual_waterfalls(case_records: list[dict]) -> None:
    """Plot 6: Individual Sample Waterfall Explanations on Selected Unseen Test Holdout Cases."""
    # Plot 6 key unseen test cases (covering baseline, well-predicted hotspots, tail under-predictions, over-prediction, As failure)
    selected_keys = [
        ("Pb", "TN_SOIL_0224"),
        ("Ni", "TN_SOIL_0364"),
        ("Cr", "TN_SOIL_0147"),
        ("Pb", "TN_SOIL_0415"),
        ("Cd", "TN_SOIL_0130"),
        ("As", "TN_SOIL_0044"),
    ]
    rec_map = {(r["symbol"], r["sample_id"]): r for r in case_records if r["data_partition"] == "test_holdout"}

    fig, axes = plt.subplots(2, 3, figsize=(18.0, 9.4))
    axes = axes.ravel()

    for ax, key in zip(axes, selected_keys):
        rec = rec_map[key]
        contribs = sorted(rec["contributions"], key=lambda d: abs(d["phi_primary_mg_kg"]))
        labels = []
        vals = []
        for c in contribs:
            rv = c["raw_value"]
            rv_str = (
                REGION_SHORT.get(str(rv), str(rv))
                if c["feature"] == "region_cluster"
                else ("NaN (imp)" if rv is None else f"{rv:.2f}")
            )
            labels.append(f"{FEATURE_LABELS[c['feature']]} = {rv_str}")
            vals.append(c["phi_primary_mg_kg"])

        base = rec["base_value_primary_mg_kg"]
        running = base
        starts = []
        for v in vals:
            starts.append(running)
            running += v

        y_pos = np.arange(len(vals))
        colors = ["#d73027" if v >= 0 else "#4575b4" for v in vals]
        ax.barh(y_pos, vals, left=starts, height=0.62, color=colors, edgecolor="black", linewidth=0.5)
        ax.axvline(base, color="#666666", linestyle=":", linewidth=1.1, label=f"Base E[f(X)]={base:.2f}")
        ax.axvline(rec["y_pred_primary_mg_kg"], color="#1b7837", linestyle="-", linewidth=1.4,
                   label=f"Pred={rec['y_pred_primary_mg_kg']:.2f}")
        ax.axvline(rec["y_true_mg_kg"], color="black", linestyle="--", linewidth=1.4,
                   label=f"Actual={rec['y_true_mg_kg']:.2f}")

        all_x = [base, rec["y_pred_primary_mg_kg"], rec["y_true_mg_kg"]] + starts + [s + v for s, v in zip(starts, vals)]
        lo_x, hi_x = min(all_x), max(all_x)
        span_x = max(hi_x - lo_x, 1.0)
        ax.set_xlim(lo_x - 0.24 * span_x, hi_x + 0.16 * span_x)

        for yp, st, v in zip(y_pos, starts, vals):
            pad = 0.018 * span_x
            txt_x = st + v + (pad if v >= 0 else -pad)
            ha = "left" if v >= 0 else "right"
            ax.text(txt_x, yp, f"{v:+.2f}", va="center", ha=ha, fontsize=7.6)

        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels, fontsize=8.0)
        ax.set_xlabel(f"{rec['symbol']} Concentration (mg/kg)")
        ax.set_title(
            f"{rec['symbol']} | {rec['sample_id']} ({REGION_SHORT[rec['region_cluster']]})\n"
            f"{rec['role']} [Unseen Test]",
            fontsize=9.5,
        )
        ax.legend(loc="lower right", fontsize=7.5, frameon=True)

    fig.suptitle(
        "Stage 15 Individual Prediction Waterfall Explanations (Unseen Test Holdout Samples — Primary Ensemble)",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(FIG_DIR / "06_individual_waterfall_explanations.png", bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def plot_07_model_explanation_comparison(
    mdi_df: pd.DataFrame,
    perm_df: pd.DataFrame,
    shap_global_df: pd.DataFrame,
) -> None:
    """Plot 7: Cross-Model & Cross-Method Explanation Comparison (Dev Set train_dev)."""
    fig, axes = plt.subplots(1, 2, figsize=(16.5, 5.8))

    # Panel A: Share of Total Mean |SHAP| attributed to region_cluster across models & metals
    s_dev = shap_global_df[
        (shap_global_df["data_partition"] == "train_dev")
        & (shap_global_df["feature"] == "region_cluster")
    ]
    piv_reg = s_dev.pivot(index="symbol", columns="model_name", values="share_of_total_abs_shap_pct").loc[
        METAL_ORDER, ["Primary_Ensemble", "ExtraTrees_Raw", "Huber_Log1p"]
    ]
    x = np.arange(len(METAL_ORDER))
    w = 0.26
    cols = ["#1b7837", "#3182bd", "#d95f02"]
    for j, mname in enumerate(["Primary_Ensemble", "ExtraTrees_Raw", "Huber_Log1p"]):
        axes[0].bar(x + (j - 1) * w, piv_reg[mname], width=w, color=cols[j], edgecolor="black", linewidth=0.5, label=mname)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(METAL_ORDER)
    axes[0].set_ylim(0, 100)
    axes[0].set_ylabel("% of Total Mean |SHAP| from Region Cluster")
    axes[0].set_title("A. Regional Dominance vs. Intrinsic Soil Share Across Models (train_dev)")
    axes[0].legend(frameon=True)

    # Panel B: ExtraTrees_Raw Method Comparison — MDI Share (%) vs Dev OOF Perm Share (%) vs Mean |SHAP| Share (%)
    # Show on 6 predictive metals for intrinsic soil features total share (100 - region share) vs As
    mdi_dom = mdi_df[(mdi_df["level"] == "domain_grouped") & (mdi_df["feature"] == "region_cluster")].set_index("symbol")["mdi_pct"]
    et_shap_reg = s_dev[s_dev["model_name"] == "ExtraTrees_Raw"].set_index("symbol")["share_of_total_abs_shap_pct"]
    et_perm = perm_df[
        (perm_df["model_name"] == "ExtraTrees_Raw") & (perm_df["data_partition"] == "train_dev_5fold_oof")
    ].copy()
    et_perm["pos_r2"] = np.maximum(et_perm["r2_drop_mean"], 0.0)
    tot_pos = et_perm.groupby("symbol")["pos_r2"].sum().replace(0.0, np.nan)
    reg_perm_share = (
        et_perm[et_perm["feature_or_block"] == "region_cluster"].set_index("symbol")["pos_r2"] / tot_pos * 100.0
    ).fillna(0.0)

    comp_df = pd.DataFrame({
        "ExtraTrees MDI": [100.0 - float(mdi_dom[s]) for s in METAL_ORDER],
        "ExtraTrees Mean |SHAP|": [100.0 - float(et_shap_reg[s]) for s in METAL_ORDER],
        "ExtraTrees Dev OOF Perm": [100.0 - float(reg_perm_share[s]) if float(tot_pos.get(s, 0.0) or 0.0) > 0 else 0.0 for s in METAL_ORDER],
    }, index=METAL_ORDER)
    comp_cols = ["#9e9ac8", "#6baed6", "#08519c"]
    for j, cname in enumerate(comp_df.columns):
        axes[1].bar(x + (j - 1) * w, comp_df[cname], width=w, color=comp_cols[j], edgecolor="black", linewidth=0.5, label=cname)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(METAL_ORDER)
    axes[1].set_ylim(0, 105)
    as_mdi_soil = float(comp_df.loc["As", "ExtraTrees MDI"])
    axes[1].set_ylabel("% Credit Assigned to Intrinsic Soil Features")
    axes[1].set_title(f"B. ExtraTrees_Raw Method Comparison: MDI Bias vs. SHAP vs. OOF Permutation\n(On Non-Predictable As, MDI Assigns {as_mdi_soil:.1f}% to Soil Noise Splits While OOF Perm Shows Zero Signal)")
    axes[1].legend(frameon=True)

    fig.suptitle(
        "Stage 15 Cross-Model & Cross-Method Explainability Comparison (Development Set train_dev)",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(FIG_DIR / "07_model_explanation_comparison.png", bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def main() -> None:
    t_start = time.perf_counter()
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    before_digests = verify_upstream_and_models()
    print("Upstream datasets and frozen models SHA-256 verified.", flush=True)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    cfg = load_task_config()
    targets = [t["column"] for t in cfg["target_variables"]]
    symbols = {t["column"]: t["symbol"] for t in cfg["target_variables"]}
    s14_preds = pd.read_csv(S14_PRED_PATH)

    mdi_rows_all: list[dict] = []
    coef_rows_all: list[dict] = []
    perm_rows_all: list[dict] = []
    block_perm_rows_all: list[dict] = []
    shap_global_all: list[dict] = []
    shap_region_all: list[dict] = []
    pdp_rows_all: list[dict] = []
    dev_shap_frames: list[pd.DataFrame] = []
    test_shap_frames: list[pd.DataFrame] = []
    dev_shap_store: dict[str, tuple[pd.DataFrame, dict]] = {}
    test_shap_store: dict[str, tuple[pd.DataFrame, dict]] = {}
    efficiency_log: dict[str, dict] = {}
    case_records: list[dict] = []

    for target in targets:
        sym = symbols[target]
        t_m = time.perf_counter()
        d = load_master_split("F_full_primary", target=target, include_test=True)
        X_dev, y_dev, meta_dev = d["X_dev"], d["y_dev"], d["meta_dev"]
        X_test, y_test, meta_test = d["X_test"], d["y_test"], d["meta_test"]

        primary_est = joblib.load(MODEL_DIR / f"primary_ensemble_{sym}.joblib")

        # Sanity check: frozen ensemble matches Stage 14 test predictions exactly
        p_s14 = s14_preds[
            (s14_preds["symbol"] == sym) & (s14_preds["model_key"] == "Primary_Ens_TreeLinearPair_FE1b")
        ]["y_pred"].to_numpy()
        p_now = primary_est.predict(X_test)
        assert np.allclose(p_now, p_s14, atol=1e-10), f"Stage 14 prediction mismatch on {sym}"

        folds = get_dev_cv_splits(meta_dev, n_splits=5, random_state=RANDOM_STATE)

        # Task 1: Intrinsic Importances (MDI + Huber Log1p Coefficients)
        mdi_r, coef_r = extract_intrinsic_importances(sym, target, primary_est, X_dev, y_dev, folds)
        mdi_rows_all.extend(mdi_r)
        coef_rows_all.extend(coef_r)

        # Task 2: Permutation Importance (Dev 5-Fold OOF + Unseen Test + Compositional Blocks)
        p_indiv, p_blk = compute_permutation_importances(sym, target, primary_est, X_dev, y_dev, X_test, y_test, folds)
        perm_rows_all.extend(p_indiv)
        block_perm_rows_all.extend(p_blk)

        # Task 3: Exact Interventional Shapley Values (Full train_dev Background)
        shap_dev = compute_exact_interventional_shap(primary_est, X_dev, X_dev)
        shap_test = compute_exact_interventional_shap(primary_est, X_dev, X_test)
        dev_shap_store[sym] = (X_dev, shap_dev)
        test_shap_store[sym] = (X_test, shap_test)
        efficiency_log[sym] = {
            "dev_max_efficiency_error": shap_dev["max_efficiency_error"],
            "test_max_efficiency_error": shap_test["max_efficiency_error"],
            "base_primary_mg_kg": round(shap_dev["base_primary"], 4),
            "base_extratrees_mg_kg": round(shap_dev["base_et"], 4),
            "base_huber_log1p_mg_kg": round(shap_dev["base_hb"], 4),
        }

        g_dev, r_dev = summarize_shap_results(sym, target, "train_dev", X_dev, shap_dev)
        g_tst, r_tst = summarize_shap_results(sym, target, "test_holdout", X_test, shap_test)
        shap_global_all.extend(g_dev + g_tst)
        shap_region_all.extend(r_dev + r_tst)

        for part_name, meta_part, y_part, s_res, bucket in [
            ("train_dev", meta_dev, y_dev, shap_dev, dev_shap_frames),
            ("test_holdout", meta_test, y_test, shap_test, test_shap_frames),
        ]:
            df_s = pd.DataFrame({
                "sample_id": meta_part["sample_id"].values,
                "region_cluster": meta_part["region_cluster"].values,
                "land_use": meta_part["land_use"].values,
                "data_partition": part_name,
                "symbol": sym,
                "target": target,
                "y_true": y_part.to_numpy(dtype=float),
                "y_pred_primary": s_res["pred_primary"],
                "y_pred_extratrees": s_res["pred_et"],
                "y_pred_huber_log1p": s_res["pred_hb"],
                "base_value_primary": s_res["base_primary"],
            })
            for j, feat in enumerate(EFFECTIVE_FEATURES):
                df_s[f"shap_primary_{feat}"] = s_res["phi_primary"][:, j]
            bucket.append(df_s)

        # Task 6: 1D Partial Dependence Curves on train_dev
        pdp_rows_all.extend(compute_pdp_dev(sym, target, primary_est, X_dev))

        # Task 7: Individual Sample Explanations
        for c_sym, c_sid, c_role in INDIVIDUAL_TEST_CASES:
            if c_sym == sym:
                case_records.append(
                    build_individual_case_record(
                        sym, target, c_sid, c_role, "test_holdout",
                        X_test, y_test, meta_test, shap_test,
                    )
                )
        if sym == INDIVIDUAL_DEV_REFERENCE[0]:
            case_records.append(
                build_individual_case_record(
                    sym, target, INDIVIDUAL_DEV_REFERENCE[1], INDIVIDUAL_DEV_REFERENCE[2], "train_dev",
                    X_dev, y_dev, meta_dev, shap_dev,
                )
            )

        print(f"  Completed XAI for {sym} in {time.perf_counter() - t_m:.1f}s (SHAP err={shap_test['max_efficiency_error']:.2e})", flush=True)

    # Save structured tables
    mdi_df = pd.DataFrame(mdi_rows_all)
    coef_df = pd.DataFrame(coef_rows_all)
    perm_df = pd.DataFrame(perm_rows_all)
    block_df = pd.DataFrame(block_perm_rows_all)
    shap_global_df = pd.DataFrame(shap_global_all)
    shap_region_df = pd.DataFrame(shap_region_all)
    pdp_df = pd.DataFrame(pdp_rows_all)

    mdi_df.to_csv(OUT_DIR / "intrinsic_extratrees_mdi.csv", index=False)
    coef_df.to_csv(OUT_DIR / "intrinsic_huber_log1p_coefficients.csv", index=False)
    perm_df.to_csv(OUT_DIR / "permutation_importance_dev_oof_vs_test.csv", index=False)
    block_df.to_csv(OUT_DIR / "permutation_importance_grouped_blocks.csv", index=False)
    shap_global_df.to_csv(OUT_DIR / "shap_global_summary_dev_and_test.csv", index=False)
    shap_region_df.to_csv(OUT_DIR / "shap_region_cluster_shifts.csv", index=False)
    pdp_df.to_csv(OUT_DIR / "pdp_and_directional_effects_dev.csv", index=False)
    pd.concat(dev_shap_frames, ignore_index=True).to_csv(OUT_DIR / "shap_values_dev_primary.csv", index=False)
    pd.concat(test_shap_frames, ignore_index=True).to_csv(OUT_DIR / "shap_values_test_primary.csv", index=False)
    with open(OUT_DIR / "individual_sample_explanations.json", "w", encoding="utf-8") as f:
        json.dump(case_records, f, indent=2)

    # Task 9: Cross-model / cross-method explanation rank agreement table
    comp_rows = []
    for sym in METAL_ORDER:
        p_dev = perm_df[(perm_df["symbol"] == sym) & (perm_df["data_partition"] == "train_dev_5fold_oof")]
        p_tst = perm_df[(perm_df["symbol"] == sym) & (perm_df["data_partition"] == "test_holdout")]
        s_dev = shap_global_df[(shap_global_df["symbol"] == sym) & (shap_global_df["data_partition"] == "train_dev")]

        v_prim_dev_perm = p_dev[p_dev["model_name"] == "Primary_Ensemble"].set_index("feature_or_block").loc[EFFECTIVE_FEATURES, "r2_drop_mean"]
        v_prim_tst_perm = p_tst[p_tst["model_name"] == "Primary_Ensemble"].set_index("feature_or_block").loc[EFFECTIVE_FEATURES, "r2_drop_mean"]
        v_prim_dev_shap = s_dev[s_dev["model_name"] == "Primary_Ensemble"].set_index("feature").loc[EFFECTIVE_FEATURES, "mean_abs_shap_mg_kg"]
        v_et_dev_shap = s_dev[s_dev["model_name"] == "ExtraTrees_Raw"].set_index("feature").loc[EFFECTIVE_FEATURES, "mean_abs_shap_mg_kg"]
        v_hb_dev_shap = s_dev[s_dev["model_name"] == "Huber_Log1p"].set_index("feature").loc[EFFECTIVE_FEATURES, "mean_abs_shap_mg_kg"]
        v_et_mdi = mdi_df[(mdi_df["symbol"] == sym) & (mdi_df["level"] == "domain_grouped")].set_index("feature").loc[EFFECTIVE_FEATURES, "mdi_importance"]

        comp_rows.append({
            "symbol": sym,
            "rho_primary_dev_perm_vs_test_perm": round(float(stats.spearmanr(v_prim_dev_perm, v_prim_tst_perm).statistic), 4),
            "rho_primary_dev_perm_vs_dev_shap": round(float(stats.spearmanr(v_prim_dev_perm, v_prim_dev_shap).statistic), 4),
            "rho_et_shap_vs_huber_shap": round(float(stats.spearmanr(v_et_dev_shap, v_hb_dev_shap).statistic), 4),
            "rho_et_mdi_vs_et_shap": round(float(stats.spearmanr(v_et_mdi, v_et_dev_shap).statistic), 4),
            "primary_dev_region_shap_share_pct": round(float(
                s_dev[(s_dev["model_name"] == "Primary_Ensemble") & (s_dev["feature"] == "region_cluster")]["share_of_total_abs_shap_pct"].iloc[0]
            ), 2),
            "et_dev_region_shap_share_pct": round(float(
                s_dev[(s_dev["model_name"] == "ExtraTrees_Raw") & (s_dev["feature"] == "region_cluster")]["share_of_total_abs_shap_pct"].iloc[0]
            ), 2),
            "huber_dev_region_shap_share_pct": round(float(
                s_dev[(s_dev["model_name"] == "Huber_Log1p") & (s_dev["feature"] == "region_cluster")]["share_of_total_abs_shap_pct"].iloc[0]
            ), 2),
        })
    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(OUT_DIR / "model_explanation_comparison.csv", index=False)

    # Generate all 7 Stage 15 figures
    _configure_plot_style()
    plot_01_global_perm_dev_vs_test(perm_df, block_df)
    plot_02_soil_feature_zoom(perm_df, shap_global_df)
    plot_03_shap_beeswarm_dev(dev_shap_store)
    plot_04_regional_shap_shifts(shap_region_df)
    plot_05_direction_and_pdp(coef_df, pdp_df)
    plot_06_individual_waterfalls(case_records)
    plot_07_model_explanation_comparison(mdi_df, perm_df, shap_global_df)

    after_digests = verify_upstream_and_models(before_digests)

    exp_cfg = {
        "stage": "Stage 15: Explainable AI (XAI) Analysis",
        "models_explained": [
            "Primary_Ens_TreeLinearPair_FE1b (50% ExtraTrees_Raw + 50% Huber_Log1p)",
            "ExtraTrees_Raw (FE1b_Prune_Coords_And_LandUse)",
            "Huber_Log1p (FE1b_Prune_Coords_And_LandUse)",
        ],
        "retuned_or_modified_after_test": False,
        "upstream_and_model_digests_verified_unmodified": True,
        "sha256_digests": after_digests,
        "shap_methodology": {
            "algorithm": "Exact Interventional (Marginal) Shapley Values over all 2^7 = 128 domain-feature coalitions",
            "background_dataset": "Full train_dev set (n=313; n=305 for As)",
            "efficiency_verification": efficiency_log,
            "reason_for_exact_coalition_shap": "shap library not installed in environment; 7 effective features allow exact 2^7=128 coalition evaluation with zero sampling error and exact linearity across ensemble components.",
        },
        "permutation_methodology": {
            "dev_oof": f"5-fold StratifiedKFold OOF permutation importance (n_repeats={N_PERM_REPEATS_DEV_OOF}, random_state={RANDOM_STATE})",
            "unseen_test": f"Frozen Stage 14 models on test_holdout (n_repeats={N_PERM_REPEATS_TEST}, random_state={RANDOM_STATE})",
            "grouped_blocks": PERM_BLOCKS,
        },
        "environment": {
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "scikit_learn": sklearn.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "joblib": joblib.__version__,
        },
        "elapsed_seconds": round(time.perf_counter() - t_start, 2),
    }
    with open(OUT_DIR / "experiment_config.json", "w", encoding="utf-8") as f:
        json.dump(exp_cfg, f, indent=2)

    print("\n=== STAGE 15 SUMMARY: MODEL & METHOD AGREEMENT ===", flush=True)
    print(comp_df.to_string(index=False), flush=True)
    print(f"\nStage 15 complete in {time.perf_counter() - t_start:.1f}s.", flush=True)


def run_plots_and_config_from_saved() -> None:
    """Regenerate all Stage 15 figures and experiment_config.json from saved Stage 15 outputs."""
    t_start = time.perf_counter()
    before_digests = verify_upstream_and_models()
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    mdi_df = pd.read_csv(OUT_DIR / "intrinsic_extratrees_mdi.csv")
    coef_df = pd.read_csv(OUT_DIR / "intrinsic_huber_log1p_coefficients.csv")
    perm_df = pd.read_csv(OUT_DIR / "permutation_importance_dev_oof_vs_test.csv")
    block_df = pd.read_csv(OUT_DIR / "permutation_importance_grouped_blocks.csv")
    shap_global_df = pd.read_csv(OUT_DIR / "shap_global_summary_dev_and_test.csv")
    shap_region_df = pd.read_csv(OUT_DIR / "shap_region_cluster_shifts.csv")
    pdp_df = pd.read_csv(OUT_DIR / "pdp_and_directional_effects_dev.csv")
    dev_shap_df = pd.read_csv(OUT_DIR / "shap_values_dev_primary.csv")
    test_shap_df = pd.read_csv(OUT_DIR / "shap_values_test_primary.csv")
    comp_df = pd.read_csv(OUT_DIR / "model_explanation_comparison.csv")
    with open(OUT_DIR / "individual_sample_explanations.json", "r", encoding="utf-8") as f:
        case_records = json.load(f)

    # Ensure region_cluster is also included in permutation_importance_grouped_blocks.csv for completeness
    if "region_cluster" not in set(block_df["feature_or_block"]):
        reg_rows = perm_df[perm_df["feature_or_block"] == "region_cluster"]
        block_df = pd.concat([reg_rows, block_df], ignore_index=True)
        block_df.to_csv(OUT_DIR / "permutation_importance_grouped_blocks.csv", index=False)

    # Reconstruct dev_shap_store & efficiency verification
    dev_shap_store: dict[str, tuple[pd.DataFrame, dict]] = {}
    efficiency_log: dict[str, dict] = {}
    cfg = load_task_config()
    sym_to_target = {t["symbol"]: t["column"] for t in cfg["target_variables"]}
    shap_cols = [f"shap_primary_{f}" for f in EFFECTIVE_FEATURES]
    for sym in METAL_ORDER:
        d = load_master_split("F_full_primary", target=sym_to_target[sym], include_test=False)
        X_dev = d["X_dev"]
        sub_d = dev_shap_df[dev_shap_df["symbol"] == sym].reset_index(drop=True)
        sub_t = test_shap_df[test_shap_df["symbol"] == sym].reset_index(drop=True)
        phi_primary = sub_d[shap_cols].to_numpy(dtype=float)
        dev_err = float(np.max(np.abs(phi_primary.sum(axis=1) + sub_d["base_value_primary"].to_numpy() - sub_d["y_pred_primary"].to_numpy())))
        tst_err = float(np.max(np.abs(sub_t[shap_cols].to_numpy(dtype=float).sum(axis=1) + sub_t["base_value_primary"].to_numpy() - sub_t["y_pred_primary"].to_numpy())))
        efficiency_log[sym] = {
            "dev_max_efficiency_error": dev_err,
            "test_max_efficiency_error": tst_err,
            "base_primary_mg_kg": round(float(sub_d["base_value_primary"].iloc[0]), 4),
        }
        dev_shap_store[sym] = (
            X_dev,
            {
                "phi_primary": phi_primary,
                "base_primary": float(sub_d["base_value_primary"].iloc[0]),
            },
        )

    _configure_plot_style()
    plot_01_global_perm_dev_vs_test(perm_df, block_df)
    plot_02_soil_feature_zoom(perm_df, shap_global_df)
    plot_03_shap_beeswarm_dev(dev_shap_store)
    plot_04_regional_shap_shifts(shap_region_df)
    plot_05_direction_and_pdp(coef_df, pdp_df)
    plot_06_individual_waterfalls(case_records)
    plot_07_model_explanation_comparison(mdi_df, perm_df, shap_global_df)

    after_digests = verify_upstream_and_models(before_digests)
    exp_cfg = {
        "stage": "Stage 15: Explainable AI (XAI) Analysis",
        "models_explained": [
            "Primary_Ens_TreeLinearPair_FE1b (50% ExtraTrees_Raw + 50% Huber_Log1p)",
            "ExtraTrees_Raw (FE1b_Prune_Coords_And_LandUse)",
            "Huber_Log1p (FE1b_Prune_Coords_And_LandUse)",
        ],
        "retuned_or_modified_after_test": False,
        "upstream_and_model_digests_verified_unmodified": True,
        "sha256_digests": after_digests,
        "shap_methodology": {
            "algorithm": "Exact Interventional (Marginal) Shapley Values over all 2^7 = 128 domain-feature coalitions",
            "background_dataset": "Full train_dev set (n=313; n=305 for As)",
            "efficiency_verification": efficiency_log,
            "reason_for_exact_coalition_shap": "shap library not installed in environment; 7 effective features allow exact 2^7=128 coalition evaluation with zero sampling error and exact linearity across ensemble components.",
        },
        "permutation_methodology": {
            "dev_oof": f"5-fold StratifiedKFold OOF permutation importance (n_repeats={N_PERM_REPEATS_DEV_OOF}, random_state={RANDOM_STATE})",
            "unseen_test": f"Frozen Stage 14 models on test_holdout (n_repeats={N_PERM_REPEATS_TEST}, random_state={RANDOM_STATE})",
            "grouped_blocks": PERM_BLOCKS,
        },
        "environment": {
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "scikit_learn": sklearn.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "joblib": joblib.__version__,
        },
        "elapsed_seconds_plots": round(time.perf_counter() - t_start, 2),
    }
    with open(OUT_DIR / "experiment_config.json", "w", encoding="utf-8") as f:
        json.dump(exp_cfg, f, indent=2)

    print("\n=== STAGE 15 SUMMARY: MODEL & METHOD AGREEMENT ===", flush=True)
    print(comp_df.to_string(index=False), flush=True)
    print(f"\nStage 15 plots & config regenerated in {time.perf_counter() - t_start:.1f}s.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--from-saved", action="store_true", help="Regenerate plots and config from saved CSV/JSON outputs.")
    args = parser.parse_args()
    if args.from_saved:
        run_plots_and_config_from_saved()
    else:
        main()
