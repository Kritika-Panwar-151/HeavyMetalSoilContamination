"""
Stage 5: Reproducible Train/Test Data Splitting (70% Development / 30% Final Test).

Uses scikit-learn's train_test_split stratified by region_cluster with fixed
random_state=42 on data/processed/cleaned_soil_dataset.csv (448 unique rows).

Strictly leakage-safe:
  - Does NOT overwrite DataSet.csv or cleaned_soil_dataset.csv.
  - Does NOT fit any imputer, scaler, encoder, or model.
  - Saves both unified master split CSVs (preserving sample_id and all ablation
    columns) and explicitly separated X/y CSVs for the primary feature set.
  - Locks the 30% test_holdout partition for final evaluation only (Stage 14).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split


ROOT = Path(__file__).resolve().parent.parent
RAW_PATH = ROOT / "DataSet.csv"
CLEAN_PATH = ROOT / "data" / "processed" / "cleaned_soil_dataset.csv"
CONFIG_PATH = ROOT / "configs" / "task_definition.json"
SPLIT_DIR = ROOT / "data" / "splits"

RANDOM_STATE = 42
TEST_SIZE = 0.30
STRATIFY_COL = "region_cluster"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_task_config() -> dict:
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def load_master_split(
    feature_set: str = "F_full_primary",
    target: str | None = None,
    include_test: bool = False,
) -> dict:
    """
    Reusable loader for Stages 6–15 ensuring every experiment uses the exact
    same master 70% development and 30% final test split.

    By default, include_test=False to prevent accidental access to the 30%
    holdout test set during development, CV, feature engineering, and tuning.
    """
    cfg = load_task_config()
    fs = cfg["feature_sets"][feature_set]
    feature_cols = fs["numerical"] + fs["categorical"]
    target_cols = [t["column"] for t in cfg["target_variables"]]

    dev_df = pd.read_csv(SPLIT_DIR / "train_dev.csv")
    if target is not None:
        assert target in target_cols, f"Unknown target: {target}"
        dev_mask = dev_df[target].notna()
        dev_use = dev_df.loc[dev_mask].reset_index(drop=True)
        out = {
            "X_dev": dev_use[feature_cols].copy(),
            "y_dev": dev_use[target].copy(),
            "meta_dev": dev_use[["sample_id", "region_cluster", "latitude", "longitude", "land_use"]].copy(),
        }
    else:
        out = {
            "X_dev": dev_df[feature_cols].copy(),
            "y_dev": dev_df[target_cols].copy(),
            "meta_dev": dev_df[["sample_id", "region_cluster", "latitude", "longitude", "land_use"]].copy(),
        }

    if include_test:
        test_df = pd.read_csv(SPLIT_DIR / "test_holdout.csv")
        if target is not None:
            test_mask = test_df[target].notna()
            test_use = test_df.loc[test_mask].reset_index(drop=True)
            out["X_test"] = test_use[feature_cols].copy()
            out["y_test"] = test_use[target].copy()
            out["meta_test"] = test_use[["sample_id", "region_cluster", "latitude", "longitude", "land_use"]].copy()
        else:
            out["X_test"] = test_df[feature_cols].copy()
            out["y_test"] = test_df[target_cols].copy()
            out["meta_test"] = test_df[["sample_id", "region_cluster", "latitude", "longitude", "land_use"]].copy()

    return out


def main() -> None:
    assert CLEAN_PATH.exists(), f"Cleaned dataset missing: {CLEAN_PATH}"
    assert CONFIG_PATH.exists(), f"Task config missing: {CONFIG_PATH}"

    raw_sha_before = sha256_file(RAW_PATH)
    clean_sha_before = sha256_file(CLEAN_PATH)

    cfg = load_task_config()
    df = pd.read_csv(CLEAN_PATH)
    assert df.shape == (448, 19), f"Unexpected cleaned shape: {df.shape}"
    assert df["sample_id"].nunique() == len(df), "Duplicate sample_id found!"

    # 1. Separate finalized primary input features and target variables
    fs_primary = cfg["feature_sets"]["F_full_primary"]
    feature_cols = fs_primary["numerical"] + fs_primary["categorical"]
    target_cols = [t["column"] for t in cfg["target_variables"]]

    # Verify strict separation (zero overlap between X, y, and excluded columns)
    assert set(feature_cols).isdisjoint(set(target_cols)), "Overlap between features and targets!"
    assert "sample_id" not in feature_cols and "sampling_year" not in feature_cols

    X_all = df[feature_cols].copy()
    y_all = df[target_cols].copy()

    # 2. Perform reproducible 70:30 split stratified by region_cluster
    idx_dev, idx_test = train_test_split(
        df.index.to_numpy(),
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        shuffle=True,
        stratify=df[STRATIFY_COL],
    )

    # Sort indices deterministically for clean reproducibility (note: never use row order as a feature)
    df_dev = df.loc[idx_dev].reset_index(drop=True)
    df_test = df.loc[idx_test].reset_index(drop=True)

    X_dev = X_all.loc[idx_dev].reset_index(drop=True)
    y_dev = y_all.loc[idx_dev].reset_index(drop=True)
    X_test = X_all.loc[idx_test].reset_index(drop=True)
    y_test = y_all.loc[idx_test].reset_index(drop=True)

    # 3. Strict integrity & zero-overlap verification
    dev_ids = set(df_dev["sample_id"])
    test_ids = set(df_test["sample_id"])
    all_ids = set(df["sample_id"])

    assert len(dev_ids) == len(df_dev), "Duplicate sample_id in train_dev!"
    assert len(test_ids) == len(df_test), "Duplicate sample_id in test_holdout!"
    assert dev_ids.isdisjoint(test_ids), "CRITICAL: Overlap detected between train_dev and test_holdout!"
    assert dev_ids.union(test_ids) == all_ids, "CRITICAL: Split union does not match full cleaned dataset!"
    assert len(df_dev) + len(df_test) == len(df) == 448

    # Confirm exact reproducibility by re-running train_test_split
    idx_dev_check, idx_test_check = train_test_split(
        df.index.to_numpy(),
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        shuffle=True,
        stratify=df[STRATIFY_COL],
    )
    assert (idx_dev == idx_dev_check).all() and (idx_test == idx_test_check).all(), "Split not reproducible!"

    # 4. Save split files cleanly without altering upstream datasets
    SPLIT_DIR.mkdir(parents=True, exist_ok=True)
    files_to_write = {
        "train_dev": (SPLIT_DIR / "train_dev.csv", df_dev),
        "test_holdout": (SPLIT_DIR / "test_holdout.csv", df_test),
        "X_train_dev": (SPLIT_DIR / "X_train_dev.csv", X_dev),
        "y_train_dev": (SPLIT_DIR / "y_train_dev.csv", y_dev),
        "X_test_holdout": (SPLIT_DIR / "X_test_holdout.csv", X_test),
        "y_test_holdout": (SPLIT_DIR / "y_test_holdout.csv", y_test),
    }
    saved_meta = {}
    for name, (path, frame) in files_to_write.items():
        frame.to_csv(path, index=False, lineterminator="\n")
        saved_meta[name] = {
            "path": str(path),
            "rows": int(frame.shape[0]),
            "columns": int(frame.shape[1]),
            "sha256": sha256_file(path),
        }

    # Verify upstream datasets untouched
    assert raw_sha_before == sha256_file(RAW_PATH), "CRITICAL: DataSet.csv changed!"
    assert clean_sha_before == sha256_file(CLEAN_PATH), "CRITICAL: cleaned_soil_dataset.csv changed!"

    # 5. Compute structural split diagnostics (NO target metric peeking!)
    reg_summary = {}
    for reg in sorted(df[STRATIFY_COL].unique()):
        n_tot = int((df[STRATIFY_COL] == reg).sum())
        n_dev = int((df_dev[STRATIFY_COL] == reg).sum())
        n_tst = int((df_test[STRATIFY_COL] == reg).sum())
        reg_summary[reg] = {
            "total": n_tot,
            "train_dev": n_dev,
            "train_dev_pct": round(n_dev / n_tot * 100, 2),
            "test_holdout": n_tst,
            "test_holdout_pct": round(n_tst / n_tot * 100, 2),
        }

    lu_summary = {}
    for lu in sorted(df["land_use"].unique()):
        n_tot = int((df["land_use"] == lu).sum())
        n_dev = int((df_dev["land_use"] == lu).sum())
        n_tst = int((df_test["land_use"] == lu).sum())
        lu_summary[lu] = {
            "total": n_tot,
            "train_dev": n_dev,
            "train_dev_pct": round(n_dev / n_tot * 100, 2),
            "test_holdout": n_tst,
            "test_holdout_pct": round(n_tst / n_tot * 100, 2),
        }

    target_availability = {}
    for t in target_cols:
        n_dev_valid = int(df_dev[t].notna().sum())
        n_tst_valid = int(df_test[t].notna().sum())
        n_tot_valid = n_dev_valid + n_tst_valid
        target_availability[t] = {
            "total_valid": n_tot_valid,
            "train_dev_valid": n_dev_valid,
            "train_dev_missing": int(df_dev[t].isna().sum()),
            "test_holdout_valid": n_tst_valid,
            "test_holdout_missing": int(df_test[t].isna().sum()),
            "train_dev_valid_pct": round(n_dev_valid / n_tot_valid * 100, 2),
            "test_holdout_valid_pct": round(n_tst_valid / n_tot_valid * 100, 2),
        }

    corner_mask_dev = (df_dev["latitude"] == 13.5) & (df_dev["longitude"] == 80.3)
    corner_mask_test = (df_test["latitude"] == 13.5) & (df_test["longitude"] == 80.3)

    manifest = {
        "stage": "Stage 5: Train/Test Data Splitting",
        "source_cleaned_dataset": {
            "path": str(CLEAN_PATH),
            "sha256": clean_sha_before,
            "verified_unmodified": True,
            "total_rows": int(len(df)),
        },
        "raw_dataset_verified_unmodified": True,
        "split_parameters": {
            "method": "sklearn.model_selection.train_test_split",
            "test_size": TEST_SIZE,
            "train_dev_size": round(1.0 - TEST_SIZE, 2),
            "random_state": RANDOM_STATE,
            "shuffle": True,
            "stratify_by": STRATIFY_COL,
        },
        "split_counts": {
            "total_samples": int(len(df)),
            "train_dev_samples": int(len(df_dev)),
            "train_dev_pct": round(len(df_dev) / len(df) * 100, 2),
            "test_holdout_samples": int(len(df_test)),
            "test_holdout_pct": round(len(df_test) / len(df) * 100, 2),
        },
        "integrity_checks": {
            "sample_id_overlap_count": int(len(dev_ids.intersection(test_ids))),
            "union_equals_full_dataset": True,
            "reproducibility_verified": True,
            "preprocessing_fitted": False,
        },
        "primary_feature_columns": feature_cols,
        "target_columns": target_cols,
        "stratification_by_region_cluster": reg_summary,
        "distribution_by_land_use": lu_summary,
        "feature_missingness": {
            "soil_ec_dSm": {
                "train_dev_missing": int(df_dev["soil_ec_dSm"].isna().sum()),
                "test_holdout_missing": int(df_test["soil_ec_dSm"].isna().sum()),
            }
        },
        "target_availability_per_metal": target_availability,
        "spatial_boundary_clamping_note": {
            "corner_13_5_80_3_in_train_dev": sorted(df_dev.loc[corner_mask_dev, "sample_id"].tolist()),
            "corner_13_5_80_3_in_test_holdout": sorted(df_test.loc[corner_mask_test, "sample_id"].tolist()),
            "note": "These 3 Chennai_Ennore rows are distinct physical samples clamped to the NE bounding corner (not repeated assays of one site); within-region Moran's I ~ 0 confirms no local spatial leakage.",
        },
        "inner_cv_protocols_on_train_dev_only": {
            "primary_within_region_cv": {
                "method": "StratifiedKFold",
                "n_splits": 5,
                "shuffle": True,
                "random_state": RANDOM_STATE,
                "stratify_by": STRATIFY_COL,
                "purpose": "Primary model comparison, feature engineering evaluation, hyperparameter tuning, and ensemble selection strictly inside the 313-sample development set.",
            },
            "complementary_spatial_cv": {
                "method": "LeaveOneGroupOut (LORO)",
                "n_splits": 5,
                "group_by": STRATIFY_COL,
                "purpose": "Out-of-region spatial extrapolation diagnostic strictly inside the 313-sample development set (for F_soil_only and spatial generalization assessment).",
            },
        },
        "saved_files": saved_meta,
        "train_dev_sample_ids": sorted(dev_ids),
        "test_holdout_sample_ids": sorted(test_ids),
    }

    manifest_path = SPLIT_DIR / "split_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print("Stage 5 train/test split completed and verified successfully.")
    print(f"Total cleaned samples : {len(df)}")
    print(f"Development / Train   : {len(df_dev)} ({len(df_dev)/len(df)*100:.2f}%)")
    print(f"Final Unseen Test     : {len(df_test)} ({len(df_test)/len(df)*100:.2f}%)")
    print(f"Overlap count         : {len(dev_ids.intersection(test_ids))}")
    print(f"Split manifest saved  : {manifest_path}")


if __name__ == "__main__":
    main()
