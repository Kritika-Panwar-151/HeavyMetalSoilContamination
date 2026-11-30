"""
Stage 3: Data Cleaning — Model-Independent, Leakage-Safe Cleaning Pipeline.

Reads DataSet.csv without modifying it, performs only strictly justified,
model-independent cleaning operations, validates output integrity, and writes:
  - data/processed/cleaned_soil_dataset.csv
  - reports/stage3_cleaning_manifest.json

Explicitly deferred to Stage 6 (post-split, training-fold-only preprocessing):
  - Imputation of soil_ec_dSm (6 missing values)
  - Handling/masking of arsenic_mg_kg target missingness (14 missing values; never impute targets)
  - Feature scaling, categorical encoding, texture collinearity reduction, target log-transforms
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent.parent
RAW_PATH = ROOT / "DataSet.csv"
CLEAN_PATH = ROOT / "data" / "processed" / "cleaned_soil_dataset.csv"
MANIFEST_PATH = ROOT / "reports" / "stage3_cleaning_manifest.json"

CONSTANT_METADATA_COLS = [
    "soil_depth_cm",
    "analytical_method",
    "qc_status",
]

STRING_COLS = ["sample_id", "region_cluster", "land_use"]
INT_COLS = ["sampling_year"]
FLOAT_COLS = [
    "latitude",
    "longitude",
    "soil_ph",
    "soil_ec_dSm",
    "soc_pct",
    "clay_pct",
    "silt_pct",
    "sand_pct",
    "lead_mg_kg",
    "cadmium_mg_kg",
    "chromium_mg_kg",
    "nickel_mg_kg",
    "zinc_mg_kg",
    "copper_mg_kg",
    "arsenic_mg_kg",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    assert RAW_PATH.exists(), f"Raw dataset not found at {RAW_PATH}"
    raw_sha_before = sha256_file(RAW_PATH)

    df_raw = pd.read_csv(RAW_PATH)
    rows_before, cols_before = df_raw.shape

    df = df_raw.copy()

    # 1. Defensive string whitespace normalization (verify whether any values changed)
    ws_changes = {}
    for col in df.select_dtypes(include=["object", "string"]).columns:
        stripped = df[col].astype("string").str.strip()
        n_changed = int((df[col].astype("string") != stripped).sum())
        if n_changed > 0:
            ws_changes[col] = n_changed
        df[col] = stripped

    # 2. Identify & drop exact duplicate rows (keep first occurrence)
    dup_mask = df.duplicated(keep="first")
    dropped_dups = df.loc[dup_mask, ["sample_id", "region_cluster", "sampling_year", "land_use"]].copy()
    dropped_dups["raw_row_index_0based"] = dropped_dups.index
    dropped_dups["raw_csv_line_number"] = dropped_dups.index + 2
    df = df.loc[~dup_mask].reset_index(drop=True)

    # Confirm zero remaining duplicate sample_ids or duplicate feature+target rows
    assert df["sample_id"].nunique() == len(df), "Duplicate sample_id remains after exact deduplication!"
    assert int(df.duplicated().sum()) == 0, "Exact duplicates remain!"

    # 3. Record and drop confirmed zero-variance constant metadata columns
    dropped_constant_metadata = {}
    for col in CONSTANT_METADATA_COLS:
        uniq_vals = df[col].dropna().unique().tolist()
        assert len(uniq_vals) == 1 and df[col].isna().sum() == 0, (
            f"Expected constant non-null column for {col}, got {uniq_vals}"
        )
        dropped_constant_metadata[col] = {
            "sole_value": uniq_vals[0],
            "non_null_count": int(df[col].notna().sum()),
            "reason": "Zero variance across 100% of records; preserved in metadata/report only.",
        }
    df = df.drop(columns=CONSTANT_METADATA_COLS)

    # 4. Enforce explicit deterministic data types
    for col in STRING_COLS:
        df[col] = df[col].astype("string")
    for col in INT_COLS:
        df[col] = df[col].astype("int64")
    for col in FLOAT_COLS:
        df[col] = df[col].astype("float64")

    # 5. Automated post-cleaning validity assertions
    assert df.shape == (448, 19), f"Unexpected cleaned shape: {df.shape}"
    assert int(df["soil_ec_dSm"].isna().sum()) == 6
    assert int(df["arsenic_mg_kg"].isna().sum()) == 14
    other_missing = {
        c: int(df[c].isna().sum())
        for c in df.columns
        if c not in {"soil_ec_dSm", "arsenic_mg_kg"} and df[c].isna().any()
    }
    assert len(other_missing) == 0, f"Unexpected missing values in other columns: {other_missing}"

    # Physical validity checks
    for col in FLOAT_COLS:
        s = df[col].dropna()
        assert (s > 0).all(), f"Non-positive value found in {col}"
    assert df["soil_ph"].between(3.0, 11.0).all(), "soil_ph outside physical soil range"
    tex_sum = df["clay_pct"] + df["silt_pct"] + df["sand_pct"]
    assert ((tex_sum - 100.0).abs() <= 1e-6).all(), "Texture components do not sum to 100%"
    assert df["latitude"].between(8.0, 14.0).all(), "latitude outside Tamil Nadu bounding box"
    assert df["longitude"].between(76.0, 81.0).all(), "longitude outside Tamil Nadu bounding box"

    # 6. Save cleaned dataset separately without touching DataSet.csv
    CLEAN_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(CLEAN_PATH, index=False, lineterminator="\n")

    raw_sha_after = sha256_file(RAW_PATH)
    assert raw_sha_before == raw_sha_after, "CRITICAL: Raw dataset hash changed!"
    clean_sha = sha256_file(CLEAN_PATH)

    # 7. Write structured cleaning manifest
    manifest = {
        "stage": "Stage 3: Data Cleaning",
        "raw_dataset": {
            "path": str(RAW_PATH),
            "sha256": raw_sha_before,
            "verified_unmodified": raw_sha_before == raw_sha_after,
            "rows": rows_before,
            "columns": cols_before,
            "column_names": list(df_raw.columns),
        },
        "cleaned_dataset": {
            "path": str(CLEAN_PATH),
            "sha256": clean_sha,
            "rows": int(df.shape[0]),
            "columns": int(df.shape[1]),
            "column_names": list(df.columns),
            "dtypes": {c: str(df[c].dtype) for c in df.columns},
            "missing_counts": {c: int(df[c].isna().sum()) for c in df.columns},
            "missing_pct": {c: round(float(df[c].isna().mean() * 100), 2) for c in df.columns},
        },
        "operations_performed_model_independent": {
            "whitespace_trimmed_cells": ws_changes,
            "exact_duplicates_removed": {
                "count": int(len(dropped_dups)),
                "records": dropped_dups.to_dict(orient="records"),
            },
            "zero_variance_columns_removed": dropped_constant_metadata,
            "outliers_removed_count": 0,
            "missing_values_imputed_count": 0,
            "unit_conversions_applied": 0,
        },
        "non_feature_and_leakage_flags": {
            "identifier_column_retained_for_traceability": "sample_id (strictly ordered by region_cluster; MUST be excluded from model inputs)",
            "cross_target_leakage_warning": "Never use other heavy metal columns as predictors for a target heavy metal unless explicitly designed as a cross-metal proxy experiment.",
            "spatial_columns_requiring_stage4_decision": ["region_cluster", "latitude", "longitude"],
            "temporal_column_requiring_stage4_decision": ["sampling_year"],
            "compositional_collinearity_group": ["clay_pct", "silt_pct", "sand_pct"],
        },
        "flagged_unverifiable_artifacts_preserved_unmodified": {
            "longitude_clamped_at_80_3": int((df["longitude"] == 80.3).sum()),
            "latitude_clamped_at_13_5": int((df["latitude"] == 13.5).sum()),
            "distinct_samples_at_corner_13_5_80_3": int(((df["latitude"] == 13.5) & (df["longitude"] == 80.3)).sum()),
            "soc_pct_at_lower_bound_0_15": int((df["soc_pct"] == 0.15).sum()),
            "silt_pct_below_5_0": int((df["silt_pct"] < 5.0).sum()),
            "soil_ph_at_4_8_or_9_2": int(df["soil_ph"].isin([4.8, 9.2]).sum()),
        },
        "deferred_to_stage6_training_only_preprocessing": [
            "Leakage-safe imputation of soil_ec_dSm (6 missing values, 1.34%) using training-fold-only imputer (recommended: median or iterative imputer inside Pipeline).",
            "Do NOT impute arsenic_mg_kg target missing values (14 missing, 3.12%); drop/mask missing-target rows specifically for Arsenic training/evaluation.",
            "Feature scaling (e.g., StandardScaler / RobustScaler) fitted strictly on training folds for scale-sensitive models.",
            "Categorical encoding (OneHotEncoder) fitted strictly on training folds.",
            "Handling exact texture collinearity (clay+silt+sand=100%) for linear models.",
            "Optional target log1p transformation (TransformedTargetRegressor) evaluated inside CV.",
        ],
    }

    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(MANIFEST_PATH, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print("Stage 3 data cleaning completed successfully.")
    print(f"Raw dataset   : {rows_before} rows x {cols_before} cols (SHA-256 verified unchanged)")
    print(f"Cleaned output: {df.shape[0]} rows x {df.shape[1]} cols -> {CLEAN_PATH}")
    print(f"Manifest saved: {MANIFEST_PATH}")


if __name__ == "__main__":
    main()
