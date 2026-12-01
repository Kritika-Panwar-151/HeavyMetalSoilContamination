"""
Module 7: Validated Final Prediction & Live Exact SHAP Explanation Service.

Uses the frozen Stage 14 primary ensembles (`models/final_models/primary_ensemble_{sym}.joblib`)
to predict all 7 heavy metal concentrations (mg/kg) for user-entered soil parameters
and computes exact 2^7=128 interventional Shapley explanations against the `train_dev`
background distribution.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd

from src.dashboard.data_loader import (
    METAL_ORDER,
    REGION_ORDER,
    S14_CV_TEST_CSV,
    TARGET_COLUMNS,
    load_dev_df,
    load_frozen_models,
)
from src.stage5_split_data import load_task_config
from src.stage15_explainability import (
    EFFECTIVE_FEATURES,
    FEATURE_LABELS,
    compute_exact_interventional_shap,
)


REGION_CENTROIDS = {
    "Cauvery_Delta": (10.78, 79.13),
    "Chennai_Ennore": (13.15, 80.26),
    "Coimbatore_Tiruppur": (11.05, 77.10),
    "Ranipet_Vellore": (12.93, 79.33),
    "Salem_Dharmapuri": (11.80, 78.15),
}

LAND_USE_OPTIONS = [
    "Agricultural",
    "Industrial-Adjacent",
    "Urban/Peri-Urban",
    "Vegetation/Fallow",
]

FIELD_BOUNDS = {
    "soil_ph": {"min": 3.5, "max": 10.5, "dev_min": 4.8, "dev_max": 9.2, "unit": "pH units", "label": "Soil pH"},
    "soil_ec_dSm": {"min": 0.0, "max": 10.0, "dev_min": 0.105, "dev_max": 4.5, "unit": "dS/m", "label": "Soil EC"},
    "soc_pct": {"min": 0.0, "max": 10.0, "dev_min": 0.15, "dev_max": 2.8, "unit": "%", "label": "Soil Organic Carbon (SOC)"},
    "clay_pct": {"min": 0.0, "max": 100.0, "dev_min": 5.0, "dev_max": 54.93, "unit": "%", "label": "Clay"},
    "silt_pct": {"min": 0.0, "max": 100.0, "dev_min": 3.94, "dev_max": 58.93, "unit": "%", "label": "Silt"},
    "sand_pct": {"min": 0.0, "max": 100.0, "dev_min": 19.84, "dev_max": 79.2, "unit": "%", "label": "Sand"},
}


def get_prediction_schema_and_presets() -> dict[str, Any]:
    """Return input bounds, regional options, and sample presets for the Prediction tab."""
    dev_df = load_dev_df()
    presets = []
    for reg in REGION_ORDER:
        sub = dev_df[dev_df["region_cluster"] == reg]
        presets.append({
            "label": f"{reg} (Dev Median Soil Profile)",
            "source": "train_dev_regional_median",
            "values": {
                "region_cluster": reg,
                "land_use": "Agricultural",
                "soil_ph": round(float(sub["soil_ph"].median()), 2),
                "soil_ec_dSm": round(float(sub["soil_ec_dSm"].median()), 3),
                "soc_pct": round(float(sub["soc_pct"].median()), 3),
                "clay_pct": round(float(sub["clay_pct"].median()), 2),
                "silt_pct": round(float(sub["silt_pct"].median()), 2),
                "sand_pct": round(float(100.0 - round(float(sub["clay_pct"].median()), 2) - round(float(sub["silt_pct"].median()), 2)), 2),
            },
        })
    return {
        "regions": REGION_ORDER,
        "land_uses": LAND_USE_OPTIONS,
        "bounds": FIELD_BOUNDS,
        "presets": presets,
        "applicability_domain_note": (
            "Predictions are valid only within the 5 studied Tamil Nadu clusters "
            "(FE1b uses 6 intrinsic soil properties + region_cluster; coordinates and land_use are accepted by schema and pruned)."
        ),
    }


def validate_soil_input(payload: dict[str, Any]) -> tuple[pd.DataFrame, list[str]]:
    """Validate user-submitted soil features, enforcing physical bounds and texture closure."""
    if not isinstance(payload, dict):
        raise ValueError("Prediction input must be a JSON object.")

    region = str(payload.get("region_cluster", "")).strip()
    if region not in REGION_ORDER:
        raise ValueError(
            f"region_cluster '{region}' is outside the studied applicability domain. "
            f"Choose one of: {REGION_ORDER}"
        )

    land_use = str(payload.get("land_use", "Agricultural")).strip()
    if land_use not in LAND_USE_OPTIONS:
        land_use = "Agricultural"

    parsed: dict[str, float] = {}
    warnings: list[str] = []
    for fname, b in FIELD_BOUNDS.items():
        if fname not in payload or payload[fname] is None or str(payload[fname]).strip() == "":
            raise ValueError(f"Missing required field: {fname}")
        try:
            val = float(payload[fname])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Field '{fname}' must be numeric.") from exc
        if not np.isfinite(val):
            raise ValueError(f"Field '{fname}' must be a finite number.")
        if val < b["min"] or val > b["max"]:
            raise ValueError(
                f"{b['label']} ({val}) is outside valid physical bounds [{b['min']}, {b['max']}] {b['unit']}."
            )
        if val < b["dev_min"] or val > b["dev_max"]:
            warnings.append(
                f"{b['label']} ({val:.3g} {b['unit']}) is outside the observed development range "
                f"[{b['dev_min']}, {b['dev_max']}]; prediction extrapolates beyond training support."
            )
        parsed[fname] = val

    # Check compositional texture closure: clay + silt + sand = 100%
    tex_sum = parsed["clay_pct"] + parsed["silt_pct"] + parsed["sand_pct"]
    auto_norm = bool(payload.get("auto_normalize_texture", False))
    if abs(tex_sum - 100.0) > 0.5:
        if auto_norm and tex_sum > 0:
            scale = 100.0 / tex_sum
            parsed["clay_pct"] = round(parsed["clay_pct"] * scale, 4)
            parsed["silt_pct"] = round(parsed["silt_pct"] * scale, 4)
            parsed["sand_pct"] = round(100.0 - parsed["clay_pct"] - parsed["silt_pct"], 4)
            warnings.append(
                f"Soil texture inputs summed to {tex_sum:.2f}% and were proportionally normalized to 100.00%."
            )
        else:
            raise ValueError(
                f"Compositional texture constraint violated: clay_pct + silt_pct + sand_pct = {tex_sum:.2f}% "
                "(must equal 100.0% ± 0.5%, or enable auto-normalization)."
            )

    clat, clon = REGION_CENTROIDS[region]
    lat = float(payload.get("latitude", clat)) if payload.get("latitude") is not None else clat
    lon = float(payload.get("longitude", clon)) if payload.get("longitude") is not None else clon

    cfg = load_task_config()
    fs = cfg["feature_sets"]["F_full_primary"]
    cols = fs["numerical"] + fs["categorical"]
    row = {
        "soil_ph": parsed["soil_ph"],
        "soil_ec_dSm": parsed["soil_ec_dSm"],
        "soc_pct": parsed["soc_pct"],
        "clay_pct": parsed["clay_pct"],
        "silt_pct": parsed["silt_pct"],
        "sand_pct": parsed["sand_pct"],
        "latitude": lat,
        "longitude": lon,
        "land_use": land_use,
        "region_cluster": region,
    }
    X_in = pd.DataFrame([row])[cols]
    return X_in, warnings


def predict_and_explain(payload: dict[str, Any]) -> dict[str, Any]:
    """Validate soil inputs, run all 7 frozen Stage 14 ensembles, and compute live exact SHAP."""
    X_in, warnings = validate_soil_input(payload)
    models = load_frozen_models()
    dev_df = load_dev_df()
    cv_test_df = pd.read_csv(S14_CV_TEST_CSV).set_index("symbol")

    cfg = load_task_config()
    fs = cfg["feature_sets"]["F_full_primary"]
    feat_cols = fs["numerical"] + fs["categorical"]

    results = []
    for target_col, sym, metal_name in TARGET_COLUMNS:
        est = models[sym]
        # Background for exact interventional SHAP is the valid train_dev split for that metal
        dev_mask = dev_df[target_col].notna()
        X_bg = dev_df.loc[dev_mask, feat_cols].reset_index(drop=True)

        shap_out = compute_exact_interventional_shap(est, X_bg, X_in)
        row_meta = cv_test_df.loc[sym]

        contribs = []
        for j, feat in enumerate(EFFECTIVE_FEATURES):
            raw_v = X_in.iloc[0][feat]
            contribs.append({
                "feature": feat,
                "label": FEATURE_LABELS[feat],
                "value": str(raw_v) if feat == "region_cluster" else round(float(raw_v), 4),
                "phi_primary_mg_kg": round(float(shap_out["phi_primary"][0, j]), 4),
                "phi_extratrees_mg_kg": round(float(shap_out["phi_et"][0, j]), 4),
                "phi_huber_log1p_mg_kg": round(float(shap_out["phi_hb"][0, j]), 4),
            })

        pred_primary = float(shap_out["pred_primary"][0])
        pred_et = float(shap_out["pred_et"][0])
        pred_hb = float(shap_out["pred_hb"][0])

        results.append({
            "symbol": sym,
            "name": metal_name,
            "target": target_col,
            "unit": "mg/kg",
            "is_model_prediction": True,
            "is_laboratory_measurement": False,
            "predictability_flag": "NON_PREDICTABLE_NEAR_BASELINE" if sym == "As" else "PREDICTIVE",
            "predicted_primary_mg_kg": round(pred_primary, 3),
            "predicted_extratrees_mg_kg": round(pred_et, 3),
            "predicted_huber_log1p_mg_kg": round(pred_hb, 3),
            "base_value_mg_kg": round(float(shap_out["base_primary"]), 3),
            "shap_efficiency_error": float(shap_out["max_efficiency_error"]),
            "test_reference_metrics": {
                "test_r2": float(row_meta["test_r2"]),
                "test_rmse": float(row_meta["test_rmse"]),
                "test_mae": float(row_meta["test_mae"]),
                "test_spearman_rho": float(row_meta["test_spearman_rho"]),
            },
            "contributions": contribs,
        })

    return {
        "measurement_status": "MODEL_PREDICTION_ONLY_NOT_LAB_MEASUREMENT",
        "disclaimer": (
            "These values are statistical predictions generated by the frozen Stage 14 "
            "Primary Ensemble (Primary_Ens_TreeLinearPair_FE1b), NOT actual laboratory ICP-MS/AAS measurements. "
            "Predictions reflect regional baselines and bulk soil associations within the 5 Tamil Nadu clusters; "
            "localized point-source hotspots may exceed predictions, and Arsenic (As) is near baseline (Test R² = 0.0168)."
        ),
        "validated_input": {
            "region_cluster": str(X_in.iloc[0]["region_cluster"]),
            "land_use": str(X_in.iloc[0]["land_use"]),
            "soil_ph": round(float(X_in.iloc[0]["soil_ph"]), 4),
            "soil_ec_dSm": round(float(X_in.iloc[0]["soil_ec_dSm"]), 4),
            "soc_pct": round(float(X_in.iloc[0]["soc_pct"]), 4),
            "clay_pct": round(float(X_in.iloc[0]["clay_pct"]), 4),
            "silt_pct": round(float(X_in.iloc[0]["silt_pct"]), 4),
            "sand_pct": round(float(X_in.iloc[0]["sand_pct"]), 4),
        },
        "warnings": warnings,
        "predictions": results,
    }
