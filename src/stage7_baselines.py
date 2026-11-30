"""
Stage 7: Baseline Model Experiments (Strictly on 70% Development Data).

Establishes rigorous regression baselines across all 7 heavy metal targets using
5-fold StratifiedKFold CV (stratified by region_cluster, random_state=42) on
data/splits/train_dev.csv ONLY (the 30% test_holdout is NEVER accessed).

Models evaluated (no advanced models, no extensive tuning):
  1. DummyRegressor (mean)
  2. DummyRegressor (median)
  3. LinearRegression (raw target, linear_ols preprocessor)
  4. LinearRegression (log1p target, linear_ols preprocessor)
  5. DecisionTreeRegressor (default unpruned, tree preprocessor)
  6. DecisionTreeRegressor (shallow max_depth=4, min_samples_leaf=5, tree preprocessor)

Also runs diagnostic baseline checks on feature-set ablations (F_full vs
F_soil_region vs F_soil_only) and 5-fold Leave-One-Region-Out (LORO) spatial CV
strictly inside train_dev.
"""

from __future__ import annotations

import json
from pathlib import Path
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor

from src.evaluation import evaluate_cv_pipeline
from src.stage5_split_data import load_master_split, load_task_config
from src.stage6_preprocessing import get_dev_cv_splits, make_model_pipeline


ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "experiments" / "stage7_baselines"

RANDOM_STATE = 42
N_SPLITS = 5


def get_baseline_specs() -> list[dict]:
    return [
        {
            "model_name": "Dummy_Mean",
            "estimator_cls": "DummyRegressor(strategy='mean')",
            "model_family": "tree",
            "log_target": False,
            "builder": lambda: DummyRegressor(strategy="mean"),
        },
        {
            "model_name": "Dummy_Median",
            "estimator_cls": "DummyRegressor(strategy='median')",
            "model_family": "tree",
            "log_target": False,
            "builder": lambda: DummyRegressor(strategy="median"),
        },
        {
            "model_name": "LinearRegression_Raw",
            "estimator_cls": "LinearRegression()",
            "model_family": "linear_ols",
            "log_target": False,
            "builder": lambda: LinearRegression(),
        },
        {
            "model_name": "LinearRegression_Log1p",
            "estimator_cls": "TransformedTargetRegressor(LinearRegression(), log1p/expm1)",
            "model_family": "linear_ols",
            "log_target": True,
            "builder": lambda: LinearRegression(),
        },
        {
            "model_name": "DecisionTree_Default",
            "estimator_cls": f"DecisionTreeRegressor(random_state={RANDOM_STATE})",
            "model_family": "tree",
            "log_target": False,
            "builder": lambda: DecisionTreeRegressor(random_state=RANDOM_STATE),
        },
        {
            "model_name": "DecisionTree_Shallow_d4",
            "estimator_cls": f"DecisionTreeRegressor(max_depth=4, min_samples_leaf=5, random_state={RANDOM_STATE})",
            "model_family": "tree",
            "log_target": False,
            "builder": lambda: DecisionTreeRegressor(max_depth=4, min_samples_leaf=5, random_state=RANDOM_STATE),
        },
    ]


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cfg = load_task_config()
    targets = [t["column"] for t in cfg["target_variables"]]
    symbols = {t["column"]: t["symbol"] for t in cfg["target_variables"]}
    specs = get_baseline_specs()

    # 1. Primary 5-fold StratifiedKFold baseline benchmark on F_full_primary (train_dev ONLY)
    primary_rows = []
    for target in targets:
        d = load_master_split("F_full_primary", target=target, include_test=False)
        X_dev, y_dev, meta_dev = d["X_dev"], d["y_dev"], d["meta_dev"]
        folds = get_dev_cv_splits(meta_dev, strategy="stratified_kfold", n_splits=N_SPLITS, random_state=RANDOM_STATE)

        for spec in specs:
            pipe = make_model_pipeline(
                estimator=spec["builder"](),
                model_family=spec["model_family"],
                feature_set="F_full_primary",
                log_target=spec["log_target"],
            )
            res = evaluate_cv_pipeline(pipe, X_dev, y_dev, folds)
            row = {
                "target": target,
                "symbol": symbols[target],
                "feature_set": "F_full_primary",
                "cv_strategy": "StratifiedKFold_5",
                "model_name": spec["model_name"],
                "model_family": spec["model_family"],
                "log_target": spec["log_target"],
                **res["summary"],
            }
            primary_rows.append(row)

    primary_df = pd.DataFrame(primary_rows)
    primary_df.to_csv(OUT_DIR / "baseline_cv_results.csv", index=False)

    # 2. Diagnostic feature-set ablation (LinearRegression_Raw, LinearRegression_Log1p, DecisionTree_Shallow_d4)
    ablation_models = {"Dummy_Mean", "LinearRegression_Raw", "LinearRegression_Log1p", "DecisionTree_Shallow_d4"}
    ablation_rows = []
    for fs_name in ["F_full_primary", "F_soil_region_ablation", "F_soil_only_ablation"]:
        for target in targets:
            d = load_master_split(fs_name, target=target, include_test=False)
            X_dev, y_dev, meta_dev = d["X_dev"], d["y_dev"], d["meta_dev"]
            folds = get_dev_cv_splits(meta_dev, strategy="stratified_kfold", n_splits=N_SPLITS, random_state=RANDOM_STATE)

            for spec in specs:
                if spec["model_name"] not in ablation_models:
                    continue
                pipe = make_model_pipeline(
                    estimator=spec["builder"](),
                    model_family=spec["model_family"],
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

    ablation_df = pd.DataFrame(ablation_rows)
    ablation_df.to_csv(OUT_DIR / "baseline_feature_ablation.csv", index=False)

    # 3. Diagnostic out-of-region spatial CV (5-fold LORO on train_dev, F_soil_only_ablation)
    loro_rows = []
    for target in targets:
        d = load_master_split("F_soil_only_ablation", target=target, include_test=False)
        X_dev, y_dev, meta_dev = d["X_dev"], d["y_dev"], d["meta_dev"]
        loro_folds = get_dev_cv_splits(meta_dev, strategy="loro")

        for spec in specs:
            if spec["model_name"] not in ablation_models:
                continue
            pipe = make_model_pipeline(
                estimator=spec["builder"](),
                model_family=spec["model_family"],
                feature_set="F_soil_only_ablation",
                log_target=spec["log_target"],
            )
            res = evaluate_cv_pipeline(pipe, X_dev, y_dev, loro_folds)
            loro_rows.append({
                "target": target,
                "symbol": symbols[target],
                "feature_set": "F_soil_only_ablation",
                "cv_strategy": "LORO_5",
                "model_name": spec["model_name"],
                **res["summary"],
            })

    loro_df = pd.DataFrame(loro_rows)
    loro_df.to_csv(OUT_DIR / "baseline_loro_spatial_cv.csv", index=False)

    # 4. Save experiment configuration & metadata
    exp_config = {
        "stage": "Stage 7: Baseline Model Experiments",
        "data_used": "data/splits/train_dev.csv ONLY (include_test=False)",
        "test_holdout_touched": False,
        "random_state": RANDOM_STATE,
        "primary_cv": {"method": "StratifiedKFold", "n_splits": N_SPLITS, "stratify_by": "region_cluster"},
        "diagnostic_spatial_cv": {"method": "LeaveOneGroupOut", "n_splits": 5, "group_by": "region_cluster"},
        "models": [
            {
                "model_name": s["model_name"],
                "estimator": s["estimator_cls"],
                "model_family_preprocessor": s["model_family"],
                "log_target": s["log_target"],
            }
            for s in specs
        ],
        "targets": targets,
        "output_files": [
            "experiments/stage7_baselines/baseline_cv_results.csv",
            "experiments/stage7_baselines/baseline_feature_ablation.csv",
            "experiments/stage7_baselines/baseline_loro_spatial_cv.csv",
        ],
    }
    with open(OUT_DIR / "experiment_config.json", "w", encoding="utf-8") as f:
        json.dump(exp_config, f, indent=2)

    print("Stage 7 baseline experiments completed strictly on train_dev.")
    print("\n=== PRIMARY 5-FOLD STRATIFIED CV SUMMARY (F_full_primary) ===")
    piv_r2 = primary_df.pivot(index="model_name", columns="symbol", values="cv_r2_mean")
    piv_rmse = primary_df.pivot(index="model_name", columns="symbol", values="cv_rmse_mean")
    piv_mae = primary_df.pivot(index="model_name", columns="symbol", values="cv_mae_mean")
    cols_ord = ["Pb", "Cd", "Cr", "Ni", "Zn", "Cu", "As"]
    print("\nMean CV R2:")
    print(piv_r2[cols_ord].round(3).to_string())
    print("\nMean CV RMSE (mg/kg):")
    print(piv_rmse[cols_ord].round(2).to_string())
    print("\nMean CV MAE (mg/kg):")
    print(piv_mae[cols_ord].round(2).to_string())


if __name__ == "__main__":
    main()
