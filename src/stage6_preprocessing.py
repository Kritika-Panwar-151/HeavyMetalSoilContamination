"""
Stage 6: Leakage-Safe Preprocessing Infrastructure.

Provides reusable scikit-learn ColumnTransformer / Pipeline builders tailored to
each ML model family and feature-set tier defined in configs/task_definition.json.

Core leakage-prevention guarantees:
  1. Target/ID exclusion guardrail rejects any heavy metal target, sample_id, or
     sampling_year accidentally passed inside X.
  2. Preprocessors are unfitted estimators meant to be wrapped inside scikit-learn
     Pipelines so every CV fold fits imputers, scalers, and encoders strictly on
     its own training fold.
  3. Final test data is transformed strictly with parameters fitted on train_dev.
  4. Never modifies DataSet.csv, cleaned_soil_dataset.csv, or data/splits/*.csv.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.model_selection import LeaveOneGroupOut, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, RobustScaler, StandardScaler

from src.stage5_split_data import load_master_split, load_task_config


ROOT = Path(__file__).resolve().parent.parent
RAW_PATH = ROOT / "DataSet.csv"
CLEAN_PATH = ROOT / "data" / "processed" / "cleaned_soil_dataset.csv"
SPLIT_DIR = ROOT / "data" / "splits"
VERIFICATION_OUT = ROOT / "reports" / "stage6_preprocessing_verification.json"

ModelFamily = Literal["tree", "linear_ols", "linear_regularized", "distance_kernel_nn"]

FORBIDDEN_INPUT_COLS = frozenset({
    "sample_id",
    "sampling_year",
    "soil_depth_cm",
    "analytical_method",
    "qc_status",
    "lead_mg_kg",
    "cadmium_mg_kg",
    "chromium_mg_kg",
    "nickel_mg_kg",
    "zinc_mg_kg",
    "copper_mg_kg",
    "arsenic_mg_kg",
})

# Strictly positive, right-skewed soil features justified by Stage 2 EDA
# (soil_ec_dSm skew=+2.75, soc_pct skew=+1.32)
JUSTIFIED_LOG_FEATURES = ("soil_ec_dSm", "soc_pct")
REDUNDANT_TEXTURE_COL = "sand_pct"  # clay_pct + silt_pct + sand_pct == 100.000%


class FeatureGuardrail(BaseEstimator, TransformerMixin):
    """Validates that no target, identifier, or forbidden column enters X."""

    def __init__(self, expected_columns: list[str] | None = None):
        self.expected_columns = expected_columns

    def fit(self, X: pd.DataFrame, y=None):
        self._validate(X)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        self._validate(X)
        return X

    def _validate(self, X: pd.DataFrame) -> None:
        if not isinstance(X, pd.DataFrame):
            raise TypeError("FeatureGuardrail expects a pandas DataFrame with named columns.")
        cols = set(X.columns)
        leaked = cols.intersection(FORBIDDEN_INPUT_COLS)
        if leaked:
            raise ValueError(
                f"DATA LEAKAGE GUARDRAIL TRIGGERED: Forbidden column(s) found in X: {sorted(leaked)}"
            )
        if self.expected_columns is not None:
            missing = set(self.expected_columns) - cols
            if missing:
                raise ValueError(f"Expected feature column(s) missing from X: {sorted(missing)}")


def get_feature_columns(feature_set: str = "F_full_primary") -> tuple[list[str], list[str]]:
    """Return (numerical_cols, categorical_cols) from configs/task_definition.json."""
    cfg = load_task_config()
    if feature_set not in cfg["feature_sets"]:
        raise ValueError(f"Unknown feature_set '{feature_set}'. Valid: {list(cfg['feature_sets'].keys())}")
    fs = cfg["feature_sets"][feature_set]
    return list(fs["numerical"]), list(fs["categorical"])


def build_preprocessor(
    model_family: ModelFamily,
    feature_set: str = "F_full_primary",
    log_skewed_features: bool | None = None,
    drop_redundant_texture: bool | None = None,
    num_imputer: Literal["median", "knn"] = "median",
    scaler: Literal["standard", "robust", "none"] | None = None,
) -> Pipeline:
    """
    Build an unfitted, leakage-safe preprocessing Pipeline tailored to model_family.

    Defaults by model_family:
      - 'tree': median imputation, no scaling, no log transform, keep all 3 texture
                columns, OHE(drop=None, handle_unknown='ignore').
      - 'linear_ols': median imputation, optional log1p on [soil_ec_dSm, soc_pct]
                (default True), drop sand_pct (default True) to avoid exact rank
                deficiency, StandardScaler, OHE(drop='first').
      - 'linear_regularized': median imputation, optional log1p on [soil_ec_dSm, soc_pct]
                (default True), keep all 3 texture cols (default False), StandardScaler,
                OHE(drop=None) for symmetric regularization across categories.
      - 'distance_kernel_nn': median imputation, optional log1p on [soil_ec_dSm, soc_pct]
                (default True), keep all 3 texture cols (default False), RobustScaler,
                OHE(drop=None).
    """
    num_cols, cat_cols = get_feature_columns(feature_set)
    expected_cols = num_cols + cat_cols

    # Resolve family-appropriate defaults
    if model_family == "tree":
        log_flag = False if log_skewed_features is None else log_skewed_features
        drop_tex = False if drop_redundant_texture is None else drop_redundant_texture
        scaler_choice = "none" if scaler is None else scaler
        ohe_drop = None
    elif model_family == "linear_ols":
        log_flag = True if log_skewed_features is None else log_skewed_features
        drop_tex = True if drop_redundant_texture is None else drop_redundant_texture
        scaler_choice = "standard" if scaler is None else scaler
        ohe_drop = "first"
    elif model_family == "linear_regularized":
        log_flag = True if log_skewed_features is None else log_skewed_features
        drop_tex = False if drop_redundant_texture is None else drop_redundant_texture
        scaler_choice = "standard" if scaler is None else scaler
        ohe_drop = None
    elif model_family == "distance_kernel_nn":
        log_flag = True if log_skewed_features is None else log_skewed_features
        drop_tex = False if drop_redundant_texture is None else drop_redundant_texture
        scaler_choice = "robust" if scaler is None else scaler
        ohe_drop = None
    else:
        raise ValueError(
            f"Unknown model_family '{model_family}'. "
            "Choose from: 'tree', 'linear_ols', 'linear_regularized', 'distance_kernel_nn'."
        )

    active_num_cols = [c for c in num_cols if not (drop_tex and c == REDUNDANT_TEXTURE_COL)]
    skewed_cols = [c for c in active_num_cols if log_flag and c in JUSTIFIED_LOG_FEATURES]
    regular_num_cols = [c for c in active_num_cols if c not in skewed_cols]

    def _make_imputer():
        if num_imputer == "median":
            return SimpleImputer(strategy="median")
        if num_imputer == "knn":
            return KNNImputer(n_neighbors=5, weights="distance")
        raise ValueError(f"Unsupported num_imputer: {num_imputer}")

    def _make_scaler():
        if scaler_choice == "standard":
            return StandardScaler()
        if scaler_choice == "robust":
            return RobustScaler()
        if scaler_choice == "none":
            return None
        raise ValueError(f"Unsupported scaler: {scaler_choice}")

    transformers = []

    if regular_num_cols:
        steps = [("imputer", _make_imputer())]
        sc = _make_scaler()
        if sc is not None:
            steps.append(("scaler", sc))
        transformers.append(("num_regular", Pipeline(steps), regular_num_cols))

    if skewed_cols:
        steps = [
            ("imputer", _make_imputer()),
            ("log1p", FunctionTransformer(np.log1p, inverse_func=np.expm1, feature_names_out="one-to-one")),
        ]
        sc = _make_scaler()
        if sc is not None:
            steps.append(("scaler", sc))
        transformers.append(("num_skewed_log1p", Pipeline(steps), skewed_cols))

    if cat_cols:
        # Handle unknown categories gracefully (essential for LORO spatial CV and production inference)
        ohe_kwargs = {"handle_unknown": "ignore", "sparse_output": False}
        if ohe_drop is not None:
            ohe_kwargs["drop"] = ohe_drop
        cat_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(**ohe_kwargs)),
        ])
        transformers.append(("cat", cat_pipe, cat_cols))

    col_transformer = ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        verbose_feature_names_out=True,
    )

    return Pipeline([
        ("guardrail", FeatureGuardrail(expected_columns=expected_cols)),
        ("transform", col_transformer),
    ])


def make_model_pipeline(
    estimator,
    model_family: ModelFamily,
    feature_set: str = "F_full_primary",
    log_target: bool = False,
    **preprocessor_kwargs,
):
    """
    Helper for Stages 7–14: combines an unfitted leakage-safe preprocessor with an
    estimator (and optional log1p target transformation via TransformedTargetRegressor).
    Not invoked to train models in Stage 6.
    """
    pipe = Pipeline([
        ("preprocess", build_preprocessor(model_family=model_family, feature_set=feature_set, **preprocessor_kwargs)),
        ("model", estimator),
    ])
    if log_target:
        return TransformedTargetRegressor(
            regressor=pipe,
            func=np.log1p,
            inverse_func=np.expm1,
            check_inverse=True,
        )
    return pipe


def get_dev_cv_splits(
    meta_dev: pd.DataFrame,
    strategy: Literal["stratified_kfold", "loro"] = "stratified_kfold",
    n_splits: int = 5,
    random_state: int = 42,
):
    """Return deterministic CV fold indices strictly within the 70% development set."""
    groups = meta_dev["region_cluster"].to_numpy()
    if strategy == "stratified_kfold":
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
        return list(skf.split(meta_dev, groups))
    if strategy == "loro":
        logo = LeaveOneGroupOut()
        return list(logo.split(meta_dev, groups=groups))
    raise ValueError(f"Unknown CV strategy: {strategy}")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def run_verification() -> None:
    """
    Stage 6 Leakage-Safety & Integrity Verification Suite (ZERO model training).
    """
    # Capture upstream hashes before verification
    hashes_before = {
        "DataSet.csv": sha256_file(RAW_PATH),
        "cleaned_soil_dataset.csv": sha256_file(CLEAN_PATH),
        "train_dev.csv": sha256_file(SPLIT_DIR / "train_dev.csv"),
        "test_holdout.csv": sha256_file(SPLIT_DIR / "test_holdout.csv"),
    }

    data = load_master_split("F_full_primary", include_test=True)
    X_dev, X_test, meta_dev = data["X_dev"], data["X_test"], data["meta_dev"]

    # 1. Verify target & ID leakage guardrail raises ValueError
    guardrail_checks = {}
    for bad_col in ["lead_mg_kg", "arsenic_mg_kg", "sample_id", "sampling_year"]:
        X_bad = X_dev.copy()
        X_bad[bad_col] = 0.0
        prep = build_preprocessor("tree", "F_full_primary")
        try:
            prep.fit(X_bad)
            raise AssertionError(f"Guardrail failed to reject forbidden column: {bad_col}")
        except ValueError as exc:
            guardrail_checks[bad_col] = f"Blocked as expected: {exc}"

    # 2. Verify all 4 model-family preprocessors fit strictly on X_dev and transform X_test cleanly
    dev_ec_median = float(X_dev["soil_ec_dSm"].median())
    test_ec_median = float(X_test["soil_ec_dSm"].median())
    full_ec_median = float(pd.concat([X_dev["soil_ec_dSm"], X_test["soil_ec_dSm"]]).median())

    family_results = {}
    for fam in ["tree", "linear_ols", "linear_regularized", "distance_kernel_nn"]:
        prep = build_preprocessor(fam, "F_full_primary")
        Xt_dev = prep.fit_transform(X_dev)
        Xt_test = prep.transform(X_test)  # Transform only, NEVER fit on test!
        ct = prep.named_steps["transform"]
        feat_names = list(ct.get_feature_names_out())

        assert not np.isnan(Xt_dev).any(), f"NaN in transformed X_dev for {fam}"
        assert not np.isnan(Xt_test).any(), f"NaN in transformed X_test for {fam}"
        assert np.isfinite(Xt_dev).all() and np.isfinite(Xt_test).all()
        assert Xt_dev.shape[1] == Xt_test.shape[1] == len(feat_names)

        # Verify learned median for soil_ec_dSm equals X_dev median exactly (never full/test median)
        if "num_skewed_log1p" in ct.named_transformers_:
            skew_imp = ct.named_transformers_["num_skewed_log1p"].named_steps["imputer"]
            learned_ec_med = float(skew_imp.statistics_[0])
        else:
            reg_imp = ct.named_transformers_["num_regular"].named_steps["imputer"]
            num_cols, _ = get_feature_columns("F_full_primary")
            ec_idx = num_cols.index("soil_ec_dSm")
            learned_ec_med = float(reg_imp.statistics_[ec_idx])

        assert np.isclose(learned_ec_med, dev_ec_median, atol=1e-12), (
            f"Learned EC median {learned_ec_med} != X_dev median {dev_ec_median}"
        )

        # Check linear_ols design matrix has full column rank (no exact collinearity)
        rank_info = None
        if fam == "linear_ols":
            rank = int(np.linalg.matrix_rank(Xt_dev))
            rank_info = {"matrix_rank": rank, "n_columns": int(Xt_dev.shape[1]), "full_rank": rank == Xt_dev.shape[1]}
            assert rank == Xt_dev.shape[1], f"linear_ols matrix is rank-deficient: {rank} < {Xt_dev.shape[1]}"

        family_results[fam] = {
            "X_dev_transformed_shape": list(Xt_dev.shape),
            "X_test_transformed_shape": list(Xt_test.shape),
            "n_output_features": len(feat_names),
            "output_feature_names": feat_names,
            "learned_soil_ec_median_dev_only": round(learned_ec_med, 6),
            "matches_dev_median_exactly": True,
            "dev_nans": int(np.isnan(Xt_dev).sum()),
            "test_nans": int(np.isnan(Xt_test).sum()),
            "rank_check": rank_info,
        }

    # 3. Verify independent per-fold fitting in 5-fold StratifiedKFold CV (on train_dev ONLY)
    skf_folds = get_dev_cv_splits(meta_dev, strategy="stratified_kfold", n_splits=5, random_state=42)
    fold_diagnostics = []
    for fold_idx, (tr_idx, va_idx) in enumerate(skf_folds, start=1):
        X_tr, X_va = X_dev.iloc[tr_idx], X_dev.iloc[va_idx]
        prep_fold = build_preprocessor("linear_regularized", "F_full_primary")
        Xt_tr = prep_fold.fit_transform(X_tr)
        Xt_va = prep_fold.transform(X_va)

        ct_fold = prep_fold.named_steps["transform"]
        skew_imp = ct_fold.named_transformers_["num_skewed_log1p"].named_steps["imputer"]
        fold_ec_med = float(skew_imp.statistics_[0])
        expected_tr_med = float(X_tr["soil_ec_dSm"].median())
        assert np.isclose(fold_ec_med, expected_tr_med, atol=1e-12)
        assert not np.isnan(Xt_tr).any() and not np.isnan(Xt_va).any()

        fold_diagnostics.append({
            "fold": fold_idx,
            "train_rows": int(len(tr_idx)),
            "val_rows": int(len(va_idx)),
            "fold_train_ec_median": round(fold_ec_med, 6),
            "val_nans_after_transform": int(np.isnan(Xt_va).sum()),
            "fitted_strictly_on_fold_train": True,
        })

    # 4. Verify LORO spatial CV handles unseen held-out region gracefully across all feature sets
    loro_folds = get_dev_cv_splits(meta_dev, strategy="loro")
    loro_checks = {}
    for fs_name in ["F_full_primary", "F_soil_region_ablation", "F_soil_only_ablation"]:
        d_fs = load_master_split(fs_name, include_test=False)
        X_fs = d_fs["X_dev"]
        ok_folds = 0
        for tr_idx, va_idx in loro_folds:
            prep_l = build_preprocessor("tree", fs_name)
            Xt_tr = prep_l.fit_transform(X_fs.iloc[tr_idx])
            Xt_va = prep_l.transform(X_fs.iloc[va_idx])
            assert not np.isnan(Xt_tr).any() and not np.isnan(Xt_va).any()
            assert Xt_tr.shape[1] == Xt_va.shape[1]
            ok_folds += 1
        loro_checks[fs_name] = {"folds_verified": ok_folds, "unseen_region_handled_cleanly": True}

    # 5. Verify upstream files 100% unmodified
    hashes_after = {
        "DataSet.csv": sha256_file(RAW_PATH),
        "cleaned_soil_dataset.csv": sha256_file(CLEAN_PATH),
        "train_dev.csv": sha256_file(SPLIT_DIR / "train_dev.csv"),
        "test_holdout.csv": sha256_file(SPLIT_DIR / "test_holdout.csv"),
    }
    assert hashes_before == hashes_after, "CRITICAL: An upstream dataset file was modified!"

    report = {
        "stage": "Stage 6: Leakage-Safe Preprocessing Verification",
        "models_trained": 0,
        "upstream_files_verified_unmodified": True,
        "missing_values_observed": {
            "X_dev_missing": {c: int(X_dev[c].isna().sum()) for c in X_dev.columns if X_dev[c].isna().any()},
            "X_test_missing": {c: int(X_test[c].isna().sum()) for c in X_test.columns if X_test[c].isna().any()},
        },
        "soil_ec_median_leakage_audit": {
            "X_dev_median_used_for_fit": round(dev_ec_median, 6),
            "full_dataset_median_NOT_used": round(full_ec_median, 6),
            "X_test_median_NOT_used": round(test_ec_median, 6),
        },
        "guardrail_checks": guardrail_checks,
        "model_family_pipelines_F_full": family_results,
        "stratified_5fold_independent_fit_proof": fold_diagnostics,
        "loro_spatial_cv_checks": loro_checks,
    }

    VERIFICATION_OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(VERIFICATION_OUT, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("Stage 6 preprocessing verification passed ALL leakage-safety checks.")
    print(f"X_dev soil_ec median (fitted) : {dev_ec_median:.6f} (full={full_ec_median:.6f}, test={test_ec_median:.6f})")
    print(f"Verification artifact saved   : {VERIFICATION_OUT}")


if __name__ == "__main__":
    run_verification()
