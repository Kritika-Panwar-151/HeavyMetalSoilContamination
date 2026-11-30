"""
Stage 10: Feature Engineering Investigation (Strictly on 70% Development Data).

Designs, justifies, implements as leakage-safe scikit-learn Pipeline steps, and
evaluates scientifically motivated feature engineering configurations across
diverse ML model families from Stage 9 using the exact same 5-fold StratifiedKFold
CV (random_state=42, stratified by region_cluster) on train_dev.csv ONLY.

Strictly leakage-safe:
  - Never accesses test_holdout.csv (include_test=False everywhere).
  - Never uses target values y inside feature engineering fit/transform.
  - Fits all imputers, regional centroids, coordinate PCA, regional soil means,
    power transformers, scalers, and encoders strictly inside each CV training fold.
  - Evaluates fold-by-fold consistency (how many of 5 folds improve, not just mean)
    and stores all outputs separately in experiments/stage10_feature_engineering/.
"""

from __future__ import annotations

import hashlib
import json
import os
import warnings
from pathlib import Path
from typing import Literal

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.decomposition import PCA
from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import HuberRegressor, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    OneHotEncoder,
    PowerTransformer,
    RobustScaler,
    StandardScaler,
)
from sklearn.svm import SVR

try:
    import xgboost as xgb
    HAS_XGBOOST = True
except (ImportError, Exception):
    xgb = None
    HAS_XGBOOST = False

from src.evaluation import evaluate_cv_pipeline
from src.stage5_split_data import load_master_split, load_task_config
from src.stage6_preprocessing import (
    FeatureGuardrail,
    JUSTIFIED_LOG_FEATURES,
    ModelFamily,
    get_dev_cv_splits,
)


ROOT = Path(__file__).resolve().parent.parent
RAW_PATH = ROOT / "DataSet.csv"
CLEAN_PATH = ROOT / "data" / "processed" / "cleaned_soil_dataset.csv"
TRAIN_DEV_PATH = ROOT / "data" / "splits" / "train_dev.csv"
TEST_HOLDOUT_PATH = ROOT / "data" / "splits" / "test_holdout.csv"

OUT_DIR = ROOT / "experiments" / "stage10_feature_engineering"
FIG_DIR = ROOT / "reports" / "figures" / "stage10_feature_engineering"
STAGE7_CSV = ROOT / "experiments" / "stage7_baselines" / "baseline_cv_results.csv"

RANDOM_STATE = 42
N_SPLITS = 5
METAL_ORDER = ["Pb", "Cd", "Cr", "Ni", "Zn", "Cu", "As"]
PREDICTIVE_6 = ["Pb", "Cd", "Cr", "Ni", "Zn", "Cu"]

ALL_BASE_NUM_COLS = [
    "soil_ph",
    "soil_ec_dSm",
    "soc_pct",
    "clay_pct",
    "silt_pct",
    "sand_pct",
    "latitude",
    "longitude",
]
ALL_BASE_CAT_COLS = ["land_use", "region_cluster"]

REGION_NAMES = [
    "Cauvery_Delta",
    "Chennai_Ennore",
    "Coimbatore_Tiruppur",
    "Ranipet_Vellore",
    "Salem_Dharmapuri",
]

FE_CONFIG_DESCRIPTIONS = {
    "FE0_Baseline_F_full": "Stage 6/9 baseline (10 raw features: 6 soil + lat/lon + land_use + region_cluster).",
    "FE1a_Prune_Coords_SoilRegion": "Prune raw latitude/longitude (F_soil_region_ablation: 8 features) due to within-region Moran's I ~ 0 and coastal clamping.",
    "FE1b_Prune_Coords_And_LandUse": "Prune raw latitude/longitude AND land_use (7 features: 6 soil + region_cluster) since land_use had p >= 0.063 in EDA.",
    "FE2_Compositional_Texture": "Aitchison compositional geometry: fine_fraction, log(clay/sand), log(clay/silt), alr_silt (replacing raw simplex for linear/SVR; augmenting + CLR for trees).",
    "FE3_Soil_Chemistry_Indices": "Soil sorption/mobilization indices: log1p(SOC)*clay, pedotransfer CEC proxy, pH*log1p(SOC), EC/sorption competition, SOC/clay saturation.",
    "FE4_Spatial_Centroid_Distances": "Fold-fitted Haversine distances (km) to 5 regional centroids + distance to own centroid + fold-fitted 2D coordinate PCA axes.",
    "FE4b_Spatial_Centroids_NoRawCoords": "Replace raw clamped lat/lon with fold-fitted Haversine centroid distances and rotated coordinate PCA axes.",
    "FE5_Region_Soil_Interactions": "Fold-fitted region_cluster x z(log1p(SOC)) interaction terms + region-centered deviations for SOC, clay, and pH.",
    "FE6a_Boundary_Flags": "Data-quality regime indicators for Stage 2/3 clamping artifacts (SOC=0.15 floor, silt<5%, clamped NE coastal coordinates).",
    "FE6b_YeoJohnson_Features": "Fold-fitted Yeo-Johnson power transformation across all numerical predictors (replacing manual log1p on EC/SOC).",
    "FE7a_Full_Plus_Chem_Comp": "Combined domain FE on F_full_primary: Soil Chemistry sorption indices (FE3) + Compositional Texture geometry (FE2).",
    "FE7b_SoilRegion_Plus_Chem_Comp": "Combined domain FE without raw lat/lon (FE1a): Soil Chemistry indices (FE3) + Compositional Texture (FE2).",
    "FE8_Pruned_SoilRegion_Plus_Chem": "Pruned Soil+Region (FE1b: no lat/lon, no land_use) + Soil Chemistry sorption indices (FE3).",
    "FE9_Pruned_SoilRegion_Plus_RegInter": "Pruned Soil+Region (FE1b: no lat/lon, no land_use) + Region x z(log1p(SOC)) interactions & deviations (FE5).",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _haversine_km(lat1: np.ndarray, lon1: np.ndarray, lat2: float, lon2: float) -> np.ndarray:
    """Vectorized Haversine great-circle distance in km."""
    r_earth = 6371.0
    phi1 = np.radians(lat1)
    phi2 = np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlmb = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2.0) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlmb / 2.0) ** 2
    return 2.0 * r_earth * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


class DomainFeatureEngineer(BaseEstimator, TransformerMixin):
    """
    Leakage-safe, target-free scikit-learn transformer generating scientifically
    justified soil chemistry, compositional texture, spatial, and interaction
    features strictly from parameters learned during .fit() on training data.
    """

    def __init__(
        self,
        fe_config: str = "FE0_Baseline_F_full",
        model_family: ModelFamily = "tree",
        feature_set: str = "F_full_primary",
    ):
        self.fe_config = fe_config
        self.model_family = model_family
        self.feature_set = feature_set

    def fit(self, X: pd.DataFrame, y=None):
        if self.fe_config not in FE_CONFIG_DESCRIPTIONS:
            raise ValueError(f"Unknown fe_config: {self.fe_config}")

        self.input_cols_ = list(X.columns)
        self.num_present_ = [c for c in ALL_BASE_NUM_COLS if c in X.columns]
        self.cat_present_ = [c for c in ALL_BASE_CAT_COLS if c in X.columns]

        # Learn training-fold medians & modes for safe internal imputation
        self.num_medians_ = {c: float(X[c].median()) for c in self.num_present_}
        self.cat_modes_ = {
            c: str(X[c].mode(dropna=True).iloc[0]) if not X[c].dropna().empty else ""
            for c in self.cat_present_
        }

        X_imp = self._impute_base(X)

        # Learn spatial parameters strictly on training fold (only when coords exist)
        if "latitude" in X_imp.columns and "longitude" in X_imp.columns:
            self.global_lat_mean_ = float(X_imp["latitude"].mean())
            self.global_lon_mean_ = float(X_imp["longitude"].mean())
            self.coord_scaler_ = StandardScaler().fit(X_imp[["latitude", "longitude"]].to_numpy())
            self.coord_pca_ = PCA(n_components=2, random_state=RANDOM_STATE).fit(
                self.coord_scaler_.transform(X_imp[["latitude", "longitude"]].to_numpy())
            )
            self.region_centroids_ = {}
            if "region_cluster" in X_imp.columns:
                for reg in REGION_NAMES:
                    mask = X_imp["region_cluster"] == reg
                    if mask.any():
                        self.region_centroids_[reg] = (
                            float(X_imp.loc[mask, "latitude"].mean()),
                            float(X_imp.loc[mask, "longitude"].mean()),
                        )
                    else:
                        self.region_centroids_[reg] = (self.global_lat_mean_, self.global_lon_mean_)

        # Learn region-level soil property means & SOC standardization strictly on training fold
        log_soc = np.log1p(np.maximum(X_imp["soc_pct"].to_numpy(dtype=float), 0.0))
        self.log_soc_mean_ = float(np.mean(log_soc))
        self.log_soc_std_ = float(np.std(log_soc)) or 1.0

        self.region_soil_means_ = {}
        self.global_soil_means_ = {
            "log_soc": self.log_soc_mean_,
            "clay_pct": float(X_imp["clay_pct"].mean()),
            "soil_ph": float(X_imp["soil_ph"].mean()),
        }
        if "region_cluster" in X_imp.columns:
            tmp = pd.DataFrame({
                "region_cluster": X_imp["region_cluster"].values,
                "log_soc": log_soc,
                "clay_pct": X_imp["clay_pct"].to_numpy(dtype=float),
                "soil_ph": X_imp["soil_ph"].to_numpy(dtype=float),
            })
            for reg in REGION_NAMES:
                sub = tmp[tmp["region_cluster"] == reg]
                if len(sub) > 0:
                    self.region_soil_means_[reg] = {
                        "log_soc": float(sub["log_soc"].mean()),
                        "clay_pct": float(sub["clay_pct"].mean()),
                        "soil_ph": float(sub["soil_ph"].mean()),
                    }
                else:
                    self.region_soil_means_[reg] = dict(self.global_soil_means_)

        # Dry-run schema capture
        sample_out = self._build_output_frame(X_imp)
        self.output_columns_ = list(sample_out.columns)
        self.output_num_cols_ = [c for c in self.output_columns_ if c not in ("land_use", "region_cluster")]
        self.output_cat_cols_ = [c for c in self.output_columns_ if c in ("land_use", "region_cluster")]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X_imp = self._impute_base(X)
        out = self._build_output_frame(X_imp)
        return out[self.output_columns_]

    def _impute_base(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()
        for c in self.num_present_:
            if df[c].isna().any():
                df[c] = df[c].fillna(self.num_medians_[c])
        for c in self.cat_present_:
            if df[c].isna().any():
                df[c] = df[c].fillna(self.cat_modes_[c])
        return df

    def _add_compositional_features(self, df: pd.DataFrame, is_linear_like: bool) -> pd.DataFrame:
        eps = 1e-3
        clay = np.maximum(df["clay_pct"].to_numpy(dtype=float), eps)
        silt = np.maximum(df["silt_pct"].to_numpy(dtype=float), eps)
        sand = np.maximum(df["sand_pct"].to_numpy(dtype=float), eps)

        df["fine_fraction_pct"] = clay + silt
        df["log_clay_sand_ratio"] = np.log(clay / sand)
        df["log_clay_silt_ratio"] = np.log(clay / silt)

        if is_linear_like:
            # Replace raw simplex (clay, silt, sand) with full-rank ALR + fine_fraction
            df["alr_silt_sand"] = np.log(silt / sand)
            df = df.drop(columns=["clay_pct", "silt_pct", "sand_pct"])
        else:
            # Keep raw textures for trees and add Centered Log-Ratio (CLR) coordinates
            gm_log = (np.log(clay) + np.log(silt) + np.log(sand)) / 3.0
            df["clr_clay"] = np.log(clay) - gm_log
            df["clr_silt"] = np.log(silt) - gm_log
            df["clr_sand"] = np.log(sand) - gm_log
        return df

    def _add_soil_chemistry_indices(self, df: pd.DataFrame) -> pd.DataFrame:
        ph = df["soil_ph"].to_numpy(dtype=float)
        ec = np.maximum(df["soil_ec_dSm"].to_numpy(dtype=float), 0.0)
        soc = np.maximum(df["soc_pct"].to_numpy(dtype=float), 0.0)
        clay = np.maximum(df["clay_pct"].to_numpy(dtype=float), 0.0)

        log_soc = np.log1p(soc)
        log_ec = np.log1p(ec)

        df["log_soc_x_clay"] = log_soc * clay
        df["cec_proxy"] = 0.5 * clay + 2.0 * soc
        df["ph_x_log_soc"] = ph * log_soc
        df["ec_per_sorption"] = log_ec / (log_soc + 0.01 * clay + 0.1)
        df["soc_clay_ratio"] = soc / (clay + 1.0)
        return df

    def _add_spatial_derived(self, df: pd.DataFrame, drop_raw_coords: bool) -> pd.DataFrame:
        lat = df["latitude"].to_numpy(dtype=float)
        lon = df["longitude"].to_numpy(dtype=float)

        # Rotated 2D coordinate PCA axes (SW-NE coastal/inland gradient + orthogonal)
        pcs = self.coord_pca_.transform(self.coord_scaler_.transform(np.column_stack([lat, lon])))
        df["coord_pc1_sw_ne"] = pcs[:, 0]
        df["coord_pc2_nw_se"] = pcs[:, 1]

        # Haversine distance to each training-fold regional centroid
        for reg in REGION_NAMES:
            clat, clon = self.region_centroids_[reg]
            df[f"dist_to_{reg}_km"] = _haversine_km(lat, lon, clat, clon)

        if "region_cluster" in df.columns:
            own_dist = np.zeros(len(df), dtype=float)
            regs = df["region_cluster"].astype(str).to_numpy()
            for i, reg in enumerate(regs):
                clat, clon = self.region_centroids_.get(reg, (self.global_lat_mean_, self.global_lon_mean_))
                own_dist[i] = _haversine_km(np.array([lat[i]]), np.array([lon[i]]), clat, clon)[0]
            df["dist_to_own_centroid_km"] = own_dist

        if drop_raw_coords:
            df = df.drop(columns=["latitude", "longitude"])
        return df

    def _add_region_soil_interactions(self, df: pd.DataFrame) -> pd.DataFrame:
        log_soc = np.log1p(np.maximum(df["soc_pct"].to_numpy(dtype=float), 0.0))
        z_log_soc = (log_soc - self.log_soc_mean_) / self.log_soc_std_
        clay = df["clay_pct"].to_numpy(dtype=float)
        ph = df["soil_ph"].to_numpy(dtype=float)
        regs = df["region_cluster"].astype(str).to_numpy()

        # Explicit region x z(log1p(SOC)) interaction columns
        for reg in REGION_NAMES:
            df[f"inter_{reg}_x_z_log_soc"] = np.where(regs == reg, z_log_soc, 0.0)

        # Region-centered within-cluster deviations (target-free)
        soc_dev = np.zeros(len(df), dtype=float)
        clay_dev = np.zeros(len(df), dtype=float)
        ph_dev = np.zeros(len(df), dtype=float)
        for i, reg in enumerate(regs):
            m = self.region_soil_means_.get(reg, self.global_soil_means_)
            soc_dev[i] = log_soc[i] - m["log_soc"]
            clay_dev[i] = clay[i] - m["clay_pct"]
            ph_dev[i] = ph[i] - m["soil_ph"]

        df["soc_dev_region"] = soc_dev
        df["clay_dev_region"] = clay_dev
        df["ph_dev_region"] = ph_dev
        return df

    def _add_boundary_flags(self, df: pd.DataFrame) -> pd.DataFrame:
        df["flag_soc_floor"] = (df["soc_pct"] <= 0.1501).astype(float)
        df["flag_silt_sub5"] = (df["silt_pct"] < 5.0).astype(float)
        if "longitude" in df.columns and "latitude" in df.columns:
            df["flag_coord_clamped"] = ((df["longitude"] >= 80.2999) | (df["latitude"] >= 13.4999)).astype(float)
        return df

    def _build_output_frame(self, X_imp: pd.DataFrame) -> pd.DataFrame:
        df = X_imp.copy()
        cfg = self.fe_config
        is_linear_like = self.model_family in ("linear_ols", "linear_regularized", "distance_kernel_nn")

        if cfg == "FE0_Baseline_F_full":
            return df
        if cfg == "FE1a_Prune_Coords_SoilRegion":
            return df.drop(columns=[c for c in ("latitude", "longitude") if c in df.columns])
        if cfg == "FE1b_Prune_Coords_And_LandUse":
            return df.drop(columns=[c for c in ("latitude", "longitude", "land_use") if c in df.columns])
        if cfg == "FE2_Compositional_Texture":
            return self._add_compositional_features(df, is_linear_like=is_linear_like)
        if cfg == "FE3_Soil_Chemistry_Indices":
            return self._add_soil_chemistry_indices(df)
        if cfg == "FE4_Spatial_Centroid_Distances":
            return self._add_spatial_derived(df, drop_raw_coords=False)
        if cfg == "FE4b_Spatial_Centroids_NoRawCoords":
            return self._add_spatial_derived(df, drop_raw_coords=True)
        if cfg == "FE5_Region_Soil_Interactions":
            return self._add_region_soil_interactions(df)
        if cfg == "FE6a_Boundary_Flags":
            return self._add_boundary_flags(df)
        if cfg == "FE6b_YeoJohnson_Features":
            return df
        if cfg == "FE7a_Full_Plus_Chem_Comp":
            df = self._add_soil_chemistry_indices(df)
            df = self._add_compositional_features(df, is_linear_like=is_linear_like)
            return df
        if cfg == "FE7b_SoilRegion_Plus_Chem_Comp":
            df = self._add_soil_chemistry_indices(df)
            df = self._add_compositional_features(df, is_linear_like=is_linear_like)
            df = df.drop(columns=[c for c in ("latitude", "longitude") if c in df.columns])
            return df
        if cfg == "FE8_Pruned_SoilRegion_Plus_Chem":
            df = self._add_soil_chemistry_indices(df)
            df = df.drop(columns=[c for c in ("latitude", "longitude", "land_use") if c in df.columns])
            return df
        if cfg == "FE9_Pruned_SoilRegion_Plus_RegInter":
            df = self._add_region_soil_interactions(df)
            df = df.drop(columns=[c for c in ("latitude", "longitude", "land_use") if c in df.columns])
            return df
        raise ValueError(f"Unhandled fe_config: {cfg}")


class SchemaRoutedScalerEncoder(BaseEstimator, TransformerMixin):
    """Fits family-appropriate log/power transform, scaling, and OHE strictly on training fold."""

    def __init__(self, fe_config: str, model_family: ModelFamily):
        self.fe_config = fe_config
        self.model_family = model_family

    def fit(self, X: pd.DataFrame, y=None):
        cat_cols = [c for c in ("land_use", "region_cluster") if c in X.columns]
        num_cols = [c for c in X.columns if c not in cat_cols]

        if self.model_family == "tree":
            skewed_cols = []
            scaler_cls = None
            use_yj = False
        elif self.model_family in ("linear_ols", "linear_regularized"):
            use_yj = self.fe_config == "FE6b_YeoJohnson_Features"
            skewed_cols = [] if use_yj else [c for c in num_cols if c in JUSTIFIED_LOG_FEATURES]
            scaler_cls = StandardScaler
        elif self.model_family == "distance_kernel_nn":
            use_yj = self.fe_config == "FE6b_YeoJohnson_Features"
            skewed_cols = [] if use_yj else [c for c in num_cols if c in JUSTIFIED_LOG_FEATURES]
            scaler_cls = RobustScaler
        else:
            raise ValueError(f"Unsupported model_family: {self.model_family}")

        reg_cols = [c for c in num_cols if c not in skewed_cols]
        transformers = []

        if reg_cols:
            steps = []
            if use_yj:
                steps.append(("yeo_johnson", PowerTransformer(method="yeo-johnson", standardize=False)))
            if scaler_cls is not None:
                steps.append(("scaler", scaler_cls()))
            if steps:
                transformers.append(("num_regular", Pipeline(steps), reg_cols))
            else:
                transformers.append(("num_regular", "passthrough", reg_cols))

        if skewed_cols:
            steps = [
                ("log1p", FunctionTransformer(np.log1p, inverse_func=np.expm1, feature_names_out="one-to-one")),
            ]
            if scaler_cls is not None:
                steps.append(("scaler", scaler_cls()))
            transformers.append(("num_skewed_log1p", Pipeline(steps), skewed_cols))

        if cat_cols:
            ohe_kwargs = {"handle_unknown": "ignore", "sparse_output": False}
            if self.model_family == "linear_ols":
                ohe_kwargs["drop"] = "first"
            transformers.append(("cat", OneHotEncoder(**ohe_kwargs), cat_cols))

        self.ct_ = ColumnTransformer(
            transformers=transformers,
            remainder="drop",
            verbose_feature_names_out=True,
        )
        self.ct_.fit(X, y)
        self.feature_names_out_ = list(self.ct_.get_feature_names_out())
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        return self.ct_.transform(X)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.feature_names_out_, dtype=object)


def build_fe_preprocessor(
    fe_config: str,
    model_family: ModelFamily,
    feature_set: str = "F_full_primary",
) -> Pipeline:
    """
    Build an unfitted, leakage-safe preprocessing + feature-engineering Pipeline
    tailored to (fe_config, model_family).
    """
    cfg = load_task_config()
    fs = cfg["feature_sets"][feature_set]
    expected_cols = list(fs["numerical"]) + list(fs["categorical"])
    fe_step = DomainFeatureEngineer(fe_config=fe_config, model_family=model_family, feature_set=feature_set)

    return Pipeline([
        ("guardrail", FeatureGuardrail(expected_columns=expected_cols)),
        ("fe", fe_step),
        ("encode_scale", SchemaRoutedScalerEncoder(fe_config=fe_config, model_family=model_family)),
    ])


def make_fe_model_pipeline(
    estimator,
    fe_config: str,
    model_family: ModelFamily,
    feature_set: str = "F_full_primary",
    target_transform: Literal["raw", "log1p", "boxcox"] = "raw",
):
    """Compose leakage-safe FE preprocessor + estimator + optional target transform."""
    pipe = Pipeline([
        ("preprocess", build_fe_preprocessor(fe_config=fe_config, model_family=model_family, feature_set=feature_set)),
        ("model", estimator),
    ])
    if target_transform == "raw":
        return pipe
    if target_transform == "log1p":
        return TransformedTargetRegressor(
            regressor=pipe,
            func=np.log1p,
            inverse_func=np.expm1,
            check_inverse=True,
        )
    if target_transform == "boxcox":
        return TransformedTargetRegressor(
            regressor=pipe,
            transformer=PowerTransformer(method="box-cox", standardize=False),
            check_inverse=False,
        )
    raise ValueError(f"Unknown target_transform: {target_transform}")


def make_fe_svr_pipeline(
    fe_config: str,
    feature_set: str = "F_full_primary",
    target_transform: Literal["raw", "log1p", "boxcox"] = "raw",
) -> TransformedTargetRegressor:
    """Wrap SVR(RBF) with fold-fitted target scaling inside TransformedTargetRegressor."""
    reg_pipe = Pipeline([
        ("preprocess", build_fe_preprocessor(fe_config=fe_config, model_family="distance_kernel_nn", feature_set=feature_set)),
        ("model", SVR(kernel="rbf", C=1.0, epsilon=0.1, gamma="scale")),
    ])
    if target_transform == "raw":
        return TransformedTargetRegressor(regressor=reg_pipe, transformer=StandardScaler())
    if target_transform == "log1p":
        y_pipe = Pipeline([
            ("log1p", FunctionTransformer(np.log1p, inverse_func=np.expm1, check_inverse=True)),
            ("scale", StandardScaler()),
        ])
        return TransformedTargetRegressor(regressor=reg_pipe, transformer=y_pipe, check_inverse=False)
    if target_transform == "boxcox":
        y_pipe = Pipeline([
            ("boxcox", PowerTransformer(method="box-cox", standardize=True)),
        ])
        return TransformedTargetRegressor(regressor=reg_pipe, transformer=y_pipe, check_inverse=False)
    raise ValueError(f"Unknown target_transform: {target_transform}")


def get_stage10_model_specs() -> list[dict]:
    """Representative top-performing & diverse model families from Stage 9."""
    specs = [
        {
            "model_name": "Ridge_Raw",
            "family": "Ridge",
            "model_family": "linear_regularized",
            "target_transform": "raw",
            "builder": lambda: Ridge(alpha=10.0),
        },
        {
            "model_name": "Ridge_Log1p",
            "family": "Ridge",
            "model_family": "linear_regularized",
            "target_transform": "log1p",
            "builder": lambda: Ridge(alpha=10.0),
        },
        {
            "model_name": "Huber_Log1p",
            "family": "Huber",
            "model_family": "linear_regularized",
            "target_transform": "log1p",
            "builder": lambda: HuberRegressor(alpha=1.0, epsilon=1.35, max_iter=2000),
        },
        {
            "model_name": "ExtraTrees_Raw",
            "family": "ExtraTrees",
            "model_family": "tree",
            "target_transform": "raw",
            "builder": lambda: ExtraTreesRegressor(
                n_estimators=300, min_samples_leaf=5, max_features="sqrt", random_state=RANDOM_STATE, n_jobs=1
            ),
        },
        {
            "model_name": "ExtraTrees_Log1p",
            "family": "ExtraTrees",
            "model_family": "tree",
            "target_transform": "log1p",
            "builder": lambda: ExtraTreesRegressor(
                n_estimators=300, min_samples_leaf=5, max_features="sqrt", random_state=RANDOM_STATE, n_jobs=1
            ),
        },
        {
            "model_name": "RandomForest_Raw",
            "family": "RandomForest",
            "model_family": "tree",
            "target_transform": "raw",
            "builder": lambda: RandomForestRegressor(
                n_estimators=300, min_samples_leaf=5, max_features="sqrt", random_state=RANDOM_STATE, n_jobs=1
            ),
        },
        {
            "model_name": "RandomForest_Log1p",
            "family": "RandomForest",
            "model_family": "tree",
            "target_transform": "log1p",
            "builder": lambda: RandomForestRegressor(
                n_estimators=300, min_samples_leaf=5, max_features="sqrt", random_state=RANDOM_STATE, n_jobs=1
            ),
        },
        {
            "model_name": "GradientBoosting_Raw",
            "family": "GradientBoosting",
            "model_family": "tree",
            "target_transform": "raw",
            "builder": lambda: GradientBoostingRegressor(
                n_estimators=100,
                learning_rate=0.05,
                max_depth=3,
                min_samples_leaf=5,
                subsample=0.8,
                random_state=RANDOM_STATE,
            ),
        },
        {
            "model_name": "SVR_RBF_Raw",
            "family": "SVR_RBF",
            "model_family": "distance_kernel_nn",
            "target_transform": "raw",
            "builder": None,
        },
    ]
    if HAS_XGBOOST:
        specs.append({
            "model_name": "XGBoost_Log1p",
            "family": "XGBoost",
            "model_family": "tree",
            "target_transform": "log1p",
            "builder": lambda: xgb.XGBRegressor(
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
        })
    return specs


def build_pipeline_for_spec(spec: dict, fe_config: str, feature_set: str = "F_full_primary"):
    if spec["family"] == "SVR_RBF":
        return make_fe_svr_pipeline(
            fe_config=fe_config,
            feature_set=feature_set,
            target_transform=spec["target_transform"],
        )
    return make_fe_model_pipeline(
        estimator=spec["builder"](),
        fe_config=fe_config,
        model_family=spec["model_family"],
        feature_set=feature_set,
        target_transform=spec["target_transform"],
    )


def run_leakage_safety_checks() -> dict:
    """Verify FE pipeline fits strictly inside folds, handles missing EC, and blocks forbidden cols."""
    d = load_master_split("F_full_primary", target="lead_mg_kg", include_test=False)
    X_dev, meta_dev = d["X_dev"], d["meta_dev"]
    folds = get_dev_cv_splits(meta_dev, strategy="stratified_kfold", n_splits=N_SPLITS, random_state=RANDOM_STATE)

    # 1. Guardrail check
    for bad_col in ["lead_mg_kg", "arsenic_mg_kg", "sample_id", "sampling_year"]:
        X_bad = X_dev.copy()
        X_bad[bad_col] = 0.0
        prep = build_fe_preprocessor("FE7a_Full_Plus_Chem_Comp", "linear_regularized", "F_full_primary")
        try:
            prep.fit(X_bad)
            raise AssertionError(f"Guardrail failed on {bad_col}")
        except ValueError:
            pass

    # 2. Fold-independence check (centroids & medians must vary slightly across folds, 0 NaNs)
    fold_checks = []
    for fe_cfg in FE_CONFIG_DESCRIPTIONS:
        for fam in ("tree", "linear_regularized", "distance_kernel_nn"):
            for fold_idx, (tr_idx, va_idx) in enumerate(folds, start=1):
                prep = build_fe_preprocessor(fe_cfg, fam, "F_full_primary")
                Xt_tr = prep.fit_transform(X_dev.iloc[tr_idx])
                Xt_va = prep.transform(X_dev.iloc[va_idx])
                assert np.isfinite(Xt_tr).all() and np.isfinite(Xt_va).all(), f"Non-finite in {fe_cfg}/{fam}"
                assert Xt_tr.shape[1] == Xt_va.shape[1]
                if fold_idx == 1 and fam == "linear_regularized":
                    fold_checks.append({
                        "fe_config": fe_cfg,
                        "n_features_linear_regularized": int(Xt_tr.shape[1]),
                    })

    # Verify fold centroids differ across fold 1 vs fold 2
    p1 = build_fe_preprocessor("FE4_Spatial_Centroid_Distances", "tree", "F_full_primary").fit(X_dev.iloc[folds[0][0]])
    p2 = build_fe_preprocessor("FE4_Spatial_Centroid_Distances", "tree", "F_full_primary").fit(X_dev.iloc[folds[1][0]])
    c1 = p1.named_steps["fe"].region_centroids_["Chennai_Ennore"]
    c2 = p2.named_steps["fe"].region_centroids_["Chennai_Ennore"]
    assert c1 != c2, "Spatial centroids should be fitted per fold!"

    return {
        "guardrail_verified": True,
        "fold_fitted_centroids_differ": True,
        "fold1_chennai_centroid": [round(c1[0], 6), round(c1[1], 6)],
        "fold2_chennai_centroid": [round(c2[0], 6), round(c2[1], 6)],
        "all_configs_finite_output": True,
        "linear_regularized_feature_counts": fold_checks,
    }


def compute_fold_consistency(fold_df: pd.DataFrame) -> pd.DataFrame:
    """
    Compare every FE configuration against FE0_Baseline_F_full fold-by-fold
    (exact same fold index, model_name, and metal) to verify multi-fold consistency.
    """
    base = fold_df[fold_df["fe_config"] == "FE0_Baseline_F_full"][
        ["target", "symbol", "model_name", "family", "fold", "r2", "rmse", "mae", "spearman_rho"]
    ].rename(columns={
        "r2": "base_r2",
        "rmse": "base_rmse",
        "mae": "base_mae",
        "spearman_rho": "base_rho",
    })

    merged = fold_df.merge(base, on=["target", "symbol", "model_name", "family", "fold"], how="inner")
    merged["delta_r2"] = merged["r2"] - merged["base_r2"]
    merged["delta_rmse"] = merged["rmse"] - merged["base_rmse"]  # negative = improvement
    merged["delta_mae"] = merged["mae"] - merged["base_mae"]     # negative = improvement
    merged["delta_rho"] = merged["spearman_rho"] - merged["base_rho"]

    grouped = merged.groupby(["target", "symbol", "fe_config", "model_name", "family"], as_index=False).agg(
        mean_delta_r2=("delta_r2", "mean"),
        std_delta_r2=("delta_r2", "std"),
        min_delta_r2=("delta_r2", "min"),
        max_delta_r2=("delta_r2", "max"),
        folds_improved_r2=("delta_r2", lambda s: int((s > 0).sum())),
        mean_delta_rmse=("delta_rmse", "mean"),
        folds_improved_rmse=("delta_rmse", lambda s: int((s < 0).sum())),
        mean_delta_mae=("delta_mae", "mean"),
        std_delta_mae=("delta_mae", "std"),
        folds_improved_mae=("delta_mae", lambda s: int((s < 0).sum())),
        mean_delta_rho=("delta_rho", "mean"),
        folds_improved_rho=("delta_rho", lambda s: int((s > 0).sum())),
    )
    for col in ["mean_delta_r2", "std_delta_r2", "min_delta_r2", "max_delta_r2",
                "mean_delta_rmse", "mean_delta_mae", "std_delta_mae", "mean_delta_rho"]:
        grouped[col] = grouped[col].round(4)
    return grouped


def run_target_transform_experiment(targets: list[str], symbols: dict[str, str]) -> pd.DataFrame:
    """Task 4: Systematic comparison of Raw vs Log1p vs fold-fitted Box-Cox targets."""
    models = [
        ("Ridge", "linear_regularized", lambda: Ridge(alpha=10.0)),
        ("Huber", "linear_regularized", lambda: HuberRegressor(alpha=1.0, epsilon=1.35, max_iter=2000)),
        ("ExtraTrees", "tree", lambda: ExtraTreesRegressor(
            n_estimators=300, min_samples_leaf=5, max_features="sqrt", random_state=RANDOM_STATE, n_jobs=1
        )),
        ("RandomForest", "tree", lambda: RandomForestRegressor(
            n_estimators=300, min_samples_leaf=5, max_features="sqrt", random_state=RANDOM_STATE, n_jobs=1
        )),
    ]
    if HAS_XGBOOST:
        models.append((
            "XGBoost",
            "tree",
            lambda: xgb.XGBRegressor(
                n_estimators=100, learning_rate=0.05, max_depth=3, min_child_weight=5,
                subsample=0.8, colsample_bytree=0.8, reg_lambda=2.0,
                random_state=RANDOM_STATE, n_jobs=1, verbosity=0,
            ),
        ))

    rows = []
    for target in targets:
        d = load_master_split("F_full_primary", target=target, include_test=False)
        X_dev, y_dev, meta_dev = d["X_dev"], d["y_dev"], d["meta_dev"]
        folds = get_dev_cv_splits(meta_dev, strategy="stratified_kfold", n_splits=N_SPLITS, random_state=RANDOM_STATE)

        for fam, mf, builder in models:
            for tt in ("raw", "log1p", "boxcox"):
                pipe = make_fe_model_pipeline(
                    estimator=builder(),
                    fe_config="FE0_Baseline_F_full",
                    model_family=mf,
                    feature_set="F_full_primary",
                    target_transform=tt,
                )
                res = evaluate_cv_pipeline(pipe, X_dev, y_dev, folds)
                rows.append({
                    "target": target,
                    "symbol": symbols[target],
                    "family": fam,
                    "target_transform": tt,
                    **res["summary"],
                })
    return pd.DataFrame(rows)


def run_soil_only_and_loro_experiment(targets: list[str], symbols: dict[str, str]) -> pd.DataFrame:
    """Evaluate whether soil chemistry + compositional FE improves pure soil-chemistry predictability."""
    specs = [
        ("Ridge_Raw", "linear_regularized", "raw", lambda: Ridge(alpha=10.0)),
        ("Ridge_Log1p", "linear_regularized", "log1p", lambda: Ridge(alpha=10.0)),
        ("ExtraTrees_Raw", "tree", "raw", lambda: ExtraTreesRegressor(
            n_estimators=300, min_samples_leaf=5, max_features="sqrt", random_state=RANDOM_STATE, n_jobs=1
        )),
        ("RandomForest_Raw", "tree", "raw", lambda: RandomForestRegressor(
            n_estimators=300, min_samples_leaf=5, max_features="sqrt", random_state=RANDOM_STATE, n_jobs=1
        )),
    ]
    fe_variants = [
        ("SoilOnly_Baseline", "FE0_Baseline_F_full"),
        ("SoilOnly_Plus_Chem", "FE3_Soil_Chemistry_Indices"),
        ("SoilOnly_Plus_Comp", "FE2_Compositional_Texture"),
        ("SoilOnly_Plus_Chem_Comp", "FE7a_Full_Plus_Chem_Comp"),
    ]

    rows = []
    for target in targets:
        d = load_master_split("F_soil_only_ablation", target=target, include_test=False)
        X_dev, y_dev, meta_dev = d["X_dev"], d["y_dev"], d["meta_dev"]
        for cv_name, cv_strat in [("StratifiedKFold_5", "stratified_kfold"), ("LORO_5", "loro")]:
            folds = get_dev_cv_splits(meta_dev, strategy=cv_strat, n_splits=N_SPLITS, random_state=RANDOM_STATE)
            for label, fe_cfg in fe_variants:
                for mname, mf, tt, builder in specs:
                    pipe = make_fe_model_pipeline(
                        estimator=builder(),
                        fe_config=fe_cfg,
                        model_family=mf,
                        feature_set="F_soil_only_ablation",
                        target_transform=tt,
                    )
                    res = evaluate_cv_pipeline(pipe, X_dev, y_dev, folds)
                    rows.append({
                        "target": target,
                        "symbol": symbols[target],
                        "cv_strategy": cv_name,
                        "fe_variant": label,
                        "model_name": mname,
                        **res["summary"],
                    })
    return pd.DataFrame(rows)


def generate_plots(
    summary_df: pd.DataFrame,
    consistency_df: pd.DataFrame,
    tt_df: pd.DataFrame,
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

    # Plot 1 & 2: Delta CV R2 and Delta CV MAE (%) across FE configs x metals for 3 representative leaders
    focus_models = ["Ridge_Raw", "ExtraTrees_Raw", "XGBoost_Log1p" if HAS_XGBOOST else "GradientBoosting_Raw"]
    fe_order = [k for k in FE_CONFIG_DESCRIPTIONS.keys() if k != "FE0_Baseline_F_full"]

    fig, axes = plt.subplots(1, 3, figsize=(18.5, 7.4), sharey=True)
    for ax, mname in zip(axes, focus_models):
        sub = consistency_df[(consistency_df["model_name"] == mname)].copy()
        piv = sub.pivot(index="fe_config", columns="symbol", values="mean_delta_r2").reindex(index=fe_order, columns=METAL_ORDER)
        piv["Mean6"] = piv[PREDICTIVE_6].mean(axis=1)
        sns.heatmap(
            piv,
            annot=True,
            fmt="+.3f",
            cmap="RdBu_r",
            center=0.0,
            vmin=-0.06,
            vmax=0.06,
            linewidths=0.5,
            cbar=(ax == axes[-1]),
            cbar_kws={"label": "Mean Δ 5-Fold CV R² vs. Baseline"} if ax == axes[-1] else {},
            ax=ax,
        )
        ax.axvline(6, color="black", linewidth=1.4)
        ax.axvline(7, color="crimson", linewidth=1.4)
        ax.set_title(f"{mname}: Δ CV R²")
        ax.set_xlabel("Metal")
        ax.set_ylabel("Feature Engineering Config" if ax == axes[0] else "")
    fig.suptitle("Stage 10 Feature Engineering Impact on 5-Fold CV R² (vs. FE0_Baseline_F_full, Dev Set Only)", y=1.01)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "01_fe_delta_r2_heatmap.png", bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)

    # Plot 2: Delta MAE (%) heatmap across FE configs for MAE leaders (ExtraTrees_Log1p, Huber_Log1p, Ridge_Log1p)
    mae_models = ["ExtraTrees_Log1p", "Huber_Log1p", "Ridge_Log1p"]
    base_mae = summary_df[summary_df["fe_config"] == "FE0_Baseline_F_full"][
        ["symbol", "model_name", "cv_mae_mean"]
    ].rename(columns={"cv_mae_mean": "base_mae"})
    mae_m = summary_df.merge(base_mae, on=["symbol", "model_name"], how="inner")
    mae_m["mae_gain_pct"] = (mae_m["base_mae"] - mae_m["cv_mae_mean"]) / mae_m["base_mae"] * 100.0

    fig, axes = plt.subplots(1, 3, figsize=(18.5, 7.4), sharey=True)
    for ax, mname in zip(axes, mae_models):
        sub = mae_m[mae_m["model_name"] == mname]
        piv = sub.pivot(index="fe_config", columns="symbol", values="mae_gain_pct").reindex(index=fe_order, columns=METAL_ORDER)
        piv["Mean6"] = piv[PREDICTIVE_6].mean(axis=1)
        sns.heatmap(
            piv,
            annot=True,
            fmt="+.1f",
            cmap="RdYlGn",
            center=0.0,
            vmin=-8.0,
            vmax=8.0,
            linewidths=0.5,
            cbar=(ax == axes[-1]),
            cbar_kws={"label": "MAE Reduction (%) vs. Baseline"} if ax == axes[-1] else {},
            ax=ax,
        )
        ax.axvline(6, color="black", linewidth=1.4)
        ax.axvline(7, color="crimson", linewidth=1.4)
        ax.set_title(f"{mname}: % MAE Gain")
        ax.set_xlabel("Metal")
        ax.set_ylabel("Feature Engineering Config" if ax == axes[0] else "")
    fig.suptitle("Stage 10 Feature Engineering Impact on 5-Fold CV MAE (% Improvement vs. Baseline)", y=1.01)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "02_fe_delta_mae_heatmap.png", bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)

    # Plot 3: Fold consistency summary (number of folds improved out of 5 across 6 predictive metals)
    pred6_cons = consistency_df[consistency_df["symbol"].isin(PREDICTIVE_6)].copy()
    agg_cons = pred6_cons.groupby(["fe_config", "model_name"], as_index=False).agg(
        mean6_delta_r2=("mean_delta_r2", "mean"),
        mean6_folds_r2=("folds_improved_r2", "mean"),
        mean6_delta_mae=("mean_delta_mae", "mean"),
        mean6_folds_mae=("folds_improved_mae", "mean"),
    )
    piv_agg = agg_cons.pivot(index="fe_config", columns="model_name", values="mean6_delta_r2").reindex(index=fe_order)
    piv_folds = agg_cons.pivot(index="fe_config", columns="model_name", values="mean6_folds_r2").reindex(index=fe_order)

    fig, ax = plt.subplots(figsize=(14.0, 7.8))
    annot_txt = piv_agg.copy().astype(str)
    for r in piv_agg.index:
        for c in piv_agg.columns:
            v = piv_agg.loc[r, c]
            f = piv_folds.loc[r, c]
            annot_txt.loc[r, c] = f"{v:+.3f}\n({f:.1f}/5)"
    sns.heatmap(
        piv_agg,
        annot=annot_txt,
        fmt="",
        cmap="RdBu_r",
        center=0.0,
        vmin=-0.035,
        vmax=0.035,
        linewidths=0.6,
        annot_kws={"fontsize": 7.5},
        cbar_kws={"label": "6-Metal Mean Δ CV R² (and Avg Folds Improved / 5)"},
        ax=ax,
    )
    ax.set_title("Stage 10 Overall FE Comparison: 6-Metal Mean Δ CV R² & Average Folds Improved (out of 5)")
    ax.set_xlabel("Model Configuration")
    ax.set_ylabel("Feature Engineering Configuration")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "03_fold_consistency_overview.png", bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)

    # Plot 4: Target transformation comparison (Raw vs Log1p vs Box-Cox) across 6 predictive metals
    tt_pred6 = tt_df[tt_df["symbol"].isin(PREDICTIVE_6)].copy()
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
    sns.barplot(data=tt_pred6, x="family", y="cv_r2_mean", hue="target_transform", ax=axes[0], errorbar=None)
    axes[0].set_title("Target Transform Impact on 6-Metal Mean CV R²")
    axes[0].set_ylabel("Mean 5-Fold CV R² (Higher Is Better)")
    axes[0].set_xlabel("Model Family")

    # Normalize MAE by metal mean baseline for cross-metal aggregation
    raw_ref = tt_pred6[tt_pred6["target_transform"] == "raw"].groupby(["family", "symbol"])["cv_mae_mean"].mean().rename("raw_mae")
    tt_rel = tt_pred6.merge(raw_ref, on=["family", "symbol"])
    tt_rel["mae_rel_pct"] = (tt_rel["raw_mae"] - tt_rel["cv_mae_mean"]) / tt_rel["raw_mae"] * 100.0
    sns.barplot(data=tt_rel, x="family", y="mae_rel_pct", hue="target_transform", ax=axes[1], errorbar=None)
    axes[1].axhline(0.0, color="black", linewidth=0.9)
    axes[1].set_title("Target Transform MAE Reduction (%) Relative to Raw Target")
    axes[1].set_ylabel("Mean 6-Metal MAE Reduction vs. Raw (%)")
    axes[1].set_xlabel("Model Family")
    fig.suptitle("Task 4: Target Transformation Assessment (Raw vs. Log1p vs. Fold-Fitted Box-Cox)", y=1.02)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "04_target_transform_raw_log1p_boxcox.png", bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def main(append_missing: bool = False) -> None:
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Capture SHA-256 of upstream files before & after to guarantee zero modification
    hashes_before = {
        "DataSet.csv": sha256_file(RAW_PATH),
        "cleaned_soil_dataset.csv": sha256_file(CLEAN_PATH),
        "train_dev.csv": sha256_file(TRAIN_DEV_PATH),
        "test_holdout.csv": sha256_file(TEST_HOLDOUT_PATH),
    }

    leakage_audit = run_leakage_safety_checks()
    print("Stage 10 leakage-safety checks passed:", json.dumps(leakage_audit["fold_fitted_centroids_differ"]))

    cfg = load_task_config()
    targets = [t["column"] for t in cfg["target_variables"]]
    symbols = {t["column"]: t["symbol"] for t in cfg["target_variables"]}
    specs = get_stage10_model_specs()
    fe_configs = list(FE_CONFIG_DESCRIPTIONS.keys())

    summary_path = OUT_DIR / "fe_cv_summary.csv"
    fold_path = OUT_DIR / "fe_fold_metrics.csv"
    existing_summary = pd.read_csv(summary_path) if (append_missing and summary_path.exists()) else pd.DataFrame()
    existing_fold = pd.read_csv(fold_path) if (append_missing and fold_path.exists()) else pd.DataFrame()
    done_configs = set(existing_summary["fe_config"].unique()) if not existing_summary.empty else set()
    run_configs = [c for c in fe_configs if c not in done_configs]

    # 1. Core Feature Engineering Comparison across FE configs x 10 models x 7 metals
    summary_rows = []
    fold_rows = []
    if run_configs:
        for target in targets:
            d = load_master_split("F_full_primary", target=target, include_test=False)
            X_dev, y_dev, meta_dev = d["X_dev"], d["y_dev"], d["meta_dev"]
            folds = get_dev_cv_splits(meta_dev, strategy="stratified_kfold", n_splits=N_SPLITS, random_state=RANDOM_STATE)

            for fe_cfg in run_configs:
                for spec in specs:
                    pipe = build_pipeline_for_spec(spec, fe_config=fe_cfg, feature_set="F_full_primary")
                    res = evaluate_cv_pipeline(pipe, X_dev, y_dev, folds)
                    summary_rows.append({
                        "target": target,
                        "symbol": symbols[target],
                        "fe_config": fe_cfg,
                        "model_name": spec["model_name"],
                        "family": spec["family"],
                        "model_family_preset": spec["model_family"],
                        "target_transform": spec["target_transform"],
                        **res["summary"],
                    })
                    for fm in res["fold_metrics"]:
                        fold_rows.append({
                            "target": target,
                            "symbol": symbols[target],
                            "fe_config": fe_cfg,
                            "model_name": spec["model_name"],
                            "family": spec["family"],
                            **fm,
                        })

    summary_df = pd.concat([existing_summary, pd.DataFrame(summary_rows)], ignore_index=True) if summary_rows else existing_summary
    fold_df = pd.concat([existing_fold, pd.DataFrame(fold_rows)], ignore_index=True) if fold_rows else existing_fold
    consistency_df = compute_fold_consistency(fold_df)

    summary_df.to_csv(summary_path, index=False)
    fold_df.to_csv(fold_path, index=False)
    consistency_df.to_csv(OUT_DIR / "fe_fold_consistency_deltas.csv", index=False)

    # 2. Target transformation experiment (Raw vs Log1p vs Box-Cox)
    tt_path = OUT_DIR / "fe_target_transform_comparison.csv"
    if append_missing and tt_path.exists():
        tt_df = pd.read_csv(tt_path)
    else:
        tt_df = run_target_transform_experiment(targets, symbols)
        tt_df.to_csv(tt_path, index=False)

    # 3. Soil-Only + LORO spatial generalization check
    sl_path = OUT_DIR / "fe_soil_only_loro_comparison.csv"
    if append_missing and sl_path.exists():
        soil_loro_df = pd.read_csv(sl_path)
    else:
        soil_loro_df = run_soil_only_and_loro_experiment(targets, symbols)
        soil_loro_df.to_csv(sl_path, index=False)

    # 4. Generate plots
    generate_plots(summary_df, consistency_df, tt_df)

    # 5. Build structured aggregate summary for automated reporting & retention decisions
    pred6_sum = summary_df[summary_df["symbol"].isin(PREDICTIVE_6)]
    agg6 = pred6_sum.groupby(["fe_config", "model_name"], as_index=False).agg(
        mean6_r2=("cv_r2_mean", "mean"),
        mean6_mae=("cv_mae_mean", "mean"),
        mean6_rho=("cv_spearman_rho_mean", "mean"),
        mean6_train_r2=("train_r2_mean", "mean"),
    )
    base6 = agg6[agg6["fe_config"] == "FE0_Baseline_F_full"][["model_name", "mean6_r2", "mean6_mae", "mean6_rho"]].rename(
        columns={"mean6_r2": "base6_r2", "mean6_mae": "base6_mae", "mean6_rho": "base6_rho"}
    )
    agg6 = agg6.merge(base6, on="model_name")
    agg6["delta6_r2"] = (agg6["mean6_r2"] - agg6["base6_r2"]).round(4)
    agg6["delta6_mae_pct"] = ((agg6["base6_mae"] - agg6["mean6_mae"]) / agg6["base6_mae"] * 100.0).round(2)
    agg6["delta6_rho"] = (agg6["mean6_rho"] - agg6["base6_rho"]).round(4)
    agg6.to_csv(OUT_DIR / "fe_6metal_aggregate_comparison.csv", index=False)

    # Verify upstream SHA-256 unchanged
    hashes_after = {
        "DataSet.csv": sha256_file(RAW_PATH),
        "cleaned_soil_dataset.csv": sha256_file(CLEAN_PATH),
        "train_dev.csv": sha256_file(TRAIN_DEV_PATH),
        "test_holdout.csv": sha256_file(TEST_HOLDOUT_PATH),
    }
    assert hashes_before == hashes_after, "CRITICAL: An upstream dataset file was modified!"

    exp_cfg = {
        "stage": "Stage 10: Feature Engineering Investigation",
        "data_used": "data/splits/train_dev.csv ONLY (include_test=False)",
        "test_holdout_touched": False,
        "upstream_files_verified_unmodified": True,
        "random_state": RANDOM_STATE,
        "cv_protocol": {"method": "StratifiedKFold", "n_splits": N_SPLITS, "stratify_by": "region_cluster"},
        "xgboost_available": HAS_XGBOOST,
        "fe_configs": FE_CONFIG_DESCRIPTIONS,
        "models_evaluated": [s["model_name"] for s in specs],
        "leakage_audit": leakage_audit,
    }
    with open(OUT_DIR / "experiment_config.json", "w", encoding="utf-8") as f:
        json.dump(exp_cfg, f, indent=2)

    print("\n=== STAGE 10 COMPLETE ===")
    print("Top FE configs by 6-metal mean delta R2 across models:")
    print(agg6[agg6["fe_config"] != "FE0_Baseline_F_full"].sort_values("delta6_r2", ascending=False).head(15).to_string(index=False))
    print("\nTop FE configs by 6-metal mean MAE reduction (%):")
    print(agg6[agg6["fe_config"] != "FE0_Baseline_F_full"].sort_values("delta6_mae_pct", ascending=False).head(15).to_string(index=False))


if __name__ == "__main__":
    import sys
    main(append_missing="--append-missing" in sys.argv)
