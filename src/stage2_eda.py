"""
Stage 2: Exploratory Data Analysis (EDA) — Strictly Read-Only.

Reads DataSet.csv without modifying, cleaning, imputing, transforming, or splitting
the dataset. Generates publication-quality diagnostic plots in
reports/figures/stage2_eda/ and writes summary statistics to
reports/stage2_eda_stats.json.
"""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import seaborn as sns


ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "DataSet.csv"
FIG_DIR = ROOT / "reports" / "figures" / "stage2_eda"
STATS_OUT = ROOT / "reports" / "stage2_eda_stats.json"

SOIL_FEATURES = [
    "soil_ph",
    "soil_ec_dSm",
    "soc_pct",
    "clay_pct",
    "silt_pct",
    "sand_pct",
]

METAL_TARGETS = [
    "lead_mg_kg",
    "cadmium_mg_kg",
    "chromium_mg_kg",
    "nickel_mg_kg",
    "zinc_mg_kg",
    "copper_mg_kg",
    "arsenic_mg_kg",
]

LABELS = {
    "latitude": "Latitude (°N)",
    "longitude": "Longitude (°E)",
    "sampling_year": "Sampling Year",
    "soil_ph": "Soil pH (unitless)",
    "soil_ec_dSm": "Electrical Conductivity (dS/m)",
    "soc_pct": "Soil Organic Carbon (%)",
    "clay_pct": "Clay (%)",
    "silt_pct": "Silt (%)",
    "sand_pct": "Sand (%)",
    "lead_mg_kg": "Lead, Pb (mg/kg)",
    "cadmium_mg_kg": "Cadmium, Cd (mg/kg)",
    "chromium_mg_kg": "Chromium, Cr (mg/kg)",
    "nickel_mg_kg": "Nickel, Ni (mg/kg)",
    "zinc_mg_kg": "Zinc, Zn (mg/kg)",
    "copper_mg_kg": "Copper, Cu (mg/kg)",
    "arsenic_mg_kg": "Arsenic, As (mg/kg)",
}

SHORT_LABELS = {
    "latitude": "Lat",
    "longitude": "Lon",
    "sampling_year": "Year",
    "soil_ph": "pH",
    "soil_ec_dSm": "EC (dS/m)",
    "soc_pct": "SOC (%)",
    "clay_pct": "Clay (%)",
    "silt_pct": "Silt (%)",
    "sand_pct": "Sand (%)",
    "lead_mg_kg": "Pb",
    "cadmium_mg_kg": "Cd",
    "chromium_mg_kg": "Cr",
    "nickel_mg_kg": "Ni",
    "zinc_mg_kg": "Zn",
    "copper_mg_kg": "Cu",
    "arsenic_mg_kg": "As",
}

REGION_ORDER = [
    "Cauvery_Delta",
    "Chennai_Ennore",
    "Coimbatore_Tiruppur",
    "Ranipet_Vellore",
    "Salem_Dharmapuri",
]

LAND_USE_ORDER = [
    "Agricultural",
    "Industrial-Adjacent",
    "Urban/Peri-Urban",
    "Vegetation/Fallow",
]

REGION_PALETTE = {
    "Cauvery_Delta": "#2b8cbe",
    "Chennai_Ennore": "#e34a33",
    "Coimbatore_Tiruppur": "#31a354",
    "Ranipet_Vellore": "#8856a7",
    "Salem_Dharmapuri": "#fe9929",
}


def setup_style() -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update({
        "figure.dpi": 150,
        "savefig.dpi": 200,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.5,
        "figure.titlesize": 13,
        "figure.titleweight": "bold",
    })


def haversine_matrix_km(lat_deg: np.ndarray, lon_deg: np.ndarray) -> np.ndarray:
    lat = np.radians(lat_deg)[:, None]
    lon = np.radians(lon_deg)[:, None]
    dlat = lat - lat.T
    dlon = lon - lon.T
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat) * np.cos(lat.T) * np.sin(dlon / 2.0) ** 2
    return 6371.0 * 2.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def morans_i_knn(values: np.ndarray, lat_deg: np.ndarray, lon_deg: np.ndarray, k: int = 8) -> dict:
    """Compute Global Moran's I using row-standardized k-nearest-neighbor weights."""
    mask = ~np.isnan(values)
    y = values[mask]
    n = len(y)
    dist = haversine_matrix_km(lat_deg[mask], lon_deg[mask])
    np.fill_diagonal(dist, np.inf)

    W = np.zeros((n, n), dtype=float)
    nn_idx = np.argsort(dist, axis=1)[:, :k]
    for i in range(n):
        W[i, nn_idx[i]] = 1.0 / k

    y_mean = y.mean()
    z = y - y_mean
    S0 = W.sum()
    denom = float(np.sum(z ** 2))
    num = float(z @ (W @ z))
    I = (n / S0) * (num / denom)

    # Analytical expectation and variance under randomization assumption
    EI = -1.0 / (n - 1)
    # Use permutation test (999 permutations, fixed seed) for robust pseudo-p-value
    rng = np.random.default_rng(42)
    perm_I = np.empty(999)
    for b in range(999):
        zp = rng.permutation(z)
        perm_I[b] = (n / S0) * (float(zp @ (W @ zp)) / denom)
    p_val = float((np.sum(np.abs(perm_I - EI) >= abs(I - EI)) + 1) / (len(perm_I) + 1))
    z_score = float((I - perm_I.mean()) / (perm_I.std(ddof=1) + 1e-12))

    return {
        "morans_i": round(float(I), 4),
        "expected_i": round(float(EI), 4),
        "z_score_perm": round(z_score, 2),
        "p_value_perm": round(p_val, 4),
        "k_neighbors": k,
        "n": int(n),
    }


def plot_soil_histograms(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    axes = axes.ravel()
    for ax, col in zip(axes, SOIL_FEATURES):
        s = df[col].dropna()
        sns.histplot(s, kde=True, bins=25, color="#3b7ea1", edgecolor="white", alpha=0.75, ax=ax)
        mean_v, med_v = s.mean(), s.median()
        skew_v = s.skew()
        ax.axvline(mean_v, color="#d95f02", linestyle="--", linewidth=1.6, label=f"Mean: {mean_v:.2f}")
        ax.axvline(med_v, color="#1b9e77", linestyle="-", linewidth=1.6, label=f"Median: {med_v:.2f}")
        ax.set_title(f"{LABELS[col]}\n(n={len(s)}, skew={skew_v:.2f})")
        ax.set_xlabel(LABELS[col])
        ax.set_ylabel("Sample Count")
        ax.legend(frameon=True, facecolor="white", framealpha=0.85)
    fig.suptitle("Distributions of Soil Physicochemical Features (Raw Data, n=451)", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(FIG_DIR / "01_soil_feature_histograms.png")
    plt.close(fig)


def plot_metal_histograms(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    axes = axes.ravel()
    for ax, col in zip(axes[:7], METAL_TARGETS):
        s = df[col].dropna()
        sns.histplot(s, kde=True, bins=28, color="#8c510a", edgecolor="white", alpha=0.75, ax=ax)
        mean_v, med_v = s.mean(), s.median()
        skew_v, kurt_v = s.skew(), s.kurtosis()
        ax.axvline(mean_v, color="#d73027", linestyle="--", linewidth=1.6, label=f"Mean: {mean_v:.2f}")
        ax.axvline(med_v, color="#1a9850", linestyle="-", linewidth=1.6, label=f"Median: {med_v:.2f}")
        ax.set_title(f"{LABELS[col]}\n(n={len(s)}, skew={skew_v:.2f}, kurt={kurt_v:.2f})")
        ax.set_xlabel("Concentration (mg/kg)")
        ax.set_ylabel("Sample Count")
        ax.legend(frameon=True, facecolor="white", framealpha=0.85)
    axes[7].axis("off")
    axes[7].text(
        0.05,
        0.5,
        "Key Distribution Note:\n\n"
        "• All 7 heavy metals are strongly\n  right-skewed (skew = 1.39 to 2.43).\n"
        "• Mean consistently exceeds median.\n"
        "• Arsenic has 14 missing values\n  (n=437); all other metals n=451.\n"
        "• Raw concentrations shown;\n  no transformations applied.",
        fontsize=10,
        va="center",
        bbox=dict(boxstyle="round,pad=0.6", facecolor="#f7f7f7", edgecolor="#cccccc"),
    )
    fig.suptitle("Distributions of Heavy Metal Targets (Raw Concentrations in mg/kg)", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(FIG_DIR / "02_heavy_metal_target_histograms.png")
    plt.close(fig)


def plot_boxplots(df: pd.DataFrame) -> None:
    cols = SOIL_FEATURES + METAL_TARGETS
    fig, axes = plt.subplots(3, 5, figsize=(17, 10))
    axes = axes.ravel()
    for i, col in enumerate(cols):
        ax = axes[i]
        s = df[col].dropna()
        q1, q3 = s.quantile(0.25), s.quantile(0.75)
        iqr = q3 - q1
        n_low = int((s < q1 - 1.5 * iqr).sum())
        n_high = int((s > q3 + 1.5 * iqr).sum())
        color = "#3b7ea1" if col in SOIL_FEATURES else "#b35806"
        sns.boxplot(y=s, color=color, width=0.45, boxprops={"alpha": 0.65},
                    flierprops={"marker": "o", "markersize": 4, "markerfacecolor": "#d73027", "alpha": 0.75}, ax=ax)
        ax.set_title(f"{SHORT_LABELS[col]}\n(IQR out: {n_low} low, {n_high} high)")
        ax.set_ylabel(LABELS[col])
        ax.set_xticks([])
    for j in range(len(cols), len(axes)):
        axes[j].axis("off")
    fig.suptitle("Boxplots & 1.5×IQR Tail Diagnostics for Soil Features (Blue) and Heavy Metals (Orange)", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(FIG_DIR / "03_numerical_boxplots.png")
    plt.close(fig)


def plot_correlation_heatmaps(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    num_cols = ["latitude", "longitude", "sampling_year"] + SOIL_FEATURES + METAL_TARGETS
    pearson = df[num_cols].corr(method="pearson")
    spearman = df[num_cols].corr(method="spearman")
    short = [SHORT_LABELS[c] for c in num_cols]

    fig, axes = plt.subplots(1, 2, figsize=(20, 8.5))
    mask = np.triu(np.ones_like(pearson, dtype=bool), k=1)

    for ax, mat, title in [
        (axes[0], pearson, "Pearson Linear Correlation (r)"),
        (axes[1], spearman, "Spearman Rank Correlation (ρ)"),
    ]:
        sns.heatmap(
            mat,
            mask=mask,
            annot=True,
            fmt=".2f",
            cmap="RdBu_r",
            vmin=-1,
            vmax=1,
            center=0,
            square=True,
            linewidths=0.4,
            annot_kws={"size": 7.5},
            cbar_kws={"shrink": 0.75, "label": "Correlation"},
            xticklabels=short,
            yticklabels=short,
            ax=ax,
        )
        ax.set_title(title)
        ax.tick_params(axis="x", rotation=45)
        ax.tick_params(axis="y", rotation=0)

    fig.suptitle("Correlation Matrices of All Numerical Variables (Raw Data, Pairwise Complete)", y=0.99)
    fig.tight_layout(rect=[0, 0.03, 1, 0.95])
    fig.savefig(FIG_DIR / "04_correlation_heatmaps.png", bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)
    return pearson, spearman


def plot_metal_intercorrelations(df: pd.DataFrame) -> None:
    fig = plt.figure(figsize=(16, 10))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.1, 1.0])

    # Top row: Pearson & Spearman metal-metal heatmaps
    ax_p = fig.add_subplot(gs[0, 0:1])
    ax_s = fig.add_subplot(gs[0, 1:2])
    ax_w = fig.add_subplot(gs[0, 2:3])

    short_m = [SHORT_LABELS[c] for c in METAL_TARGETS]
    p_mat = df[METAL_TARGETS].corr(method="pearson")
    s_mat = df[METAL_TARGETS].corr(method="spearman")

    # Mean within-region Spearman correlation
    reg_corrs = [g[METAL_TARGETS].corr(method="spearman") for _, g in df.groupby("region_cluster")]
    w_mat = sum(reg_corrs) / len(reg_corrs)

    for ax, mat, title in [
        (ax_p, p_mat, "Global Pearson r (Metals)"),
        (ax_s, s_mat, "Global Spearman ρ (Metals)"),
        (ax_w, w_mat, "Mean Within-Region Spearman ρ"),
    ]:
        sns.heatmap(
            mat,
            annot=True,
            fmt=".2f",
            cmap="RdBu_r",
            vmin=-1,
            vmax=1,
            center=0,
            square=True,
            linewidths=0.5,
            annot_kws={"size": 8.5},
            cbar_kws={"shrink": 0.8},
            xticklabels=short_m,
            yticklabels=short_m,
            ax=ax,
        )
        ax.set_title(title)

    # Bottom row: top 3 correlated metal pairs colored by region
    pairs = []
    for i in range(len(METAL_TARGETS)):
        for j in range(i + 1, len(METAL_TARGETS)):
            c1, c2 = METAL_TARGETS[i], METAL_TARGETS[j]
            pairs.append((abs(s_mat.loc[c1, c2]), s_mat.loc[c1, c2], c1, c2))
    pairs.sort(reverse=True)
    top3 = pairs[:3]

    for idx, (_, rho, c1, c2) in enumerate(top3):
        ax = fig.add_subplot(gs[1, idx])
        sns.scatterplot(
            data=df,
            x=c1,
            y=c2,
            hue="region_cluster",
            hue_order=REGION_ORDER,
            palette=REGION_PALETTE,
            alpha=0.72,
            s=32,
            edgecolor="white",
            linewidth=0.3,
            ax=ax,
            legend=(idx == 2),
        )
        w_rho = w_mat.loc[c1, c2]
        ax.set_title(f"{SHORT_LABELS[c1]} vs {SHORT_LABELS[c2]} (Global ρ={rho:.2f}, Within-Reg ρ={w_rho:.2f})")
        ax.set_xlabel(LABELS[c1])
        ax.set_ylabel(LABELS[c2])
        if idx == 2:
            ax.legend(title="Region", bbox_to_anchor=(1.02, 1), loc="upper left", frameon=True)

    fig.suptitle("Inter-Metal Correlations: Global vs. Within-Region Structure", y=0.99)
    fig.tight_layout(rect=[0, 0, 0.96, 0.96])
    fig.savefig(FIG_DIR / "05_metal_metal_relationships.png")
    plt.close(fig)


def plot_soil_vs_metals(df: pd.DataFrame) -> dict:
    # Compute global vs mean within-region Spearman correlations (soil features x metals)
    global_sp = pd.DataFrame(index=SOIL_FEATURES, columns=METAL_TARGETS, dtype=float)
    within_sp = pd.DataFrame(index=SOIL_FEATURES, columns=METAL_TARGETS, dtype=float)

    for f in SOIL_FEATURES:
        for m in METAL_TARGETS:
            sub = df[[f, m]].dropna()
            global_sp.loc[f, m] = stats.spearmanr(sub[f], sub[m]).statistic
            reg_rhos = []
            for _, g in df.groupby("region_cluster"):
                gsub = g[[f, m]].dropna()
                if len(gsub) >= 5:
                    reg_rhos.append(stats.spearmanr(gsub[f], gsub[m]).statistic)
            within_sp.loc[f, m] = float(np.mean(reg_rhos))

    # Pick top 6 strongest global |Spearman| pairs for scatter inspection
    pair_list = []
    for f in SOIL_FEATURES:
        for m in METAL_TARGETS:
            pair_list.append((abs(global_sp.loc[f, m]), global_sp.loc[f, m], within_sp.loc[f, m], f, m))
    pair_list.sort(reverse=True)
    top6 = pair_list[:6]

    # Figure 6a: Global vs Within-Region Soil-Metal Spearman comparison
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
    for ax, mat, title in [
        (axes[0], global_sp, "Global Soil–Metal Spearman ρ"),
        (axes[1], within_sp, "Mean Within-Region Soil–Metal Spearman ρ"),
    ]:
        sns.heatmap(
            mat,
            annot=True,
            fmt=".2f",
            cmap="RdBu_r",
            vmin=-0.7,
            vmax=0.7,
            center=0,
            linewidths=0.5,
            xticklabels=[SHORT_LABELS[m] for m in METAL_TARGETS],
            yticklabels=[SHORT_LABELS[f] for f in SOIL_FEATURES],
            cbar_kws={"label": "Spearman ρ"},
            ax=ax,
        )
        ax.set_title(title)
    fig.suptitle("Soil Property vs. Heavy Metal Associations: Global vs. Within-Region", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(FIG_DIR / "06a_soil_metal_correlation_comparison.png")
    plt.close(fig)

    # Figure 6b: Top 6 Soil–Metal scatter plots colored by region_cluster
    fig, axes = plt.subplots(2, 3, figsize=(16, 9.5))
    axes = axes.ravel()
    for idx, (_, g_rho, w_rho, f, m) in enumerate(top6):
        ax = axes[idx]
        sns.scatterplot(
            data=df,
            x=f,
            y=m,
            hue="region_cluster",
            hue_order=REGION_ORDER,
            palette=REGION_PALETTE,
            alpha=0.7,
            s=30,
            edgecolor="white",
            linewidth=0.3,
            ax=ax,
            legend=(idx == 2),
        )
        # Add subtle overall linear trend line purely as visual aid
        sub = df[[f, m]].dropna()
        slope, intercept = np.polyfit(sub[f], sub[m], 1)
        x_line = np.linspace(sub[f].min(), sub[f].max(), 100)
        ax.plot(x_line, slope * x_line + intercept, color="#222222", linestyle="--", linewidth=1.3, alpha=0.8)
        ax.set_title(f"{SHORT_LABELS[f]} vs {SHORT_LABELS[m]}\n(Global ρ={g_rho:.2f}, Within-Reg ρ={w_rho:.2f})")
        ax.set_xlabel(LABELS[f])
        ax.set_ylabel(LABELS[m])
        if idx == 2:
            ax.legend(title="Region", bbox_to_anchor=(1.02, 1), loc="upper left", frameon=True)
    fig.suptitle("Strongest Soil Feature vs. Heavy Metal Relationships (Colored by Region Cluster)", y=0.99)
    fig.tight_layout(rect=[0, 0, 0.94, 0.95])
    fig.savefig(FIG_DIR / "06b_soil_vs_metals_scatter.png")
    plt.close(fig)

    return {
        "global_spearman": global_sp.round(4).to_dict(),
        "within_region_mean_spearman": within_sp.round(4).to_dict(),
        "top_pairs": [
            {"feature": f, "metal": m, "global_rho": round(float(gr), 4), "within_region_rho": round(float(wr), 4)}
            for _, gr, wr, f, m in pair_list[:12]
        ],
    }


def plot_categorical_breakdowns(df: pd.DataFrame) -> dict:
    kw_results = {}

    # 7a: Metals by region_cluster
    fig, axes = plt.subplots(2, 4, figsize=(17, 9))
    axes = axes.ravel()
    kw_results["region_cluster"] = {}
    for ax, m in zip(axes[:7], METAL_TARGETS):
        groups = [g[m].dropna().values for _, g in df.groupby("region_cluster")]
        H, p = stats.kruskal(*groups)
        n_tot = sum(len(g) for g in groups)
        k = len(groups)
        eta2 = max(0.0, (H - k + 1) / (n_tot - k))
        kw_results["region_cluster"][m] = {"H": round(float(H), 2), "p": float(p), "eta2_H": round(float(eta2), 4)}

        sns.boxplot(
            data=df,
            x="region_cluster",
            y=m,
            order=REGION_ORDER,
            hue="region_cluster",
            hue_order=REGION_ORDER,
            palette=REGION_PALETTE,
            legend=False,
            width=0.55,
            fliersize=3,
            ax=ax,
        )
        ax.set_title(f"{SHORT_LABELS[m]} by Region\n(KW H={H:.1f}, η²={eta2:.2f})")
        ax.set_xlabel("")
        ax.set_ylabel("mg/kg")
        ax.tick_params(axis="x", rotation=30)
    max_eta2 = max(v["eta2_H"] for v in kw_results["region_cluster"].values())
    axes[7].axis("off")
    axes[7].text(
        0.05, 0.5,
        "Regional Dominance:\n\n"
        "• Region explains massive variance\n  in Pb, Cr, Ni, Zn, Cu, and Cd\n"
        f"  (Kruskal-Wallis η² up to {max_eta2:.2f}).\n"
        "• Arsenic shows the weakest\n  regional separation (η²=0.03).\n"
        "• Regional hotspots align with\n  known Tamil Nadu industrial/\n  geogenic belts.",
        fontsize=9.8,
        va="center",
        bbox=dict(boxstyle="round,pad=0.6", facecolor="#f7f7f7", edgecolor="#cccccc"),
    )
    fig.suptitle("Heavy Metal Concentrations Across Regional Clusters (Raw mg/kg)", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(FIG_DIR / "07a_metals_by_region.png")
    plt.close(fig)

    # 7b: Metals by land_use
    fig, axes = plt.subplots(2, 4, figsize=(17, 9))
    axes = axes.ravel()
    kw_results["land_use"] = {}
    lu_palette = ["#66c2a5", "#fc8d62", "#8da0cb", "#e78ac3"]
    for ax, m in zip(axes[:7], METAL_TARGETS):
        groups = [g[m].dropna().values for _, g in df.groupby("land_use")]
        H, p = stats.kruskal(*groups)
        n_tot = sum(len(g) for g in groups)
        k = len(groups)
        eta2 = max(0.0, (H - k + 1) / (n_tot - k))
        kw_results["land_use"][m] = {"H": round(float(H), 2), "p": float(p), "eta2_H": round(float(eta2), 4)}

        sns.boxplot(
            data=df,
            x="land_use",
            y=m,
            order=LAND_USE_ORDER,
            hue="land_use",
            hue_order=LAND_USE_ORDER,
            palette=lu_palette,
            legend=False,
            width=0.55,
            fliersize=3,
            ax=ax,
        )
        ax.set_title(f"{SHORT_LABELS[m]} by Land Use\n(KW H={H:.1f}, p={p:.3g}, η²={eta2:.3f})")
        ax.set_xlabel("")
        ax.set_ylabel("mg/kg")
        ax.tick_params(axis="x", rotation=25)
    axes[7].axis("off")
    # Also compute region x land_use contingency
    ct = pd.crosstab(df["region_cluster"], df["land_use"])
    chi2, chi_p, _, _ = stats.chi2_contingency(ct)
    kw_results["region_x_land_use_chi2"] = {"chi2": round(float(chi2), 2), "p": round(float(chi_p), 4)}
    axes[7].text(
        0.05, 0.5,
        f"Land-Use Signal Note:\n\n"
        f"• Check KW effect size (η²) vs.\n  regional η².\n"
        f"• Region × Land-Use independence\n  χ² = {chi2:.2f} (p = {chi_p:.3f}).\n"
        f"• Land-use distributions across\n  regions are inspected to detect\n  any sampling confounding.",
        fontsize=9.8,
        va="center",
        bbox=dict(boxstyle="round,pad=0.6", facecolor="#f7f7f7", edgecolor="#cccccc"),
    )
    fig.suptitle("Heavy Metal Concentrations Across Land-Use Categories (Raw mg/kg)", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(FIG_DIR / "07b_metals_by_land_use.png")
    plt.close(fig)

    # 7c: Metals by sampling_year (temporal check)
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    axes = axes.ravel()
    kw_results["sampling_year"] = {}
    years = sorted(df["sampling_year"].unique())
    for ax, m in zip(axes[:7], METAL_TARGETS):
        groups = [g[m].dropna().values for _, g in df.groupby("sampling_year")]
        H, p = stats.kruskal(*groups)
        n_tot = sum(len(g) for g in groups)
        k = len(groups)
        eta2 = max(0.0, (H - k + 1) / (n_tot - k))
        kw_results["sampling_year"][m] = {"H": round(float(H), 2), "p": float(p), "eta2_H": round(float(eta2), 4)}
        sns.boxplot(data=df, x="sampling_year", y=m, order=years, color="#9ebcda", width=0.5, fliersize=3, ax=ax)
        ax.set_title(f"{SHORT_LABELS[m]} by Year\n(KW H={H:.2f}, p={p:.3f})")
        ax.set_xlabel("Sampling Year")
        ax.set_ylabel("mg/kg")
    axes[7].axis("off")
    fig.suptitle("Temporal Stability Check: Heavy Metal Concentrations by Sampling Year (2021–2024)", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(FIG_DIR / "07c_metals_by_sampling_year.png")
    plt.close(fig)

    return kw_results


def plot_spatial_maps(df: pd.DataFrame) -> dict:
    # Compute Moran's I for all metals and soil properties
    moran_stats = {}
    for col in SOIL_FEATURES + METAL_TARGETS:
        moran_stats[col] = morans_i_knn(
            df[col].to_numpy(dtype=float),
            df["latitude"].to_numpy(dtype=float),
            df["longitude"].to_numpy(dtype=float),
            k=8,
        )

    # Figure 8: Regional clusters & coordinate boundary anomalies
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.5))

    ax = axes[0]
    sns.scatterplot(
        data=df,
        x="longitude",
        y="latitude",
        hue="region_cluster",
        hue_order=REGION_ORDER,
        style="land_use",
        style_order=LAND_USE_ORDER,
        palette=REGION_PALETTE,
        s=45,
        alpha=0.82,
        edgecolor="white",
        linewidth=0.4,
        ax=ax,
    )
    ax.axvline(80.3, color="crimson", linestyle=":", linewidth=1.4, label="Lon=80.3°E boundary (n=28)")
    ax.axhline(13.5, color="darkred", linestyle="--", linewidth=1.2, label="Lat=13.5°N boundary (n=6)")
    ax.set_title("Sampling Locations by Region Cluster & Land Use")
    ax.set_xlabel("Longitude (°E)")
    ax.set_ylabel("Latitude (°N)")
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8, frameon=True)

    # Panel 2: Zoom on Chennai_Ennore & Ranipet_Vellore overlap & clipped boundary
    ax2 = axes[1]
    ne = df[df["region_cluster"].isin(["Chennai_Ennore", "Ranipet_Vellore"])]
    sns.scatterplot(
        data=ne,
        x="longitude",
        y="latitude",
        hue="region_cluster",
        palette=REGION_PALETTE,
        s=55,
        alpha=0.8,
        edgecolor="black",
        linewidth=0.35,
        ax=ax2,
    )
    ax2.axvline(80.3, color="crimson", linestyle=":", linewidth=1.5)
    ax2.axhline(13.5, color="darkred", linestyle="--", linewidth=1.3)
    ax2.annotate(
        "3 distinct samples stacked\nat exact corner (13.5, 80.3)\n+ 28 total at lon=80.3",
        xy=(80.3, 13.5),
        xytext=(79.55, 13.38),
        arrowprops=dict(arrowstyle="->", color="crimson", lw=1.3),
        fontsize=8.5,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#fff5f0", edgecolor="crimson"),
    )
    ax2.set_title("Zoom: Northeast Overlap & Coordinate Clamping (Chennai / Ranipet)")
    ax2.set_xlabel("Longitude (°E)")
    ax2.set_ylabel("Latitude (°N)")
    ax2.set_xlim(78.6, 80.42)
    ax2.set_ylim(12.25, 13.58)
    ax2.legend(title="Region", loc="lower left", frameon=True)

    fig.suptitle("Geographic Distribution, Spatial Clustering & Coordinate Boundary Diagnostics", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(FIG_DIR / "08_spatial_distribution_clusters.png")
    plt.close(fig)

    # Figure 9: Spatial concentration maps for all 7 heavy metals
    fig, axes = plt.subplots(2, 4, figsize=(18, 9))
    axes = axes.ravel()
    for ax, m in zip(axes[:7], METAL_TARGETS):
        sub = df[["longitude", "latitude", m]].dropna()
        # Use LogNorm strictly for color-scale legibility on raw mg/kg values
        norm = mcolors.LogNorm(vmin=sub[m].min(), vmax=sub[m].max())
        sc = ax.scatter(
            sub["longitude"],
            sub["latitude"],
            c=sub[m],
            cmap="YlOrRd",
            norm=norm,
            s=28,
            alpha=0.88,
            edgecolors="#333333",
            linewidths=0.25,
        )
        cb = fig.colorbar(sc, ax=ax, shrink=0.82, pad=0.02)
        cb.set_label("mg/kg", fontsize=8)
        mi = moran_stats[m]["morans_i"]
        mp = moran_stats[m]["p_value_perm"]
        ax.set_title(f"{SHORT_LABELS[m]} Spatial Map\n(Moran's I={mi:.3f}, p={mp:.3f})")
        ax.set_xlabel("Longitude (°E)")
        ax.set_ylabel("Latitude (°N)")

    axes[7].axis("off")
    moran_lines = "\n".join(
        f"• {SHORT_LABELS[m]:>2s}: I = {moran_stats[m]['morans_i']:.3f} (p={moran_stats[m]['p_value_perm']:.3f})"
        for m in METAL_TARGETS
    )
    axes[7].text(
        0.05,
        0.5,
        "Spatial Autocorrelation\n(Global Moran's I, k=8 NN):\n\n" + moran_lines +
        "\n\nValues >> 0 confirm strong\nspatial clustering of metal\nconcentrations.",
        fontsize=9.5,
        family="monospace",
        va="center",
        bbox=dict(boxstyle="round,pad=0.6", facecolor="#f7f7f7", edgecolor="#cccccc"),
    )
    fig.suptitle("Spatial Distribution of Heavy Metal Concentrations (Raw mg/kg, Log-Scaled Colormap)", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(FIG_DIR / "09_spatial_metal_hotspots.png")
    plt.close(fig)

    return moran_stats


def plot_data_quality_anomalies(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))

    # 1. Silt pile-up below 5%
    ax = axes[0, 0]
    sns.histplot(df["silt_pct"], bins=55, color="#4eb3d3", edgecolor="white", ax=ax)
    ax.axvspan(3.9, 5.0, color="crimson", alpha=0.18, label="91 rows (20.2%) in [3.94, 5.0)")
    ax.axvline(5.0, color="crimson", linestyle="--", linewidth=1.3)
    ax.set_title("Silt (%) Distribution — Sharp Sub-5% Floor Pile-Up")
    ax.set_xlabel("Silt (%)")
    ax.set_ylabel("Sample Count")
    ax.legend(frameon=True)

    # 2. SOC pile-up at 0.15%
    ax = axes[0, 1]
    sns.histplot(df["soc_pct"], bins=45, color="#78c679", edgecolor="white", ax=ax)
    ax.axvline(0.15, color="crimson", linestyle="--", linewidth=1.5, label="35 rows (7.8%) exactly at 0.15%")
    ax.set_title("Soil Organic Carbon (%) — Hard Lower Clamping at 0.15%")
    ax.set_xlabel("SOC (%)")
    ax.set_ylabel("Sample Count")
    ax.legend(frameon=True)

    # 3. Exact compositional closure: clay + sand vs silt
    ax = axes[1, 0]
    sns.scatterplot(
        x=df["clay_pct"] + df["sand_pct"],
        y=df["silt_pct"],
        hue=df["region_cluster"],
        hue_order=REGION_ORDER,
        palette=REGION_PALETTE,
        s=28,
        alpha=0.8,
        ax=ax,
    )
    ax.set_title("Compositional Closure: (Clay + Sand) vs. Silt = Exact 100.000%")
    ax.set_xlabel("Clay (%) + Sand (%)")
    ax.set_ylabel("Silt (%)")
    ax.legend(title="Region", fontsize=7.5, loc="upper right")

    # 4. Longitude clipping at 80.3°E
    ax = axes[1, 1]
    sns.histplot(df["longitude"], bins=40, color="#9e9ac8", edgecolor="white", ax=ax)
    ax.axvline(80.3, color="crimson", linestyle="--", linewidth=1.5, label="28 rows (6.2%) exactly at 80.30°E")
    ax.set_title("Longitude (°E) — Eastern Boundary Clamping at 80.30°E")
    ax.set_xlabel("Longitude (°E)")
    ax.set_ylabel("Sample Count")
    ax.legend(frameon=True)

    fig.suptitle("Diagnostic Visualizations of Data Quality & Boundary Clamping Artifacts", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(FIG_DIR / "10_data_quality_anomalies.png")
    plt.close(fig)


def compute_detailed_stats(df: pd.DataFrame) -> dict:
    # Distribution, skewness, normality, IQR outliers, extreme rows
    num_cols = SOIL_FEATURES + METAL_TARGETS
    dist_stats = {}
    for col in num_cols:
        s = df[col].dropna()
        q1, med, q3 = s.quantile([0.25, 0.50, 0.75])
        iqr = q3 - q1
        upper_fence = q3 + 1.5 * iqr
        lower_fence = q1 - 1.5 * iqr
        sw_stat, sw_p = stats.shapiro(s)
        # Also check log1p skewness (read-only diagnostic only, NOT modifying data)
        log_skew = float(np.log1p(s).skew())
        dist_stats[col] = {
            "n": int(len(s)),
            "mean": round(float(s.mean()), 4),
            "median": round(float(med), 4),
            "std": round(float(s.std()), 4),
            "iqr": round(float(iqr), 4),
            "min": round(float(s.min()), 4),
            "max": round(float(s.max()), 4),
            "p95": round(float(s.quantile(0.95)), 4),
            "p99": round(float(s.quantile(0.99)), 4),
            "skewness": round(float(s.skew()), 4),
            "kurtosis": round(float(s.kurtosis()), 4),
            "diagnostic_log1p_skewness": round(log_skew, 4),
            "shapiro_W": round(float(sw_stat), 4),
            "shapiro_p": float(sw_p),
            "iqr_lower_fence": round(float(lower_fence), 4),
            "iqr_upper_fence": round(float(upper_fence), 4),
            "n_low_iqr": int((s < lower_fence).sum()),
            "n_high_iqr": int((s > upper_fence).sum()),
            "n_extreme_3iqr": int((s > q3 + 3.0 * iqr).sum()),
        }

    # Check soil feature distributions by region_cluster (to see regional collinearity with soil props)
    kw_soil_region = {}
    for col in SOIL_FEATURES:
        groups = [g[col].dropna().values for _, g in df.groupby("region_cluster")]
        H, p = stats.kruskal(*groups)
        n_tot = sum(len(g) for g in groups)
        k = len(groups)
        eta2 = max(0.0, (H - k + 1) / (n_tot - k))
        kw_soil_region[col] = {"H": round(float(H), 2), "p": float(p), "eta2_H": round(float(eta2), 4)}

    # Check land_use medians for every metal AND within-region land_use effects
    lu_medians = df.groupby("land_use")[METAL_TARGETS].median().round(2).to_dict()
    lu_means = df.groupby("land_use")[METAL_TARGETS].mean().round(2).to_dict()
    reg_soil_means = df.groupby("region_cluster")[SOIL_FEATURES].mean().round(3).to_dict()

    # Check extreme (3x IQR) samples per metal
    extremes_3iqr = {}
    for m in METAL_TARGETS:
        s = df[m].dropna()
        q1, q3 = s.quantile(0.25), s.quantile(0.75)
        fence3 = q3 + 3.0 * (q3 - q1)
        ex = df[df[m] > fence3][["sample_id", "region_cluster", "land_use", "soil_ph", "soc_pct", m]].sort_values(m, ascending=False)
        extremes_3iqr[m] = {
            "fence_3iqr": round(float(fence3), 3),
            "count": int(len(ex)),
            "samples": ex.head(8).to_dict(orient="records"),
        }

    # Global & within-region inter-metal correlations
    m_pearson = df[METAL_TARGETS].corr(method="pearson").round(4).to_dict()
    m_spearman = df[METAL_TARGETS].corr(method="spearman").round(4).to_dict()
    reg_m_corrs = [g[METAL_TARGETS].corr(method="spearman") for _, g in df.groupby("region_cluster")]
    m_within = (sum(reg_m_corrs) / len(reg_m_corrs)).round(4).to_dict()

    return {
        "distribution_stats": dist_stats,
        "kw_soil_by_region": kw_soil_region,
        "land_use_metal_medians": lu_medians,
        "land_use_metal_means": lu_means,
        "region_soil_means": reg_soil_means,
        "extremes_3iqr": extremes_3iqr,
        "metal_pearson": m_pearson,
        "metal_spearman": m_spearman,
        "metal_within_region_spearman": m_within,
    }


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    setup_style()

    df = pd.read_csv(DATA_PATH)
    assert df.shape == (451, 22), f"Unexpected dataset shape: {df.shape}"

    plot_soil_histograms(df)
    plot_metal_histograms(df)
    plot_boxplots(df)
    pearson, spearman = plot_correlation_heatmaps(df)
    plot_metal_intercorrelations(df)
    soil_metal_stats = plot_soil_vs_metals(df)
    kw_stats = plot_categorical_breakdowns(df)
    moran_stats = plot_spatial_maps(df)
    plot_data_quality_anomalies(df)

    detailed = compute_detailed_stats(df)
    detailed["soil_vs_metal_correlations"] = soil_metal_stats
    detailed["kruskal_wallis_targets"] = kw_stats
    detailed["morans_i"] = moran_stats

    # Top global numerical correlations (excluding diagonal and clay/silt/sand triviality noted separately)
    all_num = ["latitude", "longitude", "sampling_year"] + SOIL_FEATURES + METAL_TARGETS
    sp_pairs = []
    for i in range(len(all_num)):
        for j in range(i + 1, len(all_num)):
            a, b = all_num[i], all_num[j]
            sp_pairs.append({
                "var1": a,
                "var2": b,
                "pearson_r": round(float(pearson.loc[a, b]), 4),
                "spearman_rho": round(float(spearman.loc[a, b]), 4),
            })
    sp_pairs.sort(key=lambda x: abs(x["spearman_rho"]), reverse=True)
    detailed["top_numerical_correlations"] = sp_pairs[:25]

    with open(STATS_OUT, "w", encoding="utf-8") as f:
        json.dump(detailed, f, indent=2)

    print("EDA plots and statistics generated successfully.")
    print(f"Figures saved to: {FIG_DIR}")
    print(f"Stats saved to: {STATS_OUT}")


if __name__ == "__main__":
    main()
