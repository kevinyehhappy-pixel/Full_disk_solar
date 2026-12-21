"""Hao et al. (2013 + 2015)-style statistical aggregation and chart generation
for solar-cycle Canny edge detection results.

Follows the combined parameter definitions and statistical binning of:
  - Hao, Fang & Chen (2013), Solar Physics (DOI: 10.1007/s11207-013-0285-9)
  - Hao, Fang, Cao & Chen (2015), Solar Physics (arXiv:1511.04692)

Units:
  - Area         : Mm^2  (1 Mm^2 = 10^6 km^2, foreshortening-corrected)
  - Spine length : Mm    (1 Mm   = 10^3 km, morphological skeleton arc length)
  - Latitude     : deg   (10 deg bands from -90 to +90 deg)
  - Tilt angle   : deg   (10 deg bins from -90 to +90 deg vs. solar equator)

Outputs (written into `output_dir`):
  - monthly_aggregates.csv
  - 01_solar_cycle_timeseries.png
  - 02_area_and_spine_distributions.png
  - 03_butterfly_diagram.png
  - 04_hemispheric_asymmetry.png
  - 05_latitude_distribution_10deg.png
  - 06_tilt_angle_distribution_10deg.png
  - 07_near_region_stats.png
"""

from __future__ import annotations

import argparse
import os
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


_DPI = 200
_COLOR_FIL = "#1f9d55"      # green
_COLOR_SPOT = "#d64545"     # red
_COLOR_FIL_NEAR = "#0ea5a4" # teal
_COLOR_SPOT_NEAR = "#d97706"# amber
_COLOR_NORTH = "#2563eb"    # blue
_COLOR_SOUTH = "#e11d48"    # rose


def _style_axes(ax: plt.Axes) -> None:
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.45)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _ensure_mm_columns(frames: pd.DataFrame, features: pd.DataFrame) -> None:
    """Backfill Mm^2 / Mm columns gracefully if reading older CSVs."""
    if not frames.empty:
        if "fil_area_mm2" not in frames.columns:
            if "fil_area_km2" in frames.columns:
                frames["fil_area_mm2"] = frames["fil_area_km2"].fillna(0.0) / 1e6
            else:
                frames["fil_area_mm2"] = 0.0
        if "spot_area_mm2" not in frames.columns:
            if "spot_area_km2" in frames.columns:
                frames["spot_area_mm2"] = frames["spot_area_km2"].fillna(0.0) / 1e6
            else:
                frames["spot_area_mm2"] = 0.0

    if not features.empty:
        if "area_mm2" not in features.columns:
            if "area_km2" in features.columns:
                features["area_mm2"] = features["area_km2"].fillna(0.0) / 1e6
            else:
                features["area_mm2"] = 0.0
        if "spine_length_mm" not in features.columns:
            features["spine_length_mm"] = np.nan
        if "tilt_angle_deg" not in features.columns:
            features["tilt_angle_deg"] = np.nan


def _load_data(
    frame_csv: str,
    features_csv: str,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    frames = pd.read_csv(frame_csv)
    if os.path.isfile(features_csv) and os.path.getsize(features_csv) > 0:
        features = pd.read_csv(features_csv)
    else:
        features = pd.DataFrame()

    _ensure_mm_columns(frames, features)

    if not frames.empty and "obs_datetime" in frames.columns:
        frames["obs_dt"] = pd.to_datetime(frames["obs_datetime"], errors="coerce")
        frames = frames.sort_values("obs_dt").reset_index(drop=True)
        frames["year_month"] = frames["obs_dt"].dt.to_period("M").astype(str)
        frames["month_dt"] = frames["obs_dt"].dt.to_period("M").dt.to_timestamp()

    if not features.empty and "obs_datetime" in features.columns:
        features["obs_dt"] = pd.to_datetime(features["obs_datetime"], errors="coerce")
        features = features.sort_values("obs_dt").reset_index(drop=True)
        features["year_month"] = features["obs_dt"].dt.to_period("M").astype(str)
        features["month_dt"] = features["obs_dt"].dt.to_period("M").dt.to_timestamp()

    return frames, features


def _compute_monthly_aggregates(
    frames: pd.DataFrame,
    features: pd.DataFrame,
) -> pd.DataFrame:
    if frames.empty or "month_dt" not in frames.columns:
        return pd.DataFrame()

    valid_frames = frames.dropna(subset=["month_dt"]).copy()
    if valid_frames.empty:
        return pd.DataFrame()

    agg_spec: Dict[str, tuple] = {
        "n_frames": ("file_id", "count"),
        "fil_count_mean": ("fil_count", "mean"),
        "fil_area_mm2_mean": ("fil_area_mm2", "mean"),
        "fil_area_sph_px_mean": ("fil_area_sph_px", "mean"),
        "fil_near_frac_mean": ("fil_near_frac_of_disk", "mean"),
        "fil_contrast_near_vs_far_mean": ("fil_contrast_near_vs_far", "mean"),
        "spot_count_mean": ("spot_count", "mean"),
        "spot_area_mm2_mean": ("spot_area_mm2", "mean"),
        "spot_area_sph_px_mean": ("spot_area_sph_px", "mean"),
        "spot_near_frac_mean": ("spot_near_frac_of_disk", "mean"),
        "spot_contrast_near_vs_far_mean": ("spot_contrast_near_vs_far", "mean"),
    }
    monthly = valid_frames.groupby(["year_month", "month_dt"], as_index=False).agg(**agg_spec)
    monthly = monthly.sort_values("month_dt").reset_index(drop=True)

    if not features.empty and "helio_lat_deg" in features.columns:
        vf = features.dropna(subset=["month_dt", "helio_lat_deg"]).copy()
        for kind, prefix in (("filament", "fil"), ("sunspot", "spot")):
            sub = vf[vf["kind"] == kind]
            if sub.empty:
                monthly[f"{prefix}_north_count"] = 0
                monthly[f"{prefix}_south_count"] = 0
                monthly[f"{prefix}_north_area_mm2"] = 0.0
                monthly[f"{prefix}_south_area_mm2"] = 0.0
                monthly[f"{prefix}_asym_count"] = np.nan
                monthly[f"{prefix}_asym_area"] = np.nan
                monthly[f"{prefix}_cum_north_count"] = 0
                monthly[f"{prefix}_cum_south_count"] = 0
                monthly[f"{prefix}_cum_asym_count"] = np.nan
                monthly[f"{prefix}_mean_abs_lat_deg"] = np.nan
                monthly[f"{prefix}_mean_spine_mm"] = np.nan
                continue

            sub_n = sub[sub["helio_lat_deg"] >= 0]
            sub_s = sub[sub["helio_lat_deg"] < 0]

            g_n = sub_n.groupby("year_month").agg(
                n_cnt=("feature_id", "count"),
                n_area=("area_mm2", "sum"),
            )
            g_s = sub_s.groupby("year_month").agg(
                s_cnt=("feature_id", "count"),
                s_area=("area_mm2", "sum"),
            )
            g_lat = sub.groupby("year_month")["helio_lat_deg"].apply(lambda s: np.mean(np.abs(s)))
            g_sp = sub.groupby("year_month")["spine_length_mm"].mean()

            monthly[f"{prefix}_north_count"] = monthly["year_month"].map(g_n["n_cnt"]).fillna(0).astype(int)
            monthly[f"{prefix}_south_count"] = monthly["year_month"].map(g_s["s_cnt"]).fillna(0).astype(int)
            monthly[f"{prefix}_north_area_mm2"] = monthly["year_month"].map(g_n["n_area"]).fillna(0.0)
            monthly[f"{prefix}_south_area_mm2"] = monthly["year_month"].map(g_s["s_area"]).fillna(0.0)
            monthly[f"{prefix}_mean_abs_lat_deg"] = monthly["year_month"].map(g_lat)
            monthly[f"{prefix}_mean_spine_mm"] = monthly["year_month"].map(g_sp)

            denom_c = monthly[f"{prefix}_north_count"] + monthly[f"{prefix}_south_count"]
            monthly[f"{prefix}_asym_count"] = np.where(
                denom_c > 0,
                (monthly[f"{prefix}_north_count"] - monthly[f"{prefix}_south_count"]) / denom_c,
                np.nan,
            )
            denom_a = monthly[f"{prefix}_north_area_mm2"] + monthly[f"{prefix}_south_area_mm2"]
            monthly[f"{prefix}_asym_area"] = np.where(
                denom_a > 0,
                (monthly[f"{prefix}_north_area_mm2"] - monthly[f"{prefix}_south_area_mm2"]) / denom_a,
                np.nan,
            )

            cum_n = monthly[f"{prefix}_north_count"].cumsum()
            cum_s = monthly[f"{prefix}_south_count"].cumsum()
            cum_d = cum_n + cum_s
            monthly[f"{prefix}_cum_north_count"] = cum_n
            monthly[f"{prefix}_cum_south_count"] = cum_s
            monthly[f"{prefix}_cum_asym_count"] = np.where(cum_d > 0, (cum_n - cum_s) / cum_d, np.nan)

    return monthly


def _plot_timeseries(
    frames: pd.DataFrame,
    monthly: pd.DataFrame,
    out_path: str,
) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(12, 7.5), sharex=True)
    fig.suptitle("Solar Cycle Evolution — Filaments & Sunspots (Hao 2013/2015 Style)", fontsize=14, fontweight="bold")

    vf = frames.dropna(subset=["obs_dt"]) if "obs_dt" in frames.columns else pd.DataFrame()
    has_mm2 = not vf.empty and (vf["fil_area_mm2"].fillna(0).max() > 0 or vf["spot_area_mm2"].fillna(0).max() > 0)

    ax = axes[0]
    _style_axes(ax)
    if not vf.empty:
        ax.scatter(vf["obs_dt"], vf["fil_count"], s=12, alpha=0.22, color=_COLOR_FIL, label="_nolegend_")
        ax.scatter(vf["obs_dt"], vf["spot_count"], s=12, alpha=0.22, color=_COLOR_SPOT, label="_nolegend_")
    if not monthly.empty:
        ax.plot(monthly["month_dt"], monthly["fil_count_mean"], "-o", markersize=3.5, lw=1.8, color=_COLOR_FIL, label="Filaments (monthly mean)")
        ax.plot(monthly["month_dt"], monthly["spot_count_mean"], "-s", markersize=3.5, lw=1.8, color=_COLOR_SPOT, label="Sunspots (monthly mean)")
    ax.set_ylabel("Feature Count / Frame")
    ax.set_title("Monthly Mean Feature Counts")
    ax.legend(loc="upper right", frameon=True)

    ax = axes[1]
    _style_axes(ax)
    fil_col = "fil_area_mm2" if has_mm2 else "fil_area_sph_px"
    spot_col = "spot_area_mm2" if has_mm2 else "spot_area_sph_px"
    m_fil_col = "fil_area_mm2_mean" if has_mm2 else "fil_area_sph_px_mean"
    m_spot_col = "spot_area_mm2_mean" if has_mm2 else "spot_area_sph_px_mean"
    ylabel = "Corrected Area (Mm²)" if has_mm2 else "Corrected Area (sph. px)"

    if not vf.empty:
        ax.scatter(vf["obs_dt"], vf[fil_col], s=12, alpha=0.22, color=_COLOR_FIL, label="_nolegend_")
        ax.scatter(vf["obs_dt"], vf[spot_col], s=12, alpha=0.22, color=_COLOR_SPOT, label="_nolegend_")
    if not monthly.empty:
        ax.plot(monthly["month_dt"], monthly[m_fil_col], "-o", markersize=3.5, lw=1.8, color=_COLOR_FIL, label="Filaments (monthly mean)")
        ax.plot(monthly["month_dt"], monthly[m_spot_col], "-s", markersize=3.5, lw=1.8, color=_COLOR_SPOT, label="Sunspots (monthly mean)")
    ax.set_ylabel(ylabel)
    ax.set_xlabel("Observation Date")
    ax.set_title("Foreshortening-Corrected Total Area")
    ax.legend(loc="upper right", frameon=True)

    ax.xaxis.set_major_locator(mdates.AutoDateLocator())
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(ax.xaxis.get_major_locator()))

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=_DPI)
    plt.close(fig)


def _plot_area_and_spine_distributions(features: pd.DataFrame, out_path: str) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.2))
    fig.suptitle("Area (Mm²) & Spine Length (Mm) Distributions", fontsize=14, fontweight="bold")

    has_mm2 = not features.empty and features["area_mm2"].fillna(0).max() > 0
    area_col = "area_mm2" if has_mm2 else "area_sph_corr_px"
    area_unit = "Mm²" if has_mm2 else "sph. px"

    has_sp_mm = not features.empty and features["spine_length_mm"].fillna(0).max() > 0
    sp_col = "spine_length_mm" if has_sp_mm else "spine_length_px"
    sp_unit = "Mm" if has_sp_mm else "px"

    for col_idx, (kind, color, title) in enumerate((
        ("filament", _COLOR_FIL, "Filaments"),
        ("sunspot", _COLOR_SPOT, "Sunspots"),
    )):
        # Top row: log10(Area)
        ax_a = axes[0, col_idx]
        _style_axes(ax_a)
        sub = features[features["kind"] == kind] if (not features.empty and "kind" in features.columns) else pd.DataFrame()
        vals_a = sub[area_col].dropna() if (not sub.empty and area_col in sub.columns) else pd.Series(dtype=float)
        vals_a = vals_a[vals_a > 0]
        if vals_a.empty:
            ax_a.text(0.5, 0.5, f"No {kind} area data", ha="center", va="center", transform=ax_a.transAxes)
            ax_a.set_title(f"{title} — Area")
        else:
            log_a = np.log10(vals_a.to_numpy())
            bins = np.linspace(log_a.min(), log_a.max() + 0.05, 28)
            ax_a.hist(log_a, bins=bins, color=color, alpha=0.72, edgecolor="white", linewidth=0.6)
            p50 = float(np.percentile(vals_a, 50))
            p90 = float(np.percentile(vals_a, 90))
            ax_a.axvline(np.log10(p50), color="#111827", linestyle="--", lw=1.3, label=f"Median: {p50:.1f} {area_unit}")
            ax_a.axvline(np.log10(p90), color="#4b5563", linestyle=":", lw=1.3, label=f"P90: {p90:.1f} {area_unit}")
            ax_a.set_xlabel(f"log₁₀(Area [{area_unit}])")
            ax_a.set_ylabel("Count")
            ax_a.set_title(f"{title} — Area (n={len(vals_a):,})")
            ax_a.legend(loc="upper right", frameon=True, fontsize=8.5)

        # Bottom row: Spine length
        ax_s = axes[1, col_idx]
        _style_axes(ax_s)
        vals_s = sub[sp_col].dropna() if (not sub.empty and sp_col in sub.columns) else pd.Series(dtype=float)
        vals_s = vals_s[vals_s > 0]
        if vals_s.empty:
            ax_s.text(0.5, 0.5, f"No {kind} spine data", ha="center", va="center", transform=ax_s.transAxes)
            ax_s.set_title(f"{title} — Spine Length")
        else:
            s_arr = vals_s.to_numpy()
            bins = np.linspace(0.0, s_arr.max() * 1.03, 28)
            ax_s.hist(s_arr, bins=bins, color=color, alpha=0.68, edgecolor="white", linewidth=0.6)
            p50 = float(np.percentile(s_arr, 50))
            p90 = float(np.percentile(s_arr, 90))
            ax_s.axvline(p50, color="#111827", linestyle="--", lw=1.3, label=f"Median: {p50:.1f} {sp_unit}")
            ax_s.axvline(p90, color="#4b5563", linestyle=":", lw=1.3, label=f"P90: {p90:.1f} {sp_unit}")
            ax_s.set_xlabel(f"Spine Length ({sp_unit})")
            ax_s.set_ylabel("Count")
            ax_s.set_title(f"{title} — Spine Length (n={len(vals_s):,})")
            ax_s.legend(loc="upper right", frameon=True, fontsize=8.5)

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=_DPI)
    plt.close(fig)


def _plot_butterfly(features: pd.DataFrame, out_path: str) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(12.5, 7.6), sharex=True, sharey=True)
    fig.suptitle("Heliographic Latitude–Time Diagram (Butterfly Distribution)", fontsize=14, fontweight="bold")

    has_lat = not features.empty and "helio_lat_deg" in features.columns and "obs_dt" in features.columns
    for ax, kind, color, title in (
        (axes[0], "filament", _COLOR_FIL, "Filaments"),
        (axes[1], "sunspot", _COLOR_SPOT, "Sunspots"),
    ):
        _style_axes(ax)
        ax.axhline(0, color="#374151", lw=0.9, linestyle="-", alpha=0.7)
        for guide in (-60, -30, 30, 60):
            ax.axhline(guide, color="#9ca3af", lw=0.6, linestyle=":", alpha=0.5)

        if not has_lat:
            ax.text(0.5, 0.5, "No latitude data available", ha="center", va="center", transform=ax.transAxes)
            ax.set_title(title)
            continue

        sub = features[(features["kind"] == kind)].dropna(subset=["obs_dt", "helio_lat_deg"])
        if sub.empty:
            ax.text(0.5, 0.5, f"No {kind}s detected", ha="center", va="center", transform=ax.transAxes)
            ax.set_title(title)
            continue

        area = sub["area_sph_corr_px"].fillna(1.0).clip(lower=1.0).to_numpy()
        sizes = np.clip(12.0 * np.sqrt(area / max(np.median(area), 1.0)), 6.0, 90.0)
        ax.scatter(
            sub["obs_dt"],
            sub["helio_lat_deg"],
            s=sizes,
            color=color,
            alpha=0.45,
            edgecolors="none",
        )
        ax.set_ylabel("Heliographic Latitude (deg)")
        ax.set_ylim(-90, 90)
        ax.set_title(f"{title} (n={len(sub):,}; marker size ∝ √area)")

    axes[1].set_xlabel("Observation Date")
    axes[1].xaxis.set_major_locator(mdates.AutoDateLocator())
    axes[1].xaxis.set_major_formatter(mdates.ConciseDateFormatter(axes[1].xaxis.get_major_locator()))

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, dpi=_DPI)
    plt.close(fig)


def _plot_hemispheric_asymmetry(monthly: pd.DataFrame, out_path: str) -> None:
    fig, axes = plt.subplots(3, 2, figsize=(13.2, 9.6), sharex=True)
    fig.suptitle("North–South Hemispheric Asymmetry (Monthly & Cumulative)", fontsize=14, fontweight="bold")

    if monthly.empty or "fil_north_count" not in monthly.columns:
        for ax in axes.ravel():
            _style_axes(ax)
            ax.text(0.5, 0.5, "Insufficient latitude data", ha="center", va="center", transform=ax.transAxes)
        fig.tight_layout(rect=[0, 0, 1, 0.95])
        fig.savefig(out_path, dpi=_DPI)
        plt.close(fig)
        return

    dt_x = monthly["month_dt"]
    for col_idx, (prefix, title) in enumerate((("fil", "Filaments"), ("spot", "Sunspots"))):
        # Row 0: North vs South counts
        ax_top = axes[0, col_idx]
        _style_axes(ax_top)
        ax_top.plot(dt_x, monthly[f"{prefix}_north_count"], "-o", ms=3, lw=1.6, color=_COLOR_NORTH, label="North (lat ≥ 0°)")
        ax_top.plot(dt_x, monthly[f"{prefix}_south_count"], "-s", ms=3, lw=1.6, color=_COLOR_SOUTH, label="South (lat < 0°)")
        ax_top.set_title(f"{title} — Monthly Count by Hemisphere")
        ax_top.set_ylabel("Count")
        ax_top.legend(loc="upper right", frameon=True, fontsize=8.5)

        # Row 1: Monthly normalized asymmetry index
        ax_mid = axes[1, col_idx]
        _style_axes(ax_mid)
        ax_mid.axhline(0, color="#111827", lw=0.9, linestyle="--", alpha=0.7)
        ax_mid.plot(dt_x, monthly[f"{prefix}_asym_count"], "-o", ms=3, lw=1.4, color="#6d28d9", label="Count (N−S)/(N+S)")
        ax_mid.plot(dt_x, monthly[f"{prefix}_asym_area"], "-^", ms=3, lw=1.4, color="#0d9488", alpha=0.85, label="Area (N−S)/(N+S)")
        ax_mid.set_ylim(-1.1, 1.1)
        ax_mid.set_ylabel("Monthly Index")
        ax_mid.set_title(f"{title} — Monthly Normalized Asymmetry")
        ax_mid.legend(loc="lower right", frameon=True, fontsize=8.5)

        # Row 2: Cumulative N-S asymmetry index (Hao et al. 2013/2015)
        ax_bot = axes[2, col_idx]
        _style_axes(ax_bot)
        ax_bot.axhline(0, color="#111827", lw=0.9, linestyle="--", alpha=0.7)
        ax_bot.plot(dt_x, monthly[f"{prefix}_cum_asym_count"], "-o", ms=3, lw=1.8, color="#b45309", label="Cumulative (N−S)/(N+S)")
        ax_bot.set_ylim(-1.1, 1.1)
        ax_bot.set_ylabel("Cumulative Index")
        ax_bot.set_xlabel("Month")
        ax_bot.set_title(f"{title} — Cumulative N–S Asymmetry")
        ax_bot.legend(loc="lower right", frameon=True, fontsize=8.5)

    for ax in (axes[2, 0], axes[2, 1]):
        ax.xaxis.set_major_locator(mdates.AutoDateLocator())
        ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(ax.xaxis.get_major_locator()))

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, dpi=_DPI)
    plt.close(fig)


def _plot_latitude_bands_10deg(features: pd.DataFrame, out_path: str) -> None:
    """Hao-style 10-degree heliographic latitude band distribution."""
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.0), sharex=True)
    fig.suptitle("Heliographic Latitude Distribution (10° Bands)", fontsize=14, fontweight="bold")

    edges = np.arange(-90, 91, 10)
    centers = edges[:-1] + 5.0

    for col_idx, (kind, color, title) in enumerate((
        ("filament", _COLOR_FIL, "Filaments"),
        ("sunspot", _COLOR_SPOT, "Sunspots"),
    )):
        ax_c = axes[0, col_idx]
        ax_a = axes[1, col_idx]
        _style_axes(ax_c)
        _style_axes(ax_a)
        ax_c.axvline(0, color="#374151", lw=0.8, linestyle="--", alpha=0.6)
        ax_a.axvline(0, color="#374151", lw=0.8, linestyle="--", alpha=0.6)

        sub = features[(features["kind"] == kind)].dropna(subset=["helio_lat_deg"]) if (not features.empty and "helio_lat_deg" in features.columns) else pd.DataFrame()
        if sub.empty:
            ax_c.text(0.5, 0.5, f"No {kind} latitude data", ha="center", va="center", transform=ax_c.transAxes)
            ax_a.text(0.5, 0.5, f"No {kind} latitude data", ha="center", va="center", transform=ax_a.transAxes)
            ax_c.set_title(f"{title} — Count per 10° Band")
            ax_a.set_title(f"{title} — Mean Area per 10° Band")
            continue

        lats = sub["helio_lat_deg"].to_numpy()
        areas = sub["area_mm2"].fillna(0.0).to_numpy()
        counts, _ = np.histogram(lats, bins=edges)
        mean_area = np.zeros(len(centers), dtype=np.float64)
        for i in range(len(centers)):
            m = (lats >= edges[i]) & (lats < edges[i + 1] if i < len(centers) - 1 else lats <= edges[i + 1])
            if np.any(m):
                mean_area[i] = float(np.mean(areas[m]))

        ax_c.bar(centers, counts, width=8.6, color=color, alpha=0.75, edgecolor="white", linewidth=0.5)
        ax_c.set_ylabel("Count")
        ax_c.set_title(f"{title} — Count per 10° Band (n={len(sub):,})")

        ax_a.bar(centers, mean_area, width=8.6, color=color, alpha=0.58, edgecolor="white", linewidth=0.5)
        ax_a.set_ylabel("Mean Area (Mm²)")
        ax_a.set_xlabel("Heliographic Latitude (deg)")
        ax_a.set_title(f"{title} — Mean Area per 10° Band")
        ax_a.set_xlim(-92, 92)
        ax_a.set_xticks(np.arange(-90, 91, 30))

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=_DPI)
    plt.close(fig)


def _plot_tilt_angle_10deg(features: pd.DataFrame, out_path: str) -> None:
    """Hao-style 10-degree tilt angle distribution split by hemisphere."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.4), sharex=True)
    fig.suptitle("Tilt Angle Distribution Relative to Solar Equator (10° Bins)", fontsize=14, fontweight="bold")

    edges = np.arange(-90, 91, 10)
    centers = edges[:-1] + 5.0

    for ax, kind, title in (
        (axes[0], "filament", "Filaments"),
        (axes[1], "sunspot", "Sunspots"),
    ):
        _style_axes(ax)
        ax.axvline(0, color="#374151", lw=0.8, linestyle="--", alpha=0.6)
        has_cols = (not features.empty) and ("tilt_angle_deg" in features.columns) and ("helio_lat_deg" in features.columns)
        if not has_cols:
            ax.text(0.5, 0.5, "No tilt angle data", ha="center", va="center", transform=ax.transAxes)
            ax.set_title(title)
            continue

        sub = features[features["kind"] == kind].dropna(subset=["tilt_angle_deg", "helio_lat_deg"])
        if sub.empty:
            ax.text(0.5, 0.5, f"No {kind} tilt data", ha="center", va="center", transform=ax.transAxes)
            ax.set_title(title)
            continue

        n_vals = sub.loc[sub["helio_lat_deg"] >= 0, "tilt_angle_deg"].to_numpy()
        s_vals = sub.loc[sub["helio_lat_deg"] < 0, "tilt_angle_deg"].to_numpy()
        n_hist, _ = np.histogram(n_vals, bins=edges)
        s_hist, _ = np.histogram(s_vals, bins=edges)

        ax.bar(centers - 2.1, n_hist, width=4.0, color=_COLOR_NORTH, alpha=0.78, label=f"North (n={len(n_vals):,})")
        ax.bar(centers + 2.1, s_hist, width=4.0, color=_COLOR_SOUTH, alpha=0.78, label=f"South (n={len(s_vals):,})")
        ax.set_xlabel("Tilt Angle (deg; 0° = E–W equator)")
        ax.set_ylabel("Count")
        ax.set_xlim(-92, 92)
        ax.set_xticks(np.arange(-90, 91, 30))
        ax.set_title(f"{title} — Tilt Angle by Hemisphere")
        ax.legend(loc="upper right", frameon=True, fontsize=8.5)

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_path, dpi=_DPI)
    plt.close(fig)


def _plot_near_region_stats(
    frames: pd.DataFrame,
    monthly: pd.DataFrame,
    out_path: str,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.4))
    fig.suptitle("Near-Structure Region Statistics", fontsize=14, fontweight="bold")

    ax = axes[0]
    _style_axes(ax)
    vf = frames.dropna(subset=["obs_dt"]) if "obs_dt" in frames.columns else pd.DataFrame()
    if not vf.empty:
        ax.scatter(vf["obs_dt"], vf["fil_near_frac_of_disk"] * 100.0, s=12, alpha=0.22, color=_COLOR_FIL_NEAR)
        ax.scatter(vf["obs_dt"], vf["spot_near_frac_of_disk"] * 100.0, s=12, alpha=0.22, color=_COLOR_SPOT_NEAR)
    if not monthly.empty:
        ax.plot(monthly["month_dt"], monthly["fil_near_frac_mean"] * 100.0, "-o", ms=3.5, lw=1.8, color=_COLOR_FIL_NEAR, label="Near filaments")
        ax.plot(monthly["month_dt"], monthly["spot_near_frac_mean"] * 100.0, "-s", ms=3.5, lw=1.8, color=_COLOR_SPOT_NEAR, label="Near sunspots")
    ax.set_ylabel("Near-Region Area (% of usable disk)")
    ax.set_xlabel("Observation Date")
    ax.set_title("Near-Structure Coverage Over Time")
    ax.legend(loc="upper right", frameon=True)
    ax.xaxis.set_major_locator(mdates.AutoDateLocator())
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(ax.xaxis.get_major_locator()))

    ax = axes[1]
    _style_axes(ax)
    labels: List[str] = []
    data: List[np.ndarray] = []
    colors: List[str] = []
    for col, label, color in (
        ("fil_contrast_near_vs_far", "Fil Near − Far", _COLOR_FIL_NEAR),
        ("fil_contrast_near_vs_struct", "Fil Near − Core", _COLOR_FIL),
        ("spot_contrast_near_vs_far", "Spot Near − Far", _COLOR_SPOT_NEAR),
        ("spot_contrast_near_vs_struct", "Spot Near − Core", _COLOR_SPOT),
    ):
        if col in frames.columns:
            arr = frames[col].dropna().to_numpy(dtype=np.float64)
            if arr.size > 0:
                labels.append(label)
                data.append(arr)
                colors.append(color)

    if data:
        ax.axhline(0, color="#374151", lw=0.9, linestyle="--", alpha=0.7)
        bp = ax.boxplot(data, tick_labels=labels, patch_artist=True, showfliers=False)
        for patch, c in zip(bp["boxes"], colors):
            patch.set_facecolor(c)
            patch.set_alpha(0.65)
        ax.set_ylabel("Relative Intensity Difference (I / I_bg)")
        ax.set_title("Intensity Contrast Distribution Across Frames")
        ax.tick_params(axis="x", rotation=12)
    else:
        ax.text(0.5, 0.5, "No near-region contrast data", ha="center", va="center", transform=ax.transAxes)
        ax.set_title("Intensity Contrast Distribution")

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_path, dpi=_DPI)
    plt.close(fig)


def generate_all_stats_and_plots(
    frame_csv: str,
    features_csv: str,
    output_dir: str,
) -> Dict[str, str]:
    """Compute monthly aggregates and save all 7 Hao-style PNG charts."""
    os.makedirs(output_dir, exist_ok=True)
    frames, features = _load_data(frame_csv, features_csv)
    monthly = _compute_monthly_aggregates(frames, features)

    outputs: Dict[str, str] = {}
    monthly_csv = os.path.join(output_dir, "monthly_aggregates.csv")
    if not monthly.empty:
        save_df = monthly.drop(columns=["month_dt"], errors="ignore")
        save_df.to_csv(monthly_csv, index=False, encoding="utf-8")
        outputs["monthly_aggregates_csv"] = monthly_csv

    p1 = os.path.join(output_dir, "01_solar_cycle_timeseries.png")
    _plot_timeseries(frames, monthly, p1)
    outputs["timeseries_png"] = p1

    p2 = os.path.join(output_dir, "02_area_and_spine_distributions.png")
    _plot_area_and_spine_distributions(features, p2)
    outputs["area_spine_png"] = p2

    p3 = os.path.join(output_dir, "03_butterfly_diagram.png")
    _plot_butterfly(features, p3)
    outputs["butterfly_png"] = p3

    p4 = os.path.join(output_dir, "04_hemispheric_asymmetry.png")
    _plot_hemispheric_asymmetry(monthly, p4)
    outputs["asymmetry_png"] = p4

    p5 = os.path.join(output_dir, "05_latitude_distribution_10deg.png")
    _plot_latitude_bands_10deg(features, p5)
    outputs["latitude_bands_png"] = p5

    p6 = os.path.join(output_dir, "06_tilt_angle_distribution_10deg.png")
    _plot_tilt_angle_10deg(features, p6)
    outputs["tilt_angle_png"] = p6

    p7 = os.path.join(output_dir, "07_near_region_stats.png")
    _plot_near_region_stats(frames, monthly, p7)
    outputs["near_region_stats_png"] = p7

    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate Hao (2013/2015)-style solar-cycle statistics CSV and 7 PNG charts."
    )
    parser.add_argument("--frame-csv", required=True, help="Path to frame_summary.csv")
    parser.add_argument("--features-csv", required=True, help="Path to features_catalog.csv")
    parser.add_argument("--output-dir", required=True, help="Directory to write charts & monthly CSV")
    args = parser.parse_args()

    out = generate_all_stats_and_plots(args.frame_csv, args.features_csv, args.output_dir)
    for k, v in out.items():
        print(f"Saved {k}: {v}")


if __name__ == "__main__":
    main()
