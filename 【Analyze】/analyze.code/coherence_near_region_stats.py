"""Statistical aggregation and plotting for the CLAHE + Structure Tensor
near-structure coherence pipeline.

Produces:
- `aggregate_region_coherence.csv`: pooled and frame-averaged statistics per zone
- 5 publication-ready PNG charts (200 DPI):
    01_high_coherence_rate_by_zone.png
    02_high_coherence_share_by_zone.png
    03_low_coherence_rate_and_share.png
    04_coherence_distribution_by_zone.png
    05_coherence_near_region_timeseries.png
"""

from __future__ import annotations

import os
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ZONE_ORDER = [
    "filament",
    "near_filament",
    "sunspot",
    "near_sunspot",
    "quiet_sun",
]

ZONE_LABELS = {
    "filament": "Filament",
    "near_filament": "Near Filament",
    "sunspot": "Sunspot",
    "near_sunspot": "Near Sunspot",
    "quiet_sun": "Quiet Sun",
}

ZONE_COLORS = {
    "filament": "#1f8a5b",
    "near_filament": "#6ec29a",
    "sunspot": "#c8463e",
    "near_sunspot": "#e5988a",
    "quiet_sun": "#6c7a89",
}

CHART_FILES = [
    "01_high_coherence_rate_by_zone.png",
    "02_high_coherence_share_by_zone.png",
    "03_low_coherence_rate_and_share.png",
    "04_coherence_distribution_by_zone.png",
    "05_coherence_near_region_timeseries.png",
]


def _style_axes(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.35, linewidth=0.7)
    ax.set_axisbelow(True)


def _compute_aggregate_table(region_df: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict] = []
    for zone in ZONE_ORDER:
        sub = region_df[region_df["category"] == zone].copy()
        if sub.empty:
            continue
        valid = sub[sub["patch_count"] > 0]
        total_patches = int(sub["patch_count"].sum())
        total_high = int(sub["high_coherence_count"].sum())
        total_low = int(sub["low_coherence_count"].sum())
        all_high_total = int(region_df["high_coherence_count"].sum())
        all_low_total = int(region_df["low_coherence_count"].sum())

        pooled_high_rate = (100.0 * total_high / total_patches) if total_patches > 0 else 0.0
        pooled_low_rate = (100.0 * total_low / total_patches) if total_patches > 0 else 0.0
        pooled_high_share = (100.0 * total_high / all_high_total) if all_high_total > 0 else 0.0
        pooled_low_share = (100.0 * total_low / all_low_total) if all_low_total > 0 else 0.0

        rows.append({
            "category": zone,
            "frames_with_zone": int(len(valid)),
            "total_patch_count": total_patches,
            "total_high_coherence_count": total_high,
            "total_low_coherence_count": total_low,
            "pooled_high_rate_within_pct": round(pooled_high_rate, 4),
            "pooled_share_of_all_high_pct": round(pooled_high_share, 4),
            "pooled_low_rate_within_pct": round(pooled_low_rate, 4),
            "pooled_share_of_all_low_pct": round(pooled_low_share, 4),
            "mean_frame_high_rate_pct": round(float(valid["high_coherence_rate_within_region_pct"].mean()), 4) if not valid.empty else 0.0,
            "median_frame_high_rate_pct": round(float(valid["high_coherence_rate_within_region_pct"].median()), 4) if not valid.empty else 0.0,
            "mean_frame_high_share_pct": round(float(valid["share_of_all_high_coherence_in_region_pct"].mean()), 4) if not valid.empty else 0.0,
            "mean_frame_low_rate_pct": round(float(valid["low_coherence_rate_within_region_pct"].mean()), 4) if not valid.empty else 0.0,
            "mean_frame_low_share_pct": round(float(valid["share_of_all_low_coherence_in_region_pct"].mean()), 4) if not valid.empty else 0.0,
            "mean_coherence": round(float(valid["mean_coherence"].mean()), 6) if not valid.empty else 0.0,
            "median_coherence": round(float(valid["median_coherence"].median()), 6) if not valid.empty else 0.0,
        })
    return pd.DataFrame(rows)


def _plot_high_rate(region_df: pd.DataFrame, agg_df: pd.DataFrame, out_path: str, top_pct: float) -> None:
    zones = [z for z in ZONE_ORDER if z in set(agg_df["category"])]
    labels = [ZONE_LABELS[z] for z in zones]
    colors = [ZONE_COLORS[z] for z in zones]
    pooled = [float(agg_df.loc[agg_df["category"] == z, "pooled_high_rate_within_pct"].iloc[0]) for z in zones]
    data_box = [
        region_df.loc[(region_df["category"] == z) & (region_df["patch_count"] > 0), "high_coherence_rate_within_region_pct"].dropna().to_numpy()
        for z in zones
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 5.2), dpi=200)
    x = np.arange(len(zones))
    bars = ax1.bar(x, pooled, color=colors, edgecolor="#222222", linewidth=0.6)
    ax1.axhline(top_pct, color="#333333", linestyle=":", linewidth=1.1, label=f"Disk baseline ({top_pct:g}%)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=15, ha="right")
    ax1.set_ylabel("High-Coherence Rate Within Zone (%)")
    ax1.set_title(f"Pooled Top-{top_pct:g}% Coherence Rate")
    ax1.legend(frameon=False, fontsize=9)
    for bar, val in zip(bars, pooled):
        ax1.text(bar.get_x() + bar.get_width() / 2.0, val + max(pooled + [1.0]) * 0.02, f"{val:.1f}%", ha="center", va="bottom", fontsize=8.5)
    _style_axes(ax1)

    bp = ax2.boxplot(data_box, patch_artist=True, showfliers=False, medianprops={"color": "#111111", "linewidth": 1.4})
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.85)
    ax2.axhline(top_pct, color="#333333", linestyle=":", linewidth=1.1)
    ax2.set_xticks(np.arange(1, len(zones) + 1))
    ax2.set_xticklabels(labels, rotation=15, ha="right")
    ax2.set_ylabel("High-Coherence Rate per Frame (%)")
    ax2.set_title(f"Frame-by-Frame Distribution (Top-{top_pct:g}%)")
    _style_axes(ax2)

    fig.suptitle(f"High Coherence Probability Within Structure & Near-Structure Zones (Top {top_pct:g}%)", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def _plot_high_share(region_df: pd.DataFrame, agg_df: pd.DataFrame, out_path: str, top_pct: float) -> None:
    zones = [z for z in ZONE_ORDER if z in set(agg_df["category"])]
    labels = [ZONE_LABELS[z] for z in zones]
    colors = [ZONE_COLORS[z] for z in zones]
    pooled = [float(agg_df.loc[agg_df["category"] == z, "pooled_share_of_all_high_pct"].iloc[0]) for z in zones]
    total_patches = float(agg_df["total_patch_count"].sum())
    area_share = [
        100.0 * float(agg_df.loc[agg_df["category"] == z, "total_patch_count"].iloc[0]) / max(total_patches, 1.0)
        for z in zones
    ]

    fig, ax = plt.subplots(figsize=(9.5, 5.2), dpi=200)
    x = np.arange(len(zones))
    w = 0.37
    b1 = ax.bar(x - w / 2, pooled, width=w, color=colors, edgecolor="#222222", linewidth=0.6, label=f"Share of All Top-{top_pct:g}% Coherence Patches")
    b2 = ax.bar(x + w / 2, area_share, width=w, color="#cfd8dc", edgecolor="#455a64", linewidth=0.6, label="Share of All Disk Patches (Area Baseline)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=15, ha="right")
    ax.set_ylabel("Share of Total (%)")
    ax.set_title(f"Share of All High-Coherence Patches vs. Area Baseline (Top {top_pct:g}%)", fontsize=12.5, fontweight="bold")
    ax.legend(frameon=False, fontsize=9)
    top_y = max(pooled + area_share + [1.0])
    for bar, val in zip(b1, pooled):
        ax.text(bar.get_x() + bar.get_width() / 2.0, val + top_y * 0.015, f"{val:.1f}%", ha="center", va="bottom", fontsize=8)
    for bar, val in zip(b2, area_share):
        ax.text(bar.get_x() + bar.get_width() / 2.0, val + top_y * 0.015, f"{val:.1f}%", ha="center", va="bottom", fontsize=8, color="#37474f")
    _style_axes(ax)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def _plot_low_rate_and_share(agg_df: pd.DataFrame, out_path: str, bottom_pct: float) -> None:
    zones = [z for z in ZONE_ORDER if z in set(agg_df["category"])]
    labels = [ZONE_LABELS[z] for z in zones]
    colors = [ZONE_COLORS[z] for z in zones]
    low_rate = [float(agg_df.loc[agg_df["category"] == z, "pooled_low_rate_within_pct"].iloc[0]) for z in zones]
    low_share = [float(agg_df.loc[agg_df["category"] == z, "pooled_share_of_all_low_pct"].iloc[0]) for z in zones]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 5.0), dpi=200)
    x = np.arange(len(zones))

    b1 = ax1.bar(x, low_rate, color=colors, edgecolor="#222222", linewidth=0.6)
    ax1.axhline(bottom_pct, color="#333333", linestyle=":", linewidth=1.1, label=f"Disk baseline ({bottom_pct:g}%)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=15, ha="right")
    ax1.set_ylabel("Low-Coherence Rate Within Zone (%)")
    ax1.set_title(f"Bottom-{bottom_pct:g}% Coherence Rate Within Zone")
    ax1.legend(frameon=False, fontsize=9)
    for bar, val in zip(b1, low_rate):
        ax1.text(bar.get_x() + bar.get_width() / 2.0, val + max(low_rate + [1.0]) * 0.02, f"{val:.1f}%", ha="center", va="bottom", fontsize=8.5)
    _style_axes(ax1)

    b2 = ax2.bar(x, low_share, color=colors, edgecolor="#222222", linewidth=0.6)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=15, ha="right")
    ax2.set_ylabel("Share of All Low-Coherence Patches (%)")
    ax2.set_title(f"Share of All Bottom-{bottom_pct:g}% Patches")
    for bar, val in zip(b2, low_share):
        ax2.text(bar.get_x() + bar.get_width() / 2.0, val + max(low_share + [1.0]) * 0.02, f"{val:.1f}%", ha="center", va="bottom", fontsize=8.5)
    _style_axes(ax2)

    fig.suptitle(f"Low Coherence Statistics Across Structure & Near-Structure Zones (Bottom {bottom_pct:g}%)", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def _plot_coherence_distribution(region_df: pd.DataFrame, out_path: str) -> None:
    zones = [z for z in ZONE_ORDER if z in set(region_df.loc[region_df["patch_count"] > 0, "category"])]
    labels = [ZONE_LABELS[z] for z in zones]
    colors = [ZONE_COLORS[z] for z in zones]
    means_data = [
        region_df.loc[(region_df["category"] == z) & (region_df["patch_count"] > 0), "mean_coherence"].dropna().to_numpy()
        for z in zones
    ]
    meds_data = [
        region_df.loc[(region_df["category"] == z) & (region_df["patch_count"] > 0), "median_coherence"].dropna().to_numpy()
        for z in zones
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 5.0), dpi=200)
    bp1 = ax1.boxplot(means_data, patch_artist=True, showfliers=False, medianprops={"color": "#111111", "linewidth": 1.4})
    for patch, color in zip(bp1["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.85)
    ax1.set_xticks(np.arange(1, len(zones) + 1))
    ax1.set_xticklabels(labels, rotation=15, ha="right")
    ax1.set_ylabel("Frame Mean Coherence")
    ax1.set_title("Per-Frame Mean Coherence by Zone")
    _style_axes(ax1)

    bp2 = ax2.boxplot(meds_data, patch_artist=True, showfliers=False, medianprops={"color": "#111111", "linewidth": 1.4})
    for patch, color in zip(bp2["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.85)
    ax2.set_xticks(np.arange(1, len(zones) + 1))
    ax2.set_xticklabels(labels, rotation=15, ha="right")
    ax2.set_ylabel("Frame Median Coherence")
    ax2.set_title("Per-Frame Median Coherence by Zone")
    _style_axes(ax2)

    fig.suptitle("Structure Tensor Coherence Distribution Across Zones", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def _plot_timeseries(region_df: pd.DataFrame, out_path: str, top_pct: float) -> None:
    df = region_df.copy()
    df["obs_dt"] = pd.to_datetime(df["obs_datetime"], errors="coerce")
    df = df.dropna(subset=["obs_dt"]).sort_values("obs_dt")

    fig, ax = plt.subplots(figsize=(11.5, 5.2), dpi=200)
    plotted = 0
    for zone in ZONE_ORDER:
        sub = df[(df["category"] == zone) & (df["patch_count"] > 0)].copy()
        if sub.empty:
            continue
        daily = sub.groupby(sub["obs_dt"].dt.to_period("M"))["high_coherence_rate_within_region_pct"].mean()
        dates = daily.index.to_timestamp()
        ax.plot(dates, daily.values, marker="o", markersize=3.2, linewidth=1.4, color=ZONE_COLORS[zone], label=ZONE_LABELS[zone], alpha=0.9)
        plotted += 1

    if plotted == 0:
        ax.text(0.5, 0.5, "No dated coherence records available", ha="center", va="center", transform=ax.transAxes)
    else:
        ax.axhline(top_pct, color="#333333", linestyle=":", linewidth=1.0, label=f"Disk baseline ({top_pct:g}%)")
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
        fig.autofmt_xdate()
        ax.legend(frameon=False, ncol=3, fontsize=8.5, loc="upper right")

    ax.set_xlabel("Observation Date")
    ax.set_ylabel(f"Monthly Mean Top-{top_pct:g}% Coherence Rate (%)")
    ax.set_title("Solar-Cycle Evolution of High-Coherence Rate by Zone", fontsize=12.5, fontweight="bold")
    _style_axes(ax)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def generate_all_coherence_stats_and_plots(
    frame_csv: str,
    region_csv: str,
    output_dir: str,
    top_percent: float = 5.0,
    bottom_percent: float = 5.0,
) -> Dict[str, str]:
    """Read checkpoint CSVs, write aggregate CSV, and render all 5 PNG charts."""
    os.makedirs(output_dir, exist_ok=True)
    if not os.path.isfile(region_csv) or os.path.getsize(region_csv) == 0:
        raise FileNotFoundError(f"Region coherence CSV is missing or empty: {region_csv}")

    region_df = pd.read_csv(region_csv)
    if region_df.empty:
        raise ValueError(f"No rows in {region_csv}")

    numeric_cols = [
        "patch_count",
        "high_coherence_count",
        "high_coherence_rate_within_region_pct",
        "share_of_all_high_coherence_in_region_pct",
        "low_coherence_count",
        "low_coherence_rate_within_region_pct",
        "share_of_all_low_coherence_in_region_pct",
        "mean_coherence",
        "median_coherence",
    ]
    for col in numeric_cols:
        if col in region_df.columns:
            region_df[col] = pd.to_numeric(region_df[col], errors="coerce").fillna(0.0)

    agg_df = _compute_aggregate_table(region_df)
    agg_csv = os.path.join(output_dir, "aggregate_region_coherence.csv")
    agg_df.to_csv(agg_csv, index=False, encoding="utf-8")

    outputs: Dict[str, str] = {"aggregate_region_coherence.csv": agg_csv}

    p1 = os.path.join(output_dir, CHART_FILES[0])
    _plot_high_rate(region_df, agg_df, p1, top_percent)
    outputs[CHART_FILES[0]] = p1

    p2 = os.path.join(output_dir, CHART_FILES[1])
    _plot_high_share(region_df, agg_df, p2, top_percent)
    outputs[CHART_FILES[1]] = p2

    p3 = os.path.join(output_dir, CHART_FILES[2])
    _plot_low_rate_and_share(agg_df, p3, bottom_percent)
    outputs[CHART_FILES[2]] = p3

    p4 = os.path.join(output_dir, CHART_FILES[3])
    _plot_coherence_distribution(region_df, p4)
    outputs[CHART_FILES[3]] = p4

    p5 = os.path.join(output_dir, CHART_FILES[4])
    _plot_timeseries(region_df, p5, top_percent)
    outputs[CHART_FILES[4]] = p5

    return outputs
