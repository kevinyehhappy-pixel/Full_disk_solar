"""Statistical aggregation and plotting for the CLAHE + Structure Tensor
near-structure coherence pipeline.

Produces:
- `aggregate_region_coherence.csv`: pooled and frame-averaged statistics per zone
- 6 PNG charts:
    01_selected_region_high_coherence_probability.png  (matches coherence_scatter.py)
    02_category_comparison.png                         (matches coherence_scatter.py, 95% Wilson CI)
    03_low_coherence_rate_and_share.png
    04_within_region_probability.png                   (matches coherence_probability_summary.py, monthly)
    05_coherence_near_region_timeseries.png
    06_share_of_all_high_coherence_probability.png     (matches coherence_probability_summary.py, monthly)
"""

from __future__ import annotations

import math
import os
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
from matplotlib import font_manager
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

_CATEGORY_COMPARISON_COLORS = {
    "filament": "tab:blue",
    "near_filament": "tab:cyan",
    "sunspot": "tab:orange",
    "near_sunspot": "tab:red",
    "quiet_sun": "tab:gray",
}

_CJK_FONT_FAMILY = next(
    (
        family
        for family in ("Microsoft JhengHei", "Microsoft YaHei")
        if any(
            font.name == family
            for font in font_manager.fontManager.ttflist
        )
    ),
    None,
)

CHART_FILES = [
    "01_selected_region_high_coherence_probability.png",
    "02_category_comparison.png",
    "04_within_region_probability.png",
    "05_coherence_near_region_timeseries.png",
    "06_share_of_all_high_coherence_probability.png",
    "07_yearly_within_region_probability.png",
    "08_yearly_share_of_all_high_coherence_probability.png",
]


def _wilson_interval(success_count: int, sample_count: int) -> Tuple[float, float]:
    """Return a 95% Wilson interval for a proportion (matches coherence_scatter.py)."""
    if sample_count <= 0:
        return 0.0, 0.0
    success_count = max(0, min(success_count, sample_count))
    z_score = 1.959963984540054
    proportion = success_count / sample_count
    denominator = 1.0 + z_score**2 / sample_count
    center = (proportion + z_score**2 / (2.0 * sample_count)) / denominator
    margin = (
        z_score
        * np.sqrt(
            proportion * (1.0 - proportion) / sample_count
            + z_score**2 / (4.0 * sample_count**2)
        )
        / denominator
    )
    return max(0.0, center - margin), min(1.0, center + margin)


def _style_axes(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.35, linewidth=0.7)
    ax.set_axisbelow(True)


def _compute_aggregate_table(region_df: pd.DataFrame, drop_empty: bool = False) -> pd.DataFrame:
    rows: List[Dict] = []
    for zone in ZONE_ORDER:
        sub = region_df[region_df["category"] == zone].copy()
        if sub.empty:
            continue
        valid = sub[sub["patch_count"] > 0]
        total_patches = int(sub["patch_count"].sum())
        if drop_empty and total_patches <= 0:
            continue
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


def _plot_selected_region_probabilities(agg_df: pd.DataFrame, out_path: str) -> None:
    """Exact match to coherence_scatter.py::_plot_selected_region_probabilities."""
    zones = [z for z in ZONE_ORDER if z in set(agg_df["category"])]
    labels = list(zones)
    within_region_rates = [
        float(agg_df.loc[agg_df["category"] == z, "pooled_high_rate_within_pct"].iloc[0])
        for z in zones
    ]
    share_of_high_coherence = [
        float(agg_df.loc[agg_df["category"] == z, "pooled_share_of_all_high_pct"].iloc[0])
        for z in zones
    ]

    positions = np.arange(len(labels))
    bar_width = 0.38
    fig, axis = plt.subplots(figsize=(max(9, len(labels) * 1.5), 6))
    within_bars = axis.bar(
        positions - bar_width / 2,
        within_region_rates,
        width=bar_width,
        color="steelblue",
        label="High coherence / patches in region",
    )
    axis.bar_label(
        within_bars,
        labels=[
            f"{value:.1f}%" if np.isfinite(value) else "N/A"
            for value in within_region_rates
        ],
        padding=3,
        fontsize=8,
    )
    share_bars = axis.bar(
        positions + bar_width / 2,
        share_of_high_coherence,
        width=bar_width,
        color="darkorange",
        label="High coherence points in region / all high coherence points",
    )
    axis.bar_label(
        share_bars,
        labels=[
            f"{value:.1f}%" if np.isfinite(value) else "N/A"
            for value in share_of_high_coherence
        ],
        padding=3,
        fontsize=8,
    )
    axis.set_xticks(positions, labels, rotation=20, ha="right")
    axis.set_ylim(0, 110)
    axis.set_ylabel("Probability / share (%)")
    axis.set_title("High Coherence Probability in Selected Regions")
    axis.grid(axis="y", alpha=0.25)
    axis.set_axisbelow(True)
    axis.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def _plot_category_comparison(region_df: pd.DataFrame, agg_df: pd.DataFrame, out_path: str) -> None:
    """Exact match to coherence_scatter.py category comparison chart (boxplot + 95% Wilson CI)."""
    categories = [z for z in ZONE_ORDER if z in set(agg_df["category"])]
    fig, (distribution_axis, rate_axis) = plt.subplots(1, 2, figsize=(12, 5))

    if categories:
        positions = np.arange(1, len(categories) + 1)
        values_by_category = [
            region_df.loc[
                (region_df["category"] == category) & (region_df["patch_count"] > 0),
                "mean_coherence",
            ].dropna().to_numpy()
            for category in categories
        ]
        patch_counts = [
            int(agg_df.loc[agg_df["category"] == category, "total_patch_count"].iloc[0])
            for category in categories
        ]
        high_counts = [
            int(agg_df.loc[agg_df["category"] == category, "total_high_coherence_count"].iloc[0])
            for category in categories
        ]
        # Replace empty arrays with [0.0] so matplotlib boxplot does not crash
        plot_values = [arr if arr.size > 0 else np.array([np.nan]) for arr in values_by_category]
        boxplot = distribution_axis.boxplot(
            plot_values,
            patch_artist=True,
            showmeans=True,
        )
        for patch, category in zip(boxplot["boxes"], categories):
            patch.set_facecolor(_CATEGORY_COMPARISON_COLORS[category])
            patch.set_alpha(0.65)
        distribution_axis.set_xticks(
            positions,
            [f"{category}\nn={count}" for category, count in zip(categories, patch_counts)],
            rotation=15,
            ha="right",
        )
        distribution_axis.set_ylabel("Coherence")
        distribution_axis.set_title("Coherence Distribution")
        distribution_axis.grid(axis="y", alpha=0.25)
        distribution_axis.set_axisbelow(True)

        rates_list: List[float] = []
        ci_low_list: List[float] = []
        ci_high_list: List[float] = []
        for h_cnt, p_cnt in zip(high_counts, patch_counts):
            rate = (100.0 * h_cnt / p_cnt) if p_cnt > 0 else 0.0
            lo, hi = _wilson_interval(h_cnt, p_cnt)
            rates_list.append(rate)
            ci_low_list.append(100.0 * lo)
            ci_high_list.append(100.0 * hi)

        rates = np.asarray(rates_list)
        ci_low = np.asarray(ci_low_list)
        ci_high = np.asarray(ci_high_list)
        rate_axis.bar(
            positions,
            rates,
            color=[_CATEGORY_COMPARISON_COLORS[category] for category in categories],
            alpha=0.75,
        )
        rate_axis.errorbar(
            positions,
            rates,
            yerr=np.vstack((np.maximum(0.0, rates - ci_low), np.maximum(0.0, ci_high - rates))),
            fmt="none",
            ecolor="black",
            capsize=4,
        )
        rate_axis.bar_label(
            rate_axis.containers[0],
            labels=[f"{rate:.1f}%" for rate in rates],
            padding=3,
            fontsize=8,
        )
        rate_axis.set_xticks(positions, categories, rotation=15, ha="right")
        rate_axis.set_ylim(0, 110)
        rate_axis.set_ylabel("High coherence patches (%)")
        rate_axis.set_title("High Coherence Rate (95% Wilson CI)")
        rate_axis.grid(axis="y", alpha=0.25)
        rate_axis.set_axisbelow(True)
    else:
        distribution_axis.text(
            0.5,
            0.5,
            "No CSV patches fall inside the classified regions.",
            ha="center",
            va="center",
            wrap=True,
            transform=distribution_axis.transAxes,
        )
        rate_axis.axis("off")

    fig.suptitle("Coherence Comparison by Region Category")
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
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


def _plot_monthly_probability_summary(
    region_df: pd.DataFrame,
    within_out_path: str,
    share_out_path: str,
) -> None:
    """Exact match to coherence_probability_summary.py charts, grouped by month."""
    df = region_df.copy()
    df["obs_dt"] = pd.to_datetime(df["obs_datetime"], errors="coerce")
    df = df.dropna(subset=["obs_dt"]).copy()
    df["month"] = df["obs_dt"].dt.to_period("M").astype(str)
    months = sorted(df["month"].unique())
    plot_groups = [z for z in ZONE_ORDER if z in set(df["category"])]

    title_font = (
        font_manager.FontProperties(family=_CJK_FONT_FAMILY)
        if _CJK_FONT_FAMILY is not None
        else None
    )

    chart_definitions = (
        (
            "within",
            "選區內高 coherence 點數 ÷ 選區內 patch 總數",
            within_out_path,
        ),
        (
            "share",
            "選區內高 coherence 點數 ÷ 全部高 coherence 點數",
            share_out_path,
        ),
    )

    for mode, title, out_path in chart_definitions:
        fig_width = max(10.0, len(months) * 1.4)
        fig, axis = plt.subplots(figsize=(fig_width, 6))
        if not months or not plot_groups:
            axis.text(
                0.5,
                0.5,
                "No dated coherence records available",
                ha="center",
                va="center",
                transform=axis.transAxes,
            )
            axis.set_title(title, fontproperties=title_font)
            fig.tight_layout()
            fig.savefig(out_path, dpi=180)
            plt.close(fig)
            continue

        positions = list(range(len(months)))
        group_width = 0.8 / len(plot_groups)
        month_totals = df.groupby("month")["high_coherence_count"].sum().to_dict()

        for group_index, group in enumerate(plot_groups):
            values: List[float] = []
            for month in months:
                sub = df[(df["month"] == month) & (df["category"] == group)]
                if sub.empty:
                    values.append(float("nan"))
                    continue
                h_sum = float(sub["high_coherence_count"].sum())
                if mode == "within":
                    p_sum = float(sub["patch_count"].sum())
                    values.append((100.0 * h_sum / p_sum) if p_sum > 0 else float("nan"))
                else:
                    total_h = float(month_totals.get(month, 0.0))
                    values.append((100.0 * h_sum / total_h) if total_h > 0 else float("nan"))

            offsets = [
                position - 0.4 + group_width * (group_index + 0.5)
                for position in positions
            ]
            bars = axis.bar(
                offsets,
                values,
                width=group_width,
                label=group,
            )
            axis.bar_label(
                bars,
                labels=[
                    f"{value:.1f}%" if math.isfinite(value) else ""
                    for value in values
                ],
                padding=2,
                fontsize=7,
            )

        axis.set_xticks(positions, months, rotation=25, ha="right")
        axis.set_ylim(0, 110)
        axis.set_ylabel("Probability / share (%)")
        axis.set_title(title, fontproperties=title_font)
        axis.grid(axis="y", alpha=0.25)
        axis.set_axisbelow(True)
        axis.legend(title="Selection category", loc="best")
        fig.tight_layout()
        fig.savefig(out_path, dpi=180)
        plt.close(fig)


def _plot_timeseries(
    region_df: pd.DataFrame,
    out_path: str,
    top_pct: float,
    drop_empty: bool = False,
) -> None:
    """Stacked time-series subplots separated by structure, with compact spacing."""
    df = region_df.copy()
    df["obs_dt"] = pd.to_datetime(df["obs_datetime"], errors="coerce")
    df = df.dropna(subset=["obs_dt"]).sort_values("obs_dt")

    if drop_empty:
        zones = [
            z for z in ZONE_ORDER
            if not df[(df["category"] == z) & (df["patch_count"] > 0)].empty
        ]
    else:
        zones = list(ZONE_ORDER)

    if not zones or df.empty:
        fig, ax = plt.subplots(figsize=(11.5, 4.0), dpi=200)
        ax.text(0.5, 0.5, "No dated coherence records available", ha="center", va="center", transform=ax.transAxes)
        ax.set_title("Solar-Cycle Evolution of High-Coherence Rate by Structure", fontsize=12.5, fontweight="bold")
        fig.tight_layout()
        fig.savefig(out_path, dpi=200)
        plt.close(fig)
        return

    n_panels = len(zones)
    n_months = int(df["obs_dt"].dt.to_period("M").nunique())
    fig_w = min(20.0, max(11.0, 9.5 + n_months * 0.12))
    fig_h = max(4.2, n_panels * 2.05 + 0.9)
    fig, axes = plt.subplots(
        n_panels, 1, figsize=(fig_w, fig_h), dpi=200, sharex=True
    )
    if n_panels == 1:
        axes = [axes]

    use_markers = n_months <= 40
    date_fmt = "%Y" if n_months > 36 else "%Y-%m"
    for ax, zone in zip(axes, zones):
        sub = df[(df["category"] == zone) & (df["patch_count"] > 0)].copy()
        color = ZONE_COLORS[zone]
        label = ZONE_LABELS[zone]
        if sub.empty:
            ax.text(0.5, 0.5, f"No data for {label}", ha="center", va="center", transform=ax.transAxes, fontsize=9, color="#666666")
        else:
            monthly = sub.groupby(sub["obs_dt"].dt.to_period("M"))["high_coherence_rate_within_region_pct"].mean()
            dates = monthly.index.to_timestamp()
            ax.plot(
                dates,
                monthly.values,
                marker="o" if use_markers else None,
                markersize=2.8 if n_months <= 24 else 2.0,
                linewidth=1.35,
                color=color,
                label=label,
                alpha=0.92,
            )
            ax.axhline(top_pct, color="#333333", linestyle=":", linewidth=0.9, label=f"Baseline ({top_pct:g}%)")
            ax.legend(frameon=False, fontsize=8, loc="upper right", ncol=2)
        ax.set_ylabel("Rate (%)", fontsize=8.5)
        ax.set_title(label, loc="left", fontsize=9.5, fontweight="bold", pad=2, color=color)
        _style_axes(ax)
        ax.tick_params(axis="y", labelsize=8)

    axes[-1].set_xlabel("Observation Date", fontsize=9.5)
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter(date_fmt))
    if n_months > 18:
        axes[-1].tick_params(axis="x", labelsize=8, rotation=25)
    else:
        axes[-1].tick_params(axis="x", labelsize=8.5, rotation=20)

    suffix = " [No-Empty]" if drop_empty else ""
    fig.suptitle(
        f"Solar-Cycle Evolution of Top-{top_pct:g}% Coherence Rate by Structure{suffix}",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96], h_pad=0.35)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def _compute_yearly_table(region_df: pd.DataFrame, drop_empty: bool = False) -> pd.DataFrame:
    df = region_df.copy()
    df["obs_dt"] = pd.to_datetime(df["obs_datetime"], errors="coerce")
    df = df.dropna(subset=["obs_dt"]).copy()
    if df.empty:
        return pd.DataFrame()
    df["year"] = df["obs_dt"].dt.year.astype(int)
    rows: List[Dict] = []
    for year in sorted(df["year"].unique()):
        y_df = df[df["year"] == year]
        year_high_total = int(y_df["high_coherence_count"].sum())
        for zone in ZONE_ORDER:
            sub = y_df[y_df["category"] == zone]
            if sub.empty:
                continue
            valid = sub[sub["patch_count"] > 0]
            p_sum = int(sub["patch_count"].sum())
            if drop_empty and p_sum <= 0:
                continue
            h_sum = int(sub["high_coherence_count"].sum())
            rows.append({
                "year": int(year),
                "category": zone,
                "frames_with_zone": int(len(valid)),
                "total_patch_count": p_sum,
                "total_high_coherence_count": h_sum,
                "pooled_high_rate_within_pct": round((100.0 * h_sum / p_sum), 4) if p_sum > 0 else 0.0,
                "pooled_share_of_all_high_pct": round((100.0 * h_sum / year_high_total), 4) if year_high_total > 0 else 0.0,
                "mean_coherence": round(float(valid["mean_coherence"].mean()), 6) if not valid.empty else 0.0,
                "median_coherence": round(float(valid["median_coherence"].median()), 6) if not valid.empty else 0.0,
            })
    return pd.DataFrame(rows)


def _plot_period_probability_summary(
    region_df: pd.DataFrame,
    period_freq: str,
    within_out_path: str,
    share_out_path: str,
    period_label: str,
    drop_empty: bool = False,
) -> None:
    """Plot grouped bar charts of high-coherence within-rate and share by Month ('M') or Year ('Y')."""
    df = region_df.copy()
    df["obs_dt"] = pd.to_datetime(df["obs_datetime"], errors="coerce")
    df = df.dropna(subset=["obs_dt"]).copy()
    if period_freq == "Y":
        df["period"] = df["obs_dt"].dt.year.astype(str)
    else:
        df["period"] = df["obs_dt"].dt.to_period("M").astype(str)

    if drop_empty:
        df = df[df["patch_count"] > 0].copy()

    periods = sorted(df["period"].unique())
    if drop_empty:
        active_zones = [
            z for z in ZONE_ORDER
            if z in set(df["category"]) and float(df.loc[df["category"] == z, "patch_count"].sum()) > 0
        ]
    else:
        active_zones = [z for z in ZONE_ORDER if z in set(df["category"])]

    title_font = (
        font_manager.FontProperties(family=_CJK_FONT_FAMILY)
        if _CJK_FONT_FAMILY is not None
        else None
    )

    suffix = "（移除無資料項目）" if drop_empty else ""
    chart_definitions = (
        (
            "within",
            f"[{period_label}] 選區內高 coherence 點數 ÷ 選區內 patch 總數{suffix}",
            within_out_path,
        ),
        (
            "share",
            f"[{period_label}] 選區內高 coherence 點數 ÷ 全部高 coherence 點數{suffix}",
            share_out_path,
        ),
    )

    for mode, title, out_path in chart_definitions:
        n_p = len(periods)
        if not periods or not active_zones:
            fig, axis = plt.subplots(figsize=(10.0, 5.0))
            axis.text(
                0.5,
                0.5,
                f"No dated coherence records available ({period_label})",
                ha="center",
                va="center",
                transform=axis.transAxes,
            )
            axis.set_title(title, fontproperties=title_font)
            fig.tight_layout()
            fig.savefig(out_path, dpi=180)
            plt.close(fig)
            continue

        positions = list(range(n_p))
        period_totals = df.groupby("period")["high_coherence_count"].sum().to_dict()

        # Too much data (>12 periods): separate each structure into its own stacked bar subplot
        if n_p > 12:
            n_zones = len(active_zones)
            fig_w = min(20.0, max(11.0, 9.0 + n_p * 0.16))
            fig_h = max(4.6, n_zones * 2.0 + 0.9)
            fig, axes = plt.subplots(
                n_zones, 1, figsize=(fig_w, fig_h), dpi=180, sharex=True
            )
            if n_zones == 1:
                axes = [axes]

            show_bar_labels = n_p <= 24
            bar_w = 0.88 if n_p > 18 else 0.82
            for ax, zone in zip(axes, active_zones):
                values: List[float] = []
                for period in periods:
                    sub = df[(df["period"] == period) & (df["category"] == zone)]
                    if sub.empty:
                        values.append(float("nan"))
                        continue
                    h_sum = float(sub["high_coherence_count"].sum())
                    if mode == "within":
                        p_sum = float(sub["patch_count"].sum())
                        values.append((100.0 * h_sum / p_sum) if p_sum > 0 else float("nan"))
                    else:
                        total_h = float(period_totals.get(period, 0.0))
                        values.append((100.0 * h_sum / total_h) if total_h > 0 else float("nan"))

                color = _CATEGORY_COMPARISON_COLORS.get(zone, "tab:blue")
                if drop_empty:
                    valid_idx = [i for i, v in enumerate(values) if math.isfinite(v)]
                    valid_vals = [values[i] for i in valid_idx]
                    bars = ax.bar(valid_idx, valid_vals, width=bar_w, color=color, alpha=0.88)
                    if show_bar_labels and valid_vals:
                        ax.bar_label(bars, labels=[f"{v:.1f}%" for v in valid_vals], padding=1.5, fontsize=6)
                else:
                    plot_vals = [v if math.isfinite(v) else 0.0 for v in values]
                    bars = ax.bar(positions, plot_vals, width=bar_w, color=color, alpha=0.88)
                    if show_bar_labels:
                        ax.bar_label(
                            bars,
                            labels=[f"{v:.1f}%" if math.isfinite(v) else "" for v in values],
                            padding=1.5,
                            fontsize=6,
                        )

                ax.set_ylabel("%", fontsize=8.5)
                ax.set_title(ZONE_LABELS.get(zone, zone), loc="left", fontsize=9.5, fontweight="bold", pad=2, color=color)
                ax.set_xlim(-0.6, n_p - 0.4)
                ax.tick_params(axis="y", labelsize=8)
                _style_axes(ax)

            if n_p > 18:
                step = max(1, int(math.ceil(n_p / 24)))
                tick_pos = list(range(0, n_p, step))
                tick_lbl = [periods[i] for i in tick_pos]
                axes[-1].set_xticks(tick_pos, tick_lbl, rotation=30, ha="right", fontsize=8)
            else:
                axes[-1].set_xticks(positions, periods, rotation=25 if period_freq == "M" else 0, ha="right" if period_freq == "M" else "center", fontsize=8)

            fig.suptitle(title, fontproperties=title_font, fontsize=12.5, fontweight="bold")
            fig.tight_layout(rect=[0, 0, 1, 0.96], h_pad=0.35)
            fig.savefig(out_path, dpi=180)
            plt.close(fig)
            continue

        # Standard grouped bar chart for compact datasets (<= 12 periods)
        fig_width = max(10.0, n_p * 1.4)
        group_span = 0.80
        show_bar_labels = True
        half_span = group_span / 2.0

        fig, axis = plt.subplots(figsize=(fig_width, 6))

        if drop_empty:
            # Compact bars per period: only draw zones that actually have data in that period
            legend_added: Dict[str, bool] = {}
            for p_idx, period in enumerate(periods):
                p_df = df[df["period"] == period]
                p_zones = [
                    z for z in active_zones
                    if float(p_df.loc[p_df["category"] == z, "patch_count"].sum()) > 0
                ]
                if not p_zones:
                    continue
                gw = group_span / len(p_zones)
                total_h = float(period_totals.get(period, 0.0))
                for z_idx, zone in enumerate(p_zones):
                    sub = p_df[p_df["category"] == zone]
                    h_sum = float(sub["high_coherence_count"].sum())
                    if mode == "within":
                        p_sum = float(sub["patch_count"].sum())
                        val = (100.0 * h_sum / p_sum) if p_sum > 0 else float("nan")
                    else:
                        val = (100.0 * h_sum / total_h) if total_h > 0 else float("nan")
                    offset = p_idx - half_span + gw * (z_idx + 0.5)
                    lbl = zone if not legend_added.get(zone) else None
                    legend_added[zone] = True
                    bars = axis.bar(
                        [offset],
                        [val],
                        width=gw,
                        color=_CATEGORY_COMPARISON_COLORS.get(zone, "tab:blue"),
                        label=lbl,
                    )
                    if show_bar_labels and math.isfinite(val):
                        axis.bar_label(bars, labels=[f"{val:.1f}%"], padding=2, fontsize=6.5 if n_p > 12 else 7)
        else:
            group_width = group_span / len(active_zones)
            for group_index, group in enumerate(active_zones):
                values: List[float] = []
                for period in periods:
                    sub = df[(df["period"] == period) & (df["category"] == group)]
                    if sub.empty:
                        values.append(float("nan"))
                        continue
                    h_sum = float(sub["high_coherence_count"].sum())
                    if mode == "within":
                        p_sum = float(sub["patch_count"].sum())
                        values.append((100.0 * h_sum / p_sum) if p_sum > 0 else float("nan"))
                    else:
                        total_h = float(period_totals.get(period, 0.0))
                        values.append((100.0 * h_sum / total_h) if total_h > 0 else float("nan"))

                offsets = [
                    position - half_span + group_width * (group_index + 0.5)
                    for position in positions
                ]
                bars = axis.bar(
                    offsets,
                    values,
                    width=group_width,
                    color=_CATEGORY_COMPARISON_COLORS.get(group, "tab:blue"),
                    label=group,
                )
                if show_bar_labels:
                    axis.bar_label(
                        bars,
                        labels=[
                            f"{value:.1f}%" if math.isfinite(value) else ""
                            for value in values
                        ],
                        padding=2,
                        fontsize=6.5 if n_p > 12 else 7,
                    )

        if n_p > 18:
            step = max(1, int(math.ceil(n_p / 24)))
            tick_pos = list(range(0, n_p, step))
            tick_lbl = [periods[i] for i in tick_pos]
            axis.set_xticks(tick_pos, tick_lbl, rotation=30, ha="right", fontsize=8)
        else:
            axis.set_xticks(positions, periods, rotation=25 if period_freq == "M" else 0, ha="right" if period_freq == "M" else "center")
        axis.set_xlim(-0.6, n_p - 0.4)
        axis.set_ylim(0, 110)
        axis.set_ylabel("Probability / share (%)")
        axis.set_title(title, fontproperties=title_font)
        axis.grid(axis="y", alpha=0.25)
        axis.set_axisbelow(True)
        axis.legend(title="Selection category", loc="best")
        fig.tight_layout()
        fig.savefig(out_path, dpi=180)
        plt.close(fig)


def _plot_by_structure_charts(
    region_df: pd.DataFrame,
    out_dir: str,
    top_percent: float,
    drop_empty: bool = False,
) -> Dict[str, str]:
    """Generate one dedicated, uncluttered 2x2 summary PNG per structure zone.

    Designed for large datasets (many months/years): auto-thins x-axis ticks and
    hides crowded bar value labels when the number of months is large.
    """
    struct_dir = os.path.join(out_dir, "by_structure")
    os.makedirs(struct_dir, exist_ok=True)
    title_font = (
        font_manager.FontProperties(family=_CJK_FONT_FAMILY)
        if _CJK_FONT_FAMILY is not None
        else None
    )

    df = region_df.copy()
    df["obs_dt"] = pd.to_datetime(df["obs_datetime"], errors="coerce")
    df = df.dropna(subset=["obs_dt"]).copy()
    if not df.empty:
        df["month"] = df["obs_dt"].dt.to_period("M").astype(str)
        df["year"] = df["obs_dt"].dt.year.astype(str)
        month_totals = df.groupby("month")["high_coherence_count"].sum().to_dict()
        year_totals = df.groupby("year")["high_coherence_count"].sum().to_dict()
    else:
        month_totals = {}
        year_totals = {}

    results: Dict[str, str] = {}
    for zone in ZONE_ORDER:
        z_df = df[df["category"] == zone].copy() if not df.empty else pd.DataFrame()
        total_p_all = int(z_df["patch_count"].sum()) if not z_df.empty else 0
        if drop_empty and total_p_all <= 0:
            continue

        label = ZONE_LABELS.get(zone, zone)
        color = ZONE_COLORS.get(zone, "#2b6cb0")
        out_path = os.path.join(struct_dir, f"{zone}_coherence_summary.png")

        fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.6), dpi=180)
        ax_mw, ax_ms, ax_yr, ax_ts = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]

        if not z_df.empty:
            m_src = z_df[z_df["patch_count"] > 0] if drop_empty else z_df
            y_src = z_df[z_df["patch_count"] > 0] if drop_empty else z_df
        else:
            m_src = pd.DataFrame()
            y_src = pd.DataFrame()

        # --- Monthly Within & Share ---
        if not m_src.empty:
            m_grp = m_src.groupby("month", sort=True)[["patch_count", "high_coherence_count"]].sum()
            months = list(m_grp.index)
            n_m = len(months)
            x_m = np.arange(n_m)
            m_within = [
                (100.0 * float(r["high_coherence_count"]) / float(r["patch_count"]))
                if float(r["patch_count"]) > 0 else np.nan
                for _, r in m_grp.iterrows()
            ]
            m_share = [
                (100.0 * float(r["high_coherence_count"]) / float(month_totals.get(m, 0.0)))
                if float(month_totals.get(m, 0.0)) > 0 else np.nan
                for m, r in m_grp.iterrows()
            ]
            step = max(1, int(math.ceil(n_m / 18)))
            tick_idx = list(range(0, n_m, step))
            tick_lbl = [months[i] for i in tick_idx]
            show_labels = n_m <= 18

            # 1) Monthly Within
            b_mw = ax_mw.bar(x_m, [v if math.isfinite(v) else 0.0 for v in m_within], color=color, alpha=0.85, edgecolor="#222222", linewidth=0.3)
            ax_mw.axhline(top_percent, color="#333333", linestyle=":", linewidth=1.0, label=f"Disk baseline ({top_percent:g}%)")
            if show_labels:
                ax_mw.bar_label(b_mw, labels=[f"{v:.1f}%" if math.isfinite(v) else "" for v in m_within], padding=2, fontsize=6.5)
            ax_mw.set_xticks(tick_idx, tick_lbl, rotation=30, ha="right", fontsize=8)
            ax_mw.set_ylabel("Within Rate (%)")
            ax_mw.set_title("Monthly Within Rate（區內高 coh ÷ 區內 patch）", fontproperties=title_font, fontsize=10.5)
            ax_mw.legend(frameon=False, fontsize=8, loc="upper right")
            _style_axes(ax_mw)

            # 2) Monthly Share
            b_ms = ax_ms.bar(x_m, [v if math.isfinite(v) else 0.0 for v in m_share], color="darkorange", alpha=0.82, edgecolor="#222222", linewidth=0.3)
            if show_labels:
                ax_ms.bar_label(b_ms, labels=[f"{v:.1f}%" if math.isfinite(v) else "" for v in m_share], padding=2, fontsize=6.5)
            ax_ms.set_xticks(tick_idx, tick_lbl, rotation=30, ha="right", fontsize=8)
            ax_ms.set_ylabel("Share of All High Coh (%)")
            ax_ms.set_title("Monthly Share（區內高 coh ÷ 全部高 coh）", fontproperties=title_font, fontsize=10.5)
            _style_axes(ax_ms)
        else:
            for ax_e, t_e in (
                (ax_mw, "Monthly Within Rate"),
                (ax_ms, "Monthly Share"),
            ):
                ax_e.text(0.5, 0.5, f"No data for {label}", ha="center", va="center", transform=ax_e.transAxes)
                ax_e.set_title(t_e)

        # --- Yearly Within vs Share ---
        if not y_src.empty:
            y_grp = y_src.groupby("year", sort=True)[["patch_count", "high_coherence_count"]].sum()
            years = list(y_grp.index)
            x_y = np.arange(len(years))
            bw = 0.38
            y_within = [
                (100.0 * float(r["high_coherence_count"]) / float(r["patch_count"]))
                if float(r["patch_count"]) > 0 else 0.0
                for _, r in y_grp.iterrows()
            ]
            y_share = [
                (100.0 * float(r["high_coherence_count"]) / float(year_totals.get(y, 0.0)))
                if float(year_totals.get(y, 0.0)) > 0 else 0.0
                for y, r in y_grp.iterrows()
            ]
            bw_bar = ax_yr.bar(x_y - bw / 2, y_within, width=bw, color=color, alpha=0.88, label="Within Rate")
            bs_bar = ax_yr.bar(x_y + bw / 2, y_share, width=bw, color="darkorange", alpha=0.85, label="Share of All High")
            if len(years) <= 15:
                ax_yr.bar_label(bw_bar, labels=[f"{v:.1f}%" for v in y_within], padding=2, fontsize=7.5)
                ax_yr.bar_label(bs_bar, labels=[f"{v:.1f}%" for v in y_share], padding=2, fontsize=7.5)
            ax_yr.axhline(top_percent, color="#333333", linestyle=":", linewidth=1.0)
            ax_yr.set_xticks(x_y, years, rotation=0 if len(years) <= 10 else 25, fontsize=9)
            ax_yr.set_ylabel("Probability / Share (%)")
            ax_yr.set_title("Yearly Within vs Share（年度統計）", fontproperties=title_font, fontsize=10.5)
            ax_yr.legend(frameon=False, fontsize=8.5, loc="best")
            _style_axes(ax_yr)
        else:
            ax_yr.text(0.5, 0.5, f"No yearly data for {label}", ha="center", va="center", transform=ax_yr.transAxes)
            ax_yr.set_title("Yearly Within vs Share")

        # --- Time Series (Monthly Mean Within Rate + Mean Coherence) ---
        ts_src = z_df[z_df["patch_count"] > 0] if not z_df.empty else pd.DataFrame()
        if not ts_src.empty:
            m_rate = ts_src.groupby(ts_src["obs_dt"].dt.to_period("M"))["high_coherence_rate_within_region_pct"].mean()
            dates = m_rate.index.to_timestamp()
            ax_ts.plot(
                dates,
                m_rate.values,
                marker="o" if len(dates) <= 36 else None,
                markersize=3.2,
                linewidth=1.6,
                color=color,
                label="Monthly mean within rate",
            )
            ax_ts.axhline(top_percent, color="#333333", linestyle=":", linewidth=1.0, label=f"Disk baseline ({top_percent:g}%)")
            ax_ts.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
            for lbl_tick in ax_ts.get_xticklabels():
                lbl_tick.set_rotation(25)
                lbl_tick.set_ha("right")
            ax_ts.set_ylabel(f"Top-{top_percent:g}% Rate (%)")
            ax_ts.set_title("Time Series（長期趨勢）", fontproperties=title_font, fontsize=10.5)
            ax_ts.legend(frameon=False, fontsize=8.5, loc="best")
            _style_axes(ax_ts)
        else:
            ax_ts.text(0.5, 0.5, f"No time-series data for {label}", ha="center", va="center", transform=ax_ts.transAxes)
            ax_ts.set_title("Time Series")

        suffix = " [No-Empty]" if drop_empty else ""
        total_h_all = int(z_df["high_coherence_count"].sum()) if not z_df.empty else 0
        overall_rate = (100.0 * total_h_all / total_p_all) if total_p_all > 0 else 0.0
        fig.suptitle(
            f"{label} ({zone}) — Total Patches: {total_p_all:,} | High Coh Rate: {overall_rate:.2f}%{suffix}",
            fontsize=13.5,
            fontweight="bold",
        )
        fig.tight_layout(rect=[0, 0, 1, 0.94])
        fig.savefig(out_path, dpi=180)
        plt.close(fig)
        results[f"by_structure/{zone}_coherence_summary.png"] = out_path

    return results


def _render_chart_set(
    region_df: pd.DataFrame,
    out_dir: str,
    top_percent: float,
    drop_empty: bool = False,
) -> Dict[str, str]:
    os.makedirs(out_dir, exist_ok=True)
    agg_df = _compute_aggregate_table(region_df, drop_empty=drop_empty)

    outputs: Dict[str, str] = {}
    if not drop_empty:
        agg_csv = os.path.join(out_dir, "aggregate_region_coherence.csv")
        agg_df.to_csv(agg_csv, index=False, encoding="utf-8")
        outputs["aggregate_region_coherence.csv"] = agg_csv

        yearly_df = _compute_yearly_table(region_df, drop_empty=False)
        if not yearly_df.empty:
            yearly_csv = os.path.join(out_dir, "yearly_region_coherence.csv")
            yearly_df.to_csv(yearly_csv, index=False, encoding="utf-8")
            outputs["yearly_region_coherence.csv"] = yearly_csv

    p1 = os.path.join(out_dir, CHART_FILES[0])
    _plot_selected_region_probabilities(agg_df, p1)
    outputs[CHART_FILES[0]] = p1

    p2 = os.path.join(out_dir, CHART_FILES[1])
    _plot_category_comparison(region_df, agg_df, p2)
    outputs[CHART_FILES[1]] = p2

    p4 = os.path.join(out_dir, CHART_FILES[2])
    p6 = os.path.join(out_dir, CHART_FILES[4])
    _plot_period_probability_summary(
        region_df,
        period_freq="M",
        within_out_path=p4,
        share_out_path=p6,
        period_label="Monthly",
        drop_empty=drop_empty,
    )
    outputs[CHART_FILES[2]] = p4

    p5 = os.path.join(out_dir, CHART_FILES[3])
    _plot_timeseries(region_df, p5, top_percent, drop_empty=drop_empty)
    outputs[CHART_FILES[3]] = p5
    outputs[CHART_FILES[4]] = p6

    p7 = os.path.join(out_dir, CHART_FILES[5])
    p8 = os.path.join(out_dir, CHART_FILES[6])
    _plot_period_probability_summary(
        region_df,
        period_freq="Y",
        within_out_path=p7,
        share_out_path=p8,
        period_label="Yearly",
        drop_empty=drop_empty,
    )
    outputs[CHART_FILES[5]] = p7
    outputs[CHART_FILES[6]] = p8

    struct_outputs = _plot_by_structure_charts(
        region_df,
        out_dir=out_dir,
        top_percent=top_percent,
        drop_empty=drop_empty,
    )
    outputs.update(struct_outputs)

    return outputs


def generate_all_coherence_stats_and_plots(
    frame_csv: str,
    region_csv: str,
    output_dir: str,
    top_percent: float = 5.0,
    bottom_percent: float = 5.0,
) -> Dict[str, str]:
    """Read checkpoint CSVs, write aggregate/yearly CSVs, and render standard + no_empty PNG charts."""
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

    # 1. Standard version (all zones)
    outputs = _render_chart_set(region_df, output_dir, top_percent=top_percent, drop_empty=False)

    # 2. Clean version: drop any zone / period with no data
    no_empty_dir = os.path.join(output_dir, "no_empty")
    no_empty_outputs = _render_chart_set(
        region_df, no_empty_dir, top_percent=top_percent, drop_empty=True
    )
    for k, v in no_empty_outputs.items():
        outputs[f"no_empty/{k}"] = v

    return outputs
