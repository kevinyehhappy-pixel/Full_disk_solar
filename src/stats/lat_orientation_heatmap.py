"""Latitude x Orientation 2D Heatmaps, Polar Wind Roses, and Solar-Cycle Evolution Charts.

Implements publication-quality visualizations and histogram-based re-aggregation for
comparing Large-Scale (+ Near) solar chromospheric structures against Small-Scale
Quiet Sun fibril orientations using Column 10 (`surface_azimuth_deg`, axial [0, 180) deg,
increasing clockwise from Solar North = 0 deg toward Solar West = 90 deg).

Key visualizations
------------------
1. Polar Wind Roses (heliographic compass N, NW, W (90°), SW, S, SE, E, NE):
   - Mirrored [0°, 360°) probability-normalized radial axis (% per latitude band).
   - Red solid line (alpha=0.5) = weighted axial circular mean (switches to dotted
     if Rayleigh p >= 0.01 or R < 0.15 so noise is not misread as signal).
   - Blue dashed line (alpha=0.55) = weighted axial circular median.
   - Rim triangles for primary/secondary modes + compact badge (R, Δ, p, n_eff).
   - 4-panel structure breakdown, arbitrary multi-select subset comparison, and
     multi-radius sweep strip.
2. 2D Latitude x Orientation Heatmaps:
   - Supports Azimuth [0°, 180°) (with optional periodic wrap padding [-30°, 210°))
     AND Equatorial-Tilt (alpha = theta - 90° in [-90°, +90°)).
   - Per-latitude-band probability normalization (each column sums to 100%) +
     synchronized bottom marginal bar chart of deduplicated `n_unique_blocks` +
     hatching for low-sample bands (n_eff < 15) + periodic circular smoothing
     (sigma_theta = 5°) + overlaid red mean & blue median curves.
   - (a) 4-Panel Main Comparison (All, Selected Large+Near, Small-Scale, Diff RdBu_r
         with MWW p < 0.01 markers).
   - (b) 4-Structure Breakdown (Filament+Near, Sunspot+Near, AR Plage+Near, Small-Scale).
   - (c) Central-Meridian Limb-Free Control (|lon| <= 30°, r <= 0.80 R_sun) testing
         Hypothesis B.
   - (d) Multi-Scale 4-Panel Comparison (16px, 22px, 32px, 45px).
   - (e) Radius-Sensitivity Diagnostic Figure (R(d), |mean_az(d) - mean_az_core|,
         JS divergence, Watson U^2).
3. Time-Evolution Charts (weekly / monthly / quarterly / yearly / Carrington 27.27d /
   custom N-day re-binning from compact per-frame `.npz` histograms):
   - Epoch-Stratified 2D Heatmap Grid
   - Orientation Butterfly Diagram (Time x Latitude)
   - Time-Series of R(t) & Rayleigh-significant band fraction
   - Optional animated GIF via Pillow.
"""

from __future__ import annotations

import csv
import datetime as dt
import io
import math
import os
import sys
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import matplotlib
import matplotlib.dates as mdates
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

# Resolve project paths per docs/SORTING_MANUAL.md
_SRC_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_PROJECT_ROOT = os.path.dirname(_SRC_DIR)
for _p in (_SRC_DIR, os.path.join(_SRC_DIR, "stats")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:
    import axial_orientation_metrics as aom
except ImportError:  # pragma: no cover - verified once core-geometry-worker lands
    aom = None  # type: ignore[assignment]

# Configure math + CJK-safe fonts cleanly (DejaVu Sans first so Greek/math glyphs never warn)
plt.rcParams["font.sans-serif"] = [
    "DejaVu Sans",
    "Arial Unicode MS",
    "Microsoft JhengHei",
    "SimHei",
]
plt.rcParams["axes.unicode_minus"] = False

# ---------------------------------------------------------------------------
# Constants & Styling
# ---------------------------------------------------------------------------
DEFAULT_LAT_EDGES = np.arange(-75.0, 75.0 + 5.0, 5.0, dtype=np.float64)   # 30 bins
DEFAULT_AZ_EDGES = np.arange(0.0, 180.0 + 5.0, 5.0, dtype=np.float64)    # 36 bins
DEFAULT_ROSE_LAT_EDGES = np.arange(-75.0, 75.0 + 15.0, 15.0, dtype=np.float64)  # 10 bands

HELIO_COMPASS_TICKS = np.deg2rad(np.arange(0.0, 360.0, 45.0))
HELIO_COMPASS_LABELS = ["N", "NW", "W (90°)", "SW", "S", "SE", "E", "NE"]

COLOR_MEAN_RED = "#E63946"
COLOR_MEDIAN_BLUE = "#1D4ED8"
COLOR_MODE1 = "#B91C1C"
COLOR_MODE2 = "#7C3AED"

STRUCTURE_COLORS = {
    "all": "#334155",
    "large_selected": "#DC2626",
    "filament": "#16A34A",
    "sunspot": "#EA580C",
    "active_region": "#D97706",
    "small_scale": "#0D9488",
}

STRUCTURE_DISPLAY_NAMES = {
    "all": "All Usable Disk",
    "large_selected": "Selected Large+Near",
    "filament": "Filament+Near",
    "sunspot": "Sunspot+Near",
    "active_region": "AR Plage+Near",
    "small_scale": "Small-Scale Quiet Sun",
}

CARRINGTON_SYNODIC_DAYS = 27.2753
LOW_SAMPLE_THRESHOLD = 15


# ---------------------------------------------------------------------------
# Core Axial Helper Wrappers & Histogram-Based Exact Estimators
# ---------------------------------------------------------------------------
def _axial_dist_deg(a: float, b: float) -> float:
    """Acute axial angular difference in [0, 90] deg."""
    if not (math.isfinite(a) and math.isfinite(b)):
        return float("nan")
    if aom is not None and hasattr(aom, "axial_distance_deg"):
        return float(aom.axial_distance_deg(a, b))
    diff = abs((a - b) % 180.0)
    return float(min(diff, 180.0 - diff))


def _rayleigh_p_from_r(r_val: float, n_eff: float) -> Tuple[float, float]:
    """Return (Z, p_value) for Rayleigh test on doubled axial angles."""
    if not (math.isfinite(r_val) and math.isfinite(n_eff)) or n_eff <= 0:
        return float("nan"), 1.0
    z = float(n_eff) * (float(r_val) ** 2)
    # Berens (2009) / Zar finite-sample refinement
    if n_eff >= 1.0:
        p = math.exp(-z) * (
            1.0
            + (2.0 * z - z * z) / (4.0 * n_eff)
            - (24.0 * z - 132.0 * z * z + 76.0 * (z ** 3) - 9.0 * (z ** 4))
            / (288.0 * n_eff * n_eff)
        )
        p = float(min(1.0, max(0.0, p)))
    else:
        p = 1.0
    return z, p


def _weighted_axial_median_from_hist(
    az_centers_deg: np.ndarray, weights: np.ndarray
) -> float:
    """Compute weighted axial circular median on doubled angles 2*theta in [0, 360)."""
    w = np.asarray(weights, dtype=np.float64)
    total = float(np.sum(w))
    if total <= 0.0:
        return float("nan")
    w = w / total
    phi_data = np.deg2rad(2.0 * np.asarray(az_centers_deg, dtype=np.float64))
    # Coarse 1-deg doubled-angle grid (0.5-deg axial resolution)
    grid_phi = np.deg2rad(np.arange(0.0, 360.0, 1.0))
    diff = np.abs(phi_data[:, None] - grid_phi[None, :])
    circ_d = np.minimum(diff, 2.0 * np.pi - diff)
    losses = np.sum(w[:, None] * circ_d, axis=0)
    best_idx = int(np.argmin(losses))
    best_phi = float(grid_phi[best_idx])
    # Fine refinement (+/- 1 deg in 0.1 deg steps)
    fine_phi = (best_phi + np.deg2rad(np.linspace(-1.0, 1.0, 21))) % (2.0 * np.pi)
    diff_f = np.abs(phi_data[:, None] - fine_phi[None, :])
    circ_df = np.minimum(diff_f, 2.0 * np.pi - diff_f)
    losses_f = np.sum(w[:, None] * circ_df, axis=0)
    phi_med = float(fine_phi[int(np.argmin(losses_f))])
    return float((0.5 * np.rad2deg(phi_med)) % 180.0)


def _find_modes_from_hist(
    az_centers_deg: np.ndarray, weights: np.ndarray, sigma_deg: float = 7.0
) -> Tuple[float, float, float, float]:
    """Identify top 2 axial density modes via periodic Gaussian smoothing + find_peaks."""
    w = np.asarray(weights, dtype=np.float64)
    total = float(np.sum(w))
    if total <= 0.0 or w.size < 4:
        return float("nan"), 0.0, float("nan"), 0.0
    bin_w = 180.0 / float(w.size)
    sigma_bins = max(0.5, float(sigma_deg) / max(bin_w, 1e-6))
    p = w / total
    smooth = gaussian_filter1d(p, sigma=sigma_bins, mode="wrap")
    tiled = np.concatenate([smooth, smooth, smooth])
    n = smooth.size
    min_dist = max(1, int(round(20.0 / max(bin_w, 1e-6))))
    prom = max(1e-9, 0.12 * float(np.max(smooth)))
    peaks, _ = find_peaks(tiled, distance=min_dist, prominence=prom)
    # Keep peaks in the middle copy [n, 2n)
    mid_peaks = [int(pk - n) for pk in peaks if n <= pk < 2 * n]
    if not mid_peaks:
        best = int(np.argmax(smooth))
        return float(az_centers_deg[best]), float(smooth[best]), float("nan"), 0.0
    mid_peaks.sort(key=lambda idx: float(smooth[idx]), reverse=True)
    m1_idx = mid_peaks[0]
    m1_deg = float(az_centers_deg[m1_idx])
    m1_frac = float(smooth[m1_idx])
    if len(mid_peaks) >= 2:
        m2_idx = mid_peaks[1]
        m2_frac = float(smooth[m2_idx])
        if m2_frac >= 0.04:
            return m1_deg, m1_frac, float(az_centers_deg[m2_idx]), m2_frac
    return m1_deg, m1_frac, float("nan"), 0.0


def compute_axial_summary_from_hist(
    w_hist: np.ndarray,
    az_edges: np.ndarray,
    n_patches: int = 0,
    n_unique_blocks: int = 0,
) -> Dict[str, float]:
    """Compute exact axial circular statistics from a binned angle histogram."""
    w = np.asarray(w_hist, dtype=np.float64)
    az_edges = np.asarray(az_edges, dtype=np.float64)
    az_centers = 0.5 * (az_edges[:-1] + az_edges[1:])
    w_sum = float(np.sum(w))
    n_eff = int(n_unique_blocks) if n_unique_blocks > 0 else int(n_patches)

    if w_sum <= 0.0 or n_eff <= 0:
        return {
            "n_patches": float(n_patches),
            "n_unique_blocks": float(n_unique_blocks),
            "weight_sum": 0.0,
            "axial_mean_deg": float("nan"),
            "axial_median_deg": float("nan"),
            "mean_median_diff_deg": float("nan"),
            "equator_tilt_deg": float("nan"),
            "equator_tilt_median_deg": float("nan"),
            "resultant_R": float("nan"),
            "circular_std_deg": float("nan"),
            "rayleigh_z": float("nan"),
            "rayleigh_p": 1.0,
            "is_significant": 0.0,
            "mode1_deg": float("nan"),
            "mode1_frac": 0.0,
            "mode2_deg": float("nan"),
            "mode2_frac": 0.0,
        }

    phi = np.deg2rad(2.0 * az_centers)
    c_val = float(np.sum(w * np.cos(phi))) / w_sum
    s_val = float(np.sum(w * np.sin(phi))) / w_sum
    r_val = float(np.clip(math.hypot(c_val, s_val), 0.0, 1.0))
    mean_deg = float((0.5 * math.degrees(math.atan2(s_val, c_val))) % 180.0)
    circ_std = float(
        math.degrees(0.5 * math.sqrt(max(0.0, -2.0 * math.log(max(r_val, 1e-12)))))
    )
    med_deg = _weighted_axial_median_from_hist(az_centers, w)
    diff_deg = _axial_dist_deg(mean_deg, med_deg)
    z_val, p_val = _rayleigh_p_from_r(r_val, float(n_eff))
    is_sig = 1.0 if (p_val < 0.01 and r_val >= 0.15 and n_eff >= LOW_SAMPLE_THRESHOLD) else 0.0
    m1_deg, m1_frac, m2_deg, m2_frac = _find_modes_from_hist(az_centers, w)

    return {
        "n_patches": float(n_patches),
        "n_unique_blocks": float(n_unique_blocks),
        "weight_sum": w_sum,
        "axial_mean_deg": mean_deg,
        "axial_median_deg": med_deg,
        "mean_median_diff_deg": diff_deg,
        "equator_tilt_deg": mean_deg - 90.0,
        "equator_tilt_median_deg": med_deg - 90.0,
        "resultant_R": r_val,
        "circular_std_deg": circ_std,
        "rayleigh_z": z_val,
        "rayleigh_p": p_val,
        "is_significant": is_sig,
        "mode1_deg": m1_deg,
        "mode1_frac": m1_frac,
        "mode2_deg": m2_deg,
        "mode2_frac": m2_frac,
    }


def compare_histograms_axial(
    w_hist_a: np.ndarray,
    n_eff_a: float,
    w_hist_b: np.ndarray,
    n_eff_b: float,
    az_edges: np.ndarray,
) -> Dict[str, float]:
    """Compare two axial histograms via axial separation, JS divergence, MWW, and Watson U^2."""
    wa = np.asarray(w_hist_a, dtype=np.float64)
    wb = np.asarray(w_hist_b, dtype=np.float64)
    sa = float(np.sum(wa))
    sb = float(np.sum(wb))
    if sa <= 0.0 or sb <= 0.0 or n_eff_a < 2 or n_eff_b < 2:
        return {
            "axial_sep_deg": float("nan"),
            "js_divergence": float("nan"),
            "mww_stat": float("nan"),
            "mww_p": 1.0,
            "watson_u2": float("nan"),
            "watson_p": 1.0,
        }

    pa = wa / sa
    pb = wb / sb
    az_centers = 0.5 * (az_edges[:-1] + az_edges[1:])

    # Axial mean separation
    phi = np.deg2rad(2.0 * az_centers)
    ma = float((0.5 * math.degrees(math.atan2(float(np.sum(pa * np.sin(phi))), float(np.sum(pa * np.cos(phi)))))) % 180.0)
    mb = float((0.5 * math.degrees(math.atan2(float(np.sum(pb * np.sin(phi))), float(np.sum(pb * np.cos(phi)))))) % 180.0)
    sep = _axial_dist_deg(ma, mb)

    # Jensen-Shannon divergence (base 2 -> bounded in [0, 1])
    m_dist = 0.5 * (pa + pb)
    eps = 1e-12
    kl_a = float(np.sum(np.where(pa > 0, pa * np.log2((pa + eps) / (m_dist + eps)), 0.0)))
    kl_b = float(np.sum(np.where(pb > 0, pb * np.log2((pb + eps) / (m_dist + eps)), 0.0)))
    js_div = max(0.0, 0.5 * (kl_a + kl_b))

    # Histogram-based Mardia-Watson-Wheeler uniform scores test using effective counts
    na = float(n_eff_a)
    nb = float(n_eff_b)
    nt = na + nb
    # Pooled cumulative mid-rank per bin
    counts_a = pa * na
    counts_b = pb * nb
    pooled = counts_a + counts_b
    cum_prev = np.concatenate([[0.0], np.cumsum(pooled)[:-1]])
    mid_ranks = cum_prev + 0.5 * pooled
    beta = 2.0 * np.pi * mid_ranks / max(nt, 1.0)
    ca = float(np.sum(counts_a * np.cos(beta)))
    sa_u = float(np.sum(counts_a * np.sin(beta)))
    cb = float(np.sum(counts_b * np.cos(beta)))
    sb_u = float(np.sum(counts_b * np.sin(beta)))
    w_stat = 2.0 * ((ca * ca + sa_u * sa_u) / max(na, 1.0) + (cb * cb + sb_u * sb_u) / max(nb, 1.0))
    # Under H0, W ~ chi^2(df=2) -> p = exp(-W/2)
    mww_p = float(math.exp(-0.5 * max(0.0, w_stat)))

    # Binned two-sample Watson U^2 statistic
    fa = np.cumsum(pa)
    fb = np.cumsum(pb)
    d = fa - fb
    w_pool = pooled / max(nt, 1.0)
    d_bar = float(np.sum(d * w_pool))
    u2 = float((na * nb / max(nt, 1.0)) * np.sum(((d - d_bar) ** 2) * w_pool))
    # Asymptotic Watson U^2 survival series: P(U^2 >= u) = 2 * sum_{k=1..inf} (-1)^{k-1} exp(-2 k^2 pi^2 u)
    if u2 <= 1e-6:
        watson_p = 1.0
    else:
        acc = 0.0
        for k in range(1, 15):
            term = math.exp(-2.0 * (k * k) * (math.pi ** 2) * u2)
            acc += ((-1) ** (k - 1)) * term
            if term < 1e-12:
                break
        watson_p = float(min(1.0, max(0.0, 2.0 * acc)))

    return {
        "axial_sep_deg": sep,
        "js_divergence": js_div,
        "mww_stat": float(w_stat),
        "mww_p": mww_p,
        "watson_u2": u2,
        "watson_p": watson_p,
    }


def _rebin_angle_hist(
    hist: np.ndarray, src_edges: np.ndarray, dst_bins: int
) -> Tuple[np.ndarray, np.ndarray]:
    """Rebin an [0, 180) angle histogram cleanly to `dst_bins` uniform bins."""
    h = np.asarray(hist, dtype=np.float64)
    src_centers = 0.5 * (src_edges[:-1] + src_edges[1:])
    dst_edges = np.linspace(0.0, 180.0, int(dst_bins) + 1)
    if h.size == dst_bins and np.allclose(src_edges, dst_edges):
        return h.copy(), dst_edges
    rebinned, _ = np.histogram(src_centers, bins=dst_edges, weights=h)
    return rebinned.astype(np.float64), dst_edges


def periodic_smooth_2d(
    pct_grid: np.ndarray,
    valid_cols: np.ndarray,
    az_bin_width_deg: float = 5.0,
    lat_bin_width_deg: float = 5.0,
    sigma_az_deg: float = 5.0,
    sigma_lat_deg: float = 2.5,
) -> np.ndarray:
    """Periodic Gaussian smoothing along orientation (axis=0, wrapping 0≡180) + optional lat smoothing.

    Parameters
    ----------
    pct_grid : (n_az, n_lat) per-column normalized percentage grid (columns sum to 100 or 0/NaN).
    valid_cols : (n_lat,) boolean mask indicating populated latitude bands.
    """
    out = np.where(np.isfinite(pct_grid), pct_grid, 0.0).astype(np.float64)
    if out.size == 0:
        return out

    sigma_az_bins = max(0.0, float(sigma_az_deg) / max(az_bin_width_deg, 1e-6))
    if sigma_az_bins > 0.05:
        out = gaussian_filter1d(out, sigma=sigma_az_bins, axis=0, mode="wrap")

    sigma_lat_bins = max(0.0, float(sigma_lat_deg) / max(lat_bin_width_deg, 1e-6))
    if sigma_lat_bins > 0.05 and np.count_nonzero(valid_cols) >= 3:
        mask_f = valid_cols.astype(np.float64)[None, :]
        num = gaussian_filter1d(out * mask_f, sigma=sigma_lat_bins, axis=1, mode="nearest")
        den = gaussian_filter1d(mask_f, sigma=sigma_lat_bins, axis=1, mode="nearest")
        out = np.where(den > 1e-6, num / np.maximum(den, 1e-6), 0.0)

    # Re-normalize every valid latitude column so it sums strictly to 100%
    col_sums = np.sum(out, axis=0)
    for j in range(out.shape[1]):
        if valid_cols[j] and col_sums[j] > 1e-12:
            out[:, j] = 100.0 * out[:, j] / col_sums[j]
        else:
            out[:, j] = np.nan
    return out


# ---------------------------------------------------------------------------
# 2D Grid Builders (Raw Patches OR Aggregated Histograms)
# ---------------------------------------------------------------------------
def build_2d_grid_from_histogram(
    w_hist_lat_az: np.ndarray,
    count_hist_lat_az: np.ndarray,
    n_unique_lat: np.ndarray,
    lat_edges: np.ndarray = DEFAULT_LAT_EDGES,
    az_edges: np.ndarray = DEFAULT_AZ_EDGES,
    sigma_az_deg: float = 5.0,
    sigma_lat_deg: float = 2.5,
) -> Dict[str, Any]:
    """Build normalized + periodically smoothed 2D grid & per-band stats from `(n_lat, n_az)` histograms."""
    w_la = np.asarray(w_hist_lat_az, dtype=np.float64)
    c_la = np.asarray(count_hist_lat_az, dtype=np.float64)
    n_uniq = np.asarray(n_unique_lat, dtype=np.int64)
    lat_edges = np.asarray(lat_edges, dtype=np.float64)
    az_edges = np.asarray(az_edges, dtype=np.float64)
    n_lat = len(lat_edges) - 1
    n_az = len(az_edges) - 1

    if w_la.shape != (n_lat, n_az):
        raise ValueError(f"Expected w_hist shape {(n_lat, n_az)}, got {w_la.shape}")

    # Transpose to (n_az, n_lat) for plotting (Y=angle, X=latitude)
    w_al = w_la.T
    c_al = c_la.T
    col_w = np.sum(w_al, axis=0)
    n_patches_lat = np.sum(c_al, axis=0).astype(np.int64)
    valid_cols = (col_w > 0.0) & (n_patches_lat > 0)

    pct_grid = np.full((n_az, n_lat), np.nan, dtype=np.float64)
    for j in range(n_lat):
        if valid_cols[j]:
            pct_grid[:, j] = 100.0 * w_al[:, j] / col_w[j]

    az_bw = float(az_edges[1] - az_edges[0]) if n_az > 0 else 5.0
    lat_bw = float(lat_edges[1] - lat_edges[0]) if n_lat > 0 else 5.0
    smoothed_pct = periodic_smooth_2d(
        pct_grid,
        valid_cols=valid_cols,
        az_bin_width_deg=az_bw,
        lat_bin_width_deg=lat_bw,
        sigma_az_deg=sigma_az_deg,
        sigma_lat_deg=sigma_lat_deg,
    )

    band_stats: List[Dict[str, float]] = []
    for j in range(n_lat):
        st = compute_axial_summary_from_hist(
            w_la[j],
            az_edges=az_edges,
            n_patches=int(n_patches_lat[j]),
            n_unique_blocks=int(n_uniq[j]),
        )
        st["lat_min_deg"] = float(lat_edges[j])
        st["lat_max_deg"] = float(lat_edges[j + 1])
        st["lat_center_deg"] = 0.5 * (float(lat_edges[j]) + float(lat_edges[j + 1]))
        band_stats.append(st)

    overall_w = np.sum(w_la, axis=0)
    overall_stats = compute_axial_summary_from_hist(
        overall_w,
        az_edges=az_edges,
        n_patches=int(np.sum(n_patches_lat)),
        n_unique_blocks=int(np.sum(n_uniq)),
    )

    return {
        "lat_edges": lat_edges,
        "az_edges": az_edges,
        "raw_counts": c_al,
        "weighted_counts": w_al,
        "w_hist_lat_az": w_la,
        "c_hist_lat_az": c_la,
        "pct_grid": pct_grid,
        "smoothed_pct": smoothed_pct,
        "valid_cols": valid_cols,
        "n_patches": n_patches_lat,
        "n_unique_blocks": n_uniq,
        "band_stats": band_stats,
        "overall_stats": overall_stats,
    }


def build_2d_lat_orientation_grid(
    lat_deg: np.ndarray,
    az_deg: np.ndarray,
    weights: np.ndarray,
    lat_edges: np.ndarray = DEFAULT_LAT_EDGES,
    az_edges: np.ndarray = DEFAULT_AZ_EDGES,
    cx: Optional[np.ndarray] = None,
    cy: Optional[np.ndarray] = None,
    coherence: Optional[np.ndarray] = None,
    block_size: Optional[float] = None,
    sigma_az_deg: float = 5.0,
    sigma_lat_deg: float = 2.5,
) -> Dict[str, Any]:
    """Build 2D latitude x orientation grid directly from per-patch arrays (for GUI / single-frame)."""
    lat = np.asarray(lat_deg, dtype=np.float64)
    az = np.asarray(az_deg, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    lat_edges = np.asarray(lat_edges, dtype=np.float64)
    az_edges = np.asarray(az_edges, dtype=np.float64)
    n_lat = len(lat_edges) - 1
    n_az = len(az_edges) - 1

    valid = (
        np.isfinite(lat)
        & np.isfinite(az)
        & np.isfinite(w)
        & (w > 0.0)
        & (lat >= lat_edges[0])
        & (lat <= lat_edges[-1])
    )
    lat_v = lat[valid]
    az_v = np.mod(az[valid], 180.0)
    w_v = w[valid]

    w_hist, _, _ = np.histogram2d(lat_v, az_v, bins=[lat_edges, az_edges], weights=w_v)
    c_hist, _, _ = np.histogram2d(lat_v, az_v, bins=[lat_edges, az_edges])

    # Compute deduplicated block counts per latitude band
    n_uniq = np.zeros(n_lat, dtype=np.int64)
    if (
        cx is not None
        and cy is not None
        and coherence is not None
        and block_size is not None
        and block_size > 0
        and lat_v.size > 0
    ):
        cx_v = np.asarray(cx, dtype=np.float64)[valid]
        cy_v = np.asarray(cy, dtype=np.float64)[valid]
        coh_v = np.asarray(coherence, dtype=np.float64)[valid]
        lat_idx = np.clip(np.searchsorted(lat_edges, lat_v, side="right") - 1, 0, n_lat - 1)
        for j in range(n_lat):
            sel = np.flatnonzero(lat_idx == j)
            if sel.size == 0:
                continue
            if aom is not None and hasattr(aom, "deduplicate_spatial_blocks"):
                uniq_idx = aom.deduplicate_spatial_blocks(
                    cx_v[sel], cy_v[sel], coh_v[sel], float(block_size)
                )
                n_uniq[j] = int(len(uniq_idx))
            else:
                bx = np.floor(cx_v[sel] / float(block_size)).astype(np.int64)
                by = np.floor(cy_v[sel] / float(block_size)).astype(np.int64)
                n_uniq[j] = int(len(set(zip(bx.tolist(), by.tolist()))))
    else:
        n_uniq = np.sum(c_hist, axis=1).astype(np.int64)

    grid = build_2d_grid_from_histogram(
        w_hist_lat_az=w_hist,
        count_hist_lat_az=c_hist,
        n_unique_lat=n_uniq,
        lat_edges=lat_edges,
        az_edges=az_edges,
        sigma_az_deg=sigma_az_deg,
        sigma_lat_deg=sigma_lat_deg,
    )

    # If raw arrays & aom are available, refine overall & per-band stats directly with exact aom
    if aom is not None and hasattr(aom, "compute_axial_summary") and lat_v.size > 0:
        cx_v = np.asarray(cx, dtype=np.float64)[valid] if cx is not None else None
        cy_v = np.asarray(cy, dtype=np.float64)[valid] if cy is not None else None
        coh_v = np.asarray(coherence, dtype=np.float64)[valid] if coherence is not None else None
        lat_idx = np.clip(np.searchsorted(lat_edges, lat_v, side="right") - 1, 0, n_lat - 1)
        for j in range(n_lat):
            sel = np.flatnonzero(lat_idx == j)
            if sel.size == 0:
                continue
            exact = aom.compute_axial_summary(
                az_v[sel],
                w_v[sel],
                cx=cx_v[sel] if cx_v is not None else None,
                cy=cy_v[sel] if cy_v is not None else None,
                coherence=coh_v[sel] if coh_v is not None else None,
                block_size=block_size,
            )
            exact["lat_min_deg"] = float(lat_edges[j])
            exact["lat_max_deg"] = float(lat_edges[j + 1])
            exact["lat_center_deg"] = 0.5 * (float(lat_edges[j]) + float(lat_edges[j + 1]))
            grid["band_stats"][j].update(exact)
        grid["overall_stats"].update(
            aom.compute_axial_summary(
                az_v,
                w_v,
                cx=cx_v,
                cy=cy_v,
                coherence=coh_v,
                block_size=block_size,
            )
        )
    return grid


# ---------------------------------------------------------------------------
# 1. Polar Wind Rose Renderers
# ---------------------------------------------------------------------------
def _format_p_short(p: float) -> str:
    if not math.isfinite(p):
        return "n/a"
    if p < 1e-4:
        return "<1e-4"
    if p < 1e-2:
        return f"{p:.1e}"
    return f"{p:.2f}"


def draw_single_wind_rose(
    ax: matplotlib.axes.Axes,
    w_hist: np.ndarray,
    az_edges: np.ndarray = DEFAULT_AZ_EDGES,
    stats: Optional[Dict[str, float]] = None,
    n_patches: int = 0,
    n_unique_blocks: int = 0,
    title: str = "",
    bar_color: str = "#0D9488",
    bar_alpha: float = 0.72,
    rose_bins: int = 18,
    overlay_hist: Optional[np.ndarray] = None,
    overlay_color: str = "#DC2626",
    overlay_label: Optional[str] = None,
    base_label: Optional[str] = None,
    show_badge: bool = True,
    show_legend: bool = False,
    r_max_override: Optional[float] = None,
) -> float:
    """Draw one mirrored [0°, 360°) probability-normalized heliographic polar wind rose.

    Overlays:
    - Red solid line (alpha=0.5) = weighted axial circular mean (dotted if p>=0.01 or R<0.15)
    - Blue dashed line (alpha=0.55) = weighted axial circular median
    - Small rim triangles for primary (mode1) & secondary (mode2) peaks
    - Compact badge: R, Δ, p, n_eff
    """
    w = np.asarray(w_hist, dtype=np.float64)
    az_edges = np.asarray(az_edges, dtype=np.float64)
    if stats is None:
        stats = compute_axial_summary_from_hist(
            w, az_edges=az_edges, n_patches=n_patches, n_unique_blocks=n_unique_blocks
        )

    w_rb, rb_edges = _rebin_angle_hist(w, az_edges, rose_bins)
    centers_deg = 0.5 * (rb_edges[:-1] + rb_edges[1:])
    bw_deg = float(rb_edges[1] - rb_edges[0])
    total = float(np.sum(w_rb))
    pct = (100.0 * w_rb / total) if total > 0.0 else np.zeros_like(w_rb)

    # Mirror [0, 180) -> [0, 360)
    rose_theta = np.deg2rad(np.concatenate([centers_deg, centers_deg + 180.0]))
    rose_pct = np.concatenate([pct, pct])

    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    ax.set_xticks(HELIO_COMPASS_TICKS)
    ax.set_xticklabels(HELIO_COMPASS_LABELS, fontsize=7.5, fontweight="bold")
    ax.tick_params(axis="x", pad=2)

    ax.bar(
        rose_theta,
        rose_pct,
        width=np.deg2rad(bw_deg * 0.90),
        align="center",
        color=bar_color,
        alpha=bar_alpha,
        edgecolor="white",
        linewidth=0.45,
        label=base_label,
        zorder=2,
    )

    peak_val = float(np.max(rose_pct)) if rose_pct.size else 10.0

    # Optional overlaid step outline (e.g. Large+Near over Small-Scale)
    if overlay_hist is not None:
        ov_rb, _ = _rebin_angle_hist(overlay_hist, az_edges, rose_bins)
        ov_tot = float(np.sum(ov_rb))
        if ov_tot > 0.0:
            ov_pct = 100.0 * ov_rb / ov_tot
            ov_rose = np.concatenate([ov_pct, ov_pct, [ov_pct[0]]])
            ov_th = np.deg2rad(
                np.concatenate([centers_deg, centers_deg + 180.0, [centers_deg[0] + 360.0]])
            )
            ax.plot(
                ov_th,
                ov_rose,
                color=overlay_color,
                linewidth=1.8,
                alpha=0.92,
                label=overlay_label,
                zorder=4,
            )
            peak_val = max(peak_val, float(np.max(ov_pct)))

    r_max = float(r_max_override) if (r_max_override and r_max_override > 0) else max(10.0, peak_val * 1.24)
    ax.set_ylim(0.0, r_max)
    r_ticks = np.linspace(0.0, r_max, 4)[1:]
    ax.set_yticks(r_ticks)
    ax.set_yticklabels([f"{v:.0f}%" for v in r_ticks], fontsize=6.5, color="#475569")
    ax.set_rlabel_position(22.5)
    ax.grid(alpha=0.38, linestyle=":", linewidth=0.6)

    # Mean (Red solid alpha=0.5, dotted if p>=0.01 or R<0.15) & Median (Blue dashed alpha=0.55)
    mean_deg = float(stats.get("axial_mean_deg", float("nan")))
    med_deg = float(stats.get("axial_median_deg", float("nan")))
    r_val = float(stats.get("resultant_R", float("nan")))
    p_val = float(stats.get("rayleigh_p", 1.0))
    diff_deg = float(stats.get("mean_median_diff_deg", float("nan")))
    n_eff = int(round(float(stats.get("n_unique_blocks", stats.get("n_patches", 0)))))
    m1_deg = float(stats.get("mode1_deg", float("nan")))
    m2_deg = float(stats.get("mode2_deg", float("nan")))

    is_sig = (math.isfinite(p_val) and p_val < 0.01) and (math.isfinite(r_val) and r_val >= 0.15)

    if math.isfinite(mean_deg) and total > 0.0:
        th_m = math.radians(mean_deg)
        ls_mean = "-" if is_sig else ":"
        ax.plot(
            [th_m, th_m + math.pi],
            [r_max * 0.96, r_max * 0.96],
            color=COLOR_MEAN_RED,
            alpha=0.50,
            linewidth=2.3,
            linestyle=ls_mean,
            label="Axial Mean" + ("" if is_sig else " (n.s.)"),
            zorder=6,
        )

    if math.isfinite(med_deg) and total > 0.0:
        th_med = math.radians(med_deg)
        ax.plot(
            [th_med, th_med + math.pi],
            [r_max * 0.96, r_max * 0.96],
            color=COLOR_MEDIAN_BLUE,
            alpha=0.55,
            linewidth=2.0,
            linestyle="--",
            label="Axial Median",
            zorder=7,
        )

    # Small rim triangles for primary & secondary modes
    if math.isfinite(m1_deg) and total > 0.0:
        th1 = math.radians(m1_deg)
        ax.plot(
            [th1, th1 + math.pi],
            [r_max * 0.99, r_max * 0.99],
            linestyle="None",
            marker="v",
            markersize=4.5,
            color=COLOR_MODE1,
            alpha=0.85,
            clip_on=False,
            zorder=8,
        )
    if math.isfinite(m2_deg) and total > 0.0:
        th2 = math.radians(m2_deg)
        ax.plot(
            [th2, th2 + math.pi],
            [r_max * 0.99, r_max * 0.99],
            linestyle="None",
            marker="^",
            markersize=4.0,
            color=COLOR_MODE2,
            alpha=0.80,
            clip_on=False,
            zorder=8,
        )

    if title:
        ax.set_title(title, fontsize=9.0, fontweight="bold", pad=11)

    if show_badge:
        r_str = f"{r_val:.2f}" if math.isfinite(r_val) else "n/a"
        d_str = f"{diff_deg:.1f}°" if math.isfinite(diff_deg) else "n/a"
        p_str = _format_p_short(p_val)
        badge = f"R={r_str} | Δ={d_str}\np={p_str} | n={n_eff}"
        ax.text(
            0.02,
            -0.14,
            badge,
            transform=ax.transAxes,
            fontsize=6.8,
            va="top",
            ha="left",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#F8FAFC", edgecolor="#CBD5E1", alpha=0.92),
        )

    if show_legend:
        ax.legend(loc="upper right", bbox_to_anchor=(1.32, 1.12), fontsize=6.5, frameon=True)

    return r_max


def _collapse_lat_bands(
    grid: Dict[str, Any], target_lat_edges: np.ndarray = DEFAULT_ROSE_LAT_EDGES
) -> List[Dict[str, Any]]:
    """Aggregate fine latitude bins (e.g. 5°) of a 2D grid into coarser wind-rose bands (e.g. 15°)."""
    src_edges = grid["lat_edges"]
    src_centers = 0.5 * (src_edges[:-1] + src_edges[1:])
    az_edges = grid["az_edges"]
    w_la = grid["w_hist_lat_az"]
    c_la = grid["c_hist_lat_az"]
    n_uniq = grid["n_unique_blocks"]

    bands: List[Dict[str, Any]] = []
    # Order North (+lat) at top -> South (-lat) at bottom
    n_bands = len(target_lat_edges) - 1
    for b_idx in range(n_bands - 1, -1, -1):
        lo = float(target_lat_edges[b_idx])
        hi = float(target_lat_edges[b_idx + 1])
        if b_idx == n_bands - 1:
            sel = (src_centers >= lo) & (src_centers <= hi)
        else:
            sel = (src_centers >= lo) & (src_centers < hi)
        w_sum = np.sum(w_la[sel], axis=0) if np.any(sel) else np.zeros(len(az_edges) - 1)
        c_sum = int(np.sum(c_la[sel])) if np.any(sel) else 0
        u_sum = int(np.sum(n_uniq[sel])) if np.any(sel) else 0
        st = compute_axial_summary_from_hist(w_sum, az_edges=az_edges, n_patches=c_sum, n_unique_blocks=u_sum)
        bands.append(
            {
                "lat_min": lo,
                "lat_max": hi,
                "w_hist": w_sum,
                "n_patches": c_sum,
                "n_unique_blocks": u_sum,
                "stats": st,
            }
        )
    return bands


def _add_wind_rose_legend_footer(fig: plt.Figure) -> None:
    handles = [
        plt.Line2D([0], [0], color=COLOR_MEAN_RED, lw=2.3, alpha=0.55, ls="-", label="Weighted Axial Mean (p<0.01 & R≥0.15)"),
        plt.Line2D([0], [0], color=COLOR_MEAN_RED, lw=2.3, alpha=0.55, ls=":", label="Axial Mean (not significant / noise)"),
        plt.Line2D([0], [0], color=COLOR_MEDIAN_BLUE, lw=2.0, alpha=0.60, ls="--", label="Weighted Axial Median"),
        plt.Line2D([0], [0], color=COLOR_MODE1, marker="v", lw=0, markersize=5, label="Primary Mode"),
        plt.Line2D([0], [0], color=COLOR_MODE2, marker="^", lw=0, markersize=5, label="Secondary Mode"),
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=5,
        fontsize=7.8,
        frameon=True,
        facecolor="#F8FAFC",
        edgecolor="#CBD5E1",
        bbox_to_anchor=(0.5, 0.005),
    )


def plot_wind_rose_4panel_structures(
    grids_by_structure: Dict[str, Dict[str, Any]],
    output_path: Optional[str] = None,
    title: str = "4-Structure Orientation Wind Rose Breakdown",
    lat_band_edges: Optional[np.ndarray] = None,
    by_latitude: bool = False,
    rose_bins: int = 18,
    fig: Optional[plt.Figure] = None,
) -> plt.Figure:
    """Plot 4-panel structure breakdown: Filament+Near, Sunspot+Near, AR Plage+Near, Small-Scale.

    If `by_latitude=False`, renders a crisp 1x4 disk-wide overview (great for GUI & summary).
    If `by_latitude=True`, renders an (n_bands x 4) North-to-South latitude matrix.
    """
    keys = ["filament", "sunspot", "active_region", "small_scale"]
    if not by_latitude:
        created = fig is None
        if fig is None:
            fig = plt.figure(figsize=(15.5, 4.7), dpi=150)
        else:
            fig.clear()
        axes = [fig.add_subplot(1, 4, i + 1, projection="polar") for i in range(4)]
        for ax, key in zip(axes, keys):
            g = grids_by_structure.get(key)
            if g is None:
                ax.set_title(f"{STRUCTURE_DISPLAY_NAMES[key]}\n(no data)", fontsize=9)
                continue
            w_all = np.sum(g["w_hist_lat_az"], axis=0)
            draw_single_wind_rose(
                ax,
                w_all,
                az_edges=g["az_edges"],
                stats=g["overall_stats"],
                title=STRUCTURE_DISPLAY_NAMES[key],
                bar_color=STRUCTURE_COLORS[key],
                rose_bins=rose_bins,
                show_badge=True,
            )
        fig.suptitle(title, fontsize=12.5, fontweight="bold", y=0.98)
        _add_wind_rose_legend_footer(fig)
        fig.subplots_adjust(left=0.04, right=0.96, top=0.82, bottom=0.20, wspace=0.32)
    else:
        lat_edges = lat_band_edges if lat_band_edges is not None else np.array([-60.0, -30.0, -10.0, 10.0, 30.0, 60.0])
        collapsed = {k: _collapse_lat_bands(grids_by_structure[k], lat_edges) for k in keys if k in grids_by_structure}
        n_rows = len(lat_edges) - 1
        created = fig is None
        if fig is None:
            fig = plt.figure(figsize=(14.5, max(5.5, n_rows * 2.8 + 1.4)), dpi=140)
        else:
            fig.clear()
        for r_idx in range(n_rows):
            for c_idx, key in enumerate(keys):
                ax = fig.add_subplot(n_rows, 4, r_idx * 4 + c_idx + 1, projection="polar")
                if key not in collapsed:
                    continue
                b = collapsed[key][r_idx]
                sub_title = STRUCTURE_DISPLAY_NAMES[key] if r_idx == 0 else ""
                if c_idx == 0:
                    lat_lbl = f"[{b['lat_min']:+.0f}°, {b['lat_max']:+.0f}°]"
                    sub_title = f"{sub_title}\n{lat_lbl}" if sub_title else lat_lbl
                draw_single_wind_rose(
                    ax,
                    b["w_hist"],
                    az_edges=grids_by_structure[key]["az_edges"],
                    stats=b["stats"],
                    title=sub_title,
                    bar_color=STRUCTURE_COLORS[key],
                    rose_bins=rose_bins,
                    show_badge=True,
                )
        fig.suptitle(title, fontsize=13.0, fontweight="bold", y=0.99)
        _add_wind_rose_legend_footer(fig)
        fig.subplots_adjust(left=0.05, right=0.96, top=0.92, bottom=0.08, hspace=0.52, wspace=0.34)

    if output_path:
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        fig.savefig(output_path, dpi=160, bbox_inches="tight")
        if created:
            plt.close(fig)
    return fig


def plot_wind_rose_subset_comparison(
    grid_all: Dict[str, Any],
    grid_large: Dict[str, Any],
    grid_small: Dict[str, Any],
    selected_label: str = "Selected Large+Near",
    lat_band_edges: Optional[np.ndarray] = None,
    output_path: Optional[str] = None,
    title: str = "Wind Rose Comparison: All vs Selected Large+Near vs Small-Scale",
    rose_bins: int = 18,
    fig: Optional[plt.Figure] = None,
) -> plt.Figure:
    """Plot arbitrary multi-select subset comparison (All | Selected Large+Near | Small-Scale | Overlay)."""
    created = fig is None
    if lat_band_edges is None:
        lat_band_edges = np.array([-60.0, -35.0, -15.0, 0.0, 15.0, 35.0, 60.0])

    b_all = _collapse_lat_bands(grid_all, lat_band_edges)
    b_lrg = _collapse_lat_bands(grid_large, lat_band_edges)
    b_sml = _collapse_lat_bands(grid_small, lat_band_edges)
    n_rows = len(b_all)

    if fig is None:
        fig = plt.figure(figsize=(15.5, max(6.0, n_rows * 2.65 + 1.5)), dpi=140)
    else:
        fig.clear()

    col_headers = ["All Usable Disk", selected_label, "Small-Scale Quiet Sun", "Overlay (Small fill + Large line)"]
    for r_idx in range(n_rows):
        lat_lbl = f"[{b_all[r_idx]['lat_min']:+.0f}°, {b_all[r_idx]['lat_max']:+.0f}°]"
        # Col 0: All
        ax0 = fig.add_subplot(n_rows, 4, r_idx * 4 + 1, projection="polar")
        t0 = f"{col_headers[0]}\n{lat_lbl}" if r_idx == 0 else lat_lbl
        draw_single_wind_rose(
            ax0, b_all[r_idx]["w_hist"], az_edges=grid_all["az_edges"],
            stats=b_all[r_idx]["stats"], title=t0, bar_color=STRUCTURE_COLORS["all"],
            rose_bins=rose_bins, show_badge=True,
        )
        # Col 1: Selected Large+Near
        ax1 = fig.add_subplot(n_rows, 4, r_idx * 4 + 2, projection="polar")
        draw_single_wind_rose(
            ax1, b_lrg[r_idx]["w_hist"], az_edges=grid_large["az_edges"],
            stats=b_lrg[r_idx]["stats"], title=col_headers[1] if r_idx == 0 else "",
            bar_color=STRUCTURE_COLORS["large_selected"], rose_bins=rose_bins, show_badge=True,
        )
        # Col 2: Small-Scale
        ax2 = fig.add_subplot(n_rows, 4, r_idx * 4 + 3, projection="polar")
        draw_single_wind_rose(
            ax2, b_sml[r_idx]["w_hist"], az_edges=grid_small["az_edges"],
            stats=b_sml[r_idx]["stats"], title=col_headers[2] if r_idx == 0 else "",
            bar_color=STRUCTURE_COLORS["small_scale"], rose_bins=rose_bins, show_badge=True,
        )
        # Col 3: Overlay (Small-Scale teal fill + Large+Near crimson step outline)
        ax3 = fig.add_subplot(n_rows, 4, r_idx * 4 + 4, projection="polar")
        draw_single_wind_rose(
            ax3, b_sml[r_idx]["w_hist"], az_edges=grid_small["az_edges"],
            stats=b_lrg[r_idx]["stats"], title=col_headers[3] if r_idx == 0 else "",
            bar_color=STRUCTURE_COLORS["small_scale"], bar_alpha=0.45,
            overlay_hist=b_lrg[r_idx]["w_hist"], overlay_color=STRUCTURE_COLORS["large_selected"],
            rose_bins=rose_bins, show_badge=False,
        )
        # Compact separation badge for overlay
        cmp = compare_histograms_axial(
            b_lrg[r_idx]["w_hist"], b_lrg[r_idx]["n_unique_blocks"],
            b_sml[r_idx]["w_hist"], b_sml[r_idx]["n_unique_blocks"],
            grid_all["az_edges"],
        )
        sep_s = f"{cmp['axial_sep_deg']:.1f}°" if math.isfinite(cmp["axial_sep_deg"]) else "n/a"
        p_s = _format_p_short(cmp["mww_p"])
        ax3.text(
            0.02, -0.14, f"Δθ(L-S)={sep_s}\nMWW p={p_s}",
            transform=ax3.transAxes, fontsize=6.8, va="top", ha="left",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#FEF2F2", edgecolor="#FCA5A5", alpha=0.92),
        )

    fig.suptitle(title, fontsize=12.5, fontweight="bold", y=0.992)
    _add_wind_rose_legend_footer(fig)
    fig.subplots_adjust(left=0.04, right=0.96, top=0.93, bottom=0.07, hspace=0.54, wspace=0.34)

    if output_path:
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
        if created:
            plt.close(fig)
    return fig


def plot_wind_rose_radius_sweep(
    grids_large_by_radius: Sequence[Dict[str, Any]],
    grids_small_by_radius: Sequence[Dict[str, Any]],
    radius_labels: Sequence[str],
    output_path: Optional[str] = None,
    title: str = "Multi-Radius Sweep Strip — Axial Mean (Red) & Median (Blue) Shift",
    rose_bins: int = 18,
    fig: Optional[plt.Figure] = None,
) -> plt.Figure:
    """Plot side-by-side wind rose strip across near-radii highlighting how red/blue lines shift."""
    n_r = len(radius_labels)
    if n_r == 0:
        raise ValueError("radius_labels must be non-empty.")
    created = fig is None
    if fig is None:
        fig = plt.figure(figsize=(max(11.0, 3.6 * n_r), 8.2), dpi=150)
    else:
        fig.clear()

    gs = gridspec.GridSpec(3, n_r, height_ratios=[1.0, 1.0, 0.72], hspace=0.68, wspace=0.34, figure=fig)

    mean_l, med_l, r_l = [], [], []
    mean_s, med_s, r_s = [], [], []
    for idx, lbl in enumerate(radius_labels):
        gl = grids_large_by_radius[idx]
        gs_d = grids_small_by_radius[idx]
        wl = np.sum(gl["w_hist_lat_az"], axis=0)
        ws = np.sum(gs_d["w_hist_lat_az"], axis=0)
        stl = gl["overall_stats"]
        sts = gs_d["overall_stats"]

        ax_top = fig.add_subplot(gs[0, idx], projection="polar")
        draw_single_wind_rose(
            ax_top, wl, az_edges=gl["az_edges"], stats=stl,
            title=f"Large+Near ({lbl})", bar_color=STRUCTURE_COLORS["large_selected"],
            rose_bins=rose_bins, show_badge=True,
        )
        ax_mid = fig.add_subplot(gs[1, idx], projection="polar")
        draw_single_wind_rose(
            ax_mid, ws, az_edges=gs_d["az_edges"], stats=sts,
            title=f"Small-Scale ({lbl})", bar_color=STRUCTURE_COLORS["small_scale"],
            rose_bins=rose_bins, show_badge=True,
        )
        mean_l.append(stl["axial_mean_deg"])
        med_l.append(stl["axial_median_deg"])
        r_l.append(stl["resultant_R"])
        mean_s.append(sts["axial_mean_deg"])
        med_s.append(sts["axial_median_deg"])
        r_s.append(sts["resultant_R"])

    # Bottom trajectory panel showing how red mean, blue median, and R shift across radii
    bottom_sub = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[2, :], wspace=0.28)
    ax_traj_l = fig.add_subplot(bottom_sub[0, 0])
    ax_traj_r = fig.add_subplot(bottom_sub[0, 1])
    x = np.arange(n_r)

    ax_traj_l.plot(x, mean_l, "o-", color=COLOR_MEAN_RED, lw=2.0, label="Large+Near Mean (Red)")
    ax_traj_l.plot(x, med_l, "s--", color=COLOR_MEDIAN_BLUE, lw=1.8, label="Large+Near Median (Blue)")
    ax_traj_l.plot(x, mean_s, "o:", color="#0F766E", lw=1.8, label="Small-Scale Mean")
    ax_traj_l.set_xticks(x)
    ax_traj_l.set_xticklabels(radius_labels, fontsize=8.5)
    ax_traj_l.set_ylabel("Surface Azimuth (°)")
    ax_traj_l.set_ylim(0.0, 180.0)
    ax_traj_l.set_title("Mean / Median Orientation Shift vs Near Radius", fontsize=9.5, fontweight="bold")
    ax_traj_l.grid(True, linestyle=":", alpha=0.5)
    ax_traj_l.legend(fontsize=7.5, loc="best")

    ax_traj_r.plot(x, r_l, "o-", color=STRUCTURE_COLORS["large_selected"], lw=2.0, label="Large+Near R")
    ax_traj_r.plot(x, r_s, "s-", color=STRUCTURE_COLORS["small_scale"], lw=2.0, label="Small-Scale R")
    ax_traj_r.set_xticks(x)
    ax_traj_r.set_xticklabels(radius_labels, fontsize=8.5)
    ax_traj_r.set_ylabel("Resultant Length R")
    ax_traj_r.set_ylim(0.0, max(0.6, float(np.nanmax(r_l + r_s + [0.3])) * 1.25))
    ax_traj_r.set_title("Orientation Concentration R vs Near Radius", fontsize=9.5, fontweight="bold")
    ax_traj_r.grid(True, linestyle=":", alpha=0.5)
    ax_traj_r.legend(fontsize=7.5, loc="best")

    fig.suptitle(title, fontsize=12.5, fontweight="bold", y=0.985)
    fig.subplots_adjust(left=0.06, right=0.96, top=0.88, bottom=0.08)

    if output_path:
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        fig.savefig(output_path, dpi=160, bbox_inches="tight")
        if created:
            plt.close(fig)
    return fig


# ---------------------------------------------------------------------------
# 2. 2D Latitude x Orientation Heatmap Renderers
# ---------------------------------------------------------------------------
DEFAULT_HEATMAP_CMAP = "YlGnBu_r"  # Yellow = highest density, Deep Blue = lowest


def _prepare_heatmap_y_axis(
    z_az_lat: np.ndarray,
    az_edges: np.ndarray,
    view_mode: str = "azimuth",
    periodic_pad: bool = False,
    pad_deg: float = 30.0,
    stitch_dual: bool = False,
) -> Tuple[np.ndarray, np.ndarray, str, Tuple[float, float], List[float]]:
    """Transform `(n_az, n_lat)` array for Azimuth [0,180) (or dual-stitched [0,360)) or Equatorial Tilt [-90,90) (or [-90,270))."""
    az_edges = np.asarray(az_edges, dtype=np.float64)
    bw = float(az_edges[1] - az_edges[0])
    if view_mode == "equatorial_tilt":
        if stitch_dual:
            z_dual = np.vstack([z_az_lat, z_az_lat])
            y_edges = np.concatenate([az_edges - 90.0, az_edges[1:] + 90.0])
            y_label = "Equatorial Tilt α = θ − 90° (deg, dual stitched −90°–270°)"
            y_lim = (-90.0, 270.0)
            y_ticks = [-90.0, -30.0, 0.0, 30.0, 90.0, 150.0, 180.0, 210.0, 270.0]
            return z_dual, y_edges, y_label, y_lim, y_ticks
        y_edges = az_edges - 90.0
        y_label = "Equatorial Tilt α = θ − 90° (deg)"
        y_lim = (-90.0, 90.0)
        y_ticks = [-90.0, -60.0, -30.0, 0.0, 30.0, 60.0, 90.0]
        return z_az_lat, y_edges, y_label, y_lim, y_ticks

    # Azimuth [0, 180) or dual-stitched [0, 360)
    if stitch_dual:
        z_dual = np.vstack([z_az_lat, z_az_lat])
        y_edges = np.concatenate([az_edges, az_edges[1:] + 180.0])
        y_label = "Surface Azimuth θ (deg, dual stitched 0°–360°)"
        y_lim = (0.0, 360.0)
        y_ticks = [0.0, 60.0, 90.0, 120.0, 180.0, 240.0, 270.0, 300.0, 360.0]
        return z_dual, y_edges, y_label, y_lim, y_ticks

    if periodic_pad and pad_deg > 0:
        n_pad = max(1, int(round(pad_deg / max(bw, 1e-6))))
        z_pad = np.vstack([z_az_lat[-n_pad:, :], z_az_lat, z_az_lat[:n_pad, :]])
        y_edges = np.concatenate(
            [
                az_edges[-n_pad - 1 : -1] - 180.0,
                az_edges,
                az_edges[1 : n_pad + 1] + 180.0,
            ]
        )
        y_lim = (-float(n_pad * bw), 180.0 + float(n_pad * bw))
        y_ticks = [-30.0, 0.0, 30.0, 60.0, 90.0, 120.0, 150.0, 180.0, 210.0]
        return z_pad, y_edges, "Surface Azimuth θ (deg, periodic padded)", y_lim, y_ticks

    return z_az_lat, az_edges, "Surface Azimuth θ (deg, 0°=N, 90°=W)", (0.0, 180.0), [0.0, 30.0, 60.0, 90.0, 120.0, 150.0, 180.0]


def _break_wrap_jumps(y_vals: np.ndarray, jump_thresh: float = 85.0) -> np.ndarray:
    """Insert NaN breaks where periodic angle wraps across boundary so curves don't streak vertically."""
    y = np.asarray(y_vals, dtype=np.float64).copy()
    if y.size < 2:
        return y
    out = y.copy()
    for i in range(1, y.size):
        if math.isfinite(y[i]) and math.isfinite(y[i - 1]) and abs(y[i] - y[i - 1]) > jump_thresh:
            out[i] = np.nan
    return out


def draw_2d_lat_orientation_panel(
    ax_main: matplotlib.axes.Axes,
    ax_marg: Optional[matplotlib.axes.Axes],
    grid: Dict[str, Any],
    view_mode: str = "azimuth",
    periodic_pad: bool = False,
    stitch_dual: bool = False,
    cmap: str = DEFAULT_HEATMAP_CMAP,
    vmin: Optional[float] = 0.0,
    vmax: Optional[float] = None,
    low_sample_thresh: int = LOW_SAMPLE_THRESHOLD,
    title: str = "",
    show_curves: bool = True,
    bar_color: str = "#475569",
    colorbar_label: str = "Prob. within lat band (%)",
) -> Any:
    """Render one 2D Latitude x Orientation heatmap panel + synchronized marginal n_unique_blocks bar chart."""
    lat_edges = grid["lat_edges"]
    az_edges = grid["az_edges"]
    z_smooth = grid["smoothed_pct"]
    n_uniq = grid["n_unique_blocks"]
    band_stats = grid["band_stats"]

    z_plot, y_edges, y_label, y_lim, y_ticks = _prepare_heatmap_y_axis(
        z_smooth, az_edges, view_mode=view_mode, periodic_pad=periodic_pad, stitch_dual=stitch_dual
    )

    if vmax is None:
        finite_vals = z_plot[np.isfinite(z_plot)]
        vmax = float(np.percentile(finite_vals, 98.5)) if finite_vals.size > 0 else 10.0
        vmax = max(vmax, 4.0)

    cmap_obj = matplotlib.colormaps.get_cmap(cmap).copy()
    cmap_obj.set_bad(color="#E2E8F0")

    mesh = ax_main.pcolormesh(
        lat_edges,
        y_edges,
        z_plot,
        cmap=cmap_obj,
        vmin=vmin,
        vmax=vmax,
        shading="flat",
    )

    # Reference guide lines (crisp on both bright yellow peaks and deep blue troughs)
    if view_mode == "equatorial_tilt":
        ax_main.axhline(0.0, color="white", linestyle="--", linewidth=0.9, alpha=0.70)
        ax_main.axvline(0.0, color="white", linestyle=":", linewidth=0.8, alpha=0.60)
        if stitch_dual:
            ax_main.axhline(180.0, color="white", linestyle="--", linewidth=0.9, alpha=0.70)
            ax_main.axhline(90.0, color="#0F172A", linestyle="--", linewidth=2.0, alpha=0.55, zorder=5)
            ax_main.axhline(90.0, color="#FFFFFF", linestyle="--", linewidth=1.1, alpha=0.95, zorder=5)
    else:
        ax_main.axhline(90.0, color="white", linestyle="--", linewidth=0.85, alpha=0.65)
        ax_main.axvline(0.0, color="white", linestyle=":", linewidth=0.8, alpha=0.60)
        if stitch_dual:
            ax_main.axhline(270.0, color="white", linestyle="--", linewidth=0.85, alpha=0.65)
            ax_main.axhline(180.0, color="#0F172A", linestyle="--", linewidth=2.0, alpha=0.55, zorder=5)
            ax_main.axhline(180.0, color="#FFFFFF", linestyle="--", linewidth=1.1, alpha=0.95, zorder=5)
        elif periodic_pad:
            ax_main.axhline(0.0, color="#FDE047", linestyle="--", linewidth=0.9, alpha=0.75)
            ax_main.axhline(180.0, color="#FDE047", linestyle="--", linewidth=0.9, alpha=0.75)

    # Hatching for low-sample bands (n_unique_blocks < low_sample_thresh)
    y_lo, y_hi = y_lim
    for j in range(len(lat_edges) - 1):
        if int(n_uniq[j]) < low_sample_thresh:
            rect = mpatches.Rectangle(
                (float(lat_edges[j]), y_lo),
                float(lat_edges[j + 1] - lat_edges[j]),
                y_hi - y_lo,
                facecolor="none" if int(n_uniq[j]) > 0 else "#CBD5E1",
                edgecolor="#64748B",
                hatch="////",
                linewidth=0.0,
                alpha=0.50,
                zorder=4,
            )
            ax_main.add_patch(rect)

    # Overlay red axial mean & blue dashed axial median curves (with subtle white casing for legibility on YlGnBu_r)
    if show_curves and band_stats:
        lat_c = np.array([b["lat_center_deg"] for b in band_stats], dtype=np.float64)
        mean_y = np.array([b["axial_mean_deg"] for b in band_stats], dtype=np.float64)
        med_y = np.array([b["axial_median_deg"] for b in band_stats], dtype=np.float64)
        sig = np.array([bool(b.get("is_significant", 0.0) >= 0.5) for b in band_stats], dtype=bool)
        enough = np.array([int(n_uniq[j]) >= low_sample_thresh for j in range(len(band_stats))], dtype=bool)

        if view_mode == "equatorial_tilt":
            mean_y = mean_y - 90.0
            med_y = med_y - 90.0

        mean_plot = _break_wrap_jumps(np.where(enough, mean_y, np.nan))
        med_plot = _break_wrap_jumps(np.where(enough, med_y, np.nan))
        mean_sig = np.where(sig & enough, mean_plot, np.nan)

        offsets = (0.0, 180.0) if stitch_dual else (0.0,)
        for idx_off, off in enumerate(offsets):
            lbl_m = "Axial Mean (sig)" if idx_off == 0 else None
            lbl_d = "Axial Median" if idx_off == 0 else None
            # Background faint connecting dotted line for all valid bands
            ax_main.plot(lat_c, mean_plot + off, color="white", lw=2.4, ls=":", alpha=0.45, zorder=5)
            ax_main.plot(lat_c, mean_plot + off, color=COLOR_MEAN_RED, lw=1.4, ls=":", alpha=0.65, zorder=5)
            # Solid emphasized segments & filled markers where Rayleigh-significant
            ax_main.plot(lat_c, mean_sig + off, color="white", lw=3.5, ls="-", alpha=0.65, zorder=6)
            ax_main.plot(lat_c, mean_sig + off, color=COLOR_MEAN_RED, lw=2.3, ls="-", alpha=0.92, zorder=6, label=lbl_m)
            ax_main.scatter(
                lat_c[sig & enough], mean_y[sig & enough] + off,
                s=20, color=COLOR_MEAN_RED, edgecolor="white", linewidth=0.6, zorder=7,
            )
            # Blue dashed median with subtle white halo so it stands out on deep-blue YlGnBu_r regions
            ax_main.plot(lat_c, med_plot + off, color="white", lw=2.8, ls="--", alpha=0.65, zorder=6)
            ax_main.plot(lat_c, med_plot + off, color=COLOR_MEDIAN_BLUE, lw=1.8, ls="--", alpha=0.90, zorder=6, label=lbl_d)

    ax_main.set_xlim(float(lat_edges[0]), float(lat_edges[-1]))
    ax_main.set_ylim(y_lim)
    ax_main.set_yticks(y_ticks)
    ax_main.set_ylabel(y_label, fontsize=8.5)
    if title:
        ax_main.set_title(title, fontsize=9.8, fontweight="bold", pad=6)

    # Synchronized bottom marginal bar chart of deduplicated n_unique_blocks
    if ax_marg is not None:
        lat_c = 0.5 * (lat_edges[:-1] + lat_edges[1:])
        lat_bw = float(lat_edges[1] - lat_edges[0])
        colors = [bar_color if int(n) >= low_sample_thresh else "#CBD5E1" for n in n_uniq]
        ax_marg.bar(lat_c, n_uniq, width=lat_bw * 0.86, color=colors, edgecolor="white", linewidth=0.35)
        ax_marg.axhline(low_sample_thresh, color="#EF4444", linestyle="--", linewidth=0.85, alpha=0.75)
        ax_marg.set_xlim(float(lat_edges[0]), float(lat_edges[-1]))
        ax_marg.set_ylabel("n_eff", fontsize=7.5)
        ax_marg.set_xlabel("Solar Latitude φ (deg)", fontsize=8.5)
        ax_marg.tick_params(axis="both", labelsize=7.5)
        ax_marg.grid(True, axis="y", linestyle=":", alpha=0.45)
        plt.setp(ax_main.get_xticklabels(), visible=False)
    else:
        ax_main.set_xlabel("Solar Latitude φ (deg)", fontsize=8.5)

    return mesh


def draw_2d_difference_panel(
    ax_main: matplotlib.axes.Axes,
    ax_marg: Optional[matplotlib.axes.Axes],
    grid_large: Dict[str, Any],
    grid_small: Dict[str, Any],
    view_mode: str = "azimuth",
    periodic_pad: bool = False,
    stitch_dual: bool = False,
    low_sample_thresh: int = LOW_SAMPLE_THRESHOLD,
    title: str = "Difference ΔP = Large+Near − Small-Scale",
) -> Any:
    """Render diverging RdBu_r Difference Heatmap ΔP with MWW p < 0.01 significance markers."""
    lat_edges = grid_large["lat_edges"]
    az_edges = grid_large["az_edges"]
    diff_raw = grid_large["smoothed_pct"] - grid_small["smoothed_pct"]
    n_l = grid_large["n_unique_blocks"]
    n_s = grid_small["n_unique_blocks"]

    z_plot, y_edges, y_label, y_lim, y_ticks = _prepare_heatmap_y_axis(
        diff_raw, az_edges, view_mode=view_mode, periodic_pad=periodic_pad, stitch_dual=stitch_dual
    )

    finite = np.abs(z_plot[np.isfinite(z_plot)])
    vmax = float(np.percentile(finite, 98.0)) if finite.size > 0 else 4.0
    vmax = max(vmax, 1.5)

    cmap_obj = matplotlib.colormaps.get_cmap("RdBu_r").copy()
    cmap_obj.set_bad(color="#E2E8F0")

    mesh = ax_main.pcolormesh(
        lat_edges, y_edges, z_plot, cmap=cmap_obj, vmin=-vmax, vmax=vmax, shading="flat"
    )
    if view_mode == "equatorial_tilt":
        ax_main.axhline(0.0, color="#1E293B", linestyle="--", linewidth=0.8, alpha=0.55)
        if stitch_dual:
            ax_main.axhline(180.0, color="#1E293B", linestyle="--", linewidth=0.8, alpha=0.55)
            ax_main.axhline(90.0, color="#0F172A", linestyle="--", linewidth=1.3, alpha=0.85, zorder=5)
    else:
        ax_main.axhline(90.0, color="#1E293B", linestyle="--", linewidth=0.8, alpha=0.55)
        if stitch_dual:
            ax_main.axhline(270.0, color="#1E293B", linestyle="--", linewidth=0.8, alpha=0.55)
            ax_main.axhline(180.0, color="#0F172A", linestyle="--", linewidth=1.3, alpha=0.85, zorder=5)
    ax_main.axvline(0.0, color="#1E293B", linestyle=":", linewidth=0.8, alpha=0.45)

    # Per-latitude-band MWW p-value & JS divergence
    n_lat = len(lat_edges) - 1
    lat_c = 0.5 * (lat_edges[:-1] + lat_edges[1:])
    mww_ps = np.ones(n_lat, dtype=np.float64)
    js_divs = np.zeros(n_lat, dtype=np.float64)
    y_lo, y_hi = y_lim

    for j in range(n_lat):
        if int(n_l[j]) < low_sample_thresh or int(n_s[j]) < low_sample_thresh:
            rect = mpatches.Rectangle(
                (float(lat_edges[j]), y_lo),
                float(lat_edges[j + 1] - lat_edges[j]),
                y_hi - y_lo,
                facecolor="none",
                edgecolor="#64748B",
                hatch="////",
                linewidth=0.0,
                alpha=0.45,
                zorder=4,
            )
            ax_main.add_patch(rect)
            continue
        cmp = compare_histograms_axial(
            grid_large["w_hist_lat_az"][j], float(n_l[j]),
            grid_small["w_hist_lat_az"][j], float(n_s[j]),
            az_edges=az_edges,
        )
        mww_ps[j] = cmp["mww_p"]
        js_divs[j] = cmp["js_divergence"] if math.isfinite(cmp["js_divergence"]) else 0.0

    # Mark MWW p < 0.01 bands along the top edge with crisp stars
    sig_mask = mww_ps < 0.01
    if np.any(sig_mask):
        y_star = y_hi - 0.045 * (y_hi - y_lo)
        ax_main.scatter(
            lat_c[sig_mask],
            np.full(int(np.count_nonzero(sig_mask)), y_star),
            marker="*",
            s=46,
            color="#FACC15",
            edgecolor="#1E293B",
            linewidth=0.6,
            zorder=8,
            label="MWW p < 0.01",
        )
        ax_main.legend(loc="lower left", fontsize=7.0, framealpha=0.90)

    ax_main.set_xlim(float(lat_edges[0]), float(lat_edges[-1]))
    ax_main.set_ylim(y_lim)
    ax_main.set_yticks(y_ticks)
    ax_main.set_ylabel(y_label, fontsize=8.5)
    ax_main.set_title(title, fontsize=9.8, fontweight="bold", pad=6)

    if ax_marg is not None:
        neg_log_p = -np.log10(np.clip(mww_ps, 1e-12, 1.0))
        lat_bw = float(lat_edges[1] - lat_edges[0])
        bar_cols = ["#DC2626" if p < 0.01 else "#94A3B8" for p in mww_ps]
        ax_marg.bar(lat_c, neg_log_p, width=lat_bw * 0.84, color=bar_cols, edgecolor="white", linewidth=0.35)
        ax_marg.axhline(2.0, color="#DC2626", linestyle="--", linewidth=0.85, alpha=0.8)  # p=0.01
        ax_marg.set_xlim(float(lat_edges[0]), float(lat_edges[-1]))
        ax_marg.set_ylabel("-log10 p", fontsize=7.5)
        ax_marg.set_xlabel("Solar Latitude φ (deg)", fontsize=8.5)
        ax_marg.tick_params(axis="both", labelsize=7.5)
        ax_marg.grid(True, axis="y", linestyle=":", alpha=0.45)
        plt.setp(ax_main.get_xticklabels(), visible=False)
    else:
        ax_main.set_xlabel("Solar Latitude φ (deg)", fontsize=8.5)

    return mesh


def plot_single_zone_heatmap(
    grid: Dict[str, Any],
    view_mode: str = "azimuth",
    periodic_pad: bool = False,
    stitch_dual: bool = False,
    cmap: str = DEFAULT_HEATMAP_CMAP,
    bar_color: str = "#0D9488",
    output_path: Optional[str] = None,
    title: str = "2D Latitude × Orientation Heatmap",
    fig: Optional[plt.Figure] = None,
) -> plt.Figure:
    """Render a focused single-zone 2D heatmap + synchronized n_eff bar + R(φ) & stats sidebar."""
    created = fig is None
    if fig is None:
        fig = plt.figure(figsize=(13.2, 7.0), dpi=150)
    else:
        fig.clear()

    outer = gridspec.GridSpec(1, 2, width_ratios=[2.35, 1.0], wspace=0.22, figure=fig)
    sub_left = gridspec.GridSpecFromSubplotSpec(
        2, 1, subplot_spec=outer[0, 0], height_ratios=[4.2, 1.15], hspace=0.06
    )
    ax_m = fig.add_subplot(sub_left[0])
    ax_b = fig.add_subplot(sub_left[1], sharex=ax_m)
    mesh = draw_2d_lat_orientation_panel(
        ax_m,
        ax_b,
        grid,
        view_mode=view_mode,
        periodic_pad=periodic_pad,
        stitch_dual=stitch_dual,
        cmap=cmap,
        title=title,
        bar_color=bar_color,
    )
    cb = fig.colorbar(mesh, ax=[ax_m, ax_b], pad=0.015, fraction=0.038)
    cb.set_label("% within lat band (Yellow = High, Blue = Low)", fontsize=8.0)
    cb.ax.tick_params(labelsize=7.5)
    ax_m.legend(loc="upper right", fontsize=7.8, framealpha=0.88)

    # Right side: top = R(phi) latitudinal concentration, bottom = disk-wide summary wind rose
    sub_right = gridspec.GridSpecFromSubplotSpec(
        2, 1, subplot_spec=outer[0, 1], height_ratios=[1.05, 1.15], hspace=0.38
    )
    ax_r = fig.add_subplot(sub_right[0])
    bs = grid["band_stats"]
    lat_c = np.array([b["lat_center_deg"] for b in bs], dtype=np.float64)
    r_vals = np.array([b["resultant_R"] for b in bs], dtype=np.float64)
    sig = np.array([bool(b.get("is_significant", 0.0) >= 0.5) for b in bs], dtype=bool)
    ax_r.plot(lat_c, r_vals, "o-", color=bar_color, lw=2.0, markersize=4.2, label="Resultant R(φ)")
    if np.any(sig):
        ax_r.scatter(
            lat_c[sig], r_vals[sig], s=50, facecolor="#FACC15", edgecolor="#0F172A", zorder=6,
            label="Rayleigh p<0.01 & R≥0.15",
        )
    ax_r.axhline(0.15, color="#64748B", ls=":", lw=1.0)
    ax_r.set_xlabel("Solar Latitude φ (deg)", fontsize=8.2)
    ax_r.set_ylabel("Resultant Length R", fontsize=8.2)
    ax_r.set_ylim(0.0, max(0.55, float(np.nanmax(np.concatenate([r_vals, [0.3]]))) * 1.25))
    ax_r.set_title("Latitudinal Concentration R(φ)", fontsize=9.2, fontweight="bold")
    ax_r.grid(True, linestyle=":", alpha=0.5)
    ax_r.legend(fontsize=7.2, loc="upper right")

    ax_wr = fig.add_subplot(sub_right[1], projection="polar")
    w_all = np.sum(grid["w_hist_lat_az"], axis=0)
    draw_single_wind_rose(
        ax_wr,
        w_all,
        az_edges=grid["az_edges"],
        stats=grid["overall_stats"],
        title="Disk-Wide Wind Rose",
        bar_color=bar_color,
        show_badge=True,
    )

    fig.subplots_adjust(left=0.06, right=0.96, top=0.91, bottom=0.09)
    if output_path:
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        fig.savefig(output_path, dpi=160, bbox_inches="tight")
        if created:
            plt.close(fig)
    return fig


def plot_single_zone_wind_rose(
    grid: Dict[str, Any],
    bar_color: str = "#0D9488",
    lat_band_edges: Optional[np.ndarray] = None,
    output_path: Optional[str] = None,
    title: str = "Orientation Wind Rose — Disk-Wide & By Latitude",
    rose_bins: int = 18,
    fig: Optional[plt.Figure] = None,
) -> plt.Figure:
    """Render a focused single-zone Wind Rose view: large disk-wide rose + 6 latitude-band roses."""
    created = fig is None
    if lat_band_edges is None:
        lat_band_edges = np.array([-60.0, -35.0, -15.0, 0.0, 15.0, 35.0, 60.0])
    bands = _collapse_lat_bands(grid, lat_band_edges)

    if fig is None:
        fig = plt.figure(figsize=(14.2, 7.6), dpi=145)
    else:
        fig.clear()

    outer = gridspec.GridSpec(1, 2, width_ratios=[1.15, 2.0], wspace=0.22, figure=fig)
    ax_big = fig.add_subplot(outer[0, 0], projection="polar")
    w_all = np.sum(grid["w_hist_lat_az"], axis=0)
    draw_single_wind_rose(
        ax_big,
        w_all,
        az_edges=grid["az_edges"],
        stats=grid["overall_stats"],
        title="Disk-Wide Summary",
        bar_color=bar_color,
        rose_bins=rose_bins,
        show_badge=True,
    )

    n_b = len(bands)
    n_cols = 3
    n_rows = max(1, int(math.ceil(n_b / n_cols)))
    sub = gridspec.GridSpecFromSubplotSpec(n_rows, n_cols, subplot_spec=outer[0, 1], hspace=0.52, wspace=0.34)
    for idx, b in enumerate(bands):
        r, c = divmod(idx, n_cols)
        ax = fig.add_subplot(sub[r, c], projection="polar")
        lbl = f"[{b['lat_min']:+.0f}°, {b['lat_max']:+.0f}°]"
        draw_single_wind_rose(
            ax,
            b["w_hist"],
            az_edges=grid["az_edges"],
            stats=b["stats"],
            title=lbl,
            bar_color=bar_color,
            rose_bins=rose_bins,
            show_badge=True,
        )

    fig.suptitle(title, fontsize=12.4, fontweight="bold", y=0.98)
    _add_wind_rose_legend_footer(fig)
    fig.subplots_adjust(left=0.04, right=0.97, top=0.88, bottom=0.11)
    if output_path:
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        fig.savefig(output_path, dpi=155, bbox_inches="tight")
        if created:
            plt.close(fig)
    return fig


def plot_4panel_main_comparison(
    grid_all: Dict[str, Any],
    grid_large: Dict[str, Any],
    grid_small: Dict[str, Any],
    view_mode: str = "azimuth",
    periodic_pad: bool = False,
    stitch_dual: bool = False,
    cmap: str = DEFAULT_HEATMAP_CMAP,
    selected_label: str = "Selected Large+Near",
    output_path: Optional[str] = None,
    title: str = "2D Latitude × Orientation Heatmap — Main 4-Panel Comparison",
    fig: Optional[plt.Figure] = None,
) -> plt.Figure:
    """(a) 4-Panel Main Comparison: All, Selected Large+Near, Small-Scale, Difference ΔP."""
    created = fig is None
    if fig is None:
        fig = plt.figure(figsize=(15.5, 10.6), dpi=150)
    else:
        fig.clear()

    outer = gridspec.GridSpec(2, 2, wspace=0.30, hspace=0.28, figure=fig)

    # Shared vmax across panels A, B, C for fair visual comparison
    vals = []
    for g in (grid_all, grid_large, grid_small):
        arr = g["smoothed_pct"]
        f = arr[np.isfinite(arr)]
        if f.size:
            vals.append(float(np.percentile(f, 98.5)))
    shared_vmax = max(vals) if vals else 10.0

    specs = [
        (0, 0, grid_all, "(A) All Usable Disk", STRUCTURE_COLORS["all"]),
        (0, 1, grid_large, f"(B) {selected_label}", STRUCTURE_COLORS["large_selected"]),
        (1, 0, grid_small, "(C) Small-Scale Quiet Sun", STRUCTURE_COLORS["small_scale"]),
    ]
    for r, c, g, ptitle, bcol in specs:
        sub = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[r, c], height_ratios=[4.0, 1.15], hspace=0.06)
        ax_m = fig.add_subplot(sub[0])
        ax_b = fig.add_subplot(sub[1], sharex=ax_m)
        mesh = draw_2d_lat_orientation_panel(
            ax_m, ax_b, g, view_mode=view_mode, periodic_pad=periodic_pad,
            stitch_dual=stitch_dual, cmap=cmap,
            vmax=shared_vmax, title=ptitle, bar_color=bcol,
        )
        cb = fig.colorbar(mesh, ax=[ax_m, ax_b], pad=0.015, fraction=0.036)
        cb.set_label("% / lat band", fontsize=7.5)
        cb.ax.tick_params(labelsize=7.2)

    # Panel (D): Difference ΔP = Large+Near − Small
    sub_d = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[1, 1], height_ratios=[4.0, 1.15], hspace=0.06)
    ax_dm = fig.add_subplot(sub_d[0])
    ax_db = fig.add_subplot(sub_d[1], sharex=ax_dm)
    mesh_d = draw_2d_difference_panel(
        ax_dm, ax_db, grid_large, grid_small, view_mode=view_mode,
        periodic_pad=periodic_pad, stitch_dual=stitch_dual,
        title=f"(D) Difference ΔP = ({selected_label}) − Small-Scale",
    )
    cb_d = fig.colorbar(mesh_d, ax=[ax_dm, ax_db], pad=0.015, fraction=0.036)
    cb_d.set_label("ΔP (% pts)", fontsize=7.5)
    cb_d.ax.tick_params(labelsize=7.2)

    fig.suptitle(title, fontsize=13.0, fontweight="bold", y=0.98)
    fig.subplots_adjust(left=0.06, right=0.94, top=0.92, bottom=0.06)

    if output_path:
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        fig.savefig(output_path, dpi=160, bbox_inches="tight")
        if created:
            plt.close(fig)
    return fig


def plot_4structure_2d_heatmaps(
    grids_by_structure: Dict[str, Dict[str, Any]],
    view_mode: str = "azimuth",
    periodic_pad: bool = False,
    stitch_dual: bool = False,
    cmap: str = DEFAULT_HEATMAP_CMAP,
    output_path: Optional[str] = None,
    title: str = "2D Latitude × Orientation Heatmap — 4-Structure Breakdown",
    fig: Optional[plt.Figure] = None,
) -> plt.Figure:
    """(b) 4-Structure Breakdown 2D Heatmaps: Filament+Near, Sunspot+Near, AR Plage+Near, Small-Scale."""
    created = fig is None
    if fig is None:
        fig = plt.figure(figsize=(15.5, 10.6), dpi=150)
    else:
        fig.clear()

    keys = ["filament", "sunspot", "active_region", "small_scale"]
    vals = []
    for k in keys:
        if k in grids_by_structure:
            f = grids_by_structure[k]["smoothed_pct"]
            f = f[np.isfinite(f)]
            if f.size:
                vals.append(float(np.percentile(f, 98.5)))
    shared_vmax = max(vals) if vals else 10.0

    outer = gridspec.GridSpec(2, 2, wspace=0.30, hspace=0.28, figure=fig)
    for idx, key in enumerate(keys):
        r, c = divmod(idx, 2)
        sub = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[r, c], height_ratios=[4.0, 1.15], hspace=0.06)
        ax_m = fig.add_subplot(sub[0])
        ax_b = fig.add_subplot(sub[1], sharex=ax_m)
        g = grids_by_structure[key]
        mesh = draw_2d_lat_orientation_panel(
            ax_m, ax_b, g, view_mode=view_mode, periodic_pad=periodic_pad,
            stitch_dual=stitch_dual, cmap=cmap,
            vmax=shared_vmax, title=f"({chr(65 + idx)}) {STRUCTURE_DISPLAY_NAMES[key]}",
            bar_color=STRUCTURE_COLORS[key],
        )
        cb = fig.colorbar(mesh, ax=[ax_m, ax_b], pad=0.015, fraction=0.036)
        cb.set_label("% / lat band", fontsize=7.5)
        cb.ax.tick_params(labelsize=7.2)

    fig.suptitle(title, fontsize=13.0, fontweight="bold", y=0.98)
    fig.subplots_adjust(left=0.06, right=0.94, top=0.92, bottom=0.06)

    if output_path:
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        fig.savefig(output_path, dpi=160, bbox_inches="tight")
        if created:
            plt.close(fig)
    return fig


def plot_central_meridian_control(
    grid_small_full: Dict[str, Any],
    grid_small_cm: Dict[str, Any],
    grid_large_cm: Optional[Dict[str, Any]] = None,
    view_mode: str = "equatorial_tilt",
    periodic_pad: bool = False,
    stitch_dual: bool = False,
    cmap: str = DEFAULT_HEATMAP_CMAP,
    output_path: Optional[str] = None,
    title: str = "Central-Meridian Limb-Free Control (|lon| ≤ 30°, r ≤ 0.80 R☉) — Hypothesis B Test",
    fig: Optional[plt.Figure] = None,
) -> plt.Figure:
    """(c) Central-Meridian Limb-Free Control Heatmap explicitly testing Hypothesis B."""
    created = fig is None
    if fig is None:
        fig = plt.figure(figsize=(15.5, 9.6), dpi=150)
    else:
        fig.clear()

    outer = gridspec.GridSpec(2, 2, wspace=0.25, hspace=0.30, figure=fig)

    vals = []
    for g in (grid_small_full, grid_small_cm):
        f = g["smoothed_pct"]
        f = f[np.isfinite(f)]
        if f.size:
            vals.append(float(np.percentile(f, 98.5)))
    shared_vmax = max(vals) if vals else 10.0

    # Top-left: Full-disk Small-Scale
    sub0 = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[0, 0], height_ratios=[4.0, 1.15], hspace=0.06)
    ax0m, ax0b = fig.add_subplot(sub0[0]), fig.add_subplot(sub0[1])
    m0 = draw_2d_lat_orientation_panel(
        ax0m, ax0b, grid_small_full, view_mode=view_mode, periodic_pad=periodic_pad,
        stitch_dual=stitch_dual, cmap=cmap,
        vmax=shared_vmax, title="(A) Small-Scale Quiet Sun — Full Disk (r ≤ 0.92 R☉)",
        bar_color="#0D9488",
    )
    fig.colorbar(m0, ax=[ax0m, ax0b], pad=0.015, fraction=0.036).set_label("% / lat band", fontsize=7.5)

    # Top-right: Central-Meridian Small-Scale (limb-free!)
    sub1 = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[0, 1], height_ratios=[4.0, 1.15], hspace=0.06)
    ax1m, ax1b = fig.add_subplot(sub1[0]), fig.add_subplot(sub1[1])
    m1 = draw_2d_lat_orientation_panel(
        ax1m, ax1b, grid_small_cm, view_mode=view_mode, periodic_pad=periodic_pad,
        stitch_dual=stitch_dual, cmap=cmap,
        vmax=shared_vmax, title="(B) Small-Scale Quiet Sun — Central Meridian Control (|lon|≤30°, r≤0.80R☉)",
        bar_color="#0284C7",
    )
    fig.colorbar(m1, ax=[ax1m, ax1b], pad=0.015, fraction=0.036).set_label("% / lat band", fontsize=7.5)

    # Bottom-left: Difference (CM - Full) to verify absence of limb distortion
    sub2 = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[1, 0], height_ratios=[4.0, 1.15], hspace=0.06)
    ax2m, ax2b = fig.add_subplot(sub2[0]), fig.add_subplot(sub2[1])
    m2 = draw_2d_difference_panel(
        ax2m, ax2b, grid_small_cm, grid_small_full, view_mode=view_mode,
        periodic_pad=periodic_pad, stitch_dual=stitch_dual,
        title="(C) Limb-Artifact Check: ΔP = CM Control − Full Disk",
    )
    fig.colorbar(m2, ax=[ax2m, ax2b], pad=0.015, fraction=0.036).set_label("ΔP (% pts)", fontsize=7.5)

    # Bottom-right: Quantitative Hypothesis B profile (R(phi) & Rayleigh -log10(p) in CM control)
    ax_p = fig.add_subplot(outer[1, 1])
    bs_full = grid_small_full["band_stats"]
    bs_cm = grid_small_cm["band_stats"]
    lat_c = np.array([b["lat_center_deg"] for b in bs_cm], dtype=np.float64)
    r_full = np.array([b["resultant_R"] for b in bs_full], dtype=np.float64)
    r_cm = np.array([b["resultant_R"] for b in bs_cm], dtype=np.float64)
    p_cm = np.array([b["rayleigh_p"] for b in bs_cm], dtype=np.float64)
    n_cm = np.array([b["n_unique_blocks"] for b in bs_cm], dtype=np.float64)
    sig_cm = (p_cm < 0.01) & (r_cm >= 0.15) & (n_cm >= LOW_SAMPLE_THRESHOLD)
    valid_cm = n_cm >= LOW_SAMPLE_THRESHOLD

    ax_p.plot(lat_c, r_full, "o--", color="#0D9488", alpha=0.65, lw=1.6, markersize=4, label="Full-Disk Small-Scale R(φ)")
    ax_p.plot(lat_c, r_cm, "s-", color="#0284C7", lw=2.2, markersize=5, label="CM Control Small-Scale R(φ)")
    if grid_large_cm is not None:
        r_lcm = np.array([b["resultant_R"] for b in grid_large_cm["band_stats"]], dtype=np.float64)
        ax_p.plot(lat_c, r_lcm, "^:", color="#DC2626", alpha=0.75, lw=1.6, markersize=4.5, label="CM Control Large+Near R(φ)")
    ax_p.axhline(0.15, color="#64748B", linestyle=":", lw=1.0, label="R = 0.15 threshold")
    if np.any(sig_cm):
        ax_p.scatter(lat_c[sig_cm], r_cm[sig_cm], s=65, facecolor="#FACC15", edgecolor="#1E293B", zorder=7, label="Rayleigh p<0.01 & R≥0.15")

    ax_p.set_xlabel("Solar Latitude φ (deg)", fontsize=8.5)
    ax_p.set_ylabel("Resultant Length R(φ)", fontsize=8.5)
    ax_p.set_ylim(0.0, max(0.55, float(np.nanmax(np.concatenate([r_full, r_cm, [0.3]]))) * 1.25))
    ax_p.grid(True, linestyle=":", alpha=0.5)
    ax_p.legend(fontsize=7.3, loc="upper right")

    n_valid_cm = int(np.count_nonzero(valid_cm))
    n_sig_cm = int(np.count_nonzero(sig_cm))
    frac_sig = (100.0 * n_sig_cm / n_valid_cm) if n_valid_cm > 0 else 0.0
    verdict = "SUPPORTED" if n_sig_cm >= 2 else ("BORDERLINE" if n_sig_cm == 1 else "NOT SIGNIFICANT")
    ax_p.set_title(
        f"(D) Hypothesis B Diagnostic — CM Sig Bands: {n_sig_cm}/{n_valid_cm} ({frac_sig:.1f}%) [{verdict}]",
        fontsize=9.3, fontweight="bold", pad=6,
    )

    fig.suptitle(title, fontsize=12.8, fontweight="bold", y=0.98)
    fig.subplots_adjust(left=0.06, right=0.94, top=0.91, bottom=0.07)

    if output_path:
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        fig.savefig(output_path, dpi=160, bbox_inches="tight")
        if created:
            plt.close(fig)
    return fig


def plot_multiscale_4panel(
    grids_small_by_scale: Dict[int, Dict[str, Any]],
    grids_large_by_scale: Dict[int, Dict[str, Any]],
    patch_sizes: Sequence[int] = (16, 22, 32, 45),
    view_mode: str = "azimuth",
    periodic_pad: bool = False,
    stitch_dual: bool = False,
    cmap: str = DEFAULT_HEATMAP_CMAP,
    output_path: Optional[str] = None,
    title: str = "Multi-Scale Orientation Comparison (16px, 22px, 32px, 45px)",
    fig: Optional[plt.Figure] = None,
) -> plt.Figure:
    """(d) Multi-Scale 4-Panel Comparison comparing Small-Scale, Large+Near, and R(φ) across 4 scales."""
    scales = [ps for ps in patch_sizes if ps in grids_small_by_scale or ps in grids_large_by_scale]
    if not scales:
        raise ValueError("No matching patch_sizes found in grids_small_by_scale / grids_large_by_scale.")
    n_s = len(scales)
    created = fig is None
    if fig is None:
        fig = plt.figure(figsize=(max(14.5, 3.8 * n_s), 10.8), dpi=145)
    else:
        fig.clear()

    gs = gridspec.GridSpec(3, n_s, height_ratios=[1.05, 1.05, 0.85], hspace=0.34, wspace=0.22, figure=fig)

    vals = []
    for ps in scales:
        for d in (grids_small_by_scale, grids_large_by_scale):
            if ps in d:
                f = d[ps]["smoothed_pct"]
                f = f[np.isfinite(f)]
                if f.size:
                    vals.append(float(np.percentile(f, 98.5)))
    shared_vmax = max(vals) if vals else 10.0

    scale_colors = ["#0284C7", "#0D9488", "#D97706", "#DC2626", "#7C3AED"]

    for i, ps in enumerate(scales):
        if ps in grids_small_by_scale:
            ax_s = fig.add_subplot(gs[0, i])
            m = draw_2d_lat_orientation_panel(
                ax_s, None, grids_small_by_scale[ps], view_mode=view_mode, periodic_pad=periodic_pad,
                stitch_dual=stitch_dual, cmap=cmap,
                vmax=shared_vmax, title=f"Small-Scale ({ps}px)",
            )
            if i == n_s - 1:
                fig.colorbar(m, ax=ax_s, pad=0.02, fraction=0.045).set_label("% / lat", fontsize=7.5)
        if ps in grids_large_by_scale:
            ax_l = fig.add_subplot(gs[1, i])
            m = draw_2d_lat_orientation_panel(
                ax_l, None, grids_large_by_scale[ps], view_mode=view_mode, periodic_pad=periodic_pad,
                stitch_dual=stitch_dual, cmap=cmap,
                vmax=shared_vmax, title=f"Large+Near ({ps}px)",
            )
            if i == n_s - 1:
                fig.colorbar(m, ax=ax_l, pad=0.02, fraction=0.045).set_label("% / lat", fontsize=7.5)

    # Bottom row: R(phi) across all scales for Small-Scale (left) and Large+Near (right)
    # Use a 2-column sub-gridspec spanning the full row so n_s == 1 never triggers IndexError.
    bottom_sub = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[2, :], wspace=0.26)
    ax_rs = fig.add_subplot(bottom_sub[0, 0])
    ax_rl = fig.add_subplot(bottom_sub[0, 1])
    for i, ps in enumerate(scales):
        col = scale_colors[i % len(scale_colors)]
        if ps in grids_small_by_scale:
            bs = grids_small_by_scale[ps]["band_stats"]
            ax_rs.plot(
                [b["lat_center_deg"] for b in bs],
                [b["resultant_R"] for b in bs],
                "o-", color=col, lw=1.8, markersize=3.8, label=f"{ps}px",
            )
        if ps in grids_large_by_scale:
            bl = grids_large_by_scale[ps]["band_stats"]
            ax_rl.plot(
                [b["lat_center_deg"] for b in bl],
                [b["resultant_R"] for b in bl],
                "s-", color=col, lw=1.8, markersize=3.8, label=f"{ps}px",
            )

    for ax_r, lbl in ((ax_rs, "Small-Scale Quiet Sun R(φ) Across Scales"), (ax_rl, "Large+Near R(φ) Across Scales")):
        ax_r.axhline(0.15, color="#64748B", ls=":", lw=1.0)
        ax_r.set_xlabel("Solar Latitude φ (deg)", fontsize=8.5)
        ax_r.set_ylabel("Resultant Length R", fontsize=8.5)
        ax_r.set_ylim(0.0, 0.85)
        ax_r.set_title(lbl, fontsize=9.5, fontweight="bold")
        ax_r.grid(True, linestyle=":", alpha=0.5)
        ax_r.legend(fontsize=7.8, ncol=min(4, n_s))

    fig.suptitle(title, fontsize=13.0, fontweight="bold", y=0.985)
    fig.subplots_adjust(left=0.05, right=0.95, top=0.92, bottom=0.06)

    if output_path:
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        fig.savefig(output_path, dpi=160, bbox_inches="tight")
        if created:
            plt.close(fig)
    return fig


def plot_radius_sensitivity_diagnostics(
    shell_rows: Sequence[Dict[str, Any]],
    cum_rows: Sequence[Dict[str, Any]],
    output_path: Optional[str] = None,
    title: str = "Near-Radius Sensitivity Diagnostics — Concentric Shells & Cumulative Radii",
    fig: Optional[plt.Figure] = None,
) -> plt.Figure:
    """(e) 2x2 Radius-Sensitivity Diagnostic Figure: R(d), |mean_az(d)-core|, JS div, Watson U^2."""
    created = fig is None
    if fig is None:
        fig = plt.figure(figsize=(13.8, 9.2), dpi=150)
    else:
        fig.clear()

    axes = fig.subplots(2, 2)
    ax00, ax01 = axes[0, 0], axes[0, 1]
    ax10, ax11 = axes[1, 0], axes[1, 1]

    # Panel 1 & 2: Concentric Shells
    if shell_rows:
        s_labels = [str(r.get("shell_label", r.get("radius_value", i))) for i, r in enumerate(shell_rows)]
        xs = np.arange(len(s_labels))
        r_shell = [float(r.get("R_large_near", float("nan"))) for r in shell_rows]
        az_shell = [float(r.get("mean_az_large_near_deg", float("nan"))) for r in shell_rows]
        core_az = az_shell[0] if az_shell and math.isfinite(az_shell[0]) else float("nan")
        drift = [_axial_dist_deg(a, core_az) if math.isfinite(a) and math.isfinite(core_az) else float("nan") for a in az_shell]

        ax00.plot(xs, r_shell, "o-", color="#DC2626", lw=2.2, markersize=6, label="Shell R(d)")
        ax00.axhline(0.15, color="#64748B", ls=":", lw=1.0, label="R = 0.15")
        ax00.set_xticks(xs)
        ax00.set_xticklabels(s_labels, rotation=22, ha="right", fontsize=8)
        ax00.set_ylabel("Resultant Length R(d)")
        ax00.set_title("(A) Radial Decay of Concentration R(d) Across Shells", fontsize=9.8, fontweight="bold")
        ax00.grid(True, linestyle=":", alpha=0.5)
        ax00.legend(fontsize=8)

        ax01.plot(xs, drift, "s-", color="#1D4ED8", lw=2.2, markersize=6, label="|θ̄(d) − θ̄_core|")
        ax01.set_xticks(xs)
        ax01.set_xticklabels(s_labels, rotation=22, ha="right", fontsize=8)
        ax01.set_ylabel("Axial Separation from Core (deg)")
        ax01.set_ylim(0.0, 92.0)
        ax01.set_title("(B) Alignment Drift |mean_az(d) − mean_az_core|", fontsize=9.8, fontweight="bold")
        ax01.grid(True, linestyle=":", alpha=0.5)
        ax01.legend(fontsize=8)
    else:
        ax00.text(0.5, 0.5, "No shell data", ha="center", va="center", transform=ax00.transAxes)
        ax01.text(0.5, 0.5, "No shell data", ha="center", va="center", transform=ax01.transAxes)

    # Panel 3 & 4: Cumulative radii (Large+Near(r) vs Small-Scale(r))
    if cum_rows:
        c_vals = [float(r.get("radius_value", i)) for i, r in enumerate(cum_rows)]
        c_lbls = [str(r.get("radius_label", f"{v:g}")) for r, v in zip(cum_rows, c_vals)]
        xc = np.arange(len(c_vals))
        js_vals = [float(r.get("js_divergence", float("nan"))) for r in cum_rows]
        u2_vals = [float(r.get("watson_u2_stat", float("nan"))) for r in cum_rows]
        p_vals = [float(r.get("p_value", 1.0)) for r in cum_rows]
        sep_vals = [float(r.get("axial_sep_deg", float("nan"))) for r in cum_rows]

        ax10.plot(xc, js_vals, "o-", color="#0D9488", lw=2.2, markersize=6, label="JS Divergence (bits)")
        ax10_t = ax10.twinx()
        ax10_t.plot(xc, sep_vals, "^--", color="#EA580C", lw=1.7, markersize=5, label="|θ̄_L − θ̄_S| (deg)")
        ax10_t.set_ylabel("Axial Separation (deg)", color="#EA580C", fontsize=8.5)
        ax10.set_xticks(xc)
        ax10.set_xticklabels(c_lbls, fontsize=8.5)
        ax10.set_xlabel("Cumulative Near Radius")
        ax10.set_ylabel("Jensen–Shannon Divergence", color="#0D9488", fontsize=8.5)
        ax10.set_title("(C) Distribution Divergence: Large+Near(r) vs Small(r)", fontsize=9.8, fontweight="bold")
        ax10.grid(True, linestyle=":", alpha=0.5)
        # Mark empirical peak r*
        finite_js = [v if math.isfinite(v) else -1.0 for v in js_vals]
        if max(finite_js) > 0:
            best_i = int(np.argmax(finite_js))
            ax10.axvline(best_i, color="#0D9488", ls="--", lw=1.1, alpha=0.7)
            ax10.annotate(f"r* = {c_lbls[best_i]}", xy=(best_i, js_vals[best_i]), xytext=(6, 6),
                          textcoords="offset points", fontsize=8, fontweight="bold", color="#0F766E")

        ax11.bar(xc - 0.16, u2_vals, width=0.32, color="#7C3AED", alpha=0.85, label="Watson U²")
        ax11_t = ax11.twinx()
        neg_log_p = [-math.log10(max(p, 1e-12)) if math.isfinite(p) else 0.0 for p in p_vals]
        ax11_t.plot(xc + 0.16, neg_log_p, "D-", color="#DC2626", lw=1.8, markersize=5, label="-log10(p)")
        ax11_t.axhline(2.0, color="#DC2626", ls=":", lw=1.0, alpha=0.7)
        ax11_t.set_ylabel("-log10(p)  [2.0 = p<0.01]", color="#DC2626", fontsize=8.5)
        ax11.set_xticks(xc)
        ax11.set_xticklabels(c_lbls, fontsize=8.5)
        ax11.set_xlabel("Cumulative Near Radius")
        ax11.set_ylabel("Watson U² Statistic", color="#7C3AED", fontsize=8.5)
        ax11.set_title("(D) Two-Sample Watson U² & Significance vs Radius", fontsize=9.8, fontweight="bold")
        ax11.grid(True, linestyle=":", alpha=0.5)
    else:
        ax10.text(0.5, 0.5, "No cumulative radius data", ha="center", va="center", transform=ax10.transAxes)
        ax11.text(0.5, 0.5, "No cumulative radius data", ha="center", va="center", transform=ax11.transAxes)

    fig.suptitle(title, fontsize=12.8, fontweight="bold", y=0.98)
    fig.subplots_adjust(left=0.07, right=0.92, top=0.90, bottom=0.08, hspace=0.36, wspace=0.32)

    if output_path:
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        fig.savefig(output_path, dpi=160, bbox_inches="tight")
        if created:
            plt.close(fig)
    return fig


# ---------------------------------------------------------------------------
# 3. Time-Evolution Re-Binning & Charts (Weekly / Monthly / Carrington / Custom)
# ---------------------------------------------------------------------------
def parse_iso_datetime(val: str) -> Optional[dt.datetime]:
    if not val:
        return None
    s = str(val).strip().rstrip("Z")
    for fmt in (
        "%Y-%m-%dT%H:%M:%S.%f",
        "%Y-%m-%dT%H:%M:%S",
        "%Y-%m-%d %H:%M:%S.%f",
        "%Y-%m-%d %H:%M:%S",
        "%Y/%m/%d %H:%M:%S",
        "%Y-%m-%d",
    ):
        try:
            return dt.datetime.strptime(s, fmt)
        except ValueError:
            continue
    return None


def assign_time_bin_label(
    obs_dt: dt.datetime,
    t0: dt.datetime,
    time_bin: str = "monthly",
    custom_step_days: float = 30.0,
) -> Tuple[str, dt.datetime]:
    """Map an observation datetime to `(epoch_label, epoch_sort_dt)` for dynamic re-binning."""
    mode = (time_bin or "monthly").strip().lower()
    if mode == "weekly":
        iso_y, iso_w, _ = obs_dt.isocalendar()
        week_start = obs_dt - dt.timedelta(days=obs_dt.weekday())
        return f"{iso_y}-W{iso_w:02d}", dt.datetime(week_start.year, week_start.month, week_start.day)
    if mode == "monthly":
        return f"{obs_dt.year:04d}-{obs_dt.month:02d}", dt.datetime(obs_dt.year, obs_dt.month, 15)
    if mode == "quarterly":
        q = (obs_dt.month - 1) // 3 + 1
        mid_m = (q - 1) * 3 + 2
        return f"{obs_dt.year:04d}-Q{q}", dt.datetime(obs_dt.year, mid_m, 15)
    if mode == "yearly":
        return f"{obs_dt.year:04d}", dt.datetime(obs_dt.year, 7, 1)
    if mode == "carrington":
        # Carrington Rotation 1 started 1853-11-09 12:00 UTC (approx)
        cr_ref = dt.datetime(1853, 11, 9, 12, 0, 0)
        days_since = (obs_dt - cr_ref).total_seconds() / 86400.0
        cr_num = int(math.floor(days_since / CARRINGTON_SYNODIC_DAYS)) + 1
        cr_mid = cr_ref + dt.timedelta(days=(cr_num - 0.5) * CARRINGTON_SYNODIC_DAYS)
        return f"CR{cr_num}", cr_mid
    # Custom N-day windows anchored at t0
    step = max(1.0, float(custom_step_days))
    delta_days = (obs_dt - t0).total_seconds() / 86400.0
    k = int(math.floor(delta_days / step))
    bin_start = t0 + dt.timedelta(days=k * step)
    bin_mid = bin_start + dt.timedelta(days=0.5 * step)
    return f"{bin_start.strftime('%Y-%m-%d')} (+{int(round(step))}d)", bin_mid


def load_and_rebin_frame_histograms(
    hist_dir: str,
    summary_csv: Optional[str] = None,
    time_bin: str = "monthly",
    custom_step_days: float = 30.0,
    patch_size: int = 32,
    scope: str = "full",
    coherence_mode: str = "weighted_all",
    near_radius_idx: int = 1,
    exclude_flares: bool = False,
) -> Dict[str, Any]:
    """Load compact per-frame `.npz` histograms and dynamically re-bin by customizable time window.

    Returns
    -------
    dict with:
      - `epochs`: list of dicts `{label, mid_dt, n_frames, grid_all, grid_large, grid_small, grid_fil, grid_spot, grid_ar, area_fil_pct, area_spot_pct, area_ar_pct}`
      - `pooled`: pooled grids across all included frames
      - `lat_edges`, `az_edges`, `near_radii`, `patch_sizes`
    """
    if not os.path.isdir(hist_dir):
        raise FileNotFoundError(f"Frame histogram directory not found: {hist_dir}")

    npz_files = sorted(
        os.path.join(hist_dir, f) for f in os.listdir(hist_dir) if f.lower().endswith(".npz")
    )
    if not npz_files:
        raise FileNotFoundError(f"No .npz histogram files found in {hist_dir}")

    # Optional area metadata from summary CSV keyed by file_id
    meta_by_id: Dict[str, Dict[str, Any]] = {}
    if summary_csv and os.path.isfile(summary_csv):
        with open(summary_csv, "r", encoding="utf-8-sig", newline="") as fh:
            for row in csv.DictReader(fh):
                fid = str(row.get("file_id", "")).strip()
                if fid:
                    meta_by_id[fid] = row

    records: List[Dict[str, Any]] = []
    lat_edges_ref: Optional[np.ndarray] = None
    az_edges_ref: Optional[np.ndarray] = None
    near_radii_ref: Optional[np.ndarray] = None
    patch_sizes_ref: Optional[np.ndarray] = None

    key_prefix = f"ps{int(patch_size)}_{scope}_{coherence_mode}"
    w_key = f"{key_prefix}_w"
    c_key = f"{key_prefix}_c"
    u_key = f"{key_prefix}_u"

    for path in npz_files:
        with np.load(path, allow_pickle=False) as z:
            if w_key not in z.files:
                continue
            is_flare = bool(int(z["is_flare_frame"])) if "is_flare_frame" in z.files else False
            if exclude_flares and is_flare:
                continue
            obs_str = str(z["obs_datetime"].item()) if "obs_datetime" in z.files else ""
            fid = str(z["file_id"].item()) if "file_id" in z.files else os.path.basename(path)
            obs_dt = parse_iso_datetime(obs_str)
            if obs_dt is None and fid in meta_by_id:
                obs_dt = parse_iso_datetime(str(meta_by_id[fid].get("obs_datetime", "")))
            if obs_dt is None:
                obs_dt = dt.datetime(2000, 1, 1)

            if lat_edges_ref is None:
                lat_edges_ref = z["lat_edges"].astype(np.float64)
                az_edges_ref = z["az_edges"].astype(np.float64)
                near_radii_ref = z["near_radii"].astype(np.float64) if "near_radii" in z.files else np.array([0.05])
                patch_sizes_ref = z["patch_sizes"].astype(np.int64) if "patch_sizes" in z.files else np.array([patch_size])
            cat_names = [str(x) for x in z["cat_names"].tolist()]
            cat_idx = {name: i for i, name in enumerate(cat_names)}

            row_meta = meta_by_id.get(fid, {})
            records.append(
                {
                    "file_id": fid,
                    "obs_dt": obs_dt,
                    "w": z[w_key].astype(np.float64),
                    "c": z[c_key].astype(np.float64),
                    "u": z[u_key].astype(np.int64),
                    "cat_idx": cat_idx,
                    "fil_area_pct": float(row_meta.get("fil_area_pct", 0.0) or 0.0),
                    "spot_area_pct": float(row_meta.get("spot_area_pct", 0.0) or 0.0),
                    "ar_plage_area_pct": float(row_meta.get("ar_plage_area_pct", 0.0) or 0.0),
                }
            )

    if not records or lat_edges_ref is None or az_edges_ref is None:
        raise ValueError(f"No matching histograms found for key '{w_key}' in {hist_dir}")

    records.sort(key=lambda r: r["obs_dt"])
    t0 = records[0]["obs_dt"]
    r_idx = max(0, min(int(near_radius_idx), len(near_radii_ref) - 1)) if near_radii_ref is not None else 0

    # Group into dynamic time bins
    grouped: Dict[str, List[Dict[str, Any]]] = {}
    mid_dts: Dict[str, dt.datetime] = {}
    for rec in records:
        lbl, mdt = assign_time_bin_label(rec["obs_dt"], t0=t0, time_bin=time_bin, custom_step_days=custom_step_days)
        grouped.setdefault(lbl, []).append(rec)
        mid_dts[lbl] = mdt

    def _agg_subset(recs: List[Dict[str, Any]], cat_name: str) -> Dict[str, Any]:
        n_lat = len(lat_edges_ref) - 1
        n_az = len(az_edges_ref) - 1
        w_acc = np.zeros((n_lat, n_az), dtype=np.float64)
        c_acc = np.zeros((n_lat, n_az), dtype=np.float64)
        u_acc = np.zeros(n_lat, dtype=np.int64)
        for rec in recs:
            ci = rec["cat_idx"].get(cat_name)
            if ci is None:
                continue
            w_acc += rec["w"][ci]
            c_acc += rec["c"][ci]
            u_acc += rec["u"][ci]
        return build_2d_grid_from_histogram(w_acc, c_acc, u_acc, lat_edges=lat_edges_ref, az_edges=az_edges_ref)

    epochs: List[Dict[str, Any]] = []
    for lbl in sorted(grouped.keys(), key=lambda k: mid_dts[k]):
        recs = grouped[lbl]
        epochs.append(
            {
                "label": lbl,
                "mid_dt": mid_dts[lbl],
                "n_frames": len(recs),
                "grid_all": _agg_subset(recs, "all"),
                "grid_large": _agg_subset(recs, f"large_sel_r{r_idx}"),
                "grid_small": _agg_subset(recs, f"small_r{r_idx}"),
                "grid_fil": _agg_subset(recs, f"fil_r{r_idx}"),
                "grid_spot": _agg_subset(recs, f"spot_r{r_idx}"),
                "grid_ar": _agg_subset(recs, f"ar_r{r_idx}"),
                "area_fil_pct": float(np.mean([r["fil_area_pct"] for r in recs])),
                "area_spot_pct": float(np.mean([r["spot_area_pct"] for r in recs])),
                "area_ar_pct": float(np.mean([r["ar_plage_area_pct"] for r in recs])),
            }
        )

    pooled = {
        "all": _agg_subset(records, "all"),
        "large_selected": _agg_subset(records, f"large_sel_r{r_idx}"),
        "small_scale": _agg_subset(records, f"small_r{r_idx}"),
        "filament": _agg_subset(records, f"fil_r{r_idx}"),
        "sunspot": _agg_subset(records, f"spot_r{r_idx}"),
        "active_region": _agg_subset(records, f"ar_r{r_idx}"),
    }

    return {
        "epochs": epochs,
        "pooled": pooled,
        "lat_edges": lat_edges_ref,
        "az_edges": az_edges_ref,
        "near_radii": near_radii_ref,
        "patch_sizes": patch_sizes_ref,
        "n_frames_total": len(records),
    }


def plot_epoch_stratified_heatmaps(
    epochs: Sequence[Dict[str, Any]],
    view_mode: str = "azimuth",
    stitch_dual: bool = False,
    cmap: str = DEFAULT_HEATMAP_CMAP,
    max_epochs: int = 6,
    output_path: Optional[str] = None,
    title: str = "Epoch-Stratified 2D Orientation Heatmaps (Large+Near | Small-Scale | Difference)",
    fig: Optional[plt.Figure] = None,
) -> plt.Figure:
    """(1) Epoch-Stratified 2D Heatmap Grid (3 rows x K epochs)."""
    if not epochs:
        raise ValueError("epochs list is empty.")
    # Subsample evenly if there are more epochs than max_epochs
    if len(epochs) > max_epochs:
        sel_idx = np.linspace(0, len(epochs) - 1, max_epochs).round().astype(int)
        chosen = [epochs[int(i)] for i in dict.fromkeys(sel_idx.tolist())]
    else:
        chosen = list(epochs)

    n_e = len(chosen)
    created = fig is None
    if fig is None:
        fig = plt.figure(figsize=(max(10.5, 3.4 * n_e), 9.8), dpi=145)
    else:
        fig.clear()

    gs = gridspec.GridSpec(3, n_e, hspace=0.28, wspace=0.18, figure=fig)

    vals = []
    for ep in chosen:
        for key in ("grid_large", "grid_small"):
            f = ep[key]["smoothed_pct"]
            f = f[np.isfinite(f)]
            if f.size:
                vals.append(float(np.percentile(f, 98.5)))
    shared_vmax = max(vals) if vals else 10.0

    for c, ep in enumerate(chosen):
        hdr = f"{ep['label']} (n={ep['n_frames']})"
        ax0 = fig.add_subplot(gs[0, c])
        m0 = draw_2d_lat_orientation_panel(
            ax0, None, ep["grid_large"], view_mode=view_mode,
            stitch_dual=stitch_dual, cmap=cmap, vmax=shared_vmax,
            title=f"Large+Near\n{hdr}" if c == 0 else hdr,
        )
        if c > 0:
            ax0.set_ylabel("")
        ax0.set_xlabel("")

        ax1 = fig.add_subplot(gs[1, c])
        m1 = draw_2d_lat_orientation_panel(
            ax1, None, ep["grid_small"], view_mode=view_mode,
            stitch_dual=stitch_dual, cmap=cmap, vmax=shared_vmax,
            title="Small-Scale Quiet Sun" if c == 0 else "",
        )
        if c > 0:
            ax1.set_ylabel("")
        ax1.set_xlabel("")

        ax2 = fig.add_subplot(gs[2, c])
        m2 = draw_2d_difference_panel(
            ax2, None, ep["grid_large"], ep["grid_small"], view_mode=view_mode,
            stitch_dual=stitch_dual,
            title="ΔP = Large − Small" if c == 0 else "",
        )
        if c > 0:
            ax2.set_ylabel("")

        if c == n_e - 1:
            fig.colorbar(m0, ax=ax0, pad=0.02, fraction=0.05).set_label("%", fontsize=7.5)
            fig.colorbar(m1, ax=ax1, pad=0.02, fraction=0.05).set_label("%", fontsize=7.5)
            fig.colorbar(m2, ax=ax2, pad=0.02, fraction=0.05).set_label("Δ%", fontsize=7.5)

    fig.suptitle(title, fontsize=12.5, fontweight="bold", y=0.985)
    fig.subplots_adjust(left=0.06, right=0.94, top=0.90, bottom=0.06)

    if output_path:
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        fig.savefig(output_path, dpi=155, bbox_inches="tight")
        if created:
            plt.close(fig)
    return fig


def plot_orientation_butterfly_diagram(
    epochs: Sequence[Dict[str, Any]],
    output_path: Optional[str] = None,
    title: str = "Orientation Butterfly Diagram (Time × Latitude) — Color = Axial Equatorial Tilt, Size/Alpha ∝ R",
    fig: Optional[plt.Figure] = None,
) -> plt.Figure:
    """(2) Orientation Butterfly Diagram (Time x Latitude) for Large+Near vs Small-Scale (Hypothesis B)."""
    if not epochs:
        raise ValueError("epochs list is empty.")
    created = fig is None
    if fig is None:
        fig = plt.figure(figsize=(14.5, 8.6), dpi=150)
    else:
        fig.clear()

    axes = fig.subplots(2, 1, sharex=True)
    x_idx = np.arange(len(epochs))
    x_labels = [ep["label"] for ep in epochs]

    panel_specs = [
        (axes[0], "grid_large", "(A) Large-Scale + Near Region — Axial Mean Equatorial Tilt α(φ, t)"),
        (axes[1], "grid_small", "(B) Small-Scale Quiet Sun — Highlighting Rayleigh-Significant Bands (p<0.01, R≥0.15; Hypothesis B)"),
    ]

    cmap = matplotlib.colormaps.get_cmap("RdBu_r")
    norm = matplotlib.colors.Normalize(vmin=-90.0, vmax=90.0)
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])

    for ax, gkey, ptitle in panel_specs:
        xs, ys, tilts, rs, sigs = [], [], [], [], []
        for t_i, ep in enumerate(epochs):
            for b in ep[gkey]["band_stats"]:
                r_val = float(b["resultant_R"])
                tilt = float(b["equator_tilt_deg"])
                n_eff = int(b["n_unique_blocks"])
                if not (math.isfinite(r_val) and math.isfinite(tilt)) or n_eff < LOW_SAMPLE_THRESHOLD:
                    continue
                xs.append(t_i)
                ys.append(float(b["lat_center_deg"]))
                tilts.append(tilt)
                rs.append(r_val)
                sigs.append(bool(b["is_significant"] >= 0.5))

        if xs:
            xs_a = np.asarray(xs)
            ys_a = np.asarray(ys)
            tilts_a = np.asarray(tilts)
            rs_a = np.asarray(rs)
            sigs_a = np.asarray(sigs, dtype=bool)
            rgba = cmap(norm(tilts_a))
            # Modulate opacity & marker size by resultant R
            rgba[:, 3] = np.clip(0.18 + 1.15 * rs_a, 0.18, 0.96)
            sizes = np.clip(18.0 + 210.0 * rs_a, 18.0, 220.0)
            ax.scatter(xs_a, ys_a, c=rgba, s=sizes, marker="s", edgecolors="none", zorder=3)
            # Crisp dark outline around Rayleigh-significant bands (especially key for Hypothesis B!)
            if np.any(sigs_a):
                ax.scatter(
                    xs_a[sigs_a], ys_a[sigs_a],
                    facecolors="none", edgecolors="#0F172A", linewidth=0.95,
                    s=sizes[sigs_a] * 1.04, marker="s", zorder=5,
                    label="Rayleigh p < 0.01 & R ≥ 0.15",
                )
                ax.legend(loc="upper right", fontsize=8.0, framealpha=0.9)

        ax.axhline(0.0, color="#334155", linestyle="--", lw=0.9, alpha=0.6)
        ax.set_ylim(-75.0, 75.0)
        ax.set_ylabel("Solar Latitude φ (deg)", fontsize=9.0)
        ax.set_title(ptitle, fontsize=10.2, fontweight="bold", pad=6)
        ax.grid(True, linestyle=":", alpha=0.45)

    # Readable x-ticks
    step = max(1, len(x_labels) // 14)
    axes[1].set_xticks(x_idx[::step])
    axes[1].set_xticklabels(x_labels[::step], rotation=32, ha="right", fontsize=8.0)
    axes[1].set_xlabel("Time Epoch", fontsize=9.0)

    cb = fig.colorbar(sm, ax=axes.ravel().tolist(), pad=0.018, fraction=0.028)
    cb.set_label("Equatorial Tilt α = θ̄ − 90° (deg)\n(+ = NE–SW / N Joy's Law, − = NW–SE / S Joy's Law)", fontsize=8.5)

    fig.suptitle(title, fontsize=12.5, fontweight="bold", y=0.98)
    fig.subplots_adjust(left=0.07, right=0.88, top=0.91, bottom=0.11, hspace=0.22)

    if output_path:
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        fig.savefig(output_path, dpi=160, bbox_inches="tight")
        if created:
            plt.close(fig)
    return fig


def plot_time_series_r_and_significance(
    epochs: Sequence[Dict[str, Any]],
    epochs_cm: Optional[Sequence[Dict[str, Any]]] = None,
    output_path: Optional[str] = None,
    title: str = "Solar-Cycle Time Series — Concentration R(t), Significant Band Fraction & Divergence",
    fig: Optional[plt.Figure] = None,
) -> plt.Figure:
    """(3) Time-Series of R(t), Rayleigh-significant band fraction, and Large vs Small divergence."""
    if not epochs:
        raise ValueError("epochs list is empty.")
    created = fig is None
    if fig is None:
        fig = plt.figure(figsize=(13.8, 9.6), dpi=150)
    else:
        fig.clear()

    axes = fig.subplots(3, 1, sharex=True)
    x = np.arange(len(epochs))
    labels = [ep["label"] for ep in epochs]

    r_l, r_s, sig_frac_l, sig_frac_s, sep_ls = [], [], [], [], []
    a_fil, a_spot, a_ar = [], [], []
    for ep in epochs:
        r_l.append(float(ep["grid_large"]["overall_stats"]["resultant_R"]))
        r_s.append(float(ep["grid_small"]["overall_stats"]["resultant_R"]))
        sep_ls.append(
            _axial_dist_deg(
                float(ep["grid_large"]["overall_stats"]["axial_mean_deg"]),
                float(ep["grid_small"]["overall_stats"]["axial_mean_deg"]),
            )
        )
        for gkey, bucket in (("grid_large", sig_frac_l), ("grid_small", sig_frac_s)):
            bs = ep[gkey]["band_stats"]
            valid_b = [b for b in bs if int(b["n_unique_blocks"]) >= LOW_SAMPLE_THRESHOLD]
            sig_b = [b for b in valid_b if b["is_significant"] >= 0.5]
            bucket.append((100.0 * len(sig_b) / len(valid_b)) if valid_b else 0.0)
        a_fil.append(float(ep.get("area_fil_pct", 0.0)))
        a_spot.append(float(ep.get("area_spot_pct", 0.0)))
        a_ar.append(float(ep.get("area_ar_pct", 0.0)))

    # Panel 1: R(t)
    axes[0].plot(x, r_l, "o-", color=STRUCTURE_COLORS["large_selected"], lw=2.0, markersize=4.5, label="Large+Near R(t)")
    axes[0].plot(x, r_s, "s-", color=STRUCTURE_COLORS["small_scale"], lw=2.0, markersize=4.5, label="Small-Scale Quiet Sun R(t)")
    if epochs_cm and len(epochs_cm) == len(epochs):
        r_scm = [float(ep["grid_small"]["overall_stats"]["resultant_R"]) for ep in epochs_cm]
        axes[0].plot(x, r_scm, "^--", color="#0284C7", lw=1.6, markersize=4.0, label="CM Control Small-Scale R(t)")
    axes[0].axhline(0.15, color="#64748B", ls=":", lw=1.0)
    axes[0].set_ylabel("Resultant Length R(t)")
    axes[0].set_title("(A) Disk-Wide Orientation Concentration R(t)", fontsize=10.0, fontweight="bold")
    axes[0].grid(True, linestyle=":", alpha=0.5)
    axes[0].legend(fontsize=8.2, loc="upper right")

    # Panel 2: Fraction of Rayleigh-significant latitude bands (%)
    axes[1].plot(x, sig_frac_l, "o-", color=STRUCTURE_COLORS["large_selected"], lw=2.0, markersize=4.5, label="Large+Near Sig. Bands (%)")
    axes[1].plot(x, sig_frac_s, "s-", color=STRUCTURE_COLORS["small_scale"], lw=2.0, markersize=4.5, label="Small-Scale Sig. Bands (%) [Hyp. B]")
    if epochs_cm and len(epochs_cm) == len(epochs):
        cm_sf = []
        for ep in epochs_cm:
            bs = ep["grid_small"]["band_stats"]
            vb = [b for b in bs if int(b["n_unique_blocks"]) >= LOW_SAMPLE_THRESHOLD]
            sb = [b for b in vb if b["is_significant"] >= 0.5]
            cm_sf.append((100.0 * len(sb) / len(vb)) if vb else 0.0)
        axes[1].plot(x, cm_sf, "^--", color="#0284C7", lw=1.6, markersize=4.0, label="CM Control Small-Scale Sig. Bands (%)")
    axes[1].set_ylabel("Sig. Lat Bands (%)")
    axes[1].set_ylim(-2.0, 105.0)
    axes[1].set_title("(B) Fraction of Rayleigh-Significant Latitude Bands (p < 0.01 & R ≥ 0.15)", fontsize=10.0, fontweight="bold")
    axes[1].grid(True, linestyle=":", alpha=0.5)
    axes[1].legend(fontsize=8.2, loc="upper right")

    # Panel 3: Large-Scale Area % & Axial Separation |mean_L - mean_S|
    axes[2].stackplot(
        x, a_fil, a_spot, a_ar,
        labels=["Filament %", "Sunspot %", "AR Plage %"],
        colors=["#86EFAC", "#FDBA74", "#FDE047"],
        alpha=0.72,
    )
    ax2_t = axes[2].twinx()
    ax2_t.plot(x, sep_ls, "D-", color="#7C3AED", lw=1.8, markersize=4.2, label="|θ̄_Large − θ̄_Small| (deg)")
    ax2_t.set_ylabel("Axial Separation (deg)", color="#7C3AED")
    ax2_t.set_ylim(0.0, 92.0)
    axes[2].set_ylabel("Large-Scale Disk Area (%)")
    axes[2].set_title("(C) Solar Activity Coverage & Large-vs-Small Axial Divergence", fontsize=10.0, fontweight="bold")
    axes[2].grid(True, linestyle=":", alpha=0.5)
    axes[2].legend(fontsize=7.8, loc="upper left")
    ax2_t.legend(fontsize=7.8, loc="upper right")

    step = max(1, len(labels) // 14)
    axes[2].set_xticks(x[::step])
    axes[2].set_xticklabels(labels[::step], rotation=32, ha="right", fontsize=8.0)
    axes[2].set_xlabel("Time Epoch")

    fig.suptitle(title, fontsize=12.5, fontweight="bold", y=0.98)
    fig.subplots_adjust(left=0.07, right=0.92, top=0.92, bottom=0.10, hspace=0.28)

    if output_path:
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        fig.savefig(output_path, dpi=160, bbox_inches="tight")
        if created:
            plt.close(fig)
    return fig


def make_time_evolution_gif(
    epochs: Sequence[Dict[str, Any]],
    output_path: str,
    view_mode: str = "azimuth",
    stitch_dual: bool = False,
    cmap: str = DEFAULT_HEATMAP_CMAP,
    fps: float = 2.5,
) -> str:
    """(4) Optional animated GIF (Pillow) showing 2D heatmap evolution over time."""
    from PIL import Image

    if not epochs:
        raise ValueError("Cannot build GIF from empty epochs list.")

    vals = []
    for ep in epochs:
        for k in ("grid_large", "grid_small"):
            f = ep[k]["smoothed_pct"]
            f = f[np.isfinite(f)]
            if f.size:
                vals.append(float(np.percentile(f, 98.5)))
    shared_vmax = max(vals) if vals else 10.0

    frames: List[Image.Image] = []
    for ep in epochs:
        fig = plt.figure(figsize=(13.5, 4.8), dpi=110)
        gs = gridspec.GridSpec(1, 3, wspace=0.28, figure=fig)
        ax0 = fig.add_subplot(gs[0, 0])
        ax1 = fig.add_subplot(gs[0, 1])
        ax2 = fig.add_subplot(gs[0, 2])
        m0 = draw_2d_lat_orientation_panel(
            ax0, None, ep["grid_large"], view_mode=view_mode,
            stitch_dual=stitch_dual, cmap=cmap, vmax=shared_vmax,
            title=f"Large+Near (R={ep['grid_large']['overall_stats']['resultant_R']:.2f})",
        )
        m1 = draw_2d_lat_orientation_panel(
            ax1, None, ep["grid_small"], view_mode=view_mode,
            stitch_dual=stitch_dual, cmap=cmap, vmax=shared_vmax,
            title=f"Small-Scale (R={ep['grid_small']['overall_stats']['resultant_R']:.2f})",
        )
        m2 = draw_2d_difference_panel(
            ax2, None, ep["grid_large"], ep["grid_small"], view_mode=view_mode,
            stitch_dual=stitch_dual,
            title="Difference ΔP = Large − Small",
        )
        fig.colorbar(m0, ax=ax0, pad=0.02, fraction=0.045)
        fig.colorbar(m1, ax=ax1, pad=0.02, fraction=0.045)
        fig.colorbar(m2, ax=ax2, pad=0.02, fraction=0.045)
        fig.suptitle(f"Solar Orientation Evolution — Epoch {ep['label']} (frames={ep['n_frames']})", fontsize=12.0, fontweight="bold")
        fig.subplots_adjust(left=0.06, right=0.95, top=0.84, bottom=0.14)

        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=110)
        plt.close(fig)
        buf.seek(0)
        frames.append(Image.open(buf).convert("P", palette=Image.ADAPTIVE))

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    duration_ms = max(80, int(round(1000.0 / max(fps, 0.2))))
    frames[0].save(
        output_path,
        save_all=True,
        append_images=frames[1:],
        duration=duration_ms,
        loop=0,
        optimize=True,
    )
    return output_path
