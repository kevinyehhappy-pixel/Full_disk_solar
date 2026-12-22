"""Exact axial circular statistics (`0° ≡ 180°`) and vectorized multi-scale structure tensor.

All orientation angles follow the North-up solar FITS Col-10 (`surface_azimuth_deg`)
axial convention in `[0°, 180°)`:
- `0°` = Solar North–South (`N–S`)
- `90°` = Solar East–West (`E–W`, increasing clockwise from Solar North toward Solar West)
- Equatorial tilt `alpha = theta - 90° ∈ [-90°, +90°)` (Joy's law: Northern leading-
  equatorward tilt > 0°, Southern < 0°).

References
----------
- Fisher, N. I. (1993), *Statistical Analysis of Circular Data*, Cambridge Univ. Press.
- Mardia, K. V. & Jupp, P. E. (2000), *Directional Statistics*, Wiley.
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
from scipy.signal import find_peaks
from scipy.stats import chi2


def axial_distance_deg(
    a: Union[float, np.ndarray],
    b: Union[float, np.ndarray],
) -> Union[float, np.ndarray]:
    """Return acute axial angular difference in `[0°, 90°]` with `0° ≡ 180°`."""
    scalar = np.ndim(a) == 0 and np.ndim(b) == 0
    arr_a = np.asarray(a, dtype=np.float64)
    arr_b = np.asarray(b, dtype=np.float64)
    diff = np.mod(arr_a - arr_b, 180.0)
    acute = np.minimum(diff, 180.0 - diff)
    return float(acute) if scalar else acute


def deduplicate_spatial_blocks(
    cx: np.ndarray,
    cy: np.ndarray,
    coherence: np.ndarray,
    block_size: float,
) -> np.ndarray:
    """Return sorted indices keeping the max-coherence patch in each non-overlapping cell."""
    if block_size <= 0.0 or not math.isfinite(float(block_size)):
        raise ValueError(f"block_size must be positive and finite, got {block_size!r}.")

    cx_arr = np.asarray(cx, dtype=np.float64).ravel()
    cy_arr = np.asarray(cy, dtype=np.float64).ravel()
    coh_arr = np.asarray(coherence, dtype=np.float64).ravel()
    if not (cx_arr.shape == cy_arr.shape == coh_arr.shape):
        raise ValueError("cx, cy, and coherence must have the same length.")

    valid = np.flatnonzero(np.isfinite(cx_arr) & np.isfinite(cy_arr) & np.isfinite(coh_arr))
    if valid.size == 0:
        return np.empty(0, dtype=np.int64)

    # Sort valid indices by descending coherence so np.unique keeps the highest-C entry
    order = valid[np.argsort(-coh_arr[valid], kind="mergesort")]
    bx = np.floor(cx_arr[order] / float(block_size)).astype(np.int64)
    by = np.floor(cy_arr[order] / float(block_size)).astype(np.int64)

    # Pack 2-D integer cell coordinates into a 1-D structured key for fast O(N log N) unique
    # Offset by min to ensure non-negative keys
    bx_off = bx - bx.min()
    by_off = by - by.min()
    stride_y = int(by_off.max()) + 1
    cell_keys = bx_off * stride_y + by_off
    _, first_pos = np.unique(cell_keys, return_index=True)
    kept = np.sort(order[first_pos])
    return kept.astype(np.int64)


def compute_patch_weights(
    coherence: np.ndarray,
    area_factor: Optional[np.ndarray] = None,
    coherence_mode: str = "weighted_all",
    coherence_min: float = 0.025,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute `(valid_mask, weights)` for axial orientation weighting schemes.

    Supported `coherence_mode` values:
    - `"weighted_all"`: all finite patches with `C >= 0`, weighted by `C * area_factor`.
    - `"threshold"`: patches with `C >= coherence_min`, weighted by `C * area_factor`.
    - `"threshold_unweighted"`: patches with `C >= coherence_min`, weighted by `area_factor`.
    """
    coh = np.asarray(coherence, dtype=np.float64).ravel()
    if area_factor is None:
        af = np.ones_like(coh, dtype=np.float64)
    else:
        af = np.asarray(area_factor, dtype=np.float64).ravel()
        if af.shape != coh.shape:
            raise ValueError("area_factor must match coherence length.")

    finite = np.isfinite(coh) & np.isfinite(af) & (af > 0.0)
    mode = str(coherence_mode).strip().lower()

    if mode == "weighted_all":
        mask = finite & (coh >= 0.0)
        weights = np.where(mask, coh * af, 0.0)
    elif mode == "threshold":
        mask = finite & (coh >= float(coherence_min))
        weights = np.where(mask, coh * af, 0.0)
    elif mode == "threshold_unweighted":
        mask = finite & (coh >= float(coherence_min))
        weights = np.where(mask, af, 0.0)
    else:
        raise ValueError(
            f"Unknown coherence_mode {coherence_mode!r}; expected "
            "'weighted_all', 'threshold', or 'threshold_unweighted'."
        )
    return mask, weights.astype(np.float64)


def periodic_axial_kde(
    angles_deg: np.ndarray,
    weights: np.ndarray,
    grid_deg: Optional[np.ndarray] = None,
    sigma_deg: float = 5.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Periodic circular-Gaussian KDE on `[0°, 180°)` wrapping at `0° ≡ 180°`.

    Returns `(grid_deg, density)` normalized so the integral over `[0°, 180°)` is 1.0
    (units: probability per degree).
    """
    if sigma_deg <= 0.0 or not math.isfinite(float(sigma_deg)):
        raise ValueError(f"sigma_deg must be positive and finite, got {sigma_deg!r}.")

    grid = (
        np.arange(0.0, 180.0, 1.0, dtype=np.float64)
        if grid_deg is None
        else np.mod(np.asarray(grid_deg, dtype=np.float64).ravel(), 180.0)
    )
    if grid.size == 0:
        return grid, np.empty(0, dtype=np.float64)

    ang = np.asarray(angles_deg, dtype=np.float64).ravel()
    wts = np.asarray(weights, dtype=np.float64).ravel()
    valid = np.isfinite(ang) & np.isfinite(wts) & (wts > 0.0)
    if not np.any(valid):
        return grid, np.zeros_like(grid, dtype=np.float64)

    ang_v = np.mod(ang[valid], 180.0)
    wts_v = wts[valid]
    sig = float(sigma_deg)

    # Bin onto a fine 0.25-deg periodic grid (720 bins) using linear-split weights,
    # then evaluate wrapped Gaussian kernel directly on the 720-bin histogram.
    # This is O(N + 720 * len(grid)) and exact to < 1e-4 for sigma >= 1.5 deg.
    if ang_v.size <= 4096:
        diff = np.mod(grid[:, None] - ang_v[None, :], 180.0)
        acute = np.minimum(diff, 180.0 - diff)
        # Wrapped Gaussian includes k = -1, 0, +1 images for full accuracy even at large sigma
        kern = (
            np.exp(-0.5 * (acute / sig) ** 2)
            + np.exp(-0.5 * ((180.0 - acute) / sig) ** 2)
            + np.exp(-0.5 * ((180.0 + acute) / sig) ** 2)
        )
        dens = kern @ wts_v
    else:
        n_fine = 720
        step_fine = 180.0 / n_fine
        pos = ang_v / step_fine
        idx0 = np.floor(pos).astype(np.int64) % n_fine
        frac = pos - np.floor(pos)
        idx1 = (idx0 + 1) % n_fine
        hist = np.bincount(idx0, weights=wts_v * (1.0 - frac), minlength=n_fine)
        hist += np.bincount(idx1, weights=wts_v * frac, minlength=n_fine)
        fine_centers = np.arange(n_fine, dtype=np.float64) * step_fine
        diff = np.mod(grid[:, None] - fine_centers[None, :], 180.0)
        acute = np.minimum(diff, 180.0 - diff)
        kern = (
            np.exp(-0.5 * (acute / sig) ** 2)
            + np.exp(-0.5 * ((180.0 - acute) / sig) ** 2)
            + np.exp(-0.5 * ((180.0 + acute) / sig) ** 2)
        )
        dens = kern @ hist

    # Normalize to probability density per degree over [0, 180)
    if grid.size >= 2:
        order = np.argsort(grid)
        g_sorted = grid[order]
        d_sorted = dens[order]
        # Periodic trapezoid spacing
        gaps = np.diff(np.concatenate([g_sorted, [g_sorted[0] + 180.0]]))
        d_next = np.concatenate([d_sorted[1:], [d_sorted[0]]])
        area = float(np.sum(0.5 * (d_sorted + d_next) * gaps))
    else:
        area = float(dens[0] * 180.0)

    if area > 0.0:
        dens = dens / area
    return grid, dens.astype(np.float64)


def _weighted_axial_median(
    angles_deg: np.ndarray,
    weights: np.ndarray,
    mean_deg: float,
) -> float:
    """Weighted circular L1 median on doubled angles (Fisher 1993).

    Minimizes sum_i w_i * d_circ(2*theta_i, 2*theta) over theta in [0, 180).
    """
    n_coarse = 720  # 0.25-deg axial spacing
    step = 180.0 / n_coarse
    pos = np.mod(angles_deg, 180.0) / step
    idx0 = np.floor(pos).astype(np.int64) % n_coarse
    frac = pos - np.floor(pos)
    idx1 = (idx0 + 1) % n_coarse
    hist = np.bincount(idx0, weights=weights * (1.0 - frac), minlength=n_coarse)
    hist += np.bincount(idx1, weights=weights * frac, minlength=n_coarse)

    grid = np.arange(n_coarse, dtype=np.float64) * step
    # Circular L1 distance in doubled-angle space is 2 * axial_distance_deg
    diff = np.mod(grid[:, None] - grid[None, :], 180.0)
    dist_mat = np.minimum(diff, 180.0 - diff)
    losses = dist_mat @ hist

    min_loss = float(np.min(losses))
    # Break exact ties by choosing candidate closest to axial mean
    near_min = np.flatnonzero(losses <= min_loss * (1.0 + 1e-12) + 1e-15)
    if near_min.size == 1:
        best_coarse = float(grid[near_min[0]])
    else:
        dists_to_mean = axial_distance_deg(grid[near_min], mean_deg)
        best_coarse = float(grid[near_min[int(np.argmin(dists_to_mean))]])

    # Exact local refinement in +-0.5 deg window (0.025 deg step) on raw points
    fine_offsets = np.linspace(-0.5, 0.5, 41, dtype=np.float64)
    fine_grid = np.mod(best_coarse + fine_offsets, 180.0)
    if angles_deg.size <= 50000:
        f_diff = np.mod(fine_grid[:, None] - angles_deg[None, :], 180.0)
        f_losses = np.minimum(f_diff, 180.0 - f_diff) @ weights
    else:
        f_diff = np.mod(fine_grid[:, None] - grid[None, :], 180.0)
        f_losses = np.minimum(f_diff, 180.0 - f_diff) @ hist

    f_min = float(np.min(f_losses))
    f_near = np.flatnonzero(f_losses <= f_min * (1.0 + 1e-12) + 1e-15)
    if f_near.size == 1:
        med = float(fine_grid[f_near[0]])
    else:
        dists_to_mean = axial_distance_deg(fine_grid[f_near], mean_deg)
        med = float(fine_grid[f_near[int(np.argmin(dists_to_mean))]])
    return 0.0 if np.isclose(med, 180.0, atol=1e-10) else med


def _rayleigh_test(n_eff: int, resultant_r: float) -> Tuple[float, float]:
    """Rayleigh test statistic Z and small-sample-corrected p-value (Zar 1999 / Berens 2009)."""
    if n_eff < 2 or not math.isfinite(resultant_r):
        return 0.0, 1.0
    r_clamped = float(np.clip(resultant_r, 0.0, 1.0))
    n_f = float(n_eff)
    z = n_f * (r_clamped ** 2)
    r_n = n_f * r_clamped
    # Exact-to-O(n^-2) Rayleigh p-value (matches exp(-Z) for large n)
    radicand = max(0.0, 1.0 + 4.0 * n_f + 4.0 * (n_f * n_f - r_n * r_n))
    exponent = math.sqrt(radicand) - (1.0 + 2.0 * n_f)
    p = float(np.clip(math.exp(min(0.0, exponent)), 0.0, 1.0))
    return float(z), p


def _find_axial_modes(
    angles_deg: np.ndarray,
    weights: np.ndarray,
    sigma_deg: float = 5.0,
) -> Tuple[float, float, float, float]:
    """Return `(mode1_deg, mode1_frac, mode2_deg, mode2_frac)` from periodic KDE."""
    grid, dens = periodic_axial_kde(angles_deg, weights, sigma_deg=sigma_deg)
    max_d = float(np.max(dens)) if dens.size else 0.0
    if max_d <= 0.0:
        return float("nan"), 0.0, float("nan"), 0.0

    # Tile 3x so boundary peaks near 0 / 180 deg are detected cleanly
    tiled = np.tile(dens, 3)
    peaks_tiled, _ = find_peaks(tiled, distance=20, prominence=0.15 * max_d)
    # Keep peaks inside middle copy [180, 360)
    mid_peaks = [int(p - 180) for p in peaks_tiled if 180 <= p < 360]

    # Deduplicate any periodic-wrap near-duplicates (< 20 deg apart)
    mid_peaks.sort(key=lambda i: float(dens[i]), reverse=True)
    accepted: list[int] = []
    for p in mid_peaks:
        if all(axial_distance_deg(float(grid[p]), float(grid[q])) >= 20.0 for q in accepted):
            accepted.append(p)

    if not accepted:
        accepted = [int(np.argmax(dens))]

    w_sum = float(np.sum(weights))
    # Compute each peak's non-overlapping angular mass within +-15 deg (or half peak sep)
    top_peaks = accepted[:2]
    if len(top_peaks) == 1:
        p1 = float(grid[top_peaks[0]])
        m1_mask = axial_distance_deg(angles_deg, p1) <= 15.0
        f1 = float(np.sum(weights[m1_mask]) / w_sum) if w_sum > 0 else 0.0
        return p1, f1, float("nan"), 0.0

    p1 = float(grid[top_peaks[0]])
    p2 = float(grid[top_peaks[1]])
    half_sep = 0.5 * float(axial_distance_deg(p1, p2))
    win = min(15.0, half_sep)
    d1 = axial_distance_deg(angles_deg, p1)
    d2 = axial_distance_deg(angles_deg, p2)
    f1 = float(np.sum(weights[(d1 <= win) & (d1 <= d2)]) / w_sum) if w_sum > 0 else 0.0
    f2 = float(np.sum(weights[(d2 <= win) & (d2 < d1)]) / w_sum) if w_sum > 0 else 0.0

    if f2 < 0.05:
        m1_mask = axial_distance_deg(angles_deg, p1) <= 15.0
        f1 = float(np.sum(weights[m1_mask]) / w_sum) if w_sum > 0 else 0.0
        return p1, f1, float("nan"), 0.0
    return p1, f1, p2, f2


def compute_axial_summary(
    angles_deg: np.ndarray,
    weights: np.ndarray,
    cx: Optional[np.ndarray] = None,
    cy: Optional[np.ndarray] = None,
    coherence: Optional[np.ndarray] = None,
    block_size: Optional[float] = None,
) -> Dict[str, float]:
    """Compute exact axial circular summary statistics on `[0°, 180°)`.

    When `cx`, `cy`, `coherence`, and `block_size` are supplied, Rayleigh test
    (`rayleigh_z`, `rayleigh_p`, `is_significant`) uses deduplicated non-overlapping
    spatial blocks (`n_unique_blocks`) to prevent overlap inflation.
    """
    ang = np.asarray(angles_deg, dtype=np.float64).ravel()
    wts = np.asarray(weights, dtype=np.float64).ravel()
    if ang.shape != wts.shape:
        raise ValueError("angles_deg and weights must have the same length.")

    valid = np.isfinite(ang) & np.isfinite(wts) & (wts > 0.0)
    n_patches = int(np.count_nonzero(valid))

    if n_patches == 0:
        return {
            "n_patches": 0,
            "n_unique_blocks": 0,
            "weight_sum": 0.0,
            "axial_mean_deg": float("nan"),
            "axial_median_deg": float("nan"),
            "mean_median_diff_deg": float("nan"),
            "equator_tilt_deg": float("nan"),
            "equator_tilt_median_deg": float("nan"),
            "resultant_R": float("nan"),
            "circular_std_deg": float("nan"),
            "rayleigh_z": float("nan"),
            "rayleigh_p": float("nan"),
            "is_significant": False,
            "mode1_deg": float("nan"),
            "mode1_frac": 0.0,
            "mode2_deg": float("nan"),
            "mode2_frac": 0.0,
        }

    ang_v = np.mod(ang[valid], 180.0)
    wts_v = wts[valid]
    w_sum = float(np.sum(wts_v))

    phi = np.deg2rad(2.0 * ang_v)
    c_sum = float(np.sum(wts_v * np.cos(phi)))
    s_sum = float(np.sum(wts_v * np.sin(phi)))
    resultant_r = float(np.clip(math.hypot(c_sum, s_sum) / w_sum, 0.0, 1.0))
    mean_deg = float((0.5 * math.degrees(math.atan2(s_sum, c_sum))) % 180.0)
    if np.isclose(mean_deg, 180.0, atol=1e-10):
        mean_deg = 0.0

    circular_std_deg = float(
        math.degrees(0.5 * math.sqrt(-2.0 * math.log(max(resultant_r, 1e-12))))
    )
    median_deg = _weighted_axial_median(ang_v, wts_v, mean_deg)
    mean_median_diff = float(axial_distance_deg(mean_deg, median_deg))
    equator_tilt = float(mean_deg - 90.0)
    equator_tilt_median = float(median_deg - 90.0)

    # Deduplicated effective sample size & Rayleigh test
    if (
        cx is not None
        and cy is not None
        and coherence is not None
        and block_size is not None
        and float(block_size) > 0.0
    ):
        cx_v = np.asarray(cx, dtype=np.float64).ravel()[valid]
        cy_v = np.asarray(cy, dtype=np.float64).ravel()[valid]
        coh_v = np.asarray(coherence, dtype=np.float64).ravel()[valid]
        keep_idx = deduplicate_spatial_blocks(cx_v, cy_v, coh_v, float(block_size))
        n_unique = int(keep_idx.size)
        if n_unique >= 2:
            phi_u = phi[keep_idx]
            w_u = wts_v[keep_idx]
            w_u_sum = float(np.sum(w_u))
            r_eff = (
                float(
                    np.clip(
                        math.hypot(
                            float(np.sum(w_u * np.cos(phi_u))),
                            float(np.sum(w_u * np.sin(phi_u))),
                        )
                        / w_u_sum,
                        0.0,
                        1.0,
                    )
                )
                if w_u_sum > 0.0
                else 0.0
            )
            ray_z, ray_p = _rayleigh_test(n_unique, r_eff)
        else:
            ray_z, ray_p = 0.0, 1.0
    else:
        n_unique = n_patches
        ray_z, ray_p = _rayleigh_test(n_unique, resultant_r)

    is_sig = bool(math.isfinite(ray_p) and (ray_p < 0.01) and (resultant_r >= 0.15))
    mode1_deg, mode1_frac, mode2_deg, mode2_frac = _find_axial_modes(ang_v, wts_v)

    return {
        "n_patches": n_patches,
        "n_unique_blocks": n_unique,
        "weight_sum": w_sum,
        "axial_mean_deg": mean_deg,
        "axial_median_deg": median_deg,
        "mean_median_diff_deg": mean_median_diff,
        "equator_tilt_deg": equator_tilt,
        "equator_tilt_median_deg": equator_tilt_median,
        "resultant_R": resultant_r,
        "circular_std_deg": circular_std_deg,
        "rayleigh_z": ray_z,
        "rayleigh_p": ray_p,
        "is_significant": is_sig,
        "mode1_deg": mode1_deg,
        "mode1_frac": mode1_frac,
        "mode2_deg": mode2_deg,
        "mode2_frac": mode2_frac,
    }


def _watson_u2_asymptotic_p(u2: float) -> float:
    """Asymptotic p-value for Watson's U^2 statistic (Watson 1961 / Stephens 1970)."""
    if not math.isfinite(u2) or u2 <= 0.0:
        return 1.0
    if u2 < 0.015:
        return 1.0
    total = 0.0
    two_pi2_u2 = 2.0 * (math.pi ** 2) * u2
    for m in range(1, 20):
        term = math.exp(-two_pi2_u2 * (m * m))
        total += term if (m % 2 == 1) else -term
        if term < 1e-15:
            break
    return float(np.clip(2.0 * total, 0.0, 1.0))


def compare_axial_distributions(
    angles_a: np.ndarray,
    weights_a: np.ndarray,
    angles_b: np.ndarray,
    weights_b: np.ndarray,
    bins: int = 36,
    n_eff_a: Optional[int] = None,
    n_eff_b: Optional[int] = None,
) -> Dict[str, float]:
    """Compare two axial orientation distributions on `[0°, 180°)`.

    Returns:
        `axial_sep_deg`: acute axial separation between weighted means in `[0°, 90°]`.
        `js_divergence`: Jensen–Shannon divergence in bits `[0, 1]` on `bins` histogram.
        `mww_stat`, `mww_p`: Mardia–Watson–Wheeler uniform-scores test on doubled angles
            scaled to deduplicated effective sample sizes (`n_eff_a`, `n_eff_b`).
        `watson_u2`, `watson_p`: two-sample Watson `U^2` test on doubled angles.
    """
    aa = np.asarray(angles_a, dtype=np.float64).ravel()
    wa = np.asarray(weights_a, dtype=np.float64).ravel()
    ab = np.asarray(angles_b, dtype=np.float64).ravel()
    wb = np.asarray(weights_b, dtype=np.float64).ravel()

    va = np.isfinite(aa) & np.isfinite(wa) & (wa > 0.0)
    vb = np.isfinite(ab) & np.isfinite(wb) & (wb > 0.0)
    aa, wa = np.mod(aa[va], 180.0), wa[va]
    ab, wb = np.mod(ab[vb], 180.0), wb[vb]

    if aa.size == 0 or ab.size == 0:
        return {
            "axial_sep_deg": float("nan"),
            "js_divergence": float("nan"),
            "mww_stat": float("nan"),
            "mww_p": float("nan"),
            "watson_u2": float("nan"),
            "watson_p": float("nan"),
        }

    # 1. Axial mean separation
    phi_a = np.deg2rad(2.0 * aa)
    phi_b = np.deg2rad(2.0 * ab)
    mean_a = float(
        (0.5 * math.degrees(math.atan2(float(np.sum(wa * np.sin(phi_a))), float(np.sum(wa * np.cos(phi_a)))))) % 180.0
    )
    mean_b = float(
        (0.5 * math.degrees(math.atan2(float(np.sum(wb * np.sin(phi_b))), float(np.sum(wb * np.cos(phi_b)))))) % 180.0
    )
    axial_sep = float(axial_distance_deg(mean_a, mean_b))

    # 2. Jensen-Shannon divergence (base-2 bits, in [0, 1])
    edges = np.linspace(0.0, 180.0, int(bins) + 1)
    ha, _ = np.histogram(aa, bins=edges, weights=wa)
    hb, _ = np.histogram(ab, bins=edges, weights=wb)
    pa = ha / max(float(np.sum(ha)), 1e-15)
    pb = hb / max(float(np.sum(hb)), 1e-15)
    pm = 0.5 * (pa + pb)
    kl_a = np.where(pa > 0.0, pa * np.log2(np.where(pa > 0.0, pa / np.maximum(pm, 1e-30), 1.0)), 0.0)
    kl_b = np.where(pb > 0.0, pb * np.log2(np.where(pb > 0.0, pb / np.maximum(pm, 1e-30), 1.0)), 0.0)
    js_div = float(np.clip(0.5 * (np.sum(kl_a) + np.sum(kl_b)), 0.0, 1.0))

    # 3. Effective sample sizes (prevent overlap inflation)
    na = float(min(aa.size, int(n_eff_a))) if (n_eff_a is not None and n_eff_a > 0) else float(aa.size)
    nb = float(min(ab.size, int(n_eff_b))) if (n_eff_b is not None and n_eff_b > 0) else float(ab.size)
    n_tot = na + nb

    if na < 2.0 or nb < 2.0:
        return {
            "axial_sep_deg": axial_sep,
            "js_divergence": js_div,
            "mww_stat": float("nan"),
            "mww_p": float("nan"),
            "watson_u2": float("nan"),
            "watson_p": float("nan"),
        }

    # Normalize weights within each sample to sum to its effective sample size
    wa_eff = wa * (na / float(np.sum(wa)))
    wb_eff = wb * (nb / float(np.sum(wb)))

    # Pool doubled angles in [0, 2*pi)
    pooled_phi = np.concatenate([phi_a, phi_b])
    pooled_wa = np.concatenate([wa_eff, np.zeros_like(wb_eff)])
    pooled_wb = np.concatenate([np.zeros_like(wa_eff), wb_eff])
    order = np.argsort(pooled_phi, kind="mergesort")
    s_phi = pooled_phi[order]
    s_wa = pooled_wa[order]
    s_wb = pooled_wb[order]

    # Collapse exact ties so mid-ranks and CDF jumps are invariant to tie ordering
    uniq_phi, inv_idx = np.unique(s_phi, return_inverse=True)
    if uniq_phi.size < s_phi.size:
        g_wa = np.bincount(inv_idx, weights=s_wa)
        g_wb = np.bincount(inv_idx, weights=s_wb)
    else:
        g_wa = s_wa
        g_wb = s_wb

    g_w = g_wa + g_wb
    cum_w = np.cumsum(g_w)
    # Mid-rank in (0, n_tot] -> uniform circular score gamma in (0, 2*pi]
    mid_ranks = cum_w - 0.5 * g_w
    gamma = (2.0 * math.pi / n_tot) * mid_ranks

    # 3a. Mardia-Watson-Wheeler uniform-scores test
    c_a = float(np.sum(g_wa * np.cos(gamma)))
    s_a = float(np.sum(g_wa * np.sin(gamma)))
    r_a2 = c_a * c_a + s_a * s_a
    # Finite-sample unbiased scaling 2*(N-1)/(na*nb) * R_a^2 -> chi2(df=2)
    mww_stat = float(2.0 * max(n_tot - 1.0, 1.0) / (na * nb) * r_a2)
    mww_p = float(np.clip(chi2.sf(mww_stat, df=2), 0.0, 1.0))

    # 3b. Two-sample Watson U^2 test
    cdf_a = np.cumsum(g_wa) / na
    cdf_b = np.cumsum(g_wb) / nb
    d_diff = cdf_a - cdf_b
    dw = g_w / n_tot
    d_bar = float(np.sum(dw * d_diff))
    u2_stat = float((na * nb / n_tot) * np.sum(dw * ((d_diff - d_bar) ** 2)))
    u2_p = _watson_u2_asymptotic_p(u2_stat)

    return {
        "axial_sep_deg": axial_sep,
        "js_divergence": js_div,
        "mww_stat": mww_stat,
        "mww_p": mww_p,
        "watson_u2": u2_stat,
        "watson_p": u2_p,
    }


def project_solar_coordinates_vec(
    c_x: np.ndarray,
    c_y: np.ndarray,
    xc: float,
    yc: float,
    rsun_px: float,
    b0_deg: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Vectorized Stonyhurst heliographic coordinate inverse (matches `class3_analyze.py`)."""
    norm_x = (c_x - xc) / rsun_px
    norm_y = -(c_y - yc) / rsun_px

    r_n = np.hypot(norm_x, norm_y)
    rho_rad = np.arcsin(np.clip(r_n, 0.0, 1.0))
    b0_rad = math.radians(float(b0_deg))

    safe_r = np.where(r_n > 1e-7, r_n, 1.0)
    cos_psi = np.where(r_n > 1e-7, norm_y / safe_r, 1.0)
    sin_psi = np.where(r_n > 1e-7, norm_x / safe_r, 0.0)

    sin_lat = math.sin(b0_rad) * np.cos(rho_rad) + math.cos(b0_rad) * np.sin(rho_rad) * cos_psi
    lat_rad = np.arcsin(np.clip(sin_lat, -1.0, 1.0))
    cos_lat = np.maximum(np.cos(lat_rad), 1e-6)

    sin_lon_cos_lat = np.sin(rho_rad) * sin_psi
    cos_lon_num = (np.cos(rho_rad) - math.sin(b0_rad) * sin_lat) / max(math.cos(b0_rad), 1e-6)
    lon_rad = np.arctan2(np.clip(sin_lon_cos_lat, -1.0, 1.0), cos_lon_num)

    return np.rad2deg(lat_rad), np.rad2deg(lon_rad)


def image_angle_to_surface_azimuth_vec(
    theta_deg: np.ndarray,
    lat_deg: np.ndarray,
    lon_deg: np.ndarray,
    b0_deg: float = 0.0,
) -> np.ndarray:
    """Vectorized spherical Jacobian inverse matching patched `class3_analyze.py`.

    Uses the corrected `abs(cos_lat) >= 1e-6` & `abs(det) >= 1e-7` guard so valid
    visible-disk points at `|lon| = 90°` when `B0 != 0` are preserved.
    """
    theta_rad = np.deg2rad(theta_deg)
    lat_rad = np.deg2rad(lat_deg)
    lon_rad = np.deg2rad(lon_deg)
    b0_rad = math.radians(float(b0_deg))

    cos_lat = np.cos(lat_rad)
    cos_lon = np.cos(lon_rad)
    sin_lat = np.sin(lat_rad)
    sin_lon = np.sin(lon_rad)
    sin_b0 = math.sin(b0_rad)
    cos_b0 = math.cos(b0_rad)

    dx = np.sin(theta_rad)
    dy = -np.cos(theta_rad)

    j11 = cos_lat * cos_lon
    j12 = -sin_lat * sin_lon
    j21 = -cos_lat * sin_b0 * sin_lon
    j22 = -(cos_lat * cos_b0 + sin_lat * sin_b0 * cos_lon)

    det = j11 * j22 - j12 * j21
    valid = (np.abs(cos_lat) >= 1e-6) & (np.abs(det) >= 1e-7)
    safe_det = np.where(valid, det, 1.0)

    dlon = (j22 * dx - j12 * dy) / safe_det
    dlat = (-j21 * dx + j11 * dy) / safe_det
    ds_west = cos_lat * dlon
    ds_north = dlat

    az = np.rad2deg(np.arctan2(ds_west, ds_north)) % 180.0
    az = np.where(np.isclose(az, 180.0, atol=1e-10), 0.0, az)
    az = np.where(valid, az, np.nan)
    return az


def compute_patch_tensor_multiscale(
    blurred_u8: np.ndarray,
    cx: float,
    cy: float,
    rsun_px: float,
    b0_deg: float,
    l0_deg: float,
    patch_sizes: Sequence[int] = (16, 22, 32, 45),
    disk_margin_ratio: float = 0.92,
    strides: Optional[Dict[int, int]] = None,
    ksize: int = 3,
) -> Dict[int, Dict[str, np.ndarray]]:
    """Compute vectorized multi-scale structure tensor & Col-10 surface azimuths.

    Computes Sobel gradients (`Ix, Iy`) and OpenCV integral images (`Ixx, Iyy, Ixy`)
    once, then evaluates all requested `patch_sizes` at 50% overlap (`stride = p // 2`
    unless overridden by `strides`).

    Returns
    -------
    dict mapping `int(patch_size)` to a dict of 1-D `float64` arrays:
        - `cx`, `cy`: patch center coordinates (0-based pixels)
        - `coherence`: structure tensor anisotropy coherence `C ∈ [0, 1]`
        - `image_orientation_deg`: image-plane tangent angle `[0°, 180°)`
        - `solar_lat`, `solar_lon`: Stonyhurst heliographic lat/lon (deg)
        - `surface_azimuth_deg`: Col-10 B0-corrected spherical azimuth `[0°, 180°)`
        - `area_factor`: exact spherical surface-to-image ratio `1 / cos(rho)`
    """
    _ = float(l0_deg)  # retained in API signature for Carrington context / pipeline parity
    img_f = np.asarray(blurred_u8, dtype=np.float32)
    if img_f.ndim != 2:
        raise ValueError(f"Expected 2-D image, got shape {img_f.shape}.")

    h, w = img_f.shape
    ix = cv2.Sobel(img_f, cv2.CV_32F, 1, 0, ksize=int(ksize))
    iy = cv2.Sobel(img_f, cv2.CV_32F, 0, 1, ksize=int(ksize))

    ixx_int = cv2.integral(ix * ix)
    iyy_int = cv2.integral(iy * iy)
    ixy_int = cv2.integral(ix * iy)

    out: Dict[int, Dict[str, np.ndarray]] = {}
    max_dist = float(disk_margin_ratio) * float(rsun_px)

    for raw_ps in patch_sizes:
        ps = int(raw_ps)
        if ps <= 0:
            raise ValueError(f"patch_size must be positive, got {ps}.")
        step = (
            int(strides[ps])
            if (strides is not None and ps in strides)
            else max(1, ps // 2)
        )
        ys = np.arange(0, h - ps + 1, step, dtype=np.int32)
        xs = np.arange(0, w - ps + 1, step, dtype=np.int32)

        if ys.size == 0 or xs.size == 0:
            empty = np.empty(0, dtype=np.float64)
            out[ps] = {
                "cx": empty,
                "cy": empty.copy(),
                "coherence": empty.copy(),
                "image_orientation_deg": empty.copy(),
                "solar_lat": empty.copy(),
                "solar_lon": empty.copy(),
                "surface_azimuth_deg": empty.copy(),
                "area_factor": empty.copy(),
            }
            continue

        yy, xx = np.meshgrid(ys, xs, indexing="ij")
        yy = yy.ravel()
        xx = xx.ravel()

        c_x = xx.astype(np.float64) + ps / 2.0
        c_y = yy.astype(np.float64) + ps / 2.0
        dist = np.hypot(c_x - float(cx), c_y - float(cy))
        valid = dist <= max_dist

        if not np.any(valid):
            empty = np.empty(0, dtype=np.float64)
            out[ps] = {
                "cx": empty,
                "cy": empty.copy(),
                "coherence": empty.copy(),
                "image_orientation_deg": empty.copy(),
                "solar_lat": empty.copy(),
                "solar_lon": empty.copy(),
                "surface_azimuth_deg": empty.copy(),
                "area_factor": empty.copy(),
            }
            continue

        yy = yy[valid]
        xx = xx[valid]
        c_x = c_x[valid]
        c_y = c_y[valid]
        y2 = yy + ps
        x2 = xx + ps
        area = float(ps * ps)

        jxx = (ixx_int[y2, x2] - ixx_int[yy, x2] - ixx_int[y2, xx] + ixx_int[yy, xx]) / area
        jyy = (iyy_int[y2, x2] - iyy_int[yy, x2] - iyy_int[y2, xx] + iyy_int[yy, xx]) / area
        jxy = (ixy_int[y2, x2] - ixy_int[yy, x2] - ixy_int[y2, xx] + ixy_int[yy, xx]) / area

        diff = np.sqrt((jxx - jyy) ** 2 + 4.0 * (jxy ** 2))
        l1 = 0.5 * (jxx + jyy + diff)
        l2 = 0.5 * (jxx + jyy - diff)
        coherence = ((l1 - l2) / (l1 + l2 + 1e-12)) ** 2

        theta_rad = 0.5 * np.arctan2(2.0 * jxy, jxx - jyy)
        theta_deg = np.rad2deg(theta_rad) % 180.0
        theta_deg = np.where(np.isclose(theta_deg, 180.0, atol=1e-10), 0.0, theta_deg)

        solar_lat, solar_lon = project_solar_coordinates_vec(
            c_x, c_y, float(cx), float(cy), float(rsun_px), b0_deg=float(b0_deg)
        )
        surface_az = image_angle_to_surface_azimuth_vec(
            theta_deg, solar_lat, solar_lon, b0_deg=float(b0_deg)
        )

        rn2 = ((c_x - float(cx)) / float(rsun_px)) ** 2 + ((c_y - float(cy)) / float(rsun_px)) ** 2
        cos_rho = np.sqrt(np.maximum(1.0 - np.minimum(rn2, 0.999999), 1e-6))
        area_factor = 1.0 / cos_rho

        out[ps] = {
            "cx": c_x.astype(np.float64),
            "cy": c_y.astype(np.float64),
            "coherence": coherence.astype(np.float64),
            "image_orientation_deg": theta_deg.astype(np.float64),
            "solar_lat": solar_lat.astype(np.float64),
            "solar_lon": solar_lon.astype(np.float64),
            "surface_azimuth_deg": surface_az.astype(np.float64),
            "area_factor": area_factor.astype(np.float64),
        }

    return out
