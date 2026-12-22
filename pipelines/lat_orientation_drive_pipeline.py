"""Batch Latitude x Orientation 2D Heatmap & Wind Rose Pipeline (Drive / GONG Retriever / Local).

Processes full-disk H-alpha FITS frames using:
1. Full solar calibration via `src/retriever/fits_loader.py` (`flip_north_up=True`,
   `derotate_crota2=True`, WCS `PCi_j` fallback, limb-darkening-flattened `flat_data`).
2. Unified large-scale structure detection via `src/features/large_scale_region_detector.py`
   (`filament`, `sunspot`, bright `active_region` plage, extreme flare flagging,
   geodesic/pixel & structure-scaled `R_struct` distance maps).
3. Multi-scale vectorized Structure Tensor (`16px, 22px, 32px, 45px`, 50% overlap) on
   limb-darkening-flattened CLAHE + Gaussian-blurred disk via
   `src/stats/axial_orientation_metrics.py`.
4. Compact per-frame `.npz` histogram storage in
   `outputs/lat_orientation_heatmap/frame_histograms/` (all patch sizes x Full/CM control
   x weighted_all/threshold x structures/radii/shells), enabling instant zero-recompute
   re-binning across arbitrary time windows (`weekly`, `monthly`, `quarterly`, `yearly`,
   `carrington`, or `custom` N days).
5. Master CSVs + publication-ready Wind Roses, 2D Heatmaps, Hypothesis B Central-Meridian
   Control, Multi-Scale Comparison, Radius-Sensitivity Diagnostics, and Time-Evolution
   Butterfly / Epoch / GIF charts via `src/stats/lat_orientation_heatmap.py`.

Usage (CLI)
-----------
    python pipelines\\lat_orientation_drive_pipeline.py ^
        --cadence-preset monthly ^
        --patch-sizes 16,22,32,45 ^
        --near-radii 0.02,0.05,0.08,0.12 ^
        --dist-metric geodesic ^
        --time-bin monthly ^
        --workers 4
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import datetime as dt
import hashlib
import math
import os
import re
import shutil
import sys
import tempfile
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

import cv2
import numpy as np

# Resolve project paths per docs/SORTING_MANUAL.md
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_SCRIPT_DIR)
_SRC_DIR = os.path.join(_PROJECT_ROOT, "src")
for _p in (
    _SCRIPT_DIR,
    _SRC_DIR,
    os.path.join(_SRC_DIR, "drive"),
    os.path.join(_SRC_DIR, "stats"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import solar_cycle_drive_pipeline as scdp
from features.large_scale_region_detector import (
    LargeScaleParams,
    classify_concentric_shells,
    classify_patches_by_zone,
    detect_large_scale_regions,
)
from retriever.fits_loader import load_solar_fits
from stats import axial_orientation_metrics as aom
from stats import lat_orientation_heatmap as loh


CADENCE_PRESET_FOLDERS = {
    "weekly": "專題/原始檔_weekly",
    "monthly": "專題/原始檔",
}
DEFAULT_SOURCE_FOLDER = CADENCE_PRESET_FOLDERS["weekly"]
DEFAULT_OUTPUT_FOLDER = "專題/緯度方向熱圖分析"
DEFAULT_LOCAL_OUTPUT_DIR = os.path.join(_PROJECT_ROOT, "outputs", "lat_orientation_heatmap")

FRAME_SUMMARY_FIELDNAMES = [
    "file_id",
    "filename",
    "drive_rel_path",
    "obs_datetime",
    "site",
    "b0_deg",
    "l0_deg",
    "crota2_deg",
    "solar_p_deg",
    "applied_rotation_deg",
    "cx",
    "cy",
    "rsun_px",
    "s0_km_per_px",
    "patch_size",
    "stride",
    "include_plage",
    "dist_metric",
    "near_mode",
    "near_radius_r",
    "is_flare_frame",
    "flare_pixel_frac",
    "fil_area_pct",
    "spot_area_pct",
    "ar_plage_area_pct",
    "large_near_patch_pct",
    "small_scale_patch_pct",
    "all_mean_az_deg",
    "all_median_az_deg",
    "all_R",
    "large_near_mean_az_deg",
    "large_near_median_az_deg",
    "large_near_R",
    "small_mean_az_deg",
    "small_median_az_deg",
    "small_R",
    "axial_diff_large_vs_small_deg",
    "npz_filename",
]

BAND_STATS_FIELDNAMES = [
    "epoch",
    "scope",
    "patch_size",
    "coherence_mode",
    "zone",
    "near_radius_label",
    "lat_min_deg",
    "lat_max_deg",
    "n_patches",
    "n_unique_blocks",
    "weight_sum",
    "axial_mean_deg",
    "axial_median_deg",
    "mean_median_diff_deg",
    "equator_tilt_deg",
    "resultant_R",
    "circular_std_deg",
    "rayleigh_p",
    "mode1_deg",
    "mode1_frac",
    "mode2_deg",
    "mode2_frac",
]

GRID_2D_FIELDNAMES = [
    "epoch",
    "scope",
    "patch_size",
    "zone",
    "near_radius_label",
    "lat_min_deg",
    "lat_max_deg",
    "az_min_deg",
    "az_max_deg",
    "raw_count",
    "weighted_sum",
    "pct_within_lat_band",
    "smoothed_pct",
]

RADIUS_SENS_FIELDNAMES = [
    "epoch",
    "dist_mode",
    "radius_value",
    "radius_label",
    "shell_or_cum",
    "n_patches_large_near",
    "n_patches_small",
    "R_large_near",
    "R_small",
    "mean_az_large_near_deg",
    "mean_az_small_deg",
    "axial_sep_deg",
    "js_divergence",
    "watson_u2_stat",
    "p_value",
]


# ---------------------------------------------------------------------------
# Parsing & Preprocessing Helpers
# ---------------------------------------------------------------------------
def parse_int_list(raw: Sequence[int] | str, default: Sequence[int] = (16, 22, 32, 45)) -> Tuple[int, ...]:
    if isinstance(raw, str):
        toks = [t.strip() for t in re.split(r"[,;\s]+", raw) if t.strip()]
        vals = [int(t) for t in toks] if toks else list(default)
    else:
        vals = [int(x) for x in raw]
    out: List[int] = []
    for v in vals:
        if v > 0 and v not in out:
            out.append(v)
    return tuple(out) if out else tuple(default)


def parse_float_list(raw: Sequence[float] | str, default: Sequence[float] = (0.02, 0.05, 0.08, 0.12)) -> Tuple[float, ...]:
    if isinstance(raw, str):
        toks = [t.strip() for t in re.split(r"[,;\s]+", raw) if t.strip()]
        vals = [float(t) for t in toks] if toks else list(default)
    else:
        vals = [float(x) for x in raw]
    out = sorted({v for v in vals if math.isfinite(v) and v > 0.0})
    return tuple(out) if out else tuple(default)


def parse_structures(raw: Sequence[str] | str) -> Tuple[str, ...]:
    if isinstance(raw, str):
        toks = [t.strip().lower() for t in re.split(r"[,;\s]+", raw) if t.strip()]
    else:
        toks = [str(t).strip().lower() for t in raw if str(t).strip()]
    valid = ("filament", "sunspot", "active_region")
    alias = {
        "filament": "filament",
        "fil": "filament",
        "sunspot": "sunspot",
        "spot": "sunspot",
        "active_region": "active_region",
        "ar": "active_region",
        "ar_plage": "active_region",
        "plage": "active_region",
    }
    out: List[str] = []
    for t in toks:
        mapped = alias.get(t)
        if mapped and mapped not in out:
            out.append(mapped)
    return tuple(out) if out else valid


def compute_flattened_clahe_blur(
    flat_data: np.ndarray,
    usable_mask: np.ndarray,
    clip_limit: float = 3.0,
    tile_grid_size: int = 8,
) -> Tuple[np.ndarray, np.ndarray]:
    """Convert limb-darkening-flattened `flat_data` to robust uint8 -> CLAHE -> GaussianBlur.

    Eliminates radial limb-darkening gradient contamination near r -> 0.92 R_sun.
    """
    arr = np.asarray(flat_data, dtype=np.float32)
    valid = usable_mask & np.isfinite(arr)
    if np.any(valid):
        lo, hi = np.percentile(arr[valid], [0.5, 99.5])
    else:
        finite = arr[np.isfinite(arr)]
        lo, hi = (np.percentile(finite, [0.5, 99.5]) if finite.size else (0.0, 1.0))
    if not (math.isfinite(lo) and math.isfinite(hi)) or hi <= lo:
        hi = lo + 1.0
    norm = np.clip((np.nan_to_num(arr, nan=lo) - lo) * (255.0 / (hi - lo)), 0.0, 255.0).astype(np.uint8)
    norm[~usable_mask] = 0
    clahe = cv2.createCLAHE(
        clipLimit=float(clip_limit),
        tileGridSize=(int(tile_grid_size), int(tile_grid_size)),
    )
    enhanced = clahe.apply(norm)
    blurred = cv2.GaussianBlur(enhanced, (3, 3), 1.0)
    return enhanced, blurred


def _safe_npz_name(filename: str, file_id: str) -> str:
    stem = os.path.basename(filename)
    for ext in (".fits.fz", ".fits.gz", ".fits", ".fts.fz", ".fts"):
        if stem.lower().endswith(ext):
            stem = stem[: -len(ext)]
            break
    safe_stem = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("_") or "frame"
    fid_hash = hashlib.sha1(str(file_id).encode("utf-8")).hexdigest()[:8]
    return f"{safe_stem}_{fid_hash}.npz"


def _fmt_radius_label(r_val: float, near_mode: str) -> str:
    unit = "R" if near_mode == "r_sun" else "Rs"
    return f"{r_val:g}{unit}"


def _bin_subset_hist_and_unique(
    lat_deg: np.ndarray,
    az_deg: np.ndarray,
    weights: np.ndarray,
    cx: np.ndarray,
    cy: np.ndarray,
    coherence: np.ndarray,
    mask: np.ndarray,
    block_size: float,
    lat_edges: np.ndarray,
    az_edges: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return `(w_hist[n_lat, n_az], c_hist[n_lat, n_az], n_unique[n_lat])` for one masked subset."""
    n_lat = len(lat_edges) - 1
    n_az = len(az_edges) - 1
    if not np.any(mask):
        return (
            np.zeros((n_lat, n_az), dtype=np.float32),
            np.zeros((n_lat, n_az), dtype=np.int32),
            np.zeros(n_lat, dtype=np.int32),
        )

    lat_s = lat_deg[mask]
    az_s = np.mod(az_deg[mask], 180.0)
    w_s = weights[mask]
    w_hist, _, _ = np.histogram2d(lat_s, az_s, bins=[lat_edges, az_edges], weights=w_s)
    c_hist, _, _ = np.histogram2d(lat_s, az_s, bins=[lat_edges, az_edges])

    # Deduplicated non-overlapping block count per latitude bin
    cx_s = cx[mask]
    cy_s = cy[mask]
    coh_s = coherence[mask]
    n_uniq = np.zeros(n_lat, dtype=np.int32)
    in_range = (lat_s >= lat_edges[0]) & (lat_s <= lat_edges[-1])
    if np.any(in_range):
        lat_idx = np.clip(np.searchsorted(lat_edges, lat_s, side="right") - 1, 0, n_lat - 1)
        for j in range(n_lat):
            sel = np.flatnonzero(in_range & (lat_idx == j))
            if sel.size > 0:
                u_idx = aom.deduplicate_spatial_blocks(cx_s[sel], cy_s[sel], coh_s[sel], block_size)
                n_uniq[j] = int(u_idx.size)

    return w_hist.astype(np.float32), c_hist.astype(np.int32), n_uniq


# ---------------------------------------------------------------------------
# Single-Frame Worker (ProcessPool-safe)
# ---------------------------------------------------------------------------
def _process_one_frame_worker(args: Tuple) -> Tuple[bool, str, Optional[Dict[str, Any]]]:
    (
        fits_path,
        file_id,
        filename,
        rel_path,
        hist_dir,
        patch_sizes,
        near_radii,
        near_mode,
        dist_metric,
        selected_structures,
        coherence_min,
        disk_margin_ratio,
        cm_lon_max,
        cm_r_max,
        clahe_clip,
        clahe_tile,
        primary_patch_size,
        primary_radius_idx,
        ar_method,
    ) = args

    try:
        frame = load_solar_fits(
            fits_path,
            flip_north_up=True,
            derotate_crota2=True,
            use_sunpy=False,
        )
        cx_use = float(frame.xc)
        cy_use = float(frame.yc)
        rsun_use = float(frame.rsun_px)
        b0_deg = float(frame.b0_deg or 0.0)
        l0_deg = float(frame.l0_deg or 0.0)
        s0_km_per_px = float(frame.s0_km_per_px or 0.0)
        crota2_deg = frame.meta.get("crota2_deg")
        solar_p_deg = frame.meta.get("solar_p_deg")
        applied_rot = float(frame.meta.get("applied_rotation_deg", 0.0) or 0.0)
        site_str = str(frame.meta.get("site", "") or "")
        obs_dt_str = scdp._parse_obs_datetime(str(frame.meta.get("time_obs", "") or ""), filename)

        r_idx_prim = max(0, min(int(primary_radius_idx), len(near_radii) - 1))
        prim_r_val = float(near_radii[r_idx_prim])

        # 1. Unified Large-Scale Detection (Filaments + Sunspots + AR Plage + Flare flag + Distances)
        ls_params = LargeScaleParams(
            limb_cutoff_r=float(disk_margin_ratio),
            include_plage=True,
            ar_method=str(ar_method),
            dist_metric=str(dist_metric),
            default_near_radius_r=prim_r_val if near_mode == "r_sun" else 0.05,
            kdtree_workers=1,
        )
        det = detect_large_scale_regions(
            frame.raw_data,
            params=ls_params,
            geometry=(cx_use, cy_use, rsun_use),
            b0_deg=b0_deg,
        )

        # 2. CLAHE + GaussianBlur on limb-darkening-flattened `flat_data`
        _, blurred_u8 = compute_flattened_clahe_blur(
            frame.flat_data,
            det.usable_mask,
            clip_limit=float(clahe_clip),
            tile_grid_size=int(clahe_tile),
        )

        # 3. Vectorized Multi-Scale Structure Tensor + Exact B0 Col-10 Surface Azimuths
        tensors = aom.compute_patch_tensor_multiscale(
            blurred_u8=blurred_u8,
            cx=cx_use,
            cy=cy_use,
            rsun_px=rsun_use,
            b0_deg=b0_deg,
            l0_deg=l0_deg,
            patch_sizes=patch_sizes,
            disk_margin_ratio=float(disk_margin_ratio),
        )

        lat_edges = loh.DEFAULT_LAT_EDGES
        az_edges = loh.DEFAULT_AZ_EDGES
        n_lat = len(lat_edges) - 1
        n_az = len(az_edges) - 1

        # Build canonical category list stored in every .npz
        cat_names: List[str] = ["all", "fil_core", "spot_core", "ar_core"]
        for r_i in range(len(near_radii)):
            cat_names.extend([
                f"fil_r{r_i}",
                f"spot_r{r_i}",
                f"ar_r{r_i}",
                f"large_sel_r{r_i}",
                f"small_r{r_i}",
            ])
        # Probe shell keys on a tiny dummy call or first valid scale
        shell_keys_ref: List[str] = []
        for ps in patch_sizes:
            td = tensors[ps]
            if td["cx"].size > 0:
                sh_probe = classify_concentric_shells(
                    td["cx"][:1], td["cy"][:1], det,
                    shell_edges_r=near_radii, near_mode=near_mode,
                    selected_structures=selected_structures,
                )
                shell_keys_ref = list(sh_probe.keys())
                break
        if not shell_keys_ref:
            shell_keys_ref = ["core", "far_small_scale"]
        for sk in shell_keys_ref:
            cat_names.append(f"shell::{sk}")

        n_cats = len(cat_names)
        npz_payload: Dict[str, Any] = {
            "file_id": np.asarray(str(file_id)),
            "filename": np.asarray(str(filename)),
            "obs_datetime": np.asarray(str(obs_dt_str)),
            "b0_deg": np.float32(b0_deg),
            "l0_deg": np.float32(l0_deg),
            "crota2_deg": np.float32(float(crota2_deg) if crota2_deg is not None else np.nan),
            "solar_p_deg": np.float32(float(solar_p_deg) if solar_p_deg is not None else np.nan),
            "applied_rotation_deg": np.float32(applied_rot),
            "is_flare_frame": np.int8(1 if det.is_flare_frame else 0),
            "flare_pixel_frac": np.float32(det.flare_pixel_frac),
            "lat_edges": lat_edges.astype(np.float32),
            "az_edges": az_edges.astype(np.float32),
            "patch_sizes": np.asarray(patch_sizes, dtype=np.int32),
            "near_radii": np.asarray(near_radii, dtype=np.float32),
            "near_mode": np.asarray(str(near_mode)),
            "dist_metric": np.asarray(str(dist_metric)),
            "ar_method": np.asarray(str(ar_method)),
            "coherence_min": np.float32(coherence_min),
            "cat_names": np.asarray(cat_names),
            "shell_keys": np.asarray(shell_keys_ref),
        }

        summary_metrics: Dict[str, float] = {}
        prim_ps = primary_patch_size if primary_patch_size in tensors else patch_sizes[0]

        for ps in patch_sizes:
            td = tensors[ps]
            c_x = td["cx"]
            c_y = td["cy"]
            coh = td["coherence"]
            lat = td["solar_lat"]
            lon = td["solar_lon"]
            az = td["surface_azimuth_deg"]
            af = td["area_factor"]

            base_finite = np.isfinite(lat) & np.isfinite(lon) & np.isfinite(az) & np.isfinite(coh) & np.isfinite(af)
            r_norm = np.hypot(c_x - cx_use, c_y - cy_use) / max(rsun_use, 1e-6)
            scope_masks = {
                "full": base_finite & (r_norm <= float(disk_margin_ratio)),
                "cm": base_finite & (np.abs(lon) <= float(cm_lon_max)) & (r_norm <= float(cm_r_max)),
            }

            # Precompute zone masks for each radius and concentric shells once per patch scale
            zones_by_r = [
                classify_patches_by_zone(
                    c_x, c_y, det,
                    near_radius=float(rv),
                    near_mode=str(near_mode),
                    selected_structures=selected_structures,
                )
                for rv in near_radii
            ]
            shells_map = classify_concentric_shells(
                c_x, c_y, det,
                shell_edges_r=near_radii,
                near_mode=str(near_mode),
                selected_structures=selected_structures,
            )

            # Build dict mapping cat_name -> boolean mask
            cat_masks: Dict[str, np.ndarray] = {
                "all": zones_by_r[0]["all_usable"],
                "fil_core": zones_by_r[0]["filament_core"],
                "spot_core": zones_by_r[0]["sunspot_core"],
                "ar_core": zones_by_r[0]["active_region_core"],
            }
            for r_i, zm in enumerate(zones_by_r):
                cat_masks[f"fil_r{r_i}"] = zm["filament"]
                cat_masks[f"spot_r{r_i}"] = zm["sunspot"]
                cat_masks[f"ar_r{r_i}"] = zm["active_region"]
                cat_masks[f"large_sel_r{r_i}"] = zm["large_selected"]
                cat_masks[f"small_r{r_i}"] = zm["small_scale"]
            for sk in shell_keys_ref:
                cat_masks[f"shell::{sk}"] = shells_map.get(sk, np.zeros_like(base_finite))

            for coh_mode in ("weighted_all", "threshold"):
                coh_valid, weights = aom.compute_patch_weights(
                    coh, area_factor=af, coherence_mode=coh_mode, coherence_min=float(coherence_min)
                )
                for scope_name, smask in scope_masks.items():
                    w_arr = np.zeros((n_cats, n_lat, n_az), dtype=np.float32)
                    c_arr = np.zeros((n_cats, n_lat, n_az), dtype=np.int32)
                    u_arr = np.zeros((n_cats, n_lat), dtype=np.int32)
                    elig = smask & coh_valid & (weights > 0.0)
                    for ci, cname in enumerate(cat_names):
                        m = elig & cat_masks[cname]
                        wh, ch, uh = _bin_subset_hist_and_unique(
                            lat, az, weights, c_x, c_y, coh, m, float(ps), lat_edges, az_edges
                        )
                        w_arr[ci] = wh
                        c_arr[ci] = ch
                        u_arr[ci] = uh
                    prefix = f"ps{int(ps)}_{scope_name}_{coh_mode}"
                    npz_payload[f"{prefix}_w"] = w_arr
                    npz_payload[f"{prefix}_c"] = c_arr
                    npz_payload[f"{prefix}_u"] = u_arr

                # Extract summary stats for primary scale + full scope + weighted_all
                if ps == prim_ps and coh_mode == "weighted_all":
                    elig_f = scope_masks["full"] & coh_valid & (weights > 0.0)
                    m_all = elig_f & cat_masks["all"]
                    m_lrg = elig_f & cat_masks[f"large_sel_r{r_idx_prim}"]
                    m_sml = elig_f & cat_masks[f"small_r{r_idx_prim}"]
                    n_all = int(np.count_nonzero(m_all))
                    n_lrg = int(np.count_nonzero(m_lrg))
                    n_sml = int(np.count_nonzero(m_sml))
                    s_all = aom.compute_axial_summary(az[m_all], weights[m_all], c_x[m_all], c_y[m_all], coh[m_all], float(ps))
                    s_lrg = aom.compute_axial_summary(az[m_lrg], weights[m_lrg], c_x[m_lrg], c_y[m_lrg], coh[m_lrg], float(ps))
                    s_sml = aom.compute_axial_summary(az[m_sml], weights[m_sml], c_x[m_sml], c_y[m_sml], coh[m_sml], float(ps))
                    summary_metrics = {
                        "large_near_patch_pct": (100.0 * n_lrg / n_all) if n_all > 0 else 0.0,
                        "small_scale_patch_pct": (100.0 * n_sml / n_all) if n_all > 0 else 0.0,
                        "all_mean_az_deg": s_all["axial_mean_deg"],
                        "all_median_az_deg": s_all["axial_median_deg"],
                        "all_R": s_all["resultant_R"],
                        "large_near_mean_az_deg": s_lrg["axial_mean_deg"],
                        "large_near_median_az_deg": s_lrg["axial_median_deg"],
                        "large_near_R": s_lrg["resultant_R"],
                        "small_mean_az_deg": s_sml["axial_mean_deg"],
                        "small_median_az_deg": s_sml["axial_median_deg"],
                        "small_R": s_sml["resultant_R"],
                        "axial_diff_large_vs_small_deg": float(
                            aom.axial_distance_deg(s_lrg["axial_mean_deg"], s_sml["axial_mean_deg"])
                        )
                        if (math.isfinite(s_lrg["axial_mean_deg"]) and math.isfinite(s_sml["axial_mean_deg"]))
                        else float("nan"),
                    }

        os.makedirs(hist_dir, exist_ok=True)
        npz_fname = _safe_npz_name(filename, file_id)
        npz_path = os.path.join(hist_dir, npz_fname)
        np.savez_compressed(npz_path, **npz_payload)

        usable_px = max(1, int(np.count_nonzero(det.usable_mask)))
        fil_pct = 100.0 * float(np.count_nonzero(det.fil_struct)) / usable_px
        spot_pct = 100.0 * float(np.count_nonzero(det.spot_struct)) / usable_px
        ar_pct = 100.0 * float(np.count_nonzero(det.ar_plage_struct)) / usable_px

        def _r4(v: Any) -> Any:
            if v is None:
                return ""
            fv = float(v)
            return round(fv, 4) if math.isfinite(fv) else ""

        frame_row = {
            "file_id": file_id,
            "filename": filename,
            "drive_rel_path": rel_path,
            "obs_datetime": obs_dt_str,
            "site": site_str,
            "b0_deg": _r4(b0_deg),
            "l0_deg": _r4(l0_deg),
            "crota2_deg": _r4(crota2_deg),
            "solar_p_deg": _r4(solar_p_deg),
            "applied_rotation_deg": _r4(applied_rot),
            "cx": round(cx_use, 2),
            "cy": round(cy_use, 2),
            "rsun_px": round(rsun_use, 2),
            "s0_km_per_px": _r4(s0_km_per_px),
            "patch_size": int(prim_ps),
            "stride": max(1, int(prim_ps) // 2),
            "include_plage": 1 if ("active_region" in selected_structures) else 0,
            "dist_metric": str(dist_metric),
            "near_mode": str(near_mode),
            "near_radius_r": prim_r_val,
            "is_flare_frame": 1 if det.is_flare_frame else 0,
            "flare_pixel_frac": round(float(det.flare_pixel_frac), 6),
            "fil_area_pct": round(fil_pct, 4),
            "spot_area_pct": round(spot_pct, 4),
            "ar_plage_area_pct": round(ar_pct, 4),
            "large_near_patch_pct": _r4(summary_metrics.get("large_near_patch_pct", 0.0)),
            "small_scale_patch_pct": _r4(summary_metrics.get("small_scale_patch_pct", 0.0)),
            "all_mean_az_deg": _r4(summary_metrics.get("all_mean_az_deg")),
            "all_median_az_deg": _r4(summary_metrics.get("all_median_az_deg")),
            "all_R": _r4(summary_metrics.get("all_R")),
            "large_near_mean_az_deg": _r4(summary_metrics.get("large_near_mean_az_deg")),
            "large_near_median_az_deg": _r4(summary_metrics.get("large_near_median_az_deg")),
            "large_near_R": _r4(summary_metrics.get("large_near_R")),
            "small_mean_az_deg": _r4(summary_metrics.get("small_mean_az_deg")),
            "small_median_az_deg": _r4(summary_metrics.get("small_median_az_deg")),
            "small_R": _r4(summary_metrics.get("small_R")),
            "axial_diff_large_vs_small_deg": _r4(summary_metrics.get("axial_diff_large_vs_small_deg")),
            "npz_filename": npz_fname,
        }
        flare_tag = " [FLARE]" if det.is_flare_frame else ""
        msg = (
            f"[OK] {filename}{flare_tag} | fil={fil_pct:.2f}% spot={spot_pct:.2f}% ar={ar_pct:.2f}% | "
            f"R_L={summary_metrics.get('large_near_R', float('nan')):.3f} "
            f"R_S={summary_metrics.get('small_R', float('nan')):.3f}"
        )
        return True, msg, frame_row
    except Exception as exc:
        return False, f"[ERR] {filename}: {type(exc).__name__}: {exc}", None


def _append_rows_csv(csv_path: str, fieldnames: Sequence[str], rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    scdp._ensure_csv_schema(csv_path, fieldnames)
    write_header = not os.path.isfile(csv_path) or os.path.getsize(csv_path) == 0
    with open(csv_path, "a", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        for r in rows:
            writer.writerow(r)


def _write_csv(csv_path: str, fieldnames: Sequence[str], rows: Sequence[Dict[str, Any]]) -> str:
    os.makedirs(os.path.dirname(os.path.abspath(csv_path)), exist_ok=True)
    with open(csv_path, "w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)
    return csv_path


# ---------------------------------------------------------------------------
# Aggregation, Master CSVs & All Charts (from compact .npz histogram store)
# ---------------------------------------------------------------------------
def aggregate_and_generate_outputs(
    local_output_dir: str,
    primary_patch_size: int = 32,
    coherence_mode: str = "weighted_all",
    near_radius_idx: int = 1,
    time_bin: str = "monthly",
    time_step_days: float = 30.0,
    exclude_flares: bool = False,
    make_gif: bool = False,
    cmap: str = loh.DEFAULT_HEATMAP_CMAP,
    stitch_dual: bool = False,
    log_fn: Optional[Callable[[str], None]] = None,
) -> Dict[str, str]:
    """Re-aggregate per-frame `.npz` histograms into master CSVs and all PNG/GIF figures."""
    log = log_fn or (lambda s: print(s, flush=True))
    hist_dir = os.path.join(local_output_dir, "frame_histograms")
    summary_csv = os.path.join(local_output_dir, "frame_orientation_summary.csv")
    wind_dir = os.path.join(local_output_dir, "wind_roses")
    heat_dir = os.path.join(local_output_dir, "heatmaps")
    ts_dir = os.path.join(local_output_dir, "timeseries")
    for d in (wind_dir, heat_dir, ts_dir):
        os.makedirs(d, exist_ok=True)

    npz_files = sorted(
        os.path.join(hist_dir, f) for f in os.listdir(hist_dir) if f.lower().endswith(".npz")
    )
    if not npz_files:
        raise FileNotFoundError(f"No .npz frame histograms found in {hist_dir}")

    # Inspect metadata from first npz
    with np.load(npz_files[0], allow_pickle=False) as z0:
        avail_ps = [int(x) for x in z0["patch_sizes"].tolist()]
        near_radii = [float(x) for x in z0["near_radii"].tolist()]
        near_mode = str(z0["near_mode"].item()) if "near_mode" in z0.files else "r_sun"
        shell_keys = [str(x) for x in z0["shell_keys"].tolist()] if "shell_keys" in z0.files else []
        lat_edges = z0["lat_edges"].astype(np.float64)
        az_edges = z0["az_edges"].astype(np.float64)

    prim_ps = primary_patch_size if primary_patch_size in avail_ps else avail_ps[0]
    r_idx = max(0, min(int(near_radius_idx), len(near_radii) - 1))
    r_lbl = _fmt_radius_label(near_radii[r_idx], near_mode)
    r_labels = [_fmt_radius_label(rv, near_mode) for rv in near_radii]

    log(f"[AGG] Loading {len(npz_files)} .npz frame histogram(s) | ps={prim_ps}px | mode={coherence_mode} | r={r_lbl} | time_bin={time_bin}")

    # 1. Re-bin Full Disk & Central-Meridian Control for primary patch size
    rebin_full = loh.load_and_rebin_frame_histograms(
        hist_dir=hist_dir,
        summary_csv=summary_csv,
        time_bin=time_bin,
        custom_step_days=time_step_days,
        patch_size=prim_ps,
        scope="full",
        coherence_mode=coherence_mode,
        near_radius_idx=r_idx,
        exclude_flares=exclude_flares,
    )
    rebin_cm = loh.load_and_rebin_frame_histograms(
        hist_dir=hist_dir,
        summary_csv=summary_csv,
        time_bin=time_bin,
        custom_step_days=time_step_days,
        patch_size=prim_ps,
        scope="cm",
        coherence_mode=coherence_mode,
        near_radius_idx=r_idx,
        exclude_flares=exclude_flares,
    )

    pooled_full = rebin_full["pooled"]
    pooled_cm = rebin_cm["pooled"]
    epochs_full = rebin_full["epochs"]
    epochs_cm = rebin_cm["epochs"]
    n_frames_used = rebin_full["n_frames_total"]

    # 2. Multi-scale pooled grids (all available patch sizes)
    grids_small_by_scale: Dict[int, Dict[str, Any]] = {}
    grids_large_by_scale: Dict[int, Dict[str, Any]] = {}
    for ps in avail_ps:
        rb_ps = loh.load_and_rebin_frame_histograms(
            hist_dir=hist_dir,
            summary_csv=summary_csv,
            time_bin="yearly",
            patch_size=ps,
            scope="full",
            coherence_mode=coherence_mode,
            near_radius_idx=r_idx,
            exclude_flares=exclude_flares,
        )
        grids_small_by_scale[ps] = rb_ps["pooled"]["small_scale"]
        grids_large_by_scale[ps] = rb_ps["pooled"]["large_selected"]

    # 3. Multi-radius sweep grids + concentric shell sensitivity rows
    grids_large_by_r: List[Dict[str, Any]] = []
    grids_small_by_r: List[Dict[str, Any]] = []
    for ri in range(len(near_radii)):
        rb_r = loh.load_and_rebin_frame_histograms(
            hist_dir=hist_dir,
            summary_csv=summary_csv,
            time_bin="yearly",
            patch_size=prim_ps,
            scope="full",
            coherence_mode=coherence_mode,
            near_radius_idx=ri,
            exclude_flares=exclude_flares,
        )
        grids_large_by_r.append(rb_r["pooled"]["large_selected"])
        grids_small_by_r.append(rb_r["pooled"]["small_scale"])

    # Aggregate concentric shell histograms directly from npz files
    n_lat = len(lat_edges) - 1
    n_az = len(az_edges) - 1
    shell_w: Dict[str, np.ndarray] = {sk: np.zeros((n_lat, n_az), dtype=np.float64) for sk in shell_keys}
    shell_c: Dict[str, np.ndarray] = {sk: np.zeros((n_lat, n_az), dtype=np.float64) for sk in shell_keys}
    shell_u: Dict[str, np.ndarray] = {sk: np.zeros(n_lat, dtype=np.int64) for sk in shell_keys}
    key_prefix = f"ps{int(prim_ps)}_full_{coherence_mode}"
    for path in npz_files:
        with np.load(path, allow_pickle=False) as z:
            if f"{key_prefix}_w" not in z.files:
                continue
            if exclude_flares and "is_flare_frame" in z.files and int(z["is_flare_frame"]) == 1:
                continue
            cnames = [str(x) for x in z["cat_names"].tolist()]
            cidx = {name: i for i, name in enumerate(cnames)}
            w_all = z[f"{key_prefix}_w"]
            c_all = z[f"{key_prefix}_c"]
            u_all = z[f"{key_prefix}_u"]
            for sk in shell_keys:
                idx = cidx.get(f"shell::{sk}")
                if idx is not None:
                    shell_w[sk] += w_all[idx]
                    shell_c[sk] += c_all[idx]
                    shell_u[sk] += u_all[idx]

    shell_rows: List[Dict[str, Any]] = []
    far_w = np.sum(shell_w["far_small_scale"], axis=0) if "far_small_scale" in shell_w else np.zeros(n_az)
    far_u = int(np.sum(shell_u["far_small_scale"])) if "far_small_scale" in shell_u else 0
    far_st = loh.compute_axial_summary_from_hist(far_w, az_edges, n_unique_blocks=far_u)

    for s_i, sk in enumerate(shell_keys):
        sw = np.sum(shell_w[sk], axis=0)
        sc = int(np.sum(shell_c[sk]))
        su = int(np.sum(shell_u[sk]))
        st = loh.compute_axial_summary_from_hist(sw, az_edges, n_patches=sc, n_unique_blocks=su)
        cmp = loh.compare_histograms_axial(sw, float(su), far_w, float(far_u), az_edges)
        shell_rows.append(
            {
                "epoch": "ALL",
                "dist_mode": near_mode,
                "radius_value": s_i,
                "radius_label": sk,
                "shell_label": sk,
                "shell_or_cum": "shell",
                "n_patches_large_near": sc,
                "n_patches_small": int(np.sum(shell_c.get("far_small_scale", 0))),
                "R_large_near": round(st["resultant_R"], 5) if math.isfinite(st["resultant_R"]) else "",
                "R_small": round(far_st["resultant_R"], 5) if math.isfinite(far_st["resultant_R"]) else "",
                "mean_az_large_near_deg": round(st["axial_mean_deg"], 3) if math.isfinite(st["axial_mean_deg"]) else "",
                "mean_az_small_deg": round(far_st["axial_mean_deg"], 3) if math.isfinite(far_st["axial_mean_deg"]) else "",
                "axial_sep_deg": round(cmp["axial_sep_deg"], 3) if math.isfinite(cmp["axial_sep_deg"]) else "",
                "js_divergence": round(cmp["js_divergence"], 6) if math.isfinite(cmp["js_divergence"]) else "",
                "watson_u2_stat": round(cmp["watson_u2"], 5) if math.isfinite(cmp["watson_u2"]) else "",
                "p_value": round(cmp["watson_p"], 6) if math.isfinite(cmp["watson_p"]) else "",
            }
        )

    cum_rows: List[Dict[str, Any]] = []
    for ri, rv in enumerate(near_radii):
        gl = grids_large_by_r[ri]
        gs_d = grids_small_by_r[ri]
        wl = np.sum(gl["w_hist_lat_az"], axis=0)
        ws = np.sum(gs_d["w_hist_lat_az"], axis=0)
        ul = int(np.sum(gl["n_unique_blocks"]))
        us = int(np.sum(gs_d["n_unique_blocks"]))
        stl = gl["overall_stats"]
        sts = gs_d["overall_stats"]
        cmp = loh.compare_histograms_axial(wl, float(ul), ws, float(us), az_edges)
        cum_rows.append(
            {
                "epoch": "ALL",
                "dist_mode": near_mode,
                "radius_value": rv,
                "radius_label": r_labels[ri],
                "shell_or_cum": "cumulative",
                "n_patches_large_near": int(np.sum(gl["n_patches"])),
                "n_patches_small": int(np.sum(gs_d["n_patches"])),
                "R_large_near": round(stl["resultant_R"], 5) if math.isfinite(stl["resultant_R"]) else "",
                "R_small": round(sts["resultant_R"], 5) if math.isfinite(sts["resultant_R"]) else "",
                "mean_az_large_near_deg": round(stl["axial_mean_deg"], 3) if math.isfinite(stl["axial_mean_deg"]) else "",
                "mean_az_small_deg": round(sts["axial_mean_deg"], 3) if math.isfinite(sts["axial_mean_deg"]) else "",
                "axial_sep_deg": round(cmp["axial_sep_deg"], 3) if math.isfinite(cmp["axial_sep_deg"]) else "",
                "js_divergence": round(cmp["js_divergence"], 6) if math.isfinite(cmp["js_divergence"]) else "",
                "watson_u2_stat": round(cmp["watson_u2"], 5) if math.isfinite(cmp["watson_u2"]) else "",
                "p_value": round(cmp["watson_p"], 6) if math.isfinite(cmp["watson_p"]) else "",
            }
        )

    # 4. Write Master CSVs
    outputs: Dict[str, str] = {}
    if os.path.isfile(summary_csv):
        outputs["frame_orientation_summary.csv"] = summary_csv

    band_rows: List[Dict[str, Any]] = []
    grid_rows: List[Dict[str, Any]] = []

    def _collect_band_and_grid_rows(epoch_lbl: str, scope_lbl: str, zone_map: Dict[str, Dict[str, Any]], include_2d: bool) -> None:
        for zname, g in zone_map.items():
            for b in g["band_stats"]:
                band_rows.append(
                    {
                        "epoch": epoch_lbl,
                        "scope": scope_lbl,
                        "patch_size": prim_ps,
                        "coherence_mode": coherence_mode,
                        "zone": zname,
                        "near_radius_label": r_lbl,
                        "lat_min_deg": b["lat_min_deg"],
                        "lat_max_deg": b["lat_max_deg"],
                        "n_patches": int(b["n_patches"]),
                        "n_unique_blocks": int(b["n_unique_blocks"]),
                        "weight_sum": round(float(b["weight_sum"]), 4),
                        "axial_mean_deg": round(b["axial_mean_deg"], 3) if math.isfinite(b["axial_mean_deg"]) else "",
                        "axial_median_deg": round(b["axial_median_deg"], 3) if math.isfinite(b["axial_median_deg"]) else "",
                        "mean_median_diff_deg": round(b["mean_median_diff_deg"], 3) if math.isfinite(b["mean_median_diff_deg"]) else "",
                        "equator_tilt_deg": round(b["equator_tilt_deg"], 3) if math.isfinite(b["equator_tilt_deg"]) else "",
                        "resultant_R": round(b["resultant_R"], 5) if math.isfinite(b["resultant_R"]) else "",
                        "circular_std_deg": round(b["circular_std_deg"], 3) if math.isfinite(b["circular_std_deg"]) else "",
                        "rayleigh_p": f"{b['rayleigh_p']:.4e}" if math.isfinite(b["rayleigh_p"]) else "",
                        "mode1_deg": round(b["mode1_deg"], 2) if math.isfinite(b["mode1_deg"]) else "",
                        "mode1_frac": round(b["mode1_frac"], 4),
                        "mode2_deg": round(b["mode2_deg"], 2) if math.isfinite(b["mode2_deg"]) else "",
                        "mode2_frac": round(b["mode2_frac"], 4),
                    }
                )
            if include_2d:
                for j in range(len(lat_edges) - 1):
                    for i in range(len(az_edges) - 1):
                        pct_v = g["pct_grid"][i, j]
                        sm_v = g["smoothed_pct"][i, j]
                        grid_rows.append(
                            {
                                "epoch": epoch_lbl,
                                "scope": scope_lbl,
                                "patch_size": prim_ps,
                                "zone": zname,
                                "near_radius_label": r_lbl,
                                "lat_min_deg": float(lat_edges[j]),
                                "lat_max_deg": float(lat_edges[j + 1]),
                                "az_min_deg": float(az_edges[i]),
                                "az_max_deg": float(az_edges[i + 1]),
                                "raw_count": int(g["raw_counts"][i, j]),
                                "weighted_sum": round(float(g["weighted_counts"][i, j]), 4),
                                "pct_within_lat_band": round(float(pct_v), 4) if math.isfinite(pct_v) else "",
                                "smoothed_pct": round(float(sm_v), 4) if math.isfinite(sm_v) else "",
                            }
                        )

    _collect_band_and_grid_rows("ALL", "full_disk", pooled_full, include_2d=True)
    _collect_band_and_grid_rows("ALL", "central_meridian", pooled_cm, include_2d=True)
    for ep in epochs_full:
        _collect_band_and_grid_rows(
            ep["label"],
            "full_disk",
            {"large_selected": ep["grid_large"], "small_scale": ep["grid_small"]},
            include_2d=False,
        )

    band_csv = os.path.join(local_output_dir, "lat_orientation_band_stats.csv")
    grid_csv = os.path.join(local_output_dir, "lat_orientation_2d_grid.csv")
    sens_csv = os.path.join(local_output_dir, "near_radius_sensitivity.csv")

    _write_csv(band_csv, BAND_STATS_FIELDNAMES, band_rows)
    _write_csv(grid_csv, GRID_2D_FIELDNAMES, grid_rows)
    _write_csv(
        sens_csv,
        RADIUS_SENS_FIELDNAMES,
        [{k: r.get(k, "") for k in RADIUS_SENS_FIELDNAMES} for r in (shell_rows + cum_rows)],
    )
    outputs["lat_orientation_band_stats.csv"] = band_csv
    outputs["lat_orientation_2d_grid.csv"] = grid_csv
    outputs["near_radius_sensitivity.csv"] = sens_csv

    # 5. Generate All Charts
    tag = f"(N={n_frames_used} frames | {prim_ps}px | r={r_lbl} | {coherence_mode})"
    log(f"[PLOTS] Generating Wind Roses, 2D Heatmaps, Hypothesis B Control & Time-Evolution charts...")

    # Wind Roses
    p_wr1 = os.path.join(wind_dir, "01_wind_rose_4structure_overview.png")
    loh.plot_wind_rose_4panel_structures(
        pooled_full, output_path=p_wr1, by_latitude=False,
        title=f"4-Structure Orientation Wind Roses {tag}",
    )
    outputs["wind_roses/01_wind_rose_4structure_overview.png"] = p_wr1

    p_wr2 = os.path.join(wind_dir, "02_wind_rose_4structure_by_lat.png")
    loh.plot_wind_rose_4panel_structures(
        pooled_full, output_path=p_wr2, by_latitude=True,
        title=f"4-Structure Orientation Wind Roses by Latitude {tag}",
    )
    outputs["wind_roses/02_wind_rose_4structure_by_lat.png"] = p_wr2

    p_wr3 = os.path.join(wind_dir, "03_wind_rose_subset_comparison.png")
    loh.plot_wind_rose_subset_comparison(
        pooled_full["all"], pooled_full["large_selected"], pooled_full["small_scale"],
        output_path=p_wr3,
        title=f"Wind Rose Comparison: All vs Large+Near vs Small-Scale {tag}",
    )
    outputs["wind_roses/03_wind_rose_subset_comparison.png"] = p_wr3

    p_wr4 = os.path.join(wind_dir, "04_wind_rose_radius_sweep.png")
    loh.plot_wind_rose_radius_sweep(
        grids_large_by_r, grids_small_by_r, r_labels,
        output_path=p_wr4,
        title=f"Multi-Radius Sweep Strip — Red Mean & Blue Median Shift ({prim_ps}px | N={n_frames_used})",
    )
    outputs["wind_roses/04_wind_rose_radius_sweep.png"] = p_wr4

    # 2D Heatmaps (default Yellow-to-Blue YlGnBu_r, strict 0-180 deg or dual 0-360 deg when stitch_dual=True)
    range_tag = "Dual 0–360°" if stitch_dual else "0–180°"
    p_hm1 = os.path.join(heat_dir, "01_heatmap_4panel_main_azimuth.png")
    loh.plot_4panel_main_comparison(
        pooled_full["all"], pooled_full["large_selected"], pooled_full["small_scale"],
        view_mode="azimuth", periodic_pad=False, stitch_dual=stitch_dual, cmap=cmap,
        output_path=p_hm1,
        title=f"2D Latitude × Surface Azimuth ({range_tag}) {tag}",
    )
    outputs["heatmaps/01_heatmap_4panel_main_azimuth.png"] = p_hm1

    p_hm2 = os.path.join(heat_dir, "02_heatmap_4panel_main_equatorial_tilt.png")
    loh.plot_4panel_main_comparison(
        pooled_full["all"], pooled_full["large_selected"], pooled_full["small_scale"],
        view_mode="equatorial_tilt", stitch_dual=stitch_dual, cmap=cmap,
        output_path=p_hm2,
        title=f"2D Latitude × Equatorial Tilt (α = θ − 90°) {tag}",
    )
    outputs["heatmaps/02_heatmap_4panel_main_equatorial_tilt.png"] = p_hm2

    p_hm3 = os.path.join(heat_dir, "03_heatmap_4structure_breakdown.png")
    loh.plot_4structure_2d_heatmaps(
        pooled_full, view_mode="azimuth", stitch_dual=stitch_dual, cmap=cmap,
        output_path=p_hm3,
        title=f"4-Structure Breakdown 2D Heatmaps ({range_tag}) {tag}",
    )
    outputs["heatmaps/03_heatmap_4structure_breakdown.png"] = p_hm3

    p_hm4 = os.path.join(heat_dir, "04_heatmap_central_meridian_control_hypB.png")
    loh.plot_central_meridian_control(
        pooled_full["small_scale"], pooled_cm["small_scale"], pooled_cm["large_selected"],
        view_mode="azimuth", stitch_dual=stitch_dual, cmap=cmap,
        output_path=p_hm4,
        title=f"Central-Meridian Limb-Free Control (Hypothesis B Test, {range_tag}) {tag}",
    )
    outputs["heatmaps/04_heatmap_central_meridian_control_hypB.png"] = p_hm4

    p_hm5 = os.path.join(heat_dir, "05_heatmap_multiscale_4panel.png")
    loh.plot_multiscale_4panel(
        grids_small_by_scale, grids_large_by_scale, patch_sizes=avail_ps,
        view_mode="azimuth", stitch_dual=stitch_dual, cmap=cmap,
        output_path=p_hm5,
        title=f"Multi-Scale Comparison ({'/'.join(f'{p}px' for p in avail_ps)}) | r={r_lbl} | N={n_frames_used}",
    )
    outputs["heatmaps/05_heatmap_multiscale_4panel.png"] = p_hm5

    p_hm6 = os.path.join(heat_dir, "06_radius_sensitivity_diagnostics.png")
    loh.plot_radius_sensitivity_diagnostics(
        shell_rows, cum_rows, output_path=p_hm6,
        title=f"Near-Radius Sensitivity Diagnostics ({near_mode}) | {prim_ps}px | N={n_frames_used}",
    )
    outputs["heatmaps/06_radius_sensitivity_diagnostics.png"] = p_hm6

    # Time-Evolution Charts
    if epochs_full:
        epoch_span = f"{epochs_full[0]['label']}..{epochs_full[-1]['label']}"
        log(f"[EPOCHS] {len(epochs_full)} epoch(s) spanning {epoch_span} (time_bin={time_bin}, cmap={cmap}, stitch_dual={stitch_dual})")
        p_ts1 = os.path.join(ts_dir, "01_epoch_stratified_heatmaps.png")
        loh.plot_epoch_stratified_heatmaps(
            epochs_full, view_mode="azimuth", stitch_dual=stitch_dual, cmap=cmap,
            output_path=p_ts1,
            title=f"Epoch-Stratified 2D Heatmaps ({time_bin}, {range_tag}) {tag}",
        )
        outputs["timeseries/01_epoch_stratified_heatmaps.png"] = p_ts1

        p_ts2 = os.path.join(ts_dir, "02_orientation_butterfly_diagram.png")
        loh.plot_orientation_butterfly_diagram(
            epochs_full, output_path=p_ts2,
            title=f"Orientation Butterfly Diagram ({time_bin}) {tag}",
        )
        outputs["timeseries/02_orientation_butterfly_diagram.png"] = p_ts2

        p_ts3 = os.path.join(ts_dir, "03_time_series_R_and_significance.png")
        loh.plot_time_series_r_and_significance(
            epochs_full, epochs_cm=epochs_cm, output_path=p_ts3,
            title=f"Solar-Cycle Concentration R(t) & Rayleigh Significance ({time_bin}) {tag}",
        )
        outputs["timeseries/03_time_series_R_and_significance.png"] = p_ts3

        if make_gif:
            p_gif = os.path.join(ts_dir, "04_orientation_evolution.gif")
            loh.make_time_evolution_gif(
                epochs_full, output_path=p_gif, view_mode="azimuth",
                stitch_dual=stitch_dual, cmap=cmap,
            )
            outputs["timeseries/04_orientation_evolution.gif"] = p_gif

    log(f"[PLOTS] Generated {len(outputs)} output file(s) in {local_output_dir}")
    return outputs


def _upload_outputs_to_drive(
    outputs: Dict[str, str],
    output_folder: str,
    sync: Any = None,
    prefix: str = "run",
    log_fn: Optional[Callable[[str], None]] = None,
) -> int:
    log = log_fn or (lambda s: print(s, flush=True))
    if not output_folder or not outputs:
        return 0
    if sync is None:
        from retriever.gdrive_sync import RetrieverDriveSync
        sync = RetrieverDriveSync()
        sync.connect()
    out_folder_id = sync.resolve_target_folder(output_folder)
    assert sync._uploader is not None
    run_sub = dt.datetime.now().strftime(f"{prefix}_%Y%m%d_%H%M%S")
    run_folder_id = sync._uploader.get_or_create_folder(run_sub, parent_id=out_folder_id)
    log(f"[UPLOAD] Uploading {len(outputs)} file(s) to Drive: {output_folder}/{run_sub}")
    sub_cache: Dict[str, str] = {}
    uploaded = 0
    for rel_name, path in outputs.items():
        if not os.path.isfile(path):
            continue
        try:
            if "/" in rel_name:
                sub_rel = rel_name.rsplit("/", 1)[0]
                if sub_rel not in sub_cache:
                    parent_fid = run_folder_id
                    acc = ""
                    for part in sub_rel.split("/"):
                        if not part:
                            continue
                        acc = f"{acc}/{part}" if acc else part
                        if acc not in sub_cache:
                            sub_cache[acc] = sync._uploader.get_or_create_folder(part, parent_id=parent_fid)
                        parent_fid = sub_cache[acc]
                target_fid = sub_cache[sub_rel]
            else:
                target_fid = run_folder_id
            sync._uploader.upload_single_file(path, target_folder_id=target_fid, overwrite=True)
            uploaded += 1
            log(f"  [UPLOADED] {rel_name}")
        except Exception as exc:
            log(f"  [UPLOAD ERR] {rel_name}: {exc}")
    return uploaded


# ---------------------------------------------------------------------------
# Main Pipeline Runner
# ---------------------------------------------------------------------------
def run_lat_orientation_pipeline(
    source_folder: str = "",
    cadence_preset: str = "weekly",
    fetch_gong: bool = False,
    start_time: str = "2024-01-01 12:00:00",
    end_time: str = "2024-12-31 12:00:00",
    gong_cadence: str = "monthly",
    step_days: int = 7,
    candidates: int = 2,
    fallback_days: int = 2,
    local_dir: str = "",
    local_output_dir: str = DEFAULT_LOCAL_OUTPUT_DIR,
    patch_sizes: Sequence[int] | str = (16, 22, 32, 45),
    near_radii: Sequence[float] | str = (0.02, 0.05, 0.08, 0.12),
    near_mode: str = "r_sun",
    dist_metric: str = "geodesic",
    ar_method: str = "hysteresis",
    structures: Sequence[str] | str = ("filament", "sunspot", "active_region"),
    coherence_mode: str = "weighted_all",
    coherence_min: float = 0.025,
    exclude_flares: bool = False,
    disk_margin_ratio: float = 0.92,
    cm_lon_max: float = 30.0,
    cm_r_max: float = 0.80,
    clahe_clip: float = 3.0,
    clahe_tile: int = 8,
    time_bin: str = "monthly",
    time_step_days: float = 30.0,
    cmap: str = loh.DEFAULT_HEATMAP_CMAP,
    stitch_dual: bool = False,
    make_gif: bool = False,
    workers: int = 2,
    batch_size: int = 8,
    limit: int = 0,
    resume: bool = True,
    upload_to_drive: bool = False,
    output_folder: str = DEFAULT_OUTPUT_FOLDER,
    charts_only: bool = False,
    stop_event: Optional[threading.Event] = None,
    log_fn: Optional[Callable[[str], None]] = None,
    progress_fn: Optional[Callable[[int, int, int, int], None]] = None,
) -> Dict[str, Any]:
    """End-to-end batch Latitude x Orientation Heatmap & Wind Rose pipeline."""
    log = log_fn or (lambda s: print(s, flush=True))
    t0 = time.time()
    os.makedirs(local_output_dir, exist_ok=True)
    hist_dir = os.path.join(local_output_dir, "frame_histograms")
    os.makedirs(hist_dir, exist_ok=True)
    summary_csv = os.path.join(local_output_dir, "frame_orientation_summary.csv")

    ps_tuple = parse_int_list(patch_sizes)
    nr_tuple = parse_float_list(near_radii)
    struct_tuple = parse_structures(structures)
    prim_ps = 32 if 32 in ps_tuple else ps_tuple[0]
    prim_r_idx = min(1, len(nr_tuple) - 1) if len(nr_tuple) > 1 else 0

    if charts_only:
        outputs = aggregate_and_generate_outputs(
            local_output_dir=local_output_dir,
            primary_patch_size=prim_ps,
            coherence_mode=coherence_mode,
            near_radius_idx=prim_r_idx,
            time_bin=time_bin,
            time_step_days=time_step_days,
            exclude_flares=exclude_flares,
            make_gif=make_gif,
            cmap=cmap,
            stitch_dual=stitch_dual,
            log_fn=log,
        )
        uploaded = (
            _upload_outputs_to_drive(outputs, output_folder, prefix="charts", log_fn=log)
            if upload_to_drive and output_folder
            else 0
        )
        return {
            "ok": 0,
            "skipped": 0,
            "errors": 0,
            "uploaded": uploaded,
            "outputs": outputs,
            "elapsed_sec": time.time() - t0,
        }

    # Resolve source folder via cadence preset (defaults to weekly 2014-2025 archive on Drive)
    effective_source_folder = source_folder.strip()
    if not effective_source_folder and cadence_preset:
        effective_source_folder = CADENCE_PRESET_FOLDERS.get(cadence_preset.strip().lower(), "")
    if not effective_source_folder and not local_dir and not fetch_gong:
        effective_source_folder = DEFAULT_SOURCE_FOLDER

    sync = None
    src_files: List[scdp.SourceFile] = []
    temp_fetch_dir: Optional[str] = None

    if local_dir:
        if os.path.isfile(local_dir):
            ap = os.path.abspath(local_dir)
            src_files = [
                scdp.SourceFile(
                    file_id=f"local::{os.path.basename(ap)}",
                    filename=os.path.basename(ap),
                    rel_path=os.path.basename(ap),
                    size_bytes=os.path.getsize(ap),
                    local_path=ap,
                )
            ]
        else:
            log(f"[SOURCE] Scanning local FITS directory: {local_dir}")
            src_files = scdp._list_local_fits_recursive(local_dir)
    elif fetch_gong:
        from retriever.retriever import SolarFitsRetriever

        temp_fetch_dir = os.path.join(_PROJECT_ROOT, "data", "fits_cache")
        os.makedirs(temp_fetch_dir, exist_ok=True)
        log(f"[GONG] Fetching {gong_cadence} GONG H-alpha FITS ({start_time} .. {end_time})")
        ret = SolarFitsRetriever(
            start_time=start_time,
            end_time=end_time,
            download_dir=temp_fetch_dir,
        )
        if gong_cadence.strip().lower() == "weekly":
            pairs = ret.fetch_weekly(
                step_days=int(step_days),
                candidates_per_week=int(candidates),
                fallback_days=int(fallback_days),
                keep_frames_in_memory=False,
            )
        else:
            pairs = ret.fetch_monthly(
                candidates_per_month=int(candidates),
                fallback_days=int(fallback_days),
                keep_frames_in_memory=False,
            )
        for _, rep in pairs:
            fpath = os.path.join(temp_fetch_dir, rep.filename)
            if os.path.isfile(fpath):
                src_files.append(
                    scdp.SourceFile(
                        file_id=f"gong::{rep.filename}",
                        filename=rep.filename,
                        rel_path=rep.filename,
                        size_bytes=os.path.getsize(fpath),
                        local_path=fpath,
                    )
                )
    else:
        from retriever.gdrive_sync import RetrieverDriveSync

        if not effective_source_folder:
            raise ValueError(
                "Specify one input source: --source-folder (or --cadence-preset weekly|monthly), "
                "--fetch-gong, or --local-dir."
            )
        sync = RetrieverDriveSync()
        log(f"[DRIVE] Connecting to Google Drive folder: {effective_source_folder}")
        sync.connect()
        assert sync._uploader is not None
        src_folder_id = sync.resolve_target_folder(effective_source_folder)
        src_files = scdp._list_drive_fits_recursive(sync._uploader.service, src_folder_id, log_fn=log)

    if limit and limit > 0:
        src_files = src_files[: int(limit)]

    total_files = len(src_files)
    log(
        f"[FOUND] {total_files} FITS file(s) | scales={ps_tuple} | radii={nr_tuple} ({near_mode}, {dist_metric}) | "
        f"ar_method={ar_method} | structures={struct_tuple}"
    )

    processed_ids: Set[str] = set()
    if resume:
        scdp._ensure_csv_schema(summary_csv, FRAME_SUMMARY_FIELDNAMES)
        processed_ids = scdp._load_processed_ids(summary_csv)
        if processed_ids:
            log(f"[RESUME] Skipping {len(processed_ids)} already-processed file(s) from checkpoint CSV.")

    pending = [sf for sf in src_files if sf.file_id not in processed_ids]
    skipped_count = total_files - len(pending)
    ok_count = 0
    err_count = 0
    done_count = skipped_count
    if progress_fn:
        progress_fn(done_count, total_files, ok_count, err_count)

    temp_root = tempfile.mkdtemp(prefix="lat_orient_fits_")
    try:
        for b_start in range(0, len(pending), max(1, int(batch_size))):
            if stop_event is not None and stop_event.is_set():
                log("[STOP] Cancellation requested by user.")
                break

            batch = pending[b_start : b_start + max(1, int(batch_size))]
            batch_temp_paths: List[str] = []
            jobs: List[Tuple] = []

            for sf in batch:
                if stop_event is not None and stop_event.is_set():
                    break
                if sf.local_path:
                    fpath = sf.local_path
                else:
                    dest = os.path.join(temp_root, f"{sf.file_id}_{sf.filename}")
                    try:
                        assert sync is not None and sync._uploader is not None
                        scdp._download_drive_file(sync._uploader.service, sf.file_id, dest)
                        batch_temp_paths.append(dest)
                        fpath = dest
                    except Exception as exc:
                        err_count += 1
                        done_count += 1
                        log(f"[DL ERR] {sf.filename}: {exc}")
                        if progress_fn:
                            progress_fn(done_count, total_files, ok_count, err_count)
                        continue

                jobs.append(
                    (
                        fpath,
                        sf.file_id,
                        sf.filename,
                        sf.rel_path,
                        hist_dir,
                        ps_tuple,
                        nr_tuple,
                        str(near_mode),
                        str(dist_metric),
                        struct_tuple,
                        float(coherence_min),
                        float(disk_margin_ratio),
                        float(cm_lon_max),
                        float(cm_r_max),
                        float(clahe_clip),
                        int(clahe_tile),
                        int(prim_ps),
                        int(prim_r_idx),
                        str(ar_method),
                    )
                )

            rows_batch: List[Dict[str, Any]] = []
            if workers and workers > 1 and len(jobs) > 1:
                with ProcessPoolExecutor(max_workers=int(workers)) as pool:
                    futs = [pool.submit(_process_one_frame_worker, j) for j in jobs]
                    for fut in as_completed(futs):
                        ok, msg, row = fut.result()
                        log(msg)
                        done_count += 1
                        if ok and row is not None:
                            ok_count += 1
                            rows_batch.append(row)
                        else:
                            err_count += 1
                        if progress_fn:
                            progress_fn(done_count, total_files, ok_count, err_count)
            else:
                for j in jobs:
                    if stop_event is not None and stop_event.is_set():
                        break
                    ok, msg, row = _process_one_frame_worker(j)
                    log(msg)
                    done_count += 1
                    if ok and row is not None:
                        ok_count += 1
                        rows_batch.append(row)
                    else:
                        err_count += 1
                    if progress_fn:
                        progress_fn(done_count, total_files, ok_count, err_count)

            _append_rows_csv(summary_csv, FRAME_SUMMARY_FIELDNAMES, rows_batch)

            for tp in batch_temp_paths:
                try:
                    os.remove(tp)
                except OSError:
                    pass
    finally:
        shutil.rmtree(temp_root, ignore_errors=True)

    outputs: Dict[str, str] = {}
    has_npz = any(f.lower().endswith(".npz") for f in os.listdir(hist_dir))
    if has_npz:
        outputs = aggregate_and_generate_outputs(
            local_output_dir=local_output_dir,
            primary_patch_size=prim_ps,
            coherence_mode=coherence_mode,
            near_radius_idx=prim_r_idx,
            time_bin=time_bin,
            time_step_days=time_step_days,
            exclude_flares=exclude_flares,
            make_gif=make_gif,
            cmap=cmap,
            stitch_dual=stitch_dual,
            log_fn=log,
        )
    else:
        log("[WARN] No frame histograms available; skipping aggregation & plot generation.")

    uploaded = 0
    if upload_to_drive and output_folder and outputs:
        uploaded = _upload_outputs_to_drive(outputs, output_folder, sync=sync, prefix="run", log_fn=log)

    elapsed = time.time() - t0
    log(
        f"[DONE] Elapsed {elapsed:.1f}s | OK={ok_count} | Skipped={skipped_count} | "
        f"Errors={err_count} | Uploaded={uploaded}"
    )
    return {
        "ok": ok_count,
        "skipped": skipped_count,
        "errors": err_count,
        "uploaded": uploaded,
        "outputs": outputs,
        "elapsed_sec": elapsed,
    }


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Batch Latitude x Orientation 2D Heatmap & Wind Rose Pipeline."
    )
    # Input sources
    p.add_argument("--source-folder", default="", help="Google Drive source folder path, URL, or ID (default: 專題/原始檔_weekly).")
    p.add_argument(
        "--cadence-preset",
        choices=("", "weekly", "monthly"),
        default="weekly",
        help="Drive folder preset: weekly -> '專題/原始檔_weekly' (default), monthly -> '專題/原始檔'.",
    )
    p.add_argument("--fetch-gong", action="store_true", help="Fetch FITS via NSO GONG retriever directly.")
    p.add_argument("--start", default="2024-01-01 12:00:00", help="Start datetime for --fetch-gong.")
    p.add_argument("--end", default="2024-12-31 12:00:00", help="End datetime for --fetch-gong.")
    p.add_argument("--cadence", choices=("weekly", "monthly"), default="monthly", help="Cadence for --fetch-gong.")
    p.add_argument("--step-days", type=int, default=7, help="Step days for weekly --fetch-gong.")
    p.add_argument("--candidates", type=int, default=2, help="Candidates per slot for --fetch-gong.")
    p.add_argument("--fallback-days", type=int, default=2, help="Fallback days for --fetch-gong.")
    p.add_argument("--local-dir", default="", help="Local FITS directory or single FITS file path.")
    p.add_argument("--local-output-dir", default=DEFAULT_LOCAL_OUTPUT_DIR, help="Local output directory.")

    # Analysis parameters
    p.add_argument("--patch-sizes", default="16,22,32,45", help="Comma-separated patch sizes (50%% overlap strides).")
    p.add_argument("--near-radii", default="0.02,0.05,0.08,0.12", help="Comma-separated near-region radii.")
    p.add_argument("--near-mode", choices=("r_sun", "r_struct"), default="r_sun", help="Near-radius unit.")
    p.add_argument("--dist-metric", choices=("geodesic", "pixel"), default="geodesic", help="Distance metric.")
    p.add_argument(
        "--ar-method",
        choices=("hysteresis", "kmeans", "ml_unet"),
        default="hysteresis",
        help="Active Region plage detection method ('hysteresis' active; 'kmeans'/'ml_unet' reserved hooks).",
    )
    p.add_argument("--structures", default="filament,sunspot,active_region", help="Large-scale structures to include.")
    p.add_argument("--coherence-mode", choices=("weighted_all", "threshold"), default="weighted_all", help="Coherence weighting.")
    p.add_argument("--coherence-min", type=float, default=0.025, help="Threshold coherence cutoff.")
    p.add_argument("--exclude-flares", action="store_true", help="Exclude flare-flagged frames from aggregation.")
    p.add_argument("--disk-margin", type=float, default=0.92, help="Usable disk radius fraction.")
    p.add_argument("--cm-lon-max", type=float, default=30.0, help="Central-meridian control |lon| limit (deg).")
    p.add_argument("--cm-r-max", type=float, default=0.80, help="Central-meridian control r/R limit.")

    # Time evolution & output
    p.add_argument(
        "--time-bin",
        choices=("weekly", "monthly", "quarterly", "yearly", "carrington", "custom"),
        default="monthly",
        help="Time-binning interval for evolution charts.",
    )
    p.add_argument("--time-step-days", type=float, default=30.0, help="Custom day window when --time-bin custom.")
    p.add_argument("--cmap", default=loh.DEFAULT_HEATMAP_CMAP, help="2D heatmap colormap (default: YlGnBu_r, yellow=high, blue=low).")
    p.add_argument("--stitch-dual", action="store_true", help="Stack two 0-180 deg heatmaps vertically (0-360 deg with 180 deg seam).")
    p.add_argument("--make-gif", action="store_true", help="Generate animated time-evolution GIF via Pillow.")
    p.add_argument("--workers", type=int, default=2, help="Parallel CPU workers.")
    p.add_argument("--batch-size", type=int, default=8, help="Batch size for Drive temp downloads.")
    p.add_argument("--limit", type=int, default=0, help="Max FITS files to process (0 = all).")
    p.add_argument("--resume", dest="resume", action="store_true", default=True, help="Resume from checkpoint CSV.")
    p.add_argument("--no-resume", dest="resume", action="store_false", help="Reprocess all files from scratch.")
    p.add_argument("--upload-to-drive", dest="upload", action="store_true", default=False, help="Upload outputs to Drive.")
    p.add_argument("--no-upload", dest="upload", action="store_false", help="Skip uploading outputs to Drive.")
    p.add_argument("--output-folder", default=DEFAULT_OUTPUT_FOLDER, help="Google Drive output folder.")
    p.add_argument("--charts-only", action="store_true", help="Re-bin existing .npz histograms & regenerate charts only.")
    return p.parse_args()


if __name__ == "__main__":
    a = _parse_args()
    run_lat_orientation_pipeline(
        source_folder=a.source_folder,
        cadence_preset=a.cadence_preset,
        fetch_gong=a.fetch_gong,
        start_time=a.start,
        end_time=a.end,
        gong_cadence=a.cadence,
        step_days=a.step_days,
        candidates=a.candidates,
        fallback_days=a.fallback_days,
        local_dir=a.local_dir,
        local_output_dir=a.local_output_dir,
        patch_sizes=a.patch_sizes,
        near_radii=a.near_radii,
        near_mode=a.near_mode,
        dist_metric=a.dist_metric,
        ar_method=a.ar_method,
        structures=a.structures,
        coherence_mode=a.coherence_mode,
        coherence_min=a.coherence_min,
        exclude_flares=a.exclude_flares,
        disk_margin_ratio=a.disk_margin,
        cm_lon_max=a.cm_lon_max,
        cm_r_max=a.cm_r_max,
        time_bin=a.time_bin,
        time_step_days=a.time_step_days,
        cmap=a.cmap,
        stitch_dual=a.stitch_dual,
        make_gif=a.make_gif,
        workers=a.workers,
        batch_size=a.batch_size,
        limit=a.limit,
        resume=a.resume,
        upload_to_drive=a.upload,
        output_folder=a.output_folder,
        charts_only=a.charts_only,
    )
