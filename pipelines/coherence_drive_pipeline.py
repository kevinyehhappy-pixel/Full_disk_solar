"""Batch solar-cycle CLAHE + Structure Tensor coherence pipeline.

Reads FITS files from Google Drive (or a local directory), applies Class 1/2
preprocessing (North-up flip + min-max uint8, NO limb-darkening flattening),
runs CLAHE + Gaussian blur, computes 32px overlapping structure tensor coherence
(50% overlap, tangent angle North=0 deg / East=90 deg clockwise), classifies each patch into Canny-derived
structure / near-structure / quiet-sun zones, and computes top-5% / bottom-5%
coherence statistics (rate within zone & share of all extreme-coherence patches)
following `coherence_range_scatter_gui.py`.

Outputs (saved locally and optionally uploaded to Google Drive):
    frame_coherence_summary.csv     one row per frame (resume checkpoint)
    region_coherence_statistics.csv one row per frame x zone
    aggregate_region_coherence.csv  pooled + frame-averaged zone summary
    01_selected_region_high_coherence_probability.png
    02_category_comparison.png
    03_low_coherence_rate_and_share.png
    04_within_region_probability.png
    05_coherence_near_region_timeseries.png
    06_share_of_all_high_coherence_probability.png

Usage (CLI)
-----------
    python coherence_drive_pipeline.py ^
        --source-folder "專題/原始檔" ^
        --output-folder "專題/Coherence統計分析" ^
        --local-output-dir "./outputs/coherence" ^
        --workers 4
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import datetime as dt
import math
import os
import shutil
import sys
import tempfile
import threading
import time
from typing import Callable, Dict, List, Optional, Sequence, Set, Tuple

import cv2
import numpy as np

# Resolve project paths regardless of CWD
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_SCRIPT_DIR)
_SRC_DIR = os.path.join(_PROJECT_ROOT, "src")
for _p in (
    _SCRIPT_DIR,
    _SRC_DIR,
    os.path.join(_SRC_DIR, "drive"),
    os.path.join(_SRC_DIR, "features"),
    os.path.join(_SRC_DIR, "stats"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import canny_feature_detector as cfd
import coherence_near_region_stats as cnrs
import solar_cycle_drive_pipeline as scdp
from retriever.fits_loader import load_solar_fits


FRAME_COH_FIELDNAMES = [
    "file_id",
    "filename",
    "drive_rel_path",
    "obs_datetime",
    "site",
    "calibration_source",
    "b0_deg",
    "l0_deg",
    "cx",
    "cy",
    "rsun_px",
    "s0_km_per_px",
    "clahe_clip_limit",
    "clahe_tile_grid",
    "patch_size",
    "stride",
    "disk_margin_ratio",
    "near_threshold_r",
    "total_valid_patches",
    "top_percent",
    "bottom_percent",
    "high_coherence_threshold",
    "low_coherence_threshold",
    "total_high_coherence_count",
    "total_low_coherence_count",
    "mean_coherence",
    "median_coherence",
]

REGION_COH_FIELDNAMES = [
    "file_id",
    "filename",
    "obs_datetime",
    "scope",
    "region_id",
    "category",
    "patch_size",
    "patch_count",
    "high_coherence_threshold",
    "high_coherence_count",
    "high_coherence_rate_within_region_pct",
    "share_of_all_high_coherence_in_region_pct",
    "low_coherence_threshold",
    "low_coherence_count",
    "low_coherence_rate_within_region_pct",
    "share_of_all_low_coherence_in_region_pct",
    "mean_coherence",
    "median_coherence",
]

ZONES = cnrs.ZONE_ORDER

STRUCTURAL_TENSOR_FOLDER_NAME = "Structural Tensor_csv"
STRUCTURAL_TENSOR_SCALES: Tuple[Tuple[int, int], ...] = (
    (22, 11),
    (32, 16),
    (45, 22),
)
STRUCTURAL_TENSOR_CSV_HEADER = (
    "grid_id,center_x,center_y,patch_size,mean_intensity,"
    "image_orientation_deg,coherence,solar_lat,solar_lon,"
    "surface_azimuth_deg"
)


def _parse_csv_patch_sizes(raw: Optional[Sequence[int] | str]) -> Tuple[Tuple[int, int], ...]:
    """Parse patch sizes (e.g. '22,32,45' or [22, 32, 45]) into ((size, stride), ...)."""
    if raw is None:
        return STRUCTURAL_TENSOR_SCALES
    if isinstance(raw, str):
        tokens = [t.strip() for t in raw.replace(";", ",").replace(" ", ",").split(",") if t.strip()]
        if not tokens:
            return STRUCTURAL_TENSOR_SCALES
        sizes = [int(t) for t in tokens]
    else:
        sizes = [int(x) for x in raw]
    cleaned: List[Tuple[int, int]] = []
    seen: Set[int] = set()
    for ps in sizes:
        if ps <= 0 or ps in seen:
            continue
        seen.add(ps)
        cleaned.append((ps, max(1, ps // 2)))
    return tuple(cleaned) if cleaned else STRUCTURAL_TENSOR_SCALES


def _list_drive_filenames_in_folder(service, folder_id: str) -> Set[str]:
    """Return the set of non-trashed file names directly inside a Drive folder."""
    names: Set[str] = set()
    page_token: Optional[str] = None
    query = f"'{folder_id}' in parents and mimeType != 'application/vnd.google-apps.folder' and trashed = false"
    while True:
        resp = (
            service.files()
            .list(
                q=query,
                spaces="drive",
                fields="nextPageToken, files(name)",
                pageSize=1000,
                pageToken=page_token,
            )
            .execute()
        )
        for item in resp.get("files", []):
            name = item.get("name")
            if name:
                names.add(str(name))
        page_token = resp.get("nextPageToken")
        if not page_token:
            break
    return names


def _fits_stem(filename: str) -> str:
    stem = os.path.basename(filename)
    for ext in (".fits.fz", ".fits.gz", ".fits", ".fts.fz", ".fts"):
        if stem.lower().endswith(ext):
            return stem[: -len(ext)]
    return os.path.splitext(stem)[0]


def _project_solar_coordinates_vec(
    c_x: np.ndarray,
    c_y: np.ndarray,
    xc: float,
    yc: float,
    rsun_px: float,
    b0_deg: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Vectorized Stonyhurst heliographic coordinate inverse (matches class3_analyze.py)."""
    norm_x = (c_x - xc) / rsun_px
    norm_y = -(c_y - yc) / rsun_px  # image Y points down; +norm_y points solar North

    r_n = np.sqrt(norm_x ** 2 + norm_y ** 2)
    rho_rad = np.arcsin(np.clip(r_n, 0.0, 1.0))
    b0_rad = np.deg2rad(b0_deg)

    safe_r = np.where(r_n > 1e-7, r_n, 1.0)
    cos_psi = np.where(r_n > 1e-7, norm_y / safe_r, 1.0)
    sin_psi = np.where(r_n > 1e-7, norm_x / safe_r, 0.0)

    sin_lat = np.sin(b0_rad) * np.cos(rho_rad) + np.cos(b0_rad) * np.sin(rho_rad) * cos_psi
    lat_rad = np.arcsin(np.clip(sin_lat, -1.0, 1.0))
    cos_lat = np.maximum(np.cos(lat_rad), 1e-6)

    sin_lon = np.sin(rho_rad) * sin_psi / cos_lat
    cos_lon_num = (np.cos(rho_rad) - np.sin(b0_rad) * sin_lat) / max(float(np.cos(b0_rad)), 1e-6)
    lon_rad = np.arctan2(np.clip(sin_lon * cos_lat, -1.0, 1.0), cos_lon_num)

    return np.rad2deg(lat_rad), np.rad2deg(lon_rad)


def _image_angle_to_surface_azimuth_vec(
    theta_deg: np.ndarray,
    lat_deg: np.ndarray,
    lon_deg: np.ndarray,
    b0_deg: float = 0.0,
) -> np.ndarray:
    """Vectorized Jacobian inverse from image angle to local solar surface azimuth."""
    theta_rad = np.deg2rad(theta_deg)
    lat_rad = np.deg2rad(lat_deg)
    lon_rad = np.deg2rad(lon_deg)
    b0_rad = np.deg2rad(b0_deg)

    cos_lat = np.cos(lat_rad)
    cos_lon = np.cos(lon_rad)
    sin_lat = np.sin(lat_rad)
    sin_lon = np.sin(lon_rad)
    sin_b0 = np.sin(b0_rad)
    cos_b0 = np.cos(b0_rad)

    # Latest Class 3 convention: North=0 deg, East=90 deg clockwise
    dx = np.sin(theta_rad)
    dy = -np.cos(theta_rad)

    j11 = cos_lat * cos_lon
    j12 = -sin_lat * sin_lon
    j21 = -cos_lat * sin_b0 * sin_lon
    j22 = -(cos_lat * cos_b0 + sin_lat * sin_b0 * cos_lon)

    det = j11 * j22 - j12 * j21
    valid = (np.abs(cos_lat * cos_lon) >= 1e-6) & (np.abs(det) >= 1e-7)
    safe_det = np.where(valid, det, 1.0)

    dlon = (j22 * dx - j12 * dy) / safe_det
    dlat = (-j21 * dx + j11 * dy) / safe_det
    ds_east = cos_lat * dlon
    ds_north = dlat

    az = np.rad2deg(np.arctan2(ds_east, ds_north)) % 180.0
    az = np.where(np.isclose(az, 180.0, atol=1e-10), 0.0, az)
    az = np.where(valid, az, np.nan)
    return az


def _save_structural_tensor_csv(
    out_dir: str,
    filename: str,
    raw_north_up: np.ndarray,
    c_x: np.ndarray,
    c_y: np.ndarray,
    coh: np.ndarray,
    theta_deg: np.ndarray,
    patch_size: int,
    cx: float,
    cy: float,
    rsun_px: float,
    b0_deg: float = 0.0,
) -> str:
    """Save Class-3-format (10-column) structure tensor features CSV for one FITS frame."""
    os.makedirs(out_dir, exist_ok=True)
    clean = np.nan_to_num(raw_north_up.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    clean = np.clip(clean, 0.0, None)
    gray_u8 = cv2.normalize(clean, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    h, w = gray_u8.shape
    half = patch_size / 2.0
    xx = np.clip(np.round(c_x - half).astype(np.int32), 0, max(0, w - patch_size))
    yy = np.clip(np.round(c_y - half).astype(np.int32), 0, max(0, h - patch_size))
    x2 = xx + patch_size
    y2 = yy + patch_size

    img_int = cv2.integral(gray_u8.astype(np.float32))
    area = float(patch_size * patch_size)
    mean_intensity = (
        img_int[y2, x2] - img_int[yy, x2] - img_int[y2, xx] + img_int[yy, xx]
    ) / area

    lat_deg, lon_deg = _project_solar_coordinates_vec(c_x, c_y, cx, cy, rsun_px, b0_deg=b0_deg)
    az_deg = _image_angle_to_surface_azimuth_vec(theta_deg, lat_deg, lon_deg, b0_deg=b0_deg)

    n = int(coh.size)
    grid_id = np.arange(n, dtype=np.float64)
    psize_arr = np.full(n, float(patch_size), dtype=np.float64)

    arr = np.column_stack([
        grid_id,
        c_x,
        c_y,
        psize_arr,
        mean_intensity.astype(np.float64),
        theta_deg,
        coh,
        lat_deg,
        lon_deg,
        az_deg,
    ])
    csv_path = os.path.join(out_dir, f"{_fits_stem(filename)}_features_{int(patch_size)}px.csv")
    np.savetxt(
        csv_path,
        arr,
        delimiter=",",
        header=STRUCTURAL_TENSOR_CSV_HEADER,
        comments="",
    )
    return csv_path


def _compute_clahe_and_blur(
    raw_north_up: np.ndarray,
    clip_limit: float = 3.0,
    tile_grid_size: int = 8,
) -> Tuple[np.ndarray, np.ndarray]:
    """Class 1/2 preprocessing: min-max uint8 (NO limb-darkening flattening) -> CLAHE -> Gaussian blur."""
    clean = np.nan_to_num(raw_north_up.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    clean = np.clip(clean, 0.0, None)
    gray_u8 = cv2.normalize(clean, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    clahe = cv2.createCLAHE(
        clipLimit=float(clip_limit),
        tileGridSize=(int(tile_grid_size), int(tile_grid_size)),
    )
    enhanced = clahe.apply(gray_u8)
    blurred = cv2.GaussianBlur(enhanced, (3, 3), 1.0)
    return enhanced, blurred


def _compute_patch_coherences_and_angles(
    blurred_u8: np.ndarray,
    cx: float,
    cy: float,
    rsun_px: float,
    patch_size: int = 32,
    stride: int = 16,
    csv_patch_sizes: Optional[Sequence[int] | str] = None,
    disk_margin_ratio: float = 0.92,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized-ish Class 3 structure tensor over overlapping square patches.

    Returns (xs_center, ys_center, coherences, theta_deg) for all patches whose
    centers lie inside `disk_margin_ratio * rsun_px`.
    Uses latest Class 3 tangent orientation (North=0 deg, East=90 deg clockwise):
    `0.5 * atan2(2*Jxy, Jxx-Jyy)`.
    """
    h, w = blurred_u8.shape
    img_f = blurred_u8.astype(np.float32)
    ix = cv2.Sobel(img_f, cv2.CV_32F, 1, 0, ksize=3)
    iy = cv2.Sobel(img_f, cv2.CV_32F, 0, 1, ksize=3)

    # Integral images make patch means O(1) per patch and fast on CPU
    ixx_int = cv2.integral(ix * ix)
    iyy_int = cv2.integral(iy * iy)
    ixy_int = cv2.integral(ix * iy)

    ys = np.arange(0, h - patch_size + 1, stride, dtype=np.int32)
    xs = np.arange(0, w - patch_size + 1, stride, dtype=np.int32)
    if ys.size == 0 or xs.size == 0:
        empty = np.empty((0,), dtype=np.float64)
        return empty, empty, empty, empty

    yy, xx = np.meshgrid(ys, xs, indexing="ij")
    yy = yy.ravel()
    xx = xx.ravel()

    c_x = xx.astype(np.float64) + patch_size / 2.0
    c_y = yy.astype(np.float64) + patch_size / 2.0
    dist = np.hypot(c_x - cx, c_y - cy)
    valid = dist <= (disk_margin_ratio * rsun_px)
    if not np.any(valid):
        empty = np.empty((0,), dtype=np.float64)
        return empty, empty, empty, empty

    yy = yy[valid]
    xx = xx[valid]
    c_x = c_x[valid]
    c_y = c_y[valid]
    y2 = yy + patch_size
    x2 = xx + patch_size
    area = float(patch_size * patch_size)

    jxx = (ixx_int[y2, x2] - ixx_int[yy, x2] - ixx_int[y2, xx] + ixx_int[yy, xx]) / area
    jyy = (iyy_int[y2, x2] - iyy_int[yy, x2] - iyy_int[y2, xx] + iyy_int[yy, xx]) / area
    jxy = (ixy_int[y2, x2] - ixy_int[yy, x2] - ixy_int[y2, xx] + ixy_int[yy, xx]) / area

    diff = np.sqrt((jxx - jyy) ** 2 + 4.0 * (jxy ** 2))
    l1 = 0.5 * (jxx + jyy + diff)
    l2 = 0.5 * (jxx + jyy - diff)
    coherence = ((l1 - l2) / (l1 + l2 + 1e-12)) ** 2

    theta_rad = 0.5 * np.arctan2(2.0 * jxy, jxx - jyy)
    theta_deg = np.rad2deg(theta_rad) % 180.0

    return c_x, c_y, coherence.astype(np.float64), theta_deg.astype(np.float64)


def _process_one_fits_worker(args: Tuple) -> Tuple[bool, str, Optional[Dict], List[Dict]]:
    """Worker-safe single-FITS processor returning (ok, message, frame_row, region_rows)."""
    (
        fits_path,
        file_id,
        filename,
        rel_path,
        clip_limit,
        tile_grid_size,
        patch_size,
        stride,
        disk_margin_ratio,
        near_threshold_r,
        top_percent,
        bottom_percent,
        st_csv_dir,
        st_scales,
    ) = args

    try:
        # North-up flip only, NO CROTA2 roll rotation, so pixel coordinates match Class 1/2
        frame = load_solar_fits(
            fits_path,
            flip_north_up=True,
            derotate_crota2=False,
            use_sunpy=False,
        )
        raw_north_up = frame.raw_data
        h, w = raw_north_up.shape

        # 1. Class 1/2 CLAHE + Gaussian blur (NO limb-darkening flattening)
        _, blurred = _compute_clahe_and_blur(
            raw_north_up,
            clip_limit=clip_limit,
            tile_grid_size=tile_grid_size,
        )

        # 2. Canny detection on exact same North-up image for structure & near-region masks
        det_params = cfd.DetectorParams(disk_fraction=max(0.5, min(0.99, float(disk_margin_ratio) + 0.03)))
        det = cfd.detect(raw_north_up.astype(np.float64), det_params)
        cx_det, cy_det, r_det = det["geometry"]
        if frame.rsun_px and frame.rsun_px > 50:
            cx_use = float(frame.xc)
            cy_use = float(frame.yc)
            rsun_use = float(frame.rsun_px)
        else:
            cx_use, cy_use, rsun_use = float(cx_det), float(cy_det), float(r_det)

        r_map = cfd.radial_distance((h, w), cx_use, cy_use)
        usable_mask = r_map <= (disk_margin_ratio * rsun_use)
        fil_struct = (det["filament_mask"] > 0) & usable_mask
        spot_struct = (det["sunspot_mask"] > 0) & usable_mask

        near_px = float(near_threshold_r * rsun_use)
        if np.any(fil_struct):
            fil_dist = cv2.distanceTransform((~fil_struct).astype(np.uint8), cv2.DIST_L2, 5)
            fil_near = usable_mask & (~fil_struct) & (fil_dist <= near_px)
        else:
            fil_near = np.zeros_like(usable_mask, dtype=bool)

        if np.any(spot_struct):
            spot_dist = cv2.distanceTransform((~spot_struct).astype(np.uint8), cv2.DIST_L2, 5)
            spot_near = usable_mask & (~spot_struct) & (spot_dist <= near_px)
        else:
            spot_near = np.zeros_like(usable_mask, dtype=bool)

        # 3. Class 3 structure tensor over overlapping patches (32px, stride 16)
        c_x, c_y, coh, theta_deg = _compute_patch_coherences_and_angles(
            blurred,
            cx=cx_use,
            cy=cy_use,
            rsun_px=rsun_use,
            patch_size=int(patch_size),
            stride=int(stride),
            disk_margin_ratio=float(disk_margin_ratio),
        )
        n_total = int(coh.size)
        if n_total == 0:
            return False, f"No valid patches inside disk margin for {filename}", None, []

        # 3b. Save per-FITS Class-3-format CSVs for configured patch sizes into subfolders
        if st_csv_dir and st_scales:
            b0_val = float(frame.b0_deg or 0.0)
            for ps_val, st_val in st_scales:
                sub_dir = os.path.join(st_csv_dir, f"{ps_val}px")
                if ps_val == int(patch_size) and st_val == int(stride):
                    sc_x, sc_y, sc_coh, sc_theta = c_x, c_y, coh, theta_deg
                else:
                    sc_x, sc_y, sc_coh, sc_theta = _compute_patch_coherences_and_angles(
                        blurred,
                        cx=cx_use,
                        cy=cy_use,
                        rsun_px=rsun_use,
                        patch_size=ps_val,
                        stride=st_val,
                        disk_margin_ratio=float(disk_margin_ratio),
                    )
                if sc_coh.size == 0:
                    continue
                _save_structural_tensor_csv(
                    out_dir=sub_dir,
                    filename=filename,
                    raw_north_up=raw_north_up,
                    c_x=sc_x,
                    c_y=sc_y,
                    coh=sc_coh,
                    theta_deg=sc_theta,
                    patch_size=ps_val,
                    cx=cx_use,
                    cy=cy_use,
                    rsun_px=rsun_use,
                    b0_deg=b0_val,
                )

        # 4. Assign each patch center to one mutually-exclusive zone
        xi = np.clip(np.round(c_x).astype(np.int32), 0, w - 1)
        yi = np.clip(np.round(c_y).astype(np.int32), 0, h - 1)

        is_fil = fil_struct[yi, xi]
        is_spot = (~is_fil) & spot_struct[yi, xi]
        is_near_fil = (~is_fil) & (~is_spot) & fil_near[yi, xi]
        is_near_spot = (~is_fil) & (~is_spot) & (~is_near_fil) & spot_near[yi, xi]
        is_quiet = (~is_fil) & (~is_spot) & (~is_near_fil) & (~is_near_spot)

        zone_masks = {
            "filament": is_fil,
            "near_filament": is_near_fil,
            "sunspot": is_spot,
            "near_sunspot": is_near_spot,
            "quiet_sun": is_quiet,
        }

        # 5. Top/bottom coherence thresholds across all valid patches
        high_thr = float(np.percentile(coh, max(0.0, min(100.0, 100.0 - float(top_percent)))))
        low_thr = float(np.percentile(coh, max(0.0, min(100.0, float(bottom_percent)))))
        high_mask = coh >= high_thr
        low_mask = coh <= low_thr
        total_high = int(np.count_nonzero(high_mask))
        total_low = int(np.count_nonzero(low_mask))

        obs_dt_str = str(frame.meta.get("time_obs", "") or "")
        site_str = str(frame.meta.get("site", "") or "")
        cal_src = str(frame.meta.get("calibration_source", "") or "")
        s0_km_per_px = float(frame.s0_km_per_px or 0.0)
        b0_deg = float(frame.b0_deg or 0.0)
        l0_deg = float(frame.l0_deg or 0.0)

        frame_row = {
            "file_id": file_id,
            "filename": filename,
            "drive_rel_path": rel_path,
            "obs_datetime": obs_dt_str,
            "site": site_str,
            "calibration_source": cal_src,
            "b0_deg": round(b0_deg, 4),
            "l0_deg": round(l0_deg, 4),
            "cx": round(cx_use, 2),
            "cy": round(cy_use, 2),
            "rsun_px": round(rsun_use, 2),
            "s0_km_per_px": round(s0_km_per_px, 4),
            "clahe_clip_limit": float(clip_limit),
            "clahe_tile_grid": int(tile_grid_size),
            "patch_size": int(patch_size),
            "stride": int(stride),
            "disk_margin_ratio": float(disk_margin_ratio),
            "near_threshold_r": float(near_threshold_r),
            "total_valid_patches": n_total,
            "top_percent": float(top_percent),
            "bottom_percent": float(bottom_percent),
            "high_coherence_threshold": round(high_thr, 6),
            "low_coherence_threshold": round(low_thr, 6),
            "total_high_coherence_count": total_high,
            "total_low_coherence_count": total_low,
            "mean_coherence": round(float(np.mean(coh)), 6),
            "median_coherence": round(float(np.median(coh)), 6),
        }

        region_rows: List[Dict] = []
        for idx, zone in enumerate(ZONES, start=1):
            zm = zone_masks[zone]
            pcount = int(np.count_nonzero(zm))
            if pcount > 0:
                h_cnt = int(np.count_nonzero(zm & high_mask))
                l_cnt = int(np.count_nonzero(zm & low_mask))
                h_rate = 100.0 * h_cnt / pcount
                l_rate = 100.0 * l_cnt / pcount
                m_coh = float(np.mean(coh[zm]))
                med_coh = float(np.median(coh[zm]))
            else:
                h_cnt = 0
                l_cnt = 0
                h_rate = 0.0
                l_rate = 0.0
                m_coh = 0.0
                med_coh = 0.0

            h_share = (100.0 * h_cnt / total_high) if total_high > 0 else 0.0
            l_share = (100.0 * l_cnt / total_low) if total_low > 0 else 0.0

            region_rows.append({
                "file_id": file_id,
                "filename": filename,
                "obs_datetime": obs_dt_str,
                "scope": "region",
                "region_id": idx,
                "category": zone,
                "patch_size": int(patch_size),
                "patch_count": pcount,
                "high_coherence_threshold": round(high_thr, 6),
                "high_coherence_count": h_cnt,
                "high_coherence_rate_within_region_pct": round(h_rate, 4),
                "share_of_all_high_coherence_in_region_pct": round(h_share, 4),
                "low_coherence_threshold": round(low_thr, 6),
                "low_coherence_count": l_cnt,
                "low_coherence_rate_within_region_pct": round(l_rate, 4),
                "share_of_all_low_coherence_in_region_pct": round(l_share, 4),
                "mean_coherence": round(m_coh, 6),
                "median_coherence": round(med_coh, 6),
            })

        msg = (
            f"[OK] {filename} | patches={n_total} | "
            f"fil={int(np.count_nonzero(is_fil))} near_fil={int(np.count_nonzero(is_near_fil))} "
            f"spot={int(np.count_nonzero(is_spot))} near_spot={int(np.count_nonzero(is_near_spot))} "
            f"high_thr={high_thr:.4f}"
        )
        return True, msg, frame_row, region_rows

    except Exception as exc:
        return False, f"[ERR] {filename}: {type(exc).__name__}: {exc}", None, []


def _append_rows_csv(csv_path: str, fieldnames: Sequence[str], rows: List[Dict]) -> None:
    if not rows:
        return
    scdp._ensure_csv_schema(csv_path, fieldnames)
    write_header = not os.path.isfile(csv_path) or os.path.getsize(csv_path) == 0
    with open(csv_path, "a", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        for row in rows:
            writer.writerow(row)


def run_coherence_pipeline(
    source_folder: str = "",
    output_folder: str = "",
    local_output_dir: str = os.path.join(_PROJECT_ROOT, "outputs", "coherence"),
    local_dir: str = "",
    clip_limit: float = 3.0,
    tile_grid_size: int = 8,
    patch_size: int = 32,
    stride: int = 16,
    csv_patch_sizes: Optional[Sequence[int] | str] = None,
    disk_margin_ratio: float = 0.92,
    near_threshold_r: float = 0.05,
    top_percent: float = 5.0,
    bottom_percent: float = 5.0,
    batch_size: int = 10,
    workers: int = 2,
    limit: int = 0,
    resume: bool = True,
    upload_to_drive: bool = True,
    delete_local_after_upload: bool = False,
    stop_event: Optional[threading.Event] = None,
    log_fn: Optional[Callable[[str], None]] = None,
    progress_fn: Optional[Callable[[int, int, int, int], None]] = None,
) -> Dict[str, object]:
    """Run the full batch CLAHE + Structure Tensor coherence pipeline."""
    log = log_fn or (lambda s: print(s, flush=True))
    os.makedirs(local_output_dir, exist_ok=True)
    if local_dir:
        st_parent_local = os.path.dirname(os.path.abspath(local_dir.rstrip("\\/")))
        st_csv_dir = os.path.join(st_parent_local, STRUCTURAL_TENSOR_FOLDER_NAME)
    elif os.path.normcase(os.path.abspath(local_output_dir)) == os.path.normcase(
        os.path.join(_PROJECT_ROOT, "outputs", "coherence")
    ):
        st_csv_dir = os.path.join(_PROJECT_ROOT, "data", "structural_tensor_csv")
    else:
        st_parent_local = os.path.dirname(os.path.abspath(local_output_dir.rstrip("\\/")))
        st_csv_dir = os.path.join(st_parent_local, STRUCTURAL_TENSOR_FOLDER_NAME)
    st_scales = _parse_csv_patch_sizes(csv_patch_sizes)
    os.makedirs(st_csv_dir, exist_ok=True)
    for ps_val, _ in st_scales:
        os.makedirs(os.path.join(st_csv_dir, f"{ps_val}px"), exist_ok=True)
    scales_label = "/".join(f"{ps}px" for ps, _ in st_scales)
    log(f"[CSV DIR] Per-FITS Class 3 CSV folder ({scales_label}): {st_csv_dir}")
    frame_csv = os.path.join(local_output_dir, "frame_coherence_summary.csv")
    region_csv = os.path.join(local_output_dir, "region_coherence_statistics.csv")

    sync = None
    src_folder_id: Optional[str] = None
    src_files: List[scdp.SourceFile] = []

    if local_dir:
        log(f"[SOURCE] Scanning local FITS directory: {local_dir}")
        src_files = scdp._list_local_fits_recursive(local_dir)
    else:
        from retriever.gdrive_sync import RetrieverDriveSync

        if not source_folder:
            raise ValueError("Either source_folder (Google Drive) or local_dir must be specified.")
        sync = RetrieverDriveSync()
        log(f"[DRIVE] Connecting to Google Drive folder: {source_folder}")
        sync.connect()
        assert sync._uploader is not None
        src_folder_id = sync.resolve_target_folder(source_folder)
        src_files = scdp._list_drive_fits_recursive(sync._uploader.service, src_folder_id, log_fn=log)

    if limit and limit > 0:
        src_files = src_files[: int(limit)]

    total_files = len(src_files)
    log(f"[FOUND] {total_files} FITS file(s).")

    processed_ids: Set[str] = set()
    if resume:
        scdp._ensure_csv_schema(frame_csv, FRAME_COH_FIELDNAMES)
        scdp._ensure_csv_schema(region_csv, REGION_COH_FIELDNAMES)
        processed_ids = scdp._load_processed_ids(frame_csv)
        if processed_ids:
            log(f"[RESUME] Found {len(processed_ids)} already-processed file(s) in checkpoint CSV.")

    pending = [sf for sf in src_files if sf.file_id not in processed_ids]
    skipped_count = total_files - len(pending)
    log(f"[QUEUE] Pending: {len(pending)} | Skipped (resume): {skipped_count}")

    ok_count = 0
    err_count = 0
    done_count = skipped_count
    if progress_fn:
        progress_fn(done_count, total_files, ok_count, err_count)

    temp_root = tempfile.mkdtemp(prefix="coh_fits_")
    t0 = time.time()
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

                jobs.append((
                    fpath,
                    sf.file_id,
                    sf.filename,
                    sf.rel_path,
                    float(clip_limit),
                    int(tile_grid_size),
                    int(patch_size),
                    int(stride),
                    float(disk_margin_ratio),
                    float(near_threshold_r),
                    float(top_percent),
                    float(bottom_percent),
                    st_csv_dir,
                    st_scales,
                ))

            frame_rows_batch: List[Dict] = []
            region_rows_batch: List[Dict] = []

            if workers and workers > 1 and len(jobs) > 1:
                with ProcessPoolExecutor(max_workers=int(workers)) as pool:
                    futures = [pool.submit(_process_one_fits_worker, job) for job in jobs]
                    for fut in as_completed(futures):
                        ok, msg, f_row, r_rows = fut.result()
                        log(msg)
                        done_count += 1
                        if ok and f_row is not None:
                            ok_count += 1
                            frame_rows_batch.append(f_row)
                            region_rows_batch.extend(r_rows)
                        else:
                            err_count += 1
                        if progress_fn:
                            progress_fn(done_count, total_files, ok_count, err_count)
            else:
                for job in jobs:
                    if stop_event is not None and stop_event.is_set():
                        break
                    ok, msg, f_row, r_rows = _process_one_fits_worker(job)
                    log(msg)
                    done_count += 1
                    if ok and f_row is not None:
                        ok_count += 1
                        frame_rows_batch.append(f_row)
                        region_rows_batch.extend(r_rows)
                    else:
                        err_count += 1
                    if progress_fn:
                        progress_fn(done_count, total_files, ok_count, err_count)

            # Checkpoint flush after every batch
            _append_rows_csv(frame_csv, FRAME_COH_FIELDNAMES, frame_rows_batch)
            _append_rows_csv(region_csv, REGION_COH_FIELDNAMES, region_rows_batch)

            # Delete temp-downloaded FITS immediately
            for tp in batch_temp_paths:
                try:
                    os.remove(tp)
                except OSError:
                    pass
    finally:
        shutil.rmtree(temp_root, ignore_errors=True)

    outputs: Dict[str, str] = {}
    if os.path.isfile(region_csv) and os.path.getsize(region_csv) > 0:
        log("[STATS] Generating aggregate CSV and coherence charts...")
        scdp._ensure_csv_schema(frame_csv, FRAME_COH_FIELDNAMES)
        scdp._ensure_csv_schema(region_csv, REGION_COH_FIELDNAMES)
        outputs = cnrs.generate_all_coherence_stats_and_plots(
            frame_csv=frame_csv,
            region_csv=region_csv,
            output_dir=local_output_dir,
            top_percent=float(top_percent),
            bottom_percent=float(bottom_percent),
        )
        outputs["frame_coherence_summary.csv"] = frame_csv
        outputs["region_coherence_statistics.csv"] = region_csv
        log(f"[STATS] Done. Generated {len(outputs)} output file(s) in {local_output_dir}")
    else:
        log("[WARN] No region coherence data available; skipping plot generation.")

    uploaded_count = 0
    if upload_to_drive and output_folder and outputs:
        if sync is None:
            from retriever.gdrive_sync import RetrieverDriveSync
            sync = RetrieverDriveSync()
        out_folder_id = sync.resolve_target_folder(output_folder)
        assert sync._uploader is not None
        run_subfolder_name = dt.datetime.now().strftime("run_%Y%m%d_%H%M%S")
        run_folder_id = sync._uploader.get_or_create_folder(
            run_subfolder_name, parent_id=out_folder_id
        )
        log(f"[UPLOAD] Uploading {len(outputs)} file(s) to Drive: {output_folder}/{run_subfolder_name}")
        sub_folder_cache: Dict[str, str] = {}
        for name, path in outputs.items():
            if not os.path.isfile(path):
                continue
            try:
                if "/" in name:
                    sub_rel = name.rsplit("/", 1)[0]
                    if sub_rel not in sub_folder_cache:
                        parent_fid = run_folder_id
                        acc_path = ""
                        for part in sub_rel.split("/"):
                            if not part:
                                continue
                            acc_path = f"{acc_path}/{part}" if acc_path else part
                            if acc_path not in sub_folder_cache:
                                sub_folder_cache[acc_path] = sync._uploader.get_or_create_folder(
                                    part, parent_id=parent_fid
                                )
                            parent_fid = sub_folder_cache[acc_path]
                    target_fid = sub_folder_cache[sub_rel]
                else:
                    target_fid = run_folder_id
                sync._uploader.upload_single_file(path, target_folder_id=target_fid, overwrite=True)
                uploaded_count += 1
                log(f"  [UPLOADED] {name}")
                if delete_local_after_upload:
                    try:
                        os.remove(path)
                        log(f"  [DELETED LOCAL] {name}")
                    except OSError as del_err:
                        log(f"  [DELETE WARN] {name}: {del_err}")
            except Exception as exc:
                log(f"  [UPLOAD ERR] {name}: {exc}")

        # Upload per-FITS Class-3-format CSVs (22px/32px/45px subfolders) at SAME level as source_folder
        if os.path.isdir(st_csv_dir):
            has_any_csv = any(
                os.path.isdir(os.path.join(st_csv_dir, f"{ps_val}px"))
                and any(
                    f.lower().endswith(".csv")
                    for f in os.listdir(os.path.join(st_csv_dir, f"{ps_val}px"))
                )
                for ps_val, _ in st_scales
            )
            if has_any_csv:
                st_parent_id = "root"
                ref_folder_id = src_folder_id or out_folder_id
                try:
                    meta = (
                        sync._uploader.service.files()
                        .get(fileId=ref_folder_id, fields="id, name, parents")
                        .execute()
                    )
                    parents = meta.get("parents") or []
                    if parents:
                        st_parent_id = parents[0]
                    ref_name = meta.get("name", "")
                except Exception as meta_exc:
                    log(f"  [WARN] Could not resolve parent of source folder ({meta_exc}); using root.")
                    ref_name = ""

                st_drive_folder_id = sync._uploader.get_or_create_folder(
                    STRUCTURAL_TENSOR_FOLDER_NAME, parent_id=st_parent_id
                )
                for ps_val, _ in st_scales:
                    sub_name = f"{ps_val}px"
                    sub_local = os.path.join(st_csv_dir, sub_name)
                    if not os.path.isdir(sub_local):
                        continue
                    sub_files = sorted(
                        f for f in os.listdir(sub_local) if f.lower().endswith(".csv")
                    )
                    if not sub_files:
                        continue
                    sub_drive_id = sync._uploader.get_or_create_folder(
                        sub_name, parent_id=st_drive_folder_id
                    )
                    try:
                        existing_drive_names = _list_drive_filenames_in_folder(
                            sync._uploader.service, sub_drive_id
                        )
                    except Exception as list_exc:
                        log(f"  [WARN] Could not list existing files in {sub_name} ({list_exc}); falling back to per-file check.")
                        existing_drive_names = set()

                    to_upload = [f for f in sub_files if f not in existing_drive_names]
                    skipped_existing = len(sub_files) - len(to_upload)
                    log(
                        f"[UPLOAD] '{STRUCTURAL_TENSOR_FOLDER_NAME}/{sub_name}': "
                        f"new={len(to_upload)}, skipped(already on Drive)={skipped_existing}"
                    )
                    for fname in to_upload:
                        fpath = os.path.join(sub_local, fname)
                        try:
                            res = sync._uploader.upload_single_file(
                                fpath, target_folder_id=sub_drive_id, overwrite=False
                            )
                            if isinstance(res, dict) and res.get("status") == "skipped":
                                continue
                            uploaded_count += 1
                            if delete_local_after_upload:
                                try:
                                    os.remove(fpath)
                                except OSError as del_err:
                                    log(f"  [DELETE WARN] {sub_name}/{fname}: {del_err}")
                        except Exception as exc:
                            log(f"  [UPLOAD ERR] {STRUCTURAL_TENSOR_FOLDER_NAME}/{sub_name}/{fname}: {exc}")

    elapsed = time.time() - t0
    log(
        f"[DONE] Elapsed {elapsed:.1f}s | OK={ok_count} | Skipped={skipped_count} | "
        f"Errors={err_count} | Uploaded={uploaded_count}"
    )
    return {
        "ok": ok_count,
        "skipped": skipped_count,
        "errors": err_count,
        "uploaded": uploaded_count,
        "outputs": outputs,
        "elapsed_sec": elapsed,
    }


def regenerate_charts_only(
    local_output_dir: str = os.path.join(_PROJECT_ROOT, "outputs", "coherence"),
    output_folder: str = "",
    top_percent: float = 5.0,
    bottom_percent: float = 5.0,
    upload_to_drive: bool = True,
    log_fn: Optional[Callable[[str], None]] = None,
) -> Dict[str, object]:
    """Regenerate PNG charts from existing CSVs only (no FITS scan, no recalc, no CSV upload)."""
    log = log_fn or (lambda s: print(s, flush=True))
    frame_csv = os.path.join(local_output_dir, "frame_coherence_summary.csv")
    region_csv = os.path.join(local_output_dir, "region_coherence_statistics.csv")
    if not os.path.isfile(region_csv) or os.path.getsize(region_csv) == 0:
        raise FileNotFoundError(
            f"Cannot regenerate charts: missing or empty {region_csv}"
        )

    t0 = time.time()
    log(f"[CHARTS ONLY] Reading existing CSV: {region_csv}")
    scdp._ensure_csv_schema(region_csv, REGION_COH_FIELDNAMES)
    if os.path.isfile(frame_csv):
        scdp._ensure_csv_schema(frame_csv, FRAME_COH_FIELDNAMES)

    outputs = cnrs.generate_all_coherence_stats_and_plots(
        frame_csv=frame_csv,
        region_csv=region_csv,
        output_dir=local_output_dir,
        top_percent=float(top_percent),
        bottom_percent=float(bottom_percent),
    )
    png_outputs = {k: v for k, v in outputs.items() if k.lower().endswith(".png")}
    log(f"[CHARTS ONLY] Generated {len(png_outputs)} PNG chart(s) in {local_output_dir}")

    uploaded_count = 0
    if upload_to_drive and output_folder and png_outputs:
        from retriever.gdrive_sync import RetrieverDriveSync

        sync = RetrieverDriveSync()
        out_folder_id = sync.resolve_target_folder(output_folder)
        assert sync._uploader is not None
        run_subfolder_name = dt.datetime.now().strftime("charts_%Y%m%d_%H%M%S")
        run_folder_id = sync._uploader.get_or_create_folder(
            run_subfolder_name, parent_id=out_folder_id
        )
        log(f"[UPLOAD] Uploading {len(png_outputs)} PNG chart(s) only to Drive: {output_folder}/{run_subfolder_name}")
        sub_folder_cache: Dict[str, str] = {}
        for name, path in png_outputs.items():
            if not os.path.isfile(path):
                continue
            try:
                if "/" in name:
                    sub_rel = name.rsplit("/", 1)[0]
                    if sub_rel not in sub_folder_cache:
                        parent_fid = run_folder_id
                        acc_path = ""
                        for part in sub_rel.split("/"):
                            if not part:
                                continue
                            acc_path = f"{acc_path}/{part}" if acc_path else part
                            if acc_path not in sub_folder_cache:
                                sub_folder_cache[acc_path] = sync._uploader.get_or_create_folder(
                                    part, parent_id=parent_fid
                                )
                            parent_fid = sub_folder_cache[acc_path]
                    target_fid = sub_folder_cache[sub_rel]
                else:
                    target_fid = run_folder_id
                sync._uploader.upload_single_file(path, target_folder_id=target_fid, overwrite=True)
                uploaded_count += 1
                log(f"  [UPLOADED] {name}")
            except Exception as exc:
                log(f"  [UPLOAD ERR] {name}: {exc}")

    elapsed = time.time() - t0
    log(f"[DONE] Charts-only elapsed {elapsed:.1f}s | Charts={len(png_outputs)} | Uploaded={uploaded_count}")
    return {
        "ok": 0,
        "skipped": 0,
        "errors": 0,
        "uploaded": uploaded_count,
        "outputs": png_outputs,
        "elapsed_sec": elapsed,
    }


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Batch CLAHE + Structure Tensor coherence pipeline.")
    p.add_argument("--source-folder", default="", help="Google Drive source folder (path, URL, or ID).")
    p.add_argument("--output-folder", default="", help="Google Drive output folder (path, URL, or ID).")
    p.add_argument("--local-dir", default="", help="Optional local directory of FITS files (bypasses Drive download).")
    p.add_argument("--local-output-dir", default=os.path.join(_PROJECT_ROOT, "outputs", "coherence"), help="Local output directory for CSVs and PNGs.")
    p.add_argument("--clip-limit", type=float, default=3.0, help="CLAHE clipLimit (default 3.0).")
    p.add_argument("--tile-grid", type=int, default=8, help="CLAHE tileGridSize (default 8).")
    p.add_argument("--patch-size", type=int, default=32, help="Structure tensor patch size in px (default 32).")
    p.add_argument("--stride", type=int, default=16, help="Patch stride in px (default 16, 50%% overlap).")
    p.add_argument("--csv-patch-sizes", default="22,32,45", help="Comma-separated patch sizes for Structural Tensor_csv subfolders (default 22,32,45).")
    p.add_argument("--disk-margin", type=float, default=0.92, help="Valid disk radius fraction (default 0.92).")
    p.add_argument("--near-radius", type=float, default=0.05, help="Near-structure distance as fraction of R (default 0.05).")
    p.add_argument("--top-percent", type=float, default=5.0, help="High-coherence percentile threshold (default 5.0).")
    p.add_argument("--bottom-percent", type=float, default=5.0, help="Low-coherence percentile threshold (default 5.0).")
    p.add_argument("--batch-size", type=int, default=10, help="Download/process batch size (default 10).")
    p.add_argument("--workers", type=int, default=2, help="Parallel CPU workers (default 2).")
    p.add_argument("--limit", type=int, default=0, help="Optional max number of FITS files (0 = all).")
    p.add_argument("--no-resume", action="store_true", help="Do not skip already-processed file_ids.")
    p.add_argument("--no-upload", action="store_true", help="Skip uploading outputs to Google Drive.")
    p.add_argument("--charts-only", action="store_true", help="Skip FITS scan/recalc; regenerate and optionally upload PNG charts only.")
    p.add_argument("--delete-local-after-upload", action="store_true", help="Delete each local output file after verified upload.")
    return p.parse_args()


if __name__ == "__main__":
    a = _parse_args()
    if a.charts_only:
        regenerate_charts_only(
            local_output_dir=a.local_output_dir,
            output_folder=a.output_folder,
            top_percent=a.top_percent,
            bottom_percent=a.bottom_percent,
            upload_to_drive=not a.no_upload,
        )
    else:
        run_coherence_pipeline(
        source_folder=a.source_folder,
        output_folder=a.output_folder,
        local_output_dir=a.local_output_dir,
        local_dir=a.local_dir,
        clip_limit=a.clip_limit,
        tile_grid_size=a.tile_grid,
        patch_size=a.patch_size,
        stride=a.stride,
        csv_patch_sizes=a.csv_patch_sizes,
        disk_margin_ratio=a.disk_margin,
        near_threshold_r=a.near_radius,
        top_percent=a.top_percent,
        bottom_percent=a.bottom_percent,
        batch_size=a.batch_size,
        workers=a.workers,
        limit=a.limit,
        resume=not a.no_resume,
        upload_to_drive=not a.no_upload,
        delete_local_after_upload=a.delete_local_after_upload,
        )
