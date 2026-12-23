"""Batch solar-cycle Canny edge detection pipeline reading FITS from Google Drive,
computing structure & near-region statistics, generating publication-ready graphs,
and uploading results back to Google Drive.

Key features
------------
- Reads FITS recursively from a Google Drive folder (path, URL, or Folder ID)
  using the project's existing OAuth credentials (`drive/credentials.json` &
  `drive/token.json`).
- Temp-downloads each batch of FITS files, processes them with full solar
  calibration (North-up flip, CROTA2 roll de-rotation, radial limb-darkening
  flattening, B0/L0 heliographic coordinates, 1/cos(rho) foreshortening
  correction), and immediately deletes each temp FITS to save disk space.
- Checkpoint/resume via `frame_summary.csv` (already-processed `file_id`s are
  skipped automatically on restart).
- Optional parallel CPU workers (`ProcessPoolExecutor`) while keeping Google
  Drive API calls safely serialized on the main thread.
- Outputs master CSVs (`frame_summary.csv`, `features_catalog.csv`,
  `monthly_aggregates.csv`) and 5 high-DPI PNG statistical charts via
  `solar_cycle_stats.py`, then uploads them to Google Drive.

Usage (CLI)
-----------
    python solar_cycle_drive_pipeline.py ^
        --source-folder "專題/原始檔" ^
        --output-folder "專題/Canny統計分析" ^
        --local-output-dir "./outputs/solar_cycle" ^
        --workers 4
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import datetime as dt
import io
import math
import os
import re
import shutil
import sys
import tempfile
import threading
import time
from dataclasses import dataclass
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
import solar_cycle_stats as scs
from retriever.fits_loader import load_solar_fits


_FITS_EXTS = (".fits", ".fit", ".fts", ".fits.fz", ".fits.gz", ".fz")

FRAME_FIELDNAMES = [
    "file_id",
    "filename",
    "drive_rel_path",
    "obs_datetime",
    "site",
    "calibration_source",
    "is_north_up",
    "applied_rotation_deg",
    "b0_deg",
    "l0_deg",
    "cx",
    "cy",
    "rsun_px",
    "s0_km_per_px",
    "usable_disk_area_px",
    "near_threshold_r",
    "limb_cutoff_r",
    "canny_low",
    "canny_high",
    "fil_count",
    "fil_area_px",
    "fil_area_sph_px",
    "fil_area_km2",
    "fil_area_mm2",
    "fil_near_area_px",
    "fil_near_frac_of_disk",
    "fil_struct_mean_i",
    "fil_near_mean_i",
    "fil_far_mean_i",
    "fil_contrast_near_vs_far",
    "fil_contrast_near_vs_struct",
    "spot_count",
    "spot_area_px",
    "spot_area_sph_px",
    "spot_area_km2",
    "spot_area_mm2",
    "spot_near_area_px",
    "spot_near_frac_of_disk",
    "spot_struct_mean_i",
    "spot_near_mean_i",
    "spot_far_mean_i",
    "spot_contrast_near_vs_far",
    "spot_contrast_near_vs_struct",
    "far_area_px",
    "far_mean_i",
]

FEATURE_FIELDNAMES = [
    "file_id",
    "filename",
    "obs_datetime",
    "feature_id",
    "kind",
    "centroid_x",
    "centroid_y",
    "r_over_R",
    "helio_lat_deg",
    "helio_cmd_deg",
    "helio_lon_deg",
    "area_px",
    "area_sph_corr_px",
    "area_km2",
    "area_mm2",
    "spine_length_px",
    "spine_length_mm",
    "tilt_angle_deg",
    "length_px",
    "width_px",
    "elongation",
    "circularity",
    "mean_rel_intensity",
    "min_rel_intensity",
    "edge_support",
]

ERROR_FIELDNAMES = [
    "file_id",
    "filename",
    "drive_rel_path",
    "error",
    "timestamp",
]


@dataclass
class PipelineConfig:
    source_folder: str = "專題/原始檔"
    output_folder: str = "專題/Canny統計分析"
    local_output_dir: str = os.path.join(_PROJECT_ROOT, "outputs", "solar_cycle")
    temp_dir: Optional[str] = None
    local_dir: Optional[str] = None  # If set, read FITS from local disk instead of Drive
    near_threshold_r: float = 0.05
    limb_cutoff_r: float = 0.92
    flip_north_up: bool = True
    derotate_crota2: bool = True
    workers: int = max(1, min(4, (os.cpu_count() or 2) - 1))
    batch_size: int = 4
    limit: int = 0  # 0 = process all files
    resume: bool = True
    upload_to_drive: bool = True
    delete_local_after_upload: bool = False
    resume_from_drive: bool = False


@dataclass
class SourceFile:
    file_id: str
    filename: str
    rel_path: str
    size_bytes: int = 0
    local_path: Optional[str] = None  # used only when local_dir mode is active


# --------------------------------------------------------------------------
# Timestamp & heliographic coordinate helpers
# --------------------------------------------------------------------------
def _parse_obs_datetime(time_obs: str, filename: str) -> str:
    if time_obs and time_obs.lower() != "unknown":
        clean = str(time_obs).strip().rstrip("Z")
        for fmt in (
            "%Y-%m-%dT%H:%M:%S.%f",
            "%Y-%m-%dT%H:%M:%S",
            "%Y-%m-%d %H:%M:%S.%f",
            "%Y-%m-%d %H:%M:%S",
            "%Y/%m/%d %H:%M:%S",
            "%Y-%m-%d",
        ):
            try:
                return dt.datetime.strptime(clean, fmt).isoformat()
            except ValueError:
                continue

    m = re.search(r"(\d{4})(\d{2})(\d{2})[_T-]?(\d{2})(\d{2})(\d{2})", filename)
    if m:
        try:
            vals = [int(v) for v in m.groups()]
            return dt.datetime(*vals).isoformat()
        except ValueError:
            pass
    m2 = re.search(r"(\d{4})[-_]?(\d{2})[-_]?(\d{2})", filename)
    if m2:
        try:
            vals = [int(v) for v in m2.groups()]
            return dt.datetime(vals[0], vals[1], vals[2]).isoformat()
        except ValueError:
            pass
    return ""


def _pixel_to_heliographic(
    x: float,
    y: float,
    cx: float,
    cy: float,
    rsun_px: float,
    b0_deg: float,
    l0_deg: float,
) -> Tuple[Optional[float], Optional[float], Optional[float]]:
    """Convert North-up solar pixel (x, y) to Stonyhurst (lat_deg, cmd_deg, lon_deg).

    Assumes North is UP (-y in image coords) and West is RIGHT (+x in image coords).
    """
    if rsun_px <= 0:
        return None, None, None
    xn = (x - cx) / rsun_px
    yn = (cy - y) / rsun_px
    r2 = xn * xn + yn * yn
    if r2 >= 1.0:
        return None, None, None
    cos_rho = math.sqrt(max(0.0, 1.0 - r2))
    b0 = math.radians(b0_deg)

    sin_b = cos_rho * math.sin(b0) + yn * math.cos(b0)
    sin_b = max(-1.0, min(1.0, sin_b))
    lat_deg = math.degrees(math.asin(sin_b))

    denom = cos_rho * math.cos(b0) - yn * math.sin(b0)
    cmd_deg = math.degrees(math.atan2(xn, denom))
    lon_deg = (l0_deg + cmd_deg) % 360.0
    return round(lat_deg, 3), round(cmd_deg, 3), round(lon_deg, 3)


def _safe_mean(arr: np.ndarray, mask: np.ndarray) -> Optional[float]:
    if not np.any(mask):
        return None
    val = float(np.nanmean(arr[mask]))
    return round(val, 6) if math.isfinite(val) else None


def _diff_opt(a: Optional[float], b: Optional[float]) -> Optional[float]:
    if a is None or b is None:
        return None
    return round(a - b, 6)


def _morphological_skeleton(binary_u8: np.ndarray) -> np.ndarray:
    """Pure-OpenCV iterative morphological skeleton (returns bool mask)."""
    img = (binary_u8 > 0).astype(np.uint8) * 255
    skel = np.zeros_like(img, dtype=np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    max_iter = max(1, min(64, max(img.shape)))
    for _ in range(max_iter):
        if cv2.countNonZero(img) == 0:
            break
        eroded = cv2.erode(img, kernel)
        opened = cv2.dilate(eroded, kernel)
        temp = cv2.subtract(img, opened)
        skel = cv2.bitwise_or(skel, temp)
        img = eroded
    return skel > 0


def _longest_skeleton_path_px(skel_bool: np.ndarray) -> float:
    """Approximate main spine arc length (px) via 2-pass weighted BFS on 8-connected skeleton."""
    from collections import deque

    ys, xs = np.nonzero(skel_bool)
    n = ys.size
    if n <= 1:
        return float(n)

    # Cap pathological dense blobs
    if n > 2500:
        return float(math.hypot(float(xs.max() - xs.min()), float(ys.max() - ys.min())))

    coords = {(int(y), int(x)): i for i, (y, x) in enumerate(zip(ys, xs))}
    neighbors = (
        (-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
        (-1, -1, math.sqrt(2.0)), (-1, 1, math.sqrt(2.0)),
        (1, -1, math.sqrt(2.0)), (1, 1, math.sqrt(2.0)),
    )

    def _bfs(start_idx: int) -> Tuple[int, float]:
        dist = [-1.0] * n
        dist[start_idx] = 0.0
        q = deque([start_idx])
        far_idx = start_idx
        far_d = 0.0
        while q:
            u = q.popleft()
            uy, ux = int(ys[u]), int(xs[u])
            du = dist[u]
            if du > far_d:
                far_d = du
                far_idx = u
            for dy, dx, w in neighbors:
                v = coords.get((uy + dy, ux + dx))
                if v is not None and dist[v] < 0.0:
                    dist[v] = du + w
                    q.append(v)
        return far_idx, far_d

    # Run from one arbitrary node, find farthest, then run again for diameter.
    u_far, _ = _bfs(0)
    _, diameter = _bfs(u_far)
    return float(diameter)


def _compute_spine_and_tilt(
    struct_mask: np.ndarray,
    bbox_x: int,
    bbox_y: int,
    bbox_w: int,
    bbox_h: int,
    fallback_length_px: float,
) -> Tuple[float, Optional[float]]:
    """Compute (spine_length_px, tilt_angle_deg) on a cropped feature mask.

    Tilt angle is in [-90, +90] degrees relative to the solar equator
    (assuming North-up image coords: +x West, -y North).
    """
    h, w = struct_mask.shape
    x0 = max(0, int(bbox_x) - 1)
    y0 = max(0, int(bbox_y) - 1)
    x1 = min(w, int(bbox_x + bbox_w) + 1)
    y1 = min(h, int(bbox_y + bbox_h) + 1)
    if x1 <= x0 or y1 <= y0:
        return float(fallback_length_px), None

    crop = struct_mask[y0:y1, x0:x1]
    if not np.any(crop):
        return float(fallback_length_px), None

    skel = _morphological_skeleton(crop.astype(np.uint8))
    spine_px = _longest_skeleton_path_px(skel)
    # Morphological erosion/opening skeletons can fragment on thin/noisy filaments;
    # fall back to the detector's major-axis length when clearly fragmented.
    if spine_px < 0.5 * float(fallback_length_px):
        spine_px = float(fallback_length_px)

    # Fit principal axis (PCA) on skeleton pixels (fallback to all mask pixels)
    ys, xs = np.nonzero(skel)
    if ys.size < 3:
        ys, xs = np.nonzero(crop)
    if ys.size < 2:
        return float(spine_px), None

    # Convert to solar axes: dx_west = +x, dy_north = -y
    pts = np.column_stack((xs.astype(np.float64), -ys.astype(np.float64)))
    pts -= pts.mean(axis=0, keepdims=True)
    cov = np.cov(pts, rowvar=False)
    if cov.shape != (2, 2) or not np.all(np.isfinite(cov)):
        return float(spine_px), None
    eigvals, eigvecs = np.linalg.eigh(cov)
    principal = eigvecs[:, int(np.argmax(eigvals))]  # [dx_west, dy_north]
    angle_deg = math.degrees(math.atan2(float(principal[1]), float(principal[0])))
    # Fold into [-90, +90]
    while angle_deg > 90.0:
        angle_deg -= 180.0
    while angle_deg < -90.0:
        angle_deg += 180.0
    return float(spine_px), round(angle_deg, 2)


# --------------------------------------------------------------------------
# Worker function (top-level for ProcessPoolExecutor pickling)
# --------------------------------------------------------------------------
def analyze_single_fits_worker(args: Tuple) -> Tuple[str, str, str, Optional[Dict], List[Dict], Optional[str]]:
    """Run solar calibration + Canny detection + near-region stats on one FITS file.

    Returns: (file_id, filename, rel_path, frame_row_or_none, feature_rows, error_or_none)
    """
    (
        file_id,
        filename,
        rel_path,
        local_path,
        near_threshold_r,
        limb_cutoff_r,
        flip_north_up,
        derotate_crota2,
    ) = args

    try:
        frame = load_solar_fits(
            local_path,
            flip_north_up=flip_north_up,
            derotate_crota2=derotate_crota2,
            use_sunpy=False,
        )
        image = frame.raw_data.astype(np.float64)
        b0_deg = float(frame.b0_deg)
        l0_deg = float(frame.l0_deg)
        s0_km_per_px = float(frame.s0_km_per_px)
        time_obs = str(frame.meta.get("time_obs", "unknown"))
        site = str(frame.meta.get("site", ""))
        cal_source = str(frame.meta.get("calibration_source", "FITS"))
        is_north_up = bool(frame.meta.get("is_flipped", flip_north_up))
        applied_rot = float(frame.meta.get("applied_rotation_deg", 0.0))

        obs_dt_str = _parse_obs_datetime(time_obs, filename)

        params = cfd.DetectorParams(disk_fraction=max(0.5, min(0.99, float(limb_cutoff_r))))
        det = cfd.detect(image, params)
        cx, cy, r_det = det["geometry"]
        # Prefer calibrated FITS header geometry if sensible
        if frame.rsun_px and frame.rsun_px > 50:
            cx_use = float(frame.xc)
            cy_use = float(frame.yc)
            rsun_use = float(frame.rsun_px)
        else:
            cx_use, cy_use, rsun_use = float(cx), float(cy), float(r_det)

        relative = det["relative"]
        r_map = cfd.radial_distance(image.shape, cx_use, cy_use)
        usable_mask = r_map <= (limb_cutoff_r * rsun_use)
        usable_area_px = int(np.count_nonzero(usable_mask))

        # Foreshortening weight map: 1 / cos(rho), clipped smoothly inside limb cutoff
        r_norm = np.clip(r_map / max(rsun_use, 1.0), 0.0, min(0.995, limb_cutoff_r))
        corr_map = 1.0 / np.sqrt(np.maximum(1e-4, 1.0 - r_norm * r_norm))
        km2_per_px = (s0_km_per_px * s0_km_per_px) if s0_km_per_px > 0 else 0.0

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

        far_mask = usable_mask & (~fil_struct) & (~fil_near) & (~spot_struct) & (~spot_near)
        far_mean_i = _safe_mean(relative, far_mask)

        fil_struct_mean_i = _safe_mean(relative, fil_struct)
        fil_near_mean_i = _safe_mean(relative, fil_near)
        spot_struct_mean_i = _safe_mean(relative, spot_struct)
        spot_near_mean_i = _safe_mean(relative, spot_near)

        fil_area_px = int(np.count_nonzero(fil_struct))
        fil_area_sph_px = float(np.sum(corr_map[fil_struct])) if fil_area_px else 0.0
        fil_area_km2 = fil_area_sph_px * km2_per_px

        spot_area_px = int(np.count_nonzero(spot_struct))
        spot_area_sph_px = float(np.sum(corr_map[spot_struct])) if spot_area_px else 0.0
        spot_area_km2 = spot_area_sph_px * km2_per_px

        fil_near_px = int(np.count_nonzero(fil_near))
        spot_near_px = int(np.count_nonzero(spot_near))
        denom_disk = float(max(1, usable_area_px))

        # Per-feature rows with heliographic latitude/longitude and foreshortening
        feature_rows: List[Dict] = []
        fil_count = 0
        spot_count = 0
        for feat in det["features"]:
            if feat.kind == "filament":
                fil_count += 1
            elif feat.kind == "sunspot":
                spot_count += 1
            else:
                continue

            lat_deg, cmd_deg, lon_deg = _pixel_to_heliographic(
                feat.centroid_x, feat.centroid_y, cx_use, cy_use, rsun_use, b0_deg, l0_deg
            )
            r_over_r = float(math.hypot(feat.centroid_x - cx_use, feat.centroid_y - cy_use) / max(rsun_use, 1.0))
            r_clamped = min(r_over_r, min(0.995, limb_cutoff_r))
            corr_factor = 1.0 / math.sqrt(max(1e-4, 1.0 - r_clamped * r_clamped))
            area_sph = feat.area_px * corr_factor
            area_km2 = area_sph * km2_per_px
            area_mm2 = area_km2 / 1e6

            src_mask = fil_struct if feat.kind == "filament" else spot_struct
            spine_px, tilt_deg = _compute_spine_and_tilt(
                src_mask,
                feat.bbox_x,
                feat.bbox_y,
                feat.bbox_w,
                feat.bbox_h,
                fallback_length_px=feat.length_px,
            )
            spine_mm = (spine_px * s0_km_per_px / 1000.0) if s0_km_per_px > 0 else 0.0

            feature_rows.append({
                "file_id": file_id,
                "filename": filename,
                "obs_datetime": obs_dt_str,
                "feature_id": feat.feature_id,
                "kind": feat.kind,
                "centroid_x": round(feat.centroid_x, 2),
                "centroid_y": round(feat.centroid_y, 2),
                "r_over_R": round(r_over_r, 4),
                "helio_lat_deg": lat_deg,
                "helio_cmd_deg": cmd_deg,
                "helio_lon_deg": lon_deg,
                "area_px": int(feat.area_px),
                "area_sph_corr_px": round(area_sph, 2),
                "area_km2": round(area_km2, 1),
                "area_mm2": round(area_mm2, 3),
                "spine_length_px": round(spine_px, 2),
                "spine_length_mm": round(spine_mm, 3),
                "tilt_angle_deg": tilt_deg,
                "length_px": round(feat.length_px, 2),
                "width_px": round(feat.width_px, 2),
                "elongation": round(feat.elongation, 3),
                "circularity": round(feat.circularity, 3),
                "mean_rel_intensity": round(feat.mean_rel_intensity, 5),
                "min_rel_intensity": round(feat.min_rel_intensity, 5),
                "edge_support": round(feat.edge_support, 4),
            })

        frame_row = {
            "file_id": file_id,
            "filename": filename,
            "drive_rel_path": rel_path,
            "obs_datetime": obs_dt_str,
            "site": site,
            "calibration_source": cal_source,
            "is_north_up": is_north_up,
            "applied_rotation_deg": round(applied_rot, 3),
            "b0_deg": round(b0_deg, 3),
            "l0_deg": round(l0_deg, 3),
            "cx": round(cx_use, 2),
            "cy": round(cy_use, 2),
            "rsun_px": round(rsun_use, 2),
            "s0_km_per_px": round(s0_km_per_px, 3),
            "usable_disk_area_px": usable_area_px,
            "near_threshold_r": near_threshold_r,
            "limb_cutoff_r": limb_cutoff_r,
            "canny_low": round(float(det["canny_low"]), 4),
            "canny_high": round(float(det["canny_high"]), 4),
            "fil_count": fil_count,
            "fil_area_px": fil_area_px,
            "fil_area_sph_px": round(fil_area_sph_px, 2),
            "fil_area_km2": round(fil_area_km2, 1),
            "fil_area_mm2": round(fil_area_km2 / 1e6, 3),
            "fil_near_area_px": fil_near_px,
            "fil_near_frac_of_disk": round(fil_near_px / denom_disk, 6),
            "fil_struct_mean_i": fil_struct_mean_i,
            "fil_near_mean_i": fil_near_mean_i,
            "fil_far_mean_i": far_mean_i,
            "fil_contrast_near_vs_far": _diff_opt(fil_near_mean_i, far_mean_i),
            "fil_contrast_near_vs_struct": _diff_opt(fil_near_mean_i, fil_struct_mean_i),
            "spot_count": spot_count,
            "spot_area_px": spot_area_px,
            "spot_area_sph_px": round(spot_area_sph_px, 2),
            "spot_area_km2": round(spot_area_km2, 1),
            "spot_area_mm2": round(spot_area_km2 / 1e6, 3),
            "spot_near_area_px": spot_near_px,
            "spot_near_frac_of_disk": round(spot_near_px / denom_disk, 6),
            "spot_struct_mean_i": spot_struct_mean_i,
            "spot_near_mean_i": spot_near_mean_i,
            "spot_far_mean_i": far_mean_i,
            "spot_contrast_near_vs_far": _diff_opt(spot_near_mean_i, far_mean_i),
            "spot_contrast_near_vs_struct": _diff_opt(spot_near_mean_i, spot_struct_mean_i),
            "far_area_px": int(np.count_nonzero(far_mask)),
            "far_mean_i": far_mean_i,
        }
        return file_id, filename, rel_path, frame_row, feature_rows, None
    except Exception as exc:
        return file_id, filename, rel_path, None, [], f"{type(exc).__name__}: {exc}"


# --------------------------------------------------------------------------
# Google Drive helpers
# --------------------------------------------------------------------------
def _list_drive_fits_recursive(
    service,
    folder_id: str,
    prefix: str = "",
    log_fn: Optional[Callable[[str], None]] = None,
) -> List[SourceFile]:
    """Recursively list all FITS files under a Google Drive folder."""
    results: List[SourceFile] = []
    page_token: Optional[str] = None
    while True:
        resp = service.files().list(
            q=f"'{folder_id}' in parents and trashed = false",
            spaces="drive",
            fields="nextPageToken, files(id, name, mimeType, size)",
            pageSize=1000,
            pageToken=page_token,
            includeItemsFromAllDrives=True,
            supportsAllDrives=True,
        ).execute()
        for item in resp.get("files", []):
            name = item.get("name", "")
            mime = item.get("mimeType", "")
            rel = f"{prefix}/{name}" if prefix else name
            if mime == "application/vnd.google-apps.folder":
                results.extend(_list_drive_fits_recursive(service, item["id"], rel, log_fn))
            elif name.lower().endswith(_FITS_EXTS):
                results.append(SourceFile(
                    file_id=item["id"],
                    filename=name,
                    rel_path=rel,
                    size_bytes=int(item.get("size", 0) or 0),
                ))
        page_token = resp.get("nextPageToken")
        if not page_token:
            break
    return results


def _download_drive_file(service, file_id: str, dest_path: str) -> None:
    from googleapiclient.http import MediaIoBaseDownload

    req = service.files().get_media(fileId=file_id, supportsAllDrives=True)
    with io.FileIO(dest_path, "wb") as fh:
        downloader = MediaIoBaseDownload(fh, req, chunksize=8 * 1024 * 1024)
        done = False
        while not done:
            _, done = downloader.next_chunk()


def _list_local_fits_recursive(local_dir: str) -> List[SourceFile]:
    out: List[SourceFile] = []
    for root, _, files in os.walk(local_dir):
        for name in sorted(files):
            if name.lower().endswith(_FITS_EXTS):
                full = os.path.join(root, name)
                rel = os.path.relpath(full, local_dir).replace("\\", "/")
                out.append(SourceFile(
                    file_id=f"local::{rel}",
                    filename=name,
                    rel_path=rel,
                    size_bytes=os.path.getsize(full),
                    local_path=full,
                ))
    return out


# --------------------------------------------------------------------------
# CSV checkpoint helpers
# --------------------------------------------------------------------------
def _load_processed_ids(frame_csv: str) -> Set[str]:
    done: Set[str] = set()
    if not os.path.isfile(frame_csv) or os.path.getsize(frame_csv) == 0:
        return done
    with open(frame_csv, "r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            fid = row.get("file_id", "")
            if fid:
                done.add(fid)
    return done


def _ensure_csv_schema(csv_path: str, fieldnames: Sequence[str]) -> None:
    """Upgrade an existing checkpoint CSV in-place if its header differs from `fieldnames`."""
    if not os.path.isfile(csv_path) or os.path.getsize(csv_path) == 0:
        return
    with open(csv_path, "r", encoding="utf-8", newline="") as fh:
        rows_raw = list(csv.reader(fh))
    if not rows_raw:
        return
    header = rows_raw[0]
    target = list(fieldnames)
    if header == target:
        return

    repaired: List[Dict[str, str]] = []
    for raw in rows_raw[1:]:
        if len(raw) == len(target):
            d = dict(zip(target, raw))
        elif len(raw) == len(header):
            d = dict(zip(header, raw))
        else:
            # Best-effort fallback: map against header up to shared length
            d = {col: (raw[i] if i < len(raw) else "") for i, col in enumerate(header)}
        repaired.append({col: d.get(col, "") for col in target})

    tmp_path = csv_path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=target)
        writer.writeheader()
        writer.writerows(repaired)
    os.replace(tmp_path, csv_path)


def _append_rows(csv_path: str, fieldnames: Sequence[str], rows: List[Dict]) -> None:
    if not rows:
        return
    exists = os.path.isfile(csv_path) and os.path.getsize(csv_path) > 0
    if exists:
        _ensure_csv_schema(csv_path, fieldnames)
    with open(csv_path, "a", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        if not exists:
            writer.writeheader()
        writer.writerows(rows)


# --------------------------------------------------------------------------
# Main pipeline runner
# --------------------------------------------------------------------------
def run_pipeline(
    cfg: PipelineConfig,
    log_fn: Optional[Callable[[str], None]] = None,
    progress_fn: Optional[Callable[[int, int, int, int, str], None]] = None,
    stop_event: Optional[threading.Event] = None,
) -> Dict[str, object]:
    """Execute the full pipeline.

    progress_fn(processed_ok, skipped, failed, total, status_text)
    """
    def log(msg: str) -> None:
        if log_fn is not None:
            log_fn(msg)
        else:
            print(msg, flush=True)

    os.makedirs(cfg.local_output_dir, exist_ok=True)
    frame_csv = os.path.join(cfg.local_output_dir, "frame_summary.csv")
    features_csv = os.path.join(cfg.local_output_dir, "features_catalog.csv")
    errors_csv = os.path.join(cfg.local_output_dir, "frame_errors.csv")

    if not cfg.resume:
        for p in (frame_csv, features_csv, errors_csv):
            if os.path.isfile(p):
                os.remove(p)

    # Connect to Google Drive if reading from Drive or uploading results
    drive_sync = None
    drive_service = None
    drive_uploader = None
    if cfg.local_dir is None or cfg.upload_to_drive or cfg.resume_from_drive:
        from retriever.gdrive_sync import RetrieverDriveSync

        log("Connecting to Google Drive...")
        drive_sync = RetrieverDriveSync()
        acct = drive_sync.connect()
        log(f"Connected as: {acct.display_name} <{acct.email}>")
        drive_uploader = drive_sync._uploader
        drive_service = drive_uploader.service

    # Optional: pull existing checkpoint CSV from Drive output folder
    if cfg.resume and cfg.resume_from_drive and drive_service is not None and drive_uploader is not None:
        out_folder_id = drive_sync.resolve_target_folder(cfg.output_folder)
        for fname, local_dest in (("frame_summary.csv", frame_csv), ("features_catalog.csv", features_csv)):
            existing = drive_uploader.find_file_in_folder(fname, out_folder_id)
            if existing and not os.path.isfile(local_dest):
                log(f"Downloading existing checkpoint {fname} from Drive...")
                _download_drive_file(drive_service, existing["id"], local_dest)

    # List input FITS files
    if cfg.local_dir:
        log(f"Scanning local directory: {cfg.local_dir}")
        all_files = _list_local_fits_recursive(cfg.local_dir)
    else:
        assert drive_sync is not None and drive_service is not None
        log(f"Listing FITS files in Drive folder: {cfg.source_folder}")
        src_folder_id = drive_sync.resolve_target_folder(cfg.source_folder)
        all_files = _list_drive_fits_recursive(drive_service, src_folder_id, log_fn=log)

    all_files.sort(key=lambda f: f.rel_path)
    total_found = len(all_files)
    log(f"Found {total_found} FITS file(s).")

    processed_ids = _load_processed_ids(frame_csv) if cfg.resume else set()
    pending: List[SourceFile] = []
    skipped = 0
    for sf in all_files:
        if sf.file_id in processed_ids:
            skipped += 1
        else:
            pending.append(sf)

    if cfg.limit and cfg.limit > 0:
        pending = pending[:cfg.limit]

    total_to_handle = skipped + len(pending)
    log(f"Resume state: {skipped} already processed (skipped), {len(pending)} queued.")

    processed_ok = 0
    failed = 0
    if progress_fn:
        progress_fn(processed_ok, skipped, failed, total_to_handle, "Starting batches...")

    use_temp_dir = cfg.local_dir is None
    temp_root = None
    if use_temp_dir:
        if cfg.temp_dir:
            os.makedirs(cfg.temp_dir, exist_ok=True)
            temp_root = cfg.temp_dir
        else:
            temp_root = tempfile.mkdtemp(prefix="solar_cycle_fits_")

    t_start = time.time()
    workers = max(1, int(cfg.workers))
    batch_size = max(1, int(cfg.batch_size))

    try:
        for b_start in range(0, len(pending), batch_size):
            if stop_event is not None and stop_event.is_set():
                log("Stop requested by user; halting before next batch.")
                break

            batch = pending[b_start:b_start + batch_size]
            worker_tasks: List[Tuple] = []
            temp_paths: List[str] = []

            # Download step (serialized for thread-safety with Drive API)
            for sf in batch:
                if stop_event is not None and stop_event.is_set():
                    break
                if sf.local_path is not None:
                    local_path = sf.local_path
                else:
                    assert temp_root is not None and drive_service is not None
                    safe_name = re.sub(r"[^A-Za-z0-9._-]", "_", sf.filename)
                    local_path = os.path.join(temp_root, f"{sf.file_id[:12]}_{safe_name}")
                    try:
                        log(f"Downloading [{b_start + len(worker_tasks) + 1}/{len(pending)}]: {sf.rel_path}")
                        _download_drive_file(drive_service, sf.file_id, local_path)
                        temp_paths.append(local_path)
                    except Exception as exc:
                        failed += 1
                        err_msg = f"DownloadError: {exc}"
                        log(f"  [ERROR] {sf.rel_path}: {err_msg}")
                        _append_rows(errors_csv, ERROR_FIELDNAMES, [{
                            "file_id": sf.file_id,
                            "filename": sf.filename,
                            "drive_rel_path": sf.rel_path,
                            "error": err_msg,
                            "timestamp": dt.datetime.now().isoformat(),
                        }])
                        continue

                worker_tasks.append((
                    sf.file_id,
                    sf.filename,
                    sf.rel_path,
                    local_path,
                    cfg.near_threshold_r,
                    cfg.limb_cutoff_r,
                    cfg.flip_north_up,
                    cfg.derotate_crota2,
                ))

            # CPU processing step
            frame_rows: List[Dict] = []
            feature_rows: List[Dict] = []
            error_rows: List[Dict] = []

            if workers > 1 and len(worker_tasks) > 1:
                with ProcessPoolExecutor(max_workers=workers) as pool:
                    futures = [pool.submit(analyze_single_fits_worker, task) for task in worker_tasks]
                    for fut in as_completed(futures):
                        fid, fname, rpath, frow, feats, err = fut.result()
                        if err:
                            failed += 1
                            log(f"  [ERROR] {rpath}: {err}")
                            error_rows.append({
                                "file_id": fid,
                                "filename": fname,
                                "drive_rel_path": rpath,
                                "error": err,
                                "timestamp": dt.datetime.now().isoformat(),
                            })
                        else:
                            processed_ok += 1
                            assert frow is not None
                            frame_rows.append(frow)
                            feature_rows.extend(feats)
                            log(
                                f"  [OK] {fname} | {frow['obs_datetime'] or 'no-date'} | "
                                f"fil={frow['fil_count']} spot={frow['spot_count']}"
                            )
            else:
                for task in worker_tasks:
                    fid, fname, rpath, frow, feats, err = analyze_single_fits_worker(task)
                    if err:
                        failed += 1
                        log(f"  [ERROR] {rpath}: {err}")
                        error_rows.append({
                            "file_id": fid,
                            "filename": fname,
                            "drive_rel_path": rpath,
                            "error": err,
                            "timestamp": dt.datetime.now().isoformat(),
                        })
                    else:
                        processed_ok += 1
                        assert frow is not None
                        frame_rows.append(frow)
                        feature_rows.extend(feats)
                        log(
                            f"  [OK] {fname} | {frow['obs_datetime'] or 'no-date'} | "
                            f"fil={frow['fil_count']} spot={frow['spot_count']}"
                        )

            # Immediately delete temp FITS files to conserve disk space
            for tp in temp_paths:
                try:
                    if os.path.isfile(tp):
                        os.remove(tp)
                except OSError:
                    pass

            # Flush incremental checkpoint
            _append_rows(frame_csv, FRAME_FIELDNAMES, frame_rows)
            _append_rows(features_csv, FEATURE_FIELDNAMES, feature_rows)
            _append_rows(errors_csv, ERROR_FIELDNAMES, error_rows)

            if progress_fn:
                elapsed = time.time() - t_start
                progress_fn(
                    processed_ok, skipped, failed, total_to_handle,
                    f"Elapsed {elapsed:.1f}s | batch {b_start + len(batch)}/{len(pending)}"
                )
    finally:
        # Clean up auto-created temp dir if empty/temporary
        if use_temp_dir and not cfg.temp_dir and temp_root and os.path.isdir(temp_root):
            shutil.rmtree(temp_root, ignore_errors=True)

    # Generate statistical CSV & 7 Hao-style PNG charts
    outputs: Dict[str, str] = {}
    if os.path.isfile(frame_csv) and os.path.getsize(frame_csv) > 0:
        _ensure_csv_schema(frame_csv, FRAME_FIELDNAMES)
        _ensure_csv_schema(features_csv, FEATURE_FIELDNAMES)
        log("Generating monthly aggregates and 7 Hao-style PNG charts...")
        outputs = scs.generate_all_stats_and_plots(frame_csv, features_csv, cfg.local_output_dir)
        for key, path in outputs.items():
            log(f"  Saved {key}: {path}")
    else:
        log("No processed frame data found; skipping chart generation.")

    # Upload results to Google Drive
    uploaded: List[str] = []
    deleted_local: List[str] = []
    if cfg.upload_to_drive and drive_uploader is not None and drive_sync is not None:
        to_upload: List[str] = []
        for p in (frame_csv, features_csv, errors_csv):
            if os.path.isfile(p) and os.path.getsize(p) > 0:
                to_upload.append(p)
        for p in outputs.values():
            if os.path.isfile(p):
                to_upload.append(p)

        if to_upload:
            log(f"Uploading {len(to_upload)} output file(s) to Google Drive: {cfg.output_folder}")
            out_folder_id = drive_sync.resolve_target_folder(cfg.output_folder)
            for local_file in to_upload:
                try:
                    drive_uploader.upload_single_file(local_file, out_folder_id, overwrite=True)
                    base_name = os.path.basename(local_file)
                    uploaded.append(base_name)
                    log(f"  [UPLOADED] {base_name}")
                    if cfg.delete_local_after_upload:
                        try:
                            os.remove(local_file)
                            deleted_local.append(base_name)
                            log(f"  [DELETED LOCAL] {base_name}")
                        except OSError as del_exc:
                            log(f"  [DELETE WARN] {base_name}: {del_exc}")
                except Exception as exc:
                    log(f"  [UPLOAD ERROR] {os.path.basename(local_file)}: {exc}")

    elapsed_total = time.time() - t_start
    summary = {
        "total_found": total_found,
        "processed_ok": processed_ok,
        "skipped": skipped,
        "failed": failed,
        "elapsed_sec": round(elapsed_total, 2),
        "local_output_dir": cfg.local_output_dir,
        "frame_csv": frame_csv,
        "features_csv": features_csv,
        "errors_csv": errors_csv,
        "outputs": outputs,
        "uploaded": uploaded,
        "deleted_local": deleted_local,
        "stopped_early": bool(stop_event is not None and stop_event.is_set()),
    }
    log(
        f"Done in {elapsed_total:.1f}s — OK: {processed_ok}, Skipped: {skipped}, "
        f"Failed: {failed}, Uploaded: {len(uploaded)}, Deleted local: {len(deleted_local)}."
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Canny edge detection over solar-cycle FITS from Google Drive and upload statistical charts."
    )
    parser.add_argument("--source-folder", default="專題/原始檔", help="Drive folder path, URL, or Folder ID")
    parser.add_argument("--output-folder", default="專題/Canny統計分析", help="Drive output folder path, URL, or ID")
    parser.add_argument(
        "--local-output-dir",
        default=os.path.join(_PROJECT_ROOT, "outputs", "solar_cycle"),
        help="Local folder for checkpoint CSVs & PNG charts",
    )
    parser.add_argument("--temp-dir", default=None, help="Optional temp dir for FITS downloads")
    parser.add_argument("--local-dir", default=None, help="Optional local FITS directory (bypass Drive download)")
    parser.add_argument("--near-r", type=float, default=0.05, help="Near-region distance threshold in fraction of R_sun")
    parser.add_argument("--limb-r", type=float, default=0.92, help="Usable solar disk cutoff in fraction of R_sun")
    parser.add_argument("--no-flip-north", action="store_true", help="Disable Solar North-up flipud")
    parser.add_argument("--no-derotate", action="store_true", help="Disable CROTA2 roll de-rotation")
    parser.add_argument("--workers", type=int, default=max(1, min(4, (os.cpu_count() or 2) - 1)), help="Parallel CPU workers")
    parser.add_argument("--batch-size", type=int, default=4, help="Files downloaded & processed per batch")
    parser.add_argument("--limit", type=int, default=0, help="Max new files to process (0 = all)")
    parser.add_argument("--no-resume", action="store_true", help="Start fresh instead of resuming from frame_summary.csv")
    parser.add_argument("--resume-from-drive", action="store_true", help="Pull existing checkpoint CSVs from Drive if missing locally")
    parser.add_argument("--no-upload", action="store_true", help="Skip uploading CSVs and charts to Google Drive")
    parser.add_argument(
        "--delete-local-after-upload",
        action="store_true",
        help="Delete each local output CSV/PNG after it uploads successfully to Google Drive",
    )
    args = parser.parse_args()

    cfg = PipelineConfig(
        source_folder=args.source_folder,
        output_folder=args.output_folder,
        local_output_dir=args.local_output_dir,
        temp_dir=args.temp_dir,
        local_dir=args.local_dir,
        near_threshold_r=args.near_r,
        limb_cutoff_r=args.limb_r,
        flip_north_up=not args.no_flip_north,
        derotate_crota2=not args.no_derotate,
        workers=args.workers,
        batch_size=args.batch_size,
        limit=args.limit,
        resume=not args.no_resume,
        upload_to_drive=not args.no_upload,
        delete_local_after_upload=args.delete_local_after_upload,
        resume_from_drive=args.resume_from_drive,
    )
    run_pipeline(cfg)


if __name__ == "__main__":
    main()
