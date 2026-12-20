"""Batch solar-cycle CLAHE + Structure Tensor coherence pipeline.

Reads FITS files from Google Drive (or a local directory), applies Class 1/2
preprocessing (North-up flip + min-max uint8, NO limb-darkening flattening),
runs CLAHE + Gaussian blur, computes 32px overlapping structure tensor coherence
(50% overlap, tangent angle +pi/2), classifies each patch into Canny-derived
structure / near-structure / quiet-sun zones, and computes top-5% / bottom-5%
coherence statistics (rate within zone & share of all extreme-coherence patches)
following `coherence_range_scatter_gui.py`.

Outputs (saved locally and optionally uploaded to Google Drive):
    frame_coherence_summary.csv     one row per frame (resume checkpoint)
    region_coherence_statistics.csv one row per frame x zone
    aggregate_region_coherence.csv  pooled + frame-averaged zone summary
    01_high_coherence_rate_by_zone.png
    02_high_coherence_share_by_zone.png
    03_low_coherence_rate_and_share.png
    04_coherence_distribution_by_zone.png
    05_coherence_near_region_timeseries.png

Usage (CLI)
-----------
    python coherence_drive_pipeline.py ^
        --source-folder "專題/原始檔" ^
        --output-folder "專題/Coherence統計分析" ^
        --local-output-dir "./coherence_output" ^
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
_PROJECT_ROOT = os.path.dirname(os.path.dirname(_SCRIPT_DIR))
_DRIVE_DIR = os.path.join(_PROJECT_ROOT, "drive")
for _p in (_SCRIPT_DIR, _PROJECT_ROOT, _DRIVE_DIR):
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
    disk_margin_ratio: float = 0.92,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized-ish Class 3 structure tensor over overlapping square patches.

    Returns (xs_center, ys_center, coherences, theta_deg) for all patches whose
    centers lie inside `disk_margin_ratio * rsun_px`.
    Uses tangent orientation (`0.5 * atan2(2*Jxy, Jxx-Jyy) + pi/2`).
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

    theta_rad = 0.5 * np.arctan2(2.0 * jxy, jxx - jyy) + (np.pi / 2.0)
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
        c_x, c_y, coh, _ = _compute_patch_coherences_and_angles(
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
    local_output_dir: str = "./coherence_output",
    local_dir: str = "",
    clip_limit: float = 3.0,
    tile_grid_size: int = 8,
    patch_size: int = 32,
    stride: int = 16,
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
    frame_csv = os.path.join(local_output_dir, "frame_coherence_summary.csv")
    region_csv = os.path.join(local_output_dir, "region_coherence_statistics.csv")

    sync = None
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
        src_folder_id = sync.resolve_folder(source_folder, create_if_missing=False)
        src_files = scdp._list_drive_fits_recursive(sync.service, src_folder_id, log_fn=log)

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
                        scdp._download_drive_file(sync.service, sf.file_id, dest)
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
        out_folder_id = sync.resolve_folder(output_folder, create_if_missing=True)
        log(f"[UPLOAD] Uploading {len(outputs)} file(s) to Drive: {output_folder}")
        for name, path in outputs.items():
            if not os.path.isfile(path):
                continue
            try:
                sync.upload_single_file(path, out_folder_id)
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


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Batch CLAHE + Structure Tensor coherence pipeline.")
    p.add_argument("--source-folder", default="", help="Google Drive source folder (path, URL, or ID).")
    p.add_argument("--output-folder", default="", help="Google Drive output folder (path, URL, or ID).")
    p.add_argument("--local-dir", default="", help="Optional local directory of FITS files (bypasses Drive download).")
    p.add_argument("--local-output-dir", default="./coherence_output", help="Local output directory for CSVs and PNGs.")
    p.add_argument("--clip-limit", type=float, default=3.0, help="CLAHE clipLimit (default 3.0).")
    p.add_argument("--tile-grid", type=int, default=8, help="CLAHE tileGridSize (default 8).")
    p.add_argument("--patch-size", type=int, default=32, help="Structure tensor patch size in px (default 32).")
    p.add_argument("--stride", type=int, default=16, help="Patch stride in px (default 16, 50% overlap).")
    p.add_argument("--disk-margin", type=float, default=0.92, help="Valid disk radius fraction (default 0.92).")
    p.add_argument("--near-radius", type=float, default=0.05, help="Near-structure distance as fraction of R (default 0.05).")
    p.add_argument("--top-percent", type=float, default=5.0, help="High-coherence percentile threshold (default 5.0).")
    p.add_argument("--bottom-percent", type=float, default=5.0, help="Low-coherence percentile threshold (default 5.0).")
    p.add_argument("--batch-size", type=int, default=10, help="Download/process batch size (default 10).")
    p.add_argument("--workers", type=int, default=2, help="Parallel CPU workers (default 2).")
    p.add_argument("--limit", type=int, default=0, help="Optional max number of FITS files (0 = all).")
    p.add_argument("--no-resume", action="store_true", help="Do not skip already-processed file_ids.")
    p.add_argument("--no-upload", action="store_true", help="Skip uploading outputs to Google Drive.")
    p.add_argument("--delete-local-after-upload", action="store_true", help="Delete each local output file after verified upload.")
    return p.parse_args()


if __name__ == "__main__":
    a = _parse_args()
    run_coherence_pipeline(
        source_folder=a.source_folder,
        output_folder=a.output_folder,
        local_output_dir=a.local_output_dir,
        local_dir=a.local_dir,
        clip_limit=a.clip_limit,
        tile_grid_size=a.tile_grid,
        patch_size=a.patch_size,
        stride=a.stride,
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
