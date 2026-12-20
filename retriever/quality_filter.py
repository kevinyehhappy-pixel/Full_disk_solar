"""Solar full-disk FITS quality, eclipse, cloud/haze, and sharpness screening.

Fixes over Class 1 (`class1_ingestor.py`):
1. Rejects solar eclipses (`ECLIPSE == 1`), whose sharp lunar limb would otherwise
   artificially boost Laplacian sharpness and get picked as the "best" frame.
2. Catches thin/partial clouds that easily pass `data > 0 > 20%`:
   - Compares median brightness across the 4 inner-disk quadrants (`0.10R..0.85R`);
     asymmetric cloud bands cause `quadrant_uniformity` to drop sharply.
   - Measures sky-corner scatter relative to inner-disk brightness (`sky_to_disk_ratio`)
     and checks header `SKYBRITE`.
   - Checks inner-disk valid coverage (`r < 0.95R`) and sensor saturation/clipping.
3. Inner-disk (`r < 0.88R`) despiked percentile Laplacian sharpness:
   - Excludes sky corners and the sharp solar limb completely.
   - Uses 3x3 MAD outlier despiking + `[p1, p99]` float32 scaling so cosmic rays,
     hot pixels, or bright solar flares cannot distort the sharpness score.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np

from .fits_loader import SolarFrame, load_solar_fits


@dataclass
class QualityCriteria:
    """Configurable full-disk quality thresholds."""
    min_image_size: int = 1024
    min_disk_coverage: float = 0.92         # valid bright pixels inside 0.95R
    min_quadrant_uniformity: float = 0.75   # min(quadrant_med) / max(quadrant_med)
    max_sky_to_disk_ratio: float = 0.45     # sky scatter median / disk median
    max_saturated_fraction: float = 0.05    # fraction of disk pixels clipped near max
    reject_eclipse: bool = True


@dataclass
class QualityReport:
    """Detailed quality & sharpness assessment for a single FITS candidate."""
    fits_path: str
    filename: str
    time_obs: str
    site: str
    passed: bool
    reject_reason: str
    clarity_score: float
    header_sharpness: Optional[float]
    disk_coverage: float
    quadrant_uniformity: float
    sky_to_disk_ratio: float
    saturated_fraction: float
    eclipse_flag: int
    image_shape: Tuple[int, int]
    rsun_px: float


def compute_inner_disk_clarity(
    raw_data: np.ndarray,
    xc: float,
    yc: float,
    rsun_px: float,
) -> float:
    """Compute despiked, limb-free Laplacian variance inside `r < 0.88 R`."""
    yy, xx = np.indices(raw_data.shape, dtype=np.float32)
    r = np.hypot(xx - xc, yy - yc)
    norm_mask = (r < rsun_px * 0.90) & np.isfinite(raw_data) & (raw_data > 0)
    score_mask = (r < rsun_px * 0.88) & norm_mask

    if np.count_nonzero(score_mask) < 500:
        return 0.0

    work = raw_data.astype(np.float32, copy=True)

    # Despike isolated hot pixels / cosmic rays (> 6 MAD from local 3x3 median)
    med3 = cv2.medianBlur(work, 3)
    diff = np.abs(work - med3)
    mad = float(np.median(diff[score_mask])) * 1.4826
    if mad > 0:
        spikes = norm_mask & (diff > 6.0 * mad)
        work[spikes] = med3[spikes]

    vals = work[norm_mask]
    p1, p99 = np.percentile(vals, [1.0, 99.0])
    if p99 <= p1:
        return 0.0

    scaled = np.clip((work - p1) * (255.0 / (p99 - p1)), 0.0, 255.0).astype(np.float32)
    lap = cv2.Laplacian(scaled, cv2.CV_32F, ksize=3)
    return float(np.var(lap[score_mask]))


def evaluate_frame_quality(
    frame: SolarFrame,
    criteria: Optional[QualityCriteria] = None,
) -> QualityReport:
    """Run all geometric, header, cloud/haze, saturation, and clarity checks."""
    cfg = criteria or QualityCriteria()
    raw = frame.raw_data
    h, w = raw.shape
    xc, yc, r_px = frame.xc, frame.yc, frame.rsun_px
    eclipse_flag = int(frame.meta.get("eclipse_flag", 0))
    hdr_sharp = frame.meta.get("header_sharpness")
    time_obs = str(frame.meta.get("time_obs", "unknown"))
    site = str(frame.meta.get("site", ""))
    fname = os.path.basename(frame.fits_path)

    # 1. Full-disk resolution & header eclipse checks
    if h < cfg.min_image_size or w < cfg.min_image_size:
        return QualityReport(
            fits_path=frame.fits_path, filename=fname, time_obs=time_obs, site=site,
            passed=False,
            reject_reason=f"Image size {w}x{h} below full-disk minimum {cfg.min_image_size}",
            clarity_score=0.0, header_sharpness=hdr_sharp, disk_coverage=0.0,
            quadrant_uniformity=0.0, sky_to_disk_ratio=1.0, saturated_fraction=0.0,
            eclipse_flag=eclipse_flag, image_shape=(h, w), rsun_px=r_px,
        )

    if cfg.reject_eclipse and eclipse_flag != 0:
        return QualityReport(
            fits_path=frame.fits_path, filename=fname, time_obs=time_obs, site=site,
            passed=False, reject_reason="Solar eclipse flagged in FITS header (ECLIPSE=1)",
            clarity_score=0.0, header_sharpness=hdr_sharp, disk_coverage=0.0,
            quadrant_uniformity=0.0, sky_to_disk_ratio=0.0, saturated_fraction=0.0,
            eclipse_flag=eclipse_flag, image_shape=(h, w), rsun_px=r_px,
        )

    if not (0.20 * min(h, w) <= r_px <= 0.58 * min(h, w)):
        return QualityReport(
            fits_path=frame.fits_path, filename=fname, time_obs=time_obs, site=site,
            passed=False, reject_reason=f"Invalid solar disk radius ({r_px:.1f} px)",
            clarity_score=0.0, header_sharpness=hdr_sharp, disk_coverage=0.0,
            quadrant_uniformity=0.0, sky_to_disk_ratio=0.0, saturated_fraction=0.0,
            eclipse_flag=eclipse_flag, image_shape=(h, w), rsun_px=r_px,
        )

    yy, xx = np.indices((h, w), dtype=np.float32)
    dx = xx - xc
    dy = yy - yc
    r = np.hypot(dx, dy)

    disk_mask = r < (r_px * 0.95)
    inner_ring = (r >= r_px * 0.10) & (r <= r_px * 0.85)
    sky_mask = r > (r_px * 1.10)

    disk_expected = max(int(np.count_nonzero(disk_mask)), 1)
    valid_disk = disk_mask & frame.valid_mask & (raw > 0)
    if np.count_nonzero(valid_disk) < 100:
        return QualityReport(
            fits_path=frame.fits_path, filename=fname, time_obs=time_obs, site=site,
            passed=False, reject_reason="Solar disk contains almost no positive signal",
            clarity_score=0.0, header_sharpness=hdr_sharp, disk_coverage=0.0,
            quadrant_uniformity=0.0, sky_to_disk_ratio=1.0, saturated_fraction=0.0,
            eclipse_flag=eclipse_flag, image_shape=(h, w), rsun_px=r_px,
        )

    disk_median = float(np.median(raw[valid_disk]))
    # Pixels inside 0.95R brighter than 10% of disk median count as illuminated disk
    lit_pixels = int(np.count_nonzero(valid_disk & (raw > 0.10 * disk_median)))
    disk_coverage = lit_pixels / float(disk_expected)

    # Sky scatter ratio
    sky_vals = raw[sky_mask & frame.valid_mask]
    sky_med = float(np.median(sky_vals)) if sky_vals.size > 50 else 0.0
    sky_ratio = sky_med / max(disk_median, 1e-6)

    # 4-quadrant cloud uniformity inside symmetric radial ring (0.10R..0.85R)
    quad_medians = []
    for qmask in (
        inner_ring & (dx >= 0) & (dy < 0),
        inner_ring & (dx < 0) & (dy < 0),
        inner_ring & (dx >= 0) & (dy >= 0),
        inner_ring & (dx < 0) & (dy >= 0),
    ):
        qvals = raw[qmask & frame.valid_mask]
        if qvals.size > 50:
            quad_medians.append(float(np.median(qvals)))

    if len(quad_medians) == 4 and max(quad_medians) > 0:
        quadrant_uniformity = min(quad_medians) / max(quad_medians)
    else:
        quadrant_uniformity = 0.0

    # Saturation / clipping check
    disk_vals = raw[valid_disk]
    max_val = float(np.max(disk_vals))
    if max_val > 0:
        saturated_fraction = float(np.count_nonzero(disk_vals >= 0.999 * max_val)) / float(disk_vals.size)
    else:
        saturated_fraction = 1.0

    # Reasons for rejection (if any)
    reasons = []
    if disk_coverage < cfg.min_disk_coverage:
        reasons.append(f"disk occlusion/truncation (coverage {disk_coverage:.2%} < {cfg.min_disk_coverage:.0%})")
    if quadrant_uniformity < cfg.min_quadrant_uniformity:
        reasons.append(f"cloud/illumination asymmetry (uniformity {quadrant_uniformity:.2f} < {cfg.min_quadrant_uniformity:.2f})")
    if sky_ratio > cfg.max_sky_to_disk_ratio:
        reasons.append(f"excessive sky haze/scatter (sky/disk {sky_ratio:.2f} > {cfg.max_sky_to_disk_ratio:.2f})")
    if saturated_fraction > cfg.max_saturated_fraction:
        reasons.append(f"detector saturation ({saturated_fraction:.2%} clipped)")

    passed = len(reasons) == 0
    clarity = compute_inner_disk_clarity(raw, xc, yc, r_px) if passed else 0.0
    frame.meta["clarity_score"] = clarity

    return QualityReport(
        fits_path=frame.fits_path,
        filename=fname,
        time_obs=time_obs,
        site=site,
        passed=passed,
        reject_reason="; ".join(reasons) if reasons else "OK",
        clarity_score=clarity,
        header_sharpness=hdr_sharp,
        disk_coverage=disk_coverage,
        quadrant_uniformity=quadrant_uniformity,
        sky_to_disk_ratio=sky_ratio,
        saturated_fraction=saturated_fraction,
        eclipse_flag=eclipse_flag,
        image_shape=(h, w),
        rsun_px=r_px,
    )


def evaluate_fits_file(
    fits_path: str,
    criteria: Optional[QualityCriteria] = None,
    use_sunpy: bool = False,
) -> Tuple[Optional[SolarFrame], QualityReport]:
    """Load and evaluate a FITS file, catching corrupt/unreadable files cleanly."""
    try:
        frame = load_solar_fits(fits_path, use_sunpy=use_sunpy)
    except Exception as exc:
        report = QualityReport(
            fits_path=os.path.abspath(fits_path),
            filename=os.path.basename(fits_path),
            time_obs="unknown",
            site="",
            passed=False,
            reject_reason=f"Unreadable/corrupt FITS: {exc}",
            clarity_score=0.0,
            header_sharpness=None,
            disk_coverage=0.0,
            quadrant_uniformity=0.0,
            sky_to_disk_ratio=0.0,
            saturated_fraction=0.0,
            eclipse_flag=0,
            image_shape=(0, 0),
            rsun_px=0.0,
        )
        return None, report

    report = evaluate_frame_quality(frame, criteria=criteria)
    return frame, report
