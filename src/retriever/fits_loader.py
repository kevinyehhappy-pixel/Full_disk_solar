"""Scientific FITS loading, WCS/GONG header parsing, NaN repair, and normalization.

Fixes over Class 1 (`class1_ingestor.py`) & Class 2/3 data-reading traps:
1. Accurate header parsing with GONG-aware fallbacks:
   - Reads `cdelt1` / `cdelt2` from SunPy `scale` or `SOLAR-R / RADIUS`
     (`~1.0558 arcsec/px` on GONG instead of silently defaulting to `1.0`).
   - Unit-aware `rsun_px`: never confuses `RSUN_OBS` / `SOLAR-R` (arcsec, ~950")
     with pixel radius (`RADIUS`, ~900 px).
   - Reads `b0_deg` from SunPy `observer_coordinate.lat` with fallback to GONG's
     `SOLAR-B0` (plus `B0HG`, `HGLT_OBS`, `CRLT_OBS`).
   - Extracts `l0_deg` (`SOLAR-L0`), `p_angle_deg` (`SOLAR-P`/`CROTA2`),
     `site` (`SITENAME`), `eclipse_flag` (`ECLIPSE`), `sky_brightness` (`SKYBRITE`),
     and `header_sharpness` (`SHARPNSS`).
2. Preserves physical brightness data:
   - `raw_data` (`float32`): NaN/negative bad pixels inside the disk are repaired
     with a local 5x5 median rather than zero-filled (avoiding fake black spots),
     and `valid_mask` records true finite pixels.
   - `flat_data` (`float32`): limb-darkening-corrected relative intensity
     (`I / I_quiet ~= 1.0`) so latitude-vs-intensity measurements are not biased
     by limb darkening or flare dynamic-range changes.
   - `gray_u8` (`uint8`): normalized with robust inner-disk percentiles
     (`0.5%`–`99.5%`) rather than global min-max, so a bright flare or hot pixel
     cannot crush quiet-Sun and filament contrast.
3. Exact spherical geometry helpers:
   - Provides `area_foreshortening_factor(x, y)` using the exact `1 / cos(rho)`
     formula instead of the `1 / (cos_lat * cos_lon)` approximation (which has up
     to +25% / -16% N/S bias when `B0 != 0`).
   - Explicitly documents and computes Stonyhurst coordinates (`+lon` = Solar West
     = right in standard North-up images; Solar East = left).
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple

from astropy.io import fits
import astropy.units as u
import cv2
import numpy as np


R_SUN_KM_IAU = 695700.0


def _float_or_none(value: Any) -> Optional[float]:
    if value is None:
        return None
    try:
        f = float(value)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def _find_2d_image_hdu(hdus) -> Tuple[int, Any]:
    for idx, hdu in enumerate(hdus):
        data = getattr(hdu, "data", None)
        if data is not None and getattr(data, "ndim", 0) == 2:
            return idx, hdu
    raise ValueError("No 2-D image HDU found in FITS file.")


def _fit_disk_from_image(data: np.ndarray) -> Tuple[float, float, float]:
    """Otsu + contour disk fit fallback when FITS WCS headers are absent."""
    finite = data[np.isfinite(data) & (data > 0)]
    if finite.size < 100:
        h, w = data.shape
        return w / 2.0, h / 2.0, 0.44 * min(h, w)
    lo, hi = np.percentile(finite, [1.0, 99.5])
    if hi <= lo:
        hi = lo + 1.0
    u8 = np.clip((np.nan_to_num(data, nan=lo) - lo) * 255.0 / (hi - lo), 0, 255).astype(np.uint8)
    u8 = cv2.GaussianBlur(u8, (0, 0), 3.0)
    _, binary = cv2.threshold(u8, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    binary = cv2.morphologyEx(
        binary, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    )
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        h, w = data.shape
        return w / 2.0, h / 2.0, 0.44 * min(h, w)
    disk = max(contours, key=cv2.contourArea)
    if len(disk) >= 5:
        (cx, cy), (a, b), _ = cv2.fitEllipse(disk)
        return float(cx), float(cy), float(0.25 * (a + b))
    (cx, cy), radius = cv2.minEnclosingCircle(disk)
    return float(cx), float(cy), float(radius)


def _extract_roll_angle_from_wcs(
    header: Any,
    cdelt1: float,
    cdelt2: float,
) -> Optional[float]:
    """Extract WCS image roll angle (CROTA2 equivalent, deg) with PC/CD fallbacks.

    Follows FITS WCS (Calabretta & Greisen 2002; Thompson 2006) where:
        PC = [[cos(rho), -(CDELT2/CDELT1)*sin(rho)],
              [(CDELT1/CDELT2)*sin(rho),  cos(rho)]]
    Note: `SOLAR-P` on NSO/GONG headers is the ephemeris heliographic P0 angle on
    already North-up images, NOT a camera roll error, so it is kept separate.
    """
    crota2 = _float_or_none(header.get("CROTA2"))
    if crota2 is None:
        crota2 = _float_or_none(header.get("CROTA"))
    if crota2 is not None:
        return float(crota2)

    # Standard FITS WCS PCi_j matrix decomposition
    pc1_1 = _float_or_none(header.get("PC1_1"))
    pc1_2 = _float_or_none(header.get("PC1_2"))
    pc2_1 = _float_or_none(header.get("PC2_1"))
    pc2_2 = _float_or_none(header.get("PC2_2"))

    c1 = abs(float(cdelt1)) if cdelt1 and cdelt1 != 0 else 1.0
    c2 = abs(float(cdelt2)) if cdelt2 and cdelt2 != 0 else c1
    ratio = c2 / c1 if c1 > 0 else 1.0

    if pc1_1 is not None and pc1_2 is not None and pc2_1 is not None and pc2_2 is not None:
        sin_rho = 0.5 * (pc2_1 * ratio - pc1_2 / ratio)
        cos_rho = 0.5 * (pc1_1 + pc2_2)
        if math.hypot(sin_rho, cos_rho) > 1e-9:
            return float(math.degrees(math.atan2(sin_rho, cos_rho)))
    elif pc1_1 is not None and pc2_1 is not None:
        if math.hypot(pc2_1 * ratio, pc1_1) > 1e-9:
            return float(math.degrees(math.atan2(pc2_1 * ratio, pc1_1)))
    elif pc2_2 is not None and pc1_2 is not None:
        if math.hypot(-pc1_2 / ratio, pc2_2) > 1e-9:
            return float(math.degrees(math.atan2(-pc1_2 / ratio, pc2_2)))

    # Fallback for CDi_j WCS headers (CD = diag(CDELT) @ PC)
    cd1_1 = _float_or_none(header.get("CD1_1"))
    cd1_2 = _float_or_none(header.get("CD1_2"))
    cd2_1 = _float_or_none(header.get("CD2_1"))
    cd2_2 = _float_or_none(header.get("CD2_2"))
    if cd1_1 is not None and cd2_1 is not None:
        col1_norm = math.hypot(cd1_1, cd2_1)
        if col1_norm > 1e-9:
            if cd1_2 is not None and cd2_2 is not None:
                col2_norm = math.hypot(cd1_2, cd2_2)
                if col2_norm > 1e-9:
                    sin_rho = 0.5 * (cd2_1 / col1_norm - cd1_2 / col2_norm)
                    cos_rho = 0.5 * (cd1_1 / col1_norm + cd2_2 / col2_norm)
                    return float(math.degrees(math.atan2(sin_rho, cos_rho)))
            return float(math.degrees(math.atan2(cd2_1, cd1_1)))

    return None


def parse_header_geometry(
    header: Any,
    shape: Tuple[int, int],
    sunpy_map: Optional[Any] = None,
) -> Dict[str, Any]:
    """Extract calibrated solar geometry from SunPy Map + FITS header fallbacks."""
    h, w = shape

    # 1. Pixel scale (arcsec / px)
    cdelt1 = None
    cdelt2 = None
    if sunpy_map is not None:
        try:
            cdelt1 = abs(float(sunpy_map.scale[0].to_value(u.arcsec / u.pix)))
            cdelt2 = abs(float(sunpy_map.scale[1].to_value(u.arcsec / u.pix)))
        except Exception:
            pass

    if cdelt1 is None or cdelt1 <= 0:
        c1 = _float_or_none(header.get("CDELT1"))
        c2 = _float_or_none(header.get("CDELT2"))
        cunit = str(header.get("CUNIT1", "arcsec")).strip().lower()
        if c1 is not None and c1 != 0:
            factor = 3600.0 if cunit in ("deg", "degree", "degrees") else 1.0
            cdelt1 = abs(c1) * factor
            cdelt2 = abs(c2) * factor if (c2 is not None and c2 != 0) else cdelt1

    # GONG-specific pixel scale fallback: SOLAR-R (arcsec) / RADIUS (px)
    hdr_radius_px = (
        _float_or_none(header.get("RADIUS"))
        or _float_or_none(header.get("R_SUN"))
        or _float_or_none(header.get("RSUN_PIX"))
        or _float_or_none(header.get("FNDLMBMA"))
    )
    hdr_rsun_arcsec = (
        _float_or_none(header.get("SOLAR-R"))
        or _float_or_none(header.get("RSUN_OBS"))
    )
    if (cdelt1 is None or cdelt1 <= 0) and hdr_rsun_arcsec and hdr_radius_px and hdr_radius_px > 0:
        cdelt1 = hdr_rsun_arcsec / hdr_radius_px
        cdelt2 = cdelt1

    # 2. Solar angular semi-diameter (arcsec) and pixel radius (px)
    rsun_arcsec = hdr_rsun_arcsec
    if sunpy_map is not None:
        try:
            rsun_arcsec = float(sunpy_map.rsun_obs.to_value(u.arcsec))
        except Exception:
            pass

    rsun_px = None
    if rsun_arcsec and cdelt1 and cdelt1 > 0:
        rsun_px = rsun_arcsec / cdelt1
    elif hdr_radius_px and hdr_radius_px > 0:
        rsun_px = hdr_radius_px

    # Final fallback for pixel scale if still unknown
    if cdelt1 is None or cdelt1 <= 0:
        cdelt1 = (959.63 / rsun_px) if (rsun_px and rsun_px > 0) else 1.0
        cdelt2 = cdelt1
    elif cdelt2 is None or cdelt2 <= 0:
        cdelt2 = cdelt1

    # 3. Disk center (1-based FITS CRPIX)
    crpix1 = _float_or_none(header.get("CRPIX1")) or _float_or_none(header.get("FNDLMBXC"))
    crpix2 = _float_or_none(header.get("CRPIX2")) or _float_or_none(header.get("FNDLMBYC"))

    # 4. Heliographic B0, L0, and roll / P-angle
    b0_deg = None
    if sunpy_map is not None:
        try:
            b0_deg = float(sunpy_map.observer_coordinate.lat.to_value(u.deg))
        except Exception:
            pass
    if b0_deg is None:
        for key in ("SOLAR-B0", "B0HG", "HGLT_OBS", "CRLT_OBS", "SOLAR_B0"):
            val = _float_or_none(header.get(key))
            if val is not None:
                b0_deg = val
                break
    if b0_deg is None:
        b0_deg = 0.0

    l0_deg = (
        _float_or_none(header.get("SOLAR-L0"))
        or _float_or_none(header.get("CRLN_OBS"))
        or _float_or_none(header.get("L0HG"))
        or 0.0
    )
    crota2 = _extract_roll_angle_from_wcs(header, float(cdelt1), float(cdelt2))
    solar_p = _float_or_none(header.get("SOLAR-P"))

    return {
        "crpix1": crpix1,
        "crpix2": crpix2,
        "rsun_px": rsun_px,
        "rsun_arcsec": rsun_arcsec,
        "cdelt1": float(cdelt1),
        "cdelt2": float(cdelt2),
        "b0_deg": float(b0_deg),
        "l0_deg": float(l0_deg),
        "crota2_deg": crota2,
        "solar_p_deg": solar_p,
    }


def repair_bad_pixels(
    raw_array: np.ndarray,
    xc: float,
    yc: float,
    radius_px: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return `(cleaned_float32, valid_mask)`.

    Interior NaN / Inf / negative pixels inside the solar disk are replaced by
    a local 5x5 median (falling back to disk median) rather than 0.0, preventing
    artificial black spots and false edges. Sky background NaNs become 0.0.
    """
    valid_mask = np.isfinite(raw_array) & (raw_array >= 0.0)
    clean = np.where(valid_mask, raw_array, 0.0).astype(np.float32)

    yy, xx = np.indices(raw_array.shape, dtype=np.float32)
    in_disk = np.hypot(xx - xc, yy - yc) <= (radius_px * 1.01)
    bad_in_disk = in_disk & (~valid_mask)

    if np.any(bad_in_disk):
        valid_disk_vals = clean[in_disk & valid_mask]
        disk_med = float(np.median(valid_disk_vals)) if valid_disk_vals.size else 0.0
        seed = clean.copy()
        seed[bad_in_disk] = disk_med
        local_med = cv2.medianBlur(seed, 5)
        clean[bad_in_disk] = local_med[bad_in_disk]

    return clean, valid_mask


def remove_limb_darkening_radial(
    clean_data: np.ndarray,
    xc: float,
    yc: float,
    radius_px: float,
) -> np.ndarray:
    """Compute radial-median limb-darkening-corrected relative intensity (`I / I_quiet`)."""
    yy, xx = np.indices(clean_data.shape, dtype=np.float32)
    r = np.hypot(xx - xc, yy - yc)
    disk_mask = (r < radius_px * 0.995) & (clean_data > 0)
    if np.count_nonzero(disk_mask) < 100:
        return np.ones_like(clean_data, dtype=np.float32)

    rbin = r.astype(np.int32)
    n_bins = int(rbin[disk_mask].max()) + 1
    order = np.argsort(rbin[disk_mask], kind="stable")
    sorted_bins = rbin[disk_mask][order]
    sorted_vals = clean_data[disk_mask][order]
    splits = np.searchsorted(sorted_bins, np.arange(n_bins + 1))

    profile = np.full(n_bins, np.nan, dtype=np.float64)
    for b in range(n_bins):
        chunk = sorted_vals[splits[b] : splits[b + 1]]
        if chunk.size:
            profile[b] = float(np.median(chunk))

    valid = np.isfinite(profile) & (profile > 0)
    if not np.any(valid):
        return np.ones_like(clean_data, dtype=np.float32)

    profile = np.interp(np.arange(n_bins), np.nonzero(valid)[0], profile[valid])
    profile = np.convolve(np.pad(profile, 3, mode="edge"), np.ones(7) / 7.0, mode="valid")
    profile = np.maximum(profile, 1e-3)

    flat = np.zeros_like(clean_data, dtype=np.float32)
    in_full = r < radius_px * 0.995
    clipped_bins = np.minimum(rbin[in_full], n_bins - 1)
    flat[in_full] = (clean_data[in_full] / profile[clipped_bins]).astype(np.float32)
    return flat


def normalize_to_uint8_robust(
    clean_data: np.ndarray,
    xc: float,
    yc: float,
    radius_px: float,
    percentiles: Tuple[float, float] = (0.5, 99.5),
) -> np.ndarray:
    """Convert float image to uint8 using robust disk percentiles instead of raw min-max.

    Anchors black (`0`) to the sky background while setting white (`255`) from the
    upper percentile (`99.5%`) of the solar disk, preventing bright flares or hot
    pixels from crushing quiet-Sun dynamic range.
    """
    yy, xx = np.indices(clean_data.shape, dtype=np.float32)
    r = np.hypot(xx - xc, yy - yc)
    disk_vals = clean_data[(r < radius_px * 0.95) & (clean_data > 0)]
    if disk_vals.size < 100:
        lo, hi = float(clean_data.min()), float(clean_data.max())
    else:
        sky_vals = clean_data[r > radius_px * 1.08]
        sky_floor = float(np.percentile(sky_vals, 50.0)) if sky_vals.size > 50 else 0.0
        p_lo, p_hi = np.percentile(disk_vals, list(percentiles))
        lo = min(sky_floor, float(p_lo) * 0.25)
        hi = float(p_hi) * 1.05

    if hi <= lo:
        hi = lo + 1.0
    scaled = np.clip((clean_data - lo) * (255.0 / (hi - lo)), 0.0, 255.0)
    return scaled.astype(np.uint8)


@dataclass
class SolarFrame:
    """Calibrated solar full-disk FITS observation with raw, flattened, and uint8 data."""
    fits_path: str
    raw_data: np.ndarray          # float32, NaN-repaired, oriented North-up
    flat_data: np.ndarray         # float32, limb-darkening-corrected relative intensity (~1.0 on disk)
    gray_u8: np.ndarray           # uint8, robust percentile-stretched [0..255], oriented North-up
    valid_mask: np.ndarray        # bool, True where original FITS pixel was finite & non-negative
    xc: float                     # 0-based column index of solar disk center in oriented arrays
    yc: float                     # 0-based row index of solar disk center in oriented arrays
    rsun_px: float                # solar disk radius in pixels
    b0_deg: float                 # heliographic latitude of disk center (deg)
    l0_deg: float                 # Carrington longitude of disk center (deg)
    cdelt1: float                 # pixel scale X (arcsec / px)
    cdelt2: float                 # pixel scale Y (arcsec / px)
    s0_km_per_px: float           # physical scale at disk center (km / px)
    meta: Dict[str, Any] = field(default_factory=dict)
    _sunpy_map_cache: Optional[Any] = field(default=None, repr=False)

    @property
    def sunpy_map(self) -> Any:
        if self._sunpy_map_cache is None:
            import sunpy.map
            self._sunpy_map_cache = sunpy.map.Map(self.fits_path)
        return self._sunpy_map_cache

    def area_foreshortening_factor(self, x: float | np.ndarray, y: float | np.ndarray) -> float | np.ndarray:
        """Exact spherical surface-to-image area ratio `1 / cos(rho)` (unbiased for any B0)."""
        rn2 = ((x - self.xc) / self.rsun_px) ** 2 + ((y - self.yc) / self.rsun_px) ** 2
        cos_rho = np.sqrt(np.maximum(1.0 - np.minimum(rn2, 0.999999), 1e-6))
        return 1.0 / cos_rho

    def pixel_to_stonyhurst(self, x: float, y: float) -> Tuple[float, float]:
        """Convert 0-based oriented image `(x, y)` to `(lat_deg, lon_west_deg)`.

        Follows standard Stonyhurst convention: North is `+lat` (`-y`),
        Solar West is `+lon` (`+x`, right), Solar East is `-lon` (`-x`, left).
        """
        nx = (x - self.xc) / self.rsun_px
        ny = -(y - self.yc) / self.rsun_px
        rn = math.hypot(nx, ny)
        if rn > 1.0:
            return float("nan"), float("nan")
        rho = math.asin(min(rn, 1.0))
        b0 = math.radians(self.b0_deg)
        cos_psi = ny / rn if rn > 1e-7 else 1.0
        sin_psi = nx / rn if rn > 1e-7 else 0.0

        sin_lat = math.sin(b0) * math.cos(rho) + math.cos(b0) * math.sin(rho) * cos_psi
        lat = math.asin(max(-1.0, min(1.0, sin_lat)))
        cos_lat = max(math.cos(lat), 1e-6)
        sin_lon_cos_lat = math.sin(rho) * sin_psi
        cos_lon_num = (math.cos(rho) - math.sin(b0) * sin_lat) / max(math.cos(b0), 1e-6)
        lon = math.atan2(max(-1.0, min(1.0, sin_lon_cos_lat)), cos_lon_num)
        return math.degrees(lat), math.degrees(lon)


def load_solar_fits(
    fits_path: str,
    flip_north_up: bool = True,
    derotate_crota2: bool = True,
    use_sunpy: bool = False,
    clarity_score: float = -1.0,
) -> SolarFrame:
    """Load a full-disk solar FITS file into a calibrated `SolarFrame`."""
    abs_path = os.path.abspath(fits_path)
    s_map = None
    if use_sunpy:
        try:
            import sunpy.map
            s_map = sunpy.map.Map(abs_path)
        except Exception:
            s_map = None

    with fits.open(abs_path) as hdus:
        hdu_idx, hdu = _find_2d_image_hdu(hdus)
        raw = np.asarray(hdu.data, dtype=np.float32)
        hdr = hdu.header.copy()

    h, w = raw.shape
    geom = parse_header_geometry(hdr, (h, w), sunpy_map=s_map)

    # Convert 1-based FITS CRPIX to 0-based unflipped array coordinates
    if geom["crpix1"] is not None and geom["crpix2"] is not None and geom["rsun_px"]:
        xc_unflipped = float(geom["crpix1"]) - 1.0
        yc_unflipped = float(geom["crpix2"]) - 1.0
        rsun_px = float(geom["rsun_px"])
        calibration_source = "FITS Header"
        if not (0.2 * w <= xc_unflipped <= 0.8 * w and 0.2 * h <= yc_unflipped <= 0.8 * h and 0.2 * min(h, w) <= rsun_px <= 0.6 * min(h, w)):
            xc_unflipped, yc_unflipped, rsun_px = _fit_disk_from_image(raw)
            calibration_source = "Image Fit (Header out-of-bounds)"
    else:
        xc_unflipped, yc_unflipped, rsun_px = _fit_disk_from_image(raw)
        calibration_source = "Image Fit"

    clean, valid_mask = repair_bad_pixels(raw, xc_unflipped, yc_unflipped, rsun_px)

    # Optional de-rotation when FITS WCS supplies a non-zero roll angle (CROTA2 / PCi_j).
    # Verified against `sunpy.map.make_fitswcs_header(..., rotation_angle=rho)`:
    # In unflipped FITS array coords (x right, y_fits up), Solar North sits at
    # (dx = +sin(rho), dy_fits = +cos(rho)). OpenCV's getRotationMatrix2D(center, angle)
    # applies [[cos(a), +sin(a)], [-sin(a), cos(a)]] in array (x, y_fits) coordinates,
    # so angle = -crota2 maps Solar North -> (0, +1) before np.flipud puts North UP.
    crota2 = geom["crota2_deg"]
    applied_rotation_deg = 0.0
    if derotate_crota2 and crota2 is not None and abs(crota2) > 0.05:
        rot_mat = cv2.getRotationMatrix2D((xc_unflipped, yc_unflipped), -crota2, 1.0)
        clean = cv2.warpAffine(clean, rot_mat, (w, h), flags=cv2.INTER_CUBIC, borderValue=0.0)
        valid_u8 = cv2.warpAffine(valid_mask.astype(np.uint8), rot_mat, (w, h), flags=cv2.INTER_NEAREST, borderValue=0)
        valid_mask = valid_u8 > 0
        applied_rotation_deg = float(crota2)

    # Flip vertically so FITS row 0 (South) moves to the bottom -> Solar North is UP
    if flip_north_up:
        clean = np.flipud(clean)
        valid_mask = np.flipud(valid_mask)
        xc = xc_unflipped
        yc = float((h - 1) - yc_unflipped)  # exact 0-based index after np.flipud
    else:
        xc = xc_unflipped
        yc = yc_unflipped

    flat = remove_limb_darkening_radial(clean, xc, yc, rsun_px)
    gray_u8 = normalize_to_uint8_robust(clean, xc, yc, rsun_px)
    s0_km_per_px = float(R_SUN_KM_IAU / rsun_px) if rsun_px > 0 else 0.0

    date_obs = str(hdr.get("DATE-OBS", "")).strip()
    time_obs = str(hdr.get("TIME-OBS", "")).strip()
    if date_obs and "T" not in date_obs and " " not in date_obs and time_obs:
        obs_str = f"{date_obs}T{time_obs}"
    else:
        obs_str = date_obs or "unknown"

    site = str(hdr.get("SITENAME", hdr.get("SITE", ""))).strip()
    instrument = str(hdr.get("TELESCOP", hdr.get("INSTRUME", "NSO-GONG"))).strip()
    wavelength = _float_or_none(hdr.get("WAVELNTH")) or 6562.8

    # Backward-compatible meta_dict (matches Class 1 keys while adding missing fields)
    meta_dict: Dict[str, Any] = {
        "fits_path": abs_path,
        "hdu_index": hdu_idx,
        "sunpy_map": s_map,
        "time_obs": obs_str,
        "instrument": instrument,
        "site": site,
        "wavelength": f"{wavelength} Angstrom",
        "clarity_score": float(clarity_score),
        "header_sharpness": _float_or_none(hdr.get("SHARPNSS")),
        "sky_brightness": _float_or_none(hdr.get("SKYBRITE")),
        "eclipse_flag": int(_float_or_none(hdr.get("ECLIPSE")) or 0),
        "image_shape": (h, w),
        "is_flipped": bool(flip_north_up),
        "applied_rotation_deg": applied_rotation_deg,
        "calibration_source": calibration_source,
        # 1-based FITS CRPIX (kept for backward compatibility with Class 2)
        "crpix1": float(xc_unflipped + 1.0),
        "crpix2": float(yc_unflipped + 1.0),
        # Ready-to-use 0-based disk center in the oriented arrays
        "xc_px": float(xc),
        "yc_px": float(yc),
        "rsun_px": float(rsun_px),
        "rsun_arcsec": geom["rsun_arcsec"],
        "b0_deg": float(geom["b0_deg"]),
        "l0_deg": float(geom["l0_deg"]),
        "crota2_deg": crota2,
        "solar_p_deg": geom["solar_p_deg"],
        "cdelt1": float(geom["cdelt1"]),
        "cdelt2": float(geom["cdelt2"]),
        "s0_km_per_px": s0_km_per_px,
        "solar_west_is_right": True,
    }

    return SolarFrame(
        fits_path=abs_path,
        raw_data=clean,
        flat_data=flat,
        gray_u8=gray_u8,
        valid_mask=valid_mask,
        xc=float(xc),
        yc=float(yc),
        rsun_px=float(rsun_px),
        b0_deg=float(geom["b0_deg"]),
        l0_deg=float(geom["l0_deg"]),
        cdelt1=float(geom["cdelt1"]),
        cdelt2=float(geom["cdelt2"]),
        s0_km_per_px=s0_km_per_px,
        meta=meta_dict,
        _sunpy_map_cache=s_map,
    )
