"""GUI tool: FITS correction -> Canny edge detection -> Structure & Near-Structure regions.

Reuses `canny_feature_detector.py` for:
- FITS / image loading
- Built-in solar disk detection, radial limb-darkening profile correction,
  and median-background flattening
- Canny edge detection and separate filament / sunspot segmentation

For each detected structure type (filament and sunspot separately), computes:
- Structure mask (inside the usable disk, r <= limb_cutoff * R)
- Near-structure mask (0 < d <= near_threshold * R from structure boundary)
- Far / quiet-Sun mask (remaining usable disk pixels)

Outputs saved per file:
    <stem>_filament_mask.png
    <stem>_filament_near_mask.png
    <stem>_sunspot_mask.png
    <stem>_sunspot_near_mask.png
    <stem>_far_mask.png
    <stem>_canny_edges.png
    <stem>_near_overlay.png
    <stem>_near_region_summary.csv
    <stem>_distance_bins.csv

Usage:
    python canny_near_region_gui.py [FILE1 FILE2 ...]
"""

from __future__ import annotations

import csv
import os
import sys
import threading
import tkinter as tk
from dataclasses import dataclass
from tkinter import filedialog, messagebox, ttk
from typing import Dict, List, Optional, Tuple

import cv2
import matplotlib

matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure
import numpy as np

# Ensure feature module and src/ (for retriever.fits_loader) are importable.
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_SCRIPT_DIR)
_SRC_DIR = os.path.join(_PROJECT_ROOT, "src")
for _p in (_SCRIPT_DIR, _SRC_DIR, os.path.join(_SRC_DIR, "features")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import canny_feature_detector as cfd
from retriever.fits_loader import SolarFrame, load_solar_fits


_FITS_EXTS = (".fits", ".fit", ".fts", ".fits.fz", ".fits.gz", ".fz")
_SUPPORTED_EXTS = _FITS_EXTS + (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")

# RGB colors for overlays
_COL_FIL_STRUCT = np.array([0, 220, 90], dtype=np.float32)     # green
_COL_FIL_NEAR = np.array([0, 205, 255], dtype=np.float32)      # cyan
_COL_SPOT_STRUCT = np.array([255, 70, 70], dtype=np.float32)   # red
_COL_SPOT_NEAR = np.array([255, 195, 40], dtype=np.float32)    # amber


@dataclass
class NearRegionResult:
    """Cached detection + near-region analysis for a single file."""

    path: str
    filename: str
    stem: str
    geometry: Tuple[float, float, float]  # (cx, cy, radius)
    usable_mask: np.ndarray               # r <= limb_cutoff * R
    relative: np.ndarray                  # flattened relative intensity I / I_bg
    relative_u8: np.ndarray               # stretched flattened preview uint8
    original_u8: np.ndarray               # stretched calibrated solar disk preview uint8
    edges: np.ndarray                     # raw Canny edges uint8
    fil_struct: np.ndarray                # bool
    fil_near: np.ndarray                  # bool
    fil_dist_px: np.ndarray               # float32 (inf if no filament)
    spot_struct: np.ndarray               # bool
    spot_near: np.ndarray                 # bool
    spot_dist_px: np.ndarray              # float32 (inf if no sunspot)
    far_mask: np.ndarray                  # bool
    near_threshold_r: float
    limb_cutoff_r: float
    near_threshold_px: float
    canny_low: float
    canny_high: float
    filament_count: int
    sunspot_count: int
    calibration: Dict[str, object]
    summary_rows: List[Dict[str, object]]
    distance_bin_rows: List[Dict[str, object]]
    saved_paths: Dict[str, str]


def _is_fits_path(path: str) -> bool:
    return path.lower().endswith(_FITS_EXTS)


def load_calibrated_input(
    path: str,
    flip_north_up: bool = True,
    derotate_crota2: bool = True,
) -> Tuple[np.ndarray, Optional[np.ndarray], Dict[str, object]]:
    """Load FITS with full solar calibration (North-up, CROTA2 roll, NaN repair, B0/L0, scale).

    For non-FITS raster images (PNG/JPG/TIFF), falls back to `cfd.load_gray_image`.
    Returns `(image_float, display_u8_or_none, calibration_dict)`.
    """
    if _is_fits_path(path):
        frame: SolarFrame = load_solar_fits(
            path,
            flip_north_up=flip_north_up,
            derotate_crota2=derotate_crota2,
            use_sunpy=False,
        )
        cal = {
            "is_fits": True,
            "is_north_up": bool(frame.meta.get("is_flipped", flip_north_up)),
            "applied_rotation_deg": float(frame.meta.get("applied_rotation_deg", 0.0)),
            "solar_p_deg": frame.meta.get("solar_p_deg"),
            "b0_deg": float(frame.b0_deg),
            "l0_deg": float(frame.l0_deg),
            "time_obs": str(frame.meta.get("time_obs", "unknown")),
            "site": str(frame.meta.get("site", "")),
            "calibration_source": str(frame.meta.get("calibration_source", "FITS")),
            "xc": float(frame.xc),
            "yc": float(frame.yc),
            "rsun_px": float(frame.rsun_px),
            "cdelt1_arcsec_per_px": float(frame.cdelt1),
            "s0_km_per_px": float(frame.s0_km_per_px),
            "eclipse_flag": int(frame.meta.get("eclipse_flag", 0)),
        }
        return frame.raw_data.astype(np.float64), frame.gray_u8, cal

    img = cfd.load_gray_image(path)
    cal = {
        "is_fits": False,
        "is_north_up": False,
        "applied_rotation_deg": 0.0,
        "solar_p_deg": None,
        "b0_deg": 0.0,
        "l0_deg": 0.0,
        "time_obs": "unknown",
        "site": "",
        "calibration_source": "Raster Image (no FITS header)",
        "xc": None,
        "yc": None,
        "rsun_px": None,
        "cdelt1_arcsec_per_px": 0.0,
        "s0_km_per_px": 0.0,
        "eclipse_flag": 0,
    }
    return img, None, cal


def _file_stem(path: str) -> str:
    name = os.path.basename(path)
    for ext in (".fits.fz", ".fits.gz"):
        if name.lower().endswith(ext):
            return name[: -len(ext)]
    return os.path.splitext(name)[0]


def _distance_to_mask(mask: np.ndarray) -> np.ndarray:
    """Exact Euclidean distance (px) from each False pixel to the nearest True pixel."""
    if not np.any(mask):
        return np.full(mask.shape, np.inf, dtype=np.float32)
    inverted = (~mask).astype(np.uint8)
    return cv2.distanceTransform(inverted, cv2.DIST_L2, 5).astype(np.float32)


def _region_stats(
    label: str,
    mask: np.ndarray,
    relative: np.ndarray,
    usable_px: int,
    near_threshold_r: float,
    limb_cutoff_r: float,
    filename: str,
    foreshortening_map: Optional[np.ndarray] = None,
    calibration: Optional[Dict[str, object]] = None,
) -> Dict[str, object]:
    area_px = int(np.count_nonzero(mask))
    area_pct = (100.0 * area_px / usable_px) if usable_px > 0 else 0.0
    if foreshortening_map is not None and area_px > 0:
        sph_area_px = float(np.sum(foreshortening_map[mask]))
    else:
        sph_area_px = float(area_px)

    s0 = float((calibration or {}).get("s0_km_per_px", 0.0) or 0.0)
    area_km2 = sph_area_px * (s0 ** 2) if s0 > 0 else float("nan")

    if area_px > 0:
        vals = relative[mask]
        vals = vals[np.isfinite(vals)]
    else:
        vals = np.empty(0, dtype=np.float64)

    if vals.size > 0:
        mean_i = float(np.mean(vals))
        med_i = float(np.median(vals))
        std_i = float(np.std(vals))
        min_i = float(np.min(vals))
    else:
        mean_i = med_i = std_i = min_i = float("nan")

    cal = calibration or {}
    return {
        "file": filename,
        "region": label,
        "area_px": area_px,
        "area_sph_corr_px": round(sph_area_px, 1),
        "area_km2": round(area_km2, 0) if np.isfinite(area_km2) else "",
        "area_pct_usable_disk": round(area_pct, 4),
        "rel_intensity_mean": round(mean_i, 5) if np.isfinite(mean_i) else "",
        "rel_intensity_median": round(med_i, 5) if np.isfinite(med_i) else "",
        "rel_intensity_std": round(std_i, 5) if np.isfinite(std_i) else "",
        "rel_intensity_min": round(min_i, 5) if np.isfinite(min_i) else "",
        "near_threshold_R": round(near_threshold_r, 4),
        "limb_cutoff_R": round(limb_cutoff_r, 4),
        "north_up": cal.get("is_north_up", False),
        "applied_rot_deg": round(float(cal.get("applied_rotation_deg", 0.0) or 0.0), 3),
        "b0_deg": round(float(cal.get("b0_deg", 0.0) or 0.0), 3),
        "l0_deg": round(float(cal.get("l0_deg", 0.0) or 0.0), 3),
    }


def _compute_distance_bins(
    filename: str,
    structure_name: str,
    struct_mask: np.ndarray,
    dist_px: np.ndarray,
    usable_mask: np.ndarray,
    relative: np.ndarray,
    radius: float,
    near_threshold_r: float,
) -> List[Dict[str, object]]:
    """Bin relative intensity by distance from structure in steps of 0.01 R_sun."""
    rows: List[Dict[str, object]] = []
    if not np.any(struct_mask):
        return rows

    max_r = max(0.15, round(near_threshold_r * 2.5, 2))
    step = 0.01
    edges = np.arange(0.0, max_r + step * 0.5, step)
    dist_r = dist_px / max(radius, 1e-6)

    for lo, hi in zip(edges[:-1], edges[1:]):
        if lo == 0.0:
            bin_mask = usable_mask & (~struct_mask) & (dist_r > 0.0) & (dist_r <= hi)
        else:
            bin_mask = usable_mask & (~struct_mask) & (dist_r > lo) & (dist_r <= hi)
        count = int(np.count_nonzero(bin_mask))
        if count == 0:
            continue
        vals = relative[bin_mask]
        vals = vals[np.isfinite(vals)]
        if vals.size == 0:
            continue
        zone = "near" if hi <= near_threshold_r + 1e-9 else ("straddling" if lo < near_threshold_r < hi else "far")
        rows.append(
            {
                "file": filename,
                "structure": structure_name,
                "dist_lo_R": round(float(lo), 3),
                "dist_hi_R": round(float(hi), 3),
                "dist_mid_px": round(float((lo + hi) * 0.5 * radius), 2),
                "zone": zone,
                "pixel_count": count,
                "rel_intensity_mean": round(float(np.mean(vals)), 5),
                "rel_intensity_median": round(float(np.median(vals)), 5),
                "rel_intensity_std": round(float(np.std(vals)), 5),
            }
        )
    return rows


def build_near_region_result(
    path: str,
    raw_detection: dict,
    near_threshold_r: float,
    limb_cutoff_r: float,
    cached_dists: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    original_image: Optional[np.ndarray] = None,
    display_u8: Optional[np.ndarray] = None,
    calibration: Optional[Dict[str, object]] = None,
) -> NearRegionResult:
    """Compute structure, near-structure, and far masks from a Canny detection result."""
    cal = calibration or {}
    if cal.get("xc") is not None and cal.get("yc") is not None and cal.get("rsun_px"):
        geometry = (float(cal["xc"]), float(cal["yc"]), float(cal["rsun_px"]))
    else:
        geometry = raw_detection["geometry"]
    cx, cy, radius = geometry
    relative = raw_detection["relative"]
    edges = raw_detection["edges"]
    filename = os.path.basename(path)
    stem = _file_stem(path)

    r_map = cfd.radial_distance(relative.shape, cx, cy)
    usable_mask = r_map <= (limb_cutoff_r * radius)
    usable_px = int(np.count_nonzero(usable_mask))

    # Spherical surface area foreshortening factor 1 / cos(rho)
    rn2 = np.minimum((r_map / max(radius, 1e-6)) ** 2, 0.999999)
    foreshortening_map = 1.0 / np.sqrt(np.maximum(1.0 - rn2, 1e-6))

    fil_struct = (raw_detection["filament_mask"] > 0) & usable_mask
    spot_struct = (raw_detection["sunspot_mask"] > 0) & usable_mask

    if cached_dists is not None:
        fil_dist_px, spot_dist_px = cached_dists
    else:
        fil_dist_px = _distance_to_mask(fil_struct)
        spot_dist_px = _distance_to_mask(spot_struct)

    near_px = float(near_threshold_r) * float(radius)
    fil_near = usable_mask & (~fil_struct) & (fil_dist_px <= near_px)
    spot_near = usable_mask & (~spot_struct) & (spot_dist_px <= near_px)

    combined_struct = fil_struct | spot_struct
    combined_near = usable_mask & (~combined_struct) & (fil_near | spot_near)
    far_mask = usable_mask & (~combined_struct) & (~combined_near)

    summary_rows = [
        _region_stats("filament_structure", fil_struct, relative, usable_px, near_threshold_r, limb_cutoff_r, filename, foreshortening_map, cal),
        _region_stats("filament_near", fil_near, relative, usable_px, near_threshold_r, limb_cutoff_r, filename, foreshortening_map, cal),
        _region_stats("sunspot_structure", spot_struct, relative, usable_px, near_threshold_r, limb_cutoff_r, filename, foreshortening_map, cal),
        _region_stats("sunspot_near", spot_near, relative, usable_px, near_threshold_r, limb_cutoff_r, filename, foreshortening_map, cal),
        _region_stats("combined_structure", combined_struct, relative, usable_px, near_threshold_r, limb_cutoff_r, filename, foreshortening_map, cal),
        _region_stats("combined_near", combined_near, relative, usable_px, near_threshold_r, limb_cutoff_r, filename, foreshortening_map, cal),
        _region_stats("far_quiet_sun", far_mask, relative, usable_px, near_threshold_r, limb_cutoff_r, filename, foreshortening_map, cal),
    ]

    distance_bin_rows = (
        _compute_distance_bins(filename, "filament", fil_struct, fil_dist_px, usable_mask, relative, radius, near_threshold_r)
        + _compute_distance_bins(filename, "sunspot", spot_struct, spot_dist_px, usable_mask, relative, radius, near_threshold_r)
    )

    features = raw_detection.get("features", [])
    fil_count = sum(1 for f in features if getattr(f, "kind", "") == "filament")
    spot_count = sum(1 for f in features if getattr(f, "kind", "") == "sunspot")

    relative_u8 = cfd._to_uint8(relative, usable_mask if usable_px > 0 else raw_detection["analysis_mask"], (0.5, 99.5))
    if display_u8 is not None:
        original_u8 = display_u8
    elif original_image is not None:
        original_u8 = cfd._to_uint8(original_image, r_map < radius)
    else:
        original_u8 = relative_u8

    return NearRegionResult(
        path=path,
        filename=filename,
        stem=stem,
        geometry=geometry,
        usable_mask=usable_mask,
        relative=relative,
        relative_u8=relative_u8,
        original_u8=original_u8,
        edges=edges,
        fil_struct=fil_struct,
        fil_near=fil_near,
        fil_dist_px=fil_dist_px,
        spot_struct=spot_struct,
        spot_near=spot_near,
        spot_dist_px=spot_dist_px,
        far_mask=far_mask,
        near_threshold_r=near_threshold_r,
        limb_cutoff_r=limb_cutoff_r,
        near_threshold_px=near_px,
        canny_low=float(raw_detection["canny_low"]),
        canny_high=float(raw_detection["canny_high"]),
        filament_count=fil_count,
        sunspot_count=spot_count,
        calibration=cal,
        summary_rows=summary_rows,
        distance_bin_rows=distance_bin_rows,
        saved_paths={},
    )


def _draw_compass(out: np.ndarray, is_north_up: bool) -> None:
    """Draw N/S/E/W heliographic compass labels when image is oriented North-up."""
    if not is_north_up:
        return
    h, w = out.shape[:2]
    scale = max(0.7, min(h, w) / 900.0)
    thick = max(2, int(round(scale * 2)))
    color = (240, 240, 120)
    margin = int(round(28 * scale))
    for text, pos in (
        ("N", (w // 2 - int(8 * scale), margin + int(10 * scale))),
        ("S", (w // 2 - int(8 * scale), h - margin)),
        ("E", (margin, h // 2 + int(8 * scale))),
        ("W", (w - margin - int(18 * scale), h // 2 + int(8 * scale))),
    ):
        cv2.putText(out, text, pos, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
        cv2.putText(out, text, pos, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def render_overlay_rgb(res: NearRegionResult, mode: str = "all") -> np.ndarray:
    """Render an RGB uint8 visualization for the requested view mode."""
    is_north_up = bool(res.calibration.get("is_north_up", False))
    if mode == "original":
        out = np.stack([res.original_u8] * 3, axis=-1).astype(np.uint8)
        cx, cy, radius = res.geometry
        cutoff_px = int(round(res.limb_cutoff_r * radius))
        cv2.circle(out, (int(round(cx)), int(round(cy))), cutoff_px, (220, 220, 220), 2, lineType=cv2.LINE_AA)
        _draw_compass(out, is_north_up)
        return out

    base = np.stack([res.relative_u8] * 3, axis=-1).astype(np.float32)

    if mode == "corrected":
        rgb = base
    elif mode == "edges":
        rgb = base * 0.65
        edge_mask = res.edges > 0
        rgb[edge_mask] = np.array([255, 255, 80], dtype=np.float32)
    else:
        rgb = base.copy()
        if mode in ("all", "filament"):
            if np.any(res.fil_near):
                rgb[res.fil_near] = rgb[res.fil_near] * 0.55 + _COL_FIL_NEAR * 0.45
            if np.any(res.fil_struct):
                rgb[res.fil_struct] = rgb[res.fil_struct] * 0.25 + _COL_FIL_STRUCT * 0.75
        if mode in ("all", "sunspot"):
            if np.any(res.spot_near):
                rgb[res.spot_near] = rgb[res.spot_near] * 0.50 + _COL_SPOT_NEAR * 0.50
            if np.any(res.spot_struct):
                rgb[res.spot_struct] = rgb[res.spot_struct] * 0.20 + _COL_SPOT_STRUCT * 0.80

    # Dim excluded limb exterior slightly so limb cutoff is visually clear
    outside = ~res.usable_mask
    rgb[outside] *= 0.35

    out = np.clip(rgb, 0, 255).astype(np.uint8)

    # Draw limb-cutoff circle
    cx, cy, radius = res.geometry
    cutoff_px = int(round(res.limb_cutoff_r * radius))
    cv2.circle(out, (int(round(cx)), int(round(cy))), cutoff_px, (220, 220, 220), 2, lineType=cv2.LINE_AA)
    _draw_compass(out, is_north_up)
    return out


def save_result_outputs(res: NearRegionResult, output_dir: str) -> Dict[str, str]:
    """Save binary masks, color overlay PNG, summary CSV, and distance-bin CSV."""
    os.makedirs(output_dir, exist_ok=True)
    stem = res.stem
    paths = {
        "filament_mask": os.path.join(output_dir, f"{stem}_filament_mask.png"),
        "filament_near_mask": os.path.join(output_dir, f"{stem}_filament_near_mask.png"),
        "sunspot_mask": os.path.join(output_dir, f"{stem}_sunspot_mask.png"),
        "sunspot_near_mask": os.path.join(output_dir, f"{stem}_sunspot_near_mask.png"),
        "far_mask": os.path.join(output_dir, f"{stem}_far_mask.png"),
        "canny_edges": os.path.join(output_dir, f"{stem}_canny_edges.png"),
        "overlay": os.path.join(output_dir, f"{stem}_near_overlay.png"),
        "summary_csv": os.path.join(output_dir, f"{stem}_near_region_summary.csv"),
        "distance_bins_csv": os.path.join(output_dir, f"{stem}_distance_bins.csv"),
    }

    cfd._write_png(paths["filament_mask"], (res.fil_struct.astype(np.uint8) * 255))
    cfd._write_png(paths["filament_near_mask"], (res.fil_near.astype(np.uint8) * 255))
    cfd._write_png(paths["sunspot_mask"], (res.spot_struct.astype(np.uint8) * 255))
    cfd._write_png(paths["sunspot_near_mask"], (res.spot_near.astype(np.uint8) * 255))
    cfd._write_png(paths["far_mask"], (res.far_mask.astype(np.uint8) * 255))
    cfd._write_png(paths["canny_edges"], res.edges)

    overlay_rgb = render_overlay_rgb(res, mode="all")
    overlay_bgr = cv2.cvtColor(overlay_rgb, cv2.COLOR_RGB2BGR)
    cfd._write_png(paths["overlay"], overlay_bgr)

    if res.summary_rows:
        with open(paths["summary_csv"], "w", newline="", encoding="utf-8-sig") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(res.summary_rows[0].keys()))
            writer.writeheader()
            writer.writerows(res.summary_rows)

    if res.distance_bin_rows:
        with open(paths["distance_bins_csv"], "w", newline="", encoding="utf-8-sig") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(res.distance_bin_rows[0].keys()))
            writer.writeheader()
            writer.writerows(res.distance_bin_rows)

    res.saved_paths = paths
    return paths


def save_batch_summary(results: List[NearRegionResult], output_dir: str) -> Optional[str]:
    """Write a combined CSV summarizing all processed files."""
    all_rows: List[Dict[str, object]] = []
    for res in results:
        all_rows.extend(res.summary_rows)
    if not all_rows:
        return None
    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, "batch_near_region_summary.csv")
    with open(out_path, "w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)
    return out_path


# --------------------------------------------------------------------------
# Tkinter GUI
# --------------------------------------------------------------------------
class NearRegionApp:
    def __init__(self, root: tk.Tk, initial_files: Optional[List[str]] = None):
        self.root = root
        self.root.title("FITS Canny Edge & Near-Structure Region Analyzer")
        self.root.geometry("1320x860")
        self.root.minsize(1050, 700)

        self._files: List[str] = []
        self._raw_cache: Dict[str, dict] = {}
        self._orig_cache: Dict[str, np.ndarray] = {}
        self._disp_u8_cache: Dict[str, Optional[np.ndarray]] = {}
        self._cal_cache: Dict[str, Dict[str, object]] = {}
        self._dist_cache: Dict[Tuple[str, float], Tuple[np.ndarray, np.ndarray]] = {}
        self._results: Dict[str, NearRegionResult] = {}
        self._current_path: Optional[str] = None
        self._running = False

        # Parameters
        self.var_output_dir = tk.StringVar(value="")
        self.var_near_r = tk.StringVar(value="0.05")
        self.var_limb_r = tk.StringVar(value="0.92")
        self.var_bg_scale = tk.StringVar(value="0.12")
        self.var_blur_sigma = tk.StringVar(value="1.0")
        self.var_canny_prob = tk.StringVar(value="0.98")
        self.var_auto_save = tk.BooleanVar(value=True)
        self.var_flip_north = tk.BooleanVar(value=True)
        self.var_derotate_crota2 = tk.BooleanVar(value=True)
        self.var_view_mode = tk.StringVar(value="all")
        self.var_status = tk.StringVar(value="Ready. Add one or more FITS files to start.")

        self._build_ui()

        if initial_files:
            valid = [os.path.abspath(p) for p in initial_files if os.path.isfile(p)]
            if valid:
                self._add_files(valid)

    def _build_ui(self) -> None:
        outer = ttk.PanedWindow(self.root, orient=tk.HORIZONTAL)
        outer.pack(fill=tk.BOTH, expand=True, padx=6, pady=6)

        # ---- Left Sidebar ----
        left = ttk.Frame(outer, width=330)
        outer.add(left, weight=0)

        # Files box
        lf_files = ttk.LabelFrame(left, text="1. Input FITS / Images", padding=6)
        lf_files.pack(fill=tk.BOTH, expand=True, pady=(0, 6))

        btn_row = ttk.Frame(lf_files)
        btn_row.pack(fill=tk.X, pady=(0, 4))
        ttk.Button(btn_row, text="Add FITS...", command=self._on_add_files).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 3))
        ttk.Button(btn_row, text="Clear", command=self._on_clear_files).pack(side=tk.LEFT)

        list_frame = ttk.Frame(lf_files)
        list_frame.pack(fill=tk.BOTH, expand=True)
        self.file_list = tk.Listbox(list_frame, selectmode=tk.SINGLE, height=8, exportselection=False)
        sb = ttk.Scrollbar(list_frame, orient=tk.VERTICAL, command=self.file_list.yview)
        self.file_list.configure(yscrollcommand=sb.set)
        self.file_list.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        sb.pack(side=tk.RIGHT, fill=tk.Y)
        self.file_list.bind("<<ListboxSelect>>", self._on_select_file)

        # Output folder box
        lf_out = ttk.LabelFrame(left, text="2. Output Folder", padding=6)
        lf_out.pack(fill=tk.X, pady=(0, 6))
        out_row = ttk.Frame(lf_out)
        out_row.pack(fill=tk.X)
        ttk.Entry(out_row, textvariable=self.var_output_dir).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 3))
        ttk.Button(out_row, text="Browse...", command=self._on_browse_output).pack(side=tk.LEFT)
        ttk.Checkbutton(lf_out, text="Auto-save masks, overlay & CSVs", variable=self.var_auto_save).pack(anchor=tk.W, pady=(4, 0))

        # Parameters box
        lf_params = ttk.LabelFrame(left, text="3. Parameters", padding=6)
        lf_params.pack(fill=tk.X, pady=(0, 6))

        grid = ttk.Frame(lf_params)
        grid.pack(fill=tk.X)
        rows = [
            ("Near threshold (R_sun):", self.var_near_r),
            ("Limb cutoff (R_sun):", self.var_limb_r),
            ("Background scale (R):", self.var_bg_scale),
            ("Blur sigma (px):", self.var_blur_sigma),
            ("Canny non-edge prob:", self.var_canny_prob),
        ]
        for idx, (label, var) in enumerate(rows):
            ttk.Label(grid, text=label).grid(row=idx, column=0, sticky=tk.W, pady=2)
            ttk.Entry(grid, textvariable=var, width=10).grid(row=idx, column=1, sticky=tk.E, pady=2, padx=(6, 0))
        grid.columnconfigure(0, weight=1)
        ttk.Checkbutton(lf_params, text="Orient Solar North Up (flipud)", variable=self.var_flip_north).pack(anchor=tk.W, pady=(4, 0))
        ttk.Checkbutton(lf_params, text="De-rotate CROTA2 / roll angle", variable=self.var_derotate_crota2).pack(anchor=tk.W)

        # Legend
        lf_legend = ttk.LabelFrame(left, text="Overlay Legend", padding=6)
        lf_legend.pack(fill=tk.X, pady=(0, 6))
        legend_items = [
            ("#00DC5A", "Filament structure"),
            ("#00CDFF", "Near filament (0 < d <= threshold)"),
            ("#FF4646", "Sunspot structure"),
            ("#FFC328", "Near sunspot (0 < d <= threshold)"),
            ("#DCDCDC", "Usable disk cutoff (limb excluded)"),
        ]
        for color, text in legend_items:
            row = ttk.Frame(lf_legend)
            row.pack(fill=tk.X, pady=1)
            swatch = tk.Canvas(row, width=14, height=14, highlightthickness=1, highlightbackground="#444")
            swatch.create_rectangle(0, 0, 14, 14, fill=color, outline="")
            swatch.pack(side=tk.LEFT, padx=(0, 6))
            ttk.Label(row, text=text).pack(side=tk.LEFT)

        # Action buttons
        act = ttk.Frame(left)
        act.pack(fill=tk.X)
        self.btn_run = ttk.Button(act, text="Run Correction + Canny + Near Regions", command=self._on_run_all)
        self.btn_run.pack(fill=tk.X, pady=(0, 3))
        self.btn_recompute = ttk.Button(act, text="Recompute Near Threshold Only", command=self._on_recompute_near)
        self.btn_recompute.pack(fill=tk.X, pady=(0, 3))
        sub_act = ttk.Frame(act)
        sub_act.pack(fill=tk.X)
        ttk.Button(sub_act, text="Save Current", command=self._on_save_current).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 3))
        ttk.Button(sub_act, text="Open Output", command=self._on_open_output).pack(side=tk.LEFT, fill=tk.X, expand=True)

        # ---- Right Preview + Table ----
        right = ttk.PanedWindow(outer, orient=tk.VERTICAL)
        outer.add(right, weight=1)

        top_right = ttk.Frame(right)
        right.add(top_right, weight=3)

        mode_bar = ttk.Frame(top_right)
        mode_bar.pack(fill=tk.X, pady=(0, 4))
        ttk.Label(mode_bar, text="View:").pack(side=tk.LEFT, padx=(0, 6))
        for label, val in (
            ("Overlay (All)", "all"),
            ("Filament", "filament"),
            ("Sunspot", "sunspot"),
            ("Original", "original"),
            ("Corrected", "corrected"),
            ("Canny Edges", "edges"),
        ):
            ttk.Radiobutton(
                mode_bar, text=label, value=val, variable=self.var_view_mode, command=self._refresh_preview
            ).pack(side=tk.LEFT, padx=(0, 8))

        self.lbl_meta = ttk.Label(mode_bar, text="", foreground="#333333")
        self.lbl_meta.pack(side=tk.RIGHT)

        self.fig = Figure(figsize=(7.5, 5.5), dpi=100)
        self.ax = self.fig.add_subplot(111)
        self.ax.set_axis_off()
        self.fig.tight_layout(pad=0.2)
        self.canvas = FigureCanvasTkAgg(self.fig, master=top_right)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        toolbar_frame = ttk.Frame(top_right)
        toolbar_frame.pack(fill=tk.X)
        NavigationToolbar2Tk(self.canvas, toolbar_frame).update()

        # Summary table
        bot_right = ttk.LabelFrame(right, text="Region Summary (Selected File)", padding=4)
        right.add(bot_right, weight=1)
        cols = ("region", "area_px", "area_sph", "area_pct", "mean_i", "median_i", "std_i", "min_i")
        self.tree = ttk.Treeview(bot_right, columns=cols, show="headings", height=7)
        headers = {
            "region": ("Region", 155),
            "area_px": ("Area (px)", 85),
            "area_sph": ("Sph. Corr (px)", 95),
            "area_pct": ("% Disk", 75),
            "mean_i": ("Mean I/I_bg", 88),
            "median_i": ("Median I/I_bg", 90),
            "std_i": ("Std I/I_bg", 80),
            "min_i": ("Min I/I_bg", 80),
        }
        for key, (title, width) in headers.items():
            self.tree.heading(key, text=title)
            self.tree.column(key, width=width, anchor=tk.W if key == "region" else tk.E)
        self.tree.pack(fill=tk.BOTH, expand=True)

        # Status bar
        status_bar = ttk.Frame(self.root, padding=(6, 2))
        status_bar.pack(fill=tk.X, side=tk.BOTTOM)
        self.progress = ttk.Progressbar(status_bar, mode="determinate", length=180)
        self.progress.pack(side=tk.RIGHT, padx=(8, 0))
        ttk.Label(status_bar, textvariable=self.var_status).pack(side=tk.LEFT, fill=tk.X, expand=True)

    # ---- Helpers ----
    def _parse_params(self) -> Optional[Tuple[cfd.DetectorParams, float, float]]:
        try:
            near_r = float(self.var_near_r.get())
            limb_r = float(self.var_limb_r.get())
            bg_scale = float(self.var_bg_scale.get())
            blur_sigma = float(self.var_blur_sigma.get())
            canny_prob = float(self.var_canny_prob.get())
        except ValueError:
            messagebox.showerror("Invalid Parameter", "All numeric parameters must be valid numbers.")
            return None

        if not (0.0 < near_r <= 1.0):
            messagebox.showerror("Invalid Parameter", "Near threshold (R_sun) must be between 0 and 1 (e.g. 0.05).")
            return None
        if not (0.5 <= limb_r <= 1.0):
            messagebox.showerror("Invalid Parameter", "Limb cutoff (R_sun) must be between 0.5 and 1.0 (e.g. 0.92).")
            return None
        if not (0.5 < canny_prob < 1.0):
            messagebox.showerror("Invalid Parameter", "Canny non-edge probability must be between 0.5 and 1.0.")
            return None

        params = cfd.DetectorParams(
            disk_fraction=min(0.98, max(0.92, limb_r)),
            background_scale=bg_scale,
            blur_sigma=blur_sigma,
            canny_non_edge_prob=canny_prob,
        )
        return params, near_r, limb_r

    def _add_files(self, paths: List[str]) -> None:
        added = 0
        for p in paths:
            ap = os.path.abspath(p)
            if ap not in self._files:
                self._files.append(ap)
                self.file_list.insert(tk.END, os.path.basename(ap))
                added += 1
        if added and not self.var_output_dir.get().strip():
            first_dir = os.path.dirname(self._files[0])
            self.var_output_dir.set(os.path.join(first_dir, "near_region_output"))
        if self._files and not self.file_list.curselection():
            self.file_list.selection_set(0)
            self._current_path = self._files[0]
        self.var_status.set(f"{len(self._files)} file(s) loaded.")

    # ---- Events ----
    def _on_add_files(self) -> None:
        ext_pattern = " ".join(f"*{e}" for e in _SUPPORTED_EXTS)
        chosen = filedialog.askopenfilenames(
            title="Select Solar FITS or Image Files",
            filetypes=[("FITS / Images", ext_pattern), ("All files", "*.*")],
        )
        if chosen:
            self._add_files(list(chosen))

    def _on_clear_files(self) -> None:
        if self._running:
            return
        self._files.clear()
        self._raw_cache.clear()
        self._orig_cache.clear()
        self._disp_u8_cache.clear()
        self._cal_cache.clear()
        self._dist_cache.clear()
        self._results.clear()
        self._current_path = None
        self.file_list.delete(0, tk.END)
        self.ax.clear()
        self.ax.set_axis_off()
        self.canvas.draw_idle()
        self.lbl_meta.config(text="")
        for item in self.tree.get_children():
            self.tree.delete(item)
        self.var_status.set("Cleared.")

    def _on_browse_output(self) -> None:
        folder = filedialog.askdirectory(title="Select Output Folder")
        if folder:
            self.var_output_dir.set(folder)

    def _on_select_file(self, _event=None) -> None:
        sel = self.file_list.curselection()
        if not sel:
            return
        self._current_path = self._files[sel[0]]
        self._refresh_preview()
        self._refresh_table()

    def _on_run_all(self) -> None:
        if self._running:
            return
        if not self._files:
            messagebox.showinfo("No Files", "Please add at least one FITS or image file first.")
            return
        parsed = self._parse_params()
        if parsed is None:
            return
        params, near_r, limb_r = parsed
        out_dir = self.var_output_dir.get().strip() or os.path.join(os.path.dirname(self._files[0]), "near_region_output")
        self.var_output_dir.set(out_dir)
        auto_save = self.var_auto_save.get()
        flip_north = self.var_flip_north.get()
        derotate = self.var_derotate_crota2.get()
        files_copy = list(self._files)

        self._running = True
        self.btn_run.config(state=tk.DISABLED)
        self.btn_recompute.config(state=tk.DISABLED)
        self.progress.config(maximum=len(files_copy), value=0)

        def worker() -> None:
            errors: List[str] = []
            processed: List[NearRegionResult] = []
            for idx, path in enumerate(files_copy, 1):
                self.root.after(0, self.var_status.set, f"[{idx}/{len(files_copy)}] Processing {os.path.basename(path)}...")
                try:
                    image, disp_u8, cal = load_calibrated_input(
                        path,
                        flip_north_up=flip_north,
                        derotate_crota2=derotate,
                    )
                    raw_det = cfd.detect(image, params)
                    res = build_near_region_result(
                        path,
                        raw_det,
                        near_r,
                        limb_r,
                        original_image=image,
                        display_u8=disp_u8,
                        calibration=cal,
                    )
                    if auto_save:
                        save_result_outputs(res, out_dir)
                    self._raw_cache[path] = raw_det
                    self._orig_cache[path] = image
                    self._disp_u8_cache[path] = disp_u8
                    self._cal_cache[path] = cal
                    self._dist_cache[(path, limb_r)] = (res.fil_dist_px, res.spot_dist_px)
                    self._results[path] = res
                    processed.append(res)
                except Exception as exc:
                    errors.append(f"{os.path.basename(path)}: {exc}")
                self.root.after(0, self.progress.config, {"value": idx})

            if auto_save and len(processed) > 1:
                save_batch_summary(processed, out_dir)

            def finish() -> None:
                self._running = False
                self.btn_run.config(state=tk.NORMAL)
                self.btn_recompute.config(state=tk.NORMAL)
                if self._current_path is None and processed:
                    self._current_path = processed[0].path
                self._refresh_preview()
                self._refresh_table()
                msg = f"Done: {len(processed)}/{len(files_copy)} file(s) processed."
                if auto_save and processed:
                    msg += f" Saved to {out_dir}"
                self.var_status.set(msg)
                if errors:
                    messagebox.showwarning("Completed with Errors", "\n".join(errors))

            self.root.after(0, finish)

        threading.Thread(target=worker, daemon=True).start()

    def _on_recompute_near(self) -> None:
        if self._running or not self._raw_cache:
            messagebox.showinfo("Nothing to Recompute", "Run Canny detection first.")
            return
        parsed = self._parse_params()
        if parsed is None:
            return
        _, near_r, limb_r = parsed
        out_dir = self.var_output_dir.get().strip()
        auto_save = self.var_auto_save.get()

        processed: List[NearRegionResult] = []
        for path, raw_det in self._raw_cache.items():
            cached = self._dist_cache.get((path, limb_r))
            res = build_near_region_result(
                path,
                raw_det,
                near_r,
                limb_r,
                cached_dists=cached,
                original_image=self._orig_cache.get(path),
                display_u8=self._disp_u8_cache.get(path),
                calibration=self._cal_cache.get(path),
            )
            self._dist_cache[(path, limb_r)] = (res.fil_dist_px, res.spot_dist_px)
            if auto_save and out_dir:
                save_result_outputs(res, out_dir)
            self._results[path] = res
            processed.append(res)

        if auto_save and out_dir and len(processed) > 1:
            save_batch_summary(processed, out_dir)

        self._refresh_preview()
        self._refresh_table()
        self.var_status.set(f"Recomputed near regions (threshold={near_r:.3f} R, limb={limb_r:.2f} R) for {len(processed)} file(s).")

    def _on_save_current(self) -> None:
        if not self._current_path or self._current_path not in self._results:
            messagebox.showinfo("No Result", "Process and select a file first.")
            return
        out_dir = self.var_output_dir.get().strip()
        if not out_dir:
            out_dir = filedialog.askdirectory(title="Select Output Folder")
            if not out_dir:
                return
            self.var_output_dir.set(out_dir)
        res = self._results[self._current_path]
        save_result_outputs(res, out_dir)
        self.var_status.set(f"Saved outputs for {res.filename} to {out_dir}")

    def _on_open_output(self) -> None:
        out_dir = self.var_output_dir.get().strip()
        if not out_dir or not os.path.isdir(out_dir):
            messagebox.showinfo("Folder Missing", "Output folder does not exist yet.")
            return
        if sys.platform.startswith("win"):
            os.startfile(out_dir)  # type: ignore[attr-defined]
        else:
            import subprocess
            subprocess.Popen(["xdg-open" if sys.platform.startswith("linux") else "open", out_dir])

    def _refresh_preview(self) -> None:
        if not self._current_path or self._current_path not in self._results:
            return
        res = self._results[self._current_path]
        rgb = render_overlay_rgb(res, mode=self.var_view_mode.get())
        self.ax.clear()
        self.ax.imshow(rgb)
        self.ax.set_axis_off()
        self.fig.tight_layout(pad=0.2)
        self.canvas.draw_idle()

        cx, cy, radius = res.geometry
        cal = res.calibration
        north_tag = "N-up" if cal.get("is_north_up") else "unflipped"
        rot_deg = float(cal.get("applied_rotation_deg", 0.0) or 0.0)
        b0_deg = float(cal.get("b0_deg", 0.0) or 0.0)
        l0_deg = float(cal.get("l0_deg", 0.0) or 0.0)
        self.lbl_meta.config(
            text=(
                f"{north_tag} | rot={rot_deg:+.2f}° | B0={b0_deg:+.2f}° L0={l0_deg:.1f}° | "
                f"R={radius:.1f} px | near={res.near_threshold_r:.3f}R ({res.near_threshold_px:.1f} px) | "
                f"Fil={res.filament_count} Spot={res.sunspot_count}"
            )
        )

    def _refresh_table(self) -> None:
        for item in self.tree.get_children():
            self.tree.delete(item)
        if not self._current_path or self._current_path not in self._results:
            return
        res = self._results[self._current_path]
        for row in res.summary_rows:
            self.tree.insert(
                "",
                tk.END,
                values=(
                    row["region"],
                    row["area_px"],
                    row["area_sph_corr_px"],
                    row["area_pct_usable_disk"],
                    row["rel_intensity_mean"],
                    row["rel_intensity_median"],
                    row["rel_intensity_std"],
                    row["rel_intensity_min"],
                ),
            )


def main(argv: Optional[List[str]] = None) -> None:
    args = list(sys.argv[1:] if argv is None else argv)
    root = tk.Tk()
    NearRegionApp(root, initial_files=args)
    root.mainloop()


if __name__ == "__main__":
    main()
