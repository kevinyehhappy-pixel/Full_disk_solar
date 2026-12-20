"""Canny-based detection of solar filaments and sunspots on full-disk images.

Pipeline
--------
1. Load the image (PNG/JPG/TIFF or FITS / .fits.fz) as float grayscale.
2. Locate the solar disk (Otsu threshold + largest contour).
3. Flatten the disk: divide by a large-scale median background, which removes
   limb darkening and instrumental vignetting. Result is relative intensity
   I / I_background (quiet Sun ~= 1.0).
4. Run Canny edge detection on the flattened, smoothed disk (limb excluded).
5. Close and fill the Canny contours. A pixel becomes a feature pixel only if
   it is darker than the quiet Sun AND lies inside / on a Canny boundary.
   This rejects bright structures (plage, flare ribbons), granular noise,
   and smooth dark gradients that have no sharp edges.
6. Keep connected components that contain a strongly dark seed, then classify:
     * sunspot  : very dark core, compact (low elongation)
     * filament : elongated dark structure
   Everything else is discarded as "other".

Outputs (in --output-dir, default = next to the input):
    <stem>_canny_edges.png       raw Canny edge map
    <stem>_filament_mask.png     binary filament mask
    <stem>_sunspot_mask.png      binary sunspot mask
    <stem>_canny_overlay.png     colour overlay (green=filament, red=sunspot)
    <stem>_canny_features.csv    per-feature measurements
    <stem>_canny_panels.png      4-panel diagnostic figure (unless --no-panels)

Usage
-----
    python canny_feature_detector.py IMAGE [--output-dir DIR] [options]
    python canny_feature_detector.py            # opens a file dialog
"""

import argparse
import csv
import math
import os
from dataclasses import dataclass, asdict
from typing import List, Optional, Tuple

import cv2
import numpy as np


# --------------------------------------------------------------------------
# Parameters
# --------------------------------------------------------------------------
@dataclass
class DetectorParams:
    """Detection parameters. Defaults follow Hao, Fang & Chen (2013),
    Solar Physics (DOI: 10.1007/s11207-013-0285-9):
      - Gaussian smoothing sigma = 1.0 (Section 3.1)
      - Canny non-edge probability = 0.98, low/high ratio = 0.4 (Section 3.1)
      - Long-to-short-axis ratio = 2.0, perimeter threshold = 25 px (Section 3.3)
    """
    disk_fraction: float = 0.95        # analyse only r < disk_fraction * R
    background_scale: float = 0.12     # median-background kernel as fraction of R
    blur_sigma: float = 1.0            # Hao et al. (2013) Sec 3.1: sigma = 1
    canny_non_edge_prob: float = 0.98  # Hao et al. (2013) Sec 3.1: p = 0.98
    canny_low_ratio: float = 0.4       # Hao et al. (2013) Sec 3.1: low = 0.4 * high
    canny_low: Optional[float] = None  # None -> automatic from non_edge_prob
    canny_high: Optional[float] = None # None -> automatic from non_edge_prob
    close_size: int = 5                # closing kernel used to join Canny edges
    min_edge_support: float = 0.5      # boundary fraction that must hit Canny
    weak_dark: float = 2.0             # weak darkness threshold  (x noise sigma)
    strong_dark: float = 4.0           # seed darkness threshold  (x noise sigma)
    min_area: int = 30                 # px; smaller components are discarded
    min_perimeter: float = 25.0        # Hao et al. (2013) Sec 3.3: 25 px
    sunspot_max_intensity: float = 0.80  # darkest I/I_bg for a sunspot core
    sunspot_max_elongation: float = 2.0  # Hao et al. (2013) Sec 3.3: axis ratio <= 2
    sunspot_max_area_frac: float = 0.002 # max sunspot area as fraction of disk
    filament_min_elongation: float = 2.0 # Hao et al. (2013) Sec 3.3: axis ratio >= 2
    filament_min_area: int = 60


@dataclass
class Feature:
    feature_id: int
    kind: str
    centroid_x: float
    centroid_y: float
    r_over_R: float
    area_px: int
    length_px: float
    width_px: float
    elongation: float
    circularity: float
    mean_rel_intensity: float
    min_rel_intensity: float
    edge_support: float
    bbox_x: int
    bbox_y: int
    bbox_w: int
    bbox_h: int


# --------------------------------------------------------------------------
# I/O
# --------------------------------------------------------------------------
_FITS_EXTENSIONS = (".fits", ".fit", ".fts", ".fz", ".fits.fz", ".fits.gz")


def load_gray_image(path: str) -> np.ndarray:
    """Return a float64 grayscale image from a raster or FITS file."""
    lower = path.lower()
    if lower.endswith(_FITS_EXTENSIONS):
        from astropy.io import fits

        with fits.open(path) as hdus:
            for hdu in hdus:
                data = getattr(hdu, "data", None)
                if data is not None and getattr(data, "ndim", 0) == 2:
                    image = np.asarray(data, dtype=np.float64)
                    image[~np.isfinite(image)] = 0.0
                    return image
        raise ValueError(f"No 2-D image HDU found in FITS file: {path}")

    encoded = np.fromfile(path, dtype=np.uint8)  # handles non-ASCII paths
    image = cv2.imdecode(encoded, cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError(f"Unsupported or invalid image file: {path}")
    if image.ndim == 3:
        code = cv2.COLOR_BGRA2GRAY if image.shape[2] == 4 else cv2.COLOR_BGR2GRAY
        image = cv2.cvtColor(image, code)
    return image.astype(np.float64)


def _write_png(path: str, image: np.ndarray) -> None:
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise OSError(f"Could not encode image: {path}")
    encoded.tofile(path)


def _to_uint8(image: np.ndarray, mask: Optional[np.ndarray] = None,
              percentiles: Tuple[float, float] = (0.5, 99.5)) -> np.ndarray:
    values = image[mask] if mask is not None else image.ravel()
    lo, hi = np.percentile(values, percentiles)
    if hi <= lo:
        hi = lo + 1.0
    return np.clip((image - lo) * 255.0 / (hi - lo), 0, 255).astype(np.uint8)


# --------------------------------------------------------------------------
# Disk geometry and flattening
# --------------------------------------------------------------------------
def find_solar_disk(image: np.ndarray) -> Tuple[float, float, float]:
    """Return (cx, cy, radius) of the solar disk in pixels."""
    u8 = _to_uint8(image, percentiles=(1.0, 99.9))
    u8 = cv2.GaussianBlur(u8, (0, 0), 3)
    _, binary = cv2.threshold(u8, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    binary = cv2.morphologyEx(
        binary, cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)),
    )
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_NONE)
    if not contours:
        raise ValueError("Could not locate the solar disk.")
    disk = max(contours, key=cv2.contourArea)
    if len(disk) >= 5:
        (cx, cy), (a, b), _ = cv2.fitEllipse(disk)
        radius = 0.25 * (a + b)
    else:
        (cx, cy), radius = cv2.minEnclosingCircle(disk)
    return float(cx), float(cy), float(radius)


def radial_distance(shape: Tuple[int, int], cx: float, cy: float) -> np.ndarray:
    yy, xx = np.indices(shape, dtype=np.float64)
    return np.hypot(xx - cx, yy - cy)


def radial_profile_correction(image: np.ndarray, r: np.ndarray,
                              disk_mask: np.ndarray) -> np.ndarray:
    """Divide out the azimuthal-median limb-darkening profile."""
    rbin = r.astype(np.int32)
    sel = disk_mask
    n_bins = int(rbin[sel].max()) + 1
    order = np.argsort(rbin[sel], kind="stable")
    sorted_bins = rbin[sel][order]
    sorted_vals = image[sel][order]
    splits = np.searchsorted(sorted_bins, np.arange(n_bins + 1))
    profile = np.full(n_bins, np.nan)
    for b in range(n_bins):
        chunk = sorted_vals[splits[b]:splits[b + 1]]
        if chunk.size:
            profile[b] = np.median(chunk)
    valid = np.isfinite(profile)
    profile = np.interp(np.arange(n_bins), np.nonzero(valid)[0], profile[valid])
    # light smoothing along radius
    kernel = np.ones(5) / 5.0
    profile = np.convolve(np.pad(profile, 2, mode="edge"), kernel, "valid")
    profile[profile <= 0] = np.median(profile)

    out = np.ones_like(image)
    out[sel] = image[sel] / profile[rbin[sel]]
    return out


def flatten_disk(image: np.ndarray, disk_mask: np.ndarray,
                 radius: float, scale: float,
                 r: Optional[np.ndarray] = None) -> np.ndarray:
    """Remove limb darkening (radial profile) and residual large-scale
    non-radial gradients (median background) -> relative intensity."""
    if r is not None:
        image = radial_profile_correction(image, r, disk_mask)
    work = image.copy()
    fill_value = float(np.median(image[disk_mask]))
    work[~disk_mask] = fill_value  # prevent the dark sky leaking inward

    # Median filter on a down-sampled copy for speed.
    factor = max(1, int(round(radius / 250.0)))
    small = cv2.resize(work.astype(np.float32),
                       (work.shape[1] // factor, work.shape[0] // factor),
                       interpolation=cv2.INTER_AREA)
    ksize = int(round(scale * radius / factor)) | 1
    ksize = max(5, ksize)
    # cv2.medianBlur supports large kernels only on uint8. The background is
    # smooth, so 8-bit quantisation followed by a Gaussian is accurate enough.
    lo, hi = float(small.min()), float(small.max())
    small_u8 = np.clip((small - lo) / max(hi - lo, 1e-9) * 255.0, 0, 255
                       ).astype(np.uint8)
    bg_small = cv2.medianBlur(small_u8, ksize).astype(np.float32)
    bg_small = cv2.GaussianBlur(bg_small, (0, 0), ksize / 4.0)
    bg_small = bg_small / 255.0 * (hi - lo) + lo
    background = cv2.resize(bg_small, (image.shape[1], image.shape[0]),
                            interpolation=cv2.INTER_CUBIC).astype(np.float64)
    background[background <= 0] = fill_value

    relative = image / background
    relative[~disk_mask] = 1.0
    return relative


def robust_sigma(values: np.ndarray) -> float:
    med = np.median(values)
    return float(1.4826 * np.median(np.abs(values - med))) or 1e-3


# --------------------------------------------------------------------------
# Canny segmentation
# --------------------------------------------------------------------------
def run_canny(relative: np.ndarray, disk_mask: np.ndarray,
              params: DetectorParams) -> Tuple[np.ndarray, float, float]:
    """Canny on the flattened disk. Returns (edges, low, high)."""
    u8 = _to_uint8(relative, disk_mask, percentiles=(0.2, 99.8))
    u8[~disk_mask] = int(np.median(u8[disk_mask]))
    smooth = cv2.GaussianBlur(u8, (0, 0), params.blur_sigma)

    low, high = params.canny_low, params.canny_high
    if low is None or high is None:
        gx = cv2.Sobel(smooth, cv2.CV_64F, 1, 0, ksize=3)
        gy = cv2.Sobel(smooth, cv2.CV_64F, 0, 1, ksize=3)
        mag = np.hypot(gx, gy)[disk_mask]
        # Hao et al. (2013) Sec 3.1: choose high threshold at the non-edge
        # probability quantile (default 0.98 -> 98th percentile) and
        # low threshold = 0.4 * high.
        auto_high = float(np.percentile(mag, params.canny_non_edge_prob * 100.0))
        auto_low = params.canny_low_ratio * auto_high
        high = auto_high if high is None else high
        low = auto_low if low is None else low

    edges = cv2.Canny(smooth, low, high, L2gradient=True)
    edges[~disk_mask] = 0
    return edges, float(low), float(high)


def fill_holes(binary: np.ndarray) -> np.ndarray:
    """Fill regions enclosed by foreground (binary is uint8 0/255)."""
    h, w = binary.shape
    flood = binary.copy()
    canvas = np.zeros((h + 2, w + 2), np.uint8)
    cv2.floodFill(flood, canvas, (0, 0), 255)
    return binary | cv2.bitwise_not(flood)


def segment_dark_features(relative: np.ndarray, edges: np.ndarray,
                          disk_mask: np.ndarray, sigma: float,
                          params: DetectorParams):
    """Combine Canny boundaries with a darkness criterion."""
    contrast = relative - 1.0
    weak = (contrast < -params.weak_dark * sigma) & disk_mask
    strong = (contrast < -params.strong_dark * sigma) & disk_mask

    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                  (params.close_size, params.close_size))
    near_edge = cv2.dilate(edges, k) > 0

    # (a) Dark pixels enclosed by a closed Canny contour, or right on one.
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, k)
    enclosed = fill_holes(closed) > 0
    canny_bounded = weak & (enclosed | near_edge)

    # (b) Dark blobs whose outline is traced by Canny edges even though the
    #     contour is not closed (e.g. sunspots embedded in bright plage,
    #     where Canny edges merge with the surrounding network).
    weak_u8 = cv2.morphologyEx(
        weak.astype(np.uint8), cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    n_w, lab_w = cv2.connectedComponents(weak_u8, connectivity=8)
    inner = cv2.erode(weak_u8, None)
    boundary = (weak_u8 > 0) & (inner == 0)
    total = np.bincount(lab_w[boundary], minlength=n_w).astype(float)
    hits = np.bincount(lab_w[boundary & near_edge], minlength=n_w)
    support = np.divide(hits, total, out=np.zeros(n_w), where=total > 0)
    supported = support >= params.min_edge_support
    supported[0] = False
    edge_traced = supported[lab_w]

    candidate = (canny_bounded | edge_traced).astype(np.uint8)
    candidate = cv2.morphologyEx(
        candidate, cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
    )
    n, labels, stats, _ = cv2.connectedComponentsWithStats(candidate, 8)

    # Keep only components containing a strong-dark seed (hysteresis).
    seeded = np.zeros(n, dtype=bool)
    seeded[np.unique(labels[strong])] = True
    seeded[0] = False
    keep = seeded & (stats[:, cv2.CC_STAT_AREA] >= params.min_area)
    return labels, keep, near_edge


def shape_metrics(component: np.ndarray) -> Tuple[float, float, float, float, float]:
    """Return (length, width, elongation, circularity, perimeter) for a 0/1 mask."""
    ys, xs = np.nonzero(component)
    if xs.size < 3:
        return 1.0, 1.0, 1.0, 1.0, float(xs.size)
    cov = np.cov(np.vstack([xs, ys]))
    evals = np.sort(np.linalg.eigvalsh(cov))[::-1]
    evals = np.maximum(evals, 1e-6)
    length = 4.0 * math.sqrt(evals[0])
    width = 4.0 * math.sqrt(evals[1])
    elongation = math.sqrt(evals[0] / evals[1])

    contours, _ = cv2.findContours(component.astype(np.uint8),
                                   cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    perim = float(sum(cv2.arcLength(c, True) for c in contours))
    circularity = 4.0 * math.pi * xs.size / perim ** 2 if perim > 0 else 0.0
    return length, width, elongation, min(circularity, 1.0), perim


def classify(relative: np.ndarray, labels: np.ndarray, keep: np.ndarray,
             near_edge: np.ndarray, geometry: Tuple[float, float, float],
             disk_area: float, params: DetectorParams):
    cx, cy, radius = geometry
    filament_mask = np.zeros(labels.shape, np.uint8)
    sunspot_mask = np.zeros(labels.shape, np.uint8)
    features: List[Feature] = []

    for label in np.nonzero(keep)[0]:
        comp = labels == label
        ys, xs = np.nonzero(comp)
        values = relative[comp]
        area = int(xs.size)
        length, width, elong, circ, perim = shape_metrics(comp)
        min_i = float(np.percentile(values, 2))  # robust "darkest" value
        mean_i = float(values.mean())

        boundary = comp & ~cv2.erode(comp.astype(np.uint8), None).astype(bool)
        support = float(near_edge[boundary].mean()) if boundary.any() else 0.0

        if (min_i <= params.sunspot_max_intensity
                and elong <= params.sunspot_max_elongation
                and area <= params.sunspot_max_area_frac * disk_area):
            kind = "sunspot"
            sunspot_mask[comp] = 255
        elif (elong >= params.filament_min_elongation
              and perim >= params.min_perimeter
              and area >= params.filament_min_area):
            kind = "filament"
            filament_mask[comp] = 255
        else:
            continue  # other dark structure (fibrils, pores, noise)

        x0, y0 = int(xs.min()), int(ys.min())
        mx, my = float(xs.mean()), float(ys.mean())
        features.append(Feature(
            feature_id=len(features) + 1, kind=kind,
            centroid_x=round(mx, 2), centroid_y=round(my, 2),
            r_over_R=round(math.hypot(mx - cx, my - cy) / radius, 4),
            area_px=area, length_px=round(length, 2), width_px=round(width, 2),
            elongation=round(elong, 3), circularity=round(circ, 3),
            mean_rel_intensity=round(mean_i, 4),
            min_rel_intensity=round(min_i, 4),
            edge_support=round(support, 3),
            bbox_x=x0, bbox_y=y0,
            bbox_w=int(xs.max()) - x0 + 1, bbox_h=int(ys.max()) - y0 + 1,
        ))
    return filament_mask, sunspot_mask, features


# --------------------------------------------------------------------------
# Visualisation
# --------------------------------------------------------------------------
def make_overlay(display: np.ndarray, edges: np.ndarray,
                 filament_mask: np.ndarray, sunspot_mask: np.ndarray,
                 features: List[Feature], geometry) -> np.ndarray:
    overlay = cv2.cvtColor(display, cv2.COLOR_GRAY2BGR)
    overlay[edges > 0] = (0.6 * overlay[edges > 0]
                          + 0.4 * np.array([255, 255, 0])).astype(np.uint8)

    for mask, colour in ((filament_mask, (0, 255, 0)),
                         (sunspot_mask, (0, 0, 255))):
        sel = mask > 0
        overlay[sel] = (0.55 * overlay[sel] + 0.45 * np.array(colour)
                        ).astype(np.uint8)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(overlay, contours, -1, colour, 2)

    cx, cy, r = geometry
    cv2.circle(overlay, (int(round(cx)), int(round(cy))), int(round(r)),
               (255, 128, 0), 1)
    scale = max(0.5, display.shape[0] / 2000.0)
    for f in features:
        colour = (0, 255, 0) if f.kind == "filament" else (0, 0, 255)
        cv2.putText(overlay, f"{f.kind[0].upper()}{f.feature_id}",
                    (f.bbox_x + f.bbox_w + 3, f.bbox_y + 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6 * scale, colour,
                    max(1, int(2 * scale)), cv2.LINE_AA)
    return overlay


def save_panels(path: str, original_u8, relative_u8, edges, overlay) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(14, 14))
    panels = [
        (original_u8, "Original", "gray"),
        (relative_u8, "Flattened (limb-darkening removed)", "gray"),
        (edges, "Canny edges", "gray"),
        (cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB),
         "Detected: green = filament, red = sunspot", None),
    ]
    for ax, (img, title, cmap) in zip(axes.ravel(), panels):
        ax.imshow(img, cmap=cmap)
        ax.set_title(title)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


# --------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------
def detect(image: np.ndarray, params: DetectorParams):
    geometry = find_solar_disk(image)
    cx, cy, radius = geometry
    r = radial_distance(image.shape, cx, cy)
    full_disk = r < radius * 0.995
    analysis_mask = r < radius * params.disk_fraction

    relative = flatten_disk(image, full_disk, radius,
                            params.background_scale, r)
    sigma = robust_sigma(relative[analysis_mask] - 1.0)

    edges, low, high = run_canny(relative, analysis_mask, params)
    labels, keep, near_edge = segment_dark_features(
        relative, edges, analysis_mask, sigma, params)
    filament_mask, sunspot_mask, features = classify(
        relative, labels, keep, near_edge, geometry,
        float(analysis_mask.sum()), params)

    return {
        "geometry": geometry, "relative": relative, "sigma": sigma,
        "analysis_mask": analysis_mask, "edges": edges,
        "canny_low": low, "canny_high": high,
        "filament_mask": filament_mask, "sunspot_mask": sunspot_mask,
        "features": features,
    }


def analyze_file(path: str, output_dir: Optional[str],
                 params: DetectorParams, panels: bool = True) -> dict:
    image = load_gray_image(path)
    result = detect(image, params)

    name = os.path.basename(path)
    for ext in (".fits.fz", ".fits.gz"):
        if name.lower().endswith(ext):
            name = name[: -len(ext)]
            break
    stem = os.path.splitext(name)[0]
    out = os.path.abspath(output_dir or os.path.dirname(os.path.abspath(path)))
    os.makedirs(out, exist_ok=True)

    mask = result["analysis_mask"]
    original_u8 = _to_uint8(image, radial_distance(
        image.shape, *result["geometry"][:2]) < result["geometry"][2])
    relative_u8 = _to_uint8(result["relative"], mask, (0.5, 99.5))
    overlay = make_overlay(original_u8, result["edges"],
                           result["filament_mask"], result["sunspot_mask"],
                           result["features"], result["geometry"])

    paths = {
        "edges": os.path.join(out, f"{stem}_canny_edges.png"),
        "filament_mask": os.path.join(out, f"{stem}_filament_mask.png"),
        "sunspot_mask": os.path.join(out, f"{stem}_sunspot_mask.png"),
        "overlay": os.path.join(out, f"{stem}_canny_overlay.png"),
        "csv": os.path.join(out, f"{stem}_canny_features.csv"),
    }
    _write_png(paths["edges"], result["edges"])
    _write_png(paths["filament_mask"], result["filament_mask"])
    _write_png(paths["sunspot_mask"], result["sunspot_mask"])
    _write_png(paths["overlay"], overlay)

    with open(paths["csv"], "w", newline="", encoding="utf-8-sig") as fh:
        fields = list(Feature.__dataclass_fields__)
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for f in result["features"]:
            writer.writerow(asdict(f))

    if panels:
        paths["panels"] = os.path.join(out, f"{stem}_canny_panels.png")
        save_panels(paths["panels"], original_u8, relative_u8,
                    result["edges"], overlay)

    result["paths"] = paths
    return result


def _pick_file() -> Optional[str]:
    import tkinter as tk
    from tkinter import filedialog

    root = tk.Tk()
    root.withdraw()
    path = filedialog.askopenfilename(
        title="Select a full-disk solar image",
        filetypes=[("Solar images",
                    "*.png *.jpg *.jpeg *.tif *.tiff *.bmp *.fits *.fit *.fts *.fz"),
                   ("All files", "*.*")],
    )
    root.destroy()
    return path or None


def main(argv: Optional[List[str]] = None) -> None:
    d = DetectorParams()
    p = argparse.ArgumentParser(
        description="Detect solar filaments and sunspots with Canny edges.")
    p.add_argument("image", nargs="?", help="input image (PNG/JPG/TIFF/FITS)")
    p.add_argument("--output-dir", default=None)
    p.add_argument("--canny-low", type=float, default=None,
                   help="Canny low threshold (default: automatic)")
    p.add_argument("--canny-high", type=float, default=None,
                   help="Canny high threshold (default: automatic)")
    p.add_argument("--blur-sigma", type=float, default=d.blur_sigma)
    p.add_argument("--disk-fraction", type=float, default=d.disk_fraction)
    p.add_argument("--weak-dark", type=float, default=d.weak_dark,
                   help="weak darkness threshold in noise sigmas")
    p.add_argument("--strong-dark", type=float, default=d.strong_dark,
                   help="seed darkness threshold in noise sigmas")
    p.add_argument("--min-area", type=int, default=d.min_area)
    p.add_argument("--sunspot-max-intensity", type=float,
                   default=d.sunspot_max_intensity,
                   help="max relative intensity of a sunspot core")
    p.add_argument("--filament-min-elongation", type=float,
                   default=d.filament_min_elongation)
    p.add_argument("--no-panels", action="store_true",
                   help="skip the matplotlib diagnostic figure")
    args = p.parse_args(argv)

    path = args.image or _pick_file()
    if not path:
        p.error("no input image given")

    params = DetectorParams(
        disk_fraction=args.disk_fraction, blur_sigma=args.blur_sigma,
        canny_low=args.canny_low, canny_high=args.canny_high,
        weak_dark=args.weak_dark, strong_dark=args.strong_dark,
        min_area=args.min_area,
        sunspot_max_intensity=args.sunspot_max_intensity,
        filament_min_elongation=args.filament_min_elongation,
    )
    result = analyze_file(path, args.output_dir, params,
                          panels=not args.no_panels)

    cx, cy, r = result["geometry"]
    feats = result["features"]
    print(f"Disk centre=({cx:.1f}, {cy:.1f})  radius={r:.1f}px  "
          f"noise sigma={result['sigma']:.4f}")
    print(f"Canny thresholds: low={result['canny_low']:.1f} "
          f"high={result['canny_high']:.1f}")
    print(f"Filaments: {sum(f.kind == 'filament' for f in feats)}   "
          f"Sunspots: {sum(f.kind == 'sunspot' for f in feats)}")
    for key, value in result["paths"].items():
        print(f"  {key:14s} {value}")


if __name__ == "__main__":
    main()
