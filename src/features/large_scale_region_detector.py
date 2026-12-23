"""Unified full-disk solar large-scale region detector & parameterized near-region maps.

Extends `src/features/canny_feature_detector.py` (Hao, Fang & Chen 2013) and
`apps/canny_near_region_gui.py` conventions (`fil_struct`, `fil_near`,
`spot_struct`, `spot_near`, `far_mask`) with:
1. Bright Active Region Plage detection (`ar_plage_struct`, `ar_plage_near`) on
   the same limb-darkening-flattened `relative = I / I_bg` map via hysteresis
   bright thresholding, morphological ellipse closing, and area filtering.
   Mutually exclusive core priority: `sunspot > filament > active_region`.
2. Extreme flare-ribbon / bright-pixel flagging (`flare_mask`, `is_flare_frame`,
   `flare_pixel_frac`) so eruptive flare frames can be flagged or excluded.
3. Exact spherical geodesic (`dist_metric="geodesic"`, 3D unit-sphere great-circle
   distance via `scipy.spatial.cKDTree` on boundary pixels) and Euclidean pixel
   (`dist_metric="pixel"`, `cv2.distanceTransform`) distance maps in `R_sun` units,
   plus structure-scaled distances (`dist_over_r_struct = d / R_eq`) using
   foreshortening-corrected component equivalent radii `R_eq`.
4. Instant zero-recompute patch-level classification (`classify_patches_by_zone`)
   and non-overlapping concentric shell slicing (`classify_concentric_shells`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree

from . import canny_feature_detector as cfd


_VALID_STRUCTURES = ("filament", "sunspot", "active_region")
_STRUCTURE_ALIASES = {
    "filament": "filament",
    "fil": "filament",
    "sunspot": "sunspot",
    "spot": "sunspot",
    "active_region": "active_region",
    "ar": "active_region",
    "ar_plage": "active_region",
    "plage": "active_region",
}


@dataclass
class LargeScaleParams:
    """Parameters for unified large-scale solar structure & near-region detection."""

    # Disk geometry / Canny dark-feature parameters (Hao et al. 2013 defaults)
    limb_cutoff_r: float = 0.92
    disk_fraction: float = 0.95
    background_scale: float = 0.12
    blur_sigma: float = 1.0
    canny_non_edge_prob: float = 0.98
    canny_low_ratio: float = 0.4
    canny_low: Optional[float] = None
    canny_high: Optional[float] = None
    weak_dark: float = 2.0
    strong_dark: float = 4.0

    # Bright Active Region / Plage parameters
    include_plage: bool = True
    ar_method: str = "hysteresis"  # "hysteresis" (active); "kmeans" / "ml_unet" (reserved hooks)
    plage_weak_sigma: float = 2.5
    plage_strong_sigma: float = 4.5
    plage_close_frac: float = 0.01
    plage_min_area_px: int = 150
    plage_min_area_frac: float = 0.0005

    # Flare-ribbon / extreme-bright flagging
    flare_rel_threshold: float = 1.8
    flare_sigma: float = 10.0
    flare_max_frac: float = 0.002

    # Distance metric & structure-scaled equivalent-radius bounds
    dist_metric: str = "geodesic"  # "geodesic" or "pixel"
    r_eq_min_frac: float = 0.008
    r_eq_max_frac: float = 0.15
    default_near_radius_r: float = 0.05
    kdtree_workers: int = -1


@dataclass
class LargeScaleResult:
    """Per-frame large-scale structure masks, flare flags, and continuous distance maps."""

    geometry: Tuple[float, float, float]  # (cx, cy, rsun_px)
    usable_mask: np.ndarray               # bool (r <= limb_cutoff_r * R)
    relative: np.ndarray                  # float64 flattened I / I_bg
    sigma: float                          # MAD noise sigma of (relative - 1.0)
    edges: np.ndarray                     # uint8 Canny edges
    fil_struct: np.ndarray                # bool
    spot_struct: np.ndarray               # bool
    ar_plage_struct: np.ndarray           # bool
    flare_mask: np.ndarray                # bool
    is_flare_frame: bool
    flare_pixel_frac: float
    fil_count: int
    spot_count: int
    ar_plage_count: int
    dist_fil_R: np.ndarray                # float32 distance in R_sun units
    dist_spot_R: np.ndarray               # float32 distance in R_sun units
    dist_ar_R: np.ndarray                 # float32 distance in R_sun units
    dist_large_R: np.ndarray              # float32 min distance over active large-scale masks
    dist_over_r_struct: np.ndarray        # float32 d / R_eq to nearest large-scale component

    # Convenience masks at default_near_radius_r (matching canny_near_region_gui.py)
    fil_near: np.ndarray
    spot_near: np.ndarray
    ar_plage_near: np.ndarray
    far_mask: np.ndarray

    # Per-structure d / R_eq maps for subset-aware r_struct classification
    dist_fil_over_r_struct: np.ndarray
    dist_spot_over_r_struct: np.ndarray
    dist_ar_over_r_struct: np.ndarray

    # Metadata
    dist_metric: str = "geodesic"
    ar_method: str = "hysteresis"
    b0_deg: float = 0.0
    canny_low: float = 0.0
    canny_high: float = 0.0
    component_radii_R: Dict[str, List[float]] = field(default_factory=dict)


def _normalize_selected_structures(selected_structures: Sequence[str]) -> Tuple[str, ...]:
    out: List[str] = []
    for raw in selected_structures:
        key = _STRUCTURE_ALIASES.get(str(raw).strip().lower())
        if key is None:
            raise ValueError(
                f"Unknown structure name {raw!r}; expected one of {_VALID_STRUCTURES}."
            )
        if key not in out:
            out.append(key)
    return tuple(out)


def _run_canny_dark_detection(
    image: np.ndarray,
    det_params: cfd.DetectorParams,
    geometry: Optional[Tuple[float, float, float]],
) -> dict:
    """Run `canny_feature_detector` reusing its exact pipeline, honoring supplied geometry."""
    if geometry is None:
        return cfd.detect(image, det_params)

    cx, cy, radius = (float(geometry[0]), float(geometry[1]), float(geometry[2]))
    geom = (cx, cy, radius)
    r = cfd.radial_distance(image.shape, cx, cy)
    full_disk = r < radius * 0.995
    analysis_mask = r < radius * det_params.disk_fraction

    relative = cfd.flatten_disk(
        image, full_disk, radius, det_params.background_scale, r
    )
    sigma = cfd.robust_sigma(relative[analysis_mask] - 1.0)
    edges, low, high = cfd.run_canny(relative, analysis_mask, det_params)
    labels, keep, near_edge = cfd.segment_dark_features(
        relative, edges, analysis_mask, sigma, det_params
    )
    filament_mask, sunspot_mask, features = cfd.classify(
        relative,
        labels,
        keep,
        near_edge,
        geom,
        float(analysis_mask.sum()),
        det_params,
    )
    return {
        "geometry": geom,
        "relative": relative,
        "sigma": sigma,
        "analysis_mask": analysis_mask,
        "edges": edges,
        "canny_low": low,
        "canny_high": high,
        "filament_mask": filament_mask,
        "sunspot_mask": sunspot_mask,
        "features": features,
    }


def _detect_ar_plage(
    relative: np.ndarray,
    usable_mask: np.ndarray,
    sigma: float,
    radius: float,
    params: LargeScaleParams,
    exclude_mask: np.ndarray,
) -> np.ndarray:
    """Detect bright Active Region plage on the flattened `relative = I / I_bg` map.

    Supports pluggable `params.ar_method`:
      - ``"hysteresis"`` (default): classical robust-sigma bright hysteresis +
        morphological ellipse closing + minimum area filter (Chatzistergos et al. 2019).
      - ``"kmeans"`` / ``"ml_unet"``: reserved extension hooks for future unsupervised
        or deep-learning AR segmentation models sharing the exact same return contract
        (boolean mask of shape `relative.shape` inside `usable_mask & ~exclude_mask`).
    """
    method = str(getattr(params, "ar_method", "hysteresis") or "hysteresis").strip().lower()
    if method in ("kmeans", "ml_unet"):
        raise NotImplementedError(
            f"AR detection method '{method}' is a reserved pluggable hook and is not yet "
            "implemented/trained. Expected contract: (relative, usable_mask, sigma, radius, "
            "params, exclude_mask) -> bool mask matching relative.shape. "
            "Use ar_method='hysteresis' for rule-based bright-plage detection."
        )
    if method != "hysteresis":
        raise ValueError(
            f"Unknown ar_method {params.ar_method!r}; expected 'hysteresis' "
            "(or reserved hooks 'kmeans', 'ml_unet')."
        )

    if not params.include_plage or not np.any(usable_mask):
        return np.zeros(relative.shape, dtype=bool)

    contrast = relative - 1.0
    weak_bright = usable_mask & (contrast > params.plage_weak_sigma * sigma)
    strong_bright = usable_mask & (contrast > params.plage_strong_sigma * sigma)

    if not np.any(strong_bright):
        return np.zeros(relative.shape, dtype=bool)

    # Hysteresis: keep 8-connected weak_bright components seeded by strong_bright
    n_comp, labels = cv2.connectedComponents(weak_bright.astype(np.uint8), connectivity=8)
    seeded = np.zeros(n_comp, dtype=bool)
    seeded[np.unique(labels[strong_bright])] = True
    seeded[0] = False
    plage = seeded[labels]

    if not np.any(plage):
        return np.zeros(relative.shape, dtype=bool)

    # Morphological ellipse closing (~0.01 * R) to merge fragmented plage islands
    ksize = max(3, int(round(params.plage_close_frac * radius)) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    plage_u8 = cv2.morphologyEx(plage.astype(np.uint8), cv2.MORPH_CLOSE, kernel)
    plage_closed = (plage_u8 > 0) & usable_mask

    # Area filter: >= max(150, 0.0005 * disk_area)
    disk_area = float(np.count_nonzero(usable_mask))
    min_area = max(
        int(params.plage_min_area_px),
        int(round(params.plage_min_area_frac * disk_area)),
    )
    n_c, lab_c, stats_c, _ = cv2.connectedComponentsWithStats(
        plage_closed.astype(np.uint8), connectivity=8
    )
    keep = stats_c[:, cv2.CC_STAT_AREA] >= min_area
    keep[0] = False
    ar_plage = keep[lab_c]

    # Enforce mutually exclusive core priority: sunspot > filament > active_region
    ar_plage = ar_plage & (~exclude_mask) & usable_mask
    return ar_plage


def _component_equiv_radii_R(
    struct_mask: np.ndarray,
    foreshortening_map: np.ndarray,
    radius: float,
    r_eq_min_frac: float,
    r_eq_max_frac: float,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """Label connected components and compute clipped spherical equivalent radii in R_sun."""
    if not np.any(struct_mask):
        return np.zeros(struct_mask.shape, dtype=np.int32), np.empty(0, dtype=np.float32), 0

    n_comp, labels = cv2.connectedComponents(struct_mask.astype(np.uint8), connectivity=8)
    count = int(n_comp - 1)
    if count <= 0:
        return labels, np.empty(0, dtype=np.float32), 0

    # Foreshortening-corrected spherical area in pixel^2 units per component
    sph_areas_px2 = np.bincount(
        labels.ravel(),
        weights=foreshortening_map.ravel(),
        minlength=n_comp,
    )
    r_eq_px = np.sqrt(np.maximum(sph_areas_px2, 0.0) / math.pi)
    r_eq_min_px = float(r_eq_min_frac) * float(radius)
    r_eq_max_px = float(r_eq_max_frac) * float(radius)
    r_eq_clipped_R = np.clip(r_eq_px, r_eq_min_px, r_eq_max_px) / max(float(radius), 1e-6)
    r_eq_clipped_R[0] = 1.0  # background placeholder (unused)
    return labels, r_eq_clipped_R.astype(np.float32), count


def _boundary_mask(struct_mask: np.ndarray) -> np.ndarray:
    """Return 1-pixel inner boundary of a boolean mask."""
    u8 = struct_mask.astype(np.uint8)
    eroded = cv2.erode(u8, np.ones((3, 3), dtype=np.uint8))
    boundary = struct_mask & (eroded == 0)
    return boundary if np.any(boundary) else struct_mask


def _compute_structure_distances(
    struct_mask: np.ndarray,
    usable_mask: np.ndarray,
    nx_map: np.ndarray,
    ny_map: np.ndarray,
    nz_map: np.ndarray,
    usable_xyz: np.ndarray,
    foreshortening_map: np.ndarray,
    radius: float,
    params: LargeScaleParams,
) -> Tuple[np.ndarray, np.ndarray, int, List[float]]:
    """Compute `(dist_R, dist_over_r_struct, count, comp_radii_R)` for one structure type."""
    shape = struct_mask.shape
    labels, r_eq_R, count = _component_equiv_radii_R(
        struct_mask,
        foreshortening_map,
        radius,
        params.r_eq_min_frac,
        params.r_eq_max_frac,
    )
    if count == 0:
        inf_map = np.full(shape, np.inf, dtype=np.float32)
        return inf_map, inf_map.copy(), 0, []

    radii_list = [float(v) for v in r_eq_R[1:]]
    metric = str(params.dist_metric).strip().lower()

    if metric == "geodesic":
        bmask = _boundary_mask(struct_mask)
        b_pts = np.column_stack([nx_map[bmask], ny_map[bmask], nz_map[bmask]]).astype(
            np.float32, copy=False
        )
        b_comp_ids = labels[bmask]

        tree = cKDTree(b_pts)
        workers = int(params.kdtree_workers) if params.kdtree_workers else 1
        chord, nearest_idx = tree.query(usable_xyz, workers=workers)
        geod_R = (2.0 * np.arcsin(np.clip(0.5 * chord, 0.0, 1.0))).astype(np.float32)
        nearest_r_eq = r_eq_R[b_comp_ids[nearest_idx]]
        geod_over_req = (geod_R / np.maximum(nearest_r_eq, 1e-6)).astype(np.float32)

        dist_R = np.full(shape, np.inf, dtype=np.float32)
        dist_over_req = np.full(shape, np.inf, dtype=np.float32)
        dist_R[usable_mask] = geod_R
        dist_over_req[usable_mask] = geod_over_req
        dist_R[struct_mask] = 0.0
        dist_over_req[struct_mask] = 0.0
        return dist_R, dist_over_req, count, radii_list

    if metric == "pixel":
        inv = (~struct_mask).astype(np.uint8)
        dist_px = cv2.distanceTransform(inv, cv2.DIST_L2, 5).astype(np.float32)
        dist_R = (dist_px / max(float(radius), 1e-6)).astype(np.float32)
        dist_R[~usable_mask] = np.inf
        dist_R[struct_mask] = 0.0

        # Voronoi nearest-component index for R_eq scaling
        _, nearest_yx = distance_transform_edt(~struct_mask, return_indices=True)
        nearest_comp = labels[nearest_yx[0], nearest_yx[1]]
        nearest_r_eq = r_eq_R[nearest_comp]
        dist_over_req = (dist_R / np.maximum(nearest_r_eq, 1e-6)).astype(np.float32)
        dist_over_req[~usable_mask] = np.inf
        dist_over_req[struct_mask] = 0.0
        return dist_R, dist_over_req, count, radii_list

    raise ValueError(f"Unsupported dist_metric {params.dist_metric!r}; use 'geodesic' or 'pixel'.")


def detect_large_scale_regions(
    image: np.ndarray,
    params: Optional[LargeScaleParams] = None,
    geometry: Optional[Tuple[float, float, float]] = None,
    b0_deg: float = 0.0,
) -> LargeScaleResult:
    """Detect filaments, sunspots, bright AR plage, flare pixels, and continuous distance maps.

    Parameters
    ----------
    image : np.ndarray
        2-D full-disk solar image (float or uint8, oriented North-up).
    params : LargeScaleParams, optional
        Detection and distance-metric parameters.
    geometry : (cx, cy, rsun_px), optional
        Calibrated solar disk center & radius in pixels. If omitted, fitted via
        `canny_feature_detector.find_solar_disk()`.
    b0_deg : float, default 0.0
        Solar B0 angle (deg) recorded in result metadata. Note: great-circle
        geodesic distance on the unit sphere is rotationally invariant to B0.
    """
    cfg = params if params is not None else LargeScaleParams()
    img_f64 = np.asarray(image, dtype=np.float64)
    if img_f64.ndim != 2:
        raise ValueError(f"Expected 2-D solar image, got shape {img_f64.shape}.")

    det_params = cfd.DetectorParams(
        disk_fraction=min(0.98, max(cfg.disk_fraction, cfg.limb_cutoff_r)),
        background_scale=cfg.background_scale,
        blur_sigma=cfg.blur_sigma,
        canny_non_edge_prob=cfg.canny_non_edge_prob,
        canny_low_ratio=cfg.canny_low_ratio,
        canny_low=cfg.canny_low,
        canny_high=cfg.canny_high,
        weak_dark=cfg.weak_dark,
        strong_dark=cfg.strong_dark,
    )
    raw = _run_canny_dark_detection(img_f64, det_params, geometry)
    geom = raw["geometry"]
    cx, cy, radius = geom
    relative = raw["relative"]
    sigma = float(raw["sigma"])
    edges = raw["edges"]

    h, w = relative.shape
    yy, xx = np.indices((h, w), dtype=np.float32)
    nx_map = (xx - np.float32(cx)) / np.float32(max(radius, 1e-6))
    ny_map = -(yy - np.float32(cy)) / np.float32(max(radius, 1e-6))
    r2_map = nx_map * nx_map + ny_map * ny_map
    usable_mask = r2_map <= np.float32(cfg.limb_cutoff_r ** 2)
    nz_map = np.sqrt(np.maximum(np.float32(0.0), np.float32(1.0) - np.minimum(r2_map, np.float32(1.0))))
    foreshortening_map = (1.0 / np.maximum(nz_map, np.float32(1e-3))).astype(np.float32)
    foreshortening_map[~usable_mask] = 0.0

    # Mutually exclusive core masks with priority: sunspot > filament > active_region
    spot_struct = (raw["sunspot_mask"] > 0) & usable_mask
    fil_struct = (raw["filament_mask"] > 0) & usable_mask & (~spot_struct)
    ar_plage_struct = _detect_ar_plage(
        relative=relative,
        usable_mask=usable_mask,
        sigma=sigma,
        radius=radius,
        params=cfg,
        exclude_mask=(spot_struct | fil_struct),
    )

    # Extreme bright / flare-ribbon flagging
    contrast = relative - 1.0
    flare_mask = usable_mask & (
        (relative >= cfg.flare_rel_threshold) | (contrast > cfg.flare_sigma * sigma)
    )
    usable_px = int(np.count_nonzero(usable_mask))
    flare_pixel_frac = (
        float(np.count_nonzero(flare_mask)) / float(usable_px) if usable_px > 0 else 0.0
    )
    is_flare_frame = bool(flare_pixel_frac >= cfg.flare_max_frac)

    # Precompute usable 3-D unit-sphere points once if geodesic
    usable_xyz = (
        np.column_stack([nx_map[usable_mask], ny_map[usable_mask], nz_map[usable_mask]]).astype(
            np.float32, copy=False
        )
        if str(cfg.dist_metric).strip().lower() == "geodesic"
        else np.empty((0, 3), dtype=np.float32)
    )

    dist_fil_R, dist_fil_rs, fil_count, fil_radii = _compute_structure_distances(
        fil_struct, usable_mask, nx_map, ny_map, nz_map, usable_xyz, foreshortening_map, radius, cfg
    )
    dist_spot_R, dist_spot_rs, spot_count, spot_radii = _compute_structure_distances(
        spot_struct, usable_mask, nx_map, ny_map, nz_map, usable_xyz, foreshortening_map, radius, cfg
    )
    dist_ar_R, dist_ar_rs, ar_count, ar_radii = _compute_structure_distances(
        ar_plage_struct, usable_mask, nx_map, ny_map, nz_map, usable_xyz, foreshortening_map, radius, cfg
    )

    dist_large_R = np.minimum(np.minimum(dist_fil_R, dist_spot_R), dist_ar_R).astype(np.float32)
    dist_over_r_struct = np.minimum(np.minimum(dist_fil_rs, dist_spot_rs), dist_ar_rs).astype(np.float32)

    # Default near-region masks (matching canny_near_region_gui.py naming)
    r_def = float(cfg.default_near_radius_r)
    fil_near = usable_mask & (~fil_struct) & (dist_fil_R <= r_def)
    spot_near = usable_mask & (~spot_struct) & (dist_spot_R <= r_def)
    ar_plage_near = usable_mask & (~ar_plage_struct) & (dist_ar_R <= r_def)
    combined_large = (
        fil_struct | spot_struct | ar_plage_struct | fil_near | spot_near | ar_plage_near
    )
    far_mask = usable_mask & (~combined_large)

    return LargeScaleResult(
        geometry=geom,
        usable_mask=usable_mask,
        relative=relative,
        sigma=sigma,
        edges=edges,
        fil_struct=fil_struct,
        spot_struct=spot_struct,
        ar_plage_struct=ar_plage_struct,
        flare_mask=flare_mask,
        is_flare_frame=is_flare_frame,
        flare_pixel_frac=flare_pixel_frac,
        fil_count=fil_count,
        spot_count=spot_count,
        ar_plage_count=ar_count,
        dist_fil_R=dist_fil_R,
        dist_spot_R=dist_spot_R,
        dist_ar_R=dist_ar_R,
        dist_large_R=dist_large_R,
        dist_over_r_struct=dist_over_r_struct,
        fil_near=fil_near,
        spot_near=spot_near,
        ar_plage_near=ar_plage_near,
        far_mask=far_mask,
        dist_fil_over_r_struct=dist_fil_rs,
        dist_spot_over_r_struct=dist_spot_rs,
        dist_ar_over_r_struct=dist_ar_rs,
        dist_metric=str(cfg.dist_metric).strip().lower(),
        ar_method=str(getattr(cfg, "ar_method", "hysteresis") or "hysteresis").strip().lower(),
        b0_deg=float(b0_deg),
        canny_low=float(raw["canny_low"]),
        canny_high=float(raw["canny_high"]),
        component_radii_R={
            "filament": fil_radii,
            "sunspot": spot_radii,
            "active_region": ar_radii,
        },
    )


def _sample_patch_indices(
    cx_arr: np.ndarray,
    cy_arr: np.ndarray,
    shape: Tuple[int, int],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return `(iy, ix, in_bounds_mask)` for 1-D arrays of patch centers."""
    cx_f = np.asarray(cx_arr, dtype=np.float64).ravel()
    cy_f = np.asarray(cy_arr, dtype=np.float64).ravel()
    if cx_f.shape != cy_f.shape:
        raise ValueError("cx_arr and cy_arr must have the same length.")
    h, w = shape
    finite = np.isfinite(cx_f) & np.isfinite(cy_f)
    ix_raw = np.where(finite, np.rint(cx_f), -1).astype(np.int64)
    iy_raw = np.where(finite, np.rint(cy_f), -1).astype(np.int64)
    in_bounds = finite & (ix_raw >= 0) & (ix_raw < w) & (iy_raw >= 0) & (iy_raw < h)
    ix = np.clip(ix_raw, 0, max(0, w - 1))
    iy = np.clip(iy_raw, 0, max(0, h - 1))
    return iy, ix, in_bounds


def classify_patches_by_zone(
    cx_arr: np.ndarray,
    cy_arr: np.ndarray,
    result: LargeScaleResult,
    near_radius: float = 0.05,
    near_mode: str = "r_sun",
    selected_structures: Sequence[str] = ("filament", "sunspot", "active_region"),
) -> Dict[str, np.ndarray]:
    """Classify patch centers into large-scale structure, near-region, and small-scale zones.

    Instant O(N) lookup against `result`'s precomputed continuous distance maps
    (no distance-transform recomputation needed when adjusting `near_radius`).
    """
    mode = str(near_mode).strip().lower()
    if mode not in ("r_sun", "r_struct"):
        raise ValueError(f"near_mode must be 'r_sun' or 'r_struct', got {near_mode!r}.")
    if near_radius < 0.0 or not math.isfinite(float(near_radius)):
        raise ValueError(f"near_radius must be a finite non-negative number, got {near_radius!r}.")

    sel_structs = _normalize_selected_structures(selected_structures)
    iy, ix, in_bounds = _sample_patch_indices(cx_arr, cy_arr, result.usable_mask.shape)
    all_usable = in_bounds & result.usable_mask[iy, ix]

    fil_core = all_usable & result.fil_struct[iy, ix]
    spot_core = all_usable & result.spot_struct[iy, ix]
    ar_core = all_usable & result.ar_plage_struct[iy, ix]

    if mode == "r_sun":
        d_fil = result.dist_fil_R[iy, ix]
        d_spot = result.dist_spot_R[iy, ix]
        d_ar = result.dist_ar_R[iy, ix]
    else:
        d_fil = result.dist_fil_over_r_struct[iy, ix]
        d_spot = result.dist_spot_over_r_struct[iy, ix]
        d_ar = result.dist_ar_over_r_struct[iy, ix]

    r_lim = float(near_radius)
    fil_zone = all_usable & (fil_core | (d_fil <= r_lim))
    spot_zone = all_usable & (spot_core | (d_spot <= r_lim))
    ar_zone = all_usable & (ar_core | (d_ar <= r_lim))

    zone_lookup = {
        "filament": fil_zone,
        "sunspot": spot_zone,
        "active_region": ar_zone,
    }
    large_selected = np.zeros(all_usable.shape, dtype=bool)
    for key in sel_structs:
        large_selected |= zone_lookup[key]

    small_scale = all_usable & (~large_selected)

    return {
        "filament": fil_zone,
        "sunspot": spot_zone,
        "active_region": ar_zone,
        "filament_core": fil_core,
        "sunspot_core": spot_core,
        "active_region_core": ar_core,
        "large_selected": large_selected,
        "small_scale": small_scale,
        "all_usable": all_usable,
    }


def _fmt_shell_val(val: float) -> str:
    if abs(val) < 1e-12:
        return "0"
    return f"{val:g}"


def classify_concentric_shells(
    cx_arr: np.ndarray,
    cy_arr: np.ndarray,
    result: LargeScaleResult,
    shell_edges_r: Sequence[float] = (0.02, 0.05, 0.08, 0.12),
    near_mode: str = "r_sun",
    selected_structures: Sequence[str] = ("filament", "sunspot", "active_region"),
) -> Dict[str, np.ndarray]:
    """Partition usable patches into mutually exclusive concentric shells around structures.

    Returns ordered dict:
        {"core": ..., "shell_0_0.02R": ..., "shell_0.02_0.05R": ..., ..., "far_small_scale": ...}
    (suffix is `"R"` when `near_mode == "r_sun"`, `"Rs"` when `near_mode == "r_struct"`).
    """
    mode = str(near_mode).strip().lower()
    if mode not in ("r_sun", "r_struct"):
        raise ValueError(f"near_mode must be 'r_sun' or 'r_struct', got {near_mode!r}.")

    edges = sorted({float(e) for e in shell_edges_r if math.isfinite(float(e)) and float(e) > 0.0})
    if not edges:
        raise ValueError("shell_edges_r must contain at least one positive finite radius.")

    sel_structs = _normalize_selected_structures(selected_structures)
    iy, ix, in_bounds = _sample_patch_indices(cx_arr, cy_arr, result.usable_mask.shape)
    all_usable = in_bounds & result.usable_mask[iy, ix]

    core_lookup = {
        "filament": result.fil_struct[iy, ix],
        "sunspot": result.spot_struct[iy, ix],
        "active_region": result.ar_plage_struct[iy, ix],
    }
    if mode == "r_sun":
        dist_lookup = {
            "filament": result.dist_fil_R[iy, ix],
            "sunspot": result.dist_spot_R[iy, ix],
            "active_region": result.dist_ar_R[iy, ix],
        }
        unit_suffix = "R"
    else:
        dist_lookup = {
            "filament": result.dist_fil_over_r_struct[iy, ix],
            "sunspot": result.dist_spot_over_r_struct[iy, ix],
            "active_region": result.dist_ar_over_r_struct[iy, ix],
        }
        unit_suffix = "Rs"

    core_mask = np.zeros(all_usable.shape, dtype=bool)
    min_dist = np.full(all_usable.shape, np.inf, dtype=np.float32)
    for key in sel_structs:
        core_mask |= core_lookup[key]
        min_dist = np.minimum(min_dist, dist_lookup[key])
    core_mask &= all_usable

    non_core = all_usable & (~core_mask)
    shells: Dict[str, np.ndarray] = {"core": core_mask}

    prev = 0.0
    for idx, edge in enumerate(edges):
        label = f"shell_{_fmt_shell_val(prev)}_{_fmt_shell_val(edge)}{unit_suffix}"
        if idx == 0:
            # Includes any non-core pixel whose distance rounds to 0.0
            shells[label] = non_core & (min_dist <= edge)
        else:
            shells[label] = non_core & (min_dist > prev) & (min_dist <= edge)
        prev = edge

    shells["far_small_scale"] = non_core & (min_dist > prev)
    return shells
