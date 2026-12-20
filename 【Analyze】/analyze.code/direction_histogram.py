"""Export axial direction wind roses from processed solar feature data.

CSV input is read by column name and requires ``surface_azimuth_deg``,
``coherence``, and ``solar_lat`` from the Class 4 feature export. Array input
or NPY input uses the Class 3 column order:
0 grid_id, 1 cx, 2 cy, 3 patch_size, 4 mean_intensity,
5 image_theta_deg, 6 coherence, 7 latitude_deg, 8 longitude_deg,
9 surface_azimuth_deg.

Surface azimuth is axial: 0 and 180 degrees represent the same orientation.
Wind-rose plots mirror each axial direction at 180 degrees for display only.
Running this script opens a batch-analysis GUI; pass ``--cli`` for the
interactive command-line workflow.
"""
from __future__ import annotations

import csv
import glob
import os
import re
from datetime import datetime
from typing import Any

import cv2
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch


_CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(os.path.dirname(_CURRENT_DIR))
_DEFAULT_FEATURE_CSV = os.path.join(
    _PROJECT_ROOT,
    "【Process】",
    "process.export",
    "process.data",
    "20240510120222Th_features.csv",
)
_DEFAULT_FITS_PATH = os.path.join(
    _PROJECT_ROOT,
    "fits_cache",
    "20240510120222Th.fits_uncompressed.fits",
)
_DEFAULT_OUTPUT_DIR = os.path.join(_PROJECT_ROOT, "【Analyze】", "analyze.export", "direction_analysis")
_OUTPUT_DPI = 300
_AXIAL_HEATMAP_PERCENT_MAX = 10.0
_DIRECTION_MODE_BIN_WIDTH = 5.0
_DIRECTION_MODE_SMOOTH_RADIUS = 3
_DIRECTION_MODE_MIN_SEPARATION_DEG = 20.0
_DIRECTION_MODE_MIN_PROMINENCE_FRACTION = 0.15
_DIRECTION_MODE_MIN_SAMPLE_COUNT = 10
_DIRECTION_MODE_MIN_SAMPLE_FRACTION = 0.05


def _weighted_axial_mean(
    angles_deg: np.ndarray, weights: np.ndarray
) -> tuple[float, float]:
    weight_sum = float(np.sum(weights))
    if angles_deg.size == 0 or weight_sum <= 0.0:
        return float("nan"), 0.0

    radians = np.deg2rad(2.0 * angles_deg)
    mean_cos = float(np.sum(weights * np.cos(radians)) / weight_sum)
    mean_sin = float(np.sum(weights * np.sin(radians)) / weight_sum)
    resultant = float(np.hypot(mean_cos, mean_sin))
    mean_angle = (0.5 * np.rad2deg(np.arctan2(mean_sin, mean_cos))) % 180.0
    if np.isclose(mean_angle, 180.0, atol=1e-10):
        mean_angle = 0.0
    return mean_angle, resultant


def _find_axial_direction_modes(
    angles_deg: np.ndarray, weights: np.ndarray
) -> tuple[list[dict[str, float | int]], np.ndarray]:
    from scipy.signal import find_peaks

    if angles_deg.size == 0 or np.sum(weights) <= 0.0:
        return [], np.full(angles_deg.shape, -1, dtype=int)

    angle_count = int(round(180.0 / _DIRECTION_MODE_BIN_WIDTH))
    edges = np.linspace(0.0, 180.0, angle_count + 1)
    weighted_counts, _ = np.histogram(
        angles_deg, bins=edges, weights=weights
    )
    offsets = np.arange(
        -_DIRECTION_MODE_SMOOTH_RADIUS,
        _DIRECTION_MODE_SMOOTH_RADIUS + 1,
    )
    smoothing_weights = np.exp(-0.5 * offsets**2)
    smoothing_weights /= np.sum(smoothing_weights)
    smoothed_counts = np.zeros_like(weighted_counts, dtype=float)
    for offset, weight in zip(offsets, smoothing_weights):
        smoothed_counts += np.roll(weighted_counts, int(offset)) * weight

    tiled_counts = np.tile(smoothed_counts, 3)
    peak_indices, _ = find_peaks(
        tiled_counts,
        distance=max(
            1,
            int(
                np.ceil(
                    _DIRECTION_MODE_MIN_SEPARATION_DEG
                    / _DIRECTION_MODE_BIN_WIDTH
                )
            ),
        ),
        prominence=(
            float(np.max(smoothed_counts))
            * _DIRECTION_MODE_MIN_PROMINENCE_FRACTION
        ),
    )
    peak_bins = sorted(
        {
            int(index % angle_count)
            for index in peak_indices
            if angle_count <= index < 2 * angle_count
        }
    )
    if not peak_bins:
        peak_bins = [int(np.argmax(smoothed_counts))]
    peak_angles = (
        np.asarray(peak_bins, dtype=float) + 0.5
    ) * _DIRECTION_MODE_BIN_WIDTH

    def assign_to_peaks(candidate_angles: np.ndarray) -> np.ndarray:
        angular_distances = np.abs(
            angles_deg[:, np.newaxis] - candidate_angles[np.newaxis, :]
        )
        axial_distances = np.minimum(angular_distances, 180.0 - angular_distances)
        return np.argmin(axial_distances, axis=1)

    assignments = assign_to_peaks(peak_angles)
    counts = np.bincount(assignments, minlength=len(peak_angles))
    minimum_count = max(
        _DIRECTION_MODE_MIN_SAMPLE_COUNT,
        int(np.ceil(len(angles_deg) * _DIRECTION_MODE_MIN_SAMPLE_FRACTION)),
    )
    retained = counts >= minimum_count
    if not np.any(retained):
        retained[np.argmax(counts)] = True
    peak_angles = peak_angles[retained]
    assignments = assign_to_peaks(peak_angles)

    modes = []
    for mode_index, peak_angle in enumerate(peak_angles):
        members = assignments == mode_index
        mean_angle, resultant = _weighted_axial_mean(
            angles_deg[members], weights[members]
        )
        modes.append(
            {
                "group_id": mode_index + 1,
                "peak_angle_deg": float(peak_angle),
                "mean_surface_azimuth_deg": mean_angle,
                "resultant_length_R": resultant,
                "patch_count": int(np.count_nonzero(members)),
                "patch_fraction": float(np.count_nonzero(members) / len(angles_deg)),
                "coherence_weight_sum": float(np.sum(weights[members])),
            }
        )
    return modes, assignments


def _image_angle_to_north_deg(angle_deg: float) -> float:
    """Convert an image-axis angle to a north-based 0-180 degree angle."""
    if not np.isfinite(angle_deg):
        return float("nan")
    return float((angle_deg + 90.0) % 180.0)


def _resolve_fits_path(
    results_arr: np.ndarray | str | os.PathLike[str] | None,
    fits_path: str | os.PathLike[str] | None,
) -> str | None:
    if fits_path is not None:
        resolved = os.fspath(fits_path)
        if not os.path.isfile(resolved):
            raise FileNotFoundError(f"FITS 盤面影像不存在: {resolved}")
        return resolved

    candidates = []
    if isinstance(results_arr, (str, os.PathLike)):
        source_path = os.path.abspath(os.fspath(results_arr))
        filename = os.path.basename(source_path)
        source_stem = os.path.splitext(filename)[0]
        base_name = filename
        if base_name.endswith("_features.csv"):
            base_name = base_name[: -len("_features.csv")]
        elif base_name.endswith("_features.npy"):
            base_name = base_name[: -len("_features.npy")]
        else:
            base_name = source_stem

        source_dir = os.path.dirname(source_path)
        cache_dir = os.path.join(_PROJECT_ROOT, "fits_cache")
        for directory in (source_dir, cache_dir):
            candidates.extend(
                [
                    os.path.join(directory, f"{base_name}.fits_uncompressed.fits"),
                    os.path.join(directory, f"{base_name}.fits.fz"),
                ]
            )
        timestamp_match = re.match(r"^(\d{14}(?:Th)?)", source_stem, re.IGNORECASE)
        if timestamp_match:
            timestamp_prefix = timestamp_match.group(1)
            for directory in (source_dir, cache_dir):
                candidates.extend(
                    [
                        os.path.join(
                            directory, f"{timestamp_prefix}.fits_uncompressed.fits"
                        ),
                        os.path.join(directory, f"{timestamp_prefix}.fits.fz"),
                    ]
                )
            for directory in (source_dir, cache_dir):
                for pattern in (
                    f"{timestamp_prefix}*.fits_uncompressed.fits",
                    f"{timestamp_prefix}*.fits.fz",
                ):
                    candidates.extend(sorted(glob.glob(os.path.join(directory, pattern))))
        if os.path.normcase(source_path) == os.path.normcase(
            os.path.abspath(_DEFAULT_FEATURE_CSV)
        ):
            candidates.append(_DEFAULT_FITS_PATH)
    else:
        candidates.append(_DEFAULT_FITS_PATH)

    for candidate in candidates:
        if os.path.isfile(candidate):
            return candidate

    return None


def _available_feature_sources() -> list[str]:
    data_dirs = (
        os.path.join(
            _PROJECT_ROOT, "【Process】", "process.export", "process.data"
        ),
        os.path.join(_PROJECT_ROOT, "export"),
    )
    sources = []
    for data_dir in data_dirs:
        for pattern in ("*_features.csv", "*_features.npy"):
            sources.extend(glob.glob(os.path.join(data_dir, pattern)))

    sources = sorted(set(sources))
    if os.path.isfile(_DEFAULT_FEATURE_CSV):
        sources = [
            _DEFAULT_FEATURE_CSV,
            *[path for path in sources if os.path.normcase(path) != os.path.normcase(_DEFAULT_FEATURE_CSV)],
        ]
    return sources


def _choose_data_source() -> str:
    sources = _available_feature_sources()
    print("可用的特徵資料來源:")
    for index, source in enumerate(sources, start=1):
        source_type = os.path.splitext(source)[1][1:].upper()
        print(f"  {index}. [{source_type}] {source}")
    print("  C. 輸入其他 CSV 或 NPY 路徑")

    default_choice = "1" if sources else "C"
    choice = input(f"選擇資料來源 [{default_choice}]: ").strip()
    if not choice:
        choice = default_choice

    if choice.lower() == "c":
        source = input("輸入特徵 CSV/NPY 路徑: ").strip().strip('"')
        source = os.path.expandvars(os.path.expanduser(source))
    elif choice.isdigit():
        selected_index = int(choice)
        if not 1 <= selected_index <= len(sources):
            raise ValueError(f"資料來源編號必須介於 1 到 {len(sources)}。")
        source = sources[selected_index - 1]
    else:
        source = os.path.expandvars(os.path.expanduser(choice.strip('"')))

    source = os.path.abspath(source)
    if not os.path.isfile(source):
        raise FileNotFoundError(f"特徵資料檔不存在: {source}")
    if not source.lower().endswith((".csv", ".npy")):
        raise ValueError("資料來源必須是 CSV 或 NPY 檔案。")
    return source


def _choose_coherence_range(
    default_min: float = 0.025,
    default_max: float = 1.0,
) -> tuple[float, float]:
    value = input(
        f"輸入 coherence C 範圍下限,上限 [{default_min},{default_max}]: "
    ).strip()
    if not value:
        return default_min, default_max

    parts = value.replace("，", ",").split(",")
    if len(parts) != 2:
        raise ValueError("C 範圍請輸入兩個數值，以逗號分隔，例如 0.1,0.5。")
    try:
        coherence_min, coherence_max = (float(part.strip()) for part in parts)
    except ValueError as exc:
        raise ValueError(
            "C 範圍必須是數值，例如 0.1,0.5。"
        ) from exc
    if (
        not np.isfinite(coherence_min)
        or not np.isfinite(coherence_max)
        or coherence_min < 0.0
        or coherence_max > 1.0
        or coherence_min > coherence_max
    ):
        raise ValueError("C 範圍必須符合 0 <= 下限 <= 上限 <= 1。")
    return coherence_min, coherence_max


def _choose_matching_fits(source_path: str) -> str | None:
    return _resolve_fits_path(source_path, None)


def _feature_base_name(source_path: str) -> str:
    filename = os.path.basename(source_path)
    for suffix in ("_features.csv", "_features.npy"):
        if filename.endswith(suffix):
            return filename[: -len(suffix)]
    return os.path.splitext(filename)[0]


def _fits_display_name(fits_path: str | None) -> str:
    if fits_path is None:
        return "未提供"

    fits_name = os.path.basename(fits_path)
    stem = fits_name
    while stem.lower().endswith((".fits", ".fit", ".fz")):
        stem = os.path.splitext(stem)[0]
    stem = stem.split("_", 1)[0].split(".", 1)[0].split("-", 1)[0]
    return stem


def _load_processed_disk(fits_path: str) -> tuple[np.ndarray, Any]:
    import sunpy.map

    solar_map = sunpy.map.Map(fits_path)
    raw_data = np.asarray(solar_map.data, dtype=np.float32)
    if raw_data.ndim != 2:
        raise ValueError(f"FITS 影像必須是二維灰階資料，實際形狀: {raw_data.shape}")

    clean_data = np.nan_to_num(raw_data, nan=0.0)
    clean_data = np.clip(clean_data, 0, None)
    gray = cv2.normalize(clean_data, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    gray = np.flipud(gray)
    processed_disk = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(
        gray
    )
    return processed_disk, solar_map


def _project_latitude_band_lines(
    solar_map: Any, latitude_width: float
) -> list[tuple[float, np.ndarray, np.ndarray]]:
    import astropy.units as u
    from astropy.coordinates import SkyCoord
    from sunpy.coordinates import frames

    image_height, image_width = solar_map.data.shape
    longitudes = np.linspace(-89.9, 89.9, 721) * u.deg
    latitudes = np.arange(
        -75.0, 75.0 + latitude_width, latitude_width
    )
    lines = []
    for latitude in latitudes:
        heliographic = SkyCoord(
            lon=longitudes,
            lat=np.full(longitudes.shape, latitude) * u.deg,
            frame=frames.HeliographicStonyhurst,
            obstime=solar_map.date,
        )
        projected = heliographic.transform_to(solar_map.coordinate_frame)
        x, y = solar_map.world_to_pixel(projected)
        x = x.to_value(u.pix)
        y = image_height - 1.0 - y.to_value(u.pix)
        on_disk = (
            np.isfinite(x)
            & np.isfinite(y)
            & (x >= 0.0)
            & (x < image_width)
            & (y >= 0.0)
            & (y < image_height)
        )
        lines.append(
            (
                float(latitude),
                np.where(on_disk, x, np.nan),
                np.where(on_disk, y, np.nan),
            )
        )
    return lines


def _draw_mean_direction_overlay(
    axis: Any,
    disk_image: np.ndarray,
    band_data: list[dict[str, Any]],
    latitude_band_lines: list[tuple[float, np.ndarray, np.ndarray]],
) -> None:
    axis.imshow(disk_image, cmap="gray", vmin=0, vmax=255, origin="upper")
    axis.set_xlim(0, disk_image.shape[1])
    axis.set_ylim(disk_image.shape[0], 0)
    axis.set_aspect("equal")
    axis.axis("off")

    latitude_label_added = False
    for latitude, x, y in latitude_band_lines:
        is_equator = np.isclose(latitude, 0.0)
        axis.plot(
            x,
            y,
            color="#ffffff" if is_equator else "#ffd166",
            linewidth=1.5 if is_equator else 0.75,
            linestyle="-" if is_equator else "--",
            alpha=0.9 if is_equator else 0.65,
            label="Latitude band boundaries" if not latitude_label_added else None,
            zorder=2,
        )
        latitude_label_added = True

    labels_added = set()
    for band in band_data:
        angle = band["mean_image_angle"]
        x = band["representative_x"]
        y = band["representative_y"]
        if not (np.isfinite(angle) and np.isfinite(x) and np.isfinite(y)):
            continue

        row_index = band["row_index"]
        color = "#ff5a5f" if row_index == 0 else "#00c2ff"
        label = "North mean" if row_index == 0 else "South mean"
        line_length = float(
            np.clip(2.0 * band["representative_patch_size"], 24.0, 64.0)
        )
        compass_angle = angle
        angle_rad = np.deg2rad(compass_angle)
        dx = 0.5 * line_length * np.sin(angle_rad)
        dy = -0.5 * line_length * np.cos(angle_rad)
        alpha = float(np.clip(band["image_resultant"], 0.25, 1.0))

        axis.plot(
            [x - dx, x + dx],
            [y - dy, y + dy],
            color=color,
            linewidth=2.2,
            alpha=alpha,
            label=label if row_index not in labels_added else None,
            zorder=3,
        )
        labels_added.add(row_index)

    if labels_added:
        axis.legend(loc="lower left", fontsize=8, framealpha=0.8)


def _draw_mean_direction_by_latitude(
    axis: Any,
    figure: Any,
    ordered_means: list[dict[str, Any]],
) -> None:
    if ordered_means:
        latitudes = [
            0.5 * (band["latitude_min"] + band["latitude_max"])
            for band in ordered_means
        ]
        mean_angles = [band["mean_surface_angle"] for band in ordered_means]
        concentrations = [band["resultant"] for band in ordered_means]
        points = axis.scatter(
            latitudes,
            mean_angles,
            c=concentrations,
            cmap="viridis",
            vmin=0.0,
            vmax=1.0,
            s=55,
            edgecolors="black",
            linewidths=0.4,
        )
        figure.colorbar(
            points,
            ax=axis,
            label="Concentration R (low = dispersed; high = concentrated)",
        )
    else:
        axis.text(
            0.5,
            0.5,
            "No valid latitude-band means",
            ha="center",
            va="center",
            transform=axis.transAxes,
        )
    axis.axhline(90.0, color="gray", linestyle="--", linewidth=1)
    axis.axvline(0.0, color="gray", linestyle=":", linewidth=1)
    axis.set_xlim(-75.0, 75.0)
    axis.set_ylim(0.0, 180.0)
    axis.set_xticks(np.arange(-75.0, 76.0, 15.0))
    axis.set_yticks(np.arange(0.0, 181.0, 30.0))
    axis.set_xlabel("Solar latitude (deg; south to north)")
    axis.set_ylabel("Mean surface azimuth (deg; 0° = 180°)")
    axis.set_title("Mean direction by latitude")
    axis.grid(alpha=0.35)


def _draw_direction_modes_by_latitude(
    axis: Any,
    band_data: list[dict[str, Any]],
) -> list[list[float | int]]:
    palette = plt.get_cmap("tab10")
    rows = []
    labels_added = set()
    for band in band_data:
        latitude_center = 0.5 * (band["latitude_min"] + band["latitude_max"])
        sample_angles = band["mode_sample_angles"]
        sample_latitudes = band["mode_sample_latitudes"]
        assignments = band["mode_assignments"]
        for mode in band["mode_groups"]:
            group_id = mode["group_id"]
            members = assignments == group_id - 1
            color = palette((group_id - 1) % 10)
            axis.scatter(
                sample_latitudes[members],
                sample_angles[members],
                s=10,
                alpha=0.35,
                color=color,
                linewidths=0,
                label=(
                    f"Group {group_id} (ranked by angle within each band)"
                    if group_id not in labels_added
                    else None
                ),
                rasterized=True,
            )
            axis.scatter(
                latitude_center,
                mode["mean_surface_azimuth_deg"],
                marker="X",
                s=95,
                color=color,
                edgecolors="black",
                linewidths=0.6,
                zorder=3,
            )
            labels_added.add(group_id)
            rows.append(
                [
                    band["latitude_min"],
                    band["latitude_max"],
                    group_id,
                    mode["peak_angle_deg"],
                    mode["mean_surface_azimuth_deg"],
                    mode["resultant_length_R"],
                    mode["patch_count"],
                    mode["patch_fraction"],
                    mode["coherence_weight_sum"],
                ]
            )

    axis.axhline(90.0, color="gray", linestyle="--", linewidth=1)
    axis.axvline(0.0, color="gray", linestyle=":", linewidth=1)
    axis.set_xlim(-75.0, 75.0)
    axis.set_ylim(0.0, 180.0)
    axis.set_xticks(np.arange(-75.0, 76.0, 15.0))
    axis.set_yticks(np.arange(0.0, 181.0, 30.0))
    axis.set_xlabel("Solar latitude (deg; south to north)")
    axis.set_ylabel("Surface azimuth (deg; 0° = 180°)")
    axis.set_title("Direction modes by latitude band")
    axis.grid(alpha=0.3)
    if labels_added:
        axis.legend(fontsize=8, loc="best")
    return rows


def _draw_classified_direction_roses(
    axes: np.ndarray,
    band_data: list[dict[str, Any]],
    edges: np.ndarray,
    centers: np.ndarray,
    compass_ticks: np.ndarray,
    compass_labels: list[str],
    ncols: int,
    rows_per_hemisphere: int,
    radial_max: int,
    bin_width: float,
) -> tuple[list[list[float | int]], int]:
    palette = plt.get_cmap("tab10")
    rose_rows = []
    max_group_count = max(
        (len(band["mode_groups"]) for band in band_data), default=0
    )
    rose_centers = np.deg2rad(np.concatenate((centers, centers + 180.0)))

    for band in band_data:
        axes_row = (
            band["row_index"] * rows_per_hemisphere
            + band["column_index"] // ncols
        )
        axes_column = band["column_index"] % ncols
        axis = axes[axes_row, axes_column]
        assignments = band["mode_assignments"]
        sample_angles = band["mode_sample_angles"]
        sample_count = np.zeros(len(edges) - 1, dtype=int)
        stacked_counts = np.zeros(len(edges) - 1, dtype=int)

        for mode in band["mode_groups"]:
            group_id = mode["group_id"]
            members = assignments == group_id - 1
            group_counts, _ = np.histogram(
                sample_angles[members], bins=edges
            )
            group_weighted_counts, _ = np.histogram(
                sample_angles[members],
                bins=edges,
                weights=band["mode_sample_coherence"][members],
            )
            mirrored_counts = np.concatenate((group_counts, group_counts))
            axis.bar(
                rose_centers,
                mirrored_counts,
                width=np.deg2rad(bin_width * 0.88),
                bottom=np.concatenate((stacked_counts, stacked_counts)),
                align="center",
                color=palette((group_id - 1) % 10),
                edgecolor="white",
                linewidth=0.35,
            )
            stacked_counts += group_counts
            sample_count += group_counts
            mean_angle = mode["mean_surface_azimuth_deg"]
            if np.isfinite(mean_angle):
                mean_rad = np.deg2rad(mean_angle)
                axis.plot(
                    [mean_rad, mean_rad + np.pi],
                    [0.0, radial_max],
                    color=palette((group_id - 1) % 10),
                    linewidth=1.5,
                    linestyle="--",
                    alpha=float(np.clip(mode["resultant_length_R"], 0.25, 1.0)),
                )
            for bin_index, count in enumerate(group_counts):
                rose_rows.append(
                    [
                        band["latitude_min"],
                        band["latitude_max"],
                        group_id,
                        edges[bin_index],
                        edges[bin_index + 1],
                        int(count),
                        float(group_weighted_counts[bin_index]),
                    ]
                )

        axis.set_theta_zero_location("N")
        axis.set_theta_direction(-1)
        axis.set_xticks(compass_ticks)
        axis.set_xticklabels(compass_labels, fontsize=6)
        axis.set_ylim(0, radial_max)
        axis.set_title(
            f"{band['latitude_min']:+g}° to {band['latitude_max']:+g}°\n"
            f"(n={int(np.sum(sample_count))}; groups={len(band['mode_groups'])})",
            pad=8,
            fontsize=9,
        )
        axis.set_rlabel_position(22.5)
        axis.tick_params(axis="y", labelsize=6)
        axis.grid(alpha=0.45)

    return rose_rows, max_group_count


def _save_figure_without_titles(figure: Any, path: str) -> None:
    axis_titles = [axis.get_title() for axis in figure.axes]
    figure_text_visibility = [
        text.get_visible() for text in figure.texts
    ]
    try:
        for axis in figure.axes:
            axis.set_title("")
        for text in figure.texts:
            text.set_visible(False)
        figure.savefig(path, dpi=_OUTPUT_DPI, bbox_inches="tight")
    finally:
        for axis, title in zip(figure.axes, axis_titles):
            axis.set_title(title)
        for text, visible in zip(figure.texts, figure_text_visibility):
            text.set_visible(visible)


def _save_vertical_duplicate(source_path: str, output_path: str) -> None:
    from PIL import Image

    with Image.open(source_path) as source:
        image = source.convert("RGBA")
        stacked = Image.new(
            "RGBA",
            (image.width, image.height * 2),
            color=(255, 255, 255, 255),
        )
        stacked.paste(image, (0, 0))
        stacked.paste(image, (0, image.height))
        stacked.save(output_path, dpi=source.info.get("dpi", (_OUTPUT_DPI, _OUTPUT_DPI)))


def _save_axes_region(figure: Any, axis: Any, output_path: str) -> None:
    figure.canvas.draw()
    axes_bbox = axis.get_window_extent().transformed(
        figure.dpi_scale_trans.inverted()
    )
    figure.savefig(
        output_path,
        dpi=_OUTPUT_DPI,
        bbox_inches=axes_bbox,
        pad_inches=0,
    )


def _load_feature_arrays(
    results_arr: np.ndarray | str | os.PathLike[str],
) -> tuple[np.ndarray, ...]:
    columns = (
        "surface_azimuth_deg",
        "image_orientation_deg",
        "coherence",
        "solar_lat",
        "solar_lon",
        "center_x",
        "center_y",
        "patch_size",
    )
    if isinstance(results_arr, (str, os.PathLike)) and os.fspath(results_arr).lower().endswith(".csv"):
        with open(results_arr, newline="", encoding="utf-8-sig") as source:
            reader = csv.DictReader(source)
            missing = [name for name in columns if name not in (reader.fieldnames or [])]
            if missing:
                raise ValueError(f"特徵 CSV 缺少直方圖所需欄位: {', '.join(missing)}")
            values = {name: [] for name in columns}
            for row_number, row in enumerate(reader, start=2):
                try:
                    for name in columns:
                        values[name].append(float(row[name]))
                except (TypeError, ValueError) as exc:
                    raise ValueError(
                        f"特徵 CSV 第 {row_number} 列包含無效數值"
                    ) from exc
        arrays = tuple(np.asarray(values[name], dtype=float) for name in columns)
        return arrays

    if isinstance(results_arr, (str, os.PathLike)):
        if not os.fspath(results_arr).lower().endswith(".npy"):
            raise ValueError("資料來源必須是特徵 CSV 或 NPY 檔案。")
        arr = np.load(os.fspath(results_arr), allow_pickle=False)
    else:
        arr = results_arr
    arr = np.asarray(arr, dtype=float)
    if arr.ndim == 2 and arr.shape[1] == 0:
        arr = np.empty((0, 10), dtype=float)
    if arr.ndim != 2 or arr.shape[1] < 10:
        raise ValueError("results_arr 必須是至少 10 欄的二維陣列。")
    return arr[:, 9], arr[:, 5], arr[:, 6], arr[:, 7], arr[:, 8], arr[:, 1], arr[:, 2], arr[:, 3]


def _validate_plot_parameters(
    bin_width: float, latitude_width: float, coherence_min: float, coherence_max: float
) -> None:
    if not np.isfinite(bin_width) or bin_width <= 0 or not np.isclose(180 / bin_width, round(180 / bin_width)):
        raise ValueError("bin_width 必須是正數且能整除 180，例如 5、10、15。")
    if not np.isfinite(latitude_width) or latitude_width <= 0 or not np.isclose(75 / latitude_width, round(75 / latitude_width)):
        raise ValueError("latitude_width 必須是正數且能整除 75，例如 5、15、25。")
    if not np.isfinite(coherence_min) or not np.isfinite(coherence_max) or not 0 <= coherence_min <= coherence_max <= 1:
        raise ValueError("coherence 範圍必須符合 0 <= 下限 <= 上限 <= 1。")


def export_direction_histogram(
    results_arr: np.ndarray | str | os.PathLike[str] | None = None,
    output_dir: str | None = None,
    base_name: str = "solar",
    coherence_min: float = 0.025,
    bin_width: float = 10.0,
    latitude_width: float = 5.0,
    fits_path: str | os.PathLike[str] | None = None,
    coherence_max: float = 1.0,
) -> dict[str, Any]:
    """Export axial direction analysis for CSV, NPY, or feature arrays."""
    if results_arr is None:
        results_arr = _DEFAULT_FEATURE_CSV
    if output_dir is None:
        output_dir = _DEFAULT_OUTPUT_DIR
    source_name = (
        os.path.basename(os.fspath(results_arr))
        if isinstance(results_arr, (str, os.PathLike))
        else base_name
    )
    source_title = f"Source file: {source_name}"
    (
        theta,
        image_theta,
        coherence,
        latitude,
        longitude,
        center_x,
        center_y,
        patch_size,
    ) = _load_feature_arrays(results_arr)
    _validate_plot_parameters(bin_width, latitude_width, coherence_min, coherence_max)

    resolved_fits_path = _resolve_fits_path(results_arr, fits_path)
    fits_title = f"FITS: {_fits_display_name(resolved_fits_path)}"
    latitude_band_lines = []
    if resolved_fits_path is not None:
        disk_image, solar_map = _load_processed_disk(resolved_fits_path)
        latitude_band_lines = _project_latitude_band_lines(
            solar_map, latitude_width
        )
    else:
        disk_image = None
    if disk_image is not None:
        if np.any(np.isfinite(center_x) & ((center_x < 0) | (center_x >= disk_image.shape[1]))):
            raise ValueError("特徵資料的 center_x 超出 FITS 影像範圍。")
        if np.any(np.isfinite(center_y) & ((center_y < 0) | (center_y >= disk_image.shape[0]))):
            raise ValueError("特徵資料的 center_y 超出 FITS 影像範圍。")

    total_blocks = len(theta)

    # Only finite axial angles in [0, 180) are usable. Normalize to handle
    # floating point values near boundaries.
    angle_valid = np.isfinite(theta) & (theta >= 0.0) & (theta < 180.0)
    latitude_valid = np.isfinite(latitude) & (latitude >= -90.0) & (latitude <= 90.0)
    coherence_valid = (
        np.isfinite(coherence)
        & (coherence >= coherence_min)
        & (coherence <= coherence_max)
    )

    edges = np.arange(0.0, 180.0 + bin_width, bin_width)
    centers = (edges[:-1] + edges[1:]) / 2.0
    latitude_edges = np.arange(0.0, 75.0 + latitude_width, latitude_width)

    coherence_label = f"C{coherence_min:g}-{coherence_max:g}"
    run_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output_dir = os.path.join(
        output_dir,
        f"{base_name}_{coherence_label}_{run_timestamp}",
    )
    os.makedirs(output_dir, exist_ok=False)
    output_base_name = f"{base_name}_{coherence_label}"
    coherence_title = (
        f"Coherence C range: [{coherence_min:g}, {coherence_max:g}]"
    )
    png_path = os.path.join(
        output_dir, f"{output_base_name}_direction_by_latitude.png"
    )
    csv_path = os.path.join(
        output_dir, f"{output_base_name}_direction_by_latitude.csv"
    )
    summary_path = os.path.join(
        output_dir, f"{output_base_name}_direction_summary.txt"
    )
    means_csv_path = os.path.join(
        output_dir, f"{output_base_name}_direction_means_by_latitude.csv"
    )
    direction_modes_path = os.path.join(
        output_dir, f"{output_base_name}_direction_modes_by_latitude.png"
    )
    direction_modes_csv_path = os.path.join(
        output_dir, f"{output_base_name}_direction_modes_by_latitude.csv"
    )
    classified_roses_path = os.path.join(
        output_dir, f"{output_base_name}_direction_classified_roses_by_latitude.png"
    )
    classified_roses_csv_path = os.path.join(
        output_dir, f"{output_base_name}_direction_classified_roses_by_latitude.csv"
    )
    disk_overlay_path = os.path.join(
        output_dir, f"{output_base_name}_direction_means_disk_overlay.png"
    )
    no_title_image_paths = []
    comparison_path = os.path.join(
        output_dir, f"{output_base_name}_direction_means_comparison.png"
    )
    mean_direction_path = os.path.join(
        output_dir, f"{output_base_name}_mean_direction_by_latitude.png"
    )
    axial_distribution_path = os.path.join(
        output_dir,
        f"{output_base_name}_direction_axial_distribution_by_latitude.png",
    )

    rows = []
    n_latitude_bins = len(latitude_edges) - 1
    ncols = min(n_latitude_bins, 5)
    rows_per_hemisphere = (n_latitude_bins + ncols - 1) // ncols
    fig, axes = plt.subplots(
        2 * rows_per_hemisphere,
        ncols,
        figsize=(2.8 * ncols, 2.8 * 2 * rows_per_hemisphere),
        constrained_layout=True,
        squeeze=False,
        subplot_kw={"projection": "polar"},
    )
    compass_ticks = np.deg2rad(np.arange(0.0, 360.0, 45.0))
    compass_labels = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]

    bands = [
        [(latitude_edges[i], latitude_edges[i + 1]) for i in range(n_latitude_bins)],
        [
            (-latitude_edges[i + 1], -latitude_edges[i])
            for i in range(n_latitude_bins)
        ],
    ]
    band_data = []
    radial_max = 0
    coordinate_valid = (
        np.isfinite(center_x)
        & np.isfinite(center_y)
        & np.isfinite(longitude)
        & np.isfinite(patch_size)
    )

    for row_index, row_bands in enumerate(bands):
        for column_index, (lat_min, lat_max) in enumerate(row_bands):
            in_band = (latitude >= lat_min) & (latitude < lat_max)
            if row_index == 0 and column_index == n_latitude_bins - 1:
                in_band = (latitude >= lat_min) & (latitude <= lat_max)

            selected = (
                angle_valid
                & latitude_valid
                & coherence_valid
                & in_band
            )
            counts, _ = np.histogram(theta[selected], bins=edges)
            weighted_counts, _ = np.histogram(
                theta[selected],
                bins=edges,
                weights=coherence[selected],
            )
            mean_surface_angle, resultant = _weighted_axial_mean(
                theta[selected], coherence[selected]
            )
            image_angle_selected = selected & np.isfinite(image_theta)
            mean_image_angle, image_resultant = _weighted_axial_mean(
                image_theta[image_angle_selected],
                coherence[image_angle_selected],
            )
            mean_image_angle = _image_angle_to_north_deg(mean_image_angle)
            mode_groups, mode_assignments = _find_axial_direction_modes(
                theta[selected], coherence[selected]
            )
            position_selected = selected & coordinate_valid
            representative_x = float("nan")
            representative_y = float("nan")
            representative_patch_size = float("nan")
            if np.any(position_selected):
                position_indices = np.flatnonzero(position_selected)
                central_indices = position_indices[
                    np.abs(longitude[position_indices]) <= 15.0
                ]
                if central_indices.size == 0:
                    central_indices = position_indices[
                        np.argsort(np.abs(longitude[position_indices]))[
                            : min(10, position_indices.size)
                        ]
                    ]
                representative_x = float(np.median(center_x[central_indices]))
                representative_y = float(np.median(center_y[central_indices]))
                representative_patch_size = float(
                    np.median(patch_size[central_indices])
                )
            radial_max = max(radial_max, int(np.max(counts)))
            band_data.append(
                {
                    "row_index": row_index,
                    "column_index": column_index,
                    "latitude_min": lat_min,
                    "latitude_max": lat_max,
                    "counts": counts,
                    "weighted_counts": weighted_counts,
                    "mean_surface_angle": mean_surface_angle,
                    "resultant": resultant,
                    "mean_image_angle": mean_image_angle,
                    "image_resultant": image_resultant,
                    "active_count": int(np.count_nonzero(selected)),
                    "mode_groups": mode_groups,
                    "mode_assignments": mode_assignments,
                    "mode_sample_angles": theta[selected],
                    "mode_sample_latitudes": latitude[selected],
                    "mode_sample_coherence": coherence[selected],
                    "representative_x": representative_x,
                    "representative_y": representative_y,
                    "representative_patch_size": representative_patch_size,
                }
            )

    radial_max = max(radial_max, 1)
    for band in band_data:
        row_index = band["row_index"]
        column_index = band["column_index"]
        lat_min = band["latitude_min"]
        lat_max = band["latitude_max"]
        counts = band["counts"]
        weighted_counts = band["weighted_counts"]
        axes_row = (
            row_index * rows_per_hemisphere + column_index // ncols
        )
        axes_column = column_index % ncols
        ax = axes[axes_row, axes_column]
        rose_centers = np.deg2rad(np.concatenate((centers, centers + 180.0)))
        rose_counts = np.concatenate((counts, counts))
        ax.bar(
            rose_centers,
            rose_counts,
            width=np.deg2rad(bin_width * 0.88),
            align="center",
            color="tab:blue",
            edgecolor="white",
            linewidth=0.4,
        )
        ax.set_theta_zero_location("N")
        ax.set_theta_direction(-1)
        ax.set_xticks(compass_ticks)
        ax.set_xticklabels(compass_labels, fontsize=8)
        if np.isfinite(band["mean_surface_angle"]):
            mean_rad = np.deg2rad(band["mean_surface_angle"])
            confidence = float(np.clip(band["resultant"], 0.2, 1.0))
            ax.plot(
                [mean_rad, mean_rad + np.pi],
                [0.0, radial_max],
                color="#e63946",
                linewidth=1.8,
                alpha=confidence,
            )
        ax.set_ylim(0, radial_max)
        ax.set_title(
            f"{lat_min:+g}° to {lat_max:+g}°\n(n={int(np.sum(counts))})",
            pad=8,
            fontsize=9,
        )
        ax.set_rlabel_position(22.5)
        ax.tick_params(axis="y", labelsize=7)
        ax.grid(alpha=0.45)

        for j, count in enumerate(counts):
            rows.append(
                [
                    lat_min,
                    lat_max,
                    edges[j],
                    edges[j + 1],
                    int(count),
                    float(weighted_counts[j]),
                ]
            )

    fig.suptitle(
        "Figure C: Direction roses by latitude\n"
        "(North: upper rows, south: lower rows; columns ordered by absolute latitude "
        "within each row; "
        "axial directions mirrored at 180°)\n"
        f"{coherence_title}\n{source_title}",
        fontsize=14,
    )
    fig.savefig(png_path, dpi=_OUTPUT_DPI)
    no_title_path = png_path[:-4] + "_no_title.png"
    _save_figure_without_titles(fig, no_title_path)
    no_title_image_paths.append(no_title_path)
    plt.close(fig)

    classified_rose_fig, classified_rose_axes = plt.subplots(
        2 * rows_per_hemisphere,
        ncols,
        figsize=(3.2 * ncols, 3.2 * 2 * rows_per_hemisphere),
        constrained_layout=True,
        squeeze=False,
        subplot_kw={"projection": "polar"},
    )
    classified_rose_rows, max_group_count = _draw_classified_direction_roses(
        classified_rose_axes,
        band_data,
        edges,
        centers,
        compass_ticks,
        compass_labels,
        ncols,
        rows_per_hemisphere,
        radial_max,
        bin_width,
    )
    if max_group_count:
        classified_rose_fig.legend(
            handles=[
                Patch(
                    facecolor=plt.get_cmap("tab10")((group_id - 1) % 10),
                    label=f"Group {group_id} (ranked by peak angle within band)",
                )
                for group_id in range(1, max_group_count + 1)
            ],
            loc="lower center",
            ncol=min(max_group_count, 4),
            fontsize=9,
            framealpha=0.9,
        )
    classified_rose_fig.suptitle(
        "Figure E: Direction roses separated by detected modes\n"
        "(stacked colors show assigned direction groups; dashed lines are "
        "group means; group ranks are local to each latitude band)\n"
        f"{coherence_title} | {source_title}",
        fontsize=13,
    )
    classified_rose_fig.savefig(
        classified_roses_path, dpi=_OUTPUT_DPI, bbox_inches="tight"
    )
    no_title_path = classified_roses_path[:-4] + "_no_title.png"
    _save_figure_without_titles(classified_rose_fig, no_title_path)
    no_title_image_paths.append(no_title_path)
    plt.close(classified_rose_fig)

    with open(
        classified_roses_csv_path, "w", newline="", encoding="utf-8-sig"
    ) as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "latitude_min_deg",
                "latitude_max_deg",
                "direction_group_rank",
                "azimuth_bin_start_deg",
                "azimuth_bin_end_deg",
                "patch_count",
                "coherence_weighted_count",
            ]
        )
        writer.writerows(classified_rose_rows)

    mode_fig, mode_axis = plt.subplots(figsize=(13, 7), constrained_layout=True)
    mode_rows = _draw_direction_modes_by_latitude(mode_axis, band_data)
    mode_fig.suptitle(
        "Figure D: Direction modes within each latitude band\n"
        "(group colors are ranked by peak angle separately in each band; "
        "0° and 180° are equivalent)\n"
        f"Peak separation ≥ {_DIRECTION_MODE_MIN_SEPARATION_DEG:g}°; prominence ≥ "
        f"{_DIRECTION_MODE_MIN_PROMINENCE_FRACTION:.0%} of the "
        "strongest smoothed peak; minimum group size is "
        f"max({_DIRECTION_MODE_MIN_SAMPLE_COUNT}, "
        f"{_DIRECTION_MODE_MIN_SAMPLE_FRACTION:.0%} of band samples)\n"
        f"{coherence_title} | {source_title}",
        fontsize=12,
    )
    mode_fig.savefig(
        direction_modes_path, dpi=_OUTPUT_DPI, bbox_inches="tight"
    )
    no_title_path = direction_modes_path[:-4] + "_no_title.png"
    _save_figure_without_titles(mode_fig, no_title_path)
    no_title_image_paths.append(no_title_path)
    plt.close(mode_fig)

    with open(direction_modes_csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "latitude_min_deg",
                "latitude_max_deg",
                "direction_group_rank",
                "peak_surface_azimuth_deg",
                "mean_surface_azimuth_deg",
                "resultant_length_R",
                "patch_count",
                "patch_fraction",
                "coherence_weight_sum",
            ]
        )
        writer.writerows(mode_rows)

    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "latitude_min_deg",
                "latitude_max_deg",
                "azimuth_bin_start_deg",
                "azimuth_bin_end_deg",
                "patch_count",
                "coherence_weighted_count",
            ]
        )
        writer.writerows(rows)

    with open(means_csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "latitude_min_deg",
                "latitude_max_deg",
                "active_patch_count",
                "mean_surface_azimuth_deg",
                "resultant_length_R",
                "mean_image_north_axis_deg",
                "image_resultant_length_R",
                "representative_x_px",
                "representative_y_px",
            ]
        )
        for band in band_data:
            writer.writerow(
                [
                    band["latitude_min"],
                    band["latitude_max"],
                    band["active_count"],
                    band["mean_surface_angle"],
                    band["resultant"],
                    band["mean_image_angle"],
                    band["image_resultant"],
                    band["representative_x"],
                    band["representative_y"],
                ]
            )

    if disk_image is not None:
        overlay_fig, overlay_axis = plt.subplots(figsize=(9, 9))
        _draw_mean_direction_overlay(
            overlay_axis, disk_image, band_data, latitude_band_lines
        )
        overlay_axis.set_title(
            "Mean image directions by latitude (0°=north, 180°=south)\n"
            "(one representative position near the central meridian per band)\n"
            f"{coherence_title}\n{source_title}\n{fits_title}",
            fontsize=12,
        )
        overlay_fig.savefig(
            disk_overlay_path, dpi=_OUTPUT_DPI, bbox_inches="tight"
        )
        no_title_path = disk_overlay_path[:-4] + "_no_title.png"
        _save_figure_without_titles(overlay_fig, no_title_path)
        no_title_image_paths.append(no_title_path)
        plt.close(overlay_fig)
    else:
        disk_overlay_path = None

    ordered_means = sorted(
        (
            band for band in band_data
            if np.isfinite(band["mean_surface_angle"])
        ),
        key=lambda band: 0.5 * (band["latitude_min"] + band["latitude_max"]),
    )
    mean_fig, mean_axis = plt.subplots(
        figsize=(11, 6),
        constrained_layout=True,
    )
    _draw_mean_direction_by_latitude(mean_axis, mean_fig, ordered_means)
    mean_fig.suptitle(
        f"Figure B: Latitude vs. mean direction\n"
        f"{coherence_title} | {source_title}",
        fontsize=13,
    )
    mean_fig.savefig(
        mean_direction_path, dpi=_OUTPUT_DPI, bbox_inches="tight"
    )
    no_title_path = mean_direction_path[:-4] + "_no_title.png"
    _save_figure_without_titles(mean_fig, no_title_path)
    no_title_image_paths.append(no_title_path)
    plt.close(mean_fig)

    if disk_image is not None:
        comparison_fig, comparison_axes = plt.subplots(
            1,
            2,
            figsize=(16, 8),
            constrained_layout=True,
            gridspec_kw={"width_ratios": [1, 1.05]},
        )
        _draw_mean_direction_overlay(
            comparison_axes[0], disk_image, band_data, latitude_band_lines
        )
        comparison_axes[0].set_title(
            "Actual solar disk + mean image directions (0°=north)"
        )
        mean_axis = comparison_axes[1]
    else:
        comparison_fig, mean_axis = plt.subplots(
            figsize=(10, 6),
            constrained_layout=True,
        )

    _draw_mean_direction_by_latitude(mean_axis, comparison_fig, ordered_means)
    if disk_image is not None:
        comparison_fig.suptitle(
            "Actual solar disk compared with coherence-weighted latitude means\n"
            f"{coherence_title}\n{source_title}\n{fits_title}",
            fontsize=14,
        )
    else:
        comparison_fig.suptitle(
            "Coherence-weighted latitude means "
            "(FITS unavailable; disk overlay skipped)\n"
            f"{coherence_title}\n{source_title}\n{fits_title}",
            fontsize=12,
        )
    comparison_fig.savefig(
        comparison_path, dpi=_OUTPUT_DPI, bbox_inches="tight"
    )
    no_title_path = comparison_path[:-4] + "_no_title.png"
    _save_figure_without_titles(comparison_fig, no_title_path)
    no_title_image_paths.append(no_title_path)
    plt.close(comparison_fig)

    distribution_latitude_edges = np.arange(
        -75.0, 75.0 + latitude_width, latitude_width
    )
    distribution_angle_width = 5.0
    distribution_angle_edges = np.arange(
        0.0, 180.0 + distribution_angle_width, distribution_angle_width
    )
    distribution_mask = (
        angle_valid
        & latitude_valid
        & coherence_valid
        & (latitude >= -75.0)
        & (latitude <= 75.0)
    )
    distribution_counts, _, _ = np.histogram2d(
        latitude[distribution_mask],
        theta[distribution_mask],
        bins=(distribution_latitude_edges, distribution_angle_edges),
    )
    distribution_percent = distribution_counts.T
    latitude_totals = np.sum(distribution_percent, axis=0)
    distribution_percent = np.divide(
        distribution_percent * 100.0,
        latitude_totals[np.newaxis, :],
        out=np.zeros_like(distribution_percent),
        where=latitude_totals[np.newaxis, :] > 0,
    )

    smooth_radius = 3
    smooth_offsets = np.arange(-smooth_radius, smooth_radius + 1)
    smooth_weights = np.exp(-0.5 * smooth_offsets**2)
    smooth_weights /= np.sum(smooth_weights)
    smooth_distribution = np.zeros_like(distribution_percent)
    for offset, weight in zip(smooth_offsets, smooth_weights):
        smooth_distribution += (
            np.roll(distribution_percent, int(offset), axis=0) * weight
        )

    distribution_fig, (distribution_axis, count_axis) = plt.subplots(
        2,
        1,
        figsize=(14, 8),
        sharex=True,
        gridspec_kw={"height_ratios": [5, 1]},
        constrained_layout=True,
    )
    image = distribution_axis.pcolormesh(
        distribution_latitude_edges,
        distribution_angle_edges,
        smooth_distribution,
        shading="flat",
        cmap="viridis",
        vmin=0.0,
        vmax=_AXIAL_HEATMAP_PERCENT_MAX,
    )
    distribution_fig.colorbar(
        image,
        ax=distribution_axis,
        label=f"Samples per {distribution_angle_width:g}° direction bin (%)",
    )
    if not np.any(distribution_mask):
        distribution_axis.text(
            0.5,
            0.5,
            "No valid direction data in the selected coherence range",
            ha="center",
            va="center",
            transform=distribution_axis.transAxes,
            color="black",
        )
    distribution_axis.set_xlim(75.0, -75.0)
    distribution_axis.set_ylim(0.0, 180.0)
    distribution_axis.set_xticks(np.arange(75.0, -76.0, -15.0))
    distribution_axis.set_yticks(np.arange(0.0, 181.0, 30.0))
    distribution_axis.tick_params(axis="x", labelbottom=False)
    distribution_axis.set_ylabel("Direction (deg; 0° = 180°)")
    distribution_axis.set_title(
        "Figure A: Latitude vs. direction distribution\n"
        "(Each latitude band sums to 100%; angular smoothing wraps at 0°/180°)",
        fontsize=13,
    )
    distribution_axis.grid(alpha=0.25, color="white", linewidth=0.5)
    latitude_centers = (
        distribution_latitude_edges[:-1] + distribution_latitude_edges[1:]
    ) / 2.0
    latitude_sample_counts = np.sum(distribution_counts, axis=1)
    max_latitude_sample_count = float(np.max(latitude_sample_counts, initial=0.0))
    latitude_sample_percent = (
        latitude_sample_counts / max_latitude_sample_count * 100.0
        if max_latitude_sample_count > 0.0
        else np.zeros_like(latitude_sample_counts)
    )
    count_axis.bar(
        latitude_centers,
        latitude_sample_percent,
        width=latitude_width * 0.8,
        color="#457b9d",
        edgecolor="white",
        linewidth=0.5,
    )
    count_axis.set_xlim(75.0, -75.0)
    count_axis.set_ylim(0.0, 100.0)
    count_axis.set_xticks(np.arange(75.0, -76.0, -15.0))
    count_axis.set_xlabel("Solar latitude (north to south, deg)")
    count_axis.set_ylabel("Relative samples\n(% of max)")
    count_axis.set_title(
        "Normalized sample count per latitude band (max = 100%)", fontsize=10
    )
    count_axis.grid(axis="y", alpha=0.3)
    count_axis.set_axisbelow(True)
    distribution_fig.suptitle(
        f"{coherence_title} | {source_title} | {fits_title}",
        fontsize=11,
    )
    distribution_fig.savefig(
        axial_distribution_path, dpi=_OUTPUT_DPI, bbox_inches="tight"
    )
    no_title_path = axial_distribution_path[:-4] + "_no_title.png"
    _save_figure_without_titles(distribution_fig, no_title_path)
    no_title_image_paths.append(no_title_path)
    axial_distribution_stacked_path = (
        axial_distribution_path[:-4] + "_stacked.png"
    )
    axial_distribution_heatmap_path = (
        axial_distribution_path[:-4] + "_heatmap_only.png"
    )
    _save_axes_region(
        distribution_fig, distribution_axis, axial_distribution_heatmap_path
    )
    _save_vertical_duplicate(
        axial_distribution_heatmap_path, axial_distribution_stacked_path
    )
    no_title_image_paths.append(axial_distribution_stacked_path)
    plt.close(distribution_fig)

    angle_valid_blocks = int(np.count_nonzero(angle_valid))
    accepted = (
        angle_valid
        & latitude_valid
        & coherence_valid
        & (latitude >= -75.0)
        & (latitude <= 75.0)
    )
    accepted_blocks = int(np.count_nonzero(accepted))
    accepted_ratio = accepted_blocks / total_blocks if total_blocks else 0.0

    with open(summary_path, "w", encoding="utf-8") as f:
        f.write(f"總方格數: {total_blocks}\n")
        f.write(f"有效角度數: {angle_valid_blocks}\n")
        f.write(f"有效緯度數: {int(np.count_nonzero(latitude_valid))}\n")
        f.write(f"通過 coherence 範圍 [{coherence_min:g}, {coherence_max:g}] 數: {accepted_blocks}\n")
        f.write(f"通過比例: {accepted_ratio:.2%}\n")
        f.write(f"緯度區間寬度: {latitude_width:g}°\n")
        f.write(f"角度區間寬度: {bin_width:g}°\n")
        f.write("平均角度算法: coherence 加權軸向圓周平均 (倍角法)\n")
        f.write(
            "方向族群判定: coherence 加權 5°方向直方圖，環狀平滑後尋找峰值; "
            f"峰值至少相隔 {_DIRECTION_MODE_MIN_SEPARATION_DEG:g}°; "
            f"峰值突出度至少為最高峰的 {_DIRECTION_MODE_MIN_PROMINENCE_FRACTION:.0%}; "
            f"最少群組樣本數 max({_DIRECTION_MODE_MIN_SAMPLE_COUNT}, "
            f"{_DIRECTION_MODE_MIN_SAMPLE_FRACTION:.0%} of latitude band)\n"
        )
        f.write("另輸出依偵測方向族群分色堆疊的緯度玫瑰圖。\n")
        fits_name = _fits_display_name(resolved_fits_path)
        if resolved_fits_path is None:
            fits_name = "未提供（略過盤面疊圖）"
        f.write(f"盤面 FITS: {fits_name}\n")

    return {
        "png_path": png_path,
        "csv_path": csv_path,
        "summary_path": summary_path,
        "means_csv_path": means_csv_path,
        "direction_modes_path": direction_modes_path,
        "direction_modes_csv_path": direction_modes_csv_path,
        "classified_roses_path": classified_roses_path,
        "classified_roses_csv_path": classified_roses_csv_path,
        "no_title_image_paths": no_title_image_paths,
        "disk_overlay_path": disk_overlay_path,
        "comparison_path": comparison_path,
        "mean_direction_path": mean_direction_path,
        "axial_distribution_path": axial_distribution_path,
        "axial_distribution_stacked_path": axial_distribution_stacked_path,
        "axial_distribution_heatmap_path": axial_distribution_heatmap_path,
        "fits_path": resolved_fits_path,
        "output_dir": output_dir,
        "total_blocks": total_blocks,
        "angle_valid_blocks": angle_valid_blocks,
        "accepted_blocks": accepted_blocks,
        "accepted_ratio": accepted_ratio,
        "latitude_bin_width": latitude_width,
    }


def _run_cli() -> None:
    feature_source = _choose_data_source()
    coherence_min, coherence_max = _choose_coherence_range()
    matching_fits_path = _choose_matching_fits(feature_source)
    feature_base_name = _feature_base_name(feature_source)
    print(f"資料來源: {feature_source}")
    print(f"coherence C 範圍: [{coherence_min:g}, {coherence_max:g}]")
    if matching_fits_path is None:
        print("找不到匹配的 FITS，將略過盤面疊圖並繼續輸出方向分析。")
    else:
        print(f"盤面 FITS: {matching_fits_path}")
    export_direction_histogram(
        feature_source,
        base_name=feature_base_name,
        coherence_min=coherence_min,
        fits_path=matching_fits_path,
        coherence_max=coherence_max,
    )


def launch_direction_histogram_gui() -> None:
    import queue
    import threading
    import traceback
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk

    root = tk.Tk()
    root.title("太陽纖維方向分析")
    root.geometry("900x700")
    root.minsize(720, 560)

    files: list[str] = []
    events: queue.Queue[tuple[str, Any]] = queue.Queue()
    state = {"running": False, "completed": 0, "results": {}}

    file_frame = ttk.LabelFrame(root, text="輸入資料（CSV / NPY，可多選）", padding=8)
    file_frame.pack(fill="both", expand=True, padx=10, pady=(10, 6))
    file_frame.columnconfigure(0, weight=1)
    file_frame.rowconfigure(0, weight=1)

    file_list = tk.Listbox(file_frame, selectmode=tk.EXTENDED, height=10)
    file_list.grid(row=0, column=0, rowspan=3, sticky="nsew")
    file_scrollbar = ttk.Scrollbar(
        file_frame, orient="vertical", command=file_list.yview
    )
    file_scrollbar.grid(row=0, column=1, rowspan=3, sticky="ns")
    file_list.configure(yscrollcommand=file_scrollbar.set)

    action_frame = ttk.Frame(file_frame)
    action_frame.grid(row=0, column=2, sticky="new", padx=(8, 0))

    def add_files(paths: tuple[str, ...] | list[str]) -> None:
        known_paths = {os.path.normcase(path) for path in files}
        for path in paths:
            absolute_path = os.path.abspath(path)
            normalized_path = os.path.normcase(absolute_path)
            if normalized_path not in known_paths:
                files.append(absolute_path)
                file_list.insert(tk.END, absolute_path)
                known_paths.add(normalized_path)

    def browse_files() -> None:
        selected = filedialog.askopenfilenames(
            parent=root,
            title="選擇一個或多個特徵資料檔",
            filetypes=[
                ("特徵資料", "*.csv *.npy"),
                ("CSV 檔案", "*.csv"),
                ("NumPy 檔案", "*.npy"),
            ],
        )
        add_files(selected)

    def browse_folder() -> None:
        folder = filedialog.askdirectory(
            parent=root, title="選擇包含 CSV / NPY 的資料夾"
        )
        if folder:
            folder_files = sorted(
                path
                for pattern in ("*.csv", "*.npy")
                for path in glob.glob(os.path.join(folder, pattern))
            )
            add_files(folder_files)
            if not folder_files:
                messagebox.showinfo(
                    "找不到資料檔",
                    "所選資料夾的第一層沒有 CSV 或 NPY 檔案。",
                    parent=root,
                )

    def remove_selected() -> None:
        for index in reversed(file_list.curselection()):
            file_list.delete(index)
            del files[index]

    def clear_files() -> None:
        files.clear()
        file_list.delete(0, tk.END)

    add_files_button = ttk.Button(
        action_frame, text="加入檔案…", command=browse_files
    )
    add_files_button.pack(fill="x", pady=(0, 5))
    add_folder_button = ttk.Button(
        action_frame, text="加入資料夾…", command=browse_folder
    )
    add_folder_button.pack(fill="x", pady=5)
    remove_button = ttk.Button(
        action_frame, text="移除選取", command=remove_selected
    )
    remove_button.pack(fill="x", pady=5)
    clear_button = ttk.Button(action_frame, text="清空清單", command=clear_files)
    clear_button.pack(fill="x", pady=5)

    settings_frame = ttk.LabelFrame(root, text="分析設定", padding=8)
    settings_frame.pack(fill="x", padx=10, pady=6)
    settings_frame.columnconfigure(1, weight=1)

    ttk.Label(settings_frame, text="Coherence 下限 / 上限：").grid(
        row=0, column=0, sticky="w", padx=(0, 8), pady=4
    )
    coherence_frame = ttk.Frame(settings_frame)
    coherence_frame.grid(row=0, column=1, sticky="w")
    coherence_min_var = tk.StringVar(value="0.025")
    coherence_max_var = tk.StringVar(value="1.0")
    coherence_min_entry = ttk.Entry(
        coherence_frame, textvariable=coherence_min_var, width=12
    )
    coherence_min_entry.pack(side="left")
    ttk.Label(coherence_frame, text="至").pack(side="left", padx=6)
    coherence_max_entry = ttk.Entry(
        coherence_frame, textvariable=coherence_max_var, width=12
    )
    coherence_max_entry.pack(side="left")

    ttk.Label(settings_frame, text="FITS 盤面影像（選填）：").grid(
        row=1, column=0, sticky="w", padx=(0, 8), pady=4
    )
    fits_var = tk.StringVar()
    fits_entry = ttk.Entry(settings_frame, textvariable=fits_var)
    fits_entry.grid(row=1, column=1, sticky="ew", pady=4)

    def browse_fits() -> None:
        selected = filedialog.askopenfilename(
            parent=root,
            title="選擇 FITS 盤面影像",
            filetypes=[
                ("FITS 影像", "*.fits *.fit *.fz"),
                ("所有檔案", "*.*"),
            ],
        )
        if selected:
            fits_var.set(selected)

    fits_button = ttk.Button(
        settings_frame, text="瀏覽…", command=browse_fits
    )
    fits_button.grid(row=1, column=2, padx=(8, 0), pady=4)
    ttk.Label(
        settings_frame,
        text="留白時會依特徵檔名稱自動尋找；選取後會套用到本批所有檔案。",
    ).grid(row=2, column=1, columnspan=2, sticky="w", pady=(0, 4))

    ttk.Label(settings_frame, text="輸出資料夾：").grid(
        row=3, column=0, sticky="w", padx=(0, 8), pady=4
    )
    output_var = tk.StringVar(value=_DEFAULT_OUTPUT_DIR)
    output_entry = ttk.Entry(settings_frame, textvariable=output_var)
    output_entry.grid(row=3, column=1, sticky="ew", pady=4)

    def browse_output_folder() -> None:
        selected = filedialog.askdirectory(
            parent=root,
            title="選擇分析結果輸出資料夾",
            initialdir=output_var.get() or _PROJECT_ROOT,
        )
        if selected:
            output_var.set(selected)

    output_button = ttk.Button(
        settings_frame, text="瀏覽…", command=browse_output_folder
    )
    output_button.grid(row=3, column=2, padx=(8, 0), pady=4)

    run_frame = ttk.Frame(root)
    run_frame.pack(fill="x", padx=10, pady=6)
    progress = ttk.Progressbar(run_frame, mode="determinate")
    progress.pack(side="left", fill="x", expand=True, padx=(0, 8))
    status_var = tk.StringVar(value="請加入 CSV / NPY 檔案以開始分析。")
    ttk.Label(run_frame, textvariable=status_var).pack(side="left", padx=4)
    run_button = ttk.Button(run_frame, text="開始批次分析")
    run_button.pack(side="right", padx=(8, 0))
    compare_button = ttk.Button(run_frame, text="左右比較（選取 2 個）")
    compare_button.pack(side="right", padx=(8, 0))

    log_frame = ttk.LabelFrame(root, text="執行紀錄", padding=8)
    log_frame.pack(fill="both", expand=True, padx=10, pady=(6, 10))
    log_frame.columnconfigure(0, weight=1)
    log_frame.rowconfigure(0, weight=1)
    log_text = tk.Text(log_frame, height=8, wrap="word", state="disabled")
    log_text.grid(row=0, column=0, sticky="nsew")
    log_scrollbar = ttk.Scrollbar(
        log_frame, orient="vertical", command=log_text.yview
    )
    log_scrollbar.grid(row=0, column=1, sticky="ns")
    log_text.configure(yscrollcommand=log_scrollbar.set)

    busy_widgets = (
        file_list,
        add_files_button,
        add_folder_button,
        remove_button,
        clear_button,
        fits_entry,
        fits_button,
        output_entry,
        output_button,
    )

    def append_log(message: str) -> None:
        log_text.configure(state="normal")
        log_text.insert(tk.END, message + "\n")
        log_text.see(tk.END)
        log_text.configure(state="disabled")

    def set_running(running: bool) -> None:
        state["running"] = running
        run_button.configure(
            state="disabled" if running else "normal",
            text="分析中…" if running else "開始批次分析",
        )
        widget_state = "disabled" if running else "normal"
        for widget in busy_widgets:
            widget.configure(state=widget_state)
        if running:
            coherence_min_entry.configure(state="disabled")
            coherence_max_entry.configure(state="disabled")
        else:
            coherence_min_entry.configure(state="normal")
            coherence_max_entry.configure(state="normal")

    def poll_events() -> None:
        try:
            while True:
                event, payload = events.get_nowait()
                if event == "log":
                    append_log(str(payload))
                elif event == "result":
                    source_path, result = payload
                    state["results"][source_path] = result
                elif event == "item_done":
                    state["completed"] += 1
                    progress.configure(value=state["completed"])
                    status_var.set(
                        f"進度：{state['completed']} / {progress['maximum']}"
                    )
                elif event == "fatal":
                    append_log(str(payload))
                    messagebox.showerror("批次分析錯誤", str(payload), parent=root)
                elif event == "finished":
                    append_log(str(payload))
                    set_running(False)
                    status_var.set(str(payload))
        except queue.Empty:
            pass

        if state["running"]:
            root.after(100, poll_events)

    def start_batch() -> None:
        if state["running"]:
            return
        selected_files = files.copy()
        if not selected_files:
            messagebox.showwarning(
                "尚未選擇資料", "請先加入至少一個 CSV 或 NPY 檔案。", parent=root
            )
            return

        try:
            coherence_min = float(coherence_min_var.get().strip())
            coherence_max = float(coherence_max_var.get().strip())
            _validate_plot_parameters(10.0, 5.0, coherence_min, coherence_max)
        except ValueError as exc:
            messagebox.showerror("設定錯誤", str(exc), parent=root)
            return

        output_value = output_var.get().strip()
        if not output_value:
            messagebox.showerror(
                "設定錯誤", "請選擇輸出資料夾。", parent=root
            )
            return
        output_dir = os.path.abspath(
            os.path.expandvars(os.path.expanduser(output_value))
        )

        fits_path = fits_var.get().strip()
        if fits_path:
            fits_path = os.path.abspath(
                os.path.expandvars(os.path.expanduser(fits_path))
            )
            if not os.path.isfile(fits_path):
                messagebox.showerror(
                    "設定錯誤", f"找不到 FITS 檔案：\n{fits_path}", parent=root
                )
                return
        else:
            fits_path = None

        state["completed"] = 0
        progress.configure(maximum=len(selected_files), value=0)
        status_var.set(f"準備分析 {len(selected_files)} 個檔案…")
        append_log(f"開始批次分析，共 {len(selected_files)} 個檔案。")
        set_running(True)

        def analyze_files() -> None:
            succeeded = 0
            failed = 0
            try:
                for index, source_path in enumerate(selected_files, start=1):
                    events.put(
                        (
                            "log",
                            f"[{index}/{len(selected_files)}] 分析：{source_path}",
                        )
                    )
                    try:
                        result = export_direction_histogram(
                            source_path,
                            output_dir=output_dir,
                            base_name=_feature_base_name(source_path),
                            coherence_min=coherence_min,
                            coherence_max=coherence_max,
                            fits_path=fits_path,
                        )
                    except Exception as exc:
                        failed += 1
                        events.put(
                            (
                                "log",
                                f"失敗：{source_path}\n"
                                f"{type(exc).__name__}: {exc}\n"
                                f"{traceback.format_exc()}",
                            )
                        )
                    else:
                        succeeded += 1
                        events.put(("result", (source_path, result)))
                        events.put(
                            (
                                "log",
                                f"完成：{source_path}\n輸出：{result['output_dir']}",
                            )
                        )
                    finally:
                        events.put(("item_done", None))
            except Exception as exc:
                events.put(
                    (
                        "fatal",
                        f"批次執行中止：{type(exc).__name__}: {exc}\n"
                        f"{traceback.format_exc()}",
                    )
                )
            finally:
                events.put(
                    (
                        "finished",
                        f"批次結束：成功 {succeeded} 個，失敗 {failed} 個。",
                    )
                )

        threading.Thread(target=analyze_files, daemon=True).start()
        root.after(100, poll_events)

    run_button.configure(command=start_batch)

    chart_options = {
        "方向熱密度圖": "axial_distribution_heatmap_path",
        "方向熱密度圖（上下拼接）": "axial_distribution_stacked_path",
        "方向分布玫瑰圖": "png_path",
        "分類方向玫瑰圖": "classified_roses_path",
        "緯度方向峰值分類圖": "direction_modes_path",
        "緯度平均方向圖": "mean_direction_path",
        "盤面方向疊圖": "disk_overlay_path",
    }

    def open_comparison() -> None:
        selected_indices = file_list.curselection()
        if len(selected_indices) != 2:
            messagebox.showwarning(
                "請選兩個資料",
                "請在上方清單按住 Ctrl 選取兩個已分析的資料檔。",
                parent=root,
            )
            return

        selected_sources = [files[index] for index in selected_indices]
        missing_results = [
            source for source in selected_sources if source not in state["results"]
        ]
        if missing_results:
            messagebox.showwarning(
                "尚未分析",
                "請先完成這兩個檔案的批次分析，再開啟左右比較。",
                parent=root,
            )
            return

        comparison_window = tk.Toplevel(root)
        comparison_window.title("方向分析左右比較")
        comparison_window.geometry("1400x850")
        comparison_window.minsize(800, 500)

        toolbar = ttk.Frame(comparison_window, padding=8)
        toolbar.pack(fill="x")
        ttk.Label(toolbar, text="比較圖表：").pack(side="left")
        chart_var = tk.StringVar(value=next(iter(chart_options)))
        chart_picker = ttk.Combobox(
            toolbar,
            textvariable=chart_var,
            values=list(chart_options),
            state="readonly",
            width=28,
        )
        chart_picker.pack(side="left", padx=(4, 8))

        figure_frame = ttk.Frame(comparison_window)
        figure_frame.pack(fill="both", expand=True)
        canvas_state: dict[str, Any] = {"canvas": None, "figure": None}

        def render_comparison(*_args: Any) -> None:
            from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
            from matplotlib.figure import Figure

            result_key = chart_options[chart_var.get()]
            paths = [
                state["results"][source].get(result_key)
                for source in selected_sources
            ]
            if any(not path or not os.path.isfile(path) for path in paths):
                messagebox.showerror(
                    "圖表不存在",
                    f"所選圖表無法用於這兩份資料：{chart_var.get()}",
                    parent=comparison_window,
                )
                return

            if canvas_state["canvas"] is not None:
                canvas_state["canvas"].get_tk_widget().destroy()
                plt.close(canvas_state["figure"])

            figure = Figure(figsize=(14, 7), dpi=100)
            axes = figure.subplots(1, 2)
            for axis, source, image_path in zip(
                axes, selected_sources, paths
            ):
                axis.imshow(plt.imread(image_path))
                axis.set_title(_feature_base_name(source), fontsize=11)
                axis.axis("off")
            figure.tight_layout()
            canvas = FigureCanvasTkAgg(figure, master=figure_frame)
            canvas.draw()
            canvas.get_tk_widget().pack(fill="both", expand=True)
            canvas_state["canvas"] = canvas
            canvas_state["figure"] = figure

        chart_picker.bind("<<ComboboxSelected>>", render_comparison)
        render_comparison()

        def close_comparison() -> None:
            if canvas_state["figure"] is not None:
                plt.close(canvas_state["figure"])
            comparison_window.destroy()

        comparison_window.protocol("WM_DELETE_WINDOW", close_comparison)

    compare_button.configure(command=open_comparison)

    def close_window() -> None:
        if state["running"]:
            messagebox.showwarning(
                "分析尚未完成",
                "請等待批次分析結束後再關閉視窗。",
                parent=root,
            )
            return
        root.destroy()

    root.protocol("WM_DELETE_WINDOW", close_window)
    root.mainloop()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="太陽纖維方向分析；預設啟動圖形介面。"
    )
    parser.add_argument(
        "--cli",
        action="store_true",
        help="使用原本的命令列互動模式。",
    )
    arguments = parser.parse_args()
    if arguments.cli:
        _run_cli()
    else:
        launch_direction_histogram_gui()
