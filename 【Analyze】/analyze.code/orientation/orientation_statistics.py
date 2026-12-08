"""Summarize axial solar-structure orientations in latitude/longitude bands."""

import argparse
import csv
import os
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np


_CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(_CURRENT_DIR)))
_DEFAULT_OUTPUT_DIR = os.path.join(
    _PROJECT_ROOT, "【Analyze】", "analyze.export", "orientation_statistics"
)

_CSV_FIELDS = [
    "coordinate",
    "bin_start_deg",
    "bin_end_deg",
    "n_patches",
    "n_coherence_qualified",
    "n_unique_blocks",
    "mean_surface_azimuth_deg",
    "resultant_R",
    "circular_std_deg",
    "equator_tilt_deg",
    "representative_area_km2",
    "area_weighted_coherence",
    "direction_weight_sum",
]


def _axial_summary(
    angles_deg: np.ndarray, weights: np.ndarray
) -> Tuple[float, float, float]:
    """Return axial mean angle, resultant length, and axial circular std."""
    valid = np.isfinite(angles_deg) & np.isfinite(weights) & (weights > 0)
    if not np.any(valid):
        return float("nan"), float("nan"), float("nan")

    angles = np.deg2rad(2.0 * angles_deg[valid])
    selected_weights = weights[valid]
    sum_weights = float(np.sum(selected_weights))
    x = float(np.sum(selected_weights * np.cos(angles)))
    y = float(np.sum(selected_weights * np.sin(angles)))
    resultant = float(np.clip(np.hypot(x, y) / sum_weights, 0.0, 1.0))
    mean_angle = float((0.5 * np.rad2deg(np.arctan2(y, x))) % 180.0)
    circular_std = float(
        np.rad2deg(0.5 * np.sqrt(-2.0 * np.log(max(resultant, 1e-12))))
    )
    return mean_angle, resultant, circular_std


def _bin_edges(bin_width: float) -> np.ndarray:
    if (
        not np.isfinite(bin_width)
        or bin_width <= 0
        or not np.isclose(180.0 / bin_width, round(180.0 / bin_width))
    ):
        raise ValueError("bin_width 必須是正數且能整除 180，例如 5、10、15。")
    return np.linspace(-90.0, 90.0, int(round(180.0 / bin_width)) + 1)


def _unique_representatives(
    indices: np.ndarray,
    centers_x: np.ndarray,
    centers_y: np.ndarray,
    coherences: np.ndarray,
    block_size: float,
) -> np.ndarray:
    """Keep the highest-coherence patch in each non-overlapping spatial block."""
    representatives: Dict[Tuple[int, int], int] = {}
    ordered = indices[np.argsort(coherences[indices])]
    for index in ordered:
        key = (
            int(np.floor(centers_x[index] / block_size)),
            int(np.floor(centers_y[index] / block_size)),
        )
        representatives[key] = int(index)
    return np.asarray(list(representatives.values()), dtype=int)


def _summarize_bin(
    coordinate: str,
    lower: float,
    upper: float,
    indices: np.ndarray,
    surface_azimuths: np.ndarray,
    coherences: np.ndarray,
    areas: np.ndarray,
    centers_x: np.ndarray,
    centers_y: np.ndarray,
    coherence_min: float,
    block_size: float,
) -> Dict[str, Any]:
    valid = indices[
        np.isfinite(surface_azimuths[indices])
        & (surface_azimuths[indices] >= 0.0)
        & (surface_azimuths[indices] < 180.0)
        & np.isfinite(coherences[indices])
        & np.isfinite(areas[indices])
        & (areas[indices] > 0.0)
    ]
    qualified = valid[coherences[valid] >= coherence_min]
    unique = _unique_representatives(
        qualified,
        centers_x,
        centers_y,
        coherences,
        block_size,
    ) if qualified.size else np.empty(0, dtype=int)

    if unique.size:
        unique_areas = areas[unique]
        unique_coherences = coherences[unique]
        direction_weights = unique_areas * unique_coherences
        mean_azimuth, resultant, circular_std = _axial_summary(
            surface_azimuths[unique], direction_weights
        )
        tilt = (
            float(((mean_azimuth - 90.0 + 90.0) % 180.0) - 90.0)
            if np.isfinite(mean_azimuth)
            else float("nan")
        )
        representative_area = float(np.sum(unique_areas))
        area_weighted_coherence = float(
            np.average(unique_coherences, weights=unique_areas)
        )
        direction_weight_sum = float(np.sum(direction_weights))
    else:
        mean_azimuth = resultant = circular_std = tilt = float("nan")
        representative_area = area_weighted_coherence = direction_weight_sum = float("nan")

    return {
        "coordinate": coordinate,
        "bin_start_deg": lower,
        "bin_end_deg": upper,
        "n_patches": int(valid.size),
        "n_coherence_qualified": int(qualified.size),
        "n_unique_blocks": int(unique.size),
        "mean_surface_azimuth_deg": mean_azimuth,
        "resultant_R": resultant,
        "circular_std_deg": circular_std,
        "equator_tilt_deg": tilt,
        "representative_area_km2": representative_area,
        "area_weighted_coherence": area_weighted_coherence,
        "direction_weight_sum": direction_weight_sum,
    }


def _plot_orientation_statistics(
    rows: List[Dict[str, Any]], output_dir: str, base_name: str
) -> List[str]:
    plot_specs = [
        (
            "mean_surface_azimuth_deg",
            "Mean Surface Orientation",
            "Mean surface azimuth (deg, axial)",
            "mean_orientation",
        ),
        (
            "resultant_R",
            "Orientation Concentration",
            "Resultant length R",
            "resultant_R",
        ),
        (
            "circular_std_deg",
            "Orientation Dispersion",
            "Axial circular standard deviation (deg)",
            "circular_std",
        ),
        (
            "n_unique_blocks",
            "Qualified Orientation Samples",
            "Number of patches / unique spatial blocks",
            "sample_counts",
        ),
    ]
    plot_paths = []

    for metric, title, ylabel, suffix in plot_specs:
        fig, axes = plt.subplots(2, 1, figsize=(10, 8), constrained_layout=True)
        for axis, coordinate in zip(axes, ("latitude", "longitude")):
            selected = sorted(
                (row for row in rows if row["coordinate"] == coordinate),
                key=lambda row: row["bin_start_deg"],
            )
            x = np.asarray(
                [(row["bin_start_deg"] + row["bin_end_deg"]) / 2.0 for row in selected],
                dtype=float,
            )
            y = np.asarray([row[metric] for row in selected], dtype=float)
            valid = np.isfinite(x) & np.isfinite(y)
            axis.set_title(f"By {coordinate}")

            if metric == "mean_surface_azimuth_deg":
                concentration = np.asarray(
                    [row["resultant_R"] for row in selected], dtype=float
                )
                points = axis.scatter(
                    x[valid],
                    y[valid],
                    c=concentration[valid],
                    cmap="viridis",
                    vmin=0.0,
                    vmax=1.0,
                    s=32,
                )
                fig.colorbar(points, ax=axis, label="Direction concentration R")
                axis.set_ylim(0.0, 180.0)
                axis.set_yticks(np.arange(0.0, 181.0, 30.0))
                axis.set_ylabel(ylabel)
                axis.grid(True, linestyle=":", alpha=0.5)
            elif metric == "n_unique_blocks":
                unique_blocks = y
                qualified = np.asarray(
                    [row["n_coherence_qualified"] for row in selected], dtype=float
                )
                axis.plot(
                    x,
                    qualified,
                    marker=".",
                    linewidth=1.3,
                    label="Coherence-qualified patches (overlapping)",
                )
                axis.plot(
                    x,
                    unique_blocks,
                    marker="o",
                    linewidth=1.5,
                    label="Unique spatial blocks",
                )
                axis.set_ylabel(ylabel)
                axis.legend()
                axis.grid(True, linestyle=":", alpha=0.5)
            else:
                axis.plot(x[valid], y[valid], marker="o", linewidth=1.5)
                if metric == "resultant_R":
                    axis.set_ylim(0.0, 1.0)
                axis.set_ylabel(ylabel)
                axis.grid(True, linestyle=":", alpha=0.5)

            axis.set_xlabel(f"{coordinate.capitalize()} bin center (deg)")

        fig.suptitle(title)
        path = os.path.join(
            output_dir, f"{base_name}_orientation_{suffix}.png"
        )
        fig.savefig(path, dpi=160)
        plt.close(fig)
        plot_paths.append(path)

    return plot_paths


def plot_orientation_statistics_csv(
    csv_path: str,
    output_dir: Optional[str] = None,
    base_name: Optional[str] = None,
) -> List[str]:
    """Create the four summary figures from an existing statistics CSV."""
    required_fields = {
        "coordinate",
        "bin_start_deg",
        "bin_end_deg",
        "n_coherence_qualified",
        "n_unique_blocks",
        "mean_surface_azimuth_deg",
        "resultant_R",
        "circular_std_deg",
    }
    with open(csv_path, newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames is None:
            raise ValueError("統計 CSV 缺少標題列。")
        missing = required_fields.difference(reader.fieldnames)
        if missing:
            raise ValueError(f"統計 CSV 缺少必要欄位: {', '.join(sorted(missing))}")

        rows = []
        for line_number, row in enumerate(reader, start=2):
            try:
                parsed = {"coordinate": row["coordinate"]}
                for field in required_fields - {"coordinate"}:
                    parsed[field] = float(row[field])
                rows.append(parsed)
            except (TypeError, ValueError) as error:
                raise ValueError(
                    f"統計 CSV 第 {line_number} 列含有無效數值。"
                ) from error

    if output_dir is None:
        output_dir = os.path.dirname(os.path.abspath(csv_path))
    os.makedirs(output_dir, exist_ok=True)
    if base_name is None:
        suffix = "_orientation_statistics.csv"
        filename = os.path.basename(csv_path)
        base_name = (
            filename[:-len(suffix)]
            if filename.endswith(suffix)
            else os.path.splitext(filename)[0]
        )
    return _plot_orientation_statistics(rows, output_dir, base_name)


def export_orientation_statistics(
    results_arr: np.ndarray,
    calibrator: Any,
    output_dir: Optional[str] = None,
    base_name: str = "solar",
    coherence_min: float = 0.025,
    latitude_bin_width: float = 5.0,
    longitude_bin_width: float = 10.0,
    base_patch_size: int = 32,
) -> Dict[str, Any]:
    """Compute overlap-aware axial orientation statistics and export one CSV.

    Class 3 columns are: center x/y (1/2), patch size (3), coherence (6),
    latitude/longitude (7/8), and surface azimuth (9).
    """
    arr = np.asarray(results_arr, dtype=float)
    if arr.size == 0:
        arr = np.empty((0, 10), dtype=float)
    if arr.ndim != 2 or arr.shape[1] < 10:
        raise ValueError("results_arr 必須是至少 10 欄的 Class 3 特徵陣列。")
    if not 0.0 <= coherence_min <= 1.0:
        raise ValueError("coherence_min 必須介於 0 與 1。")
    if base_patch_size <= 0:
        raise ValueError("base_patch_size 必須大於 0。")

    lat_edges = _bin_edges(latitude_bin_width)
    lon_edges = _bin_edges(longitude_bin_width)
    centers_x = arr[:, 1]
    centers_y = arr[:, 2]
    patch_sizes = arr[:, 3]
    coherences = arr[:, 6]
    latitudes = arr[:, 7]
    longitudes = arr[:, 8]
    surface_azimuths = arr[:, 9]

    areas = np.full(len(arr), np.nan, dtype=float)
    for index, (cx, cy, patch_size) in enumerate(
        zip(centers_x, centers_y, patch_sizes)
    ):
        if not (
            np.isfinite(cx)
            and np.isfinite(cy)
            and np.isfinite(patch_size)
            and patch_size > 0.0
        ):
            continue
        dimensions = calibrator.calculate_physical_patch_dimensions(
            float(cx), float(cy), patch_size=int(round(patch_size))
        )
        areas[index] = float(dimensions["area_km2"])

    rows: List[Dict[str, Any]] = []
    for coordinate, values, edges in (
        ("latitude", latitudes, lat_edges),
        ("longitude", longitudes, lon_edges),
    ):
        coordinate_valid = np.isfinite(values) & (values >= -90.0) & (values <= 90.0)
        for bin_index, (lower, upper) in enumerate(zip(edges[:-1], edges[1:])):
            if bin_index == len(edges) - 2:
                in_bin = coordinate_valid & (values >= lower) & (values <= upper)
            else:
                in_bin = coordinate_valid & (values >= lower) & (values < upper)
            rows.append(
                _summarize_bin(
                    coordinate,
                    float(lower),
                    float(upper),
                    np.flatnonzero(in_bin),
                    surface_azimuths,
                    coherences,
                    areas,
                    centers_x,
                    centers_y,
                    coherence_min,
                    float(base_patch_size),
                )
            )

    if output_dir is None:
        output_dir = _DEFAULT_OUTPUT_DIR
    os.makedirs(output_dir, exist_ok=True)
    csv_path = os.path.join(output_dir, f"{base_name}_orientation_statistics.csv")
    summary_path = os.path.join(output_dir, f"{base_name}_orientation_statistics.txt")

    with open(csv_path, "w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=_CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    with open(summary_path, "w", encoding="utf-8") as file:
        file.write(f"Coherence 門檻: {coherence_min:g}\n")
        file.write(f"緯度分箱寬度: {latitude_bin_width:g}°\n")
        file.write(f"經度分箱寬度: {longitude_bin_width:g}°\n")
        file.write(f"非重疊空間區塊大小: {base_patch_size} px\n")
        file.write(
            "方向統計使用 surface_azimuth，軸向角以雙倍角法計算；"
            "方向權重為方格面積 × coherence。\n"
        )
        file.write(
            "n_unique_blocks 每個非重疊區塊保留 coherence 最高的方格；"
            "representative_area_km2 為代表方格面積總和，非精確的像素聯集面積。\n"
        )
        file.write(
            "equator_tilt_deg：相對局部東西向（方位角 90°）的軸向傾角；"
            "正值為方位角增加方向。\n"
        )

    plot_paths = _plot_orientation_statistics(rows, output_dir, base_name)
    print(f"[方向統計] 已輸出緯度/經度分箱統計: {csv_path}")
    print(f"[方向統計] 已輸出 {len(plot_paths)} 張摘要圖至: {output_dir}")
    return {
        "csv_path": csv_path,
        "summary_path": summary_path,
        "plot_paths": plot_paths,
        "latitude_bin_count": len(lat_edges) - 1,
        "longitude_bin_count": len(lon_edges) - 1,
        "qualified_patch_count": int(
            np.count_nonzero(
                np.isfinite(coherences)
                & (coherences >= coherence_min)
                & np.isfinite(surface_azimuths)
                & (surface_azimuths >= 0.0)
                & (surface_azimuths < 180.0)
            )
        ),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="從方向統計 CSV 產生四張摘要圖"
    )
    parser.add_argument("csv_path", help="orientation_statistics.csv 路徑")
    parser.add_argument("--output-dir", default=None, help="圖檔輸出目錄")
    parser.add_argument("--base-name", default=None, help="輸出檔名前綴")
    args = parser.parse_args()
    generated = plot_orientation_statistics_csv(
        args.csv_path,
        output_dir=args.output_dir,
        base_name=args.base_name,
    )
    for path in generated:
        print(path)
