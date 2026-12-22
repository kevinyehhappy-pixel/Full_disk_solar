"""Select FITS image regions and compare their original pixel brightness."""

import csv
import os
import sys
import tkinter as tk
from tkinter import filedialog, messagebox
from typing import Dict, List, Optional, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np
from astropy.io import fits

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from image_range_picker import (
    ImageRangeSelectionCancelled,
    get_selectable_image_ranges,
    image_ranges_json_path,
    load_image_ranges,
    pick_array_ranges,
    save_image_ranges,
)

_SELECTABLE_MAX_RADIUS_RATIO = 0.92
_SELECTABLE_INSET_PIXELS = 0.0


def load_fits_image(path: str) -> Tuple[np.ndarray, Dict[str, str]]:
    """Load the first 2D FITS image HDU and its relevant metadata."""
    try:
        with fits.open(path) as hdus:
            for hdu_index, hdu in enumerate(hdus):
                if hdu.data is None or getattr(hdu.data, "ndim", 0) != 2:
                    continue
                image = np.asarray(hdu.data, dtype=np.float64)
                metadata = {
                    "hdu_index": str(hdu_index),
                    "unit": str(hdu.header.get("BUNIT", "unspecified")),
                    "observation_time": str(hdu.header.get("DATE-OBS", "unknown")),
                    "instrument": str(hdu.header.get("INSTRUME", "unknown")),
                    "crpix1": str(hdu.header.get("CRPIX1", "")),
                    "crpix2": str(hdu.header.get("CRPIX2", "")),
                    "rsun_obs": str(hdu.header.get("RSUN_OBS", "")),
                    "rsun_pix": str(hdu.header.get("RSUN_PIX", "")),
                    "radius_px": str(hdu.header.get("RADIUS", "")),
                    "r_sun": str(hdu.header.get("R_SUN", "")),
                    "cdelt1": str(hdu.header.get("CDELT1", "")),
                    "cunit1": str(hdu.header.get("CUNIT1", "")),
                }
                if not np.any(np.isfinite(image)):
                    raise ValueError("FITS 影像沒有有效的有限亮度值。")
                return image, metadata
    except OSError as error:
        raise OSError(f"無法開啟 FITS 檔案：{path}") from error

    raise ValueError(f"FITS 檔案沒有二維影像資料：{path}")


def make_display_image(image: np.ndarray) -> np.ndarray:
    """Create a percentile-stretched preview without changing measured values."""
    finite_values = image[np.isfinite(image)]
    lower, upper = np.percentile(finite_values, [1.0, 99.0])
    if upper <= lower:
        preview = np.zeros(image.shape, dtype=np.uint8)
    else:
        scaled = np.clip((image - lower) * (255.0 / (upper - lower)), 0, 255)
        scaled[~np.isfinite(image)] = 0
        preview = scaled.astype(np.uint8)
    return cv2.cvtColor(preview, cv2.COLOR_GRAY2BGR)


def estimate_disk_geometry(
    image: np.ndarray,
    metadata: Dict[str, str],
) -> Tuple[float, float, float]:
    """Use Class 2's metadata-first geometry, then its contour fallback."""
    image_height, image_width = image.shape
    min_dimension = min(image.shape)
    center_x: Optional[float] = None
    center_y: Optional[float] = None
    radius: Optional[float] = None

    try:
        crpix1 = float(metadata["crpix1"])
        if np.isfinite(crpix1):
            center_x = crpix1 - 1.0
    except (KeyError, TypeError, ValueError):
        pass
    try:
        crpix2 = float(metadata["crpix2"])
        if np.isfinite(crpix2):
            center_y = image_height - crpix2
    except (KeyError, TypeError, ValueError):
        pass

    for key in ("rsun_pix", "radius_px", "r_sun"):
        try:
            candidate = float(metadata[key])
        except (KeyError, TypeError, ValueError):
            continue
        if (
            np.isfinite(candidate)
            and 0.25 * min_dimension < candidate < 0.55 * min_dimension
        ):
            radius = candidate
            break

    if radius is None:
        try:
            rsun_obs = float(metadata["rsun_obs"])
            cdelt1 = abs(float(metadata["cdelt1"]))
            unit = metadata.get("cunit1", "").strip().lower()
            if unit in ("deg", "degree", "degrees"):
                cdelt1 *= 3600.0
            if rsun_obs > 0 and cdelt1 > 0:
                candidate = rsun_obs / cdelt1
                if 0.25 * min_dimension < candidate < 0.55 * min_dimension:
                    radius = candidate
        except (KeyError, TypeError, ValueError, ZeroDivisionError):
            pass

    has_valid_metadata_geometry = (
        center_x is not None
        and center_y is not None
        and radius is not None
        and 0.3 * image_width < center_x < 0.7 * image_width
        and 0.3 * image_height < center_y < 0.7 * image_height
        and 0.25 * min_dimension < radius < 0.55 * min_dimension
    )
    if has_valid_metadata_geometry:
        return center_x, center_y, radius

    clean_for_fit = np.nan_to_num(
        image,
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )
    clean_for_fit = np.clip(clean_for_fit, 0, None)
    fit_image = cv2.normalize(
        clean_for_fit,
        None,
        0,
        255,
        cv2.NORM_MINMAX,
    ).astype(np.uint8)
    fit_image[int(image_height * 0.85) :, int(image_width * 0.8) :] = 0
    _, threshold = cv2.threshold(fit_image, 30, 255, cv2.THRESH_BINARY)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    threshold = cv2.morphologyEx(threshold, cv2.MORPH_OPEN, kernel)
    threshold = cv2.morphologyEx(threshold, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(
        threshold, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
    )
    if not contours:
        raise ValueError("無法估計日面中心與半徑，不能進行徑向亮度校正。")

    moments = cv2.moments(max(contours, key=cv2.contourArea))
    if moments["m00"] <= 0:
        raise ValueError("日面輪廓面積無效，不能進行徑向亮度校正。")
    center_x = float(moments["m10"] / moments["m00"])
    center_y = float(moments["m01"] / moments["m00"])
    radius = float(np.sqrt(moments["m00"] / np.pi))

    if not (
        center_x is not None
        and center_y is not None
        and radius is not None
        and 0.3 * image_width < center_x < 0.7 * image_width
        and 0.3 * image_height < center_y < 0.7 * image_height
        and 0.25 * min_dimension < radius < 0.55 * min_dimension
    ):
        raise ValueError(
            f"估計的日面幾何不合理：中心=({center_x}, {center_y}), 半徑={radius}。"
        )
    return center_x, center_y, radius


def correct_limb_darkening(
    image: np.ndarray,
    metadata: Dict[str, str],
    maximum_radius_ratio: float = 0.9,
    disk_geometry: Optional[Tuple[float, float, float]] = None,
) -> Tuple[np.ndarray, np.ndarray, Tuple[float, float, float]]:
    """Flatten the quiet-Sun radial brightness profile inside the selected disk."""
    center_x, center_y, radius = (
        disk_geometry
        if disk_geometry is not None
        else estimate_disk_geometry(image, metadata)
    )
    image_height, image_width = image.shape
    y_coordinates, x_coordinates = np.ogrid[:image_height, :image_width]
    radial_distance = np.hypot(
        x_coordinates - center_x,
        y_coordinates - center_y,
    )
    radial_ratio = radial_distance / radius
    solar_mask = np.isfinite(image) & (radial_ratio <= maximum_radius_ratio)
    if not np.any(solar_mask):
        raise ValueError("日面有效範圍內沒有可用的亮度像素。")

    bin_count = 36
    bin_edges = np.linspace(0.0, maximum_radius_ratio, bin_count + 1)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2.0
    profile = np.full(bin_count, np.nan, dtype=float)
    for bin_index in range(bin_count):
        annulus = (
            solar_mask
            & (radial_ratio >= bin_edges[bin_index])
            & (radial_ratio < bin_edges[bin_index + 1])
        )
        samples = image[annulus]
        if samples.size:
            profile[bin_index] = float(np.median(samples))

    valid_profile = np.isfinite(profile)
    if np.count_nonzero(valid_profile) < 6:
        raise ValueError("有效徑向環帶不足，無法可靠估計亮度基準。")
    profile = np.interp(
        bin_centers,
        bin_centers[valid_profile],
        profile[valid_profile],
    )
    smooth_offsets = np.arange(-2, 3, dtype=float)
    smooth_kernel = np.exp(-0.5 * (smooth_offsets / 1.0) ** 2)
    smooth_kernel /= np.sum(smooth_kernel)
    smooth_profile = np.convolve(
        np.pad(profile, (2, 2), mode="edge"),
        smooth_kernel,
        mode="valid",
    )

    reference_profile = smooth_profile[bin_centers <= 0.1]
    reference_brightness = float(np.median(reference_profile))
    if reference_brightness <= 0 or np.any(smooth_profile <= 0):
        raise ValueError(
            "徑向亮度基準包含非正值，無法安全套用乘法校正。"
        )

    local_baseline = np.interp(
        radial_ratio,
        bin_centers,
        smooth_profile,
        left=smooth_profile[0],
        right=smooth_profile[-1],
    )
    corrected = image.copy()
    correction_factor = reference_brightness / local_baseline
    corrected[solar_mask] = image[solar_mask] * correction_factor[solar_mask]
    return corrected, solar_mask, (center_x, center_y, radius)


def save_corrected_fits(
    source_path: str,
    output_path: str,
    hdu_index: int,
    corrected_north_up: np.ndarray,
) -> str:
    """Save corrected data in the original FITS orientation and HDU structure."""
    source_path = os.path.abspath(source_path)
    output_path = os.path.abspath(output_path)
    if os.path.normcase(source_path) == os.path.normcase(output_path):
        raise ValueError("校正影像不能覆寫原始 FITS 檔案。")
    if not os.path.isdir(os.path.dirname(output_path)):
        raise FileNotFoundError(
            f"校正影像輸出資料夾不存在：{os.path.dirname(output_path)}"
        )

    with fits.open(source_path, memmap=False) as hdus:
        if not 0 <= hdu_index < len(hdus):
            raise ValueError(f"FITS HDU 索引無效：{hdu_index}")
        corrected_hdu = hdus[hdu_index]
        if corrected_hdu.data is None or corrected_hdu.data.ndim != 2:
            raise ValueError("指定的 FITS HDU 不是二維影像。")
        if corrected_hdu.data.shape != corrected_north_up.shape:
            raise ValueError("校正影像尺寸與來源 FITS HDU 不相符。")

        corrected_hdu.data = np.flipud(corrected_north_up).copy()
        for keyword in ("BSCALE", "BZERO", "BLANK", "DATAMIN", "DATAMAX"):
            corrected_hdu.header.remove(
                keyword,
                remove_all=True,
                ignore_missing=True,
            )
        corrected_hdu.header.add_history(
            "Radial limb-darkening corrected using annular median profile "
            "within 0.9 solar radii."
        )
        hdus.writeto(output_path, overwrite=True, checksum=True)
    return output_path


def save_corrected_png(
    output_path: str,
    corrected_north_up: np.ndarray,
) -> str:
    """Save an 8-bit stretched preview of the corrected FITS image."""
    output_path = os.path.abspath(output_path)
    if os.path.splitext(output_path)[1].lower() != ".png":
        raise ValueError("校正影像預覽的檔案副檔名必須是 .png。")
    if not os.path.isdir(os.path.dirname(output_path)):
        raise FileNotFoundError(
            f"PNG 輸出資料夾不存在：{os.path.dirname(output_path)}"
        )
    preview = make_display_image(corrected_north_up)
    success, encoded = cv2.imencode(".png", preview)
    if not success:
        raise OSError(f"無法編碼校正影像預覽：{output_path}")
    encoded.tofile(output_path)
    return output_path


def summarize_brightness(values: np.ndarray, label: str, unit: str) -> Dict[str, object]:
    finite_values = values[np.isfinite(values)]
    if finite_values.size == 0:
        raise ValueError(f"{label}沒有有效的亮度像素。")
    return {
        "area": label,
        "unit": unit,
        "pixel_count": int(finite_values.size),
        "mean": float(np.mean(finite_values)),
        "median": float(np.median(finite_values)),
        "std": float(np.std(finite_values)),
        "min": float(np.min(finite_values)),
        "p05": float(np.percentile(finite_values, 5)),
        "p95": float(np.percentile(finite_values, 95)),
        "max": float(np.max(finite_values)),
    }


def _filter_histogram_values(
    values: np.ndarray,
    exclude_zero_pixels: bool,
) -> np.ndarray:
    valid_mask = np.isfinite(values)
    if exclude_zero_pixels:
        valid_mask &= values != 0
    return values[valid_mask]


def _add_histogram_statistics(
    axis: plt.Axes,
    values: np.ndarray,
    label: str,
    color: str,
    show_mean: bool,
    show_median: bool,
    show_std_dev: bool,
) -> None:
    mean = float(np.mean(values))
    if show_std_dev:
        std_dev = float(np.std(values))
        axis.axvspan(
            mean - std_dev,
            mean + std_dev,
            color=color,
            alpha=0.12,
            label=f"{label} ±1 SD",
        )
    if show_mean:
        axis.axvline(
            mean,
            color=color,
            linestyle="--",
            linewidth=1.3,
            label=f"{label} mean = {mean:.5g}",
        )
    if show_median:
        median = float(np.median(values))
        axis.axvline(
            median,
            color=color,
            linestyle=":",
            linewidth=1.5,
            label=f"{label} median = {median:.5g}",
        )


def analyze_brightness(
    fits_path: str,
    output_directory: str = "",
    show: bool = True,
    parent: Optional[tk.Misc] = None,
    apply_limb_correction: bool = False,
    corrected_fits_output_path: Optional[str] = None,
    corrected_png_output_path: Optional[str] = None,
    generate_histogram: bool = True,
    exclude_zero_pixels: bool = True,
    show_mean: bool = True,
    show_median: bool = True,
    show_std_dev: bool = False,
) -> Tuple[Optional[str], Optional[str], str, List[Dict[str, object]]]:
    """Select grid cells, plot their brightness distribution, and save statistics."""
    fits_path = os.path.abspath(fits_path)
    if not output_directory:
        output_directory = os.path.dirname(fits_path)
    output_directory = os.path.abspath(output_directory)
    os.makedirs(output_directory, exist_ok=True)

    image, metadata = load_fits_image(fits_path)
    image = np.flipud(image).copy()
    metadata["coordinate_orientation"] = "solar_north_up (vertical flip)"
    image_height, image_width = image.shape
    valid_mask = np.isfinite(image)
    disk_geometry = estimate_disk_geometry(image, metadata)
    display_image = make_display_image(image)
    selectable_ranges = get_selectable_image_ranges(
        display_image,
        max_radius_ratio=_SELECTABLE_MAX_RADIUS_RATIO,
        inset_pixels=_SELECTABLE_INSET_PIXELS,
        disk_geometry=disk_geometry,
    )
    selectable_mask = np.zeros((image_height, image_width), dtype=bool)
    for x1, y1, x2, y2 in selectable_ranges:
        selectable_mask[y1 : y2 + 1, x1 : x2 + 1] = True
    selectable_mask &= valid_mask
    corrected_image = None
    solar_mask = None
    if apply_limb_correction:
        corrected_image, solar_mask, disk_geometry = correct_limb_darkening(
            image,
            metadata,
            disk_geometry=disk_geometry,
        )
    if corrected_fits_output_path is not None:
        if not apply_limb_correction or corrected_image is None:
            raise ValueError("儲存校正 FITS 前必須先啟用徑向亮度修正。")
        save_corrected_fits(
            fits_path,
            corrected_fits_output_path,
            int(metadata["hdu_index"]),
            corrected_image,
        )
    if corrected_png_output_path is not None:
        if not apply_limb_correction or corrected_image is None:
            raise ValueError("輸出校正 PNG 前必須先啟用徑向亮度修正。")
        if (
            corrected_fits_output_path is not None
            and os.path.normcase(os.path.abspath(corrected_png_output_path))
            == os.path.normcase(os.path.abspath(corrected_fits_output_path))
        ):
            raise ValueError("校正 PNG 與 FITS 必須使用不同的輸出路徑。")
        save_corrected_png(corrected_png_output_path, corrected_image)

    saved_ranges = load_image_ranges(fits_path, output_directory)
    if (
        saved_ranges is None
        and os.path.normcase(output_directory)
        != os.path.normcase(os.path.dirname(fits_path))
    ):
        saved_ranges = load_image_ranges(fits_path)
    if saved_ranges:
        from tkinter import messagebox

        reuse_ranges = messagebox.askyesno(
            "已存在方格選取",
            f"此 FITS 已有 {len(saved_ranges)} 個選取方格。\n"
            "要載入並可繼續編輯嗎？",
            parent=parent,
        )
        initial_ranges = saved_ranges if reuse_ranges else []
    else:
        initial_ranges = []

    try:
        selected_ranges = pick_array_ranges(
            display_image,
            display_name=f"{os.path.basename(fits_path)} (FITS brightness)",
            initial_ranges=initial_ranges,
            max_radius_ratio=_SELECTABLE_MAX_RADIUS_RATIO,
            inset_pixels=_SELECTABLE_INSET_PIXELS,
            disk_geometry=disk_geometry,
        )
    except ImageRangeSelectionCancelled:
        selected_ranges = []
    if selected_ranges:
        save_image_ranges(
            fits_path,
            selected_ranges,
            output_directory=output_directory,
        )

    selected_mask = np.zeros((image_height, image_width), dtype=bool)
    for x1, y1, x2, y2 in selected_ranges:
        selected_mask[y1 : y2 + 1, x1 : x2 + 1] = True
    selected_mask &= valid_mask

    unit = metadata["unit"]
    summaries: List[Dict[str, object]] = []

    def append_summary(values: np.ndarray, area: str, processing: str) -> None:
        summary = summarize_brightness(values, area, unit)
        summary["processing"] = processing
        summaries.append(summary)

    if (
        apply_limb_correction
        and corrected_image is not None
        and solar_mask is not None
        and disk_geometry is not None
    ):
        metadata["correction_method"] = (
            "annular median profile; solar radius <= 0.9R"
        )
        metadata["disk_center_x"] = f"{disk_geometry[0]:.4f}"
        metadata["disk_center_y"] = f"{disk_geometry[1]:.4f}"
        metadata["disk_radius_px"] = f"{disk_geometry[2]:.4f}"
        metadata["correction_radius_ratio"] = "0.9"
        analysis_mask = valid_mask & selectable_mask
        append_summary(image[analysis_mask], "Selectable area", "raw")
        append_summary(
            corrected_image[analysis_mask],
            "Selectable area",
            "limb_corrected",
        )
        selected_area_mask = selected_mask & analysis_mask
        if np.any(selected_area_mask):
            append_summary(image[selected_area_mask], "Selected cells", "raw")
            append_summary(
                corrected_image[selected_area_mask],
                "Selected cells",
                "limb_corrected",
            )
    else:
        metadata["correction_method"] = "none"
        metadata["disk_center_x"] = ""
        metadata["disk_center_y"] = ""
        metadata["disk_radius_px"] = ""
        metadata["correction_radius_ratio"] = ""
        analysis_mask = valid_mask & selectable_mask
        append_summary(image[analysis_mask], "Selectable area", "raw")
        if np.any(selected_mask):
            append_summary(image[selected_mask], "Selected cells", "raw")

    base_name = os.path.splitext(os.path.basename(fits_path))[0]
    if base_name.lower().endswith(".fits"):
        base_name = base_name[:-5]

    output_suffix = "_limb_corrected" if apply_limb_correction else ""
    chart_path = None
    selectable_chart_path = None
    if generate_histogram:
        chart_path = os.path.join(
            output_directory,
            f"{base_name}_brightness_distribution{output_suffix}.png",
        )
        selectable_chart_path = os.path.join(
            output_directory,
            f"{base_name}_selectable_area_brightness_histogram{output_suffix}.png",
        )
    csv_path = os.path.join(
        output_directory,
        f"{base_name}_brightness_summary{output_suffix}.csv",
    )

    with open(csv_path, "w", newline="", encoding="utf-8-sig") as csv_file:
        fieldnames = [
            "fits_file",
            "hdu_index",
            "observation_time",
            "instrument",
            "coordinate_orientation",
            "processing",
            "correction_method",
            "disk_center_x",
            "disk_center_y",
            "disk_radius_px",
            "correction_radius_ratio",
            "area",
            "unit",
            "pixel_count",
            "mean",
            "median",
            "std",
            "min",
            "p05",
            "p95",
            "max",
        ]
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        for summary in summaries:
            writer.writerow(
                {
                    **summary,
                    "fits_file": fits_path,
                    "hdu_index": metadata["hdu_index"],
                    "observation_time": metadata["observation_time"],
                    "instrument": metadata["instrument"],
                    "coordinate_orientation": metadata["coordinate_orientation"],
                    "correction_method": metadata["correction_method"],
                    "disk_center_x": metadata["disk_center_x"],
                    "disk_center_y": metadata["disk_center_y"],
                    "disk_radius_px": metadata["disk_radius_px"],
                    "correction_radius_ratio": metadata["correction_radius_ratio"],
                }
            )

    print(f"FITS dimensions: {image_width}x{image_height}")
    print(f"FITS unit: {unit}")
    if disk_geometry is not None:
        print(
            "Shared solar disk geometry: "
            f"center=({disk_geometry[0]:.2f}, {disk_geometry[1]:.2f}), "
            f"radius={disk_geometry[2]:.2f}px"
        )
    for summary in summaries:
        print(
            f"{summary['area']} ({summary['processing']}): "
            f"n={summary['pixel_count']}, "
            f"mean={summary['mean']:.6g}, median={summary['median']:.6g}, "
            f"std={summary['std']:.6g}"
        )
    if selected_ranges:
        print(
            "Selected cell coordinates: "
            f"{image_ranges_json_path(fits_path, output_directory)}"
        )
    if chart_path is None:
        print("Brightness histogram generation skipped.")
    if corrected_fits_output_path is not None:
        print(f"Calibrated FITS saved: {corrected_fits_output_path}")
    if corrected_png_output_path is not None:
        print(f"Calibrated PNG preview saved: {corrected_png_output_path}")
    print(f"Brightness summary saved: {csv_path}")
    if not generate_histogram:
        return chart_path, selectable_chart_path, csv_path, summaries

    selectable_values = _filter_histogram_values(
        image[analysis_mask],
        exclude_zero_pixels,
    )
    if selectable_values.size == 0:
        raise ValueError(
            "0.92R 可選範圍內沒有可用像素可繪製直方圖。"
        )
    corrected_selectable_values = None
    if apply_limb_correction and corrected_image is not None:
        corrected_selectable_values = _filter_histogram_values(
            corrected_image[analysis_mask],
            exclude_zero_pixels,
        )
        if corrected_selectable_values.size == 0:
            raise ValueError("徑向校正後的可選範圍沒有可用直方圖像素。")
    if (
        corrected_selectable_values is not None
        and corrected_image is not None
        and solar_mask is not None
    ):
        selected_area_mask = selected_mask & analysis_mask
        if np.any(selected_area_mask):
            raw_selected = _filter_histogram_values(
                image[selected_area_mask],
                exclude_zero_pixels,
            )
            corrected_selected = _filter_histogram_values(
                corrected_image[selected_area_mask],
                exclude_zero_pixels,
            )
        else:
            raw_selected = np.array([], dtype=float)
            corrected_selected = np.array([], dtype=float)
        has_selected_histogram = (
            raw_selected.size > 0 or corrected_selected.size > 0
        )
        panel_count = 2 if has_selected_histogram else 1
        figure, axes = plt.subplots(1, panel_count, figsize=(7 * panel_count, 6))
        axes_list = np.atleast_1d(axes)
        minimum = min(
            float(np.min(selectable_values)),
            float(np.min(corrected_selectable_values)),
        )
        maximum = max(
            float(np.max(selectable_values)),
            float(np.max(corrected_selectable_values)),
        )
        if has_selected_histogram:
            if raw_selected.size:
                minimum = min(minimum, float(np.min(raw_selected)))
                maximum = max(maximum, float(np.max(raw_selected)))
            if corrected_selected.size:
                minimum = min(minimum, float(np.min(corrected_selected)))
                maximum = max(maximum, float(np.max(corrected_selected)))
        if maximum > minimum:
            bin_edges = np.linspace(minimum, maximum, 61)
        else:
            bin_edges = np.linspace(minimum - 0.5, maximum + 0.5, 61)

        axes_list[0].hist(
            selectable_values,
            bins=bin_edges,
            density=True,
            alpha=0.55,
            label=f"Raw selectable area (n={selectable_values.size:,})",
        )
        axes_list[0].hist(
            corrected_selectable_values,
            bins=bin_edges,
            density=True,
            alpha=0.55,
            label=(
                "Corrected selectable area "
                f"(n={corrected_selectable_values.size:,})"
            ),
        )
        _add_histogram_statistics(
            axes_list[0],
            selectable_values,
            "Raw selectable area",
            "C0",
            show_mean,
            show_median,
            show_std_dev,
        )
        _add_histogram_statistics(
            axes_list[0],
            corrected_selectable_values,
            "Corrected selectable area",
            "C1",
            show_mean,
            show_median,
            show_std_dev,
        )
        axes_list[0].set_title("Selectable area (0.92R)")
        if has_selected_histogram:
            if raw_selected.size:
                axes_list[1].hist(
                    raw_selected,
                    bins=bin_edges,
                    density=True,
                    alpha=0.55,
                    label=f"Raw selected cells (n={raw_selected.size:,})",
                )
                _add_histogram_statistics(
                    axes_list[1],
                    raw_selected,
                    "Raw selected cells",
                    "C0",
                    show_mean,
                    show_median,
                    show_std_dev,
                )
            if corrected_selected.size:
                axes_list[1].hist(
                    corrected_selected,
                    bins=bin_edges,
                    density=True,
                    alpha=0.55,
                    label=(
                        "Corrected selected cells "
                        f"(n={corrected_selected.size:,})"
                    ),
                )
                _add_histogram_statistics(
                    axes_list[1],
                    corrected_selected,
                    "Corrected selected cells",
                    "C1",
                    show_mean,
                    show_median,
                    show_std_dev,
                )
            axes_list[1].set_title("Selected cells")
        for axis in axes_list:
            axis.set_xlabel(f"FITS pixel brightness ({unit})")
            axis.set_ylabel("Probability density")
            axis.grid(axis="y", alpha=0.25)
            axis.legend()
        figure.suptitle(
            f"Limb-darkening Correction Comparison within Selectable Area "
            f"(correction inside 0.9R)\n"
            f"{os.path.basename(fits_path)} | "
            f"{metadata['instrument']} | {metadata['observation_time']}"
        )
    else:
        bin_edges = np.histogram_bin_edges(selectable_values, bins=60)
        figure, axis = plt.subplots(figsize=(11, 6))
        axis.hist(
            selectable_values,
            bins=bin_edges,
            density=True,
            color="steelblue",
            alpha=0.55,
            label=f"Selectable area (n={selectable_values.size:,})",
        )
        selected_values = _filter_histogram_values(
            image[selected_mask],
            exclude_zero_pixels,
        )
        if selected_values.size:
            axis.hist(
                selected_values,
                bins=bin_edges,
                density=True,
                color="darkorange",
                alpha=0.65,
                label=f"Selected cells (n={selected_values.size:,})",
            )
            _add_histogram_statistics(
                axis,
                selected_values,
                "Selected cells",
                "darkorange",
                show_mean,
                show_median,
                show_std_dev,
            )
        _add_histogram_statistics(
            axis,
            selectable_values,
            "Selectable area",
            "navy",
            show_mean,
            show_median,
            show_std_dev,
        )
        axis.set_xlabel(f"FITS pixel brightness ({unit})")
        axis.set_ylabel("Probability density")
        axis.set_title(
            f"FITS Brightness Distribution in Selectable Area\n"
            f"{os.path.basename(fits_path)} | "
            f"{metadata['instrument']} | {metadata['observation_time']}"
        )
        axis.grid(axis="y", alpha=0.25)
        axis.legend()
    figure.tight_layout()
    if chart_path is None:
        raise RuntimeError("Histogram output path was not created.")
    figure.savefig(chart_path, dpi=180)

    if corrected_selectable_values is not None:
        minimum = min(
            float(np.min(selectable_values)),
            float(np.min(corrected_selectable_values)),
        )
        maximum = max(
            float(np.max(selectable_values)),
            float(np.max(corrected_selectable_values)),
        )
    else:
        minimum = float(np.min(selectable_values))
        maximum = float(np.max(selectable_values))

    if maximum > minimum:
        full_bin_edges = np.linspace(minimum, maximum, 81)
    else:
        full_bin_edges = np.linspace(minimum - 0.5, maximum + 0.5, 81)
    full_figure, full_axis = plt.subplots(figsize=(11, 6))
    full_axis.hist(
        selectable_values,
        bins=full_bin_edges,
        density=True,
        alpha=0.55,
        color="steelblue",
        label=f"Selectable area (n={selectable_values.size:,})",
    )
    _add_histogram_statistics(
        full_axis,
        selectable_values,
        "Selectable area",
        "navy",
        show_mean,
        show_median,
        show_std_dev,
    )
    if corrected_selectable_values is not None:
        full_axis.hist(
            corrected_selectable_values,
            bins=full_bin_edges,
            density=True,
            alpha=0.5,
            color="darkorange",
            label=(
                "Limb-corrected selectable area "
                f"(n={corrected_selectable_values.size:,})"
            ),
        )
        _add_histogram_statistics(
            full_axis,
            corrected_selectable_values,
            "Limb-corrected selectable area",
            "darkorange",
            show_mean,
            show_median,
            show_std_dev,
        )
    full_axis.set_xlabel(f"FITS pixel brightness ({unit})")
    full_axis.set_ylabel("Probability density")
    full_axis.set_title(
        f"Selectable-area Brightness Histogram (0.92R)\n"
        f"{os.path.basename(fits_path)} | "
        f"{metadata['instrument']} | {metadata['observation_time']}"
    )
    full_axis.grid(axis="y", alpha=0.25)
    full_axis.legend()
    full_figure.tight_layout()
    if selectable_chart_path is None:
        raise RuntimeError("Selectable-area histogram output path was not created.")
    full_figure.savefig(selectable_chart_path, dpi=180)

    if show:
        plt.show()
    plt.close(figure)
    plt.close(full_figure)

    print(f"Brightness chart saved: {chart_path}")
    print(f"Selectable-area brightness histogram saved: {selectable_chart_path}")
    return chart_path, selectable_chart_path, csv_path, summaries


def main() -> None:
    root = tk.Tk()
    root.title("FITS 亮度分析與徑向校正")
    root.resizable(False, False)

    fits_path = tk.StringVar()
    output_directory = tk.StringVar()
    generate_histogram = tk.BooleanVar(value=True)
    exclude_zero_pixels = tk.BooleanVar(value=True)
    show_histogram_mean = tk.BooleanVar(value=True)
    show_histogram_median = tk.BooleanVar(value=True)
    show_histogram_std_dev = tk.BooleanVar(value=False)
    apply_correction = tk.BooleanVar(value=False)
    save_corrected_image = tk.BooleanVar(value=True)
    save_corrected_png = tk.BooleanVar(value=False)

    def default_corrected_path() -> str:
        source_path = fits_path.get().strip()
        if not source_path:
            return ""
        filename = os.path.basename(source_path)
        lower_filename = filename.lower()
        if lower_filename.endswith(".fits.gz"):
            stem = filename[:-8]
        elif lower_filename.endswith(".fits.fz"):
            stem = filename[:-8]
        else:
            stem = os.path.splitext(filename)[0]
        destination = output_directory.get().strip() or os.path.dirname(
            os.path.abspath(source_path)
        )
        return os.path.join(destination, f"{stem}_limb_corrected.fits")

    def default_corrected_png_path() -> str:
        source_path = fits_path.get().strip()
        if not source_path:
            return ""
        filename = os.path.basename(source_path)
        lower_filename = filename.lower()
        if lower_filename.endswith(".fits.gz"):
            stem = filename[:-8]
        elif lower_filename.endswith(".fits.fz"):
            stem = filename[:-8]
        else:
            stem = os.path.splitext(filename)[0]
        destination = output_directory.get().strip() or os.path.dirname(
            os.path.abspath(source_path)
        )
        return os.path.join(destination, f"{stem}_limb_corrected.png")

    def update_correction_controls() -> None:
        correction_enabled = apply_correction.get()
        save_checkbox.configure(
            state=tk.NORMAL if correction_enabled else tk.DISABLED
        )
        save_png_checkbox.configure(
            state=tk.NORMAL if correction_enabled else tk.DISABLED
        )

    def browse_fits() -> None:
        selected_path = filedialog.askopenfilename(
            parent=root,
            title="選擇 FITS 影像",
            filetypes=[
                ("FITS 影像", "*.fits *.fit *.fts *.fits.fz *.fits.gz"),
                ("所有檔案", "*.*"),
            ],
        )
        if selected_path:
            fits_path.set(selected_path)
            if not output_directory.get().strip():
                output_directory.set(os.path.dirname(selected_path))

    def browse_output_directory() -> None:
        selected_path = filedialog.askdirectory(
            parent=root,
            title="選擇所有儲存資料的輸出資料夾",
            mustexist=True,
        )
        if selected_path:
            output_directory.set(selected_path)

    def start_analysis() -> None:
        selected_fits_path = fits_path.get().strip()
        if not selected_fits_path:
            messagebox.showerror(
                "缺少 FITS 影像",
                "請先選擇要分析的 FITS 影像。",
                parent=root,
            )
            return
        if not os.path.isfile(selected_fits_path):
            messagebox.showerror(
                "找不到 FITS 影像",
                f"檔案不存在：\n{selected_fits_path}",
                parent=root,
            )
            return

        selected_output_directory = os.path.abspath(
            output_directory.get().strip()
            or os.path.dirname(os.path.abspath(selected_fits_path))
        )
        output_directory.set(selected_output_directory)
        selected_corrected_path = (
            default_corrected_path()
            if apply_correction.get() and save_corrected_image.get()
            else None
        )
        selected_corrected_png_path = (
            default_corrected_png_path()
            if apply_correction.get() and save_corrected_png.get()
            else None
        )

        for output_path in (
            selected_corrected_path,
            selected_corrected_png_path,
        ):
            if output_path and os.path.exists(output_path):
                if not messagebox.askyesno(
                    "確認覆寫",
                    f"檔案已存在，要覆寫嗎？\n{output_path}",
                    parent=root,
                ):
                    return

        root.withdraw()
        try:
            chart_path, selectable_chart_path, csv_path, _ = analyze_brightness(
                selected_fits_path,
                output_directory=selected_output_directory,
                parent=root,
                apply_limb_correction=apply_correction.get(),
                corrected_fits_output_path=selected_corrected_path,
                corrected_png_output_path=selected_corrected_png_path,
                generate_histogram=generate_histogram.get(),
                exclude_zero_pixels=exclude_zero_pixels.get(),
                show_mean=show_histogram_mean.get(),
                show_median=show_histogram_median.get(),
                show_std_dev=show_histogram_std_dev.get(),
            )
        except ImageRangeSelectionCancelled:
            root.deiconify()
            saved_calibrated_paths = [
                path
                for path in (
                    selected_corrected_path,
                    selected_corrected_png_path,
                )
                if path is not None
            ]
            if saved_calibrated_paths:
                messagebox.showinfo(
                    "選取已取消",
                    (
                        "方格選取已取消，但校正影像已先行儲存：\n"
                        + "\n".join(saved_calibrated_paths)
                    ),
                    parent=root,
                )
            else:
                messagebox.showinfo(
                    "選取已取消",
                    "方格選取已取消，未產生分析圖表或統計資料。",
                    parent=root,
                )
        except (OSError, ValueError, RuntimeError, cv2.error) as error:
            root.deiconify()
            messagebox.showerror("FITS 亮度分析失敗", str(error), parent=root)
        else:
            completion_items = []
            if chart_path is not None:
                completion_items.append(f"亮度分布圖：\n{chart_path}")
            if selectable_chart_path is not None:
                completion_items.append(
                    f"0.92R 可選範圍亮度直方圖：\n{selectable_chart_path}"
                )
            completion_items.append(f"統計 CSV：\n{csv_path}")
            completion_message = "\n\n".join(completion_items)
            if selected_corrected_path is not None:
                completion_message += (
                    f"\n\n校正後 FITS：\n{selected_corrected_path}"
                )
            if selected_corrected_png_path is not None:
                completion_message += (
                    f"\n\n校正後 PNG 預覽：\n{selected_corrected_png_path}"
                    "\n（8-bit、以第 1 至第 99 百分位亮度拉伸）"
                )
            messagebox.showinfo(
                "分析完成",
                completion_message,
                parent=root,
            )
            root.destroy()

    root.columnconfigure(1, weight=1)
    tk.Label(root, text="輸入 FITS 影像：", anchor="w").grid(
        row=0, column=0, padx=(12, 6), pady=8, sticky="w"
    )
    tk.Entry(root, textvariable=fits_path, width=68).grid(
        row=0, column=1, padx=6, pady=8, sticky="ew"
    )
    tk.Button(root, text="瀏覽...", command=browse_fits, width=10).grid(
        row=0, column=2, padx=(6, 12), pady=8
    )

    tk.Checkbutton(
        root,
        text="產生亮度分布圖與 0.92R 可選範圍直方圖",
        variable=generate_histogram,
    ).grid(row=1, column=0, columnspan=3, padx=12, pady=6, sticky="w")

    histogram_options = tk.LabelFrame(
        root,
        text="直方圖選項（不影響 CSV 統計）",
    )
    tk.Checkbutton(
        histogram_options,
        text="排除亮度值為 0 的像素",
        variable=exclude_zero_pixels,
    ).grid(row=0, column=0, padx=8, pady=4, sticky="w")
    tk.Checkbutton(
        histogram_options,
        text="顯示平均數",
        variable=show_histogram_mean,
    ).grid(row=0, column=1, padx=8, pady=4, sticky="w")
    tk.Checkbutton(
        histogram_options,
        text="顯示中位數",
        variable=show_histogram_median,
    ).grid(row=0, column=2, padx=8, pady=4, sticky="w")
    tk.Checkbutton(
        histogram_options,
        text="顯示 ±1 標準差",
        variable=show_histogram_std_dev,
    ).grid(row=0, column=3, padx=8, pady=4, sticky="w")
    histogram_options.grid(
        row=2,
        column=0,
        columnspan=3,
        padx=12,
        pady=6,
        sticky="w",
    )

    tk.Checkbutton(
        root,
        text=(
            "套用徑向亮度校正（使用同心環帶中位數，"
            "校正日心半徑 0.9R 內）"
        ),
        variable=apply_correction,
        command=update_correction_controls,
    ).grid(row=3, column=0, columnspan=3, padx=12, pady=6, sticky="w")
    save_checkbox = tk.Checkbutton(
        root,
        text="另存校正後 FITS 影像",
        variable=save_corrected_image,
        command=update_correction_controls,
    )
    save_checkbox.grid(
        row=4,
        column=0,
        columnspan=3,
        padx=28,
        pady=4,
        sticky="w",
    )
    save_png_checkbox = tk.Checkbutton(
        root,
        text="另存校正影像 PNG 預覽（8-bit 顯示圖）",
        variable=save_corrected_png,
        command=update_correction_controls,
        state=tk.DISABLED,
    )
    save_png_checkbox.grid(
        row=5,
        column=0,
        columnspan=3,
        padx=28,
        pady=4,
        sticky="w",
    )

    tk.Label(
        root,
        text=(
            "所有產生的圖表、CSV、框選紀錄及校正影像都會儲存到下方資料夾；"
            "校正影像會使用原檔名加上 _limb_corrected。"
        ),
        anchor="w",
        justify="left",
        wraplength=760,
    ).grid(row=6, column=0, columnspan=3, padx=12, pady=(2, 6), sticky="w")

    tk.Label(root, text="所有輸出檔案儲存資料夾：", anchor="w").grid(
        row=7, column=0, padx=(12, 6), pady=8, sticky="w"
    )
    tk.Entry(root, textvariable=output_directory, width=68).grid(
        row=7, column=1, padx=6, pady=8, sticky="ew"
    )
    tk.Button(
        root,
        text="瀏覽...",
        command=browse_output_directory,
        width=10,
    ).grid(row=7, column=2, padx=(6, 12), pady=8)

    tk.Button(
        root,
        text="開始分析與選取方格",
        command=start_analysis,
        width=26,
    ).grid(row=8, column=0, columnspan=3, pady=(6, 4))
    root.mainloop()


if __name__ == "__main__":
    main()
