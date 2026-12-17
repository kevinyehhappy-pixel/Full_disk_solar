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

_ANALYZE_CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ANALYZE_CODE_DIR not in sys.path:
    sys.path.insert(0, _ANALYZE_CODE_DIR)

from shared.image_range_picker import (
    image_ranges_json_path,
    load_image_ranges,
    pick_array_ranges,
    save_image_ranges,
)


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
    """Get solar disk center/radius in the north-up array coordinates."""
    image_height, image_width = image.shape
    center_x = None
    center_y = None
    radius = None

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

    for key in ("rsun_pix", "r_sun"):
        try:
            candidate = float(metadata[key])
        except (KeyError, TypeError, ValueError):
            continue
        if (
            np.isfinite(candidate)
            and 0.25 * min(image.shape)
            < candidate
            < 0.55 * min(image.shape)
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
                if 0.25 * min(image.shape) < candidate < 0.55 * min(image.shape):
                    radius = candidate
        except (KeyError, TypeError, ValueError, ZeroDivisionError):
            pass

    if center_x is None or center_y is None or radius is None:
        preview = make_display_image(image)[:, :, 0]
        fit_image = preview.copy()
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
        if center_x is None:
            center_x = float(moments["m10"] / moments["m00"])
        if center_y is None:
            center_y = float(moments["m01"] / moments["m00"])
        if radius is None:
            radius = float(np.sqrt(moments["m00"] / np.pi))

    if not (
        0 <= center_x < image_width
        and 0 <= center_y < image_height
        and 0.25 * min(image.shape) < radius < 0.55 * min(image.shape)
    ):
        raise ValueError(
            f"估計的日面幾何不合理：中心=({center_x}, {center_y}), 半徑={radius}。"
        )
    return float(center_x), float(center_y), float(radius)


def correct_limb_darkening(
    image: np.ndarray,
    metadata: Dict[str, str],
    maximum_radius_ratio: float = 0.9,
) -> Tuple[np.ndarray, np.ndarray, Tuple[float, float, float]]:
    """Flatten the quiet-Sun radial brightness profile inside the selected disk."""
    center_x, center_y, radius = estimate_disk_geometry(image, metadata)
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


def analyze_brightness(
    fits_path: str,
    output_directory: str = "",
    show: bool = True,
    parent: Optional[tk.Misc] = None,
    apply_limb_correction: bool = False,
) -> Tuple[str, str, List[Dict[str, object]]]:
    """Select grid cells, plot their brightness distribution, and save statistics."""
    fits_path = os.path.abspath(fits_path)
    image, metadata = load_fits_image(fits_path)
    image = np.flipud(image).copy()
    metadata["coordinate_orientation"] = "solar_north_up (vertical flip)"
    image_height, image_width = image.shape
    valid_mask = np.isfinite(image)
    corrected_image = None
    solar_mask = None
    disk_geometry = None
    if apply_limb_correction:
        corrected_image, solar_mask, disk_geometry = correct_limb_darkening(
            image, metadata
        )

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

    selected_ranges = pick_array_ranges(
        make_display_image(image),
        display_name=f"{os.path.basename(fits_path)} (FITS brightness)",
        initial_ranges=initial_ranges,
    )
    if selected_ranges:
        save_image_ranges(fits_path, selected_ranges)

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
        append_summary(image[solar_mask], "Solar disk", "raw")
        append_summary(corrected_image[solar_mask], "Solar disk", "limb_corrected")
        selected_solar_mask = selected_mask & solar_mask
        if np.any(selected_solar_mask):
            append_summary(image[selected_solar_mask], "Selected cells", "raw")
            append_summary(
                corrected_image[selected_solar_mask],
                "Selected cells",
                "limb_corrected",
            )
        analysis_mask = solar_mask
    else:
        metadata["correction_method"] = "none"
        metadata["disk_center_x"] = ""
        metadata["disk_center_y"] = ""
        metadata["disk_radius_px"] = ""
        metadata["correction_radius_ratio"] = ""
        append_summary(image[valid_mask], "Full image", "raw")
        if np.any(selected_mask):
            append_summary(image[selected_mask], "Selected cells", "raw")
        analysis_mask = valid_mask

    if not output_directory:
        output_directory = os.path.dirname(fits_path)
    output_directory = os.path.abspath(output_directory)
    os.makedirs(output_directory, exist_ok=True)
    base_name = os.path.splitext(os.path.basename(fits_path))[0]
    if base_name.lower().endswith(".fits"):
        base_name = base_name[:-5]

    output_suffix = "_limb_corrected" if apply_limb_correction else ""
    chart_path = os.path.join(
        output_directory,
        f"{base_name}_brightness_distribution{output_suffix}.png",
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

    full_values = image[analysis_mask]
    if apply_limb_correction and corrected_image is not None and solar_mask is not None:
        selected_solar_mask = selected_mask & solar_mask
        panel_count = 2 if np.any(selected_solar_mask) else 1
        figure, axes = plt.subplots(1, panel_count, figsize=(7 * panel_count, 6))
        axes_list = np.atleast_1d(axes)
        corrected_full_values = corrected_image[solar_mask]
        minimum = min(
            float(np.min(full_values)),
            float(np.min(corrected_full_values)),
        )
        maximum = max(
            float(np.max(full_values)),
            float(np.max(corrected_full_values)),
        )
        if np.any(selected_solar_mask):
            raw_selected = image[selected_solar_mask]
            corrected_selected = corrected_image[selected_solar_mask]
            minimum = min(
                minimum,
                float(np.min(raw_selected)),
                float(np.min(corrected_selected)),
            )
            maximum = max(
                maximum,
                float(np.max(raw_selected)),
                float(np.max(corrected_selected)),
            )
        if maximum > minimum:
            bin_edges = np.linspace(minimum, maximum, 61)
        else:
            bin_edges = np.linspace(minimum - 0.5, maximum + 0.5, 61)

        axes_list[0].hist(
            full_values,
            bins=bin_edges,
            density=True,
            alpha=0.55,
            label=f"Raw solar disk (n={full_values.size:,})",
        )
        axes_list[0].hist(
            corrected_full_values,
            bins=bin_edges,
            density=True,
            alpha=0.55,
            label=f"Corrected solar disk (n={corrected_full_values.size:,})",
        )
        axes_list[0].set_title("Full solar disk")
        if np.any(selected_solar_mask):
            axes_list[1].hist(
                raw_selected,
                bins=bin_edges,
                density=True,
                alpha=0.55,
                label=f"Raw selected cells (n={raw_selected.size:,})",
            )
            axes_list[1].hist(
                corrected_selected,
                bins=bin_edges,
                density=True,
                alpha=0.55,
                label=f"Corrected selected cells (n={corrected_selected.size:,})",
            )
            axes_list[1].set_title("Selected cells")
        for axis in axes_list:
            axis.set_xlabel(f"FITS pixel brightness ({unit})")
            axis.set_ylabel("Probability density")
            axis.grid(axis="y", alpha=0.25)
            axis.legend()
        figure.suptitle(
            f"Limb-darkening Correction Comparison\n"
            f"{os.path.basename(fits_path)} | "
            f"{metadata['instrument']} | {metadata['observation_time']}"
        )
    else:
        bin_edges = np.histogram_bin_edges(full_values, bins=60)
        figure, axis = plt.subplots(figsize=(11, 6))
        axis.hist(
            full_values,
            bins=bin_edges,
            density=True,
            color="steelblue",
            alpha=0.55,
            label=f"Full image (n={full_values.size:,})",
        )
        if np.any(selected_mask):
            selected_values = image[selected_mask]
            axis.hist(
                selected_values,
                bins=bin_edges,
                density=True,
                color="darkorange",
                alpha=0.65,
                label=f"Selected cells (n={selected_values.size:,})",
            )
            axis.axvline(
                float(np.mean(selected_values)),
                color="darkorange",
                linestyle="--",
                linewidth=1.5,
                label=f"Selected mean = {np.mean(selected_values):.5g}",
            )
            axis.axvline(
                float(np.median(selected_values)),
                color="orangered",
                linestyle=":",
                linewidth=1.8,
                label=f"Selected median = {np.median(selected_values):.5g}",
            )
        axis.axvline(
            float(np.mean(full_values)),
            color="navy",
            linestyle="--",
            linewidth=1.3,
            label=f"Image mean = {np.mean(full_values):.5g}",
        )
        axis.set_xlabel(f"FITS pixel brightness ({unit})")
        axis.set_ylabel("Probability density")
        axis.set_title(
            f"FITS Brightness Distribution\n"
            f"{os.path.basename(fits_path)} | "
            f"{metadata['instrument']} | {metadata['observation_time']}"
        )
        axis.grid(axis="y", alpha=0.25)
        axis.legend()
    figure.tight_layout()
    figure.savefig(chart_path, dpi=180)

    if show:
        plt.show()
    plt.close(figure)

    print(f"FITS dimensions: {image_width}x{image_height}")
    print(f"FITS unit: {unit}")
    if disk_geometry is not None:
        print(
            "Limb correction geometry: "
            f"center=({disk_geometry[0]:.2f}, {disk_geometry[1]:.2f}), "
            f"radius={disk_geometry[2]:.2f}px, limit=0.9R"
        )
    for summary in summaries:
        print(
            f"{summary['area']} ({summary['processing']}): "
            f"n={summary['pixel_count']}, "
            f"mean={summary['mean']:.6g}, median={summary['median']:.6g}, "
            f"std={summary['std']:.6g}"
        )
    if selected_ranges:
        print(f"Selected cell coordinates: {image_ranges_json_path(fits_path)}")
    print(f"Brightness chart saved: {chart_path}")
    print(f"Brightness summary saved: {csv_path}")
    return chart_path, csv_path, summaries


def main() -> None:
    root = tk.Tk()
    root.withdraw()
    fits_path = filedialog.askopenfilename(
        parent=root,
        title="選擇 FITS 影像",
        filetypes=[
            ("FITS 影像", "*.fits *.fit *.fts *.fits.fz *.fits.gz"),
            ("所有檔案", "*.*"),
        ],
    )
    if not fits_path:
        root.destroy()
        return

    apply_correction = messagebox.askyesno(
        "鄰邊昏暗修正",
        "是否套用徑向亮度修正？\n\n"
        "以同心環帶中位數估計寧靜日面亮度，只校正日心半徑 0.9R 內；"
        "報表會同時保留原始與校正結果。預設建議不校正。",
        default=messagebox.NO,
        parent=root,
    )

    try:
        chart_path, csv_path, _ = analyze_brightness(
            fits_path,
            parent=root,
            apply_limb_correction=apply_correction,
        )
    except (OSError, ValueError, RuntimeError) as error:
        messagebox.showerror("FITS 亮度分析失敗", str(error), parent=root)
        root.destroy()
        return

    messagebox.showinfo(
        "分析完成",
        f"亮度分布圖：\n{chart_path}\n\n統計 CSV：\n{csv_path}",
        parent=root,
    )
    root.destroy()


if __name__ == "__main__":
    main()
