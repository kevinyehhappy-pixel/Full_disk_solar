"""
analysis1_direction.py
專項分析一：分緯度帶球面方位角走向與風花圖分析 (Latitude Direction & Wind Rose Analysis)
平替原『緯度對方向分析』，採用日面真實局部球面方位角 (surface_azimuth_deg, 正北 0°、東向 90°)
在不同緯度帶 (-90° ~ +90°) 進行各向異性同調度加權與極座標風花圖 (Polar Wind Rose) 統計。
"""

from __future__ import annotations

import csv
import os
from typing import Any, Dict, List, Optional
import matplotlib.pyplot as plt
import numpy as np

# 設定中文字型
plt.rcParams["font.sans-serif"] = ["Microsoft JhengHei", "SimHei", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

_CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(os.path.dirname(_CURRENT_DIR))
_DEFAULT_RESULT_DIR = os.path.join(_PROJECT_ROOT, "outputs", "analyze", "analyze.data")
_DEFAULT_IMAGE_DIR = os.path.join(_PROJECT_ROOT, "outputs", "analyze", "analyze.image")
_DEFAULT_DIRECTION_DIR = os.path.join(_PROJECT_ROOT, "outputs", "analyze", "direction_analysis")


class LatitudeDirectionAnalyzer:
    def __init__(
        self,
        csv_path: str,
        result_dir: Optional[str] = None,
        image_dir: Optional[str] = None,
        coherence_min: float = 0.1,
        bin_width: float = 10.0,
        latitude_width: float = 10.0,
    ):
        """
        分緯度帶球面方位角走向分析器
        :param csv_path: 【Process】產出之 features.csv 路徑
        :param result_dir: 統計報表 CSV 與 TXT 輸出目錄 (預設 analyze.data)
        :param image_dir: 風花圖成果影像輸出目錄 (預設 analyze.image)
        :param coherence_min: 同調度門檻 (預設 0.10，過濾雜訊)
        :param bin_width: 方位角分箱寬度 (預設 10°，整除 180)
        :param latitude_width: 緯度區間寬度 (預設 10°，整除 180)
        """
        self.csv_path = csv_path
        self._mirror_to_default_direction_dir = (result_dir is None and image_dir is None)
        self.result_dir = result_dir if result_dir is not None else _DEFAULT_RESULT_DIR
        self.image_dir = image_dir if image_dir is not None else _DEFAULT_IMAGE_DIR
        self.coherence_min = coherence_min
        self.bin_width = bin_width
        self.latitude_width = latitude_width

        os.makedirs(self.result_dir, exist_ok=True)
        os.makedirs(self.image_dir, exist_ok=True)
        if self._mirror_to_default_direction_dir:
            os.makedirs(_DEFAULT_DIRECTION_DIR, exist_ok=True)

        self.base_name = os.path.splitext(os.path.basename(csv_path))[0].replace("_features", "")
        self.data = np.loadtxt(self.csv_path, delimiter=",", skiprows=1)
        if self.data.ndim == 1:
            self.data = self.data.reshape(1, -1)

    def run_analysis(self) -> Dict[str, Any]:
        """執行分緯度帶方位角分箱與同調度加權統計"""
        arr = self.data
        if arr.shape[1] >= 10:
            theta = arr[:, 9]  # surface_azimuth_deg
        else:
            theta = arr[:, 5]  # 回退至 orientation_deg

        coherence = arr[:, 6]
        latitude = arr[:, 7]

        angle_valid = np.isfinite(theta) & (theta >= 0.0) & (theta < 180.0)
        latitude_valid = np.isfinite(latitude) & (latitude >= -90.0) & (latitude <= 90.0)
        coherence_valid = (
            np.isfinite(coherence)
            & (coherence >= self.coherence_min)
            & (coherence <= 1.0)
        )

        edges = np.arange(0.0, 180.0 + self.bin_width, self.bin_width)
        centers = (edges[:-1] + edges[1:]) / 2.0
        latitude_edges = np.arange(-90.0, 90.0 + self.latitude_width, self.latitude_width)
        n_latitude_bins = len(latitude_edges) - 1

        rows = []
        band_details = []

        for i in range(n_latitude_bins):
            lat_min = latitude_edges[i]
            lat_max = latitude_edges[i + 1]

            if i == n_latitude_bins - 1:
                in_band = (latitude >= lat_min) & (latitude <= lat_max)
            else:
                in_band = (latitude >= lat_min) & (latitude < lat_max)

            selected = angle_valid & latitude_valid & in_band
            counts, _ = np.histogram(theta[selected], bins=edges)

            weighted_selected = selected & coherence_valid
            weighted_counts, _ = np.histogram(
                theta[weighted_selected],
                bins=edges,
                weights=coherence[weighted_selected],
            )

            # 計算各緯度帶主導方位角 (加權峰值)
            if np.sum(weighted_counts) > 0:
                dom_idx = int(np.argmax(weighted_counts))
                dominant_azimuth = float(centers[dom_idx])
            elif np.sum(counts) > 0:
                dom_idx = int(np.argmax(counts))
                dominant_azimuth = float(centers[dom_idx])
            else:
                dominant_azimuth = float("nan")

            band_info = {
                "lat_min": float(lat_min),
                "lat_max": float(lat_max),
                "lat_center": float((lat_min + lat_max) / 2.0),
                "total_count": int(np.sum(in_band)),
                "angle_valid_count": int(np.sum(selected)),
                "active_count": int(np.sum(weighted_selected)),
                "counts": counts,
                "weighted_counts": weighted_counts,
                "dominant_azimuth": dominant_azimuth,
            }
            band_details.append(band_info)

            for j, count in enumerate(counts):
                rows.append([
                    lat_min,
                    lat_max,
                    edges[j],
                    edges[j + 1],
                    int(count),
                    float(weighted_counts[j]),
                ])

        total_blocks = len(arr)
        angle_valid_blocks = int(np.count_nonzero(angle_valid))
        accepted = angle_valid & latitude_valid & coherence_valid
        accepted_blocks = int(np.count_nonzero(accepted))
        accepted_ratio = accepted_blocks / total_blocks if total_blocks else 0.0

        return {
            "total_blocks": total_blocks,
            "angle_valid_blocks": angle_valid_blocks,
            "accepted_blocks": accepted_blocks,
            "accepted_ratio": accepted_ratio,
            "latitude_bin_width": self.latitude_width,
            "bin_width": self.bin_width,
            "edges": edges,
            "centers": centers,
            "latitude_edges": latitude_edges,
            "band_details": band_details,
            "rows": rows,
        }

    def export_csv(self, res: Dict[str, Any]) -> str:
        """導出分緯度帶方位角頻次統計 CSV 與 TXT 摘要"""
        csv_path_1 = os.path.join(self.result_dir, f"{self.base_name}_1_direction_by_latitude.csv")
        csv_path_compat = os.path.join(self.result_dir, f"{self.base_name}_direction_by_latitude.csv")
        csv_path_dir = os.path.join(_DEFAULT_DIRECTION_DIR, f"{self.base_name}_direction_by_latitude.csv")
        summary_path = os.path.join(self.result_dir, f"{self.base_name}_direction_summary.txt")
        summary_path_dir = os.path.join(_DEFAULT_DIRECTION_DIR, f"{self.base_name}_direction_summary.txt")

        header = [
            "latitude_min_deg",
            "latitude_max_deg",
            "azimuth_bin_start_deg",
            "azimuth_bin_end_deg",
            "patch_count",
            "coherence_weighted_count",
        ]

        csv_targets = [csv_path_1, csv_path_compat]
        summary_targets = [summary_path]
        if getattr(self, "_mirror_to_default_direction_dir", False):
            os.makedirs(_DEFAULT_DIRECTION_DIR, exist_ok=True)
            csv_targets.append(csv_path_dir)
            summary_targets.append(summary_path_dir)

        for p in csv_targets:
            with open(p, "w", newline="", encoding="utf-8-sig") as f:
                writer = csv.writer(f)
                writer.writerow(header)
                writer.writerows(res["rows"])

        summary_text = (
            f"總方格數: {res['total_blocks']}\n"
            f"有效球面方位角數: {res['angle_valid_blocks']}\n"
            f"通過 coherence ({self.coherence_min}) 篩選數: {res['accepted_blocks']}\n"
            f"通過比例: {res['accepted_ratio']:.2%}\n"
            f"緯度區間寬度: {res['latitude_bin_width']:g}°\n"
            f"角度區間寬度: {res['bin_width']:g}°\n"
        )
        for sp in summary_targets:
            with open(sp, "w", encoding="utf-8") as f:
                f.write(summary_text)

        print(f"[分析一 CSV] 已儲存至: {csv_path_1}")
        return csv_path_1

    def plot_results(self, res: Dict[str, Any], show_gui: bool = False) -> str:
        """繪製分緯度帶雙向極座標風花圖 (Wind Rose)"""
        n_latitude_bins = len(res["latitude_edges"]) - 1
        ncols = 3
        nrows = int(np.ceil(n_latitude_bins / ncols))

        fig, axes = plt.subplots(
            nrows,
            ncols,
            figsize=(15, nrows * 3.2),
            constrained_layout=True,
            squeeze=False,
            subplot_kw={"projection": "polar"},
        )
        flat_axes = axes.ravel()
        compass_ticks = np.deg2rad(np.arange(0.0, 360.0, 45.0))
        compass_labels = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]

        centers = res["centers"]
        rose_centers = np.deg2rad(np.concatenate((centers, centers + 180.0)))

        for i, band in enumerate(res["band_details"]):
            ax = flat_axes[i]
            counts = band["counts"]
            rose_counts = np.concatenate((counts, counts))

            ax.bar(
                rose_centers,
                rose_counts,
                width=np.deg2rad(self.bin_width * 0.88),
                align="center",
                color="#2B6CB0",
                edgecolor="white",
                linewidth=0.4,
            )
            ax.set_theta_zero_location("N")
            ax.set_theta_direction(-1)
            ax.set_xticks(compass_ticks)
            ax.set_xticklabels(compass_labels, fontsize=8)
            ax.set_title(
                f"緯度 {band['lat_min']:g}° ~ {band['lat_max']:g}° (n={np.sum(counts)})",
                pad=10,
                fontsize=9.5,
                fontweight="bold",
            )
            ax.set_rlabel_position(22.5)
            ax.grid(alpha=0.45, linestyle=":")

        for ax in flat_axes[n_latitude_bins:]:
            ax.set_visible(False)

        fig.suptitle(
            f"【專項分析一】全日面分緯度帶球面方位角走向風花圖 ({self.base_name})\n"
            f"(軸向纖維角 [0°, 180°) 對稱鏡像展開為 [0°, 360°)，同調度門檻 C >= {self.coherence_min})",
            fontsize=13,
            fontweight="bold",
        )

        png_path_1 = os.path.join(self.image_dir, f"{self.base_name}_1_direction_by_latitude.png")
        png_path_compat = os.path.join(self.image_dir, f"{self.base_name}_direction_by_latitude.png")
        png_path_dir = os.path.join(_DEFAULT_DIRECTION_DIR, f"{self.base_name}_direction_by_latitude.png")

        png_targets = [png_path_1, png_path_compat]
        if getattr(self, "_mirror_to_default_direction_dir", False):
            os.makedirs(_DEFAULT_DIRECTION_DIR, exist_ok=True)
            png_targets.append(png_path_dir)

        for p in png_targets:
            fig.savefig(p, dpi=160)

        print(f"[分析一 風花圖] 已儲存至: {png_path_1}")

        if show_gui:
            plt.show()
        plt.close(fig)

        return png_path_1


def export_direction_histogram(
    results_arr: np.ndarray,
    output_dir: str | None = None,
    base_name: str = "solar",
    coherence_min: float = 0.1,
    bin_width: float = 10.0,
    latitude_width: float = 10.0,
) -> Dict[str, Any]:
    """向後相容函數：支援以數值矩陣形式直接調用風花圖輸出"""
    if output_dir is None:
        output_dir = _DEFAULT_DIRECTION_DIR
    os.makedirs(output_dir, exist_ok=True)

    # 構造臨時 CSV 形式或直接計算
    temp_analyzer = LatitudeDirectionAnalyzer.__new__(LatitudeDirectionAnalyzer)
    temp_analyzer.data = np.asarray(results_arr, dtype=float)
    temp_analyzer.base_name = base_name
    temp_analyzer.coherence_min = coherence_min
    temp_analyzer.bin_width = bin_width
    temp_analyzer.latitude_width = latitude_width
    temp_analyzer.result_dir = output_dir
    temp_analyzer.image_dir = output_dir
    temp_analyzer._mirror_to_default_direction_dir = False

    res = temp_analyzer.run_analysis()
    csv_p = temp_analyzer.export_csv(res)
    png_p = temp_analyzer.plot_results(res, show_gui=False)

    return {
        "png_path": png_p,
        "csv_path": csv_p,
        "summary_path": os.path.join(output_dir, f"{base_name}_direction_summary.txt"),
        "total_blocks": res["total_blocks"],
        "angle_valid_blocks": res["angle_valid_blocks"],
        "accepted_blocks": res["accepted_blocks"],
        "accepted_ratio": res["accepted_ratio"],
        "latitude_bin_width": latitude_width,
    }
