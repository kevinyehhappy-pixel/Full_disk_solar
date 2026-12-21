"""
analysis5_3d_scatter.py
專項分析五：32x32 方格三維空間特徵散佈圖 (Coherence × Orientation × Intensity)
篩選 patch_size == 32 像素之方格，依日面緯度劃分為四個區間：
- 30N~66N (30° < φ <= 66°)
- 0~30N   (0° <= φ <= 30°)
- 0~30S   (-30° <= φ < 0°)
- 30S~66S (-66° <= φ < -30°)
分別賦予不同顏色，以 Plotly 繪製互動式 3D 散佈圖 (.html 存於 analyze.data/)，
並以 Matplotlib 繪製靜態 3D 散佈圖 (.png 存於 analyze.image/)。
"""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import matplotlib.pyplot as plt
import plotly.graph_objects as go

# 設定 Matplotlib 中文字型
plt.rcParams["font.sans-serif"] = ["Microsoft JhengHei", "SimHei", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

_CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
<<<<<<<< HEAD:src/stats/analysis5_3d_scatter.py
_PROJECT_ROOT = os.path.dirname(os.path.dirname(_CURRENT_DIR))
_DEFAULT_RESULT_DIR = os.path.join(_PROJECT_ROOT, "outputs", "analyze", "analyze.data")
_DEFAULT_IMAGE_DIR = os.path.join(_PROJECT_ROOT, "outputs", "analyze", "analyze.image")
========
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(_CURRENT_DIR)))
_DEFAULT_RESULT_DIR = os.path.join(_PROJECT_ROOT, "【Analyze】", "analyze.export", "analyze.data")
_DEFAULT_IMAGE_DIR = os.path.join(_PROJECT_ROOT, "【Analyze】", "analyze.export", "analyze.image")
>>>>>>>> origin/main:src/stats/pipeline/analysis5_3d_scatter.py

# 定義四個緯度分區與對應顏色
LATITUDE_BANDS: List[Tuple[str, float, float, bool, bool, str]] = [
    # (標籤, lat_min, lat_max, include_min, include_max, 顏色)
    ("30N~66N", 30.0, 66.0, False, True, "#E53E3E"),   # 紅色
    ("0~30N", 0.0, 30.0, True, True, "#DD6B20"),      # 橙色
    ("0~30S", -30.0, 0.0, True, False, "#3182CE"),    # 藍色
    ("30S~66S", -66.0, -30.0, True, False, "#805AD5"),# 紫色
]


class Latitude3DScatterAnalyzer:
    def __init__(
        self,
        csv_path: str,
        result_dir: Optional[str] = None,
        image_dir: Optional[str] = None,
        patch_size_filter: int = 32,
    ):
        """
        三維空間特徵散佈分析器 (X: Coherence, Y: Orientation, Z: Intensity)
        :param csv_path: 【Process】產出之 features.csv 路徑
        :param result_dir: Plotly HTML 輸出目錄 (預設 analyze.data)
        :param image_dir: Matplotlib PNG 輸出目錄 (預設 analyze.image)
        :param patch_size_filter: 篩選之方格尺寸 (預設 32)
        """
        self.csv_path = csv_path
        self.result_dir = result_dir if result_dir is not None else _DEFAULT_RESULT_DIR
        self.image_dir = image_dir if image_dir is not None else _DEFAULT_IMAGE_DIR
        self.patch_size_filter = patch_size_filter

        os.makedirs(self.result_dir, exist_ok=True)
        os.makedirs(self.image_dir, exist_ok=True)

        self.base_name = os.path.splitext(os.path.basename(csv_path))[0].replace("_features", "")
        self.data = np.loadtxt(self.csv_path, delimiter=",", skiprows=1)
        if self.data.ndim == 1:
            self.data = self.data.reshape(1, -1)

    def run_analysis(self) -> Dict[str, Any]:
        """篩選 32x32 方格並依四大緯度區間分組"""
        arr = self.data
        patch_sizes = arr[:, 3]
        mask_32 = np.isclose(patch_sizes, float(self.patch_size_filter))
        sub = arr[mask_32]

        grid_ids = sub[:, 0]
        intensities = sub[:, 4]
        img_orientations = sub[:, 5]
        coherences = sub[:, 6]
        lats = sub[:, 7]
        lons = sub[:, 8]
        # 優先使用球面真實方位角 (col 9)，若無則回退至像平面走向角 (col 5)
        orientations = sub[:, 9] if sub.shape[1] >= 10 else img_orientations

        valid = (
            np.isfinite(coherences)
            & np.isfinite(orientations)
            & np.isfinite(intensities)
            & np.isfinite(lats)
        )

        groups = []
        for label, lat_min, lat_max, inc_min, inc_max, color in LATITUDE_BANDS:
            cond_min = (lats >= lat_min) if inc_min else (lats > lat_min)
            cond_max = (lats <= lat_max) if inc_max else (lats < lat_max)
            band_mask = valid & cond_min & cond_max

            x_coh = coherences[band_mask]
            y_ori = orientations[band_mask]
            z_int = intensities[band_mask]

            groups.append({
                "label": label,
                "color": color,
                "count": int(np.sum(band_mask)),
                "grid_id": grid_ids[band_mask],
                "lat": lats[band_mask],
                "lon": lons[band_mask],
                "coherence": x_coh,
                "orientation": y_ori,
                "intensity": z_int,
                "mean_coherence": float(np.mean(x_coh)) if len(x_coh) else float("nan"),
                "mean_intensity": float(np.mean(z_int)) if len(z_int) else float("nan"),
            })

        return {
            "total_32px": int(np.sum(mask_32)),
            "valid_32px": int(np.sum(valid)),
            "groups": groups,
        }

    def export_plotly_html(self, res: Dict[str, Any]) -> str:
        """使用 Plotly 繪製互動式 3D 散佈圖並儲存為 HTML 至 analyze.data/"""
        fig = go.Figure()

        for g in res["groups"]:
            if g["count"] == 0:
                continue

            customdata = np.column_stack([g["grid_id"], g["lat"], g["lon"]])
            fig.add_trace(
                go.Scatter3d(
                    x=g["coherence"],
                    y=g["orientation"],
                    z=g["intensity"],
                    mode="markers",
                    name=f"{g['label']} (n={g['count']})",
                    marker=dict(
                        size=3.8,
                        color=g["color"],
                        opacity=0.72,
                        line=dict(width=0),
                    ),
                    customdata=customdata,
                    hovertemplate=(
                        f"<b>緯度區間: {g['label']}</b><br>"
                        "Grid ID: %{customdata[0]:.0f}<br>"
                        "緯度 (Lat): %{customdata[1]:.2f}°<br>"
                        "經度 (Lon): %{customdata[2]:.2f}°<br>"
                        "Coherence (X): %{x:.4f}<br>"
                        "Orientation (Y): %{y:.2f}°<br>"
                        "Intensity (Z): %{z:.2f}<extra></extra>"
                    ),
                )
            )

        fig.update_layout(
            title=dict(
                text=(
                    f"【專項分析五】32×32 方格三維空間分佈 ({self.base_name})<br>"
                    "<sup>X: Coherence | Y: Orientation (Surface Azimuth °) | Z: Mean Intensity</sup>"
                ),
                x=0.5,
                font=dict(size=16),
            ),
            scene=dict(
                xaxis_title="Coherence (相關性)",
                yaxis_title="Orientation (deg [0, 180))",
                zaxis_title="Mean Intensity (亮度)",
                xaxis=dict(backgroundcolor="#F7FAFC", gridcolor="#CBD5E0"),
                yaxis=dict(backgroundcolor="#F7FAFC", gridcolor="#CBD5E0", range=[0, 180]),
                zaxis=dict(backgroundcolor="#F7FAFC", gridcolor="#CBD5E0"),
            ),
            legend=dict(
                title="緯度分區 (點擊可切換顯示)",
                itemsizing="constant",
                bgcolor="rgba(255,255,255,0.85)",
                bordercolor="#CBD5E0",
                borderwidth=1,
            ),
            margin=dict(l=0, r=0, b=0, t=70),
        )

        html_path = os.path.join(self.result_dir, f"{self.base_name}_5_3d_scatter.html")
        fig.write_html(html_path, include_plotlyjs="cdn")
        print(f"[分析五 Plotly HTML] 已儲存至: {html_path}")
        return html_path

    def plot_matplotlib(self, res: Dict[str, Any], show_gui: bool = False) -> str:
        """使用 Matplotlib 繪製 3D 散佈圖並儲存為 PNG 至 analyze.image/"""
        fig = plt.figure(figsize=(12, 9), dpi=180)
        ax = fig.add_subplot(111, projection="3d")

        for g in res["groups"]:
            if g["count"] == 0:
                continue
            ax.scatter(
                g["coherence"],
                g["orientation"],
                g["intensity"],
                c=g["color"],
                label=f"{g['label']} (n={g['count']})",
                s=12,
                alpha=0.62,
                edgecolors="none",
            )

        ax.set_xlabel("Coherence (相關性)", fontsize=11, fontweight="bold", labelpad=10)
        ax.set_ylabel("Orientation (deg [0, 180))", fontsize=11, fontweight="bold", labelpad=10)
        ax.set_zlabel("Mean Intensity (亮度)", fontsize=11, fontweight="bold", labelpad=10)
        ax.set_ylim(0, 180)
        ax.view_init(elev=22, azim=-52)
        ax.grid(True, linestyle=":", alpha=0.5)

        ax.set_title(
            f"【專項分析五】32×32 方格三維空間特徵散佈圖 ({self.base_name})\n"
            f"(X: Coherence, Y: Orientation, Z: Intensity | 總計 {res['valid_32px']} 筆 32px 方格)",
            fontsize=12.5,
            fontweight="bold",
            pad=16,
        )
        ax.legend(loc="upper left", frameon=True, fontsize=9.5, markerscale=1.8)

        png_path = os.path.join(self.image_dir, f"{self.base_name}_5_3d_scatter.png")
        plt.tight_layout()
        plt.savefig(png_path, dpi=180, bbox_inches="tight")
        print(f"[分析五 Matplotlib PNG] 已儲存至: {png_path}")

        if show_gui:
            plt.show()
        plt.close(fig)

        return png_path
