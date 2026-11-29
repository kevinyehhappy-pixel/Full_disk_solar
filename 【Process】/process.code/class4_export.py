"""
class4_export.py
模組四：多尺度數據輸出與三軌走向疊加渲染 (SolarResultExporter)
功能：
<<<<<<< HEAD
1. 將結構張量特徵矩陣導出為 .npy 與 .csv 至 【Process】/process.export/process.data/ 目錄。
2. 繪製三張全席走向向量疊加圖至 【Process】/process.export/process.image/：
   - 僅有 32*32 pixels 主特徵走向圖 (*_overlay_32px.png)
   - 僅有 16*16 pixels 自適應細分走向圖 (*_overlay_16px.png)
   - 包含兩者的多尺度完整走向圖 (*_overlay_combined.png 及相容之 *_overlay.png)
3. 儲存無方向標記的 CLAHE 日面底圖 (*_background.png)。
4. 產生四面板科研對照圖 (*_comparison.png)，並於每次運行完畢後支援 matplotlib 直觀可視化檢驗。
=======
1. 將結構張量特徵矩陣導出為 .npy 與 .csv 至 【Process】/process.export/process.data/ 目錄：
   - 45*45 方格特徵檔 (*_features_45px.csv)
   - 32*32 方格特徵檔 (*_features_32px.csv)
2. 繪製走向向量疊加圖至 【Process】/process.export/process.image/：
   - 僅有 32*32 pixels 走向圖 (*_overlay_32px.png)
   - 僅有 45*45 pixels 走向圖 (*_overlay_45px.png)
3. 產生三圖比較科研對照圖 (*_comparison.png)：
   - (A) 沒有數值的單純太陽平面圖 (Plain Solar Disk)
   - (B) 32*32 pixels 走向圖
   - (C) 45*45 pixels 走向圖
>>>>>>> 531c4a0ef49a08eaf3a1ab4c92f9e5374978bff7
"""

import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
<<<<<<< HEAD
from typing import Tuple, Optional, Dict, Any
=======
from typing import Tuple, Optional, Dict, Any, Union
>>>>>>> 531c4a0ef49a08eaf3a1ab4c92f9e5374978bff7

_CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(os.path.dirname(_CURRENT_DIR))
_DEFAULT_EXPORT_DIR = os.path.join(_PROJECT_ROOT, "【Process】", "process.export")


class SolarResultExporter:
    def __init__(self, export_dir: Optional[str] = None, 
                 coherence_min_display: float = 0.025,
                 line_length_ratio: float = 0.95):
        """
        全日面分析成果導出與渲染器
        :param export_dir: 基礎導出目錄 (預設 【Process】/process.export)
        :param coherence_min_display: 向量可視化之最低同調度門檻 (過濾無方向噪點)
        :param line_length_ratio: 繪圖最大線長相對於方格邊長之比例
        """
        if export_dir is None:
            export_dir = _DEFAULT_EXPORT_DIR

        self.export_dir = os.path.abspath(export_dir)
        self.data_export_dir = os.path.join(self.export_dir, "process.data")
        self.image_export_dir = os.path.join(self.export_dir, "process.image")
        self.coherence_min_display = coherence_min_display
        self.line_length_ratio = line_length_ratio

        # 確保目標資料夾存在
        os.makedirs(self.data_export_dir, exist_ok=True)
        os.makedirs(self.image_export_dir, exist_ok=True)

<<<<<<< HEAD
    def export_data(self, results_arr: np.ndarray, base_name: str) -> Tuple[str, str]:
        """
        導出 (N, 10) 特徵矩陣至 process.export/process.data/ 目錄下的 .npy 與 .csv 檔案
        """
        npy_path = os.path.join(self.data_export_dir, f"{base_name}_features.npy")
        csv_path = os.path.join(self.data_export_dir, f"{base_name}_features.csv")

        # 1. 儲存 NumPy 二進位陣列
        np.save(npy_path, results_arr)

        # 2. 儲存 CSV 文件 (含欄位表頭)
=======
    def export_data(self, results_input: Union[np.ndarray, Dict[Any, np.ndarray]], 
                    base_name: str) -> Dict[str, str]:
        """
        僅導出 45px 與 32px 之特徵矩陣至 process.export/process.data/ 目錄下的 .npy 與 .csv 檔案
        """
>>>>>>> 531c4a0ef49a08eaf3a1ab4c92f9e5374978bff7
        header = (
            "grid_id,center_x,center_y,patch_size,mean_intensity,"
            "image_orientation_deg,coherence,solar_lat,solar_lon,"
            "surface_azimuth_deg"
        )
<<<<<<< HEAD
        np.savetxt(csv_path, results_arr, delimiter=",", header=header, comments="")

        print(f"[Class 4 導出] 結構化特徵數據已成功儲存:")
        print(f"               .npy 檔案: {npy_path}")
        print(f"               .csv 檔案: {csv_path}")
        return npy_path, csv_path

    def _draw_overlay(self, enhanced_img: np.ndarray, subset_arr: np.ndarray,
                      geom: Tuple[float, float, float]) -> Tuple[np.ndarray, int]:
        """
        通用底圖向量繪製輔助函式
        """
        xc, yc, R = geom
        overlay = cv2.cvtColor(enhanced_img, cv2.COLOR_GRAY2BGR)
        rendered_count = 0

=======
        paths = {}

        if isinstance(results_input, dict):
            arr_45 = results_input.get(45, np.empty((0, 10)))
            arr_32 = results_input.get(32, np.empty((0, 10)))
        else:
            arr_comb = results_input
            psize_col = arr_comb[:, 3] if len(arr_comb) > 0 else np.array([])
            arr_45 = arr_comb[np.isclose(psize_col, 45.0)] if len(arr_comb) > 0 else np.empty((0, 10))
            arr_32 = arr_comb[np.isclose(psize_col, 32.0)] if len(arr_comb) > 0 else np.empty((0, 10))

        # 1. 輸出 45x45 CSV 與 NPY
        csv_45 = os.path.join(self.data_export_dir, f"{base_name}_features_45px.csv")
        npy_45 = os.path.join(self.data_export_dir, f"{base_name}_features_45px.npy")
        np.savetxt(csv_45, arr_45, delimiter=",", header=header, comments="")
        np.save(npy_45, arr_45)
        paths["csv_45"] = csv_45
        paths["npy_45"] = npy_45

        # 2. 輸出 32x32 CSV 與 NPY
        csv_32 = os.path.join(self.data_export_dir, f"{base_name}_features_32px.csv")
        npy_32 = os.path.join(self.data_export_dir, f"{base_name}_features_32px.npy")
        np.savetxt(csv_32, arr_32, delimiter=",", header=header, comments="")
        np.save(npy_32, arr_32)
        paths["csv_32"] = csv_32
        paths["npy_32"] = npy_32

        print(f"[Class 4 導出] 結構化特徵數據已成功儲存至 {self.data_export_dir}:")
        print(f"               • 45x45 CSV (長度 45, 9種數據): {csv_45} ({len(arr_45)} 筆)")
        print(f"               • 32x32 CSV (長度 32, 9種數據): {csv_32} ({len(arr_32)} 筆)")
        return paths

    def _draw_info_box(self, overlay: np.ndarray, patch_size: int,
                       rendered_count: int, R: float,
                       b0_deg: Optional[float] = None) -> np.ndarray:
        """
        在太陽盤面疊加圖左上角繪製分析基本資訊框 (對齊 test 資料夾視覺規範)
        """
        phys_km = int(round(patch_size * (695700.0 / R))) if R > 0 else 0
        lines = [
            (f"Scale: {patch_size}x{patch_size} px (~{phys_km:,} km)", 0.90, 2, (255, 255, 255)),
            (f"Valid Vectors (C >= {self.coherence_min_display:.3f}): {rendered_count:,}", 0.72, 2, (0, 255, 255)),
            ("Color: HSV Tangent Orientation [0, 180 deg)", 0.68, 1, (210, 210, 210)),
            (f"Solar Limb: R = {R:.1f} px (Green Circle)", 0.68, 1, (0, 255, 0)),
        ]
        if b0_deg is not None:
            lines.append((f"Disk Center B0: {b0_deg:+.2f} deg", 0.68, 1, (255, 220, 100)))

        font = cv2.FONT_HERSHEY_SIMPLEX
        pad_x, pad_y, line_gap = 18, 18, 14

        max_w = 0
        total_h = 0
        metrics = []
        for text, scale, thick, color in lines:
            (tw, th), baseline = cv2.getTextSize(text, font, scale, thick)
            max_w = max(max_w, tw)
            metrics.append((text, scale, thick, color, th, baseline))
            total_h += th + line_gap

        total_h -= line_gap
        x1, y1 = 24, 24
        x2 = min(overlay.shape[1] - 1, x1 + max_w + 2 * pad_x)
        y2 = min(overlay.shape[0] - 1, y1 + total_h + 2 * pad_y)

        # 半透明深色底框與淺灰邊框
        roi = overlay[y1:y2, x1:x2]
        bg = np.full_like(roi, (18, 18, 18))
        overlay[y1:y2, x1:x2] = cv2.addWeighted(bg, 0.82, roi, 0.18, 0)
        cv2.rectangle(overlay, (x1, y1), (x2, y2), (180, 180, 180), 2)

        curr_y = y1 + pad_y
        for text, scale, thick, color, th, _ in metrics:
            curr_y += th
            cv2.putText(overlay, text, (x1 + pad_x, curr_y), font, scale, color, thick, cv2.LINE_AA)
            curr_y += line_gap

        return overlay

    def _draw_overlay(self, enhanced_img: np.ndarray, subset_arr: np.ndarray,
                      geom: Tuple[float, ...], patch_size: Optional[int] = None) -> Tuple[np.ndarray, int]:
        """
        通用底圖向量繪製輔助函式
        """
        xc, yc, R = geom[:3]
        b0_deg = float(geom[3]) if len(geom) >= 4 else None
        overlay = cv2.cvtColor(enhanced_img, cv2.COLOR_GRAY2BGR)
        rendered_count = 0

        if patch_size is None:
            patch_size = int(round(subset_arr[0, 3])) if len(subset_arr) > 0 else 32

        if len(subset_arr) == 0:
            cv2.circle(overlay, (int(np.round(xc)), int(np.round(yc))), int(np.round(R)), (0, 255, 0), 2)
            overlay = self._draw_info_box(overlay, patch_size, 0, R, b0_deg=b0_deg)
            return overlay, 0

>>>>>>> 531c4a0ef49a08eaf3a1ab4c92f9e5374978bff7
        for row in subset_arr:
            _, cx, cy, psize, _, th_deg, coh, _, _, _ = row
            
            # 過濾低於門檻之無方向噪點
            if coh < self.coherence_min_display:
                continue

            # 線段長度依尺度與同調度非線性次偏調變 (L ∝ patch_size * C^0.4)
            max_len = psize * self.line_length_ratio
            line_len = max_len * (coh ** 0.4)

            th_rad = np.deg2rad(th_deg)
<<<<<<< HEAD
            dx = 0.5 * line_len * np.cos(th_rad)
            dy = 0.5 * line_len * np.sin(th_rad)
=======
            # 以正北方 (上) 為 0°，順時針向東 (右) 為 90°: dx = sin(θ), dy = -cos(θ)
            dx = 0.5 * line_len * np.sin(th_rad)
            dy = -0.5 * line_len * np.cos(th_rad)
>>>>>>> 531c4a0ef49a08eaf3a1ab4c92f9e5374978bff7

            pt1 = (int(np.round(cx - dx)), int(np.round(cy - dy)))
            pt2 = (int(np.round(cx + dx)), int(np.round(cy + dy)))

            # 角度對應 HSV 全色相映射 [0, 180) -> BGR
            hue = int(np.clip(th_deg, 0, 179))
            hsv_pixel = np.uint8([[[hue, 255, 255]]])
            color_bgr = cv2.cvtColor(hsv_pixel, cv2.COLOR_HSV2BGR)[0][0]
            line_color = (int(color_bgr[0]), int(color_bgr[1]), int(color_bgr[2]))

<<<<<<< HEAD
            # 依方格尺寸自適應調整線條寬度 (32px 線寬 2, 16px 線寬 1)
            line_thickness = 2 if psize >= 24 else 1
            cv2.line(overlay, pt1, pt2, line_color, line_thickness, cv2.LINE_AA)
            cv2.circle(overlay, (int(np.round(cx)), int(np.round(cy))), 1 if psize < 24 else 2, (0, 0, 255), -1)
=======
            # 依方格尺寸自適應調整線條寬度 (45px/32px 線寬 2)
            line_thickness = 2
            cv2.line(overlay, pt1, pt2, line_color, line_thickness, cv2.LINE_AA)
            cv2.circle(overlay, (int(np.round(cx)), int(np.round(cy))), 2, (0, 0, 255), -1)
>>>>>>> 531c4a0ef49a08eaf3a1ab4c92f9e5374978bff7
            rendered_count += 1

        # 繪製定標日輪擬合輪廓圓 (綠色圓圈)
        cv2.circle(overlay, (int(np.round(xc)), int(np.round(yc))), int(np.round(R)), (0, 255, 0), 2)
<<<<<<< HEAD
=======
        # 繪製左上角分析基本資訊框
        overlay = self._draw_info_box(overlay, patch_size, rendered_count, R, b0_deg=b0_deg)
>>>>>>> 531c4a0ef49a08eaf3a1ab4c92f9e5374978bff7
        return overlay, rendered_count

    @staticmethod
    def _imwrite_unicode(path: str, img: np.ndarray) -> bool:
        """支援 Windows 繁體中文與全形路徑 (如 【Process】) 之安全影像寫入"""
        ext = os.path.splitext(path)[1]
        is_success, buf = cv2.imencode(ext, img)
        if is_success:
            with open(path, "wb") as f:
                buf.tofile(f)
            return True
        return False

<<<<<<< HEAD
    def render_overlays(self, enhanced_img: np.ndarray, results_arr: np.ndarray, 
                        geom: Tuple[float, float, float], base_name: str) -> Dict[str, Any]:
        """
        儲存未標記底圖並執行三軌走向疊加渲染：
        1. 僅有 32x32 pixels 走向圖 (*_overlay_32px.png)
        2. 僅有 16x16 pixels 走向圖 (*_overlay_16px.png)
        3. 包含兩者的多尺度走向圖 (*_overlay_combined.png & *_overlay.png)
        :return: 包含影像矩陣、存檔路徑與各尺度統計之字典
        """
        psize_col = results_arr[:, 3]
        mask_32 = np.isclose(psize_col, 32.0)
        mask_16 = np.isclose(psize_col, 16.0)

        subset_32 = results_arr[mask_32]
        subset_16 = results_arr[mask_16]

        background_path = os.path.join(
            self.image_export_dir, f"{base_name}_background.png"
        )
        if not self._imwrite_unicode(background_path, enhanced_img):
            raise OSError(f"無法儲存未標記底圖: {background_path}")

        # 1. 繪製僅有 32x32 方格之疊加圖
        overlay_32, count_32 = self._draw_overlay(enhanced_img, subset_32, geom)
        path_32 = os.path.join(self.image_export_dir, f"{base_name}_overlay_32px.png")
        self._imwrite_unicode(path_32, overlay_32)

        # 2. 繪製僅有 16x16 方格之疊加圖
        overlay_16, count_16 = self._draw_overlay(enhanced_img, subset_16, geom)
        path_16 = os.path.join(self.image_export_dir, f"{base_name}_overlay_16px.png")
        self._imwrite_unicode(path_16, overlay_16)

        # 3. 繪製包含兩者之完整多尺度疊加圖
        overlay_comb, count_comb = self._draw_overlay(enhanced_img, results_arr, geom)
        path_comb = os.path.join(self.image_export_dir, f"{base_name}_overlay_combined.png")
        path_default = os.path.join(self.image_export_dir, f"{base_name}_overlay.png")
        self._imwrite_unicode(path_comb, overlay_comb)
        self._imwrite_unicode(path_default, overlay_comb)

        print(f"[Class 4 渲染] 三軌走向疊加影像已全數輸出至: {self.image_export_dir}")
        print(f"               未標記日面底圖: {background_path}")
        print(f"               1. 僅 32x32px 疊加圖 ({count_32} 條向量): {path_32}")
        print(f"               2. 僅 16x16px 疊加圖 ({count_16} 條向量): {path_16}")
        print(f"               3. 兩者合併多尺度疊加圖 ({count_comb} 條向量): {path_comb}")

        return {
            "overlay_32": overlay_32,
            "overlay_16": overlay_16,
            "overlay_combined": overlay_comb,
            "count_32": count_32,
            "count_16": count_16,
            "count_combined": count_comb,
            "path_32": path_32,
            "path_16": path_16,
            "path_combined": path_comb,
            "path_default": path_default,
            "background_path": background_path
=======
    def render_overlays(self, enhanced_img: np.ndarray, 
                        results_input: Union[np.ndarray, Dict[Any, np.ndarray]], 
                        geom: Tuple[float, float, float], 
                        base_name: str) -> Dict[str, Any]:
        """
        走向疊加渲染 (僅 32x32 與 45x45 兩種獨立疊加圖)：
        1. 僅有 32x32 pixels 走向圖 (*_overlay_32px.png)
        2. 僅有 45x45 pixels 走向圖 (*_overlay_45px.png)
        :return: 包含影像矩陣、存檔路徑與各尺度統計之字典
        """
        if isinstance(results_input, dict):
            subset_45 = results_input.get(45, np.empty((0, 10)))
            subset_32 = results_input.get(32, np.empty((0, 10)))
        else:
            results_arr = results_input
            psize_col = results_arr[:, 3] if len(results_arr) > 0 else np.array([])
            subset_45 = results_arr[np.isclose(psize_col, 45.0)] if len(results_arr) > 0 else np.empty((0, 10))
            subset_32 = results_arr[np.isclose(psize_col, 32.0)] if len(results_arr) > 0 else np.empty((0, 10))

        # 1. 繪製僅有 32x32 方格之疊加圖
        overlay_32, count_32 = self._draw_overlay(enhanced_img, subset_32, geom, patch_size=32)
        path_32 = os.path.join(self.image_export_dir, f"{base_name}_overlay_32px.png")
        self._imwrite_unicode(path_32, overlay_32)

        # 2. 繪製僅有 45x45 方格之疊加圖
        overlay_45, count_45 = self._draw_overlay(enhanced_img, subset_45, geom, patch_size=45)
        path_45 = os.path.join(self.image_export_dir, f"{base_name}_overlay_45px.png")
        self._imwrite_unicode(path_45, overlay_45)

        print(f"[Class 4 渲染] 走向疊加影像已全數輸出至: {self.image_export_dir}")
        print(f"               1. 僅 32x32px 疊加圖 ({count_32} 條向量): {path_32}")
        print(f"               2. 僅 45x45px 疊加圖 ({count_45} 條向量): {path_45}")

        return {
            "overlay_32": overlay_32,
            "overlay_45": overlay_45,
            "count_32": count_32,
            "count_45": count_45,
            "path_32": path_32,
            "path_45": path_45
>>>>>>> 531c4a0ef49a08eaf3a1ab4c92f9e5374978bff7
        }

    def display_results(self, render_dict: Dict[str, Any], enhanced_img: np.ndarray, 
                        base_name: str, show_gui: bool = True) -> str:
        """
<<<<<<< HEAD
        四面板科研檢驗對照圖 (CLAHE 增強盤面、僅 32px 走向、僅 16px 走向、兩者合併走向)
        """
        overlay_32_rgb = cv2.cvtColor(render_dict["overlay_32"], cv2.COLOR_BGR2RGB)
        overlay_16_rgb = cv2.cvtColor(render_dict["overlay_16"], cv2.COLOR_BGR2RGB)
        overlay_comb_rgb = cv2.cvtColor(render_dict["overlay_combined"], cv2.COLOR_BGR2RGB)

        fig, axes = plt.subplots(2, 2, figsize=(14, 14))

        # (0, 0) CLAHE 預處理對比增強底圖
        axes[0, 0].imshow(enhanced_img, cmap="gray")
        axes[0, 0].set_title(f"(A) CLAHE Enhanced Solar Disk\n({base_name})", fontsize=12, fontweight="bold")
        axes[0, 0].axis("off")

        # (0, 1) 僅有 32x32 pixels 走向圖
        axes[0, 1].imshow(overlay_32_rgb)
        axes[0, 1].set_title(f"(B) 32x32px Coarse Vectors Only\n(Active Vectors: {render_dict['count_32']})", 
                             fontsize=12, fontweight="bold", color="#2B6CB0")
        axes[0, 1].axis("off")

        # (1, 0) 僅有 16x16 pixels 走向圖
        axes[1, 0].imshow(overlay_16_rgb)
        axes[1, 0].set_title(f"(C) 16x16px Rescued Vectors Only\n(Rescued Vectors: {render_dict['count_16']})", 
                             fontsize=12, fontweight="bold", color="#C53030")
        axes[1, 0].axis("off")

        # (1, 1) 包含兩者的多尺度全席圖
        axes[1, 1].imshow(overlay_comb_rgb)
        axes[1, 1].set_title(f"(D) Combined Multi-Scale Overlay\n(Total Active Vectors: {render_dict['count_combined']})", 
                             fontsize=12, fontweight="bold", color="#2F855A")
        axes[1, 1].axis("off")

        plt.suptitle(f"Solar Whole-Disk H-alpha Multi-Scale Texture Pipeline Result ({base_name})", 
                     fontsize=15, fontweight="bold")
        plt.tight_layout()

        # 儲存四面板比較圖
        compare_path = os.path.join(self.image_export_dir, f"{base_name}_comparison.png")
        plt.savefig(compare_path, dpi=200, bbox_inches="tight")
        print(f"[Class 4 檢驗] 四面板對比檢驗圖已保存至: {compare_path}")
=======
        三圖比較科研對照圖 (1 列 3 欄並列：沒有數值的單純太陽平面圖、32x32 走向圖、45x45 走向圖)
        """
        overlay_32_rgb = cv2.cvtColor(render_dict["overlay_32"], cv2.COLOR_BGR2RGB)
        overlay_45_rgb = cv2.cvtColor(render_dict["overlay_45"], cv2.COLOR_BGR2RGB)

        fig, axes = plt.subplots(1, 3, figsize=(21, 7.5))

        # (1) 沒有數值的單純太陽平面圖 (Clean Solar Disk)
        axes[0].imshow(enhanced_img, cmap="gray")
        axes[0].set_title(f"(A) Plain Solar Disk\n(No Overlay / Background Only)", 
                          fontsize=13, fontweight="bold", color="#2D3748")
        axes[0].axis("off")

        # (2) 僅有 32x32 pixels 走向圖
        axes[1].imshow(overlay_32_rgb)
        axes[1].set_title(f"(B) 32x32px Texture Vectors\n(Active Vectors: {render_dict['count_32']})", 
                          fontsize=13, fontweight="bold", color="#2B6CB0")
        axes[1].axis("off")

        # (3) 僅有 45x45 pixels 走向圖
        axes[2].imshow(overlay_45_rgb)
        axes[2].set_title(f"(C) 45x45px Texture Vectors\n(Active Vectors: {render_dict['count_45']})", 
                          fontsize=13, fontweight="bold", color="#C53030")
        axes[2].axis("off")

        plt.suptitle(f"Solar Whole-Disk H-alpha Comparison: Plain Disk vs 32px vs 45px Vectors\n({base_name})", 
                     fontsize=16, fontweight="bold", y=0.98)
        plt.tight_layout()

        # 儲存三圖比較圖
        compare_path = os.path.join(self.image_export_dir, f"{base_name}_comparison.png")
        plt.savefig(compare_path, dpi=200, bbox_inches="tight")
        print(f"[Class 4 檢驗] 三圖比較對照圖已保存至: {compare_path}")
>>>>>>> 531c4a0ef49a08eaf3a1ab4c92f9e5374978bff7

        if show_gui:
            print("[Class 4 顯示] 呼叫 plt.show() 彈出視窗呈現分析結果...")
            plt.show()
        else:
            plt.close(fig)

        return compare_path

<<<<<<< HEAD
    def process(self, enhanced_img: np.ndarray, results_arr: np.ndarray, 
=======
    def process(self, enhanced_img: np.ndarray, 
                results_input: Union[np.ndarray, Dict[Any, np.ndarray]], 
>>>>>>> 531c4a0ef49a08eaf3a1ab4c92f9e5374978bff7
                geom: Tuple[float, float, float], base_name: str = "solar_halpha", 
                show_gui: bool = True) -> Dict[str, Any]:
        """
        模組四執行入口
        """
<<<<<<< HEAD
        npy_path, csv_path = self.export_data(results_arr, base_name)
        render_dict = self.render_overlays(enhanced_img, results_arr, geom, base_name)
        compare_path = self.display_results(render_dict, enhanced_img, base_name, show_gui=show_gui)

        return {
            "npy_path": npy_path,
            "csv_path": csv_path,
            "overlay_path": render_dict["path_combined"],
            "overlay_32px_path": render_dict["path_32"],
            "overlay_16px_path": render_dict["path_16"],
            "overlay_combined_path": render_dict["path_combined"],
            "comparison_path": compare_path,
            "background_path": render_dict["background_path"],
            "count_32": render_dict["count_32"],
            "count_16": render_dict["count_16"],
            "count_combined": render_dict["count_combined"]
=======
        data_paths = self.export_data(results_input, base_name)
        render_dict = self.render_overlays(enhanced_img, results_input, geom, base_name)
        compare_path = self.display_results(render_dict, enhanced_img, base_name, show_gui=show_gui)

        return {
            "csv_45px_path": data_paths["csv_45"],
            "csv_32px_path": data_paths["csv_32"],
            "npy_45px_path": data_paths["npy_45"],
            "npy_32px_path": data_paths["npy_32"],
            "overlay_32px_path": render_dict["path_32"],
            "overlay_45px_path": render_dict["path_45"],
            "comparison_path": compare_path,
            "count_32": render_dict["count_32"],
            "count_45": render_dict["count_45"]
>>>>>>> 531c4a0ef49a08eaf3a1ab4c92f9e5374978bff7
        }
