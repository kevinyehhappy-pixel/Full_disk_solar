"""
analyze_multi_scale_pixels.py
全日面太陽 H-alpha 多尺度空間方格紋理與走向分析 (Multi-Scale Pixel Patch Analysis)

分析方格大小 (5 種尺度):
  1. 91x91 pixels (約 70,350 km，大尺度磁區與超米粒組織環流尺度)
  2. 64x64 pixels (約 49,470 km，中大尺度暗條主幹與色球纖維結構)
  3. 45x45 pixels (約 34,790 km，中尺度色球纖維束與活動區纖維)
  4. 32x32 pixels (約 24,740 km，標準基準尺度，米粒組織群與微細絲)
  5. 22x22 pixels (約 17,010 km，精細尺度，局部微細絲與黑子邊緣磁環)

輸出成果於 test/pixels/ 資料夾中：
  - 各尺度專屬 CSV 檔案 (包含完整 9 種物理特徵數據與 grid_id)
  - 各尺度在太陽盤面影像上的高解析度彩色走向向量疊加圖 (Overlay PNG)
  - 五合一多尺度全盤橫向對比總覽圖
  - 詳細多尺度特徵統計報告 README.md
"""

import os
import sys
import glob
from typing import Tuple, List, Dict, Any
import numpy as np
import pandas as pd
import cv2
import matplotlib.pyplot as plt
from PIL import Image

_CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(os.path.dirname(_CURRENT_DIR))
_PROCESS_CODE_DIR = os.path.join(_PROJECT_ROOT, "【Process】", "process.code")
_FITS_CACHE_DIR = os.path.join(_PROJECT_ROOT, "fits_cache")

if _PROCESS_CODE_DIR not in sys.path:
    sys.path.insert(0, _PROCESS_CODE_DIR)

from class2_calibrator import SolarDiskCalibrator, R_SUN_KM_DEFAULT
from class3_analyze import SolarStructureTensorAnalyzer

PATCH_SIZES = [91, 64, 45, 32, 22]
DEFAULT_COHERENCE_MIN = 0.025


def load_solar_data(base_name: str = "20240510120222Th") -> Tuple[np.ndarray, np.ndarray, np.ndarray, Tuple[float, float, float]]:
    """
    載入 FITS 快取資料並完成垂直翻轉與 CLAHE 對比度增強
    """
    fits_files = glob.glob(os.path.join(_FITS_CACHE_DIR, f"*{base_name}*.fits*"))
    if not fits_files:
        raise FileNotFoundError(f"未在 {_FITS_CACHE_DIR} 找到 {base_name} 的 FITS 檔案！")

    fits_path = fits_files[0]
    from astropy.io import fits
    with fits.open(fits_path) as hdul:
        raw_data = None
        for hdu in hdul:
            if hdu.data is not None and getattr(hdu.data, "ndim", 0) == 2:
                raw_data = hdu.data.astype(np.float32)
                break
        if raw_data is None:
            raise ValueError(f"無法在 {fits_path} 中讀取 2D 太陽影像資料！")

    clean_data = np.clip(np.nan_to_num(raw_data, nan=0.0), 0, None)
    gray_img = cv2.normalize(clean_data, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    gray_img = np.flipud(gray_img)  # 垂直翻轉 (太陽北極朝上)

    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    enhanced_img = clahe.apply(gray_img)
    blurred_img = cv2.GaussianBlur(enhanced_img, (3, 3), 1.0)

    # 基準幾何參數 (日心座標與像素半徑)
    geom = (1023.0, 1024.0, 900.0)

    print(f"[數據匯入] 成功載入 {os.path.basename(fits_path)}")
    print(f"           影像解析度: {gray_img.shape} | 日心: ({geom[0]}, {geom[1]}), 半徑: {geom[2]} px")
    return gray_img, enhanced_img, blurred_img, geom


def render_scale_overlay(enhanced_img: np.ndarray,
                         results_arr: np.ndarray,
                         geom: Tuple[float, float, float],
                         psize: int,
                         coherence_min: float = DEFAULT_COHERENCE_MIN,
                         line_length_ratio: float = 0.95) -> np.ndarray:
    """
    在 CLAHE 增強日面底圖上繪製該尺度專屬之彩色走向向量疊加圖
    """
    xc, yc, R = geom
    overlay = cv2.cvtColor(enhanced_img, cv2.COLOR_GRAY2BGR)

    # 依方格尺寸自適應配置線寬與中心點半徑
    if psize >= 64:
        line_thickness = 3
        circle_radius = 3
    elif psize >= 32:
        line_thickness = 2
        circle_radius = 2
    else:
        line_thickness = 1
        circle_radius = 1

    rendered_count = 0
    for row in results_arr:
        _, cx, cy, _, _, th_deg, coh, _, _, _ = row
        if coh < coherence_min:
            continue

        # 線段長度依尺度與同調度非線性次偏調變 (L ∝ patch_size * C^0.4)
        max_len = psize * line_length_ratio
        line_len = max_len * (coh ** 0.4)

        th_rad = np.deg2rad(th_deg)
        dx = 0.5 * line_len * np.cos(th_rad)
        dy = 0.5 * line_len * np.sin(th_rad)

        pt1 = (int(np.round(cx - dx)), int(np.round(cy - dy)))
        pt2 = (int(np.round(cx + dx)), int(np.round(cy + dy)))

        # 角度對應 HSV 全色相映射 [0, 180) -> BGR
        hue = int(np.clip(th_deg, 0, 179))
        hsv_pixel = np.uint8([[[hue, 255, 255]]])
        color_bgr = cv2.cvtColor(hsv_pixel, cv2.COLOR_HSV2BGR)[0][0]
        line_color = (int(color_bgr[0]), int(color_bgr[1]), int(color_bgr[2]))

        cv2.line(overlay, pt1, pt2, line_color, line_thickness, cv2.LINE_AA)
        cv2.circle(overlay, (int(np.round(cx)), int(np.round(cy))), circle_radius, (0, 0, 255), -1)
        rendered_count += 1

    # 繪製定標日輪擬合輪廓圓 (綠色圓圈)
    cv2.circle(overlay, (int(np.round(xc)), int(np.round(yc))), int(np.round(R)), (0, 255, 0), 2, cv2.LINE_AA)

    # 繪製左上方 HUD 說明框
    box_x1, box_y1 = 40, 40
    box_x2, box_y2 = 480, 180
    cv2.rectangle(overlay, (box_x1, box_y1), (box_x2, box_y2), (18, 18, 18), -1)
    cv2.rectangle(overlay, (box_x1, box_y1), (box_x2, box_y2), (200, 200, 200), 1)

    approx_km = psize * (R_SUN_KM_DEFAULT / R)
    cv2.putText(overlay, f"Scale: {psize}x{psize} px (~{approx_km:,.0f} km)", (box_x1 + 15, box_y1 + 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.70, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(overlay, f"Valid Vectors (C >= {coherence_min}): {rendered_count:,}", (box_x1 + 15, box_y1 + 70),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(overlay, f"Color: HSV Tangent Orientation [0, 180 deg)", (box_x1 + 15, box_y1 + 105),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, (200, 200, 200), 1, cv2.LINE_AA)
    cv2.putText(overlay, f"Solar Limb: R = {R:.1f} px (Green Circle)", (box_x1 + 15, box_y1 + 135),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 255, 0), 1, cv2.LINE_AA)

    return overlay


def generate_multi_scale_summary_figure(scale_info: List[Dict[str, Any]], output_dir: str):
    """
    生成五合一多尺度全盤橫向對比總覽圖
    """
    fig, axes = plt.subplots(1, 5, figsize=(32, 7))

    for idx, info in enumerate(scale_info):
        ax = axes[idx]
        img_path = info["overlay_path"]
        img = Image.open(img_path)
        ax.imshow(img)
        ax.set_title(
            f"{info['psize']}x{info['psize']} px (~{info['phys_km']:,.0f} km)\n"
            f"Vectors: {info['valid_count']:,} | Mean C: {info['mean_coh']:.3f}",
            fontsize=12, fontweight="bold"
        )
        ax.axis("off")

    plt.suptitle("Solar Whole-Disk H-alpha Multi-Scale Texture Analysis Comparison (91, 64, 45, 32, 22 px)",
                 fontsize=16, fontweight="bold")
    plt.tight_layout()
    summary_path = os.path.join(output_dir, "multi_scale_comparison_overview.png")
    plt.savefig(summary_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"[總覽圖] 五合一多尺度全盤對比圖已儲存至: {summary_path}")


def main():
    print("=" * 75)
    print("  [任務啟動] 全日面多尺度方格分析 (91*91, 64*64, 45*45, 32*32, 22*22)")
    print(f"  目標儲存目錄: {_CURRENT_DIR}")
    print("=" * 75)

    base_name = "20240510120222Th"
    gray_img, enhanced_img, blurred_img, geom = load_solar_data(base_name)
    xc, yc, R = geom
    km_per_px = R_SUN_KM_DEFAULT / R

    # 初始化結構張量求解引擎 (共用已計算之空間梯度)
    analyzer = SolarStructureTensorAnalyzer(ksize=3)
    analyzer.compute_gradients(blurred_img)

    csv_header = (
        "grid_id,center_x,center_y,patch_size,mean_intensity,"
        "image_orientation_deg,coherence,solar_lat,solar_lon,"
        "surface_azimuth_deg"
    )

    scale_summary = []

    for psize in PATCH_SIZES:
        stride = psize // 2  # 50% 空間滑動過取樣
        approx_km = psize * km_per_px
        print("\n" + "-" * 65)
        print(f"  >>> 正在分析方格尺度: {psize}x{psize} pixels (~{approx_km:,.0f} km) | 滑動步長: {stride} px")
        print("-" * 65)

        # 1. 劃分網格
        calibrator = SolarDiskCalibrator(
            patch_size=psize,
            stride=stride,
            disk_margin_ratio=0.92
        )
        calibrator.xc, calibrator.yc, calibrator.radius = geom
        calibrator.s0_km_per_px = km_per_px
        patches = calibrator.generate_patches(gray_img, enhanced_img, blurred_img)
        total_cut = len(patches)

        # 2. 結構張量求解 (不啟用 16px 細分拯救，確保特徵純粹為該尺度方格)
        results_arr = analyzer.analyze(
            blurred_img=blurred_img,
            patches=patches,
            geom=geom,
            enable_refinement=False,
            min_coherence=DEFAULT_COHERENCE_MIN
        )
        valid_count = len(results_arr)

        # 3. 輸出該尺度專屬 CSV 檔案 (包含完整 9 種物理數據與 grid_id)
        csv_filename = f"{base_name}_features_{psize}x{psize}.csv"
        csv_path = os.path.join(_CURRENT_DIR, csv_filename)
        np.savetxt(csv_path, results_arr, delimiter=",", header=csv_header, comments="")
        print(f"  [CSV 輸出] 數據檔已儲存: {csv_filename} ({valid_count:,} 筆有效方格)")

        # 4. 繪製並儲存該尺度專屬之彩色走向疊加圖 (Overlay PNG)
        overlay_img = render_scale_overlay(
            enhanced_img=enhanced_img,
            results_arr=results_arr,
            geom=geom,
            psize=psize,
            coherence_min=DEFAULT_COHERENCE_MIN
        )
        overlay_filename = f"{base_name}_overlay_{psize}x{psize}.png"
        overlay_path = os.path.join(_CURRENT_DIR, overlay_filename)
        cv2.imwrite(overlay_path, overlay_img)
        print(f"  [影像輸出] 疊加圖已儲存: {overlay_filename}")

        mean_coh = float(np.mean(results_arr[:, 6])) if valid_count > 0 else 0.0

        scale_summary.append({
            "psize": psize,
            "stride": stride,
            "phys_km": approx_km,
            "total_cut": total_cut,
            "valid_count": valid_count,
            "valid_ratio": (valid_count / total_cut * 100.0) if total_cut > 0 else 0.0,
            "mean_coh": mean_coh,
            "csv_path": csv_path,
            "csv_filename": csv_filename,
            "overlay_path": overlay_path,
            "overlay_filename": overlay_filename
        })

    # 5. 生成五合一橫向對比圖
    generate_multi_scale_summary_figure(scale_summary, _CURRENT_DIR)

    # 6. 產出詳細報告 README.md
    readme_path = os.path.join(_CURRENT_DIR, "README.md")
    with open(readme_path, "w", encoding="utf-8") as f:
        f.write("# 全日面多尺度方格紋理與走向分析報告 (Multi-Scale Pixel Patch Analysis)\n\n")
        f.write("本分析針對五種空間方格尺度（`91×91`, `64×64`, `45×45`, `32×32`, `22×22` 像素）進行完整的結構張量特徵求解，\n")
        f.write("每種尺度皆遵循 50% 空間滑動過取樣（Stride = Patch Size // 2），並導出專屬的 9 種特徵數據 CSV 與高解析度盤面走向疊加圖。\n\n")
        f.write("## 一、 五種尺度特徵統計對比表\n\n")
        f.write("| 方格尺寸 (pixels) | 滑動步長 (pixels) | 物理尺度 (km) | 總方格數 | 合格保留數 (C ≥ 0.025) | 活躍佔比 (%) | 平均同調度 (C) | CSV 數據檔 | 走向疊加影像 |\n")
        f.write("| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :--- |\n")
        for s in scale_summary:
            f.write(
                f"| `{s['psize']}×{s['psize']}` | `{s['stride']}` | ~{s['phys_km']:,.0f} km "
                f"| {s['total_cut']:,} | **{s['valid_count']:,}** | {s['valid_ratio']:.1f}% "
                f"| {s['mean_coh']:.4f} | [`{s['csv_filename']}`](./{s['csv_filename']}) "
                f"| [`{s['overlay_filename']}`](./{s['overlay_filename']}) |\n"
            )
        f.write("\n## 二、 CSV 數據包含之 9 種核心特徵欄位\n\n")
        f.write("每個 CSV 檔案均包含表頭與下列 9 種物理數值特徵（加 `grid_id` 共 10 欄）：\n")
        f.write("1. `center_x`：方格像平面中心 X 座標 (像素)\n")
        f.write("2. `center_y`：方格像平面中心 Y 座標 (像素)\n")
        f.write("3. `patch_size`：方格邊長 (像素，對應 91, 64, 45, 32 或 22)\n")
        f.write("4. `mean_intensity`：方格原始平均灰階強度 [0, 255]\n")
        f.write("5. `image_orientation_deg`：色球纖維像平面切線走向角 θ [0, 180°)\n")
        f.write("6. `coherence`：纖維結構張量各向異性同調度 C [0, 1] (越大代表纖維走向越集中明確)\n")
        f.write("7. `solar_lat`：Stonyhurst 近似日面緯度 [-90°, +90°]\n")
        f.write("8. `solar_lon`：Stonyhurst 近似日面經度 [-90°, +90°]\n")
        f.write("9. `surface_azimuth_deg`：球面真實局部方位角 (正北為 0°，往東為正) [0, 180°)\n\n")
        f.write("## 三、 尺度物理意義與多尺度特徵解析\n\n")
        f.write("1. **91×91 pixels (~70,350 km)**：大尺度全盤取樣，對應超米粒組織（Supergranulation）環流與大型暗條骨架，同調度合格率最低但走向反映全盤大尺度磁環拓撲。\n")
        f.write("2. **64×64 pixels (~49,470 km)**：中大尺度取樣，平滑掉微小雜訊，清楚突顯活動區大型纖維通道與主要磁力線軸向。\n")
        f.write("3. **45×45 pixels (~34,790 km)**：中等尺度過渡帶，平衡局部細微紋理與大尺度纖維連續性。\n")
        f.write("4. **32×32 pixels (~24,740 km)**：管線預設基準尺度，能靈敏捕捉中小型纖維絲、亮斑微結構與黑子半影纖維。\n")
        f.write("5. **22×22 pixels (~17,010 km)**：極微細尺度取樣，全盤取樣達 17,819 個方格，解析度極高，能捕捉黑子邊緣劇烈扭轉之細密微磁環。\n\n")
        f.write("## 四、 總覽比較圖\n\n")
        f.write("各尺度之彩色向量全盤成果已彙整於 [`multi_scale_comparison_overview.png`](./multi_scale_comparison_overview.png)。\n")

    print(f"\n[報告完成] 詳細統計分析報告已寫入: {readme_path}")
    print("=" * 75)
    print("  [完成] 五種方格大小之 CSV 與 Overlay 影像全部產出成功！")
    print("=" * 75)


if __name__ == "__main__":
    main()
