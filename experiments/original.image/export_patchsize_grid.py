"""
export_patchsize_grid.py
在經過 Class 2 CLAHE + 高斯平滑修正後的四張太陽影像上，
以較淺的半透明格線繪製 45x45 px 的有效分析方格網格（0.92R 範圍內，stride=45 不重疊顯示），
輸出至 test/original.image/patchsize/ 資料夾。
"""

import os
import sys
import cv2
import numpy as np

_CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(os.path.dirname(_CURRENT_DIR))
_PROCESSING_DIR = os.path.join(_PROJECT_ROOT, "src", "processing")
_ARCHIVE_DIR = os.path.join(_PROJECT_ROOT, "archive")
for _p in (_PROCESSING_DIR, _ARCHIVE_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from class1_ingestor import SolarSunPyIngestor
from class2_calibrator import SolarDiskCalibrator

TIME_WINDOWS = [
    ("2024-05-10 12:00:00", "2024-05-10 12:15:00"),
    ("2024-10-03 12:00:00", "2024-10-03 12:15:00"),
    ("2025-05-14 12:00:00", "2025-05-14 12:15:00"),
    ("2025-11-04 12:00:00", "2025-11-04 12:15:00"),
]

PATCH_SIZE = 45


def draw_patch_grid(blurred_img: np.ndarray, patches: list,
                    xc: float, yc: float, R: float,
                    patch_size: int = 45,
                    grid_alpha: float = 0.75) -> np.ndarray:
    """以較深的框線將每個方格繪製在太陽影像上"""
    base_bgr = cv2.cvtColor(blurred_img, cv2.COLOR_GRAY2BGR)
    grid_layer = base_bgr.copy()

    # 以較深的深炭黑框線繪製每個 45x45 方格
    dark_color = (20, 20, 20)  # BGR
    for p in patches:
        x = int(p["x"])
        y = int(p["y"])
        cv2.rectangle(grid_layer, (x, y), (x + patch_size, y + patch_size), dark_color, 1)

    # 疊加於太陽影像上
    overlay = cv2.addWeighted(grid_layer, grid_alpha, base_bgr, 1.0 - grid_alpha, 0)

    # 左上角資訊框
    phys_km = int(round(patch_size * (695700.0 / R))) if R > 0 else 0
    font = cv2.FONT_HERSHEY_SIMPLEX
    lines = [
        (f"Patch Grid: {patch_size}x{patch_size} px (~{phys_km:,} km)", 0.85, 2, (255, 255, 255)),
        (f"Total Valid Patches (<= 0.92R): {len(patches):,}", 0.72, 2, (220, 245, 255)),
        (f"Stride: {patch_size} px (Non-overlapping)", 0.68, 1, (200, 200, 200)),
    ]

    pad_x, pad_y, line_gap = 18, 18, 14
    max_w = 0
    total_h = 0
    metrics = []
    for text, scale, thick, color in lines:
        (tw, th), _ = cv2.getTextSize(text, font, scale, thick)
        max_w = max(max_w, tw)
        metrics.append((text, scale, thick, color, th))
        total_h += th + line_gap
    total_h -= line_gap

    x1, y1 = 24, 24
    x2 = min(overlay.shape[1] - 1, x1 + max_w + 2 * pad_x)
    y2 = min(overlay.shape[0] - 1, y1 + total_h + 2 * pad_y)

    roi = overlay[y1:y2, x1:x2]
    bg = np.full_like(roi, (18, 18, 18))
    overlay[y1:y2, x1:x2] = cv2.addWeighted(bg, 0.82, roi, 0.18, 0)
    cv2.rectangle(overlay, (x1, y1), (x2, y2), (180, 180, 180), 2)

    curr_y = y1 + pad_y
    for text, scale, thick, color, th in metrics:
        curr_y += th
        cv2.putText(overlay, text, (x1 + pad_x, curr_y), font, scale, color, thick, cv2.LINE_AA)
        curr_y += line_gap

    return overlay


def main():
    fits_cache_dir = os.path.join(_PROJECT_ROOT, "data", "fits_cache")
    out_dir = os.path.join(_CURRENT_DIR, "patchsize")
    os.makedirs(out_dir, exist_ok=True)

    calibrator = SolarDiskCalibrator(
        patch_size=PATCH_SIZE,
        stride=PATCH_SIZE,
        clip_limit=3.0,
        tile_grid_size=(8, 8),
        disk_margin_ratio=0.92,
    )

    for start_time, end_time in TIME_WINDOWS:
        print(f"\n=== 處理時間段: {start_time} ~ {end_time} ===")
        ingestor = SolarSunPyIngestor(
            start_time=start_time,
            end_time=end_time,
            instrument="GONG",
            wavelength=6562.8,
            download_dir=fits_cache_dir,
        )
        gray_img, meta_dict = ingestor.get_processed_gray()
        xc, yc, R, _ = calibrator.calibrate_geometry(gray_img, meta_dict)
        enhanced_img, blurred_img = calibrator.apply_clahe_enhancement(gray_img)
        patches = calibrator.generate_patches(
            gray_img, enhanced_img, blurred_img,
            patch_size=PATCH_SIZE, stride=PATCH_SIZE
        )

        grid_img = draw_patch_grid(blurred_img, patches, xc, yc, R, patch_size=PATCH_SIZE)

        fits_path = meta_dict.get("fits_path") or ""
        base_name = os.path.splitext(os.path.basename(fits_path))[0]
        if base_name.endswith(".fits") or base_name.endswith(".fit"):
            base_name = os.path.splitext(base_name)[0]
        if not base_name:
            base_name = f"solar_GONG_{start_time[:10].replace('-', '')}"

        out_path = os.path.join(out_dir, f"{base_name}_{PATCH_SIZE}px.png")
        if not cv2.imwrite(out_path, grid_img):
            raise RuntimeError(f"無法寫入影像: {out_path}")

        print(f"[完成] {PATCH_SIZE}x{PATCH_SIZE} 格線圖 -> {out_path}")

    print(f"\n全部完成！已輸出 4 張 {PATCH_SIZE}x{PATCH_SIZE} 方格網格影像至: {out_dir}")


if __name__ == "__main__":
    main()
