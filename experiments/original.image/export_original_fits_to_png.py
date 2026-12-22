"""
export_original_fits_to_png.py
將四個時間段從 FIDO / NSO GONG 取得的原始 FITS 太陽影像分別輸出至 test/original.image 下的兩個資料夾：
1. raw/           : 尚未進行任何校正的原始灰階 PNG 影像
2. clahe_gaussian/: 經過 Class 2 CLAHE (clip_limit=3.0, tile_grid_size=8x8) 與高斯平滑 (3x3, sigma=1.0) 修正後的 PNG 影像
"""

import os
import sys
import cv2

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


def main():
    fits_cache_dir = os.path.join(_PROJECT_ROOT, "data", "fits_cache")
    raw_dir = os.path.join(_CURRENT_DIR, "raw")
    clahe_gaussian_dir = os.path.join(_CURRENT_DIR, "clahe_gaussian")
    os.makedirs(raw_dir, exist_ok=True)
    os.makedirs(clahe_gaussian_dir, exist_ok=True)

    calibrator = SolarDiskCalibrator(
        clip_limit=3.0,
        tile_grid_size=(8, 8),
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
        _, blurred_img = calibrator.apply_clahe_enhancement(gray_img)

        fits_path = meta_dict.get("fits_path") or ""
        base_name = os.path.splitext(os.path.basename(fits_path))[0]
        if base_name.endswith(".fits") or base_name.endswith(".fit"):
            base_name = os.path.splitext(base_name)[0]
        if not base_name:
            base_name = f"solar_GONG_{start_time[:10].replace('-', '')}"

        raw_out = os.path.join(raw_dir, f"{base_name}.png")
        cg_out = os.path.join(clahe_gaussian_dir, f"{base_name}.png")

        if not cv2.imwrite(raw_out, gray_img):
            raise RuntimeError(f"無法寫入影像: {raw_out}")
        if not cv2.imwrite(cg_out, blurred_img):
            raise RuntimeError(f"無法寫入影像: {cg_out}")

        print(f"[完成] 原始影像 -> {raw_out}")
        print(f"[完成] CLAHE+高斯 -> {cg_out}")

    print(f"\n全部完成！已分別輸出至:\n  - {raw_dir}\n  - {clahe_gaussian_dir}")


if __name__ == "__main__":
    main()
