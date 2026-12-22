"""
export_gaussian.py
僅套用 Class 2 相同參數之高斯平滑濾波 (ksize=(3, 3), sigmaX=1.0)，
不進行 CLAHE 增強，將四個時間段的太陽影像輸出至 test/original.image/gaussian/，
方便與 raw/ 對照觀察純高斯平滑降噪的校正效果。
"""

import os
import sys
import cv2

_CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(_CURRENT_DIR)))
_PROCESSING_DIR = os.path.join(_PROJECT_ROOT, "src", "processing")
_ARCHIVE_DIR = os.path.join(_PROJECT_ROOT, "archive")
for _p in (_PROCESSING_DIR, _ARCHIVE_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from class1_ingestor import SolarSunPyIngestor

TIME_WINDOWS = [
    ("2024-05-10 12:00:00", "2024-05-10 12:15:00"),
    ("2024-10-03 12:00:00", "2024-10-03 12:15:00"),
    ("2025-05-14 12:00:00", "2025-05-14 12:15:00"),
    ("2025-11-04 12:00:00", "2025-11-04 12:15:00"),
]


def main():
    fits_cache_dir = os.path.join(_PROJECT_ROOT, "data", "fits_cache")
    os.makedirs(_CURRENT_DIR, exist_ok=True)

    for start_time, end_time in TIME_WINDOWS:
        print(f"\n=== [Gaussian] 處理時間段: {start_time} ~ {end_time} ===")
        ingestor = SolarSunPyIngestor(
            start_time=start_time,
            end_time=end_time,
            instrument="GONG",
            wavelength=6562.8,
            download_dir=fits_cache_dir,
        )
        gray_img, meta_dict = ingestor.get_processed_gray()
        blurred_img = cv2.GaussianBlur(gray_img, (3, 3), 1.0)

        fits_path = meta_dict.get("fits_path") or ""
        base_name = os.path.splitext(os.path.basename(fits_path))[0]
        if base_name.endswith(".fits") or base_name.endswith(".fit"):
            base_name = os.path.splitext(base_name)[0]
        if not base_name:
            base_name = f"solar_GONG_{start_time[:10].replace('-', '')}"

        out_path = os.path.join(_CURRENT_DIR, f"{base_name}.png")
        if not cv2.imwrite(out_path, blurred_img):
            raise RuntimeError(f"無法寫入影像: {out_path}")
        print(f"[完成] Gaussian -> {out_path}")

    print(f"\n全部完成！已輸出 4 張僅高斯平滑影像至: {_CURRENT_DIR}")


if __name__ == "__main__":
    main()
