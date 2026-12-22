"""
export_clahe.py
僅套用 Class 2 相同參數之 CLAHE 局部自適應直方圖均衡化 (clip_limit=3.0, tile_grid_size=(8, 8))，
不進行高斯平滑，將四個時間段的太陽影像輸出至 test/original.image/clahe/，
方便與 raw/ 對照觀察 CLAHE 凸顯纖維細節與壓制邊緣昏暗的效果。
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
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))

    for start_time, end_time in TIME_WINDOWS:
        print(f"\n=== [CLAHE] 處理時間段: {start_time} ~ {end_time} ===")
        ingestor = SolarSunPyIngestor(
            start_time=start_time,
            end_time=end_time,
            instrument="GONG",
            wavelength=6562.8,
            download_dir=fits_cache_dir,
        )
        gray_img, meta_dict = ingestor.get_processed_gray()
        enhanced_img = clahe.apply(gray_img)

        fits_path = meta_dict.get("fits_path") or ""
        base_name = os.path.splitext(os.path.basename(fits_path))[0]
        if base_name.endswith(".fits") or base_name.endswith(".fit"):
            base_name = os.path.splitext(base_name)[0]
        if not base_name:
            base_name = f"solar_GONG_{start_time[:10].replace('-', '')}"

        out_path = os.path.join(_CURRENT_DIR, f"{base_name}.png")
        if not cv2.imwrite(out_path, enhanced_img):
            raise RuntimeError(f"無法寫入影像: {out_path}")
        print(f"[完成] CLAHE -> {out_path}")

    print(f"\n全部完成！已輸出 4 張僅 CLAHE 影像至: {_CURRENT_DIR}")


if __name__ == "__main__":
    main()
