"""
export_092r_boundary.py
在經過 Class 2 CLAHE + 高斯平滑修正後的四張太陽影像上，
依據日輪幾何定標結果 (xc, yc, R) 繪製 0.92R 綠色外框標示線，
並標註說明外框以外之日肢邊緣區域不使用（排除投影失真與邊緣光環），
輸出至 test/original.image/0.92R/ 資料夾。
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


def draw_092r_annotation(blurred_img: np.ndarray, xc: float, yc: float, R: float,
                         margin_ratio: float = 0.92) -> np.ndarray:
    """在 CLAHE+高斯修正影像上繪製 0.92R 綠色外框與說明文字"""
    overlay = cv2.cvtColor(blurred_img, cv2.COLOR_GRAY2BGR)
    r_valid = margin_ratio * R
    center = (int(np.round(xc)), int(np.round(yc)))
    radius_px = int(np.round(r_valid))

    # 繪製綠色 0.92R 外框標示線
    cv2.circle(overlay, center, radius_px, (0, 255, 0), 3, cv2.LINE_AA)

    # 在綠色外框右上側標註 "0.92R"
    font = cv2.FONT_HERSHEY_SIMPLEX
    angle_rad = np.deg2rad(45.0)
    lx = int(np.round(xc + (r_valid + 18) * np.cos(angle_rad)))
    ly = int(np.round(yc - (r_valid + 18) * np.sin(angle_rad)))
    cv2.putText(overlay, "0.92R", (lx, ly), font, 1.0, (0, 255, 0), 2, cv2.LINE_AA)

    # 左上角繪製說明資訊框
    lines = [
        ("Green Circle: 0.92R Valid Boundary", 0.85, 2, (0, 255, 0)),
        ("Outside Green Circle: Excluded / Unused", 0.75, 2, (120, 255, 120)),
        (f"0.92R = {r_valid:.1f} px  (Full R = {R:.1f} px)", 0.68, 1, (220, 220, 220)),
        (f"Disk Center: ({xc:.1f}, {yc:.1f})", 0.68, 1, (220, 220, 220)),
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
    cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 255, 0), 2)

    curr_y = y1 + pad_y
    for text, scale, thick, color, th in metrics:
        curr_y += th
        cv2.putText(overlay, text, (x1 + pad_x, curr_y), font, scale, color, thick, cv2.LINE_AA)
        curr_y += line_gap

    return overlay


def main():
    fits_cache_dir = os.path.join(_PROJECT_ROOT, "data", "fits_cache")
    out_dir = os.path.join(_CURRENT_DIR, "0.92R")
    os.makedirs(out_dir, exist_ok=True)

    calibrator = SolarDiskCalibrator(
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
        _, blurred_img = calibrator.apply_clahe_enhancement(gray_img)

        annotated = draw_092r_annotation(blurred_img, xc, yc, R, margin_ratio=0.92)

        fits_path = meta_dict.get("fits_path") or ""
        base_name = os.path.splitext(os.path.basename(fits_path))[0]
        if base_name.endswith(".fits") or base_name.endswith(".fit"):
            base_name = os.path.splitext(base_name)[0]
        if not base_name:
            base_name = f"solar_GONG_{start_time[:10].replace('-', '')}"

        out_path = os.path.join(out_dir, f"{base_name}.png")
        if not cv2.imwrite(out_path, annotated):
            raise RuntimeError(f"無法寫入影像: {out_path}")

        print(f"[完成] 0.92R 標示圖 -> {out_path}")

    print(f"\n全部完成！已輸出 4 張 0.92R 標示影像至: {out_dir}")


if __name__ == "__main__":
    main()
