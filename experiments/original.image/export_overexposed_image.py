"""
export_overexposed_image.py
從 fits_cache 中選取最亮的一筆未校正原始 GONG H-alpha FITS 影像（不進行 Class 2 幾何定標與 CLAHE 校正），
模擬嚴重過曝（高增益放大並於 uint8 上限 255 飽和截斷），
將這張未校正且嚴重過曝的影像輸出至 test/original.image/overexposed/ 資料夾。
"""

import os
import sys
import glob
import cv2
import numpy as np
import sunpy.map

_CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(os.path.dirname(_CURRENT_DIR))
_PROCESSING_DIR = os.path.join(_PROJECT_ROOT, "src", "processing")
_ARCHIVE_DIR = os.path.join(_PROJECT_ROOT, "archive")
for _p in (_PROCESSING_DIR, _ARCHIVE_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from class1_ingestor import SolarSunPyIngestor


def main():
    fits_cache_dir = os.path.join(_PROJECT_ROOT, "data", "fits_cache")
    out_dir = os.path.join(_CURRENT_DIR, "overexposed")
    os.makedirs(out_dir, exist_ok=True)

    ingestor = SolarSunPyIngestor(download_dir=fits_cache_dir)
    fits_files = sorted(glob.glob(os.path.join(fits_cache_dir, "*h.fits*")))
    if not fits_files:
        fits_files = ingestor.search_and_download(max_candidates=5)

    # 選出盤面平均亮度最高的原始 FITS 檔作為基底（未經 Class 2 校正）
    brightest_file = None
    brightest_map = None
    highest_mean = -1.0

    for fpath in fits_files:
        try:
            s_map = sunpy.map.Map(fpath)
            data = s_map.data
            if data.shape[0] < 1024 or data.shape[1] < 1024:
                continue
            mean_val = float(np.nanmean(data))
            if mean_val > highest_mean:
                highest_mean = mean_val
                brightest_file = fpath
                brightest_map = s_map
        except Exception:
            continue

    if brightest_map is None or brightest_file is None:
        raise RuntimeError("未找到可用的 GONG 全日面 FITS 影像！")

    # 原始數值清洗與垂直翻轉（不進行任何 Class 2 校正或 CLAHE）
    raw_data = np.nan_to_num(brightest_map.data.astype(np.float32), nan=0.0)
    raw_data = np.clip(raw_data, 0, None)
    norm_float = cv2.normalize(raw_data, None, 0.0, 255.0, cv2.NORM_MINMAX)

    # 套用嚴重過曝增益（使大部分日盤中心與活動區達到 255 飽和過曝）
    exposure_gain = 2.8
    overexposed = np.clip(norm_float * exposure_gain, 0, 255).astype(np.uint8)
    overexposed = np.flipud(overexposed)

    disk_mask = np.flipud(norm_float) > 20.0
    sat_ratio = float(np.count_nonzero(overexposed[disk_mask] == 255)) / max(1, int(np.count_nonzero(disk_mask))) * 100.0

    base_name = os.path.splitext(os.path.basename(brightest_file))[0]
    if base_name.endswith(".fits") or base_name.endswith(".fit"):
        base_name = os.path.splitext(base_name)[0]

    out_path = os.path.join(out_dir, f"{base_name}_overexposed.png")
    if not cv2.imwrite(out_path, overexposed):
        raise RuntimeError(f"無法寫入影像: {out_path}")

    print(f"[選定基底] {os.path.basename(brightest_file)} (原始平均亮度: {highest_mean:.1f})")
    print(f"[過曝模擬] 增益倍率: {exposure_gain}x | 日盤飽和過曝比例 (pixel=255): {sat_ratio:.1f}%")
    print(f"[完成] 已輸出未校正嚴重過曝影像 -> {out_path}")


if __name__ == "__main__":
    main()
