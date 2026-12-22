"""
export_low_clarity_gong.py
在 NSO GONG H-alpha 觀測資料中（優先檢索本機 fits_cache，若無則透過 SolarSunPyIngestor 從 FIDO / NSO GONG 下載），
使用 Class 1 相同的拉普拉斯方差銳利度評分機制找出銳利度最低（清晰度較差）的全日面影像，
轉換為未校正原始灰階 PNG 檔並儲存至 test/original.image/fail/ 資料夾。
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
    fail_dir = os.path.join(_CURRENT_DIR, "fail")
    os.makedirs(fail_dir, exist_ok=True)

    ingestor = SolarSunPyIngestor(download_dir=fits_cache_dir)

    # 收集 fits_cache 中所有 GONG H-alpha FITS 檔案；若本機無快取則透過 FIDO / NSO GONG 下載
    fits_files = sorted(glob.glob(os.path.join(fits_cache_dir, "*h.fits*")))
    if not fits_files:
        print("[檢索] fits_cache 無檔案，透過 SolarSunPyIngestor 線上檢索 GONG...")
        fits_files = ingestor.search_and_download(max_candidates=10)

    lowest_score = float("inf")
    worst_file = None
    worst_map = None

    print(f"=== 開始評估 {len(fits_files)} 筆 GONG FITS 影像銳利度 ===")
    for fpath in fits_files:
        try:
            s_map = sunpy.map.Map(fpath)
            data = s_map.data
            if data.shape[0] < 1024 or data.shape[1] < 1024:
                continue
            non_zero_ratio = float(np.count_nonzero(data > 0)) / float(data.size)
            if non_zero_ratio < 0.20:
                continue

            score = ingestor._assess_clarity(data)
            print(f"  [評分] {os.path.basename(fpath)} | 銳利度得分: {score:.2f}")

            if score < lowest_score:
                lowest_score = score
                worst_file = fpath
                worst_map = s_map
        except Exception as ex:
            print(f"  [略過] 無法讀取 {os.path.basename(fpath)}: {ex}")

    if worst_map is None or worst_file is None:
        raise RuntimeError("未找到可用的 GONG 全日面 FITS 影像！")

    print(f"\n[選定] 銳利度最低之 GONG 影像: {os.path.basename(worst_file)} (得分: {lowest_score:.2f})")

    # 轉換為未校正灰階 PNG（與 raw 相同處理：去 NaN/負值、min-max 0~255、垂直翻轉）
    raw_data = worst_map.data.astype(np.float32)
    clean_data = np.nan_to_num(raw_data, nan=0.0)
    clean_data = np.clip(clean_data, 0, None)
    gray_img = cv2.normalize(clean_data, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    gray_img = np.flipud(gray_img)

    base_name = os.path.splitext(os.path.basename(worst_file))[0]
    if base_name.endswith(".fits") or base_name.endswith(".fit"):
        base_name = os.path.splitext(base_name)[0]

    out_path = os.path.join(fail_dir, f"{base_name}.png")
    if not cv2.imwrite(out_path, gray_img):
        raise RuntimeError(f"無法寫入影像: {out_path}")

    print(f"[完成] 已儲存至: {out_path} (尺寸: {gray_img.shape})")


if __name__ == "__main__":
    main()
