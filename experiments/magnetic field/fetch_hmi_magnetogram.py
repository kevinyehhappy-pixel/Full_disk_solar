"""
fetch_hmi_magnetogram.py
透過 SunPy Fido 蒐集一張 SDO/HMI 視線方向太陽磁圖 (Line-of-Sight Magnetogram, hmi.M_720s) FITS 檔，
優先嘗試 Fido.fetch；若 VSO 鏡像站異常，則透過 SunPy JSOC 查詢結果搭配 Stanford JSOC 官方 SUMS 端點下載，
將 FITS 檔與轉換後之可視化 PNG 檔儲存於 experiments/magnetic field/。
"""

import os
import glob
import json
import urllib.request
import cv2
import numpy as np
from astropy.io import fits
from sunpy.net import Fido, attrs as a

_CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))


def fetch_via_jsoc_sums(t_rec: str, out_dir: str) -> str:
    """透過 Stanford JSOC jsoc_info (rs_list) 取得 hmi.M_720s magnetogram FITS 直接下載路徑"""
    info_url = (
        "http://jsoc.stanford.edu/cgi-bin/ajax/jsoc_info"
        f"?op=rs_list&ds=hmi.M_720s[{t_rec}]&seg=magnetogram&n=1"
    )
    with urllib.request.urlopen(info_url, timeout=20) as resp:
        payload = json.loads(resp.read().decode("utf-8"))

    segments = payload.get("segments", [])
    if not segments or not segments[0].get("values"):
        raise RuntimeError(f"JSOC rs_list 未回傳可用檔案路徑: {payload}")

    sums_path = segments[0]["values"][0]
    if not sums_path.startswith("/SUM"):
        raise RuntimeError(f"預期外之 JSOC SUMS 路徑: {sums_path}")

    safe_t = t_rec.replace(":", "")
    local_fits = os.path.join(out_dir, f"hmi.M_720s.{safe_t}.magnetogram.fits")
    if not os.path.exists(local_fits):
        file_url = f"http://jsoc.stanford.edu{sums_path}"
        print(f"[JSOC SUMS] 正在下載: {file_url}")
        urllib.request.urlretrieve(file_url, local_fits)
    else:
        print(f"[快取] 使用既有 FITS 檔案: {local_fits}")
    return local_fits


def main():
    os.makedirs(_CURRENT_DIR, exist_ok=True)

    existing_fits = sorted(glob.glob(os.path.join(_CURRENT_DIR, "*.fits*")))
    if existing_fits:
        fits_path = existing_fits[0]
        print(f"[快取] 使用既有 FITS 檔案: {fits_path}")
    else:
        start_time = "2024-05-10 12:00:00"
        end_time = "2024-05-10 12:15:00"

        # 1. 使用 SunPy Fido 查詢 JSOC hmi.M_720s 太陽磁圖
        print(f"[SunPy Fido] 搜尋 SDO/HMI LOS 磁圖 (hmi.M_720s): {start_time} ~ {end_time}")
        query = Fido.search(
            a.Time(start_time, end_time),
            a.jsoc.Series("hmi.M_720s"),
        )
        print(query)

        if len(query) == 0 or query.file_num == 0:
            raise RuntimeError("未搜尋到任何 SDO/HMI 磁圖資料！")

        t_rec = str(query[0][0]["T_REC"])
        print(f"[選定觀測幀] T_REC = {t_rec}")

        # 2. 優先嘗試 VSO Fido.fetch；若鏡像異常則由 JSOC SUMS 直接獲取
        fits_path = None
        try:
            vso_q = Fido.search(
                a.Time(start_time, end_time),
                a.Instrument.hmi,
                a.Physobs.los_magnetic_field,
            )
            if len(vso_q) > 0 and vso_q.file_num > 0:
                res = Fido.fetch(vso_q[0, 0], path=os.path.join(_CURRENT_DIR, "{file}"))
                if len(res) > 0 and not getattr(res, "errors", None):
                    fits_path = res[0]
        except Exception as ex:
            print(f"[提示] VSO 下載受阻 ({ex})，改由 Stanford JSOC SUMS 獲取...")

        if fits_path is None:
            print("[提示] VSO 鏡像未回傳可用檔案，改由 Stanford JSOC SUMS 下載...")
            fits_path = fetch_via_jsoc_sums(t_rec, _CURRENT_DIR)

        print(f"[完成下載] FITS 檔案: {fits_path}")

    # 3. 讀取 FITS 並轉換為可視化 PNG（±1000 Gauss 線性映射至 0~255，日盤外 NaN 設為 0）
    with fits.open(fits_path) as hdul:
        data = None
        header = None
        for hdu in hdul:
            if hdu.data is not None and getattr(hdu.data, "ndim", 0) == 2:
                data = hdu.data.astype(np.float32)
                header = hdu.header
                break
        if data is None:
            raise RuntimeError(f"FITS 檔案中找不到 2D 影像資料: {fits_path}")

    off_disk = ~np.isfinite(data)
    vmin, vmax = -1000.0, 1000.0
    clipped = np.clip(np.nan_to_num(data, nan=0.0), vmin, vmax)
    gray_u8 = ((clipped - vmin) / (vmax - vmin) * 255.0).astype(np.uint8)
    gray_u8[off_disk] = 0

    # 若 CROTA2 接近 180°（SDO 常見倒置方位），旋轉 180° 對齊太陽北極朝上；否則垂直翻轉
    crota2 = float(header.get("CROTA2", 180.0) or 180.0)
    if abs(abs(crota2) - 180.0) < 10.0:
        gray_u8 = cv2.rotate(gray_u8, cv2.ROTATE_180)
    else:
        gray_u8 = np.flipud(gray_u8)

    base_name = os.path.splitext(os.path.basename(fits_path))[0]
    if base_name.endswith(".fits") or base_name.endswith(".fit"):
        base_name = os.path.splitext(base_name)[0]
    png_path = os.path.join(_CURRENT_DIR, f"{base_name}.png")

    if not cv2.imwrite(png_path, gray_u8):
        raise RuntimeError(f"無法寫入 PNG: {png_path}")

    print(f"[完成轉檔] PNG 影像: {png_path} (尺寸: {gray_u8.shape}, CROTA2={crota2:.2f}°)")


if __name__ == "__main__":
    main()
