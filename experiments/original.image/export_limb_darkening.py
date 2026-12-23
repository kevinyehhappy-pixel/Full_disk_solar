"""
export_limb_darkening.py
讀取 20240510120222Th.fits.fz 原始太陽影像，計算徑向寧靜日面亮度輪廓 I_med(r)（方位角中位數），
對太陽盤面 (r <= 0.98R) 進行物理臨邊昏暗修正 (Limb Darkening Correction)，
使日心至日肢的基準亮度均勻一致，輸出至 test/original.image/limb_darkening/。
"""

import os
import cv2
import numpy as np
import astropy.units as u
import sunpy.map

_CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(os.path.dirname(_CURRENT_DIR))


def correct_limb_darkening(raw_data: np.ndarray, xc: float, yc: float, R: float) -> np.ndarray:
    """以徑向方位角中位數輪廓進行臨邊昏暗修正"""
    H, W = raw_data.shape
    yy, xx = np.mgrid[0:H, 0:W]
    r_map = np.sqrt((xx - xc) ** 2 + (yy - yc) ** 2)

    # 計算 1 px 徑向分箱的寧靜太陽中位數亮度輪廓 (0 ~ R)
    r_max = int(np.ceil(R))
    r_int = np.round(r_map).astype(np.int32)
    profile = np.ones(r_max + 1, dtype=np.float64)

    for r_bin in range(r_max + 1):
        vals = raw_data[r_int == r_bin]
        if vals.size > 0:
            profile[r_bin] = float(np.median(vals))

    # 對徑向輪廓做輕微 1D 平滑避免同心環紋
    kernel_size = 15
    pad = kernel_size // 2
    prof_padded = np.pad(profile, (pad, pad), mode="edge")
    prof_smooth = np.convolve(prof_padded, np.ones(kernel_size) / kernel_size, mode="valid")
    i_center = float(np.mean(prof_smooth[:10]))

    # 逐像素內插對應之徑向基準亮度，於 r <= 0.98R 套用除法修正
    r_clipped = np.clip(r_map, 0.0, float(r_max))
    ref_disk = np.interp(r_clipped, np.arange(r_max + 1), prof_smooth)

    corrected = np.zeros_like(raw_data, dtype=np.float64)
    inside = r_map <= (0.98 * R)
    corrected[inside] = raw_data[inside] * (i_center / np.maximum(ref_disk[inside], 1e-6))

    # 0.98R ~ 1.00R 邊緣平順過渡至 0
    rim = (r_map > (0.98 * R)) & (r_map <= R)
    taper = np.clip((R - r_map[rim]) / (0.02 * R), 0.0, 1.0)
    corrected[rim] = raw_data[rim] * (i_center / np.maximum(ref_disk[rim], 1e-6)) * taper

    # 正規化為 uint8 [0, 255]（以盤面 99.9 百分位為上限避免極端耀斑壓縮整體對比）
    vmax = float(np.percentile(corrected[inside], 99.9))
    out_u8 = np.clip(corrected / max(vmax, 1e-6) * 255.0, 0, 255).astype(np.uint8)
    return out_u8


def main():
    fits_path = os.path.join(_PROJECT_ROOT, "data", "fits_cache", "20240510120222Th.fits.fz")
    if not os.path.exists(fits_path):
        raise FileNotFoundError(f"找不到 FITS 檔案: {fits_path}")

    s_map = sunpy.map.Map(fits_path)
    raw = np.nan_to_num(s_map.data.astype(np.float32), nan=0.0)
    raw = np.clip(raw, 0, None)
    raw = np.flipud(raw)

    H, W = raw.shape
    meta = s_map.meta
    crpix1 = float(meta.get("CRPIX1", W / 2.0))
    crpix2 = float(meta.get("CRPIX2", H / 2.0))
    scale_arcsec = float(s_map.scale[0].to_value(u.arcsec / u.pix))
    rsun_arcsec = float(s_map.rsun_obs.to_value(u.arcsec))
    R = rsun_arcsec / scale_arcsec
    xc = crpix1 - 1.0
    yc = float(H - crpix2)

    corrected_img = correct_limb_darkening(raw, xc, yc, R)

    out_dir = os.path.join(_CURRENT_DIR, "limb_darkening")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "20240510120222Th.png")
    if not cv2.imwrite(out_path, corrected_img):
        raise RuntimeError(f"無法寫入影像: {out_path}")

    print(f"[完成] 已輸出臨邊昏暗修正影像 -> {out_path} (尺寸: {corrected_img.shape})")


if __name__ == "__main__":
    main()
