"""
export_20240510_all_32px.py
讀取 fits_cache/20240510120222Th.fits.fz 進行 32x32 結構張量分析，
不篩選掉 coherence < 0.025 之數據（保留 0.92R 內全部 32x32 方格），
僅將所有方格數據儲存於 test/all.data/20240510120222Th_all_32px.csv，不繪製 overlay 影像。
"""

import os
import cv2
import numpy as np
import astropy.units as u
import sunpy.map

_CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(os.path.dirname(_CURRENT_DIR))

CSV_HEADER = (
    "grid_id,center_x,center_y,patch_size,mean_intensity,"
    "image_orientation_deg,coherence,solar_lat,solar_lon,"
    "surface_azimuth_deg"
)


def project_solar_coordinates(cx: float, cy: float, xc: float, yc: float, R: float, b0_deg: float):
    norm_x = (cx - xc) / R
    norm_y = -(cy - yc) / R
    r_n = np.sqrt(norm_x ** 2 + norm_y ** 2)
    rho_rad = np.arcsin(np.clip(r_n, 0.0, 1.0))
    b0_rad = np.deg2rad(b0_deg)

    if r_n > 1e-7:
        cos_psi = norm_y / r_n
        sin_psi = norm_x / r_n
    else:
        cos_psi = 1.0
        sin_psi = 0.0

    sin_lat = np.sin(b0_rad) * np.cos(rho_rad) + np.cos(b0_rad) * np.sin(rho_rad) * cos_psi
    lat_rad = np.arcsin(np.clip(sin_lat, -1.0, 1.0))
    cos_lat = max(np.cos(lat_rad), 1e-6)

    sin_lon = np.sin(rho_rad) * sin_psi / cos_lat
    cos_lon_num = (np.cos(rho_rad) - np.sin(b0_rad) * sin_lat) / max(np.cos(b0_rad), 1e-6)
    lon_rad = np.arctan2(np.clip(sin_lon * cos_lat, -1.0, 1.0), cos_lon_num)
    return float(np.rad2deg(lat_rad)), float(np.rad2deg(lon_rad))


def image_angle_to_surface_azimuth(theta_deg: float, lat_deg: float, lon_deg: float, b0_deg: float) -> float:
    theta_rad, lat_rad, lon_rad, b0_rad = np.deg2rad([theta_deg, lat_deg, lon_deg, b0_deg])
    cos_lat, cos_lon = np.cos(lat_rad), np.cos(lon_rad)
    sin_lat, sin_lon = np.sin(lat_rad), np.sin(lon_rad)
    sin_b0, cos_b0 = np.sin(b0_rad), np.cos(b0_rad)

    if abs(cos_lat * cos_lon) < 1e-6:
        return float("nan")

    dx = np.sin(theta_rad)
    dy = -np.cos(theta_rad)

    j11 = cos_lat * cos_lon
    j12 = -sin_lat * sin_lon
    j21 = -cos_lat * sin_b0 * sin_lon
    j22 = -(cos_lat * cos_b0 + sin_lat * sin_b0 * cos_lon)

    det = j11 * j22 - j12 * j21
    if abs(det) < 1e-7:
        return float("nan")

    dlon = (j22 * dx - j12 * dy) / det
    dlat = (-j21 * dx + j11 * dy) / det

    ds_east = cos_lat * dlon
    ds_north = dlat
    azimuth_deg = float(np.rad2deg(np.arctan2(ds_east, ds_north)) % 180.0)
    return 0.0 if np.isclose(azimuth_deg, 180.0, atol=1e-10) else azimuth_deg


def main():
    fits_path = os.path.join(_PROJECT_ROOT, "data", "fits_cache", "20240510120222Th.fits.fz")
    if not os.path.exists(fits_path):
        raise FileNotFoundError(f"找不到 FITS 檔案: {fits_path}")

    s_map = sunpy.map.Map(fits_path)
    raw = np.nan_to_num(s_map.data.astype(np.float32), nan=0.0)
    raw = np.clip(raw, 0, None)
    gray_img = cv2.normalize(raw, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    gray_img = np.flipud(gray_img)

    H, W = gray_img.shape
    meta = s_map.meta
    crpix1 = float(meta.get("CRPIX1", W / 2.0))
    crpix2 = float(meta.get("CRPIX2", H / 2.0))
    scale_arcsec = float(s_map.scale[0].to_value(u.arcsec / u.pix))
    rsun_arcsec = float(s_map.rsun_obs.to_value(u.arcsec))
    R = rsun_arcsec / scale_arcsec
    b0_deg = float(s_map.observer_coordinate.lat.to_value(u.deg))
    xc = crpix1 - 1.0
    yc = float(H - crpix2)

    # CLAHE + 高斯平滑
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray_img)
    blurred = cv2.GaussianBlur(enhanced, (3, 3), 1.0)

    # Sobel 一階梯度
    img_f = blurred.astype(np.float32)
    Ix = cv2.Sobel(img_f, cv2.CV_32F, 1, 0, ksize=3)
    Iy = cv2.Sobel(img_f, cv2.CV_32F, 0, 1, ksize=3)

    patch_size = 32
    stride = 16
    max_valid_dist = 0.92 * R

    rows = []
    grid_id = 0
    for y in range(0, H - patch_size + 1, stride):
        for x in range(0, W - patch_size + 1, stride):
            cx = x + patch_size / 2.0
            cy = y + patch_size / 2.0
            if np.sqrt((cx - xc) ** 2 + (cy - yc) ** 2) > max_valid_dist:
                continue

            p_Ix = Ix[y:y + patch_size, x:x + patch_size]
            p_Iy = Iy[y:y + patch_size, x:x + patch_size]
            mean_intensity = float(np.mean(gray_img[y:y + patch_size, x:x + patch_size]))

            Jxx = float(np.mean(p_Ix ** 2))
            Jyy = float(np.mean(p_Iy ** 2))
            Jxy = float(np.mean(p_Ix * p_Iy))

            diff = np.sqrt((Jxx - Jyy) ** 2 + 4.0 * (Jxy ** 2))
            l1 = (Jxx + Jyy + diff) / 2.0
            l2 = (Jxx + Jyy - diff) / 2.0
            coherence = float(((l1 - l2) / (l1 + l2 + 1e-12)) ** 2)

            theta_rad = 0.5 * np.arctan2(2.0 * Jxy, Jxx - Jyy)
            theta_deg = float(np.rad2deg(theta_rad) % 180.0)

            lat_deg, lon_deg = project_solar_coordinates(cx, cy, xc, yc, R, b0_deg)
            az_deg = image_angle_to_surface_azimuth(theta_deg, lat_deg, lon_deg, b0_deg)

            rows.append([
                float(grid_id), cx, cy, float(patch_size), mean_intensity,
                theta_deg, coherence, lat_deg, lon_deg, az_deg
            ])
            grid_id += 1

    arr_32 = np.array(rows, dtype=np.float64)
    os.makedirs(_CURRENT_DIR, exist_ok=True)
    out_csv = os.path.join(_CURRENT_DIR, "20240510120222Th_all_32px.csv")
    np.savetxt(out_csv, arr_32, delimiter=",", header=CSV_HEADER, comments="")

    low_c = int(np.count_nonzero(arr_32[:, 6] < 0.025))
    print(f"[完成] 已輸出全部 32x32 方格數據至: {out_csv}")
    print(f"       總筆數: {len(arr_32)} 筆 (其中 coherence < 0.025: {low_c} 筆，已全數保留)")


if __name__ == "__main__":
    main()
