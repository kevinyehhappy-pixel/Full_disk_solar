"""
class2_calibrator.py
模組二：日輪幾何定標、CLAHE 局部對比增強與自適應多尺度網格切割 (SolarDiskCalibrator)
功能：
1. 雙軌日輪定標：優先解析 FITS Header (WCS) 定標參數；若失敗則回退至影像形態學與幾何矩 (Moments) 擬合。
2. CLAHE 局部自適應直方圖等化，壓制邊緣昏暗 (Limb Darkening) 並凸顯微弱暗條與纖維反差。
3. 四向 16px 滑動重疊網格劃分 (50% 空間過取樣，patch_size=32, stride=16)，消除邊界截斷盲區。
4. 自適應四叉樹細分機制 (Adaptive Quadtree Refinement)，將第一階段低同調度方格縮小為 16x16 子方格回溯分析。
5. 球面正交投影透視校正，計算每個方格在日面上的真實物理面積 (km²) 與長寬尺度。
"""

import cv2
import numpy as np
from typing import Tuple, List, Dict, Optional

# IAU 2015 標稱太陽物理半徑 (公里)
R_SUN_KM_DEFAULT = 695700.0


class SolarDiskCalibrator:
    def __init__(self, patch_size: int = 32, 
                 stride: int = 16,
                 clip_limit: float = 3.0, 
                 tile_grid_size: Tuple[int, int] = (8, 8),
                 disk_margin_ratio: float = 0.92,
                 r_sun_km: float = R_SUN_KM_DEFAULT):
        """
        全日面太陽幾何校正、網格切分與真實物理尺寸定標器
        :param patch_size: 分析方格邊長 (預設 32 像素)
        :param stride: 空間滑動步長 (預設 16 像素，達成 50% 四向重疊過取樣)
        :param clip_limit: CLAHE 對比度截斷限制係數 (建議 2.5~3.5)
        :param tile_grid_size: CLAHE 局部網格劃分 (預設 8x8)
        :param disk_margin_ratio: 有效日面截斷半徑比例 (排除邊緣光環與肢部投影失真，預設 0.92)
        :param r_sun_km: 太陽標稱物理半徑 (預設 IAU 2015: 695,700 km)
        """
        self.patch_size = patch_size
        self.stride = stride
        self.clip_limit = clip_limit
        self.tile_grid_size = tile_grid_size
        self.disk_margin_ratio = disk_margin_ratio
        self.r_sun_km = float(r_sun_km)
        
        self.xc = 0.0
        self.yc = 0.0
        self.radius = 0.0
        self.b0_deg = 0.0
        self.s0_km_per_px = 0.0
        self.calibration_source = "Unknown"
        self.patches: List[Dict] = []
        self.flat_rel: Optional[np.ndarray] = None
        self.ld_coeffs: Optional[np.ndarray] = None
        self.ld_stats: Dict = {}

    def calibrate_geometry(self, gray_img: np.ndarray, meta_dict: Optional[dict] = None) -> Tuple[float, float, float]:
        """
        雙軌日輪幾何定標：
        優先順序 1：讀取 FITS Header / SunPy Map 提供之高精度天文定標參數
        優先順序 2 (回退)：利用影像形態學、二值化與幾何矩 (Image Moments) 自動盲定標
        同時計算日盤中心之真實物理比例尺 s0 (km/px)。
        """
        H, W = gray_img.shape
        fits_success = False

        # --- 策略 1：優先從 FITS 天文中繼資料解析 ---
        if meta_dict:
            try:
                crpix1 = meta_dict.get("crpix1", None)
                crpix2 = meta_dict.get("crpix2", None)
                rsun_obs = meta_dict.get("rsun_px", meta_dict.get("rsun_obs", 0.0))
                cdelt1 = abs(meta_dict.get("cdelt1", 1.0))
                is_flipped = meta_dict.get("is_flipped", True)

                if crpix1 is not None and crpix2 is not None and rsun_obs > 0:
                    # 計算像素半徑: 若已在像素尺度直接使用，否則以角半徑除以像素尺度
                    if rsun_obs > 100.0 and rsun_obs < min(H, W):
                        r_px = float(rsun_obs)
                    elif cdelt1 > 0:
                        r_px = float(rsun_obs / cdelt1)
                    else:
                        r_px = float(rsun_obs)

                    # 像素中心點計算 (FITS 笛卡兒 1-based -> 陣列 0-based)
                    xc_calc = float(crpix1 - 1.0)
                    if is_flipped:
                        yc_calc = float(H - crpix2)
                    else:
                        yc_calc = float(crpix2 - 1.0)

                    # 驗證合理性 (日心位於影像中央附近，半徑介於 25%~55% 影像寬度)
                    if (0.3 * W < xc_calc < 0.7 * W) and (0.3 * H < yc_calc < 0.7 * H) and (0.25 * min(H, W) < r_px < 0.55 * min(H, W)):
                        self.xc = xc_calc
                        self.yc = yc_calc
                        self.radius = r_px
                        self.b0_deg = float(meta_dict.get("b0_deg", 0.0))
                        self.calibration_source = "FITS Header (WCS Astrometry)"
                        fits_success = True
                        print(f"[Class 2 定標] 成功解析 FITS 天文中繼座標: 日心 ({self.xc:.2f}, {self.yc:.2f}), 半徑: {self.radius:.2f} px, 視角 B0: {self.b0_deg:.2f}°")
            except Exception as e:
                print(f"[Class 2 定標提示] FITS 中繼資料解析異常 ({e})，切換至影像形態學自動擬合...")

        # --- 策略 2：回退至影像特徵擬合 (Moments / Contour) ---
        if not fits_success:
            print("[Class 2 定標] 啟用形態學與幾何矩 (Image Moments) 自適應日輪擬合...")
            clean_for_fit = gray_img.copy()
            clean_for_fit[int(H * 0.85):, int(W * 0.8):] = 0

            # 影像二值化與開閉運算平滑邊緣
            _, thresh = cv2.threshold(clean_for_fit, 30, 255, cv2.THRESH_BINARY)
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
            thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)
            thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)

            contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            if not contours:
                raise ValueError("無法在輸入影像中偵測到太陽日面輪廓！")

            c_max = max(contours, key=cv2.contourArea)
            M = cv2.moments(c_max)
            if M['m00'] == 0:
                raise ValueError("太陽輪廓幾何矩計算為零！")

            self.xc = float(M['m10'] / M['m00'])
            self.yc = float(M['m01'] / M['m00'])
            self.radius = float(np.sqrt(M['m00'] / np.pi))
            self.calibration_source = "Image Moments (Morphological Fit)"
            print(f"[Class 2 定標] 形態學擬合完成: 日心 ({self.xc:.2f}, {self.yc:.2f}), 半徑: {self.radius:.2f} px")

        # 計算盤面中心之基準物理尺度 (km/px)
        if self.radius > 0:
            self.s0_km_per_px = float(self.r_sun_km / self.radius)
        else:
            self.s0_km_per_px = 0.0

        print(f"[Class 2 定標] 盤面中心真實物理比例尺: {self.s0_km_per_px:.2f} km/px (太陽半徑: {self.r_sun_km:,.0f} km)")
        return self.xc, self.yc, self.radius, self.b0_deg
<<<<<<< HEAD:src/processing/class2_calibrator.py
=======

    def correct_limb_darkening(self, gray_img: np.ndarray,
                               raw_float32: Optional[np.ndarray] = None,
                               n_bins: int = 50,
                               poly_deg: int = 2,
                               valid_radius_ratio: float = 0.98) -> np.ndarray:
        """
        臨邊昏暗徑向物理模型擬合與除算 (Radial Limb Darkening Correction):
        1. 依定標日心 (xc, yc) 與半徑 R 計算各像素餘弦視角 μ = sqrt(1 - (r/R)²)。
        2. 優先於原始 float32 物理陣列上以同心圓環帶中位數抑制黑子與譜斑干擾，
           擬合徑向多項式背景模型 I_LD(μ) = c_0 + c_1 μ + c_2 μ² (無 float32 時回退至 uint8)。
        3. 執行物理平場除算 flat_rel = I_src / I_LD(μ) (寧靜日面 ≈ 1.0，盤外為 0.0)，
           再映射至 uint8 [0, 255] 以供後續 CLAHE 與結構張量分析。
        :return: flat_img (uint8, 0~255)
        """
        self.flat_rel = None
        self.ld_coeffs = None
        self.ld_stats = {}

        if self.radius <= 0:
            print("[Class 2 臨邊昏暗提示] 尚未完成日輪半徑定標，略過臨邊昏暗除算。")
            return gray_img.copy()

        H, W = gray_img.shape
        yy, xx = np.ogrid[:H, :W]
        r_norm = np.sqrt((xx - self.xc) ** 2 + (yy - self.yc) ** 2) / self.radius
        mu = np.sqrt(np.clip(1.0 - r_norm ** 2, 0.0, 1.0))

        # 優先使用原始 float32 物理數據 (避免 8-bit 預量化精度損失)；否則回退至 uint8
        use_float32 = (
            raw_float32 is not None
            and hasattr(raw_float32, "shape")
            and raw_float32.shape == gray_img.shape
        )
        if use_float32:
            src_f = np.nan_to_num(
                np.asarray(raw_float32, dtype=np.float32),
                nan=0.0, posinf=0.0, neginf=0.0
            )
            src_f = np.clip(src_f, 0.0, None)
            input_dtype = "float32"
            min_valid_intensity = 1e-6
        else:
            src_f = gray_img.astype(np.float32)
            input_dtype = "uint8"
            min_valid_intensity = 1.0

        # 1. 同心圓環帶中位數取樣 (避免活動區黑子/譜斑拉偏背景擬合)
        bin_edges = np.linspace(0.0, valid_radius_ratio, n_bins + 1)
        bin_mu = []
        bin_med = []

        for i in range(n_bins):
            mask = (r_norm >= bin_edges[i]) & (r_norm < bin_edges[i + 1])
            if np.count_nonzero(mask) < 20:
                continue
            med_val = float(np.median(src_f[mask]))
            if med_val <= min_valid_intensity:
                continue
            r_mid = 0.5 * (bin_edges[i] + bin_edges[i + 1])
            bin_mu.append(float(np.sqrt(max(1.0 - r_mid ** 2, 0.0))))
            bin_med.append(med_val)

        if len(bin_mu) < poly_deg + 2:
            print("[Class 2 臨邊昏暗提示] 有效環帶樣本不足，略過臨邊昏暗除算。")
            return gray_img.copy()

        # 2. 擬合 I_LD(μ) 多項式模型
        coeffs = np.polyfit(np.array(bin_mu), np.array(bin_med), deg=poly_deg)
        ref_val = float(np.polyval(coeffs, 1.0))
        if ref_val <= min_valid_intensity:
            ref_val = float(np.median(bin_med))

        # 3. 對有效日盤內像素執行相對物理平場除算 (寧靜日面 ≈ 1.0，盤外保持 0.0)
        disk_mask = r_norm <= min(valid_radius_ratio + 0.01, 0.995)
        model_full = np.polyval(coeffs, mu).astype(np.float32)
        safe_model = np.maximum(model_full, max(min_valid_intensity, ref_val * 0.1))

        flat_rel = np.zeros_like(src_f, dtype=np.float32)
        flat_rel[disk_mask] = src_f[disk_mask] / safe_model[disk_mask]
        self.flat_rel = flat_rel
        self.ld_coeffs = coeffs

        # 4. 映射至 uint8 [0, 255]
        if use_float32:
            scale_ref = 180.0
            flat_img = np.clip(flat_rel * scale_ref, 0.0, 255.0).astype(np.uint8)
        else:
            flat_img = np.clip(flat_rel * ref_val, 0.0, 255.0).astype(np.uint8)

        # 5. 計算校正前後中心 (r<=0.20R) 與邊緣 (0.80R~0.90R) 中位數比值供驗證
        c_mask = r_norm <= 0.20
        l_mask = (r_norm >= 0.80) & (r_norm <= 0.90)
        if np.any(c_mask) and np.any(l_mask):
            ratio_before = float(
                np.median(src_f[l_mask]) / max(float(np.median(src_f[c_mask])), 1e-6)
            ) * 100.0
            ratio_after = float(
                np.median(flat_img[l_mask]) / max(float(np.median(flat_img[c_mask])), 1e-6)
            ) * 100.0
        else:
            ratio_before = 0.0
            ratio_after = 0.0

        self.ld_stats = {
            "input_dtype": input_dtype,
            "poly_deg": poly_deg,
            "ref_val": ref_val,
            "ratio_before_pct": ratio_before,
            "ratio_after_pct": ratio_after,
            "coeffs": coeffs.tolist(),
        }
        print(
            f"[Class 2 臨邊昏暗校正] 徑向模型擬合完成 "
            f"(input={input_dtype}, deg={poly_deg}, 盤心基準: {ref_val:.2f}) | "
            f"邊緣/中心亮度比: {ratio_before:.1f}% -> {ratio_after:.1f}%"
        )

        return flat_img
>>>>>>> origin/main:【Process】/process.code/class2_calibrator.py

    def apply_clahe_enhancement(self, gray_img: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        CLAHE 局部自適應直方圖均衡化 + 高斯平滑降噪
        (搭配徑向臨邊昏暗除算後之 flat_img 執行溫和增強，凸顯暗條與纖維邊界微弱反差)
        :return: (enhanced_img, blurred_img)
        """
        clahe = cv2.createCLAHE(
            clipLimit=self.clip_limit, 
            tileGridSize=self.tile_grid_size
        )
        enhanced = clahe.apply(gray_img)
        blurred = cv2.GaussianBlur(enhanced, (3, 3), 1.0)
        return enhanced, blurred

    def calculate_physical_patch_dimensions(self, cx: float, cy: float, patch_size: Optional[int] = None) -> Dict[str, float]:
        """
        針對方格中心經緯角度進行球面透視與真實物理尺度校正計算
        將像平面均勻方格 (Δx = Δy = patch_size) 映射至日面真實球面座標，
        並換算為日面實際物理長方形尺寸 (公里)。
        """
        eff_patch_size = float(patch_size if patch_size is not None else self.patch_size)

        if self.radius <= 0 or self.s0_km_per_px <= 0:
            return {
                "solar_lat_deg": 0.0,
                "solar_lon_deg": 0.0,
                "width_km": 0.0,
                "height_km": 0.0,
                "aspect_ratio": 1.0,
                "area_km2": 0.0,
                "s0_km_per_px": 0.0
            }

        norm_x = (cx - self.xc) / self.radius
        norm_y = -(cy - self.yc) / self.radius  # 像平面 Y 軸朝下，轉為朝北為正 (+norm_y)
        
        # 考慮觀測者日面緯度 B0 角的天文球面反演
        r_n = np.sqrt(norm_x**2 + norm_y**2)
        rho_rad = np.arcsin(np.clip(r_n, 0.0, 1.0))
        b0_rad = np.deg2rad(self.b0_deg)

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

        eps = 1e-6
        eff_cos_lon = max(float(np.cos(lon_rad)), eps)
        eff_cos_lat = max(float(cos_lat), eps)

        dx_px = eff_patch_size
        dy_px = eff_patch_size

        width_km = float((self.s0_km_per_px * dx_px) / eff_cos_lon)
        height_km = float((self.s0_km_per_px * dy_px) / eff_cos_lat)
        aspect_ratio = float(width_km / (height_km + 1e-12))
        area_km2 = float(width_km * height_km)

        lat_deg = float(np.rad2deg(lat_rad))
        lon_deg = float(np.rad2deg(lon_rad))

        return {
            "solar_lat_deg": lat_deg,
            "solar_lon_deg": lon_deg,
            "width_km": width_km,
            "height_km": height_km,
            "aspect_ratio": aspect_ratio,
            "area_km2": area_km2,
            "s0_km_per_px": self.s0_km_per_px
        }

    def generate_patches(self, gray_img: np.ndarray, enhanced_img: np.ndarray, blurred_img: np.ndarray,
                         stride: Optional[int] = None, patch_size: Optional[int] = None) -> List[Dict]:
        """
        在有效日面 (r <= disk_margin_ratio * R) 內執行四向滑動重疊方格劃分與裁切。
        支援自定義 patch_size 與 stride (預設 stride 為 patch_size 的 50%，達成四向重疊過取樣)。
        :param patch_size: 方格邊長 (若無指定則使用 self.patch_size)
        :param stride: 滑動步長 (若無指定則自動依 patch_size 計算約 50% 重疊步長)
        :return: 有效方格資訊清單
        """
        H, W = gray_img.shape
        max_valid_dist = self.disk_margin_ratio * self.radius
        
        eff_patch_size = int(patch_size) if patch_size is not None else self.patch_size
        if stride is not None:
            step = int(stride)
        else:
            step = self.stride if patch_size is None else max(1, int(round(eff_patch_size * 0.5)))

        patches = []
        grid_id = 0

        # 四向以 step 為步長推進
        for y in range(0, H - eff_patch_size + 1, step):
            for x in range(0, W - eff_patch_size + 1, step):
                cx = x + eff_patch_size / 2.0
                cy = y + eff_patch_size / 2.0

                dist = np.sqrt((cx - self.xc)**2 + (cy - self.yc)**2)
                # 排除太空黑背景與日肢邊緣白環嚴重投影區
                if dist > max_valid_dist:
                    continue

                patch_raw = gray_img[y:y+eff_patch_size, x:x+eff_patch_size]
                patch_enh = enhanced_img[y:y+eff_patch_size, x:x+eff_patch_size]
                patch_blur = blurred_img[y:y+eff_patch_size, x:x+eff_patch_size]

                # 執行真實物理尺度校正計算
                phys_dims = self.calculate_physical_patch_dimensions(cx, cy, patch_size=eff_patch_size)

                patches.append({
                    "grid_id": grid_id,
                    "x": x,
                    "y": y,
                    "cx": cx,
                    "cy": cy,
                    "dist_to_center": dist,
                    "patch_size": eff_patch_size,
                    "solar_lat_deg": phys_dims["solar_lat_deg"],
                    "solar_lon_deg": phys_dims["solar_lon_deg"],
                    "s0_km_per_px": phys_dims["s0_km_per_px"],
                    "width_km": phys_dims["width_km"],
                    "height_km": phys_dims["height_km"],
                    "aspect_ratio": phys_dims["aspect_ratio"],
                    "area_km2": phys_dims["area_km2"],
                    "patch_raw": patch_raw,
                    "patch_enhanced": patch_enh,
                    "patch_blurred": patch_blur
                })
                grid_id += 1

        self.patches = patches
        if patches:
            widths = [p["width_km"] for p in patches]
            heights = [p["height_km"] for p in patches]
            overlap_pct = (1.0 - step / eff_patch_size) * 100.0
            print(f"[Class 2 空間滑動切割] 成功生成 {len(patches)} 個有效方格 (尺寸: {eff_patch_size}x{eff_patch_size}, 步長: {step}px, 重疊率: {overlap_pct:.0f}%)")
            print(f"                     盤面中心基準解析度: {self.s0_km_per_px:.2f} km/px")
            print(f"                     真實物理寬度範圍: {min(widths):.1f} km ~ {max(widths):.1f} km (東西向)")
            print(f"                     真實物理長度範圍: {min(heights):.1f} km ~ {max(heights):.1f} km (南北向)")
        return patches

    def subdivide_patches_to_16px(self, low_coherence_patches: List[Dict], 
                                  gray_img: np.ndarray, 
                                  enhanced_img: np.ndarray, 
                                  blurred_img: np.ndarray, 
                                  sub_size: int = 16) -> List[Dict]:
        """
        自適應四叉樹細分機制 (Adaptive Quadtree Refinement - 更動 3):
        將第一階段中 Coherence 過低的 32x32 方格，回溯細分為 4 個 16x16 子方格 (左上、右上、左下、右下)，
        並重新計算其日心經緯度與物理尺寸，供第二階段微觀結構張量重算與拯救。
        :param low_coherence_patches: 第一階段被判定為低同調度待細分的方格清單
        :param sub_size: 細分子方格大小 (預設 16 px)
        :return: 去重後之有效 16x16 子方格清單
        """
        H, W = gray_img.shape
        max_valid_dist = self.disk_margin_ratio * self.radius
        sub_patches = []
        seen_coords = set()
        sub_grid_id = 0

        for p in low_coherence_patches:
            orig_x = p["x"]
            orig_y = p["y"]
            
            # 四向四叉樹子切割偏移量 (左上, 右上, 左下, 右下)
            sub_offsets = [
                (0, 0),
                (sub_size, 0),
                (0, sub_size),
                (sub_size, sub_size)
            ]

            for dx, dy in sub_offsets:
                sub_x = orig_x + dx
                sub_y = orig_y + dy

                # 邊界保護
                if sub_x + sub_size > W or sub_y + sub_size > H:
                    continue

                # 座標去重 (因 32px 方格彼此 16px 重疊，可能產生重合座標的 16px 子方格)
                coord_key = (sub_x, sub_y)
                if coord_key in seen_coords:
                    continue
                seen_coords.add(coord_key)

                cx = sub_x + sub_size / 2.0
                cy = sub_y + sub_size / 2.0
                dist = np.sqrt((cx - self.xc)**2 + (cy - self.yc)**2)

                # 排除日盤外或邊緣光環
                if dist > max_valid_dist:
                    continue

                patch_raw = gray_img[sub_y:sub_y+sub_size, sub_x:sub_x+sub_size]
                patch_enh = enhanced_img[sub_y:sub_y+sub_size, sub_x:sub_x+sub_size]
                patch_blur = blurred_img[sub_y:sub_y+sub_size, sub_x:sub_x+sub_size]

                phys_dims = self.calculate_physical_patch_dimensions(cx, cy, patch_size=sub_size)

                sub_patches.append({
                    "grid_id": sub_grid_id,
                    "x": sub_x,
                    "y": sub_y,
                    "cx": cx,
                    "cy": cy,
                    "dist_to_center": dist,
                    "patch_size": sub_size,
                    "solar_lat_deg": phys_dims["solar_lat_deg"],
                    "solar_lon_deg": phys_dims["solar_lon_deg"],
                    "s0_km_per_px": phys_dims["s0_km_per_px"],
                    "width_km": phys_dims["width_km"],
                    "height_km": phys_dims["height_km"],
                    "aspect_ratio": phys_dims["aspect_ratio"],
                    "area_km2": phys_dims["area_km2"],
                    "patch_raw": patch_raw,
                    "patch_enhanced": patch_enh,
                    "patch_blurred": patch_blur,
                    "is_refined": True
                })
                sub_grid_id += 1

        print(f"[Class 2 自適應細分] 已將 {len(low_coherence_patches)} 個粗方格細分為 {len(sub_patches)} 個去重後 16x16 子方格")
        return sub_patches

    def process(self, gray_img: np.ndarray, meta_dict: Optional[dict] = None):
        """
        模組二執行入口
        :return: (enhanced_img, blurred_img, (xc, yc, radius, b0_deg), patches)
        """
        xc, yc, R, b0_deg = self.calibrate_geometry(gray_img, meta_dict)
        raw_float32 = meta_dict.get("raw_float32") if meta_dict else None
        flat_img = self.correct_limb_darkening(gray_img, raw_float32=raw_float32)
        enhanced, blurred = self.apply_clahe_enhancement(flat_img)
        patches = self.generate_patches(flat_img, enhanced, blurred)
        return enhanced, blurred, (xc, yc, R, b0_deg), patches
