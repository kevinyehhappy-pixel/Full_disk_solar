"""
class3_analyze.py
模組三：結構張量分析與自適應多尺度求解引擎 (SolarStructureTensorAnalyzer)
功能：
1. 利用 Sobel 微分算子計算水平與垂直空間偏導 (Ix, Iy)。
2. 構建方格二階結構張量 (Structure Tensor)，解析求解特徵值以萃取主導走向角 (θ) 與同調度 (Coherence C)。
3. 【更動 3：自適應四叉樹細分與即時過濾機制】：
   - 第一階段 (32px 粗分析)：若 Coherence >= min_coherence 則合格保留；若過低則記錄座標。
   - 第二階段 (16px 細分重算)：將低同調度方格送回 Class 2 細分為 16x16 子方格，復用已計算之梯度重算張量。
   - 終極判定：16px 子方格若 Coherence >= min_coherence 則拯救成功；若仍過低則確認為平坦寧靜光球區，直接丟棄！
4. 換算方格中心之 Stonyhurst 日面經緯度與球面真實局部方位角。
"""

import numpy as np
import cv2
from typing import List, Dict, Tuple, Optional, Any


class SolarStructureTensorAnalyzer:
    def __init__(self, ksize: int = 3):
        """
        結構張量紋理與走向分析引擎
        :param ksize: Sobel 梯度微分卷積核大小 (預設 3)
        """
        self.ksize = ksize
        self.Ix = None
        self.Iy = None

    def compute_gradients(self, blurred_img: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        使用 Sobel 算子計算空間一階偏導數 Ix 與 Iy
        """
        img_f = blurred_img.astype(np.float32)
        self.Ix = cv2.Sobel(img_f, cv2.CV_32F, 1, 0, ksize=self.ksize)
        self.Iy = cv2.Sobel(img_f, cv2.CV_32F, 0, 1, ksize=self.ksize)
        return self.Ix, self.Iy

    def project_solar_coordinates(self, cx: float, cy: float, 
<<<<<<< HEAD
                                  xc: float, yc: float, R: float) -> Tuple[float, float]:
        """
        幾何正交投影：將像平面座標 (cx, cy) 換算為近似之 Stonyhurst 日面緯度與經度
        :return: (lat_deg, lon_deg) 單位為度 [-90, +90]
        """
        norm_x = (cx - xc) / R
        norm_y = (cy - yc) / R
        
        # 緯度：由於像平面 Y 軸朝下，太陽北半球對應 -norm_y
        lat_rad = np.arcsin(np.clip(-norm_y, -1.0, 1.0))
        lat_deg = float(np.rad2deg(lat_rad))
        
        # 經度：隨緯度餘弦縮減投影
        cos_lat = np.cos(lat_rad)
        lon_ratio = np.clip(norm_x / (cos_lat + 1e-6), -1.0, 1.0)
        lon_deg = float(np.rad2deg(np.arcsin(lon_ratio)))
        
        return lat_deg, lon_deg

    def _compute_patch_tensor(self, p: Dict, xc: float, yc: float, R: float) -> Tuple[float, ...]:
=======
                                  xc: float, yc: float, R: float,
                                  b0_deg: float = 0.0) -> Tuple[float, float]:
        """
        日面天文球面正交反演 (Stonyhurst Heliographic Coordinates):
        嚴格納入觀測者日面緯度 B0 角修正，精確界定日面真實赤道與南北半球。
        :param b0_deg: 觀測者日面緯度 (度，源自 FITS 中繼資料)
        :return: (lat_deg, lon_deg) 單位為度 [-90, +90]
        """
        norm_x = (cx - xc) / R
        norm_y = -(cy - yc) / R  # 像平面 Y 軸朝下，轉為朝北為正 (+norm_y)
        
        r_n = np.sqrt(norm_x**2 + norm_y**2)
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

        lat_deg = float(np.rad2deg(lat_rad))
        lon_deg = float(np.rad2deg(lon_rad))
        return lat_deg, lon_deg

    def _compute_patch_tensor(self, p: Dict, xc: float, yc: float, R: float, 
                              b0_deg: float = 0.0) -> Tuple[float, ...]:
>>>>>>> 531c4a0ef49a08eaf3a1ab4c92f9e5374978bff7
        """
        對單一方格執行結構張量求解與經緯度換算
        """
        x = p["x"]
        y = p["y"]
        cx = p["cx"]
        cy = p["cy"]
        psize = p["patch_size"]
        patch_raw = p["patch_raw"]

        # 擷取該方格對應之 Sobel 梯度區域
        p_Ix = self.Ix[y:y+psize, x:x+psize]
        p_Iy = self.Iy[y:y+psize, x:x+psize]

        # (1) 原始平均亮度
        mean_intensity = float(np.mean(patch_raw))

        # (2) 構建二階結構張量元素 (空間加權均值)
        Jxx = float(np.mean(p_Ix ** 2))
        Jyy = float(np.mean(p_Iy ** 2))
        Jxy = float(np.mean(p_Ix * p_Iy))

        # (3) 解析求解特徵值 lambda1, lambda2 (l1 >= l2 >= 0)
        diff = np.sqrt((Jxx - Jyy)**2 + 4.0 * (Jxy**2))
        l1 = (Jxx + Jyy + diff) / 2.0
        l2 = (Jxx + Jyy - diff) / 2.0

        # (4) 計算各向異性同調度 (Coherence C)
        eps = 1e-12
        coherence = float(((l1 - l2) / (l1 + l2 + eps)) ** 2)

<<<<<<< HEAD
        # (5) 主導切線走向角 (垂直於梯度最大變化方向，轉為切向角度 [0, 180))
        theta_rad = 0.5 * np.arctan2(2.0 * Jxy, Jxx - Jyy) + np.pi / 2.0
        theta_deg = float(np.rad2deg(theta_rad) % 180.0)

        # (6) 換算日面經緯度與真實球面方位角
        lat_deg, lon_deg = self.project_solar_coordinates(cx, cy, xc, yc, R)
        surface_azimuth_deg = self.image_angle_to_surface_azimuth(theta_deg, lat_deg, lon_deg)

        return cx, cy, float(psize), mean_intensity, theta_deg, coherence, lat_deg, lon_deg, surface_azimuth_deg

    def analyze(self, blurred_img: np.ndarray, patches: List[Dict], 
=======
        # (5) 主導切線走向角 (以正北方為 0°，順時針向東為 90°，區間 [0, 180))
        theta_rad = 0.5 * np.arctan2(2.0 * Jxy, Jxx - Jyy)
        theta_deg = float(np.rad2deg(theta_rad) % 180.0)

        # (6) 換算日面經緯度與真實球面方位角 (嚴格代入 B0 角修正)
        lat_deg, lon_deg = self.project_solar_coordinates(cx, cy, xc, yc, R, b0_deg=b0_deg)
        surface_azimuth_deg = self.image_angle_to_surface_azimuth(theta_deg, lat_deg, lon_deg, b0_deg=b0_deg)

        return cx, cy, float(psize), mean_intensity, theta_deg, coherence, lat_deg, lon_deg, surface_azimuth_deg

    def analyze(self, blurred_img: np.ndarray,
>>>>>>> 531c4a0ef49a08eaf3a1ab4c92f9e5374978bff7
                geom: Tuple[float, float, float],
                calibrator: Optional[Any] = None,
                gray_img: Optional[np.ndarray] = None,
                enhanced_img: Optional[np.ndarray] = None,
<<<<<<< HEAD
                min_coherence: float = 0.025,
                enable_refinement: bool = True) -> np.ndarray:
        """
        對所有有效方格執行自適應多尺度結構張量求解與動態過濾 (更動 3)
        :param blurred_img: 經 CLAHE 與高斯平滑之影像
        :param patches: Class 2 劃分之有效方格清單 (32px 重疊方格)
        :param geom: 日輪幾何參數 (xc, yc, R)
        :param calibrator: SolarDiskCalibrator 實例 (供自適應四叉樹 16px 細分回溯)
        :param gray_img: 原始灰階影像 (供細分子方格裁切)
        :param enhanced_img: CLAHE 增強影像
        :param min_coherence: 同調度合格門檻 (預設 0.025)
        :param enable_refinement: 是否啟用 16px 自適應細分重算機制
        :return: (N, 10) 結構化多尺度數值特徵矩陣
        """
        xc, yc, R = geom
        self.compute_gradients(blurred_img)

        coarse_results = []
        low_coherence_patches = []

        # ---------------------------------------------------------
        # 第一階段：粗尺度 32px 方格張量求解 (50% 滑動重疊)
        # ---------------------------------------------------------
        for p in patches:
            cx, cy, psize, mean_i, th, coh, lat, lon, az = self._compute_patch_tensor(p, xc, yc, R)
            if coh >= min_coherence:
                coarse_results.append([
                    0.0,  # 稍後統一指派 grid_id
                    cx, cy, psize, mean_i, th, coh, lat, lon, az
                ])
            else:
                # 記錄低同調度方格，準備回溯細分
                low_coherence_patches.append(p)

        print(f"[Class 3 第一階段: 32px 粗分析] 總方格: {len(patches)} 筆 | 合格保留: {len(coarse_results)} 筆 | 低同調待細分: {len(low_coherence_patches)} 筆")

        # ---------------------------------------------------------
        # 第二階段：自適應四叉樹 16px 細分與重算拯救機制
        # ---------------------------------------------------------
        refined_results = []
        if enable_refinement and calibrator is not None and low_coherence_patches and gray_img is not None:
            print(f"[Class 3 第二階段: 16px 自適應細分] 回溯 Class 2 進行 16px 縮小切割與重算...")
            sub_patches = calibrator.subdivide_patches_to_16px(
                low_coherence_patches, gray_img, enhanced_img, blurred_img, sub_size=16
            )

            rescued_count = 0
            discarded_count = 0

            # 直接復用第一階段已計算好的 self.Ix, self.Iy 梯度矩陣，極速求解！
            for sp in sub_patches:
                cx, cy, psize, mean_i, th, coh, lat, lon, az = self._compute_patch_tensor(sp, xc, yc, R)
                if coh >= min_coherence:
                    refined_results.append([
                        0.0,
                        cx, cy, psize, mean_i, th, coh, lat, lon, az
                    ])
                    rescued_count += 1
                else:
                    # 確認為平坦無結構的寧靜區或噪訊，終極丟棄！
                    discarded_count += 1

            print(f"[Class 3 自適應細分結果] 16px 子方格: {len(sub_patches)} 筆 | 成功拯救: {rescued_count} 筆 | 確認平坦捨棄: {discarded_count} 筆")

        # ---------------------------------------------------------
        # 第三階段：彙整合併多尺度特徵並重新指派唯一 grid_id
        # ---------------------------------------------------------
        all_features = coarse_results + refined_results
        for idx, row in enumerate(all_features):
            row[0] = float(idx)

        results_arr = np.array(all_features, dtype=np.float64) if all_features else np.empty((0, 10), dtype=np.float64)
        print(f"[Class 3 多尺度特徵彙整] 最終保留有效特徵: {len(results_arr)} 筆 (32px 主特徵: {len(coarse_results)}, 16px 拯救特徵: {len(refined_results)})")
        return results_arr

    @staticmethod
    def image_angle_to_surface_azimuth(
        theta_deg: float, lat_deg: float, lon_deg: float
    ) -> float:
        """
        將影像平面角轉為球面局部方位角，正北為 0°、往東為正。
        影像座標採 x 向右、y 向下；球面採目前正交投影模型。
        日面邊緣處投影不可逆，回傳 NaN。
        """
        theta_rad, lat_rad, lon_rad = np.deg2rad(
            [theta_deg, lat_deg, lon_deg]
        )
        cos_lat = np.cos(lat_rad)
        cos_lon = np.cos(lon_rad)
=======
                patch_sizes: List[int] = [45, 32],
                strides: Optional[Dict[int, int]] = None,
                min_coherence: float = 0.025,
                patches: Optional[List[Dict]] = None,
                enable_refinement: bool = False) -> Tuple[np.ndarray, Dict[Any, np.ndarray]]:
        """
        對指定之方格尺寸 (預設直接分析 45x45 與 32x32 兩種大小，不進行粗細自適應拯救) 執行結構張量求解與過濾
        :param blurred_img: 經 CLAHE 與高斯平滑之影像
        :param geom: 日輪幾何參數 (xc, yc, R)
        :param calibrator: SolarDiskCalibrator 實例 (用於生成 45px 與 32px 方格清單)
        :param gray_img: 原始灰階影像
        :param enhanced_img: CLAHE 增強影像
        :param patch_sizes: 欲直接分析之方格尺寸清單 (預設 [45, 32])
        :param strides: 各方格尺寸對應之滑動步長字典 (預設 45->22, 32->16)
        :param min_coherence: 同調度合格門檻 (預設 0.025)
        :param patches: 若僅傳入單一預設方格清單時之相容參數
        :return: (results_combined, results_by_size 字典)
        """
        if len(geom) >= 4:
            xc, yc, R, b0_deg = geom[:4]
        else:
            xc, yc, R = geom[:3]
            b0_deg = getattr(calibrator, "b0_deg", 0.0) if calibrator is not None else 0.0

        self.compute_gradients(blurred_img)

        results_by_size: Dict[Any, np.ndarray] = {}
        all_combined_list = []

        if strides is None:
            strides = {45: 22, 32: 16}

        # ---------------------------------------------------------
        # 遍歷指定之各方格尺度 (45x45 與 32x32) 分別進行獨立張量分析
        # ---------------------------------------------------------
        for psize in patch_sizes:
            # 取得該尺度的方格清單
            if calibrator is not None and gray_img is not None and enhanced_img is not None:
                step = strides.get(psize, max(1, int(round(psize * 0.5))))
                cur_patches = calibrator.generate_patches(
                    gray_img=gray_img,
                    enhanced_img=enhanced_img,
                    blurred_img=blurred_img,
                    stride=step,
                    patch_size=psize
                )
            elif patches is not None:
                # 若為外部傳入之單一 patches 清單，僅分析與該尺度相符或全部
                cur_patches = [p for p in patches if p.get("patch_size", 32) == psize]
                if not cur_patches and psize == 32:
                    cur_patches = patches
            else:
                cur_patches = []

            size_rows = []
            for p in cur_patches:
                cx, cy, actual_psize, mean_i, th, coh, lat, lon, az = self._compute_patch_tensor(
                    p, xc, yc, R, b0_deg=b0_deg
                )
                if coh >= min_coherence:
                    size_rows.append([
                        0.0,  # 稍後統一指派 grid_id
                        cx, cy, actual_psize, mean_i, th, coh, lat, lon, az
                    ])

            # 指派該尺度內部的 grid_id
            for idx, row in enumerate(size_rows):
                row[0] = float(idx)

            arr = np.array(size_rows, dtype=np.float64) if size_rows else np.empty((0, 10), dtype=np.float64)
            results_by_size[psize] = arr
            print(f"[Class 3 尺度分析: {psize}x{psize}] 總方格: {len(cur_patches)} 筆 | 合格保留: {len(arr)} 筆 (Coherence >= {min_coherence})")

            # 加入合併清單
            for row in size_rows:
                all_combined_list.append(list(row))

        # ---------------------------------------------------------
        # 彙整兩者合併之多尺度矩陣，重新編排全域唯一 grid_id
        # ---------------------------------------------------------
        for idx, row in enumerate(all_combined_list):
            row[0] = float(idx)

        results_combined = np.array(all_combined_list, dtype=np.float64) if all_combined_list else np.empty((0, 10), dtype=np.float64)
        results_by_size["combined"] = results_combined
        self.results_by_size = results_by_size

        count_45 = len(results_by_size.get(45, []))
        count_32 = len(results_by_size.get(32, []))
        print(f"[Class 3 雙尺度特徵彙整] 最終保留特徵: {len(results_combined)} 筆 (45px 特徵: {count_45}, 32px 特徵: {count_32})")

        return results_combined, results_by_size

    @staticmethod
    def image_angle_to_surface_azimuth(
        theta_deg: float, lat_deg: float, lon_deg: float, b0_deg: float = 0.0
    ) -> float:
        """
        將像平面走向角 (正北為 0°、往東為 90°) 轉為日面真實球面局部方位角 (正北為 0°、往東為 90°)。
        嚴格代入觀測者日面緯度 B0 角進行正交球面微分雅可比反演。
        日面邊緣處投影不可逆時，回傳 NaN。
        """
        theta_rad, lat_rad, lon_rad, b0_rad = np.deg2rad(
            [theta_deg, lat_deg, lon_deg, b0_deg]
        )
        cos_lat = np.cos(lat_rad)
        cos_lon = np.cos(lon_rad)
        sin_lat = np.sin(lat_rad)
        sin_lon = np.sin(lon_rad)
        sin_b0 = np.sin(b0_rad)
        cos_b0 = np.cos(b0_rad)
>>>>>>> 531c4a0ef49a08eaf3a1ab4c92f9e5374978bff7

        if abs(cos_lat * cos_lon) < 1e-6:
            return float("nan")

<<<<<<< HEAD
        dx = np.cos(theta_rad)
        dy = np.sin(theta_rad)
        east = (dx - np.tan(lat_rad) * np.sin(lon_rad) * dy) / cos_lon
        north = -dy / cos_lat
        azimuth_deg = float(np.rad2deg(np.arctan2(east, north)) % 180.0)
=======
        # 像平面走向切線分量 (正北向上 dy=-1, dx=0; 向東向右 dy=0, dx=1)
        dx = np.sin(theta_rad)
        dy = -np.cos(theta_rad)

        # 投影微分雅可比矩陣 J = [dx_n/dlon, dx_n/dlat; dy_n/dlon, dy_n/dlat]
        # x_n = cos_lat * sin_lon
        # y_n = -(sin_lat * cos_b0 - cos_lat * sin_b0 * cos_lon) (因像平面 Y 軸朝下)
        j11 = cos_lat * cos_lon
        j12 = -sin_lat * sin_lon
        j21 = -cos_lat * sin_b0 * sin_lon
        j22 = -(cos_lat * cos_b0 + sin_lat * sin_b0 * cos_lon)

        det = j11 * j22 - j12 * j21
        if abs(det) < 1e-7:
            return float("nan")

        # 逆雅可比矩陣求解球面經緯增量 [dlon; dlat]
        dlon = (j22 * dx - j12 * dy) / det
        dlat = (-j21 * dx + j11 * dy) / det

        # 太陽表面真實局部物理位移 (東向 ds_east, 北向 ds_north)
        ds_east = cos_lat * dlon
        ds_north = dlat

        azimuth_deg = float(np.rad2deg(np.arctan2(ds_east, ds_north)) % 180.0)
>>>>>>> 531c4a0ef49a08eaf3a1ab4c92f9e5374978bff7
        return 0.0 if np.isclose(azimuth_deg, 180.0, atol=1e-10) else azimuth_deg
