"""
generate_sobel_steps.py
針對 test/sobel/sample.jpg 進行中央正方形裁切後，
說明 Sobel 梯度與 Class 3 結構張量運算過程，並輸出六張步驟影像至 test/sobel/：
1. 1_original_raw.png              : sample.jpg 原始灰階正方形影像
2. 2_sobel_x_horizontal.png        : 經水平梯度處理 (Sobel X, Ix, ksize=3)
3. 3_sobel_y_vertical.png          : 經鉛直梯度處理 (Sobel Y, Iy, ksize=3)
4. 4_sobel_combined_magnitude.png  : 水平與鉛直梯度疊加後影像 (sqrt(Ix^2 + Iy^2))
5. 5_sobel_tensor_orientation.png  : 以 combine 為底圖，於影像中央大大繪製結構張量計算後之主導方向
6. 6_sobel_coherence_eigenvectors.png: 以 combine 為底圖，繪製相關性 (Coherence) 計算中與方向平行 (λ2) 與垂直 (λ1) 兩個正交向量
"""

import os
import sys
import cv2
import numpy as np

_CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(os.path.dirname(_CURRENT_DIR))
_PROCESS_CODE_DIR = os.path.join(_PROJECT_ROOT, "【Process】", "process.code")
if _PROCESS_CODE_DIR not in sys.path:
    sys.path.insert(0, _PROCESS_CODE_DIR)

from class3_analyze import SolarStructureTensorAnalyzer


def center_crop_square(img: np.ndarray) -> np.ndarray:
    """將輸入影像從中央裁切為正方形"""
    h, w = img.shape[:2]
    side = min(h, w)
    y0 = (h - side) // 2
    x0 = (w - side) // 2
    return img[y0:y0 + side, x0:x0 + side]


def to_vis_uint8(arr: np.ndarray) -> np.ndarray:
    """將梯度強度影像轉換為清晰可視化之 uint8 [0, 255]"""
    return np.clip(np.abs(arr), 0, 255).astype(np.uint8)


def compute_global_structure_tensor(Ix: np.ndarray, Iy: np.ndarray):
    """比照 Class 3 結構張量公式計算整張正方形區域之 (theta_rad, theta_deg, l1, l2, coherence)"""
    Jxx = float(np.mean(Ix ** 2))
    Jyy = float(np.mean(Iy ** 2))
    Jxy = float(np.mean(Ix * Iy))

    diff = float(np.sqrt((Jxx - Jyy) ** 2 + 4.0 * (Jxy ** 2)))
    l1 = (Jxx + Jyy + diff) / 2.0
    l2 = (Jxx + Jyy - diff) / 2.0
    coherence = float(((l1 - l2) / (l1 + l2 + 1e-12)) ** 2)

    theta_rad = float(0.5 * np.arctan2(2.0 * Jxy, Jxx - Jyy))
    theta_deg = float(np.rad2deg(theta_rad) % 180.0)
    return theta_rad, theta_deg, l1, l2, coherence


def draw_center_orientation(combine_gray: np.ndarray, theta_rad: float) -> np.ndarray:
    """第 5 張：在 combine 底圖中央大大繪製張量計算後的主導方向"""
    vis = cv2.cvtColor(combine_gray, cv2.COLOR_GRAY2BGR)
    h, w = vis.shape[:2]
    cx, cy = w // 2, h // 2

    # Class 3 座標約定：正北 (上) 為 0°，順時針向東 (右) 為 90°
    dx = np.sin(theta_rad)
    dy = -np.cos(theta_rad)
    half_len = 0.36 * min(h, w)

    pt1 = (int(round(cx - half_len * dx)), int(round(cy - half_len * dy)))
    pt2 = (int(round(cx + half_len * dx)), int(round(cy + half_len * dy)))

    # 繪製雙向直線主導方向線與中心圓點
    cv2.line(vis, pt1, pt2, (0, 255, 255), 4, cv2.LINE_AA)
    cv2.circle(vis, (cx, cy), 5, (0, 0, 255), -1, cv2.LINE_AA)
    return vis


def draw_coherence_vectors(combine_gray: np.ndarray, theta_rad: float, l1: float, l2: float,
                           par_color: tuple = (0, 255, 0),
                           perp_color: tuple = (0, 140, 255),
                           line_thick: int = 3) -> np.ndarray:
    """在 combine 底圖上繪製相關性計算中與方向平行 (λ2) 與垂直 (λ1) 的兩個正交向量（以直線長度表示大小）"""
    vis = cv2.cvtColor(combine_gray, cv2.COLOR_GRAY2BGR)
    h, w = vis.shape[:2]
    cx, cy = w // 2, h // 2

    # 與方向平行之切線單位向量 (對應最小特徵值 λ2)
    dx_par = np.sin(theta_rad)
    dy_par = -np.cos(theta_rad)

    # 與方向垂直之最大梯度單位向量 (對應最大特徵值 λ1)
    dx_perp = np.cos(theta_rad)
    dy_perp = np.sin(theta_rad)

    max_len = 0.36 * min(h, w)
    ratio = float(np.sqrt(max(l2, 0.0) / max(l1, 1e-12)))
    len_perp = max_len
    len_par = max_len * ratio

    # 1. 繪製平行方向直線 (λ2)
    pt_par_pos = (int(round(cx + len_par * dx_par)), int(round(cy + len_par * dy_par)))
    pt_par_neg = (int(round(cx - len_par * dx_par)), int(round(cy - len_par * dy_par)))
    cv2.line(vis, pt_par_neg, pt_par_pos, par_color, line_thick, cv2.LINE_AA)

    # 2. 繪製垂直方向直線 (λ1)
    pt_perp_pos = (int(round(cx + len_perp * dx_perp)), int(round(cy + len_perp * dy_perp)))
    pt_perp_neg = (int(round(cx - len_perp * dx_perp)), int(round(cy - len_perp * dy_perp)))
    cv2.line(vis, pt_perp_neg, pt_perp_pos, perp_color, line_thick, cv2.LINE_AA)

    # 中心圓點與簡潔向量標籤
    cv2.circle(vis, (cx, cy), 4, (255, 255, 255), -1, cv2.LINE_AA)
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(vis, "L2 (parallel)", (min(w - 95, pt_par_pos[0] + 6), max(16, pt_par_pos[1])),
                font, 0.40, par_color, 1, cv2.LINE_AA)
    cv2.putText(vis, "L1 (perp)", (min(w - 75, pt_perp_pos[0] - 25), min(h - 8, pt_perp_pos[1] + 16)),
                font, 0.40, perp_color, 1, cv2.LINE_AA)
    return vis


def synthesize_coherence_patch(side: int = 204, target_c: float = 0.5,
                               angle_deg: float = 35.0, seed: int = 505) -> np.ndarray:
    """參考 test/coherence.sample/generate_coherence_samples.py 合成指定同調度 C=0.5 的纖維紋理影像"""
    y, x = np.mgrid[0:side, 0:side]
    rad = np.deg2rad(angle_deg)
    u = x * np.cos(rad) + y * np.sin(rad)
    v = -x * np.sin(rad) + y * np.cos(rad)

    fibril_pattern = np.zeros((side, side), dtype=np.float32)
    for h_idx in range(1, 4):
        amp = 1.0 / (h_idx ** 0.8)
        phase_mod = 0.5 * np.sin(v * 0.05 * h_idx)
        fibril_pattern += amp * np.sin(2 * np.pi * 0.25 * h_idx * v + phase_mod)
    fibril_pattern *= (1.0 + 0.3 * np.cos(2 * np.pi * 0.02 * u))
    fibril_pattern = cv2.GaussianBlur(fibril_pattern, (3, 3), 0)

    rng = np.random.default_rng(seed)
    noise = rng.standard_normal((side, side)).astype(np.float32)
    noise = cv2.GaussianBlur(noise, (3, 3), 0)

    fibril_norm = (fibril_pattern - np.mean(fibril_pattern)) / (np.std(fibril_pattern) + 1e-6)
    noise_norm = (noise - np.mean(noise)) / (np.std(noise) + 1e-6)

    best_img = None
    best_diff = float("inf")
    analyzer = SolarStructureTensorAnalyzer(ksize=3)

    for alpha in np.linspace(0.0, 1.0, 401):
        combined = alpha * fibril_norm + (1.0 - alpha) * noise_norm
        norm_comb = combined / (np.std(combined) + 1e-6)
        img_u8 = np.clip(128.0 + 45.0 * norm_comb, 0, 255).astype(np.uint8)
        Ix, Iy = analyzer.compute_gradients(img_u8)
        _, _, _, _, c_val = compute_global_structure_tensor(Ix, Iy)
        diff = abs(c_val - target_c)
        if diff < best_diff:
            best_diff = diff
            best_img = img_u8

    return best_img


def main():
    src_path = os.path.join(_CURRENT_DIR, "sample.jpg")
    if not os.path.exists(src_path):
        raise FileNotFoundError(f"找不到輸入影像: {src_path}")

    img_gray = cv2.imread(src_path, cv2.IMREAD_GRAYSCALE)
    if img_gray is None:
        raise RuntimeError(f"無法讀取影像: {src_path}")

    square_gray = center_crop_square(img_gray)
    side = square_gray.shape[0]

    # 使用與 Class 3 相同的 Sobel 算子 (ksize=3)
    analyzer = SolarStructureTensorAnalyzer(ksize=3)
    Ix, Iy = analyzer.compute_gradients(square_gray)
    grad_mag = np.hypot(Ix, Iy)
    combine_gray = to_vis_uint8(grad_mag)

    theta_rad, theta_deg, l1, l2, coherence = compute_global_structure_tensor(Ix, Iy)
    print(f"[結構張量] theta={theta_deg:.2f}°, l1={l1:.1f}, l2={l2:.1f}, coherence={coherence:.4f}")

    # 第 7 張：參考 coherence.sample 設計 C=0.5 影像並以 combine 為底圖繪製平行 (藍) 與鉛直 (紅) 直線向量
    c05_patch = synthesize_coherence_patch(side=side, target_c=0.5, angle_deg=35.0, seed=505)
    Ix_c05, Iy_c05 = analyzer.compute_gradients(c05_patch)
    combine_c05 = to_vis_uint8(np.hypot(Ix_c05, Iy_c05))
    th_c05, th_deg_c05, l1_c05, l2_c05, c_c05 = compute_global_structure_tensor(Ix_c05, Iy_c05)
    print(f"[C=0.5 範例] theta={th_deg_c05:.2f}°, l1={l1_c05:.1f}, l2={l2_c05:.1f}, coherence={c_c05:.4f}")
    img_7 = draw_coherence_vectors(
        combine_c05, th_c05, l1_c05, l2_c05,
        par_color=(255, 40, 0),    # 顯眼藍色 (BGR)
        perp_color=(0, 0, 240),    # 顯眼紅色 (BGR)
        line_thick=4,
    )

    outputs = [
        ("1_original_raw.png", square_gray),
        ("2_sobel_x_horizontal.png", to_vis_uint8(Ix)),
        ("3_sobel_y_vertical.png", to_vis_uint8(Iy)),
        ("4_sobel_combined_magnitude.png", combine_gray),
        ("5_sobel_tensor_orientation.png", draw_center_orientation(combine_gray, theta_rad)),
        ("6_sobel_coherence_eigenvectors.png", draw_coherence_vectors(combine_gray, theta_rad, l1, l2)),
        ("7_sobel_sample_c0.5.png", img_7),
    ]

    for fname, img_out in outputs:
        out_path = os.path.join(_CURRENT_DIR, fname)
        if not cv2.imwrite(out_path, img_out):
            raise RuntimeError(f"無法寫入影像: {out_path}")
        print(f"[完成] {out_path} (尺寸: {img_out.shape})")

    print(f"\n全部完成！已以 sample.jpg ({side}x{side}) 輸出 6 張影像至: {_CURRENT_DIR}")


if __name__ == "__main__":
    main()
