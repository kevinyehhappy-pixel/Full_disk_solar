import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

target_dir = r"c:\Users\kevin\Desktop\kelvin's\Coding\whole_disk_ana\test\coherence.sample"
os.makedirs(target_dir, exist_ok=True)

def compute_coherence(img_uint8):
    patch_f = img_uint8.astype(np.float32)
    Ix = cv2.Sobel(patch_f, cv2.CV_32F, 1, 0, ksize=3)
    Iy = cv2.Sobel(patch_f, cv2.CV_32F, 0, 1, ksize=3)
    Jxx = float(np.mean(Ix**2))
    Jyy = float(np.mean(Iy**2))
    Jxy = float(np.mean(Ix * Iy))
    diff = np.sqrt((Jxx - Jyy)**2 + 4.0 * Jxy**2)
    l1 = (Jxx + Jyy + diff) / 2.0
    l2 = (Jxx + Jyy - diff) / 2.0
    C = float(((l1 - l2) / (l1 + l2 + 1e-12))**2)
    r = float(l1 / (l2 + 1e-12))
    return C, l1, l2, r

H, W = 100, 100
y, x = np.mgrid[0:H, 0:W]

def synthesize_patch(alpha, gray_mode="full", fibril_freq=0.25, angle_deg=35.0, harmonics=3, seed=42):
    """
    gray_mode:
      - 'full': 0~255 standard range (mean ~128, std ~45)
      - 'narrow_90_160': 90~160 restricted range (min 90, max 160, mean ~125, dynamic range 70)
    """
    np.random.seed(seed)
    rad = np.deg2rad(angle_deg)
    u = x * np.cos(rad) + y * np.sin(rad)
    v = -x * np.sin(rad) + y * np.cos(rad)
    
    # 1. Oriented fibrils
    fibril_pattern = np.zeros((H, W), dtype=np.float32)
    for h_idx in range(1, harmonics + 1):
        amp = 1.0 / (h_idx ** 0.8)
        phase_mod = 0.5 * np.sin(v * 0.05 * h_idx)
        fibril_pattern += amp * np.sin(2 * np.pi * fibril_freq * h_idx * v + phase_mod)
    
    fibril_pattern *= (1.0 + 0.3 * np.cos(2 * np.pi * 0.02 * u))
    fibril_pattern = cv2.GaussianBlur(fibril_pattern, (3, 3), 0)
        
    # 2. Isotropic granulation noise
    noise = np.random.randn(H, W).astype(np.float32)
    noise = cv2.GaussianBlur(noise, (3, 3), 0)
    
    # Normalize components
    fibril_norm = (fibril_pattern - np.mean(fibril_pattern)) / (np.std(fibril_pattern) + 1e-6)
    noise_norm = (noise - np.mean(noise)) / (np.std(noise) + 1e-6)
    
    combined = alpha * fibril_norm + (1.0 - alpha) * noise_norm
    norm_comb = combined / (np.std(combined) + 1e-6)

    if gray_mode == "full":
        combined_scaled = 128.0 + 45.0 * norm_comb
        img_uint8 = np.clip(combined_scaled, 0, 255).astype(np.uint8)
    elif gray_mode == "narrow_90_160":
        # Scale to strictly cover [90, 160] with linear mapping:
        # min -> 90.0, max -> 160.0
        c_min = norm_comb.min()
        c_max = norm_comb.max()
        scaled = 90.0 + (norm_comb - c_min) / (c_max - c_min + 1e-12) * 70.0
        img_uint8 = np.clip(np.round(scaled), 90, 160).astype(np.uint8)
    else:
        raise ValueError(f"Unknown gray_mode: {gray_mode}")

    return img_uint8

configs = [
    {
        'idx': 1,
        'suffix': 'c_0.000_0.025',
        'target_c': 0.012,
        'interval_name': '0 ~ 0.025',
        'structure_name': '超低同調 / 寧靜光球 (Quiet Sun / Granulation)',
        'low': 0.000, 'high': 0.025, 'seed': 101
    },
    {
        'idx': 2,
        'suffix': 'c_0.025_0.100',
        'target_c': 0.060,
        'interval_name': '0.025 ~ 0.100',
        'structure_name': '弱至中度同調 / 微弱原纖網 (Weak Chromospheric Network)',
        'low': 0.025, 'high': 0.100, 'seed': 202
    },
    {
        'idx': 3,
        'suffix': 'c_0.100_0.300',
        'target_c': 0.200,
        'interval_name': '0.100 ~ 0.300',
        'structure_name': '高度同調 / 清晰原纖束 (Distinct Fibrils / Penumbra)',
        'low': 0.100, 'high': 0.300, 'seed': 303
    },
    {
        'idx': 4,
        'suffix': 'c_0.300_0.500',
        'target_c': 0.400,
        'interval_name': '0.300 ~ 0.500',
        'structure_name': '非常高度同調 / 強剪切纖維 (Strong Shear / Filament Flank)',
        'low': 0.300, 'high': 0.500, 'seed': 404
    },
    {
        'idx': 5,
        'suffix': 'c_0.500_1.000',
        'target_c': 0.700,
        'interval_name': '0.500 ~ 1.000',
        'structure_name': '極高度同調 / 主暗條核心脊線 (Major Filament Spine)',
        'low': 0.500, 'high': 1.000, 'seed': 505
    },
]

def generate_set(gray_mode, file_prefix):
    results = []
    alphas = np.linspace(0.0, 1.0, 501)
    
    for c in configs:
        best_alpha = 0.0
        best_diff = 999.0
        best_img = None
        
        for a in alphas:
            img = synthesize_patch(a, gray_mode=gray_mode, seed=c['seed'])
            C_val, _, _, _ = compute_coherence(img)
            diff = abs(C_val - c['target_c'])
            if diff < best_diff and (c['low'] <= C_val <= c['high']):
                best_diff = diff
                best_alpha = a
                best_img = img
                
        C_val, l1, l2, r = compute_coherence(best_img)
        filename = f"{file_prefix}_{c['idx']}_{c['suffix']}.png"
        out_path = os.path.join(target_dir, filename)
        cv2.imwrite(out_path, best_img)
        
        results.append({
            'filename': filename,
            'interval_name': c['interval_name'],
            'structure_name': c['structure_name'],
            'C': C_val,
            'l1': l1,
            'l2': l2,
            'r': r,
            'alpha': best_alpha,
            'min': int(best_img.min()),
            'max': int(best_img.max()),
            'mean': float(best_img.mean()),
            'std': float(best_img.std()),
            'shape': best_img.shape,
            'path': out_path,
            'img': best_img
        })
        print(f"[{gray_mode}] Saved {filename}: C={C_val:.4f} (target={c['target_c']:.3f}), r={r:.2f}, range=[{best_img.min()}, {best_img.max()}], mean={best_img.mean():.1f}, std={best_img.std():.1f}")
    return results

print("=== 1. 產生標準全階灰階樣本 (0~255) ===")
results_full = generate_set("full", "sample")

print("\n=== 2. 產生 90~160 灰階範圍樣本 (Gray 90~160) ===")
results_90_160 = generate_set("narrow_90_160", "sample_gray90_160")

# --- 圖表 1：90~160 獨立五合一總覽圖 ---
plt.rcParams['font.sans-serif'] = ['Microsoft JhengHei', 'SimHei', 'DejaVu Sans', 'Arial']
plt.rcParams['axes.unicode_minus'] = False

fig1, axes1 = plt.subplots(1, 5, figsize=(20, 5.2), dpi=200)
for idx, res in enumerate(results_90_160):
    ax = axes1[idx]
    ax.imshow(res['img'], cmap='gray', vmin=0, vmax=255)
    ax.set_title(f"[{res['interval_name']}]\nC = {res['C']:.3f} (r = {res['r']:.2f})", fontsize=12, fontweight='bold', pad=8)
    ax.set_xlabel(f"{res['structure_name']}\nGray: [{res['min']}, {res['max']}] (Mean={res['mean']:.1f})\nDim: 100x100 px", fontsize=9)
    ax.set_xticks([0, 50, 100])
    ax.set_yticks([0, 50, 100])
    ax.tick_params(labelsize=8)

plt.suptitle("Coherence $C$ Texture Samples (Grayscale Range: 90~160)", fontsize=14, fontweight='bold', y=1.03)
plt.tight_layout()
fig1_path = os.path.join(target_dir, "coherence_samples_90_160_comparison.png")
fig1.savefig(fig1_path, bbox_inches='tight')
plt.close(fig1)
print(f"Saved: {fig1_path}")

# --- 圖表 2：全階 (0~255) vs 窄階 (90~160) 上下雙排 10 格對照圖 ---
fig2, axes2 = plt.subplots(2, 5, figsize=(22, 9.5), dpi=200)

for idx in range(5):
    res_f = results_full[idx]
    res_n = results_90_160[idx]
    
    # 上排：全階 0~255
    ax_top = axes2[0, idx]
    ax_top.imshow(res_f['img'], cmap='gray', vmin=0, vmax=255)
    ax_top.set_title(f"[{res_f['interval_name']}] Standard (0~255)\nC = {res_f['C']:.3f} | r = {res_f['r']:.2f}", fontsize=11, fontweight='bold')
    ax_top.set_xlabel(f"Gray: [{res_f['min']}, {res_f['max']}] | std={res_f['std']:.1f}\n{res_f['structure_name']}", fontsize=8.5)
    ax_top.set_xticks([0, 50, 100])
    ax_top.set_yticks([0, 50, 100])
    ax_top.tick_params(labelsize=8)
    
    # 下排：窄階 90~160
    ax_bot = axes2[1, idx]
    ax_bot.imshow(res_n['img'], cmap='gray', vmin=0, vmax=255)
    ax_bot.set_title(f"[{res_n['interval_name']}] Narrow (90~160)\nC = {res_n['C']:.3f} | r = {res_n['r']:.2f}", fontsize=11, fontweight='bold')
    ax_bot.set_xlabel(f"Gray: [{res_n['min']}, {res_n['max']}] | std={res_n['std']:.1f}\n{res_n['structure_name']}", fontsize=8.5)
    ax_bot.set_xticks([0, 50, 100])
    ax_bot.set_yticks([0, 50, 100])
    ax_bot.tick_params(labelsize=8)

# Group labels on left
fig2.text(0.01, 0.73, "Standard Grayscale\n(0 ~ 255)", fontsize=13, fontweight='bold', va='center', ha='center', rotation=90)
fig2.text(0.01, 0.28, "Narrow Grayscale\n(90 ~ 160)", fontsize=13, fontweight='bold', va='center', ha='center', rotation=90)

plt.suptitle("Coherence $C$ Dual-Scale Comparison: Full Range (0~255) vs Narrow Range (90~160)", fontsize=15, fontweight='bold', y=0.98)
plt.subplots_adjust(left=0.06, right=0.98, top=0.91, bottom=0.08, hspace=0.35, wspace=0.25)
fig2_path = os.path.join(target_dir, "coherence_samples_dual_comparison.png")
fig2.savefig(fig2_path, bbox_inches='tight')
plt.close(fig2)
print(f"Saved: {fig2_path}")

# Update README.md
readme_path = os.path.join(target_dir, "README.md")
with open(readme_path, "w", encoding="utf-8") as f:
    f.write("# Coherence 同調度範例影像集 ($100 \\times 100$ 灰階)\n\n")
    f.write("本資料夾包含依據二階結構張量（Structure Tensor）幾何定義所建立之 5 個同調度（Coherence $C$）區間範例圖檔，並提供兩種灰階動態範圍的對比組：\n")
    f.write("1. **標準全階灰階組（0~255）**：標準動態範圍，凸顯高對比原纖束與暗條。\n")
    f.write("2. **窄階灰階組（90~160）**：模擬太陽色球盤面上典型低對比/微弱起伏區域（灰階集中於 90~160 區間，動態範圍 $\\Delta I = 70$）。\n\n")
    f.write("---\n\n")
    f.write("## 一、結構張量與同調度數學定義\n\n")
    f.write("對於 $100 \\times 100$ 像素的灰階影像 $I(x, y)$，利用 Sobel 算子計算水平與垂直空間梯度：\n")
    f.write("$$\nI_x = \\frac{\\partial I}{\\partial x}, \\quad I_y = \\frac{\\partial I}{\\partial y}\n$$\n\n")
    f.write("計算二階結構張量 $\\mathbf{J}$ 之分量均值：\n")
    f.write("$$\n\\mathbf{J} = \\begin{bmatrix} J_{xx} & J_{xy} \\\\ J_{xy} & J_{yy} \\end{bmatrix} = \\begin{bmatrix} \\langle I_x^2 \\rangle & \\langle I_x I_y \\rangle \\\\ \\langle I_x I_y \\rangle & \\langle I_y^2 \\rangle \\end{bmatrix}\n$$\n\n")
    f.write("解析求得兩正交特徵值 $\\lambda_1 \\ge \\lambda_2 \\ge 0$：\n")
    f.write("$$\n\\lambda_{1, 2} = \\frac{(J_{xx} + J_{yy}) \\pm \\sqrt{(J_{xx} - J_{yy})^2 + 4 J_{xy}^2}}{2}\n$$\n\n")
    f.write("同調度 $C$ 與能量比值 $r = \\frac{\\lambda_1}{\\lambda_2}$ 定義為：\n")
    f.write("$$\nC = \\left( \\frac{\\lambda_1 - \\lambda_2}{\\lambda_1 + \\lambda_2 + \\epsilon} \\right)^2 = \\left( \\frac{r - 1}{r + 1} \\right)^2 \\quad \\in [0, 1]\n$$\n\n")
    f.write("> **數學關鍵特性**：同調度 $C$ 取決於特徵值的**比值** $r = \\lambda_1 / \\lambda_2$。當灰階動態範圍從 0~255 縮小至 90~160 時，特徵值絕對大小 $\\lambda_1, \\lambda_2$ 雖因對比度降低而等比例縮小，但只要各向異性結構比例保持一致，其同調度 $C$ 依然能夠精確落在目標區間內。\n\n")
    f.write("---\n\n")
    f.write("## 二、兩組灰階範圍之實測數據對照表\n\n")
    f.write("| 區間名稱 | 目標區間 | 組別 | 檔案名稱 | 實測 $C$ | 能量比 $r$ | 灰階 Min~Max | 平均值 (Std) | $\\lambda_1$ | $\\lambda_2$ |\n")
    f.write("| :--- | :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |\n")
    
    for idx in range(5):
        rf = results_full[idx]
        rn = results_90_160[idx]
        name = rf['interval_name']
        f_link = f"[`{rf['filename']}`](file:///{rf['path'].replace(os.sep, '/')})"
        n_link = f"[`{rn['filename']}`](file:///{rn['path'].replace(os.sep, '/')})"
        f.write(f"| **{name}** | {rf['interval_name']} | **標準 (0~255)** | {f_link} | **{rf['C']:.4f}** | **{rf['r']:.2f}** | {rf['min']} ~ {rf['max']} | {rf['mean']:.1f} ({rf['std']:.1f}) | {rf['l1']:,.1f} | {rf['l2']:,.1f} |\n")
        f.write(f"| | | **窄階 (90~160)** | {n_link} | **{rn['C']:.4f}** | **{rn['r']:.2f}** | {rn['min']} ~ {rn['max']} | {rn['mean']:.1f} ({rn['std']:.1f}) | {rn['l1']:,.1f} | {rn['l2']:,.1f} |\n")

    f.write("\n---\n\n")
    f.write("## 三、綜合視覺比對圖\n\n")
    f.write(f"1. **標準與窄階雙對照總覽圖 (10格並列)**：[`coherence_samples_dual_comparison.png`](file:///{fig2_path.replace(os.sep, '/')})\n")
    f.write(f"2. **90~160 灰階組五合一總覽圖**：[`coherence_samples_90_160_comparison.png`](file:///{fig1_path.replace(os.sep, '/')})\n")
    f.write(f"3. **原標準 0~255 灰階組總覽圖**：[`coherence_samples_comparison.png`](file:///{os.path.join(target_dir, 'coherence_samples_comparison.png').replace(os.sep, '/')})\n")

print(f"Updated README: {readme_path}")
