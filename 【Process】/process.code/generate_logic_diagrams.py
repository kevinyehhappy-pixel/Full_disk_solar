"""
generate_logic_diagrams.py
繪製 Class 1 至 Class 4 的最新架構邏輯圖 (對齊雙軌檢索、B0 球面傾角校正、45x45/32x32 雙尺度分析與三圖輸出/資訊框渲染)，
並儲存為高解析度 PNG 檔案於 instruction/ 資料夾中。
"""

import os
import matplotlib.pyplot as plt
import matplotlib.patches as patches

# 設定中文字型支援 (Windows 微軟正黑體)
plt.rcParams['font.sans-serif'] = ['Microsoft JhengHei', 'SimHei', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

_CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(os.path.dirname(_CURRENT_DIR))
_INSTRUCTION_DIR = os.path.join(_PROJECT_ROOT, "instruction")
os.makedirs(_INSTRUCTION_DIR, exist_ok=True)


def draw_flowchart(title, steps, filename, figsize=(10.0, 11.5)):
    fig, ax = plt.subplots(figsize=figsize, dpi=300)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, len(steps) * 1.45 + 1.4)
    ax.axis("off")

    # 繪製標題
    title_y = len(steps) * 1.45 + 0.75
    ax.text(5, title_y, title, ha="center", va="center",
            fontsize=13.5, fontweight="bold", color="#1A365D",
            bbox=dict(boxstyle="round,pad=0.45", facecolor="#EBF8FF", edgecolor="#3182CE", lw=1.6))

    y_pos = len(steps) * 1.45 - 0.5
    for i, step in enumerate(steps):
        name = step.get("name", "")
        desc = step.get("desc", "")
        color = step.get("color", "#EDF2F7")
        border = step.get("border", "#4A5568")
        shape = step.get("shape", "box")

        if shape == "round":
            box = patches.FancyBboxPatch((0.7, y_pos - 0.45), 8.6, 0.9,
                                         boxstyle="round,pad=0.18,rounding_size=0.38",
                                         facecolor=color, edgecolor=border, lw=1.5)
        elif shape == "diamond":
            box = patches.Polygon([[5, y_pos + 0.5], [9.1, y_pos], [5, y_pos - 0.5], [0.9, y_pos]],
                                  facecolor=color, edgecolor=border, lw=1.5)
        else:
            box = patches.FancyBboxPatch((0.7, y_pos - 0.45), 8.6, 0.9,
                                         boxstyle="round,pad=0.14,rounding_size=0.14",
                                         facecolor=color, edgecolor=border, lw=1.5)
        ax.add_patch(box)

        if desc:
            ax.text(5, y_pos + 0.17, name, ha="center", va="center", fontsize=10.5, fontweight="bold", color="#2D3748")
            ax.text(5, y_pos - 0.18, desc, ha="center", va="center", fontsize=8.6, color="#4A5568")
        else:
            ax.text(5, y_pos, name, ha="center", va="center", fontsize=10.5, fontweight="bold", color="#2D3748")

        if i < len(steps) - 1:
            ax.annotate("", xy=(5, y_pos - 0.52), xytext=(5, y_pos - 0.92),
                        arrowprops=dict(arrowstyle="<-", color="#4A5568", lw=2.0, mutation_scale=15))

        y_pos -= 1.45

    plt.tight_layout()
    out_path = os.path.join(_INSTRUCTION_DIR, filename)
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"已生成邏輯圖: {out_path}")


# ==================== Class 1 邏輯圖 ====================
steps_c1 = [
    {"name": "1. 參數初始化與快取設定", "desc": "設定時間窗 (start_time ~ end_time)、儀器 GONG、波長 6562.8 Å 與 ./fits_cache", "color": "#E6FFFA", "border": "#319795", "shape": "round"},
    {"name": "2. 本機快取優先與雙軌聯網檢索", "desc": "優先讀取 fits_cache；無快取則試 SunPy Fido，受阻時直連 NSO GONG 檔案庫下載", "color": "#EBF8FF", "border": "#3182CE"},
    {"name": "3. 全日面幾何與雲霧遮蔽過濾", "desc": "檢核影像尺寸 >= 1024x1024 (排除 ROI)，且有效盤面佔比 (data > 0) >= 20%", "color": "#FEFCBF", "border": "#D69E2E"},
    {"name": "4. 拉普拉斯銳利度評分 (_assess_clarity)", "desc": "清洗 NaN/負值並縮放至 [0, 255]，計算 Var(Laplacian) 選出最高分 Best Frame", "color": "#FEEBC8", "border": "#DD6B20"},
    {"name": "5. 數值清洗、標準化與垂直翻轉", "desc": "NaN 歸零與負值截斷 -> 線性縮放至 [0, 255] uint8 -> np.flipud 對齊北極朝上", "color": "#EBF8FF", "border": "#3182CE"},
    {"name": "6. 提取 FITS 天文中繼字典 (meta_dict)", "desc": "解析 CRPIX1/2、rsun_px、B0 傾角、clarity_score 與 SunPy Map 傳給 Class 2", "color": "#C6F6D5", "border": "#38A169", "shape": "round"}
]
draw_flowchart("Class 1: SolarSunPyIngestor 邏輯架構圖", steps_c1, "class1_logic.png")

# ==================== Class 2 邏輯圖 ====================
steps_c2 = [
    {"name": "1. 接收標準灰階影像與 FITS 中繼字典", "desc": "輸入 gray_img 與 meta_dict (含 CRPIX1/2、rsun_px、b0_deg、cdelt1)", "color": "#E6FFFA", "border": "#319795", "shape": "round"},
    {"name": "2. 雙軌日輪幾何定標 (calibrate_geometry)", "desc": "優先解析 FITS WCS (xc, yc, R, b0_deg)；若缺失則回退形態學開閉運算 + cv2.moments", "color": "#FEFCBF", "border": "#D69E2E"},
    {"name": "3. 計算盤心物理比例尺 (s0_km_per_px)", "desc": "依 IAU 太陽半徑 695,700 km / R 換算基準比例尺，輸出 geom = (xc, yc, R, b0_deg)", "color": "#C6F6D5", "border": "#38A169"},
    {"name": "4. 臨邊昏暗徑向物理模型擬合與除算 (correct_limb_darkening)", "desc": "計算餘弦視角 μ = sqrt(1-(r/R)²)，環帶中位數擬合 I_LD(μ) 並執行 I_raw / I_LD 平場除算得 flat_img", "color": "#E9D8FD", "border": "#805AD5"},
    {"name": "5. CLAHE 局部增強與高斯降噪 (apply_clahe_enhancement)", "desc": "改以平場校正後 flat_img 執行溫和 CLAHE 與 3x3 高斯平滑 (sigma=1.0)，減少邊緣偽影", "color": "#EBF8FF", "border": "#3182CE"},
    {"name": "6. 有效日面滑動重疊方格切割 (generate_patches)", "desc": "在 dist <= 0.92*R 內依尺度切割 (45px 步長 22 / 32px 步長 16)，patch_raw 改取 flat_img", "color": "#EBF8FF", "border": "#3182CE"},
    {"name": "7. B0 球面反演與真實物理尺度校正", "desc": "代入 b0_deg 換算 Stonyhurst 經緯度，並計算各區真實寬度、長度與面積 (km²)", "color": "#FEEBC8", "border": "#DD6B20", "shape": "round"}
]
draw_flowchart("Class 2: SolarDiskCalibrator 邏輯架構圖 (含徑向臨邊昏暗物理除算)", steps_c2, "class2_logic.png", figsize=(10.2, 13.0))

# ==================== Class 3 邏輯圖 ====================
steps_c3 = [
    {"name": "1. 接收影像、日輪幾何與 Calibrator", "desc": "輸入 blurred_img、geom=(xc, yc, R, b0_deg)、gray_img 與 enhanced_img", "color": "#E6FFFA", "border": "#319795", "shape": "round"},
    {"name": "2. 全圖 Sobel 偏微分梯度計算 (compute_gradients)", "desc": "對 blurred_img 一次性計算 Ix, Iy (ksize=3)，供 45px 與 32px 雙尺度共用", "color": "#EBF8FF", "border": "#3182CE"},
    {"name": "3. 雙尺度獨立方格張量構建", "desc": "分別生成 45x45 (stride=22) 與 32x32 (stride=16) 方格，求 Jxx, Jyy, Jxy", "color": "#EBF8FF", "border": "#3182CE"},
    {"name": "4. 特徵值分解與同調度門檻過濾", "desc": "求 λ1 >= λ2 算出 Coherence C 與像平面走向角 θ (正北 0°)，保留 C >= 0.025", "color": "#FEFCBF", "border": "#D69E2E"},
    {"name": "5. B0 球面經緯度與雅可比方位角反演", "desc": "換算 solar_lat, solar_lon，並經逆雅可比矩陣求真實球面方位角 surface_azimuth_deg", "color": "#FEEBC8", "border": "#DD6B20"},
    {"name": "6. 彙整雙尺度 (N, 10) 特徵矩陣輸出", "desc": "各自編排 grid_id，輸出 45px、32px 與合併 combined 特徵字典給 Class 4", "color": "#C6F6D5", "border": "#38A169", "shape": "round"}
]
draw_flowchart("Class 3: SolarStructureTensorAnalyzer 邏輯架構圖", steps_c3, "class3_logic.png")

# ==================== Class 4 邏輯圖 ====================
steps_c4 = [
    {"name": "1. 接收雙尺度特徵與增強底圖", "desc": "輸入 enhanced_img、results_dict (45px / 32px, (N, 10)) 與 geom=(xc, yc, R, b0_deg)", "color": "#E6FFFA", "border": "#319795", "shape": "round"},
    {"name": "2. 輸出雙尺度結構化數據 (export_data)", "desc": "分別寫入 *_features_45px.csv/.npy 與 *_features_32px.csv/.npy 至 process.data/", "color": "#EBF8FF", "border": "#3182CE"},
    {"name": "3. 向量線長調變與 HSV 色彩渲染 (_draw_overlay)", "desc": "過濾 C >= min_display，依線長 L 正比於 patch_size * C^0.4 與走向角 θ (HSV) 繪製線段與紅點", "color": "#FEFCBF", "border": "#D69E2E"},
    {"name": "4. 疊加定標日輪圓圈與左上角資訊框 (_draw_info_box)", "desc": "繪製綠色日輪邊界圓，並於左上角加上半透明資訊框 (尺度、向量數、R 與 B0)", "color": "#FEEBC8", "border": "#DD6B20"},
    {"name": "5. 輸出獨立疊加圖 (render_overlays)", "desc": "Unicode 安全寫入 *_overlay_32px.png 與 *_overlay_45px.png 至 process.image/", "color": "#EBF8FF", "border": "#3182CE"},
    {"name": "6. 三圖科研對照與顯示 (display_results)", "desc": "繪製 (A) Plain Disk | (B) 32px | (C) 45px 存為 *_comparison.png 並依 show_gui 顯示", "color": "#C6F6D5", "border": "#38A169", "shape": "round"}
]
draw_flowchart("Class 4: SolarResultExporter 邏輯架構圖", steps_c4, "class4_logic.png")
