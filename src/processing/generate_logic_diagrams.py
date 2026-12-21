"""
generate_logic_diagrams.py
繪製【Process】完整端到端流程圖 (process_logic.png) 與 Class 1 至 Class 4 個別邏輯架構圖
(對齊雙軌檢索、北極朝上 raw_float32 保留、float32 徑向臨邊昏暗物理模型擬合與除算、
B0 球面傾角校正、45x45/32x32 雙尺度結構張量分析、三圖輸出與 Google Drive 自動雲端同步)，
並儲存為高解析度 300 DPI PNG 檔案於 instruction/ 資料夾中。
"""

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches

# 設定中文字型支援 (Windows 微軟正黑體)
plt.rcParams["font.sans-serif"] = ["Microsoft JhengHei", "SimHei", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

_CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(os.path.dirname(_CURRENT_DIR))
_INSTRUCTION_DIR = os.path.join(_PROJECT_ROOT, "docs", "instruction")
os.makedirs(_INSTRUCTION_DIR, exist_ok=True)


def draw_flowchart(title, steps, filename, figsize=(10.6, 11.8)):
    """繪製單一 Class 的垂直邏輯流程圖 (支援多行說明與重點步驟強調，無文字裁切重疊)。"""
    gap = 0.50
    step_heights = []
    for step in steps:
        desc = step.get("desc", "")
        n_lines = desc.count("\n") + 1 if desc else 0
        if n_lines >= 2:
            step_heights.append(1.26)
        elif n_lines == 1:
            step_heights.append(0.96)
        else:
            step_heights.append(0.76)

    total_boxes_h = sum(step_heights) + gap * (len(steps) - 1)
    top_margin = 1.65
    bottom_margin = 0.55
    total_h = total_boxes_h + top_margin + bottom_margin

    fig, ax = plt.subplots(figsize=figsize, dpi=300)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")
    ax.set_xlim(0, 10.6)
    ax.set_ylim(0, total_h)
    ax.axis("off")

    # 標題橫幅
    title_y = total_h - 0.78
    ax.text(
        5.3, title_y, title, ha="center", va="center",
        fontsize=13.0, fontweight="bold", color="#0F2942",
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#EBF8FF", edgecolor="#2B6CB0", lw=1.7),
    )

    cur_top = total_h - top_margin
    for i, (step, h) in enumerate(zip(steps, step_heights)):
        y_center = cur_top - h / 2.0
        y_bottom = cur_top - h
        name = step.get("name", "")
        desc = step.get("desc", "")
        color = step.get("color", "#EDF2F7")
        border = step.get("border", "#4A5568")
        shape = step.get("shape", "box")
        highlight = step.get("highlight", False)
        lw = 2.2 if highlight else 1.5

        if shape == "round":
            box = patches.FancyBboxPatch(
                (0.55, y_bottom), 9.5, h,
                boxstyle="round,pad=0.06,rounding_size=0.32",
                facecolor=color, edgecolor=border, lw=lw,
            )
        elif shape == "diamond":
            box = patches.Polygon(
                [[5.3, cur_top], [9.8, y_center], [5.3, y_bottom], [0.8, y_center]],
                facecolor=color, edgecolor=border, lw=lw,
            )
        else:
            box = patches.FancyBboxPatch(
                (0.55, y_bottom), 9.5, h,
                boxstyle="round,pad=0.06,rounding_size=0.14",
                facecolor=color, edgecolor=border, lw=lw,
            )
        ax.add_patch(box)

        if desc:
            n_lines = desc.count("\n") + 1
            if n_lines >= 2:
                ax.text(
                    5.3, y_center + h * 0.27, name,
                    ha="center", va="center", fontsize=10.3, fontweight="bold",
                    color="#4C1D95" if highlight else "#1A202C",
                )
                ax.text(
                    5.3, y_center - h * 0.14, desc,
                    ha="center", va="center", fontsize=8.4, color="#2D3748",
                    linespacing=1.35,
                )
            else:
                ax.text(
                    5.3, y_center + h * 0.19, name,
                    ha="center", va="center", fontsize=10.3, fontweight="bold",
                    color="#1A202C",
                )
                ax.text(
                    5.3, y_center - h * 0.19, desc,
                    ha="center", va="center", fontsize=8.5, color="#4A5568",
                )
        else:
            ax.text(
                5.3, y_center, name,
                ha="center", va="center", fontsize=10.3, fontweight="bold", color="#1A202C",
            )

        if i < len(steps) - 1:
            arrow_top = y_bottom - 0.06
            arrow_bot = y_bottom - gap + 0.06
            ax.annotate(
                "", xy=(5.3, arrow_bot), xytext=(5.3, arrow_top),
                arrowprops=dict(arrowstyle="-|>", color="#4A5568", lw=1.8, mutation_scale=14),
            )

        cur_top = y_bottom - gap

    plt.tight_layout(pad=0.3)
    out_path = os.path.join(_INSTRUCTION_DIR, filename)
    plt.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)
    print(f"已生成邏輯圖: {out_path}")


def _draw_stage_card(ax, x, y, w, h, stage_label, subtitle, header_color, fill_color, border_color, steps):
    """在完整 Process 流程圖中繪製單一階段卡片與內部子步驟。"""
    # 外框容器
    container = patches.FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.0,rounding_size=0.9",
        facecolor=fill_color, edgecolor=border_color, lw=1.7, zorder=1,
    )
    ax.add_patch(container)

    # 頂部階段色條
    header_h = 3.15
    header_box = patches.FancyBboxPatch(
        (x + 0.25, y + h - header_h - 0.25), w - 0.50, header_h,
        boxstyle="round,pad=0.0,rounding_size=0.65",
        facecolor=header_color, edgecolor=header_color, lw=0.8, zorder=2,
    )
    ax.add_patch(header_box)
    ax.text(
        x + w / 2.0, y + h - 1.15, stage_label,
        ha="center", va="center", fontsize=10.8, fontweight="bold", color="#FFFFFF", zorder=3,
    )
    ax.text(
        x + w / 2.0, y + h - 2.45, subtitle,
        ha="center", va="center", fontsize=8.3, color="#E2E8F0", zorder=3,
    )

    # 計算子步驟配置
    inner_top = y + h - header_h - 0.85
    inner_bottom = y + 0.65
    avail_h = inner_top - inner_bottom
    n = len(steps)
    gap_y = 0.72
    weights = [s.get("weight", 1.0) for s in steps]
    total_w = sum(weights)
    usable_h = avail_h - gap_y * (n - 1)

    box_x = x + 0.85
    box_w = w - 1.70
    cur_top = inner_top

    for idx, step in enumerate(steps):
        bh = usable_h * (weights[idx] / total_w)
        by = cur_top - bh
        bc = by + bh / 2.0
        is_hl = step.get("highlight", False)
        sub_fill = step.get("fill", "#FFFFFF")
        sub_border = step.get("border", border_color)
        sub_lw = 2.0 if is_hl else 1.15

        sub_box = patches.FancyBboxPatch(
            (box_x, by), box_w, bh,
            boxstyle="round,pad=0.0,rounding_size=0.45",
            facecolor=sub_fill, edgecolor=sub_border, lw=sub_lw, zorder=3,
        )
        ax.add_patch(sub_box)

        title_text = step["title"]
        body_text = step["body"]
        title_color = step.get("title_color", "#4C1D95" if is_hl else "#0F172A")
        body_color = step.get("body_color", "#334155")

        n_body = body_text.count("\n") + 1
        if n_body >= 3:
            title_y = cur_top - bh * 0.20
            body_y = by + bh * 0.37
            body_fs = 7.7
        elif n_body == 2:
            title_y = cur_top - bh * 0.25
            body_y = by + bh * 0.34
            body_fs = 7.9
        else:
            title_y = cur_top - bh * 0.31
            body_y = by + bh * 0.29
            body_fs = 8.0

        ax.text(
            x + w / 2.0, title_y, title_text,
            ha="center", va="center", fontsize=8.8, fontweight="bold",
            color=title_color, zorder=4,
        )
        ax.text(
            x + w / 2.0, body_y, body_text,
            ha="center", va="center", fontsize=body_fs,
            color=body_color, linespacing=1.28, zorder=4,
        )

        # 右上角重點標籤 (置於上框線右側，避免與標題文字鄰近)
        badge = step.get("badge")
        if badge:
            ax.text(
                box_x + box_w - 0.45, cur_top + 0.05, badge,
                ha="right", va="center", fontsize=6.9, fontweight="bold", color="#FFFFFF",
                bbox=dict(boxstyle="round,pad=0.22", facecolor="#6D28D9", edgecolor="#FFFFFF", lw=0.8),
                zorder=6,
            )

        if idx < n - 1:
            ax.annotate(
                "", xy=(x + w / 2.0, by - gap_y + 0.08), xytext=(x + w / 2.0, by - 0.06),
                arrowprops=dict(arrowstyle="-|>", color=header_color, lw=1.4, mutation_scale=11),
                zorder=4,
            )

        cur_top = by - gap_y


def draw_complete_process_flowchart(filename="process_logic.png"):
    """繪製高解析度 (300 DPI) 的【Process】完整端到端五階段管線架構圖。"""
    fig, ax = plt.subplots(figsize=(19.2, 12.6), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 66)
    ax.axis("off")

    # ==================== 頂部標題橫幅 ====================
    banner = patches.FancyBboxPatch(
        (1.6, 60.4), 96.8, 4.5,
        boxstyle="round,pad=0.0,rounding_size=0.8",
        facecolor="#0F2942", edgecolor="#1E40AF", lw=1.5, zorder=2,
    )
    ax.add_patch(banner)
    ax.text(
        50.0, 63.35,
        "全日面太陽 H-alpha 【Process】完整端到端分析與雲端同步架構圖",
        ha="center", va="center", fontsize=15.0, fontweight="bold", color="#FFFFFF", zorder=3,
    )
    ax.text(
        50.0, 61.45,
        "入口: 【Process】/process.code/main.py  |  支援單日 (--start/--end)、多日 (--dates) 與連續月批次 (--monthly-start --months 11 --day 15)",
        ha="center", va="center", fontsize=9.1, color="#BFDBFE", zorder=3,
    )

    # ==================== 第一列：Stage 1 -> Stage 2 -> Stage 3 ====================
    row1_y = 33.8
    row1_h = 25.0
    col_w = 29.0

    # Stage 1: Class 1
    s1_steps = [
        {
            "title": "1.1 雙軌檢索與本機快取優先",
            "body": "優先讀取 fits_cache 既有候選檔；若無則\n先試 SunPy Fido，受阻自動切換直連 NSO GONG",
            "weight": 1.0,
        },
        {
            "title": "1.2 全日面規格與遮蔽過濾",
            "body": "排除局部特寫 (寬高須 >= 1024 px)\n並檢核有效太陽日盤佔比 (data > 0) >= 20%",
            "weight": 1.0,
        },
        {
            "title": "1.3 拉普拉斯銳利度自動選幀",
            "body": "清洗 NaN/負值並縮放至 [0, 255]\n計算 Var(Laplacian) 選出最清晰 Best Frame",
            "weight": 1.0,
        },
        {
            "title": "1.4 輸出標準灰階與完整中繼字典",
            "body": "np.flipud 對齊北極朝上，輸出 uint8 gray_img\nmeta_dict 保留北極朝上 raw_float32 + WCS 參數",
            "fill": "#ECFDF5", "border": "#0D9488", "weight": 1.05,
        },
    ]
    _draw_stage_card(
        ax, 1.6, row1_y, col_w, row1_h,
        "Stage 1 — Class 1: SolarSunPyIngestor",
        "全日面 GONG H-alpha (6562.8 A) 檢索與選幀",
        header_color="#0F766E", fill_color="#F0FDFA", border_color="#5EEAD4",
        steps=s1_steps,
    )

    # Stage 2: Class 2 (含 float32 臨邊昏暗物理模型強調)
    s2_steps = [
        {
            "title": "2.1 雙軌日輪幾何定標與比例尺",
            "body": "優先解析 FITS WCS (xc, yc, R, b0_deg)，缺失則回退\n形態學 + cv2.moments；計算 s0 = 695,700 / R (km/px)",
            "weight": 0.95,
        },
        {
            "title": "2.2 【臨邊昏暗修正】徑向模型擬合與平場除算",
            "body": "計算餘弦視角 μ = sqrt(1 - (r/R)²)，50 環帶中位數\n擬合 2 階多項式 I_LD(μ) = c0 + c1*μ + c2*μ²\n於 float32 精度除算 I_raw / I_LD(μ) -> flat_rel / flat_img\n(無 FITS 原值時自動回退 uint8 執行)",
            "fill": "#F5F3FF", "border": "#6D28D9", "highlight": True,
            "badge": "float32 物理除算", "weight": 1.55,
        },
        {
            "title": "2.3 溫和 CLAHE 增強與高斯降噪",
            "body": "以平場除算後 flat_img 執行 CLAHE (clipLimit=3.0, 8x8)\n與 3x3 高斯模糊 (sigma=1.0) -> enhanced_img, blurred_img",
            "weight": 0.95,
        },
        {
            "title": "2.4 有效日面雙尺度重疊切割與 B0 校正",
            "body": "r <= 0.92R 內切割 45x45 (stride=22) / 32x32 (stride=16)\n代入 b0_deg 校正真實物理寬度、長度與面積 (km²)",
            "weight": 0.95,
        },
    ]
    _draw_stage_card(
        ax, 35.5, row1_y, col_w, row1_h,
        "Stage 2 — Class 2: SolarDiskCalibrator",
        "幾何定標、float32 臨邊昏暗除算與雙尺度切割",
        header_color="#1D4ED8", fill_color="#EFF6FF", border_color="#93C5FD",
        steps=s2_steps,
    )

    # Stage 3: Class 3
    s3_steps = [
        {
            "title": "3.1 全圖 Sobel 空間偏導計算",
            "body": "對 blurred_img 一次性計算水平/垂直梯度\nIx, Iy (ksize=3)，供 45px 與 32px 雙尺度共用",
            "weight": 0.95,
        },
        {
            "title": "3.2 雙尺度二階結構張量與特徵值",
            "body": "各自計算 Jxx, Jyy, Jxy 消除細絲梯度正負抵消\n求解特徵值 λ1 >= λ2 與像平面走向角 θ (正北 0°)",
            "weight": 1.05,
        },
        {
            "title": "3.3 同調度門檻過濾平坦雜訊",
            "body": "計算 Coherence C = ((λ1 - λ2) / (λ1 + λ2 + ε))²\n僅保留具顯著方向性之有效方格 (C >= 0.025)",
            "weight": 1.0,
        },
        {
            "title": "3.4 B0 球面反演與 (N, 10) 特徵輸出",
            "body": "推算 Stonyhurst 經緯度與逆雅可比方位角\n(surface_azimuth_deg)，輸出 45px / 32px 特徵字典",
            "fill": "#FFFBEB", "border": "#D97706", "weight": 1.05,
        },
    ]
    _draw_stage_card(
        ax, 69.4, row1_y, col_w, row1_h,
        "Stage 3 — Class 3: SolarStructureTensorAnalyzer",
        "雙尺度二階結構張量、同調度篩選與球面方位角反演",
        header_color="#C2410C", fill_color="#FFF7ED", border_color="#FDBA74",
        steps=s3_steps,
    )

    # Row 1 階段間箭頭 (Stage 1 -> Stage 2, Stage 2 -> Stage 3)
    arrow_y1 = row1_y + row1_h * 0.46
    ax.annotate(
        "", xy=(35.35, arrow_y1), xytext=(30.75, arrow_y1),
        arrowprops=dict(arrowstyle="-|>", color="#1E3A8A", lw=2.3, mutation_scale=16),
        zorder=5,
    )
    ax.text(
        33.05, arrow_y1 + 2.35,
        "gray_img\nmeta_dict\n(raw_float32\n+ WCS)",
        ha="center", va="center", fontsize=7.3, fontweight="bold", color="#0F766E",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#FFFFFF", edgecolor="#5EEAD4", lw=1.0),
        zorder=6,
    )

    ax.annotate(
        "", xy=(69.25, arrow_y1), xytext=(64.65, arrow_y1),
        arrowprops=dict(arrowstyle="-|>", color="#1E3A8A", lw=2.3, mutation_scale=16),
        zorder=5,
    )
    ax.text(
        66.95, arrow_y1 + 2.35,
        "flat_img\nenhanced\nblurred\ngeom (B0)",
        ha="center", va="center", fontsize=7.3, fontweight="bold", color="#1D4ED8",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#FFFFFF", edgecolor="#93C5FD", lw=1.0),
        zorder=6,
    )

    # ==================== 跨列連接通道 (Stage 3 -> Stage 4) ====================
    row2_y = 5.4
    row2_h = 24.2
    row2_top = row2_y + row2_h
    mid_y = (row1_y + row2_top) / 2.0  # 31.7

    s3_cx = 69.4 + col_w / 2.0  # 83.9
    s4_w = 45.0
    s4_cx = 1.6 + s4_w / 2.0    # 24.1

    ax.plot([s3_cx, s3_cx, s4_cx], [row1_y, mid_y, mid_y], color="#B45309", lw=2.3, zorder=4)
    ax.annotate(
        "", xy=(s4_cx, row2_top + 0.05), xytext=(s4_cx, mid_y + 0.08),
        arrowprops=dict(arrowstyle="-|>", color="#B45309", lw=2.3, mutation_scale=16),
        zorder=5,
    )
    ax.text(
        54.0, mid_y,
        "傳遞雙尺度特徵 results_dict (45px / 32px, 各 (N, 10)) + enhanced_img + geom (xc, yc, R, b0_deg)",
        ha="center", va="center", fontsize=8.3, fontweight="bold", color="#92400E",
        bbox=dict(boxstyle="round,pad=0.34", facecolor="#FFFBEB", edgecolor="#F59E0B", lw=1.2),
        zorder=6,
    )

    # ==================== 第二列：Stage 4 -> Stage 5 ====================
    # Stage 4: Class 4
    s4_steps = [
        {
            "title": "4.1 雙尺度結構化數據匯出 (export_data) — 共 4 份資料檔",
            "body": "匯出 *_features_45px.csv / .npy 與 *_features_32px.csv / .npy\n存檔路徑: 【Process】/process.export/<YYYYMMDD>/process.data/",
            "weight": 1.0,
        },
        {
            "title": "4.2 HSV 走向向量疊加與日輪資訊框渲染 (_draw_overlay / _draw_info_box)",
            "body": "過濾 C >= min_display，依線長 L 正比於 patch_size * C^0.4 與走向角 θ 映射 HSV 色相\n繪製向量線段與中心紅點，疊加綠色日輪定標圓與左上角半透明資訊框 (尺度/數量/R/B0)",
            "weight": 1.15,
        },
        {
            "title": "4.3 獨立疊加圖與三圖科研對照圖輸出 (render_overlays / display_results) — 共 3 份影像檔",
            "body": "Unicode 安全輸出 *_overlay_32px.png、*_overlay_45px.png 與三圖對照 *_comparison.png\n(A) Plain Solar Disk | (B) 32px | (C) 45px，存至 process.export/<YYYYMMDD>/process.image/",
            "fill": "#ECFDF5", "border": "#15803D", "weight": 1.15,
        },
    ]
    _draw_stage_card(
        ax, 1.6, row2_y, s4_w, row2_h,
        "Stage 4 — Class 4: SolarResultExporter",
        "45px / 32px 特徵導出、HSV 走向疊加與三圖對照渲染",
        header_color="#15803D", fill_color="#F0FDF4", border_color="#86EFAC",
        steps=s4_steps,
    )

    # Stage 5: Google Drive 自動雲端同步
    s5_x = 53.4
    s5_w = 45.0
    s5_steps = [
        {
            "title": "5.1 Class 4 完成後自動觸發與 OAuth 單次認證",
            "body": "main.py 呼叫 uploader.upload_process_outputs() (可選 --no-upload 略過)\n批次模式於迴圈外初始化單一共用 GoogleDriveUploader，跨月份免重複認證",
            "weight": 1.0,
        },
        {
            "title": "5.2 雲端自動建夾與 4 份資料 + 3 份影像上傳",
            "body": "上傳 process.data/ (4 檔) 與 process.image/ (3 檔) 至 專題/process.export/<YYYYMMDD>/\n同名檔案採用 files().update() 5MB 分塊原地更新，避免重跑產生重複檔名",
            "weight": 1.1,
        },
        {
            "title": "5.3 單一最佳 FITS 原始檔歸檔",
            "body": "僅上傳 Class 1 選定之 1 份最佳 FITS (best_fits_path) 至 Google Drive: 專題/原始檔/\n(可指定 --no-upload-fits 僅同步分析產出)",
            "weight": 0.95,
        },
        {
            "title": "5.4 本機留存保護與安全快取清理",
            "body": "永遠保留本機 【Process】/process.export/<YYYYMMDD>/；僅於 all_ok=True (0 失敗) 時\n安全清理當日 fits_cache/<YYYYMMDD>*.fits* (加上 --keep-fits 可強制保留快取)",
            "fill": "#ECFDF5", "border": "#059669", "weight": 1.05,
        },
    ]
    _draw_stage_card(
        ax, s5_x, row2_y, s5_w, row2_h,
        "Stage 5 — 自動雲端同步: drive/gdrive_uploader.py",
        "OAuth 2.0 續傳上傳 (4 資料 + 3 影像 + 1 最佳 FITS) 與安全清理",
        header_color="#334155", fill_color="#F8FAFC", border_color="#94A3B8",
        steps=s5_steps,
    )

    # Row 2 階段間箭頭 (Stage 4 -> Stage 5)
    arrow_y2 = row2_y + row2_h * 0.48
    ax.annotate(
        "", xy=(s5_x - 0.15, arrow_y2), xytext=(1.6 + s4_w + 0.15, arrow_y2),
        arrowprops=dict(arrowstyle="-|>", color="#15803D", lw=2.3, mutation_scale=16),
        zorder=5,
    )
    ax.text(
        (1.6 + s4_w + s5_x) / 2.0, arrow_y2 + 2.75,
        "outputs\n4 Data + 3 Img\n+ best_fits",
        ha="center", va="center", fontsize=7.6, fontweight="bold", color="#15803D",
        bbox=dict(boxstyle="round,pad=0.30", facecolor="#FFFFFF", edgecolor="#86EFAC", lw=1.0),
        zorder=6,
    )

    # ==================== 底部規格與下游銜接資訊條 ====================
    footer = patches.FancyBboxPatch(
        (1.6, 0.9), 96.8, 3.25,
        boxstyle="round,pad=0.0,rounding_size=0.6",
        facecolor="#F1F5F9", edgecolor="#CBD5E1", lw=1.2, zorder=2,
    )
    ax.add_patch(footer)
    ax.text(
        50.0, 3.12,
        "(N, 10) 特徵矩陣欄位:  [0] grid_id  |  [1] center_x  |  [2] center_y  |  [3] patch_size  |  [4] mean_intensity (flat_img)  |  [5] image_orientation_deg (θ)  |  [6] coherence (C)  |  [7] solar_lat  |  [8] solar_lon  |  [9] surface_azimuth_deg",
        ha="center", va="center", fontsize=7.8, fontweight="bold", color="#1E293B", zorder=3,
    )
    ax.text(
        50.0, 1.72,
        "下游銜接:  Class 4 輸出自動銜接 【Analyze】 專項後處理 (run_all_results.py & direction_histogram.py，加上 --process-only 可僅執行 Process 與雲端同步)  |  圖表解析度: 300 DPI",
        ha="center", va="center", fontsize=7.8, color="#475569", zorder=3,
    )

    plt.tight_layout(pad=0.25)
    out_path = os.path.join(_INSTRUCTION_DIR, filename)
    plt.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)
    print(f"已生成完整 Process 邏輯圖: {out_path}")


if __name__ == "__main__":
    # ==================== 完整 Process 端到端架構圖 ====================
    draw_complete_process_flowchart("process_logic.png")

    # ==================== Class 1 邏輯圖 ====================
    steps_c1 = [
        {
            "name": "1. 參數初始化與快取設定",
            "desc": "設定時間窗 (start_time ~ end_time)、儀器 GONG、波長 6562.8 A 與 ./fits_cache",
            "color": "#E6FFFA", "border": "#319795", "shape": "round",
        },
        {
            "name": "2. 本機快取優先與雙軌聯網檢索",
            "desc": "優先讀取 fits_cache；無快取則試 SunPy Fido，受阻時直連 NSO GONG 檔案庫下載",
            "color": "#EBF8FF", "border": "#3182CE",
        },
        {
            "name": "3. 全日面幾何與雲霧遮蔽過濾",
            "desc": "檢核影像尺寸 >= 1024x1024 (排除 ROI)，且有效盤面佔比 (data > 0) >= 20%",
            "color": "#FEFCBF", "border": "#D69E2E",
        },
        {
            "name": "4. 拉普拉斯銳利度評分 (_assess_clarity)",
            "desc": "清洗 NaN/負值並縮放至 [0, 255]，計算 Var(Laplacian) 選出最高分 Best Frame",
            "color": "#FEEBC8", "border": "#DD6B20",
        },
        {
            "name": "5. 數值清洗、北極朝上翻轉與灰階標準化 (get_processed_gray)",
            "desc": "NaN 歸零與負值截斷 -> np.flipud 對齊北極朝上，保留 raw_float32 並縮放輸出 [0, 255] uint8 gray_img",
            "color": "#EBF8FF", "border": "#3182CE",
        },
        {
            "name": "6. 提取 FITS 天文中繼字典 (meta_dict)",
            "desc": "保留北極朝上 raw_float32 原始強度陣列，並彙整 CRPIX1/2、rsun_px、b0_deg、clarity_score 與 sunpy_map 傳給 Class 2",
            "color": "#C6F6D5", "border": "#38A169", "shape": "round",
        },
    ]
    draw_flowchart("Class 1: SolarSunPyIngestor 邏輯架構圖", steps_c1, "class1_logic.png", figsize=(10.6, 11.2))

    # ==================== Class 2 邏輯圖 ====================
    steps_c2 = [
        {
            "name": "1. 接收標準灰階影像與 FITS 中繼字典",
            "desc": "輸入 gray_img 與 meta_dict (含北極朝上 raw_float32、CRPIX1/2、rsun_px、b0_deg、cdelt1)",
            "color": "#E6FFFA", "border": "#319795", "shape": "round",
        },
        {
            "name": "2. 雙軌日輪幾何定標 (calibrate_geometry)",
            "desc": "優先解析 FITS WCS (xc, yc, R, b0_deg)；若缺失則回退形態學開閉運算 + cv2.moments",
            "color": "#FEFCBF", "border": "#D69E2E",
        },
        {
            "name": "3. 計算盤心物理比例尺 (s0_km_per_px)",
            "desc": "依 IAU 太陽半徑 695,700 km / R 換算基準比例尺，輸出 geom = (xc, yc, R, b0_deg)",
            "color": "#C6F6D5", "border": "#38A169",
        },
        {
            "name": "4. [核心升級] float32 原始強度徑向臨邊昏暗物理模型擬合與除算 (correct_limb_darkening)",
            "desc": "計算餘弦視角 μ = sqrt(1 - (r/R)²)，以 50 環帶中位數擬合 2 階多項式 I_LD(μ) = c0 + c1*μ + c2*μ²\n於 float32 精度執行 I_raw / I_LD(μ) 平場除算輸出 flat_rel 與 flat_img (無 FITS 原值時回退 uint8)",
            "color": "#F3E8FF", "border": "#6D28D9", "highlight": True,
        },
        {
            "name": "5. 溫和 CLAHE 局部增強與高斯降噪 (apply_clahe_enhancement)",
            "desc": "改以平場校正後 flat_img 執行溫和 CLAHE (clipLimit=3.0, 8x8) 與 3x3 高斯平滑 (sigma=1.0)，減少邊緣偽影",
            "color": "#EBF8FF", "border": "#3182CE",
        },
        {
            "name": "6. 有效日面滑動重疊方格切割 (generate_patches)",
            "desc": "在 r <= 0.92*R 內依尺度切割 (45x45 步長 22 / 32x32 步長 16)，patch_raw 取自 flat_img",
            "color": "#EBF8FF", "border": "#3182CE",
        },
        {
            "name": "7. B0 球面反演與真實物理尺度校正",
            "desc": "代入 b0_deg 換算 Stonyhurst 經緯度，並計算各區真實寬度、長度與面積 (km²)",
            "color": "#FEEBC8", "border": "#DD6B20", "shape": "round",
        },
    ]
    draw_flowchart(
        "Class 2: SolarDiskCalibrator 邏輯架構圖 (含 float32 徑向臨邊昏暗物理除算)",
        steps_c2, "class2_logic.png", figsize=(11.0, 13.4),
    )

    # ==================== Class 3 邏輯圖 ====================
    steps_c3 = [
        {
            "name": "1. 接收影像、日輪幾何與 Calibrator",
            "desc": "輸入 blurred_img、geom=(xc, yc, R, b0_deg)、flat_img 與 enhanced_img",
            "color": "#E6FFFA", "border": "#319795", "shape": "round",
        },
        {
            "name": "2. 全圖 Sobel 偏微分梯度計算 (compute_gradients)",
            "desc": "對 blurred_img 一次性計算 Ix, Iy (ksize=3)，供 45px 與 32px 雙尺度共用",
            "color": "#EBF8FF", "border": "#3182CE",
        },
        {
            "name": "3. 雙尺度獨立方格張量構建",
            "desc": "分別生成 45x45 (stride=22) 與 32x32 (stride=16) 方格，求 Jxx, Jyy, Jxy",
            "color": "#EBF8FF", "border": "#3182CE",
        },
        {
            "name": "4. 特徵值分解與同調度門檻過濾",
            "desc": "求 λ1 >= λ2 算出 Coherence C 與像平面走向角 θ (正北 0°)，保留 C >= 0.025",
            "color": "#FEFCBF", "border": "#D69E2E",
        },
        {
            "name": "5. B0 球面經緯度與雅可比方位角反演",
            "desc": "換算 solar_lat, solar_lon，並經逆雅可比矩陣求真實球面方位角 surface_azimuth_deg",
            "color": "#FEEBC8", "border": "#DD6B20",
        },
        {
            "name": "6. 彙整雙尺度 (N, 10) 特徵矩陣輸出",
            "desc": "各自編排 grid_id，輸出 45px、32px 與合併 combined 特徵字典給 Class 4",
            "color": "#C6F6D5", "border": "#38A169", "shape": "round",
        },
    ]
    draw_flowchart("Class 3: SolarStructureTensorAnalyzer 邏輯架構圖", steps_c3, "class3_logic.png", figsize=(10.6, 11.2))

    # ==================== Class 4 邏輯圖 ====================
    steps_c4 = [
        {
            "name": "1. 接收雙尺度特徵與增強底圖",
            "desc": "輸入 enhanced_img、results_dict (45px / 32px, (N, 10)) 與 geom=(xc, yc, R, b0_deg)",
            "color": "#E6FFFA", "border": "#319795", "shape": "round",
        },
        {
            "name": "2. 輸出雙尺度結構化數據 (export_data)",
            "desc": "分別寫入 *_features_45px.csv/.npy 與 *_features_32px.csv/.npy 至 process.data/",
            "color": "#EBF8FF", "border": "#3182CE",
        },
        {
            "name": "3. 向量線長調變與 HSV 色彩渲染 (_draw_overlay)",
            "desc": "過濾 C >= min_display，依線長 L 正比於 patch_size * C^0.4 與走向角 θ (HSV) 繪製線段與紅點",
            "color": "#FEFCBF", "border": "#D69E2E",
        },
        {
            "name": "4. 疊加定標日輪圓圈與左上角資訊框 (_draw_info_box)",
            "desc": "繪製綠色日輪邊界圓，並於左上角加上半透明資訊框 (尺度、向量數、R 與 B0)",
            "color": "#FEEBC8", "border": "#DD6B20",
        },
        {
            "name": "5. 輸出獨立疊加圖 (render_overlays)",
            "desc": "Unicode 安全寫入 *_overlay_32px.png 與 *_overlay_45px.png 至 process.image/",
            "color": "#EBF8FF", "border": "#3182CE",
        },
        {
            "name": "6. 三圖科研對照與顯示 (display_results)",
            "desc": "繪製 (A) Plain Disk | (B) 32px | (C) 45px 存為 *_comparison.png 並依 show_gui 顯示",
            "color": "#C6F6D5", "border": "#38A169", "shape": "round",
        },
    ]
    draw_flowchart("Class 4: SolarResultExporter 邏輯架構圖", steps_c4, "class4_logic.png", figsize=(10.6, 11.2))
