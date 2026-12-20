# 全日面太陽 $\text{H}\alpha$ 紋理與走向分析管線系統結構說明書 (Structure & Specification)

本專案旨在透過 SunPy 自動取得科研級全日面 $\text{H}\alpha$（6562.8 Å）觀測資料，並透過 FITS 天文中繼資料校正、CLAHE 局部反差增強、Sobel 梯度微分與二階結構張量（Structure Tensor）特徵值分解，實現全日面色球纖維、暗條與黑子磁環走向之自動化高精度萃取與視覺化。

---

## 一、 系統目錄結構與四大模組職責說明

整個專案架構解耦為 `【Process】`（核心運算與定標輸出）與 `【Analyze】`（事後專項統計與視覺化導出）兩大系統：

```
whole_disk_ana/
├── 【Process】/
│   ├── drive/                 # Google Drive 自動同步與上傳模組 (gdrive_uploader.py, test_connection.py, credentials.json, token.json)
│   ├── process.code/          # 四大核心處理代碼 (Class 1 ~ 4 & main.py)
│   └── process.export/        # 核心張量特徵與影像輸出 (依日期 <YYYYMMDD>/ 分層)
│       └── <YYYYMMDD>/
│           ├── process.data/  # *_features_*.csv, *_features_*.npy
│           └── process.image/ # *_overlay_*.png, *_comparison.png
├── 【Analyze】/
│   ├── README.md              # 模組導覽、功能分類、執行入口與撰寫者對照表
│   ├── analyze.code/          # 事後統計分析與視覺化程式碼 (依功能分組)
│   │   ├── pipeline/          # 自動化專項分析管線 (分析 1~5 & run_all_results.py)
│   │   ├── orientation/       # 經緯度進階軸向圓周統計 (orientation_statistics.py)
│   │   ├── coherence_roi/     # Coherence 人工框選與三類別比較 GUI/CLI 工具組
│   │   ├── brightness_fits/   # 原始 FITS 亮度比較與鄰邊昏暗校正 GUI
│   │   ├── shared/            # 共用影像座標拾取與 32px 方格框選元件
│   │   ├── analysis1_lat_orientation.py  # 向後相容轉接檔
│   │   └── direction_histogram.py        # 向後相容轉接檔
│   └── analyze.export/        # 事後統計分析專屬輸出
│       ├── analyze.data/      # 專項分析報表 CSV, 3D HTML, *_analysis_report.md
│       ├── analyze.image/     # 專項分析圖表 1~5 PNG, 演算法邏輯圖 PNG
│       ├── direction_analysis/# 風花圖 PNG, CSV, 統計摘要 txt (相容性鏡像目錄)
│       ├── coherence_scatter/ # Coherence 散佈圖測試與範例輸出
│       └── orientation_statistics/ # 經緯度軸向統計 CSV, TXT 與摘要圖
├── fits_cache/                # 本地 FITS 暫存快取 (上傳成功後依設定自動清理當日暫存)
└── instruction/               # 演算法與架構文件 (含 FITS 定標、CLAHE、SLOPE 等說明)
```

---

### 1. `SolarSunPyIngestor` (`class1_ingestor.py`)
* **主要職責**：
  * 使用 `sunpy.net.Fido` 自動連線檢索全球日震觀測網（NSO/GONG）或其他地面台站（如 KSO）之全日面 $H\alpha$（6562.8 Å）資料。
  * **全日面幾何過濾**：檢核 FITS Header 視場角與影像尺寸（$\ge 1024 \times 1024$），排除局部特寫圖（Active Region ROI）。
  * **清晰度與大氣遮蔽評分**：計算拉普拉斯算子方差 $\text{Var}(\nabla^2 I)$ 與盤面非零佔比，在候選幀中挑選出無視寧度模糊、無厚雲遮蔽的最佳全日面影像。
  * **標準化輸出**：回傳載入好的 `sunpy.map.Map` 物件與已翻轉對齊（Y 軸向上對齊）、去除 NaN 值的單通道灰階矩陣。

---

### 2. `SolarDiskCalibrator` (`class2_calibrator.py`)
* **主要職責**：
  * **雙軌日輪定標（FITS 優先 + 影像擬合回退）**：
    1. **FITS 原生中繼定標**：直接讀取 SunPy Map / FITS Header 中的 `CRPIX1`, `CRPIX2`（參考像素/圓心）與 `RSUN_OBS` / `CDELT1`（角半徑換算像素半徑 $R_\odot = \frac{R_{obs}}{\text{scale}}$），精度可達亞像素等級且完全不受邊緣日珥或雜訊干擾。
    2. **形態學與幾何矩回退（Fallback）**：若缺少完整 Header，自動啟動邊角遮蔽、二值化、形態學閉合與 `cv2.moments` 進行幾何擬合。
  * **CLAHE 對比增強與降噪**：透過局部自適應直方圖等化（`clipLimit=3.0`, `tileGridSize=(8, 8)`）壓平全盤邊緣昏暗（Limb Darkening），並輔以輕微高斯模糊（$3 \times 3$）抑制高頻顆粒噪聲。
  * **有效日面方格切割**：以指定邊長（例如 $32 \times 32$ 像素）在有效日面（$r \le 0.92 R_\odot$）範圍內生成獨立方格，排除邊緣光環與宇宙背景。

---

### 3. `SolarStructureTensorAnalyzer` (`class3_analyze.py`)
* **主要職責**：
  * **Sobel 偏微分梯度**：計算預處理影像之水平梯度 $I_x$ 與垂直梯度 $I_y$。
  * **二階結構張量構建**：對各方格計算外積均值矩陣：
    $$J = \begin{bmatrix} \langle I_x^2 \rangle & \langle I_x I_y \rangle \\ \langle I_x I_y \rangle & \langle I_y^2 \rangle \end{bmatrix}$$
    徹底解決細絲兩側強度梯度反向抵消（Sign Cancellation）問題。
  * **特徵值分解與特徵萃取**：
    * 求解特徵值 $\lambda_1, \lambda_2$（$\lambda_1 \ge \lambda_2$）。
    * 同調度（相關性強度）$C = \left(\frac{\lambda_1 - \lambda_2}{\lambda_1 + \lambda_2 + \epsilon}\right)^2$。
    * 纖維切線走向角 $\theta = \frac{1}{2}\text{atan2}(2\langle I_x I_y \rangle, \langle I_x^2 \rangle - \langle I_y^2 \rangle) + 90^\circ \pmod{180^\circ}$。
  * **日面經緯度投影**：依據日心相對位移換算近似之 Stonyhurst 日面緯度與經度。

---

### 4. `SolarResultExporter` (`class4_export.py`)
* **主要職責**：
  * **多維特徵導出**：將全盤方格資訊打包為 $(N, 10)$ 數值陣列，分別導出為 `.npy` 二進位檔與 `.csv` 逗號分隔檔至 `【Process】/process.export/<YYYYMMDD>/process.data/` 目錄。
  * **動態向量疊加渲染**：
    * 向量長度隨同調度動態調變：$L \propto C^{0.4}$。
    * 向量顏色依走向角 $\theta$ 對應 HSV 色彩空間進行全色譜映射。
    * 在影像上疊加日輪邊界綠色圓圈與方格中心點標註。
  * **儲存與互動顯示**：
    * 將渲染疊加圖存入 `【Process】/process.export/<YYYYMMDD>/process.image/{base_name}_overlay.png`。
    * 每次管線執行完畢後，自動呼叫 `matplotlib.pyplot` 彈出對比視窗，直觀呈現分析成果。

---

## 二、 整套程式運行步驟 (Pipeline Workflow)

```
[使用者輸入時間區間] 
        │
        ▼ (步驟 1)
【Class 1: SolarSunPyIngestor】
  • 連線 Fido 檢索 GONG H-alpha
  • 批次下載候選 FITS 檔
  • 執行解析度與清晰度評分 (Var(Laplacian))
  • 挑選出最佳全日面 SunPy Map 與灰階矩陣
        │
        ▼ (步驟 2)
【Class 2: SolarDiskCalibrator】
  • 讀取 SunPy Map Header 定標圓心 (xc, yc) 與半徑 R
  • 執行 CLAHE 局部增強 + 高斯平滑
  • 在 r <= 0.92 R 內進行方格切割 (32x32)
        │
        ▼ (步驟 3)
【Class 3: SolarStructureTensorAnalyzer】
  • Sobel 計算 Ix, Iy
  • 逐方格計算結構張量 Jxx, Jyy, Jxy
  • 求解特徵值 -> 萃取主導走向 θ 與同調度 C
  • 換算日面經緯度，整合出 (N, 10) 特徵矩陣
        │
        ▼ (步驟 4)
【Class 4: SolarResultExporter】
  • 寫入 【Process】/process.export/<YYYYMMDD>/process.data/*.csv 與 *.npy
  • 渲染角度-同調度彩色對稱線段
  • 輸出影像至 【Process】/process.export/<YYYYMMDD>/process.image/*.png
  • 呼叫 plt.show() 展示可視化檢驗視窗 (若無 --no-gui)
        │
        ▼ (自動雲端同步 — 可透過 --no-upload 關閉)
【Google Drive Sync: 【Process】/drive/gdrive_uploader.py (upload_process_outputs)】
  • 批次模式下預先於迴圈外完成一次 OAuth 認證，跨月份重複使用
  • 上傳 process.data/*_features_*.csv/.npy 至 Google Drive: 專題/process.export/<YYYYMMDD>/process.data/
  • 上傳 process.image/*_overlay_*.png, *_comparison.png 至 Google Drive: 專題/process.export/<YYYYMMDD>/process.image/
  • 上傳挑選出的 1 個最佳 FITS 檔至 Google Drive: 專題/原始檔/ (除非指定 --no-upload-fits)
  • 雲端同名檔案透過 files().update() 原地更新，避免重跑產生重複檔名
  • 本地 【Process】/process.export/<YYYYMMDD>/ 永遠保留；僅於全部上傳成功後安全刪除當日 fits_cache/<YYYYMMDD>*.fits* (除非指定 --keep-fits)
        │
        ▼ (步驟 5 — 若設定 --process-only 則略過)
【Analyze 後處理專項分析模組】
  • 輸出專項分析報告與統計圖表至 【Analyze】/analyze.export/analyze.data/ 與 analyze.image/
  • 輸出風花圖至 【Analyze】/analyze.export/direction_analysis/
```

### 常用 CLI 批次與自動同步參數 (`【Process】/process.code/main.py`)
* `--monthly-start YYYY-MM`：指定批次起始月份（例如 `2024-01`），依序展開多月目標日期（自動對月末日期做當月天數夾擠）。
* `--months N`：設定 `--monthly-start` 連續執行的月份數（預設 `11` 個月）。
* `--day D`：指定每月抽樣日期號數（預設 `15` 號）。
* `--keep-fits`：上傳成功後保留本地 `fits_cache/<YYYYMMDD>*.fits*` 暫存檔（預設會自動刪除當日快取以節省硬碟空間）。
* `--no-upload`：關閉步驟 4 後自動呼叫 `upload_process_outputs()` 的 Google Drive 上傳流程。
* `--no-upload-fits`：僅上傳 `process.data/` 與 `process.image/`，不上傳最佳原始 FITS 檔至 `專題/原始檔/`。
* `--process-only`：僅執行 Class 1 ~ 4（與雲端同步），略過步驟 5 `【Analyze】` 後處理統計分析。

---

## 三、 特徵資料表定義表 `(N, 10)`

| 索引 | 欄位名稱 | 物理意義 | 單位與數值範圍 |
| :--- | :--- | :--- | :--- |
| `[:, 0]` | `grid_id` | 方格唯一編號 | $0 \sim N-1$ |
| `[:, 1]` | `center_x` | 影像像平面中心 X 座標 | 像素 (pixel) |
| `[:, 2]` | `center_y` | 影像像平面中心 Y 座標 | 像素 (pixel) |
| `[:, 3]` | `patch_size` | 切割方格邊長 | 像素 (32 或 16) |
| `[:, 4]` | `mean_intensity` | 方格原始平均強度 | 灰階數值 $[0, 255]$ |
| `[:, 5]` | `image_orientation_deg` | 色球纖維切線走向角 $\theta$ | 度數 $[0, 180)$ |
| `[:, 6]` | `coherence` | 纖維各向異性同調度 $C$ | 數值 $[0, 1]$ (越大代表走向越單一清晰) |
| `[:, 7]` | `solar_lat` | 近似日面緯度 | 度數 $[-90, +90]$ |
| `[:, 8]` | `solar_lon` | 近似日面經度 | 度數 $[-90, +90]$ |
| `[:, 9]` | `surface_azimuth_deg` | 球面真實局部方位角 (正北為 0°) | 度數 $[0, 180)$ |
