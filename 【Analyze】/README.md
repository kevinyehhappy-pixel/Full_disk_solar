# 【Analyze】事後分析與統計視覺化模組說明

本資料夾依「**分析功能領域 × 執行模式**」切分程式碼，保留原始檔名與既有的 `analyze.export/` 輸出目錄結構，並透過本文件紀錄各模組的職責、執行入口、輸入／輸出與撰寫者歸屬。

---

## 一、目錄架構

```text
【Analyze】/
├── README.md
├── analyze.code/
│   ├── pipeline/                         # 1. 自動化全盤批次統計管線 (由 【Process】/main.py 呼叫)
│   │   ├── run_all_results.py            # 總控入口 (專項分析 1~5 + 邏輯圖 + Markdown 報告)
│   │   ├── analysis1_direction.py        # 專項分析一：分緯度帶球面方位角走向 & 極座標風花圖
│   │   ├── analysis2_lat_intensity.py    # 專項分析二：緯度對亮度與 (Z_I, C) 相空間結構分流
│   │   ├── analysis3_hemispheric_asymmetry.py # 專項分析三：南北半球對稱性與手徵性 (Joy's Law)
│   │   ├── analysis4_2d_topology.py      # 專項分析四：2D 日面經緯度展開拓撲圖
│   │   └── analysis5_3d_scatter.py       # 專項分析五：32px 三維空間特徵散佈圖 (HTML + PNG)
│   ├── orientation/                      # 2. 經緯度進階軸向圓周統計 (面積加權 + 空間去重)
│   │   ├── orientation_statistics.py
│   │   └── orientation_statistics_說明.txt
│   ├── coherence_roi/                    # 3. Coherence 人工框選與結構類別比較 GUI/CLI 工具組
│   │   ├── coherence_range_scatter_gui.py # [主 GUI] 選圖/CSV -> 框選分類 -> 出圖與背景 CSV
│   │   ├── coherence_scatter.py           # [核心/CLI] 散佈圖、分布圖、選區機率與三類別比較
│   │   └── coherence_probability_summary.py # [彙整 GUI] 跨多筆／多 patch size 機率比較
│   ├── brightness_fits/                  # 4. 原始 FITS 亮度分析工具組
│   │   └── fits_brightness_analyzer.py   # [主 GUI] FITS 亮度比較 + 0.9R 鄰邊昏暗校正
│   ├── shared/                           # 5. 共用影像互動與 ROI 基礎元件
│   │   ├── image_coordinate_picker.py    # 滑鼠像素座標拾取 + 中文路徑 load_image
│   │   └── image_range_picker.py         # 32px 方格框選器、0.92R 遮罩、*_ranges.json 讀寫
│   ├── analysis1_lat_orientation.py      # 向後相容轉接檔 -> pipeline.analysis1_direction
│   └── direction_histogram.py            # 向後相容轉接檔 -> pipeline.analysis1_direction
└── analyze.export/
    ├── analyze.data/                     # pipeline 產出之 CSV、3D HTML 與 *_analysis_report.md
    ├── analyze.image/                    # pipeline 產出之 PNG 圖表與邏輯流程圖
    ├── direction_analysis/               # 風花圖相容性鏡像輸出目錄
    ├── coherence_scatter/                # coherence_scatter 早期範例與測試輸出
    └── orientation_statistics/           # orientation_statistics.py 輸出 CSV、TXT 與 4 張摘要圖
```

---

## 二、Git 紀錄撰寫者歸屬表

> **紀錄說明**：協作者 `volde` 曾於 `def02e8`（2026-11-29）以獨立根提交（orphan commit）匯入一份專案複本後合併回 `main`（`3aac4e2`）。經比對差異歷史後，各檔案真實撰寫者如下：

| 撰寫者 | 檔案／目錄 | 性質與說明 |
| :--- | :--- | :--- |
| **kevin（本人）** | `pipeline/run_all_results.py`, `pipeline/analysis1_direction.py`, `pipeline/analysis2_lat_intensity.py`, `pipeline/analysis3_hemispheric_asymmetry.py`, `pipeline/analysis4_2d_topology.py`, `pipeline/analysis5_3d_scatter.py` | 自動化全盤後處理管線（專項分析 1–5）與 `analyze.export/analyze.{data,image}/` |
| **kevin（本人）** | `analysis1_lat_orientation.py` | 向後相容轉接檔（12 行），維持舊版匯入名稱相容 |
| **easonchiang1022 初版 → kevin 整併** | `direction_histogram.py` | 原由 `easonchiang1022` 建立風花圖初版（`29342da`），已由 `kevin` 整併進 `pipeline/analysis1_direction.py`，此檔保留 10 行相容轉接 |
| **volde** | `shared/image_coordinate_picker.py`, `shared/image_range_picker.py` | OpenCV 座標拾取與 32px 網格框選／`*_ranges.json` 基礎元件（`def02e8`, `ba6fe7b`） |
| **volde** | `coherence_roi/coherence_scatter.py`, `coherence_roi/coherence_range_scatter_gui.py`, `coherence_roi/coherence_probability_summary.py` | Coherence 散佈圖、選區機率統計、三類別比較（Wilson CI）與跨尺度彙整 GUI（`def02e8`, `ba6fe7b`） |
| **volde** | `brightness_fits/fits_brightness_analyzer.py` | 原始 FITS 像素亮度分布比較與 0.9R 鄰邊昏暗校正 GUI（`def02e8`） |
| **volde** | `orientation/orientation_statistics.py`, `orientation/orientation_statistics_說明.txt` | 5° 緯度／10° 經度雙倍角圓周統計（物理面積×同調度加權、非重疊空間去重）與說明文件（`def02e8`） |
| **volde（遠端未合併分支）** | `otsu_dark_region_detector.py` *(位於 `origin/feature/otsu-dark-region-detector`, `ada489c`)* | 尚未合併進 `main`；未來合併後建議歸入 `brightness_fits/` 並更新其對 `shared/` 的匯入 |

---

## 三、各功能群組使用方式

### 1. `pipeline/`：自動化全盤後處理管線
- **與主流程整合**：由 `【Process】/process.code/main.py` 自動呼叫，或直接獨立執行：
  ```bash
  python "【Analyze】\analyze.code\pipeline\run_all_results.py"
  ```
- **輸入**：`【Process】/process.export/.../*_features*.csv`
- **輸出**：`【Analyze】/analyze.export/analyze.data/` 與 `analyze.image/`

### 2. `orientation/`：經緯度軸向圓周統計
- **說明**：支援由 Class 3 特徵陣列與 `SolarDiskCalibrator` 計算面積加權與去重方向統計，亦可直接讀取既有 CSV 重繪 4 張摘要圖（詳見 [orientation_statistics_說明.txt](file:///c:/Users/kevin/Desktop/kelvin's/Coding/whole_disk_ana/【Analyze】/analyze.code/orientation/orientation_statistics_說明.txt)）：
  ```bash
  python "【Analyze】\analyze.code\orientation\orientation_statistics.py" "【Analyze】\analyze.export\orientation_statistics\<影像名稱>_orientation_statistics.csv"
  ```

### 3. `coherence_roi/`：Coherence 人工框選與結構類別比較
- **完整互動 GUI（選底圖／CSV → 框選 `filament` / `sunspot` / `active-region` → 出圖與背景 CSV）**：
  ```bash
  python "【Analyze】\analyze.code\coherence_roi\coherence_range_scatter_gui.py"
  ```
- **CLI 散佈圖與機率統計**：
  ```bash
  python "【Analyze】\analyze.code\coherence_roi\coherence_scatter.py" <features.csv> --pick-ranges --show
  ```
- **跨多筆／多尺度機率彙整 GUI**：
  ```bash
  python "【Analyze】\analyze.code\coherence_roi\coherence_probability_summary.py"
  ```

### 4. `brightness_fits/`：原始 FITS 亮度分布與鄰邊昏暗校正
- **互動 GUI**：
  ```bash
  python "【Analyze】\analyze.code\brightness_fits\fits_brightness_analyzer.py"
  ```

### 5. `shared/`：共用影像互動元件
- **滑鼠像素座標拾取器**：
  ```bash
  python "【Analyze】\analyze.code\shared\image_coordinate_picker.py" [image_path]
  ```
- **32px 網格框選器**（主要被 `coherence_roi` 與 `brightness_fits` 匯入使用，亦可查看 CLI 說明）：
  ```bash
  python "【Analyze】\analyze.code\shared\image_range_picker.py" --help
  ```
