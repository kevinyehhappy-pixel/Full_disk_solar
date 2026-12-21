# Project Sorting Manual — `Full_disk_solar`

This manual documents the reorganized structure of `Full_disk_solar`, where every type of file belongs, how old paths map to new paths, and the rules to keep the repository clean going forward.

---

## 1. Directory Layout & Rules

```text
Full_disk_solar/
├── src/                # Reusable Python modules (libraries, no standalone GUIs)
│   ├── retriever/      # FITS search, quality screening, loader, Drive sync wrapper
│   ├── drive/          # Google Drive OAuth, uploader, connection test
│   ├── processing/     # Disk calibration, CLAHE, Structure Tensor analysis, exporters
│   ├── features/       # Feature detectors (Canny filament/sunspot, Otsu dark-region)
│   └── stats/          # Orientation, latitude, asymmetry, coherence & solar-cycle stats
├── pipelines/          # End-to-end batch CLI runners
├── apps/               # All Tkinter GUIs & interactive pickers
├── experiments/        # One-off visual tests, parameter sweeps, and sample generators
├── data/               # Input & intermediate datasets (large files gitignored)
├── outputs/            # Generated charts, CSV reports, and overlay images
├── docs/               # Documentation, guides, Mermaid diagrams & rendered flowcharts
├── archive/            # Superseded/legacy scripts kept for reference
├── .gitignore
└── requirements.txt
```

### Where should a new file go?
| File type | Put it in |
|---|---|
| Reusable function or class imported by other scripts | `src/<domain>/` (`retriever`, `drive`, `processing`, `features`, `stats`) |
| Automated end-to-end batch job / CLI script | `pipelines/` |
| Desktop GUI (`tkinter`) or interactive picker tool | `apps/` |
| Visual check, parameter sweep, or prototype script | `experiments/<topic>/` |
| Raw FITS files, cached downloads, intermediate CSVs | `data/` |
| Plots, reports, exported overlays, or batch results | `outputs/<pipeline>/` |
| Markdown notes, architecture diagrams, manuals | `docs/` |
| Replaced script kept only for history/reference | `archive/` |

---

## 2. Old → New Mapping Table

| Old path | New path |
|---|---|
| `retriever/` | `src/retriever/` |
| `retriever/retriever_gui.py` | `apps/retriever_gui.py` |
| `drive/` | `src/drive/` |
| `【Process】/process.code/class1_ingestor.py` | `archive/class1_ingestor.py` |
| `【Process】/process.code/class2_calibrator.py` | `src/processing/class2_calibrator.py` |
| `【Process】/process.code/class3_analyze.py` | `src/processing/class3_analyze.py` |
| `【Process】/process.code/class4_export.py` | `src/processing/class4_export.py` |
| `【Process】/process.code/generate_logic_diagrams.py` | `src/processing/generate_logic_diagrams.py` |
| `【Process】/process.code/main.py` | `pipelines/process_main.py` |
| `【Analyze】/analyze.code/canny_feature_detector.py` | `src/features/canny_feature_detector.py` |
| `【Analyze】/analyze.code/otsu_dark_region_detector.py` | `src/features/otsu_dark_region_detector.py` |
| `【Analyze】/analyze.code/analysis1_direction.py` | `src/stats/analysis1_direction.py` |
| `【Analyze】/analyze.code/analysis1_lat_orientation.py` | `archive/analysis1_lat_orientation.py` |
| `【Analyze】/analyze.code/analysis2_lat_intensity.py` | `src/stats/analysis2_lat_intensity.py` |
| `【Analyze】/analyze.code/analysis3_hemispheric_asymmetry.py` | `src/stats/analysis3_hemispheric_asymmetry.py` |
| `【Analyze】/analyze.code/analysis4_2d_topology.py` | `src/stats/analysis4_2d_topology.py` |
| `【Analyze】/analyze.code/analysis5_3d_scatter.py` | `src/stats/analysis5_3d_scatter.py` |
| `【Analyze】/analyze.code/direction_histogram.py` | `archive/direction_histogram.py` |
| `【Analyze】/analyze.code/orientation_statistics.py` | `src/stats/orientation_statistics.py` |
| `【Analyze】/analyze.code/orientation_statistics_說明.txt` | `src/stats/orientation_statistics_說明.txt` |
| `【Analyze】/analyze.code/coherence_scatter.py` | `src/stats/coherence_scatter.py` |
| `【Analyze】/analyze.code/coherence_near_region_stats.py` | `src/stats/coherence_near_region_stats.py` |
| `【Analyze】/analyze.code/coherence_probability_summary.py` | `src/stats/coherence_probability_summary.py` |
| `【Analyze】/analyze.code/solar_cycle_stats.py` | `src/stats/solar_cycle_stats.py` |
| `【Analyze】/analyze.code/run_all_results.py` | `pipelines/run_all_results.py` |
| `【Analyze】/analyze.code/solar_cycle_drive_pipeline.py` | `pipelines/solar_cycle_drive_pipeline.py` |
| `【Analyze】/analyze.code/coherence_drive_pipeline.py` | `pipelines/coherence_drive_pipeline.py` |
| `【Analyze】/analyze.code/canny_near_region_gui.py` | `apps/canny_near_region_gui.py` |
| `【Analyze】/analyze.code/canny_timeseries_gui.py` | `apps/canny_timeseries_gui.py` |
| `【Analyze】/analyze.code/coherence_drive_gui.py` | `apps/coherence_drive_gui.py` |
| `【Analyze】/analyze.code/coherence_range_scatter_gui.py` | `apps/coherence_range_scatter_gui.py` |
| `【Analyze】/analyze.code/solar_cycle_drive_gui.py` | `apps/solar_cycle_drive_gui.py` |
| `【Analyze】/analyze.code/fits_brightness_analyzer.py` | `apps/fits_brightness_analyzer.py` |
| `【Analyze】/analyze.code/image_coordinate_picker.py` | `apps/image_coordinate_picker.py` |
| `【Analyze】/analyze.code/image_range_picker.py` | `apps/image_range_picker.py` |
| `test/` | `experiments/` |
| `fits_cache/` | `data/fits_cache/` |
| `Structural Tensor_csv/` | `data/structural_tensor_csv/` |
| `fits_quality_report.csv` | `data/fits_quality_report.csv` |
| `【Process】/process.export/` | `outputs/process/` |
| `【Analyze】/analyze.export/` | `outputs/analyze/` |
| `coherence_output/` | `outputs/coherence/` |
| `solar_cycle_output/` | `outputs/solar_cycle/` |
| `solar_cycle_output_weekly/` | `outputs/solar_cycle_weekly/` |
| `instruction/` | `docs/instruction/` |
| `introduction/` | `docs/introduction/` |

---

## 3. Naming & Path Conventions

1. **Use lowercase ASCII with underscores (`snake_case`)** for new folders and Python files. Avoid brackets (`【】`), spaces, and dots (`.code`, `.export`) in directory names so imports stay simple.
2. **Keep secrets and raw data out of Git:**
   - Google OAuth files live in `src/drive/credentials.json` and `src/drive/token.json` (gitignored).
   - Cached FITS files live in `data/fits_cache/` (gitignored).
3. **Resolving project paths in scripts:**
   - From `pipelines/` or `apps/` (one level below root):
     ```python
     _PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
     ```
   - From `src/<subdir>/` (two levels below root):
     ```python
     _SRC_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
     _PROJECT_ROOT = os.path.dirname(_SRC_DIR)
     ```
   - Default paths:
     - FITS cache: `os.path.join(_PROJECT_ROOT, "data", "fits_cache")`
     - Outputs: `os.path.join(_PROJECT_ROOT, "outputs", "<name>")`

---

## 4. Common Commands (from repo root)

```powershell
# Launch GUIs
python apps\retriever_gui.py
python apps\solar_cycle_drive_gui.py
python apps\coherence_drive_gui.py
python apps\canny_near_region_gui.py
python apps\canny_timeseries_gui.py
python apps\coherence_range_scatter_gui.py

# Test Google Drive connection
python src\drive\test_connection.py

# Run batch pipelines
python pipelines\solar_cycle_drive_pipeline.py --help
python pipelines\coherence_drive_pipeline.py --help

# Syntax-check all Python files
python -c "import os, py_compile; [py_compile.compile(os.path.join(r,f), doraise=True) for r,d,fs in os.walk('.') if not any(x in r for x in ('.git','.venv','__pycache__')) for f in fs if f.endswith('.py')]; print('All OK')"
```

---

## 5. Notes & Future Cleanup Ideas

- `docs/instruction/` and `docs/introduction/` both contain Mermaid (`.mmd`) logic diagrams; they can be merged later if you want a single diagram folder.
- `outputs/solar_cycle_weekly/` and `outputs/coherence/Structural Tensor_csv/` are empty placeholders.
- `archive/` holds superseded files (`class1_ingestor.py`, `analysis1_lat_orientation.py`, `direction_histogram.py`) that can be deleted once you confirm nothing references them.

---

# 專案整理手冊 — `Full_disk_solar`（繁體中文版）

本手冊說明 `Full_disk_solar` 重新整理後的資料夾結構、各類檔案的歸檔原則、舊路徑與新路徑的對照表，以及後續維護專案整潔的命名與路徑規範。

---

## 1. 目錄結構與歸檔原則

```text
Full_disk_solar/
├── src/                # 可重複使用的 Python 模組（函式庫，不含獨立 GUI）
│   ├── retriever/      # FITS 檢索、品質篩選、載入與 Google Drive 同步封裝
│   ├── drive/          # Google Drive OAuth 驗證、批次上傳與連線測試
│   ├── processing/     # 日輪定標、CLAHE 增強、結構張量分析與匯出模組
│   ├── features/       # 特徵偵測（Canny 暗條／黑子、Otsu 暗區偵測）
│   └── stats/          # 走向、緯度、南北半球不對稱、同調度與太陽週期統計
├── pipelines/          # 端對端批次 CLI 執行管線
├── apps/               # 所有 Tkinter GUI 與互動式選取工具
├── experiments/        # 一次性視覺化測試、參數掃描與樣本產生腳本
├── data/               # 輸入與中繼資料集（大型檔案已加入 .gitignore）
├── outputs/            # 程式產出的圖表、CSV 報表與疊加影像
├── docs/               # 文件、說明指南、Mermaid 架構圖與流程圖 PNG
├── archive/            # 已被取代的舊版腳本（僅供歷史參考）
├── .gitignore
└── requirements.txt
```

### 新檔案該放在哪裡？
| 檔案類型 | 建議存放位置 |
|---|---|
| 可被其他腳本匯入的共用函式或類別 | `src/<領域>/`（`retriever`、`drive`、`processing`、`features`、`stats`） |
| 端對端批次作業／命令列執行腳本 | `pipelines/` |
| 桌面圖形介面（`tkinter`）或互動式選取工具 | `apps/` |
| 視覺化檢驗、參數測試或原型腳本 | `experiments/<主題>/` |
| 原始 FITS 檔、快取下載資料、中繼 CSV | `data/` |
| 繪圖結果、統計報告、匯出影像或批次成果 | `outputs/<管線名稱>/` |
| Markdown 筆記、架構圖、使用手冊 | `docs/` |
| 已被取代、僅保留參考的舊腳本 | `archive/` |

---

## 2. 舊路徑 → 新路徑對照表

| 舊路徑 | 新路徑 |
|---|---|
| `retriever/` | `src/retriever/` |
| `retriever/retriever_gui.py` | `apps/retriever_gui.py` |
| `drive/` | `src/drive/` |
| `【Process】/process.code/class1_ingestor.py` | `archive/class1_ingestor.py` |
| `【Process】/process.code/class2_calibrator.py` | `src/processing/class2_calibrator.py` |
| `【Process】/process.code/class3_analyze.py` | `src/processing/class3_analyze.py` |
| `【Process】/process.code/class4_export.py` | `src/processing/class4_export.py` |
| `【Process】/process.code/generate_logic_diagrams.py` | `src/processing/generate_logic_diagrams.py` |
| `【Process】/process.code/main.py` | `pipelines/process_main.py` |
| `【Analyze】/analyze.code/canny_feature_detector.py` | `src/features/canny_feature_detector.py` |
| `【Analyze】/analyze.code/otsu_dark_region_detector.py` | `src/features/otsu_dark_region_detector.py` |
| `【Analyze】/analyze.code/analysis1_direction.py` | `src/stats/analysis1_direction.py` |
| `【Analyze】/analyze.code/analysis1_lat_orientation.py` | `archive/analysis1_lat_orientation.py` |
| `【Analyze】/analyze.code/analysis2_lat_intensity.py` | `src/stats/analysis2_lat_intensity.py` |
| `【Analyze】/analyze.code/analysis3_hemispheric_asymmetry.py` | `src/stats/analysis3_hemispheric_asymmetry.py` |
| `【Analyze】/analyze.code/analysis4_2d_topology.py` | `src/stats/analysis4_2d_topology.py` |
| `【Analyze】/analyze.code/analysis5_3d_scatter.py` | `src/stats/analysis5_3d_scatter.py` |
| `【Analyze】/analyze.code/direction_histogram.py` | `archive/direction_histogram.py` |
| `【Analyze】/analyze.code/orientation_statistics.py` | `src/stats/orientation_statistics.py` |
| `【Analyze】/analyze.code/orientation_statistics_說明.txt` | `src/stats/orientation_statistics_說明.txt` |
| `【Analyze】/analyze.code/coherence_scatter.py` | `src/stats/coherence_scatter.py` |
| `【Analyze】/analyze.code/coherence_near_region_stats.py` | `src/stats/coherence_near_region_stats.py` |
| `【Analyze】/analyze.code/coherence_probability_summary.py` | `src/stats/coherence_probability_summary.py` |
| `【Analyze】/analyze.code/solar_cycle_stats.py` | `src/stats/solar_cycle_stats.py` |
| `【Analyze】/analyze.code/run_all_results.py` | `pipelines/run_all_results.py` |
| `【Analyze】/analyze.code/solar_cycle_drive_pipeline.py` | `pipelines/solar_cycle_drive_pipeline.py` |
| `【Analyze】/analyze.code/coherence_drive_pipeline.py` | `pipelines/coherence_drive_pipeline.py` |
| `【Analyze】/analyze.code/canny_near_region_gui.py` | `apps/canny_near_region_gui.py` |
| `【Analyze】/analyze.code/canny_timeseries_gui.py` | `apps/canny_timeseries_gui.py` |
| `【Analyze】/analyze.code/coherence_drive_gui.py` | `apps/coherence_drive_gui.py` |
| `【Analyze】/analyze.code/coherence_range_scatter_gui.py` | `apps/coherence_range_scatter_gui.py` |
| `【Analyze】/analyze.code/solar_cycle_drive_gui.py` | `apps/solar_cycle_drive_gui.py` |
| `【Analyze】/analyze.code/fits_brightness_analyzer.py` | `apps/fits_brightness_analyzer.py` |
| `【Analyze】/analyze.code/image_coordinate_picker.py` | `apps/image_coordinate_picker.py` |
| `【Analyze】/analyze.code/image_range_picker.py` | `apps/image_range_picker.py` |
| `test/` | `experiments/` |
| `fits_cache/` | `data/fits_cache/` |
| `Structural Tensor_csv/` | `data/structural_tensor_csv/` |
| `fits_quality_report.csv` | `data/fits_quality_report.csv` |
| `【Process】/process.export/` | `outputs/process/` |
| `【Analyze】/analyze.export/` | `outputs/analyze/` |
| `coherence_output/` | `outputs/coherence/` |
| `solar_cycle_output/` | `outputs/solar_cycle/` |
| `solar_cycle_output_weekly/` | `outputs/solar_cycle_weekly/` |
| `instruction/` | `docs/instruction/` |
| `introduction/` | `docs/introduction/` |

---

## 3. 命名與路徑規範

1. **新資料夾與 Python 檔請使用小寫英文加底線（`snake_case`）**：避免在目錄名稱使用括號（`【】`）、空白與小數點（`.code`、`.export`），以利 Python 正常匯入。
2. **機密憑證與大型原始資料不進 Git**：
   - Google OAuth 憑證位於 `src/drive/credentials.json` 與 `src/drive/token.json`（已列入 `.gitignore`）。
   - FITS 快取檔案位於 `data/fits_cache/`（已列入 `.gitignore`）。
3. **腳本中取得專案根目錄的方式**：
   - 位於 `pipelines/` 或 `apps/`（根目錄下一層）：
     ```python
     _PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
     ```
   - 位於 `src/<子資料夾>/`（根目錄下兩層）：
     ```python
     _SRC_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
     _PROJECT_ROOT = os.path.dirname(_SRC_DIR)
     ```
   - 預設資料／輸出路徑：
     - FITS 快取：`os.path.join(_PROJECT_ROOT, "data", "fits_cache")`
     - 輸出結果：`os.path.join(_PROJECT_ROOT, "outputs", "<名稱>")`

---

## 4. 常用執行指令（於專案根目錄執行）

```powershell
# 啟動 GUI 工具
python apps\retriever_gui.py
python apps\solar_cycle_drive_gui.py
python apps\coherence_drive_gui.py
python apps\canny_near_region_gui.py
python apps\canny_timeseries_gui.py
python apps\coherence_range_scatter_gui.py

# 測試 Google Drive 連線
python src\drive\test_connection.py

# 執行批次管線
python pipelines\solar_cycle_drive_pipeline.py --help
python pipelines\coherence_drive_pipeline.py --help

# 檢查所有 Python 檔案語法
python -c "import os, py_compile; [py_compile.compile(os.path.join(r,f), doraise=True) for r,d,fs in os.walk('.') if not any(x in r for x in ('.git','.venv','__pycache__')) for f in fs if f.endswith('.py')]; print('All OK')"
```

---

## 5. 備註與後續可清理項目

- `docs/instruction/` 與 `docs/introduction/` 都包含重複的 Mermaid（`.mmd`）邏輯圖，日後若想統一管理可以合併為單一資料夾。
- `outputs/solar_cycle_weekly/` 與 `outputs/coherence/Structural Tensor_csv/` 目前為空白預留資料夾。
- `archive/` 中的舊版檔案（`class1_ingestor.py`、`analysis1_lat_orientation.py`、`direction_histogram.py`）在確認沒有任何地方引用後，可以視需求刪除。
