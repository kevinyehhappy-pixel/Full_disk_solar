"""
main.py
全日面太陽 H-alpha 紋理與走向分析管線執行主入口 (Solar Whole-Disk Pipeline Runner)
整合 Class 1 至 Class 4，支援 SunPy 線上檢索或本機 FITS 處理，
具備四向 16px 滑動重疊切割 (50% 空間過取樣) 與自適應四叉樹 16px 細分重算機制，
自動導出特徵至 【Process】/process.export/ 與事後統計至 【Analyze】/analyze.export/，並以 matplotlib 呈現成果。
"""

import os
import sys
import argparse
from typing import Optional
import numpy as np

# 確保可正確匯入 【Analyze】 分析模組 (含已移轉之 direction_histogram)
_CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(os.path.dirname(_CURRENT_DIR))
_ANALYZE_DIR = os.path.join(_PROJECT_ROOT, "【Analyze】", "analyze.code")
if _ANALYZE_DIR not in sys.path:
    sys.path.insert(0, _ANALYZE_DIR)

from direction_histogram import export_direction_histogram
<<<<<<< HEAD
from orientation_statistics import export_orientation_statistics
=======
>>>>>>> 531c4a0ef49a08eaf3a1ab4c92f9e5374978bff7

# 匯入四大核心 Classes
from class1_ingestor import SolarSunPyIngestor
from class2_calibrator import SolarDiskCalibrator
from class3_analyze import SolarStructureTensorAnalyzer
from class4_export import SolarResultExporter


def run_pipeline(start_time: str = "2024-05-10 12:00:00",
                 end_time: str = "2024-05-10 12:15:00",
                 instrument: str = "GONG",
                 wavelength: float = 6562.8,
                 patch_size: int = 32,
                 stride: int = 16,
                 clip_limit: float = 3.0,
                 disk_margin: float = 0.92,
                 coherence_min: float = 0.025,
                 export_dir: Optional[str] = None,
                 enable_refinement: bool = True,
                 show_gui: bool = True):
    """
    執行完整端到端太陽紋理與走向分析管線
    :param patch_size: 基礎方格邊長 (預設 32 px)
    :param stride: 滑動步長 (預設 16 px，向四面移動 16px 達成 50% 空間重疊過取樣)
    :param coherence_min: 同調度篩選門檻 (預設 0.025，低於此值進入 16px 細分重算)
    :param enable_refinement: 是否啟用 16px 自適應四叉樹細分拯救機制 (預設 True)
    """
    print("=" * 70)
    print("  全日面太陽 H-alpha 紋理與走向分析管線 (Solar Whole-Disk Pipeline)")
    print("=" * 70)

<<<<<<< HEAD
    # 規範目錄路徑
    if export_dir is None:
        export_dir = os.path.join(_PROJECT_ROOT, "【Process】", "process.export")
=======
    # 規範目錄路徑 (依日期建立專屬資料夾，使 process.data 與 process.image 井然有序)
    date_tag = start_time[:10].replace("-", "")
    if export_dir is None:
        export_dir = os.path.join(_PROJECT_ROOT, "【Process】", "process.export", date_tag)
>>>>>>> 531c4a0ef49a08eaf3a1ab4c92f9e5374978bff7
    analyze_export_dir = os.path.join(_PROJECT_ROOT, "【Analyze】", "analyze.export")

    # -------------------------------------------------------------
    # 步驟一：Class 1 - 數據檢索、全日面篩選與匯入
    # -------------------------------------------------------------
    print("\n>>> [模組一] 啟動 SolarSunPyIngestor...")
    ingestor = SolarSunPyIngestor(
        start_time=start_time,
        end_time=end_time,
        instrument=instrument,
        wavelength=wavelength,
        download_dir=os.path.join(_PROJECT_ROOT, "fits_cache")
    )
    gray_img, meta_dict = ingestor.get_processed_gray()
    base_name = f"solar_{instrument}_{start_time[:10].replace('-', '')}"
    if meta_dict.get("fits_path"):
        f_base = os.path.splitext(os.path.basename(meta_dict["fits_path"]))[0]
        if f_base.endswith(".fits") or f_base.endswith(".fit"):
            f_base = os.path.splitext(f_base)[0]
        base_name = f_base

    # -------------------------------------------------------------
<<<<<<< HEAD
    # 步驟二：Class 2 - FITS 天文定標、CLAHE 預處理與 50% 重疊網格切割 (更動 2)
    # -------------------------------------------------------------
    print("\n>>> [模組二] 啟動 SolarDiskCalibrator...")
    calibrator = SolarDiskCalibrator(
        patch_size=patch_size,
        stride=stride,
=======
    # 步驟二：Class 2 - FITS 天文定標與 CLAHE 預處理底圖生成
    # -------------------------------------------------------------
    print("\n>>> [模組二] 啟動 SolarDiskCalibrator...")
    calibrator = SolarDiskCalibrator(
        patch_size=32,
        stride=16,
>>>>>>> 531c4a0ef49a08eaf3a1ab4c92f9e5374978bff7
        clip_limit=clip_limit,
        tile_grid_size=(8, 8),
        disk_margin_ratio=disk_margin
    )
<<<<<<< HEAD
    enhanced_img, blurred_img, geom, patches = calibrator.process(gray_img, meta_dict=meta_dict)

    # -------------------------------------------------------------
    # 步驟三：Class 3 - Sobel 梯度與自適應多尺度結構張量特徵求解 (更動 3)
    # -------------------------------------------------------------
    print("\n>>> [模組三] 啟動 SolarStructureTensorAnalyzer (多尺度自適應求解)...")
    analyzer = SolarStructureTensorAnalyzer(ksize=3)
    results_arr = analyzer.analyze(
        blurred_img=blurred_img,
        patches=patches,
=======
    xc, yc, R, b0_deg = calibrator.calibrate_geometry(gray_img, meta_dict)
    enhanced_img, blurred_img = calibrator.apply_clahe_enhancement(gray_img)
    geom = (xc, yc, R, b0_deg)

    # -------------------------------------------------------------
    # 步驟三：Class 3 - 直接分析 45x45 與 32x32 雙尺度結構張量特徵求解
    # -------------------------------------------------------------
    print("\n>>> [模組三] 啟動 SolarStructureTensorAnalyzer (45x45 & 32x32 雙尺度獨立分析)...")
    analyzer = SolarStructureTensorAnalyzer(ksize=3)
    results_arr, results_dict = analyzer.analyze(
        blurred_img=blurred_img,
>>>>>>> 531c4a0ef49a08eaf3a1ab4c92f9e5374978bff7
        geom=geom,
        calibrator=calibrator,
        gray_img=gray_img,
        enhanced_img=enhanced_img,
<<<<<<< HEAD
        min_coherence=coherence_min,
        enable_refinement=enable_refinement
=======
        patch_sizes=[45, 32],
        strides={45: 22, 32: 16},
        min_coherence=coherence_min
>>>>>>> 531c4a0ef49a08eaf3a1ab4c92f9e5374978bff7
    )
    
    # 執行風花圖分析 (輸出至 【Analyze】/analyze.export/direction_analysis)
    hist_dir = os.path.normpath(os.path.join(analyze_export_dir, "direction_analysis"))
    print(f"[方向統計] 輸出位置：{os.path.abspath(hist_dir)}")
    export_direction_histogram(
        results_arr,
        output_dir=hist_dir,
        base_name=base_name,
        coherence_min=0.1,
        bin_width=10,
    )
<<<<<<< HEAD
    orientation_stats = export_orientation_statistics(
        results_arr,
        calibrator=calibrator,
        output_dir=os.path.join(analyze_export_dir, "orientation_statistics"),
        base_name=base_name,
        coherence_min=coherence_min,
        base_patch_size=patch_size,
    )

    # -------------------------------------------------------------
    # 步驟四：Class 4 - 數據輸出、向量疊加渲染與可視化檢驗 (【Process】/process.export)
=======

    # -------------------------------------------------------------
    # 步驟四：Class 4 - 雙尺度數據輸出、走向疊加渲染與三圖比較 (【Process】/process.export)
>>>>>>> 531c4a0ef49a08eaf3a1ab4c92f9e5374978bff7
    # -------------------------------------------------------------
    print("\n>>> [模組四] 啟動 SolarResultExporter...")
    exporter = SolarResultExporter(
        export_dir=export_dir,
        coherence_min_display=coherence_min
    )
    outputs = exporter.process(
        enhanced_img=enhanced_img,
<<<<<<< HEAD
        results_arr=results_arr,
=======
        results_input=results_dict,
>>>>>>> 531c4a0ef49a08eaf3a1ab4c92f9e5374978bff7
        geom=geom,
        base_name=base_name,
        show_gui=show_gui
    )
<<<<<<< HEAD
    outputs["orientation_statistics_csv"] = orientation_stats["csv_path"]
    outputs["orientation_statistics_plots"] = orientation_stats["plot_paths"]
    outputs["background_image_path"] = outputs["background_path"]
=======
>>>>>>> 531c4a0ef49a08eaf3a1ab4c92f9e5374978bff7

    # -------------------------------------------------------------
    # 步驟五：專項後處理分析 (輸出至 【Analyze】/analyze.export)
    # -------------------------------------------------------------
    print("\n>>> [模組五] 啟動專項統計分析 (【Analyze】/analyze.export)...")
    from run_all_results import run_all_post_analyses
    post_outputs = run_all_post_analyses(
<<<<<<< HEAD
        csv_path=outputs["csv_path"],
=======
        csv_path=outputs["csv_32px_path"],
>>>>>>> 531c4a0ef49a08eaf3a1ab4c92f9e5374978bff7
        export_dir=analyze_export_dir,
        show_gui=show_gui
    )
    outputs["post_analysis"] = post_outputs

    print("\n" + "=" * 70)
    print("  [完成] 全日面太陽分析與後處理統計管線運行成功！")
<<<<<<< HEAD
    print(f"  有效特徵方格數: {len(results_arr)} 筆")
    print(f"  .npy 數據檔案: {outputs['npy_path']}")
    print(f"  .csv 特徵清單: {outputs['csv_path']}")
    print(f"  走向疊加 (僅 32px): {outputs['overlay_32px_path']}")
    print(f"  走向疊加 (僅 16px): {outputs['overlay_16px_path']}")
    print(f"  走向疊加 (兩者合併): {outputs['overlay_combined_path']}")
    print(f"  四面板對比檢驗圖: {outputs['comparison_path']}")
    print(f"  後處理統計報告: {post_outputs['report_path']}")
    print(f"  方向集中度統計: {orientation_stats['csv_path']}")
    print(f"  未標記日面底圖: {outputs['background_path']}")
    for plot_path in orientation_stats["plot_paths"]:
        print(f"  方向統計圖: {plot_path}")
=======
    print(f"  有效特徵總筆數: {len(results_arr)} 筆 (45px: {outputs['count_45']} 筆, 32px: {outputs['count_32']} 筆)")
    print(f"  .csv 特徵清單 (45px): {outputs['csv_45px_path']}")
    print(f"  .csv 特徵清單 (32px): {outputs['csv_32px_path']}")
    print(f"  走向疊加 (僅 32px):   {outputs['overlay_32px_path']}")
    print(f"  走向疊加 (僅 45px):   {outputs['overlay_45px_path']}")
    print(f"  三圖比較對照圖:       {outputs['comparison_path']}")
    print(f"  後處理統計報告:       {post_outputs['report_path']}")
>>>>>>> 531c4a0ef49a08eaf3a1ab4c92f9e5374978bff7
    print("=" * 70)

    return outputs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="全日面太陽 H-alpha 紋理與走向分析管線")
    parser.add_argument("--start", type=str, default="2024-05-10 12:00:00", help="搜尋起點時間 (UTC)")
    parser.add_argument("--end", type=str, default="2024-05-10 12:15:00", help="搜尋終點時間 (UTC)")
<<<<<<< HEAD
=======
    parser.add_argument("--dates", nargs="+", type=str, default=None, help="批次執行指定日期清單 (例如 2024-10-03 2025-11-04 2025-05-14)")
>>>>>>> 531c4a0ef49a08eaf3a1ab4c92f9e5374978bff7
    parser.add_argument("--instrument", type=str, default="GONG", help="儀器名稱 (預設 GONG)")
    parser.add_argument("--patch-size", type=int, default=32, help="基礎方格邊長 (預設 32)")
    parser.add_argument("--stride", type=int, default=16, help="空間滑動步長 (預設 16, 達成 50% 重疊)")
    parser.add_argument("--coherence-min", type=float, default=0.025, help="同調度篩選門檻 (預設 0.025)")
<<<<<<< HEAD
    parser.add_argument("--export-dir", type=str, default=None, help="Process 輸出目錄 (預設 【Process】/process.export)")
=======
    parser.add_argument("--export-dir", type=str, default=None, help="Process 輸出目錄 (預設 【Process】/process.export/{YYYYMMDD})")
>>>>>>> 531c4a0ef49a08eaf3a1ab4c92f9e5374978bff7
    parser.add_argument("--no-refinement", action="store_true", help="不啟用 16px 自適應細分重算")
    parser.add_argument("--no-gui", action="store_true", help="不開啟互動圖形視窗 (純背景執行)")

    args = parser.parse_args()
<<<<<<< HEAD
    run_pipeline(
        start_time=args.start,
        end_time=args.end,
        instrument=args.instrument,
        patch_size=args.patch_size,
        stride=args.stride,
        coherence_min=args.coherence_min,
        export_dir=args.export_dir,
        enable_refinement=not args.no_refinement,
        show_gui=not args.no_gui
    )
=======

    if args.dates:
        for d in args.dates:
            # 支援 YYYYMMDD 或 YYYY-MM-DD
            d_clean = d.replace("-", "")
            d_formatted = f"{d_clean[:4]}-{d_clean[4:6]}-{d_clean[6:8]}"
            st = f"{d_formatted} 12:00:00"
            et = f"{d_formatted} 12:15:00"
            print(f"\n{'='*70}\n[批次執行] 開始處理日期: {d_formatted} (時間區間: {st} ~ {et})\n{'='*70}")
            run_pipeline(
                start_time=st,
                end_time=et,
                instrument=args.instrument,
                patch_size=args.patch_size,
                stride=args.stride,
                coherence_min=args.coherence_min,
                export_dir=args.export_dir,
                enable_refinement=not args.no_refinement,
                show_gui=not args.no_gui
            )
    else:
        run_pipeline(
            start_time=args.start,
            end_time=args.end,
            instrument=args.instrument,
            patch_size=args.patch_size,
            stride=args.stride,
            coherence_min=args.coherence_min,
            export_dir=args.export_dir,
            enable_refinement=not args.no_refinement,
            show_gui=not args.no_gui
        )
>>>>>>> 531c4a0ef49a08eaf3a1ab4c92f9e5374978bff7
