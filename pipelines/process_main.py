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
import calendar
from typing import Any, Optional
import numpy as np

# 確保可正確匯入 【Analyze】 分析模組 (含已移轉之 direction_histogram)
_CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(os.path.dirname(_CURRENT_DIR))
_ANALYZE_DIR = os.path.join(_PROJECT_ROOT, "【Analyze】", "analyze.code")
if _ANALYZE_DIR not in sys.path:
    sys.path.insert(0, _ANALYZE_DIR)

<<<<<<< HEAD:pipelines/process_main.py
from direction_histogram import export_direction_histogram
=======
_DRIVE_DIR = os.path.join(_PROJECT_ROOT, "drive")
if _DRIVE_DIR not in sys.path:
    sys.path.insert(0, _DRIVE_DIR)

try:
    from gdrive_uploader import GoogleDriveUploader
    _GDRIVE_IMPORT_ERROR: Optional[ImportError] = None
except ImportError as exc:
    GoogleDriveUploader = None
    _GDRIVE_IMPORT_ERROR = exc

from pipeline.analysis1_direction import export_direction_histogram
>>>>>>> origin/main:【Process】/process.code/main.py

# 匯入四大核心 Classes
from class1_ingestor import SolarSunPyIngestor
from class2_calibrator import SolarDiskCalibrator
from class3_analyze import SolarStructureTensorAnalyzer
from class4_export import SolarResultExporter


def _create_uploader() -> Any:
    """建立 GoogleDriveUploader 實例；若缺少 Google 相依套件則拋出明確提示。"""
    if GoogleDriveUploader is None:
        raise RuntimeError(
            "無法匯入 GoogleDriveUploader，請確認已安裝 Google Drive 相依套件 "
            "(例如執行 `pip install -r drive/requirements.txt`)，"
            f"或加上 `--no-upload` 略過雲端上傳。原始錯誤: {_GDRIVE_IMPORT_ERROR}"
        )
    return GoogleDriveUploader()


def generate_monthly_dates(monthly_start: str, months: int = 11, day: int = 15) -> list[str]:
    """依據起始月份 (YYYY-MM 或 YYYYMM) 產生連續多個月的目標日期清單 (YYYY-MM-DD)，自動依當月天數截斷 day。"""
    if months <= 0:
        raise ValueError(f"months 必須為正整數，收到: {months}")
    if day < 1:
        raise ValueError(f"day 必須 >= 1，收到: {day}")

    cleaned = monthly_start.strip().replace("-", "")
    if len(cleaned) != 6 or not cleaned.isdigit():
        raise ValueError(f"monthly_start 格式錯誤，請使用 YYYY-MM 或 YYYYMM，收到: {monthly_start!r}")

    start_year = int(cleaned[:4])
    start_month = int(cleaned[4:6])
    if not (1 <= start_month <= 12):
        raise ValueError(f"monthly_start 月份必須介於 1~12，收到: {start_month}")

    dates: list[str] = []
    for offset in range(months):
        total_months = (start_year * 12 + (start_month - 1)) + offset
        year = total_months // 12
        month = (total_months % 12) + 1
        max_day = calendar.monthrange(year, month)[1]
        clamped_day = min(day, max_day)
        dates.append(f"{year:04d}-{month:02d}-{clamped_day:02d}")
    return dates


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
                 show_gui: bool = True,
                 auto_upload: bool = True,
                 uploader: Optional[Any] = None,
                 upload_best_fits: bool = True,
                 cleanup_fits: bool = True,
                 run_analyze: bool = True):
    """
    執行完整端到端太陽紋理與走向分析管線
    :param patch_size: 基礎方格邊長 (預設 32 px)
    :param stride: 滑動步長 (預設 16 px，向四面移動 16px 達成 50% 空間重疊過取樣)
    :param coherence_min: 同調度篩選門檻 (預設 0.025，低於此值進入 16px 細分重算)
    :param enable_refinement: 是否啟用 16px 自適應四叉樹細分拯救機制 (預設 True)
    :param auto_upload: 是否於 Class 4 完成後自動上傳至 Google Drive (預設 True)
    :param uploader: 可選的共用 GoogleDriveUploader 實例，避免批次執行重複驗證
    :param upload_best_fits: 是否一併上傳單一最佳 FITS 原始檔 (預設 True)
    :param cleanup_fits: 上傳全數成功後是否清理當日 fits_cache 暫存 (預設 True)
    :param run_analyze: 是否執行步驟五 【Analyze】 專項後處理統計 (預設 True)
    """
    print("=" * 70)
    print("  全日面太陽 H-alpha 紋理與走向分析管線 (Solar Whole-Disk Pipeline)")
    print("=" * 70)

    # 規範目錄路徑 (依日期建立專屬資料夾，使 process.data 與 process.image 井然有序)
    date_tag = start_time[:10].replace("-", "")
    if export_dir is None:
        export_dir = os.path.join(_PROJECT_ROOT, "【Process】", "process.export", date_tag)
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
    # 步驟二：Class 2 - FITS 天文定標與 CLAHE 預處理底圖生成
    # -------------------------------------------------------------
    print("\n>>> [模組二] 啟動 SolarDiskCalibrator...")
    calibrator = SolarDiskCalibrator(
        patch_size=32,
        stride=16,
        clip_limit=clip_limit,
        tile_grid_size=(8, 8),
        disk_margin_ratio=disk_margin
    )
    xc, yc, R, b0_deg = calibrator.calibrate_geometry(gray_img, meta_dict)
    flat_img = calibrator.correct_limb_darkening(
        gray_img,
        raw_float32=meta_dict.get("raw_float32")
    )
    enhanced_img, blurred_img = calibrator.apply_clahe_enhancement(flat_img)
    geom = (xc, yc, R, b0_deg)

    # -------------------------------------------------------------
    # 步驟三：Class 3 - 直接分析 45x45 與 32x32 雙尺度結構張量特徵求解
    # -------------------------------------------------------------
    print("\n>>> [模組三] 啟動 SolarStructureTensorAnalyzer (45x45 & 32x32 雙尺度獨立分析)...")
    analyzer = SolarStructureTensorAnalyzer(ksize=3)
    results_arr, results_dict = analyzer.analyze(
        blurred_img=blurred_img,
        geom=geom,
        calibrator=calibrator,
        gray_img=flat_img,
        enhanced_img=enhanced_img,
        patch_sizes=[45, 32],
        strides={45: 22, 32: 16},
        min_coherence=coherence_min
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

    # -------------------------------------------------------------
    # 步驟四：Class 4 - 雙尺度數據輸出、走向疊加渲染與三圖比較 (【Process】/process.export)
    # -------------------------------------------------------------
    print("\n>>> [模組四] 啟動 SolarResultExporter...")
    exporter = SolarResultExporter(
        export_dir=export_dir,
        coherence_min_display=coherence_min
    )
    outputs = exporter.process(
        enhanced_img=enhanced_img,
        results_input=results_dict,
        geom=geom,
        base_name=base_name,
        show_gui=show_gui
    )
<<<<<<< HEAD:pipelines/process_main.py
=======
    outputs["limb_darkening_stats"] = calibrator.ld_stats

    if auto_upload:
        print("\n>>> [雲端同步] 上傳 Process 輸出至 Google Drive...")
        if uploader is None:
            uploader = _create_uploader()
        upload_summary = uploader.upload_process_outputs(
            date_tag=date_tag,
            outputs=outputs,
            best_fits_path=meta_dict.get("fits_path"),
            cache_dir=os.path.join(_PROJECT_ROOT, "fits_cache"),
            upload_best_fits=upload_best_fits,
            cleanup_fits=cleanup_fits,
        )
        outputs["gdrive_upload"] = upload_summary
        print(
            f"  [Google Drive] uploaded={len(upload_summary.get('uploaded', []))}, "
            f"skipped={len(upload_summary.get('skipped', []))}, "
            f"failed={len(upload_summary.get('failed', []))}, "
            f"deleted_fits={len(upload_summary.get('deleted_fits', []))}, "
            f"all_ok={upload_summary.get('all_ok')}"
        )
    else:
        outputs["gdrive_upload"] = None
        print("\n>>> [雲端同步] 已略過 Google Drive 自動上傳 (--no-upload)")
>>>>>>> origin/main:【Process】/process.code/main.py

    # -------------------------------------------------------------
    # 步驟五：專項後處理分析 (輸出至 【Analyze】/analyze.export)
    # -------------------------------------------------------------
<<<<<<< HEAD:pipelines/process_main.py
    print("\n>>> [模組五] 啟動專項統計分析 (【Analyze】/analyze.export)...")
    from run_all_results import run_all_post_analyses
    post_outputs = run_all_post_analyses(
        csv_path=outputs["csv_32px_path"],
        export_dir=analyze_export_dir,
        show_gui=show_gui
=======
    post_outputs = None
    if run_analyze:
        print("\n>>> [模組五] 啟動專項統計分析 (【Analyze】/analyze.export)...")
        from pipeline.run_all_results import run_all_post_analyses
        post_outputs = run_all_post_analyses(
            csv_path=outputs["csv_32px_path"],
            export_dir=analyze_export_dir,
            show_gui=show_gui
        )
        outputs["post_analysis"] = post_outputs
    else:
        outputs["post_analysis"] = None
        print("\n>>> [模組五] 已略過專項統計分析 (--process-only)")

    report_summary = (
        post_outputs["report_path"]
        if post_outputs is not None
        else "(已略過 --process-only)"
>>>>>>> origin/main:【Process】/process.code/main.py
    )

    print("\n" + "=" * 70)
    print("  [完成] 全日面太陽分析與後處理統計管線運行成功！")
<<<<<<< HEAD:pipelines/process_main.py
=======
    ld_stats = outputs.get("limb_darkening_stats") or {}
    if ld_stats:
        print(
            f"  臨邊昏暗校正:         input={ld_stats.get('input_dtype')}, "
            f"邊緣/中心亮度比 {ld_stats.get('ratio_before_pct', 0.0):.1f}% -> "
            f"{ld_stats.get('ratio_after_pct', 0.0):.1f}%"
        )
>>>>>>> origin/main:【Process】/process.code/main.py
    print(f"  有效特徵總筆數: {len(results_arr)} 筆 (45px: {outputs['count_45']} 筆, 32px: {outputs['count_32']} 筆)")
    print(f"  .csv 特徵清單 (45px): {outputs['csv_45px_path']}")
    print(f"  .csv 特徵清單 (32px): {outputs['csv_32px_path']}")
    print(f"  走向疊加 (僅 32px):   {outputs['overlay_32px_path']}")
    print(f"  走向疊加 (僅 45px):   {outputs['overlay_45px_path']}")
    print(f"  三圖比較對照圖:       {outputs['comparison_path']}")
<<<<<<< HEAD:pipelines/process_main.py
    print(f"  後處理統計報告:       {post_outputs['report_path']}")
=======
    print(f"  後處理統計報告:       {report_summary}")
>>>>>>> origin/main:【Process】/process.code/main.py
    print("=" * 70)

    return outputs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="全日面太陽 H-alpha 紋理與走向分析管線")
    parser.add_argument("--start", type=str, default="2024-05-10 12:00:00", help="搜尋起點時間 (UTC)")
    parser.add_argument("--end", type=str, default="2024-05-10 12:15:00", help="搜尋終點時間 (UTC)")
    parser.add_argument("--dates", nargs="+", type=str, default=None, help="批次執行指定日期清單 (例如 2024-10-03 2025-11-04 2025-05-14)")
<<<<<<< HEAD:pipelines/process_main.py
=======
    parser.add_argument("--monthly-start", type=str, default=None, help="批次連續月份起點 (YYYY-MM 或 YYYYMM，例如 2024-01)")
    parser.add_argument("--months", type=int, default=11, help="連續處理月數 (預設 11)")
    parser.add_argument("--day", type=int, default=15, help="每月目標日期 (預設 15，自動依當月天數截斷)")
>>>>>>> origin/main:【Process】/process.code/main.py
    parser.add_argument("--instrument", type=str, default="GONG", help="儀器名稱 (預設 GONG)")
    parser.add_argument("--patch-size", type=int, default=32, help="基礎方格邊長 (預設 32)")
    parser.add_argument("--stride", type=int, default=16, help="空間滑動步長 (預設 16, 達成 50%% 重疊)")
    parser.add_argument("--coherence-min", type=float, default=0.025, help="同調度篩選門檻 (預設 0.025)")
    parser.add_argument("--export-dir", type=str, default=None, help="Process 輸出目錄 (預設 【Process】/process.export/{YYYYMMDD})")
    parser.add_argument("--no-refinement", action="store_true", help="不啟用 16px 自適應細分重算")
    parser.add_argument("--no-gui", action="store_true", help="不開啟互動圖形視窗 (純背景執行)")
    parser.add_argument("--no-upload", action="store_true", help="停用 Google Drive 自動上傳")
    parser.add_argument("--keep-fits", action="store_true", help="上傳成功後保留本機 fits_cache 暫存檔")
    parser.add_argument("--no-upload-fits", action="store_true", help="僅上傳特徵與圖片，不上傳最佳 FITS 原始檔")
    parser.add_argument("--process-only", action="store_true", help="僅執行 Process 與上傳，略過 【Analyze】 後處理統計")

    args = parser.parse_args()

    if args.dates or args.monthly_start:
        target_dates = (
            args.dates
            if args.dates
            else generate_monthly_dates(args.monthly_start, args.months, args.day)
        )
        shared_uploader = None if args.no_upload else _create_uploader()
        succeeded_dates: list[str] = []
        failed_dates: list[tuple[str, str]] = []

        for idx, d in enumerate(target_dates, start=1):
            # 支援 YYYYMMDD 或 YYYY-MM-DD
            d_clean = d.replace("-", "")
            d_formatted = f"{d_clean[:4]}-{d_clean[4:6]}-{d_clean[6:8]}"
            st = f"{d_formatted} 12:00:00"
            et = f"{d_formatted} 12:15:00"
            print(
                f"\n{'='*70}\n"
                f"[批次執行 {idx}/{len(target_dates)}] 開始處理日期: {d_formatted} (時間區間: {st} ~ {et})\n"
                f"{'='*70}"
            )
            try:
                run_pipeline(
                    start_time=st,
                    end_time=et,
                    instrument=args.instrument,
                    patch_size=args.patch_size,
                    stride=args.stride,
                    coherence_min=args.coherence_min,
                    export_dir=args.export_dir,
                    enable_refinement=not args.no_refinement,
                    show_gui=not args.no_gui,
                    auto_upload=not args.no_upload,
                    uploader=shared_uploader,
                    upload_best_fits=not args.no_upload_fits,
                    cleanup_fits=not args.keep_fits,
                    run_analyze=not args.process_only,
                )
                succeeded_dates.append(d_formatted)
            except Exception as e:
                print(f"\n[批次錯誤] 日期 {d_formatted} 處理失敗，將繼續執行其餘日期: {e}")
                failed_dates.append((d_formatted, str(e)))

        print("\n" + "=" * 70)
        print("  [批次執行總結]")
        print(f"  總計日期數: {len(target_dates)} | 成功: {len(succeeded_dates)} | 失敗: {len(failed_dates)}")
        print(f"  成功日期: {', '.join(succeeded_dates) if succeeded_dates else '(無)'}")
        if failed_dates:
            print("  失敗日期:")
            for fd, err in failed_dates:
                print(f"    - {fd}: {err}")
        else:
            print("  失敗日期: (無)")
        print("=" * 70)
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
            show_gui=not args.no_gui,
            auto_upload=not args.no_upload,
            upload_best_fits=not args.no_upload_fits,
            cleanup_fits=not args.keep_fits,
            run_analyze=not args.process_only,
        )
