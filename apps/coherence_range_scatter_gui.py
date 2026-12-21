"""Choose an image and feature CSV, select regions, and plot their centers."""

import csv
import datetime
import math
import os
import re
import tkinter as tk
from tkinter import filedialog, messagebox
from tkinter import ttk
from typing import Dict, List, Optional, Tuple

import sys
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_SCRIPT_DIR)
_STATS_DIR = os.path.join(_PROJECT_ROOT, "src", "stats")
for _p in (_SCRIPT_DIR, _STATS_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from coherence_scatter import (
    load_patch_coordinates,
    plot_coherence_distribution,
    plot_coherence_scatter,
    validate_coordinates_fit_image,
)
from image_coordinate_picker import load_image
from image_range_picker import (
    GRID_CELL_SIZE,
    ImageRangeSelectionCancelled,
    REGION_CATEGORIES,
    RegionClassificationCancelled,
    get_selectable_image_ranges,
    group_image_ranges,
    image_ranges_json_path,
    load_image_range_data,
    pick_image_ranges,
    save_image_ranges,
)


def _extract_observation_date(*paths: str) -> str:
    for path in paths:
        filename = os.path.basename(path)
        for match in re.finditer(
            r"(?<!\d)(20\d{2})[-_]?(\d{2})[-_]?(\d{2})"
            r"(?:[T_-]?\d{6})?(?!\d)",
            filename,
        ):
            try:
                date = datetime.date(
                    int(match.group(1)),
                    int(match.group(2)),
                    int(match.group(3)),
                )
            except ValueError:
                continue
            return date.isoformat()
    raise ValueError(
        "無法從 CSV 或底圖檔名辨識觀測日期；檔名需包含 YYYYMMDD "
        "或 YYYY-MM-DD，例如 20240510_features.csv。"
    )


def _read_patch_sizes(csv_path: str) -> List[str]:
    with open(csv_path, newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames is None or "patch_size" not in reader.fieldnames:
            raise ValueError("特徵 CSV 缺少 patch_size 欄位，無法建立輸出資料夾。")

        patch_sizes = set()
        for line_number, row in enumerate(reader, start=2):
            try:
                patch_size = float(row["patch_size"])
            except (TypeError, ValueError) as error:
                raise ValueError(
                    f"CSV 第 {line_number} 列的 patch_size 無效。"
                ) from error
            if not math.isfinite(patch_size) or patch_size <= 0:
                raise ValueError(
                    f"CSV 第 {line_number} 列的 patch_size 必須是正數。"
                )
            patch_sizes.add(f"{patch_size:g}")

    if not patch_sizes:
        raise ValueError("特徵 CSV 沒有可用的 patch_size 資料。")
    return sorted(patch_sizes, key=float)


def _analysis_output_directory(
    output_root: Optional[str],
    csv_path: str,
    image_path: str,
    top_percent: float,
    bottom_percent: float,
) -> str:
    observation_date = _extract_observation_date(csv_path, image_path)
    patch_sizes = "-".join(_read_patch_sizes(csv_path))
    folder_name = (
        f"{observation_date}_patch{patch_sizes}px_"
        f"top{top_percent:g}pct_bottom{bottom_percent:g}pct_coherence"
    )
    root = os.path.abspath(
        output_root or os.path.dirname(os.path.abspath(csv_path))
    )
    return os.path.join(root, folder_name)


def _parse_top_percent(value: str) -> float:
    try:
        top_percent = float(_normalize_decimal_input(value))
    except ValueError as error:
        raise ValueError("請輸入數字，例如 5 或 12.5；小數點可用 . 或 ,。") from error

    if not math.isfinite(top_percent) or not 0.0 < top_percent <= 100.0:
        raise ValueError("百分比必須大於 0 且不超過 100。")
    return top_percent


def _parse_bottom_percent(value: str) -> float:
    try:
        bottom_percent = float(_normalize_decimal_input(value))
    except ValueError as error:
        raise ValueError("請輸入數字，例如 5 或 12.5；小數點可用 . 或 ,。") from error

    if not math.isfinite(bottom_percent) or not 0.0 <= bottom_percent <= 100.0:
        raise ValueError("底標百分比必須介於 0 至 100。")
    return bottom_percent


def _normalize_decimal_input(value: str) -> str:
    return value.strip().replace(",", ".").replace("．", ".").replace("。", ".")


def _is_decimal_entry_value(value: str) -> bool:
    normalized = _normalize_decimal_input(value)
    if normalized.count(".") > 1:
        return False
    integer_part, separator, fractional_part = normalized.partition(".")
    return (
        (not integer_part or integer_part.isascii() and integer_part.isdigit())
        and (
            not separator
            or not fractional_part
            or fractional_part.isascii() and fractional_part.isdigit()
        )
    )


def _region_bounds(
    ranges: List[Tuple[int, int, int, int]],
) -> Tuple[int, int, int, int]:
    return (
        min(region[0] for region in ranges),
        min(region[1] for region in ranges),
        max(region[2] for region in ranges),
        max(region[3] for region in ranges),
    )


def _region_anchor(ranges: List[Tuple[int, int, int, int]]) -> Tuple[int, int]:
    first_cell = min(ranges, key=lambda region: (region[1], region[0]))
    return first_cell[0], first_cell[1]


def _all_regions_classified(
    ranges: List[Tuple[int, int, int, int]],
    classifications: Dict[Tuple[int, int], str],
) -> bool:
    components = group_image_ranges(ranges)
    return bool(components) and all(
        _region_anchor(component) in classifications
        for component in components
    )


def _background_feature_rows(
    csv_path: str,
    selectable_ranges: List[Tuple[int, int, int, int]],
    selected_ranges: List[Tuple[int, int, int, int]],
) -> Tuple[List[str], List[Dict[str, Optional[str]]]]:
    selectable_cells = {
        (x1 // GRID_CELL_SIZE, y1 // GRID_CELL_SIZE)
        for x1, y1, _, _ in selectable_ranges
    }
    selected_cells = {
        (x1 // GRID_CELL_SIZE, y1 // GRID_CELL_SIZE)
        for x1, y1, _, _ in selected_ranges
    }

    with open(csv_path, newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames is None:
            raise ValueError("特徵 CSV 缺少標題列，無法產生背景 CSV。")
        missing = {"center_x", "center_y", "coherence"}.difference(
            reader.fieldnames
        )
        if missing:
            raise ValueError(
                "特徵 CSV 缺少背景分類必要欄位："
                + ", ".join(sorted(missing))
            )

        background_rows: List[Dict[str, Optional[str]]] = []
        for line_number, row in enumerate(reader, start=2):
            try:
                center_x = float(row["center_x"])
                center_y = float(row["center_y"])
                coherence = float(row["coherence"])
            except (TypeError, ValueError) as error:
                raise ValueError(
                    f"CSV 第 {line_number} 列的座標或 coherence 無效。"
                ) from error

            if not all(
                math.isfinite(value)
                for value in (center_x, center_y, coherence)
            ):
                continue
            cell = (
                math.floor(center_x / GRID_CELL_SIZE),
                math.floor(center_y / GRID_CELL_SIZE),
            )
            if cell in selectable_cells and cell not in selected_cells:
                background_rows.append(row)

        return list(reader.fieldnames), background_rows


def _save_background_csv(
    csv_path: str,
    source_csv_path: str,
    selectable_ranges: List[Tuple[int, int, int, int]],
    selected_ranges: List[Tuple[int, int, int, int]],
) -> int:
    fieldnames, background_rows = _background_feature_rows(
        source_csv_path,
        selectable_ranges,
        selected_ranges,
    )
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(background_rows)
    return len(background_rows)


def _choose_region_category(
    parent: tk.Tk,
    region_number: int,
    region_count: int,
    region_ranges: List[Tuple[int, int, int, int]],
    current_category: Optional[str],
) -> Optional[str]:
    x1, y1, x2, y2 = _region_bounds(region_ranges)
    window = tk.Toplevel(parent)
    window.title(f"分類日面區域 {region_number}/{region_count}")
    window.resizable(False, False)

    category = tk.StringVar(value=current_category or "")
    tk.Label(
        window,
        text=(
            f"區域 {region_number}/{region_count}（{len(region_ranges)} 個方格）\n"
            f"座標範圍：x={x1}–{x2}, y={y1}–{y2}\n\n"
            "請選擇此區域的類別："
        ),
        justify="left",
        anchor="w",
    ).grid(row=0, column=0, columnspan=2, padx=16, pady=(14, 8), sticky="w")
    selector = ttk.Combobox(
        window,
        textvariable=category,
        values=REGION_CATEGORIES,
        state="readonly",
        width=24,
    )
    selector.grid(row=1, column=0, columnspan=2, padx=16, pady=6, sticky="ew")

    result: Dict[str, Optional[str]] = {"category": None}

    def accept() -> None:
        result["category"] = category.get()
        window.destroy()

    def cancel() -> None:
        window.destroy()

    confirm_button = tk.Button(
        window,
        text="確定",
        command=accept,
        width=10,
        state=tk.NORMAL if current_category in REGION_CATEGORIES else tk.DISABLED,
    )
    confirm_button.grid(row=2, column=0, padx=(16, 6), pady=(8, 14))
    tk.Button(window, text="取消", command=cancel, width=10).grid(
        row=2, column=1, padx=(6, 16), pady=(8, 14)
    )

    def enable_confirmation(_event: object) -> None:
        del _event
        confirm_button.configure(state=tk.NORMAL)

    selector.bind("<<ComboboxSelected>>", enable_confirmation)
    window.protocol("WM_DELETE_WINDOW", cancel)
    window.grab_set()
    window.lift()
    parent.wait_window(window)
    return result["category"]


def main() -> None:
    root = tk.Tk()
    root.title("框選影像區域、分類並繪製散佈圖")
    root.resizable(False, False)

    image_path = tk.StringVar()
    csv_path = tk.StringVar()
    output_directory = tk.StringVar()
    export_background_csv = tk.BooleanVar(value=False)
    background_csv_path = tk.StringVar()
    top_percent = tk.StringVar(value="5")
    bottom_percent = tk.StringVar(value="5")
    decimal_entry_validator = root.register(_is_decimal_entry_value)
    overlay_background = tk.BooleanVar(value=True)
    skip_analysis_output_saving = tk.BooleanVar(value=False)
    skip_selection_record_saving = tk.BooleanVar(value=False)
    generate_scatter_graph = tk.BooleanVar(value=True)
    generate_distribution_graph = tk.BooleanVar(value=True)
    generate_probability_graph = tk.BooleanVar(value=True)
    generate_category_comparison_graph = tk.BooleanVar(value=True)
    omit_zero_zero_probability_regions = tk.BooleanVar(value=False)
    distribution_show_mean = tk.BooleanVar(value=True)
    distribution_show_median = tk.BooleanVar(value=True)
    distribution_show_top_threshold = tk.BooleanVar(value=True)
    distribution_show_bottom_threshold = tk.BooleanVar(value=True)
    category_comparison_categories = {
        category: tk.BooleanVar(value=True)
        for category in REGION_CATEGORIES
    }
    probability_show_within_region_rate = tk.BooleanVar(value=True)
    probability_show_high_coherence_share = tk.BooleanVar(value=True)
    scatter_show_coherence_legend = tk.BooleanVar(value=True)
    scatter_show_selected_regions = tk.BooleanVar(value=True)
    chart_option_groups = []

    def update_chart_option_visibility() -> None:
        visible_groups = [
            (generate_distribution_graph, chart_option_groups[0]),
            (
                generate_category_comparison_graph,
                chart_option_groups[1],
            ),
            (generate_probability_graph, chart_option_groups[2]),
            (generate_scatter_graph, chart_option_groups[3]),
        ]
        selected_groups = [
            group
            for enabled, group in visible_groups
            if enabled.get()
        ]
        if not selected_groups:
            chart_settings_frame.grid_remove()
            return

        chart_settings_frame.grid()
        for _, group in visible_groups:
            group.grid_remove()
        for row, group in enumerate(selected_groups):
            group.grid(
                row=row,
                column=0,
                columnspan=2,
                padx=4,
                pady=2,
                sticky="ew",
            )

    def browse_image() -> None:
        selected_path = filedialog.askopenfilename(
            parent=root,
            title="選擇底圖",
            filetypes=[
                ("影像檔案", "*.png *.jpg *.jpeg *.tif *.tiff *.bmp"),
                ("所有檔案", "*.*"),
            ],
        )
        if selected_path:
            image_path.set(selected_path)

    def browse_csv() -> None:
        selected_path = filedialog.askopenfilename(
            parent=root,
            title="選擇 coherence 特徵 CSV",
            filetypes=[("CSV 檔案", "*.csv"), ("所有檔案", "*.*")],
        )
        if selected_path:
            csv_path.set(selected_path)

    def browse_background_csv() -> None:
        source_csv_path = csv_path.get().strip()
        if source_csv_path:
            source_stem = os.path.splitext(os.path.basename(source_csv_path))[0]
            if source_stem.endswith("_features"):
                background_name = f"{source_stem[:-len('_features')]}_background.csv"
            else:
                background_name = f"{source_stem}_background.csv"
            initial_directory = os.path.dirname(os.path.abspath(source_csv_path))
        else:
            background_name = "background.csv"
            initial_directory = os.getcwd()

        selected_path = filedialog.asksaveasfilename(
            parent=root,
            title="設定背景 CSV 儲存位置",
            initialdir=initial_directory,
            initialfile=background_name,
            defaultextension=".csv",
            filetypes=[("CSV 檔案", "*.csv"), ("所有檔案", "*.*")],
        )
        if selected_path:
            background_csv_path.set(selected_path)

    def browse_output() -> None:
        selected_path = filedialog.askdirectory(
            parent=root,
            title="選擇圖表與統計資料的輸出資料夾",
            mustexist=True,
        )
        if selected_path:
            output_directory.set(selected_path)

    def start_workflow() -> None:
        selected_image = image_path.get().strip()
        selected_csv = csv_path.get().strip()
        selected_output_root = output_directory.get().strip() or None
        save_background_csv = export_background_csv.get()
        selected_background_csv_path = background_csv_path.get().strip()
        save_analysis_outputs = not skip_analysis_output_saving.get()
        save_selection_record = not skip_selection_record_saving.get()
        create_scatter_graph = generate_scatter_graph.get()
        create_distribution_graph = generate_distribution_graph.get()
        create_probability_graph = generate_probability_graph.get()
        create_category_comparison_graph = (
            generate_category_comparison_graph.get()
        )
        selected_category_comparison_categories = [
            category
            for category, enabled in category_comparison_categories.items()
            if enabled.get()
        ]
        create_any_graph = any(
            (
                create_scatter_graph,
                create_distribution_graph,
                create_probability_graph,
                create_category_comparison_graph,
            )
        )
        needs_csv = create_any_graph or save_background_csv
        needs_image_for_output = (
            (create_scatter_graph and overlay_background.get())
            or create_probability_graph
            or create_category_comparison_graph
            or save_background_csv
        )
        select_regions = (
            create_probability_graph
            or create_category_comparison_graph
            or save_background_csv
            or (not create_any_graph and bool(selected_image))
        )
        omit_zero_zero_regions = omit_zero_zero_probability_regions.get()
        try:
            selected_top_percent = _parse_top_percent(top_percent.get())
            selected_bottom_percent = _parse_bottom_percent(bottom_percent.get())
        except ValueError as error:
            messagebox.showerror("百分比格式錯誤", str(error), parent=root)
            return
        if selected_top_percent + selected_bottom_percent > 100.0:
            messagebox.showerror(
                "百分比格式錯誤",
                "頂標與底標百分比加總不可超過 100。",
                parent=root,
            )
            return
        if (
            create_category_comparison_graph
            and not selected_category_comparison_categories
        ):
            messagebox.showerror(
                "圖表內容未選擇",
                "類別比較圖至少要選擇一種結構分類。",
                parent=root,
            )
            return
        if create_probability_graph and not (
            probability_show_within_region_rate.get()
            or probability_show_high_coherence_share.get()
        ):
            messagebox.showerror(
                "圖表內容未選擇",
                "區域機率圖至少要選擇一種比例資訊。",
                parent=root,
            )
            return

        if not create_any_graph and not save_background_csv and not selected_image:
            messagebox.showerror(
                "缺少輸入",
                "請至少選擇一項圖表、勾選背景 CSV 匯出，或提供底圖進行分類。",
                parent=root,
            )
            return
        if needs_csv and not selected_csv:
            messagebox.showerror(
                "缺少特徵 CSV",
                "目前選取的 coherence 圖表或背景 CSV 匯出需要特徵 CSV。",
                parent=root,
            )
            return
        if needs_image_for_output and not selected_image:
            messagebox.showerror(
                "缺少底圖",
                "目前選取的圖表功能或背景 CSV 匯出需要底圖；"
                "若只生成散佈圖／分布圖，請關閉底圖疊圖與區域圖表。",
                parent=root,
            )
            return
        if selected_image and not os.path.isfile(selected_image):
            messagebox.showerror(
                "找不到底圖",
                f"底圖檔案不存在：\n{selected_image}",
                parent=root,
            )
            return
        if selected_csv and not os.path.isfile(selected_csv):
            messagebox.showerror(
                "找不到 CSV",
                f"CSV 檔案不存在：\n{selected_csv}",
                parent=root,
            )
            return

        if save_background_csv:
            if not selected_background_csv_path:
                messagebox.showerror(
                    "缺少背景 CSV 儲存位置",
                    "請勾選背景 CSV 匯出後，設定 CSV 儲存路徑。",
                    parent=root,
                )
                return
            selected_background_csv_path = os.path.abspath(
                selected_background_csv_path
            )
            if os.path.splitext(selected_background_csv_path)[1].lower() != ".csv":
                messagebox.showerror(
                    "背景 CSV 路徑無效",
                    "背景輸出檔案必須使用 .csv 副檔名。",
                    parent=root,
                )
                return
            normalized_destination = os.path.normcase(
                os.path.realpath(selected_background_csv_path)
            )
            protected_inputs = {
                os.path.normcase(os.path.realpath(os.path.abspath(path)))
                for path in (selected_image, selected_csv)
            }
            if normalized_destination in protected_inputs:
                messagebox.showerror(
                    "背景 CSV 路徑無效",
                    "背景 CSV 不可覆寫底圖或輸入特徵 CSV。",
                    parent=root,
                )
                return
            if os.path.isdir(selected_background_csv_path):
                messagebox.showerror(
                    "背景 CSV 路徑無效",
                    "請選擇檔案路徑，而非資料夾。",
                    parent=root,
                )
                return
            if os.path.exists(selected_background_csv_path) and not messagebox.askyesno(
                "覆寫背景 CSV？",
                f"檔案已存在：\n{selected_background_csv_path}\n\n是否覆寫？",
                parent=root,
            ):
                return

        try:
            coordinates = (
                load_patch_coordinates(selected_csv) if needs_csv else None
            )
            source_image = load_image(selected_image) if selected_image else None
            if source_image is not None:
                image_height, image_width = source_image.shape[:2]
                if coordinates is not None:
                    validate_coordinates_fit_image(
                        coordinates[0],
                        coordinates[1],
                        image_width,
                        image_height,
                    )
            selectable_background_ranges = (
                get_selectable_image_ranges(
                    source_image,
                    max_radius_ratio=0.92,
                    inset_pixels=64,
                )
                if save_background_csv and source_image is not None
                else None
            )
        except (OSError, ValueError) as error:
            messagebox.showerror(
                "底圖與 CSV 檢查失敗",
                str(error),
                parent=root,
            )
            return

        csv_stem = os.path.splitext(os.path.basename(selected_csv))[0]
        image_stem = os.path.splitext(os.path.basename(selected_image))[0]
        if (
            selected_csv
            and selected_image
            and csv_stem.endswith("_features")
            and image_stem.endswith("_background")
        ):
            csv_source = csv_stem[: -len("_features")]
            image_source = image_stem[: -len("_background")]
            if csv_source.casefold() != image_source.casefold():
                should_continue = messagebox.askyesno(
                    "底圖與 CSV 名稱不同",
                    "CSV 與底圖的來源名稱不同；雖然所有 CSV 座標都在底圖範圍內，"
                    "仍無法確認兩者是同一筆資料。\n\n"
                    "是否仍要繼續？",
                    parent=root,
                )
                if not should_continue:
                    return

        selected_output_directory = None
        if save_analysis_outputs and needs_csv:
            try:
                selected_output_directory = _analysis_output_directory(
                    selected_output_root,
                    selected_csv,
                    selected_image,
                    selected_top_percent,
                    selected_bottom_percent,
                )
            except (OSError, ValueError) as error:
                messagebox.showerror(
                    "無法建立分析資料夾",
                    str(error),
                    parent=root,
                )
                return

        saved_data = None
        if select_regions:
            try:
                saved_data = load_image_range_data(selected_image)
            except (OSError, ValueError) as error:
                should_reselect = messagebox.askyesno(
                    "框選紀錄無法沿用",
                    f"{error}\n\n是否忽略舊紀錄並重新框選？",
                    parent=root,
                )
                if not should_reselect:
                    return
                saved_data = None

        saved_ranges = saved_data[0] if saved_data is not None else None
        saved_classifications = saved_data[1] if saved_data is not None else {}

        reuse_saved_ranges = False
        if saved_ranges:
            classified_region_count = sum(
                _region_anchor(component) in saved_classifications
                for component in group_image_ranges(saved_ranges)
            )
            reuse_saved_ranges = messagebox.askyesno(
                "已存在框選",
                f"此底圖已有 {len(saved_ranges)} 個選取方格，"
                f"{classified_region_count} 個區域已有分類。\n"
                "要載入既有框選與分類嗎？已儲存的類別會自動沿用；"
                "選「否」會重新框選。",
                parent=root,
            )

        start_button.configure(state=tk.DISABLED)
        root.withdraw()
        try:
            region_classifications = (
                dict(saved_classifications) if reuse_saved_ranges else {}
            )
            selected_ranges: List[Tuple[int, int, int, int]] = []
            selected_range_categories: List[str] = []
            if select_regions:
                def classify_region(
                    region_number: int,
                    region_count: int,
                    component: List[Tuple[int, int, int, int]],
                ) -> bool:
                    anchor = _region_anchor(component)
                    if anchor in region_classifications:
                        return True
                    selected_category = _choose_region_category(
                        root,
                        region_number,
                        region_count,
                        component,
                        region_classifications.get(anchor),
                    )
                    if selected_category is None:
                        return False
                    region_classifications[anchor] = selected_category
                    return True

                reuse_complete_classification = (
                    reuse_saved_ranges
                    and saved_ranges is not None
                    and _all_regions_classified(
                        saved_ranges,
                        region_classifications,
                    )
                )
                if reuse_complete_classification and saved_ranges is not None:
                    selected_ranges = saved_ranges
                elif reuse_saved_ranges and saved_ranges is not None:
                    selected_ranges = pick_image_ranges(
                        selected_image,
                        initial_ranges=saved_ranges,
                        on_region_classification=classify_region,
                        max_radius_ratio=0.92,
                        inset_pixels=64,
                    )
                else:
                    selected_ranges = pick_image_ranges(
                        selected_image,
                        on_region_classification=classify_region,
                        max_radius_ratio=0.92,
                        inset_pixels=64,
                    )

                root.deiconify()
                root.lift()
                components = group_image_ranges(selected_ranges)
                valid_anchors = {
                    _region_anchor(component) for component in components
                }
                region_classifications = {
                    anchor: category
                    for anchor, category in region_classifications.items()
                    if anchor in valid_anchors
                }

                if selected_ranges and save_selection_record:
                    save_image_ranges(
                        selected_image,
                        selected_ranges,
                        region_classifications=region_classifications,
                    )

                range_categories = {}
                for component in components:
                    category = region_classifications[_region_anchor(component)]
                    for region in component:
                        range_categories[region] = category
                selected_range_categories = [
                    range_categories[region] for region in selected_ranges
                ]

            background_csv_row_count = None
            if save_background_csv:
                if selectable_background_ranges is None:
                    raise RuntimeError(
                        "無法取得可選取範圍，不能產生背景 CSV。"
                    )
                background_csv_row_count = _save_background_csv(
                    selected_background_csv_path,
                    selected_csv,
                    selectable_background_ranges,
                    selected_ranges,
                )

            result_path = None
            scatter_stem = None
            distribution_path = None
            if needs_csv:
                result_path = plot_coherence_scatter(
                    selected_csv,
                    output_directory=selected_output_directory,
                    image_path=selected_image or None,
                    use_background=(
                        bool(selected_image)
                        and create_scatter_graph
                        and overlay_background.get()
                    ),
                    top_percent=selected_top_percent,
                    bottom_percent=selected_bottom_percent,
                    show=True,
                    selected_ranges=selected_ranges,
                    selected_range_categories=selected_range_categories,
                    save_output=save_analysis_outputs,
                    generate_scatter=create_scatter_graph,
                    generate_probability_graph=create_probability_graph,
                    generate_category_comparison_graph=(
                        create_category_comparison_graph
                    ),
                    omit_zero_zero_regions=omit_zero_zero_regions,
                    show_coherence_legend=(
                        scatter_show_coherence_legend.get()
                    ),
                    show_selected_regions=(
                        scatter_show_selected_regions.get()
                    ),
                    show_within_region_rate=(
                        probability_show_within_region_rate.get()
                    ),
                    show_high_coherence_share=(
                        probability_show_high_coherence_share.get()
                    ),
                    included_categories=(
                        selected_category_comparison_categories
                    ),
                )
                scatter_stem, _ = os.path.splitext(result_path)
            if create_distribution_graph and scatter_stem is not None:
                distribution_path = plot_coherence_distribution(
                    selected_csv,
                    output_path=f"{scatter_stem}_coherence_distribution.png",
                    top_percent=selected_top_percent,
                    bottom_percent=selected_bottom_percent,
                    show=True,
                    save_output=save_analysis_outputs,
                    show_mean=distribution_show_mean.get(),
                    show_median=distribution_show_median.get(),
                    show_top_threshold=(
                        distribution_show_top_threshold.get()
                    ),
                    show_bottom_threshold=(
                        distribution_show_bottom_threshold.get()
                    ),
                )
        except (ImageRangeSelectionCancelled, RegionClassificationCancelled):
            root.deiconify()
            start_button.configure(state=tk.NORMAL)
            return
        except (OSError, ValueError, RuntimeError) as error:
            root.deiconify()
            start_button.configure(state=tk.NORMAL)
            messagebox.showerror("處理失敗", str(error), parent=root)
            return

        root.deiconify()
        graph_names = []
        graph_paths = []
        if create_scatter_graph and result_path is not None:
            graph_names.append("coherence 散佈圖")
            graph_paths.append(result_path)
        if distribution_path is not None:
            graph_names.append("coherence 分布圖")
            graph_paths.append(distribution_path)
        if (
            selected_ranges
            and create_probability_graph
            and scatter_stem is not None
        ):
            graph_names.append("high coherence probability graph")
            graph_paths.append(
                f"{scatter_stem}_selected_region_high_coherence_probability.png"
            )
        if (
            selected_ranges
            and selected_range_categories
            and create_category_comparison_graph
            and scatter_stem is not None
        ):
            graph_names.append("category comparison graph")
            graph_paths.append(f"{scatter_stem}_category_comparison.png")

        if save_analysis_outputs:
            saved_items = []
            if graph_paths:
                saved_items.extend(graph_paths)
            if selected_ranges and scatter_stem is not None:
                saved_items.extend(
                    [
                        f"{scatter_stem}_selected_region_statistics.csv",
                        f"{scatter_stem}_selected_region_classifications.csv",
                    ]
                )
                if selected_range_categories:
                    saved_items.append(
                        f"{scatter_stem}_category_comparison.csv"
                    )
            if saved_items:
                completion_message = (
                    "已儲存項目：\n" + "\n".join(saved_items)
                )
            else:
                completion_message = "沒有勾選要生成的圖表。"
        else:
            completion_message = (
                "已顯示圖表：" + "、".join(graph_names)
                if graph_names
                else "沒有勾選要生成的圖表。"
            )
            completion_message += "\n本次未儲存分析圖表或分析 CSV。"
        if background_csv_row_count is not None:
            completion_message += (
                "\n\n背景 CSV 已儲存：\n"
                f"{selected_background_csv_path}\n"
                f"背景方格資料列：{background_csv_row_count}"
            )
        if selected_ranges:
            if save_selection_record:
                completion_message += (
                    "\n\n框選座標與分類紀錄已儲存：\n"
                    f"{image_ranges_json_path(selected_image)}"
                )
            else:
                completion_message += (
                    "\n\n本次框選與分類紀錄未儲存；既有紀錄未刪除。"
                )
            if save_analysis_outputs:
                completion_message += (
                    "\n\n"
                    "比例的 95% Wilson 信賴區間以方格點彼此獨立為假設；"
                    "相鄰方格可能相關，解讀時需留意。"
                )
        messagebox.showinfo(
            "完成",
            completion_message,
            parent=root,
        )
        root.destroy()

    fields = [
        ("底圖（依功能需求）：", image_path, browse_image),
        ("特徵 CSV（圖表需要）：", csv_path, browse_csv),
    ]
    for row, (label, variable, browse) in enumerate(fields):
        tk.Label(root, text=label, anchor="w").grid(
            row=row, column=0, padx=(12, 6), pady=8, sticky="w"
        )
        tk.Entry(root, textvariable=variable, width=72).grid(
            row=row, column=1, padx=6, pady=8, sticky="ew"
        )
        tk.Button(root, text="瀏覽...", command=browse, width=10).grid(
            row=row, column=2, padx=(6, 12), pady=8
        )

    input_help_row = len(fields)
    tk.Label(
        root,
        text=(
            "所有 coherence 圖表都需要特徵 CSV；底圖僅在散佈圖疊圖、"
            "區域圖表／分類或背景 CSV 匯出時需要。"
        ),
        anchor="w",
        justify="left",
        wraplength=760,
    ).grid(
        row=input_help_row,
        column=0,
        columnspan=3,
        padx=12,
        pady=(0, 6),
        sticky="w",
    )

    percent_row = input_help_row + 1
    tk.Label(root, text="coherence 前百分比：", anchor="w").grid(
        row=percent_row, column=0, padx=(12, 6), pady=8, sticky="w"
    )
    tk.Entry(
        root,
        textvariable=top_percent,
        width=12,
        validate="key",
        validatecommand=(decimal_entry_validator, "%P"),
    ).grid(
        row=percent_row, column=1, padx=6, pady=8, sticky="w"
    )
    tk.Label(root, text="例如 5 或 12.5（小數點可用 . 或 ,）").grid(
        row=percent_row, column=2, padx=(6, 12), pady=8, sticky="w"
    )

    bottom_percent_row = percent_row + 1
    tk.Label(root, text="coherence 後百分比：", anchor="w").grid(
        row=bottom_percent_row, column=0, padx=(12, 6), pady=8, sticky="w"
    )
    tk.Entry(
        root,
        textvariable=bottom_percent,
        width=12,
        validate="key",
        validatecommand=(decimal_entry_validator, "%P"),
    ).grid(
        row=bottom_percent_row, column=1, padx=6, pady=8, sticky="w"
    )
    tk.Label(root, text="例如 5 或 12.5；0 可停用（小數點可用 . 或 ,）").grid(
        row=bottom_percent_row, column=2, padx=(6, 12), pady=8, sticky="w"
    )

    overlay_row = bottom_percent_row + 1
    tk.Checkbutton(
        root,
        text="將底圖疊入輸出散佈圖",
        variable=overlay_background,
    ).grid(row=overlay_row, column=0, columnspan=3, padx=12, pady=8, sticky="w")

    background_csv_row = overlay_row + 1
    tk.Checkbutton(
        root,
        text="將未選取的可選方格另存為背景 CSV（不加入散佈圖框選）",
        variable=export_background_csv,
    ).grid(
        row=background_csv_row,
        column=0,
        columnspan=3,
        padx=12,
        pady=4,
        sticky="w",
    )
    background_path_row = background_csv_row + 1
    tk.Label(root, text="背景 CSV 儲存位置：", anchor="w").grid(
        row=background_path_row,
        column=0,
        padx=(12, 6),
        pady=4,
        sticky="w",
    )
    tk.Entry(root, textvariable=background_csv_path, width=72).grid(
        row=background_path_row,
        column=1,
        padx=6,
        pady=4,
        sticky="ew",
    )
    tk.Button(root, text="瀏覽...", command=browse_background_csv, width=10).grid(
        row=background_path_row,
        column=2,
        padx=(6, 12),
        pady=4,
    )

    no_analysis_output_row = background_path_row + 1
    tk.Checkbutton(
        root,
        text="不儲存分析結果（圖表與 CSV；仍會顯示圖表）",
        variable=skip_analysis_output_saving,
    ).grid(
        row=no_analysis_output_row,
        column=0,
        columnspan=3,
        padx=12,
        pady=4,
        sticky="w",
    )
    no_selection_record_row = no_analysis_output_row + 1
    tk.Checkbutton(
        root,
        text="不儲存框選與分類紀錄（既有紀錄仍可載入）",
        variable=skip_selection_record_saving,
    ).grid(
        row=no_selection_record_row,
        column=0,
        columnspan=3,
        padx=12,
        pady=4,
        sticky="w",
    )

    graph_options_row = no_selection_record_row + 1
    graph_options = tk.LabelFrame(root, text="生成圖表")
    graph_options.grid(
        row=graph_options_row,
        column=0,
        columnspan=3,
        padx=12,
        pady=6,
        sticky="ew",
    )
    tk.Checkbutton(
        graph_options,
        text="Coherence 散佈圖",
        variable=generate_scatter_graph,
        command=update_chart_option_visibility,
    ).grid(row=0, column=0, padx=8, pady=4, sticky="w")
    tk.Checkbutton(
        graph_options,
        text="Coherence 分布圖",
        variable=generate_distribution_graph,
        command=update_chart_option_visibility,
    ).grid(row=0, column=1, padx=8, pady=4, sticky="w")
    tk.Checkbutton(
        graph_options,
        text="High coherence probability graph",
        variable=generate_probability_graph,
        command=update_chart_option_visibility,
    ).grid(row=1, column=0, padx=8, pady=4, sticky="w")
    tk.Checkbutton(
        graph_options,
        text="Category comparison graph",
        variable=generate_category_comparison_graph,
        command=update_chart_option_visibility,
    ).grid(row=1, column=1, padx=8, pady=4, sticky="w")
    chart_settings_row = graph_options_row + 1
    chart_settings_frame = tk.LabelFrame(root, text="圖表內容選項")
    chart_settings_frame.grid(
        row=chart_settings_row,
        column=0,
        columnspan=3,
        padx=12,
        pady=4,
        sticky="ew",
    )
    distribution_settings = tk.LabelFrame(
        chart_settings_frame,
        text="Coherence 分布圖",
    )
    for column, (text, variable) in enumerate(
        (
            ("平均值", distribution_show_mean),
            ("中位數", distribution_show_median),
            ("前百分位門檻", distribution_show_top_threshold),
            ("後百分位門檻", distribution_show_bottom_threshold),
        )
    ):
        tk.Checkbutton(
            distribution_settings,
            text=text,
            variable=variable,
        ).grid(row=0, column=column, padx=6, pady=3, sticky="w")

    category_settings = tk.LabelFrame(
        chart_settings_frame,
        text="Category comparison graph：納入結構分類",
    )
    for column, category in enumerate(REGION_CATEGORIES):
        tk.Checkbutton(
            category_settings,
            text=category,
            variable=category_comparison_categories[category],
        ).grid(row=0, column=column, padx=6, pady=3, sticky="w")

    probability_settings = tk.LabelFrame(
        chart_settings_frame,
        text="High coherence probability graph：顯示比例",
    )
    tk.Checkbutton(
        probability_settings,
        text="區域內高 coherence 方格比例",
        variable=probability_show_within_region_rate,
    ).grid(row=0, column=0, padx=6, pady=3, sticky="w")
    tk.Checkbutton(
        probability_settings,
        text="全部高 coherence 方格中落在選區的比例",
        variable=probability_show_high_coherence_share,
    ).grid(row=0, column=1, padx=6, pady=3, sticky="w")
    tk.Checkbutton(
        probability_settings,
        text="排除 (0%, 0%) 區域",
        variable=omit_zero_zero_probability_regions,
    ).grid(row=1, column=0, columnspan=2, padx=6, pady=3, sticky="w")

    scatter_settings = tk.LabelFrame(
        chart_settings_frame,
        text="Coherence 散佈圖",
    )
    tk.Checkbutton(
        scatter_settings,
        text="顯示 coherence 分組圖例",
        variable=scatter_show_coherence_legend,
    ).grid(row=0, column=0, padx=6, pady=3, sticky="w")
    tk.Checkbutton(
        scatter_settings,
        text="顯示框選區域輪廓與分類圖例",
        variable=scatter_show_selected_regions,
    ).grid(row=0, column=1, padx=6, pady=3, sticky="w")

    chart_option_groups.extend(
        (
            distribution_settings,
            category_settings,
            probability_settings,
            scatter_settings,
        )
    )
    update_chart_option_visibility()

    output_row = chart_settings_row + 1
    tk.Label(
    root,
    text="輸出根資料夾（內會自動建立日期／patch／coherence 子資料夾）：",
    anchor="w",
    ).grid(
        row=output_row, column=0, padx=(12, 6), pady=8, sticky="w"
    )
    tk.Entry(root, textvariable=output_directory, width=72).grid(
        row=output_row, column=1, padx=6, pady=8, sticky="ew"
    )
    tk.Button(root, text="瀏覽...", command=browse_output, width=10).grid(
        row=output_row, column=2, padx=(6, 12), pady=8
    )

    start_button = tk.Button(
        root,
        text="開始以 32px 方格選取、分類並繪圖",
        command=start_workflow,
        width=30,
    )
    start_button.grid(row=output_row + 1, column=0, columnspan=3, pady=(8, 14))

    root.mainloop()


if __name__ == "__main__":
    main()
