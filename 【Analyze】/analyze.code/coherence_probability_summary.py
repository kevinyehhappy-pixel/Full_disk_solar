"""Combine selected-region statistics CSVs and plot their probability comparison."""

import csv
import math
import os
import re
import tkinter as tk
from tkinter import filedialog, messagebox
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
from matplotlib import font_manager

_REQUIRED_COLUMNS = {
    "scope",
    "region_id",
    "category",
    "patch_count",
    "high_coherence_threshold",
    "high_coherence_count",
    "high_coherence_rate_within_region_pct",
    "share_of_all_high_coherence_in_region_pct",
}
_OUTPUT_COLUMNS = [
    "input_order",
    "input_file",
    "analysis_folder",
    "patch_size",
    "scope",
    "category",
    "region_count",
    "patch_count",
    "high_coherence_threshold",
    "high_coherence_count",
    "high_coherence_rate_within_region_pct",
    "share_of_all_high_coherence_in_region_pct",
]
_CATEGORY_ORDER = ("filament", "sunspot", "active-region")
_CJK_FONT_FAMILY = next(
    (
        family
        for family in ("Microsoft JhengHei", "Microsoft YaHei")
        if any(
            font.name == family
            for font in font_manager.fontManager.ttflist
        )
    ),
    None,
)


def _extract_patch_size(analysis_folder: str, csv_path: str) -> str:
    match = re.search(
        r"(?:^|_)patch([^_]+?)px(?:_|$)",
        analysis_folder,
        flags=re.IGNORECASE,
    )
    if match is None:
        raise ValueError(
            f"無法從 CSV 所在資料夾辨識 patch size：\n{csv_path}\n\n"
            "請使用名稱包含 patch<size>px 的分析輸出資料夾，"
            "例如 2024-05-10_patch32px_top5pct_bottom5pct_coherence。"
        )
    return f"{match.group(1)}px"


def _number(
    value: Optional[str],
    column: str,
    csv_path: str,
    line_number: int,
) -> Optional[float]:
    if value is None or value.strip() == "":
        return None
    try:
        number = float(value)
    except ValueError as error:
        raise ValueError(
            f"{csv_path} 第 {line_number} 列的 {column} 欄位不是有效數字。"
        ) from error
    if not math.isfinite(number) or number < 0:
        raise ValueError(
            f"{csv_path} 第 {line_number} 列的 {column} 欄位"
            "必須是非負有限數值。"
        )
    return number


def _count(
    value: Optional[str],
    column: str,
    csv_path: str,
    line_number: int,
) -> int:
    number = _number(value, column, csv_path, line_number)
    if number is None or not number.is_integer():
        raise ValueError(
            f"{csv_path} 第 {line_number} 列的 {column} 欄位必須是整數。"
        )
    return int(number)


def _read_probability_csv(csv_path: str) -> List[Dict[str, str]]:
    with open(csv_path, newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames is None:
            raise ValueError(f"CSV 缺少標題列：{csv_path}")
        missing = _REQUIRED_COLUMNS.difference(reader.fieldnames)
        if missing:
            raise ValueError(
                f"CSV 缺少必要欄位：{csv_path}\n"
                f"缺少：{', '.join(sorted(missing))}\n\n"
                "請選擇 *_selected_region_statistics.csv 檔案。"
            )

        rows = []
        for line_number, row in enumerate(reader, start=2):
            if row["scope"] not in ("region", "all_selected"):
                raise ValueError(
                    f"{csv_path} 第 {line_number} 列的 scope "
                    "必須是 region 或 all_selected。"
                )
            _count(row.get("patch_count"), "patch_count", csv_path, line_number)
            _count(
                row.get("high_coherence_count"),
                "high_coherence_count",
                csv_path,
                line_number,
            )
            for column in (
                "high_coherence_threshold",
                "high_coherence_rate_within_region_pct",
                "share_of_all_high_coherence_in_region_pct",
            ):
                number = _number(row.get(column), column, csv_path, line_number)
                if column != "high_coherence_threshold" and (
                    number is not None and number > 100.0
                ):
                    raise ValueError(
                        f"{csv_path} 第 {line_number} 列的 {column} "
                        "欄位不可超過 100%。"
                    )
            rows.append(row)

    if not rows:
        raise ValueError(f"CSV 沒有統計資料列：{csv_path}")
    if not any(row["scope"] == "all_selected" for row in rows):
        raise ValueError(
            f"CSV 缺少 scope=all_selected 的總選區列：{csv_path}"
        )
    return rows


def summarize_probability_csvs(
    csv_paths: Sequence[str],
) -> List[Dict[str, object]]:
    """Summarize category probabilities separately for each input CSV."""
    paths = [os.path.abspath(path) for path in csv_paths]
    if not paths:
        raise ValueError("請至少選取一個機率統計 CSV。")
    if len({os.path.normcase(path) for path in paths}) != len(paths):
        raise ValueError("同一個 CSV 不可重複選取。")

    output_rows: List[Dict[str, object]] = []
    for input_order, csv_path in enumerate(paths, start=1):
        source_rows = _read_probability_csv(csv_path)
        source_name = os.path.basename(csv_path)
        analysis_folder = os.path.basename(os.path.dirname(csv_path))
        patch_size = _extract_patch_size(analysis_folder, csv_path)

        region_rows = [
            row for row in source_rows if row["scope"] == "region"
        ]
        categories = {
            row["category"]
            for row in region_rows
            if row["category"]
        }
        ordered_categories = [
            category
            for category in _CATEGORY_ORDER
            if category in categories
        ]
        ordered_categories.extend(
            sorted(categories.difference(ordered_categories))
        )

        for category in ordered_categories:
            category_rows = [
                row for row in region_rows if row["category"] == category
            ]
            patch_count = sum(
                _count(row["patch_count"], "patch_count", csv_path, 0)
                for row in category_rows
            )
            high_count = sum(
                _count(
                    row["high_coherence_count"],
                    "high_coherence_count",
                    csv_path,
                    0,
                )
                for row in category_rows
            )
            rate = (
                100.0 * high_count / patch_count
                if patch_count
                else ""
            )

            share_values = [
                _number(
                    row["share_of_all_high_coherence_in_region_pct"],
                    "share_of_all_high_coherence_in_region_pct",
                    csv_path,
                    line_number,
                )
                for line_number, row in enumerate(source_rows, start=2)
                if row["scope"] == "region" and row["category"] == category
            ]
            share = (
                sum(value for value in share_values if value is not None)
                if all(value is not None for value in share_values)
                else ""
            )
            thresholds = {
                float(row["high_coherence_threshold"])
                for row in category_rows
                if row["high_coherence_threshold"].strip()
            }
            output_rows.append(
                {
                    "input_order": input_order,
                    "input_file": source_name,
                    "analysis_folder": analysis_folder,
                    "patch_size": patch_size,
                    "scope": "category",
                    "category": category,
                    "region_count": len(category_rows),
                    "patch_count": patch_count,
                    "high_coherence_threshold": (
                        next(iter(thresholds)) if len(thresholds) == 1 else ""
                    ),
                    "high_coherence_count": high_count,
                    "high_coherence_rate_within_region_pct": rate,
                    "share_of_all_high_coherence_in_region_pct": share,
                }
            )

        all_selected_rows = [
            row for row in source_rows if row["scope"] == "all_selected"
        ]
        for row in all_selected_rows:
            output_rows.append(
                {
                    "input_order": input_order,
                    "input_file": source_name,
                    "analysis_folder": analysis_folder,
                    "patch_size": patch_size,
                    "scope": "all_selected",
                    "category": "All selected",
                    "region_count": len(region_rows),
                    "patch_count": _count(
                        row["patch_count"],
                        "patch_count",
                        csv_path,
                        0,
                    ),
                    "high_coherence_threshold": row[
                        "high_coherence_threshold"
                    ],
                    "high_coherence_count": _count(
                        row["high_coherence_count"],
                        "high_coherence_count",
                        csv_path,
                        0,
                    ),
                    "high_coherence_rate_within_region_pct": _number(
                        row["high_coherence_rate_within_region_pct"],
                        "high_coherence_rate_within_region_pct",
                        csv_path,
                        0,
                    ),
                    "share_of_all_high_coherence_in_region_pct": _number(
                        row["share_of_all_high_coherence_in_region_pct"],
                        "share_of_all_high_coherence_in_region_pct",
                        csv_path,
                        0,
                    ),
                }
            )

    return output_rows


def write_probability_charts(
    rows: List[Dict[str, object]],
    output_prefix: str,
) -> List[str]:
    """Write two charts with CSV inputs ordered from left to right."""
    input_rows = [
        row
        for row in rows
        if row["scope"] in ("category", "all_selected")
    ]
    input_orders = sorted(
        {int(row["input_order"]) for row in input_rows}
    )
    categories = [
        category
        for category in _CATEGORY_ORDER
        if any(
            row["scope"] == "category" and row["category"] == category
            for row in input_rows
        )
    ]
    categories.extend(
        sorted(
            {
                str(row["category"])
                for row in input_rows
                if row["scope"] == "category"
                and row["category"] not in _CATEGORY_ORDER
            }
        )
    )
    plot_groups = categories + ["All selected"]
    inputs_by_order = {}
    row_lookup = {}
    for row in input_rows:
        order = int(row["input_order"])
        inputs_by_order[order] = row
        row_lookup[(order, str(row["category"]))] = row
    labels = [
        str(inputs_by_order[order]["patch_size"])
        for order in input_orders
    ]
    chart_definitions = (
        (
            "high_coherence_rate_within_region_pct",
            "選區內高 coherence 點數 ÷ 選區內 patch 總數",
            "_within_region_probability.png",
        ),
        (
            "share_of_all_high_coherence_in_region_pct",
            "選區內高 coherence 點數 ÷ 全部高 coherence 點數",
            "_share_of_all_high_coherence_probability.png",
        ),
    )

    output_paths = []
    for column, title, suffix in chart_definitions:
        fig_width = max(10.0, len(input_orders) * 1.4)
        fig, axis = plt.subplots(figsize=(fig_width, 6))
        positions = list(range(len(input_orders)))
        group_width = 0.8 / len(plot_groups)
        for group_index, group in enumerate(plot_groups):
            values = []
            for order in input_orders:
                row = row_lookup.get((order, group))
                value = row[column] if row is not None else ""
                values.append(
                    float(value)
                    if value is not None and value != ""
                    else float("nan")
                )
            offsets = [
                position - 0.4 + group_width * (group_index + 0.5)
                for position in positions
            ]
            bars = axis.bar(
                offsets,
                values,
                width=group_width,
                label=group,
            )
            axis.bar_label(
                bars,
                labels=[
                    f"{value:.1f}%" if math.isfinite(value) else ""
                    for value in values
                ],
                padding=2,
                fontsize=7,
            )

        axis.set_xticks(positions, labels, rotation=25, ha="right")
        axis.set_ylim(0, 110)
        axis.set_ylabel("Probability / share (%)")
        title_font = (
            font_manager.FontProperties(family=_CJK_FONT_FAMILY)
            if _CJK_FONT_FAMILY is not None
            else None
        )
        axis.set_title(title, fontproperties=title_font)
        axis.grid(axis="y", alpha=0.25)
        axis.set_axisbelow(True)
        axis.legend(title="Selection category", loc="best")
        fig.tight_layout()
        output_path = f"{output_prefix}{suffix}"
        fig.savefig(output_path, dpi=180)
        plt.close(fig)
        output_paths.append(output_path)
    return output_paths


def write_probability_summary(
    csv_paths: Sequence[str],
    output_path: str,
) -> Tuple[str, List[str]]:
    rows = summarize_probability_csvs(csv_paths)
    output_path = os.path.abspath(output_path)
    output_directory = os.path.dirname(output_path)
    if output_directory:
        os.makedirs(output_directory, exist_ok=True)
    with open(output_path, "w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=_OUTPUT_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    output_prefix, _ = os.path.splitext(output_path)
    chart_paths = write_probability_charts(rows, output_prefix)
    return output_path, chart_paths


def main() -> None:
    root = tk.Tk()
    root.title("彙整 coherence 機率統計")
    root.resizable(False, False)

    selected_paths: List[str] = []
    selected_label = tk.StringVar(value="尚未選取 CSV")
    output_directory = tk.StringVar(value="")
    selected_list = tk.Listbox(
        root,
        width=88,
        height=8,
        selectmode=tk.SINGLE,
        activestyle="none",
    )
    drag_state: Dict[str, Optional[int]] = {"index": None}

    def refresh_selected_list() -> None:
        selected_list.delete(0, tk.END)
        for index, path in enumerate(selected_paths, start=1):
            selected_list.insert(
                tk.END,
                f"{index}. {os.path.basename(os.path.dirname(path))}"
                f" | {os.path.basename(path)}",
            )
        selected_label.set(f"已選取 {len(selected_paths)} 個 CSV")

    def add_csv() -> None:
        path = filedialog.askopenfilename(
            parent=root,
            title="加入選區機率統計 CSV",
            filetypes=[
                ("選區統計 CSV", "*_selected_region_statistics.csv"),
                ("CSV 檔案", "*.csv"),
                ("所有檔案", "*.*"),
            ],
        )
        if path:
            normalized_path = os.path.normcase(os.path.abspath(path))
            if any(
                os.path.normcase(os.path.abspath(existing)) == normalized_path
                for existing in selected_paths
            ):
                messagebox.showwarning(
                    "CSV 已存在",
                    "這個 CSV 已經在清單中。",
                    parent=root,
                )
                return
            selected_paths.append(path)
            refresh_selected_list()

    def browse_output_directory() -> None:
        initial_directory = (
            output_directory.get().strip()
            or (
                os.path.dirname(selected_paths[0])
                if selected_paths
                else os.getcwd()
            )
        )
        path = filedialog.askdirectory(
            parent=root,
            title="選擇彙整表與圖表的輸出資料夾",
            initialdir=initial_directory,
            mustexist=True,
        )
        if path:
            output_directory.set(path)

    def remove_selected() -> None:
        selected = selected_list.curselection()
        if not selected:
            return
        del selected_paths[selected[0]]
        refresh_selected_list()

    def begin_drag(event: tk.Event) -> str:
        index = selected_list.nearest(event.y)
        if not 0 <= index < len(selected_paths):
            drag_state["index"] = None
            return "break"
        drag_state["index"] = index
        selected_list.selection_clear(0, tk.END)
        selected_list.selection_set(index)
        selected_list.activate(index)
        return "break"

    def drag_block(event: tk.Event) -> str:
        current_index = drag_state["index"]
        if current_index is None:
            return "break"
        target_index = selected_list.nearest(event.y)
        if not 0 <= target_index < len(selected_paths):
            return "break"
        if target_index == current_index:
            return "break"
        item = selected_paths.pop(current_index)
        selected_paths.insert(target_index, item)
        drag_state["index"] = target_index
        refresh_selected_list()
        selected_list.selection_set(target_index)
        selected_list.activate(target_index)
        selected_list.see(target_index)
        return "break"

    def end_drag(_event: tk.Event) -> str:
        del _event
        drag_state["index"] = None
        return "break"

    selected_list.bind("<Button-1>", begin_drag)
    selected_list.bind("<B1-Motion>", drag_block)
    selected_list.bind("<ButtonRelease-1>", end_drag)

    def create_summary() -> None:
        if not selected_paths:
            messagebox.showerror(
                "尚未選取 CSV",
                "請先加入至少一個 CSV。",
                parent=root,
            )
            return

        output_folder = (
            output_directory.get().strip()
            or os.path.dirname(selected_paths[0])
        )
        if not os.path.isdir(output_folder):
            messagebox.showerror(
                "輸出資料夾不存在",
                f"請選擇有效的輸出資料夾：\n{output_folder}",
                parent=root,
            )
            return
        output_path = os.path.join(
            output_folder,
            "coherence_probability_summary.csv",
        )
        output_prefix, _ = os.path.splitext(output_path)
        expected_outputs = [
            output_path,
            f"{output_prefix}_within_region_probability.png",
            f"{output_prefix}_share_of_all_high_coherence_probability.png",
        ]
        existing_outputs = [
            path for path in expected_outputs if os.path.exists(path)
        ]
        if existing_outputs and not messagebox.askyesno(
            "確認覆寫",
            "以下輸出檔案已存在，是否覆寫？\n\n"
            + "\n".join(existing_outputs),
            parent=root,
        ):
            return
        try:
            saved_path, chart_paths = write_probability_summary(
                selected_paths,
                output_path,
            )
        except (OSError, ValueError) as error:
            messagebox.showerror("彙整失敗", str(error), parent=root)
            return

        messagebox.showinfo(
            "完成",
            f"已彙整 {len(selected_paths)} 份 CSV。\n"
            f"輸出資料夾：{output_folder}\n\n"
            f"機率彙整表：\n{saved_path}\n\n"
            "兩張機率圖已依清單順序由左至右繪製：\n"
            f"{chart_paths[0]}\n{chart_paths[1]}\n\n"
            "每份輸入各自列出類別與 All selected 的兩種比例；"
            "不同 patch size 或門檻不會被直接相加。",
            parent=root,
        )

    tk.Button(
        root,
        text="加入機率 CSV",
        command=add_csv,
        width=22,
    ).grid(row=0, column=0, padx=14, pady=(14, 6), sticky="w")
    tk.Label(
        root,
        textvariable=selected_label,
        anchor="w",
    ).grid(row=1, column=0, padx=14, pady=6, sticky="w")
    selected_list.grid(row=2, column=0, padx=14, pady=6, sticky="ew")
    list_controls = tk.Frame(root)
    list_controls.grid(row=3, column=0, padx=14, pady=4, sticky="e")
    tk.Button(
        list_controls,
        text="移除選取項目",
        command=remove_selected,
        width=14,
    ).grid(row=0, column=0)
    tk.Label(
        root,
        text=(
            "請選 *_selected_region_statistics.csv；可選任意份數。\n"
            "拖曳清單中的 CSV 方塊即可調整順序；圖表會由左至右依此排列。"
        ),
        justify="left",
        anchor="w",
    ).grid(row=4, column=0, padx=14, pady=6, sticky="w")
    tk.Label(
        root,
        text="輸出資料夾（空白時使用第一份 CSV 的資料夾）：",
        anchor="w",
    ).grid(row=5, column=0, padx=14, pady=(8, 2), sticky="w")
    output_controls = tk.Frame(root)
    output_controls.grid(row=6, column=0, padx=14, pady=2, sticky="ew")
    tk.Entry(
        output_controls,
        textvariable=output_directory,
        width=68,
    ).grid(row=0, column=0, padx=(0, 6), sticky="ew")
    tk.Button(
        output_controls,
        text="瀏覽...",
        command=browse_output_directory,
        width=10,
    ).grid(row=0, column=1)
    output_controls.grid_columnconfigure(0, weight=1)
    tk.Button(
        root,
        text="建立彙整表",
        command=create_summary,
        width=18,
    ).grid(row=7, column=0, padx=14, pady=(8, 14), sticky="e")
    root.mainloop()


if __name__ == "__main__":
    main()
