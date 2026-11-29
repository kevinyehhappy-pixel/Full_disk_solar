"""Choose an image and feature CSV, select regions, and plot their centers."""

import math
import os
import tkinter as tk
from tkinter import filedialog, messagebox
from tkinter import ttk
from typing import Dict, List, Optional, Tuple

from coherence_scatter import (
    load_patch_coordinates,
    plot_coherence_distribution,
    plot_coherence_scatter,
    validate_coordinates_fit_image,
)
from image_coordinate_picker import load_image
from image_range_picker import (
    REGION_CATEGORIES,
    RegionClassificationCancelled,
    group_image_ranges,
    image_ranges_json_path,
    load_image_range_data,
    pick_image_ranges,
    save_image_ranges,
)


def _parse_top_percent(value: str) -> float:
    try:
        top_percent = float(value.strip())
    except ValueError as error:
        raise ValueError("請輸入數字，例如 5 或 12.5。") from error

    if not math.isfinite(top_percent) or not 0.0 < top_percent <= 100.0:
        raise ValueError("百分比必須大於 0 且不超過 100。")
    return top_percent


def _parse_bottom_percent(value: str) -> float:
    try:
        bottom_percent = float(value.strip())
    except ValueError as error:
        raise ValueError("請輸入數字，例如 5 或 12.5。") from error

    if not math.isfinite(bottom_percent) or not 0.0 <= bottom_percent <= 100.0:
        raise ValueError("底標百分比必須介於 0 至 100。")
    return bottom_percent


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
    output_path = tk.StringVar()
    top_percent = tk.StringVar(value="5")
    bottom_percent = tk.StringVar(value="5")
    overlay_background = tk.BooleanVar(value=True)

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

    def browse_output() -> None:
        selected_path = filedialog.asksaveasfilename(
            parent=root,
            title="選擇散佈圖輸出位置",
            defaultextension=".png",
            filetypes=[("PNG 影像", "*.png")],
        )
        if selected_path:
            output_path.set(selected_path)

    def start_workflow() -> None:
        selected_image = image_path.get().strip()
        selected_csv = csv_path.get().strip()
        selected_output = output_path.get().strip() or None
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

        if not selected_image or not selected_csv:
            messagebox.showerror(
                "缺少輸入",
                "請先選擇底圖與 CSV 檔案。",
                parent=root,
            )
            return
        if not os.path.isfile(selected_image):
            messagebox.showerror(
                "找不到底圖",
                f"底圖檔案不存在：\n{selected_image}",
                parent=root,
            )
            return
        if not os.path.isfile(selected_csv):
            messagebox.showerror(
                "找不到 CSV",
                f"CSV 檔案不存在：\n{selected_csv}",
                parent=root,
            )
            return

        try:
            centers_x, centers_y, _ = load_patch_coordinates(selected_csv)
            source_image = load_image(selected_image)
            image_height, image_width = source_image.shape[:2]
            validate_coordinates_fit_image(
                centers_x, centers_y, image_width, image_height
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
        if csv_stem.endswith("_features") and image_stem.endswith("_background"):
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
            reuse_saved_ranges = messagebox.askyesno(
                "已存在框選",
                f"此底圖已有 {len(saved_ranges)} 個選取方格。\n"
                "要載入既有框選嗎？選「否」會重新框選。",
                parent=root,
            )

        start_button.configure(state=tk.DISABLED)
        root.withdraw()
        try:
            region_classifications = (
                dict(saved_classifications) if reuse_saved_ranges else {}
            )

            def classify_region(
                region_number: int,
                region_count: int,
                component: List[Tuple[int, int, int, int]],
            ) -> bool:
                anchor = _region_anchor(component)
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

            if reuse_saved_ranges and saved_ranges is not None:
                selected_ranges = pick_image_ranges(
                    selected_image,
                    initial_ranges=saved_ranges,
                    on_region_classification=classify_region,
                )
            else:
                selected_ranges = pick_image_ranges(
                    selected_image,
                    on_region_classification=classify_region,
                )

            root.deiconify()
            root.lift()
            components = group_image_ranges(selected_ranges)

            if selected_ranges:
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

            result_path = plot_coherence_scatter(
                selected_csv,
                output_path=selected_output,
                image_path=selected_image,
                use_background=overlay_background.get(),
                top_percent=selected_top_percent,
                bottom_percent=selected_bottom_percent,
                show=True,
                selected_ranges=selected_ranges,
                selected_range_categories=selected_range_categories,
            )
            scatter_stem, _ = os.path.splitext(result_path)
            distribution_path = plot_coherence_distribution(
                selected_csv,
                output_path=f"{scatter_stem}_coherence_distribution.png",
                top_percent=selected_top_percent,
                bottom_percent=selected_bottom_percent,
                show=True,
            )
        except RegionClassificationCancelled:
            root.deiconify()
            start_button.configure(state=tk.NORMAL)
            return
        except (OSError, ValueError, RuntimeError) as error:
            root.deiconify()
            start_button.configure(state=tk.NORMAL)
            messagebox.showerror("處理失敗", str(error), parent=root)
            return

        root.deiconify()
        completion_message = (
            f"散佈圖已儲存：\n{result_path}\n\n"
            f"coherence 分布圖已儲存：\n{distribution_path}"
        )
        if selected_ranges:
            completion_message += (
                "\n方格選取座標與區域類別已儲存：\n"
                f"{image_ranges_json_path(selected_image)}"
            )
        messagebox.showinfo(
            "完成",
            completion_message,
            parent=root,
        )
        root.destroy()

    fields = [
        ("底圖：", image_path, browse_image),
        ("CSV：", csv_path, browse_csv),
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

    percent_row = len(fields)
    tk.Label(root, text="coherence 前百分比：", anchor="w").grid(
        row=percent_row, column=0, padx=(12, 6), pady=8, sticky="w"
    )
    tk.Entry(root, textvariable=top_percent, width=12).grid(
        row=percent_row, column=1, padx=6, pady=8, sticky="w"
    )
    tk.Label(root, text="例如 5 表示前 5%").grid(
        row=percent_row, column=2, padx=(6, 12), pady=8, sticky="w"
    )

    bottom_percent_row = percent_row + 1
    tk.Label(root, text="coherence 後百分比：", anchor="w").grid(
        row=bottom_percent_row, column=0, padx=(12, 6), pady=8, sticky="w"
    )
    tk.Entry(root, textvariable=bottom_percent, width=12).grid(
        row=bottom_percent_row, column=1, padx=6, pady=8, sticky="w"
    )
    tk.Label(root, text="例如 5 表示後 5%；0 可停用").grid(
        row=bottom_percent_row, column=2, padx=(6, 12), pady=8, sticky="w"
    )

    overlay_row = bottom_percent_row + 1
    tk.Checkbutton(
        root,
        text="將底圖疊入輸出散佈圖",
        variable=overlay_background,
    ).grid(row=overlay_row, column=0, columnspan=3, padx=12, pady=8, sticky="w")

    output_row = overlay_row + 1
    tk.Label(root, text="輸出 PNG（可留白使用預設位置）：", anchor="w").grid(
        row=output_row, column=0, padx=(12, 6), pady=8, sticky="w"
    )
    tk.Entry(root, textvariable=output_path, width=72).grid(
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
