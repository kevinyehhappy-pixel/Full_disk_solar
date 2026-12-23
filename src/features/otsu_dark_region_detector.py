"""Find dark solar regions inside the Class 2 0.92R usable area."""

import argparse
import csv
import math
import os
import sys
import tkinter as tk
from tkinter import filedialog, messagebox
from typing import List, Optional, Tuple

import cv2
import numpy as np

_CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(os.path.dirname(_CURRENT_DIR))
_APPS_DIR = os.path.join(_PROJECT_ROOT, "apps")
if _APPS_DIR not in sys.path:
    sys.path.insert(0, _APPS_DIR)

from image_coordinate_picker import load_image
from image_range_picker import GRID_CELL_SIZE, get_selectable_image_ranges


_MAX_RADIUS_RATIO = 0.92
_INSET_PIXELS = 0.0
_DEFAULT_MIN_DARK_FRACTION = 0.5
DarkCell = Tuple[int, int, int, int, int, int, float]


def _fraction_argument(value: str) -> float:
    try:
        fraction = float(_normalize_decimal_input(value))
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "must be a number greater than 0 and at most 1"
        ) from error
    if not math.isfinite(fraction) or not 0.0 < fraction <= 1.0:
        raise argparse.ArgumentTypeError(
            "must be a number greater than 0 and at most 1"
        )
    return fraction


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


def detect_dark_cells(
    image: np.ndarray,
    min_dark_fraction: float = _DEFAULT_MIN_DARK_FRACTION,
) -> Tuple[float, np.ndarray, np.ndarray, List[DarkCell]]:
    """Run Otsu on selectable pixels and return masks plus dark 32px cells."""
    if not math.isfinite(min_dark_fraction) or not 0.0 < min_dark_fraction <= 1.0:
        raise ValueError("min_dark_fraction 必須大於 0 且不超過 1。")
    if image.dtype != np.uint8:
        raise ValueError("輸入影像必須是 uint8 格式。")
    if image.ndim == 2:
        gray_image = image
    elif image.ndim == 3 and image.shape[2] == 3:
        gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        raise ValueError("輸入影像必須是灰階或三通道 BGR 影像。")

    selectable_ranges = get_selectable_image_ranges(
        image,
        max_radius_ratio=_MAX_RADIUS_RATIO,
        inset_pixels=_INSET_PIXELS,
    )
    allowed_mask = np.zeros(gray_image.shape, dtype=bool)
    for x1, y1, x2, y2 in selectable_ranges:
        allowed_mask[y1 : y2 + 1, x1 : x2 + 1] = True

    allowed_pixels = gray_image[allowed_mask]
    if np.unique(allowed_pixels).size < 2:
        raise ValueError("0.92R 可選範圍內的亮度不足兩種，無法使用 Otsu 分割。")

    threshold, thresholded = cv2.threshold(
        allowed_pixels.reshape(-1, 1),
        0,
        255,
        cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU,
    )
    dark_mask = np.zeros(gray_image.shape, dtype=np.uint8)
    dark_mask[allowed_mask] = thresholded.reshape(-1)

    dark_cells: List[DarkCell] = []
    for x1, y1, x2, y2 in selectable_ranges:
        cell_mask = dark_mask[y1 : y2 + 1, x1 : x2 + 1]
        dark_pixel_count = int(np.count_nonzero(cell_mask))
        cell_pixel_count = int(cell_mask.size)
        dark_fraction = dark_pixel_count / cell_pixel_count
        if dark_fraction >= min_dark_fraction:
            dark_cells.append(
                (
                    x1,
                    y1,
                    x2,
                    y2,
                    dark_pixel_count,
                    cell_pixel_count,
                    dark_fraction,
                )
            )

    return float(threshold), allowed_mask, dark_mask, dark_cells


def _write_png(path: str, image: np.ndarray) -> None:
    success, encoded = cv2.imencode(".png", image)
    if not success:
        raise OSError(f"無法編碼輸出影像：{path}")
    encoded.tofile(path)


def _create_overlay(
    image: np.ndarray,
    allowed_mask: np.ndarray,
    dark_mask: np.ndarray,
    dark_cells: List[DarkCell],
) -> np.ndarray:
    overlay = image.copy()
    overlay[~allowed_mask] = (
        overlay[~allowed_mask].astype(np.float32) * 0.35
    ).astype(np.uint8)

    dark_pixels = dark_mask > 0
    dark_colors = overlay[dark_pixels].astype(np.float32)
    dark_colors[:, 0] *= 0.55
    dark_colors[:, 1] *= 0.55
    dark_colors[:, 2] = dark_colors[:, 2] * 0.55 + 255 * 0.45
    overlay[dark_pixels] = np.clip(dark_colors, 0, 255).astype(np.uint8)

    allowed_contours, _ = cv2.findContours(
        allowed_mask.astype(np.uint8) * 255,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )
    cv2.drawContours(overlay, allowed_contours, -1, (255, 255, 0), 2)
    for x1, y1, x2, y2, _, _, _ in dark_cells:
        cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 255, 255), 1)
    return overlay


def analyze_image(
    image_path: str,
    output_directory: Optional[str] = None,
    min_dark_fraction: float = _DEFAULT_MIN_DARK_FRACTION,
) -> Tuple[str, str, str, float, int]:
    """Save the Otsu mask, selected-cell overlay, and cell statistics CSV."""
    image = load_image(image_path)
    threshold, allowed_mask, dark_mask, dark_cells = detect_dark_cells(
        image,
        min_dark_fraction=min_dark_fraction,
    )

    source_stem = os.path.splitext(os.path.basename(image_path))[0]
    destination = os.path.abspath(
        output_directory or os.path.dirname(os.path.abspath(image_path))
    )
    os.makedirs(destination, exist_ok=True)
    mask_path = os.path.join(destination, f"{source_stem}_otsu_dark_mask.png")
    overlay_path = os.path.join(
        destination,
        f"{source_stem}_otsu_dark_cells.png",
    )
    cells_path = os.path.join(
        destination,
        f"{source_stem}_otsu_dark_cells.csv",
    )

    _write_png(mask_path, dark_mask)
    _write_png(
        overlay_path,
        _create_overlay(image, allowed_mask, dark_mask, dark_cells),
    )
    with open(cells_path, "w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "x1",
                "y1",
                "x2",
                "y2",
                "dark_pixel_count",
                "cell_pixel_count",
                "dark_fraction",
            ]
        )
        writer.writerows(dark_cells)

    return mask_path, overlay_path, cells_path, threshold, len(dark_cells)


def run_gui(
    output_directory: Optional[str] = None,
    min_dark_fraction: float = _DEFAULT_MIN_DARK_FRACTION,
) -> None:
    root = tk.Tk()
    root.title("Otsu 日面暗區偵測")
    root.resizable(False, False)

    image_path = tk.StringVar()
    output_path = tk.StringVar(value=output_directory or "")
    dark_fraction = tk.StringVar(value=f"{min_dark_fraction:g}")
    decimal_entry_validator = root.register(_is_decimal_entry_value)
    status = tk.StringVar(value="選擇底圖後開始分析。")

    def browse_image() -> None:
        selected_path = filedialog.askopenfilename(
            parent=root,
            title="選擇日面底圖",
            filetypes=[
                (
                    "影像檔案",
                    "*.png *.jpg *.jpeg *.bmp *.tif *.tiff",
                ),
                ("所有檔案", "*.*"),
            ],
        )
        if selected_path:
            image_path.set(selected_path)

    def browse_output_directory() -> None:
        selected_path = filedialog.askdirectory(
            parent=root,
            title="選擇結果輸出資料夾",
            mustexist=True,
        )
        if selected_path:
            output_path.set(selected_path)

    def start_analysis() -> None:
        selected_image = image_path.get().strip()
        if not selected_image:
            messagebox.showerror("缺少底圖", "請先選擇日面底圖。", parent=root)
            return
        if not os.path.isfile(selected_image):
            messagebox.showerror(
                "找不到底圖",
                f"底圖檔案不存在：\n{selected_image}",
                parent=root,
            )
            return
        try:
            selected_fraction = _fraction_argument(dark_fraction.get())
        except argparse.ArgumentTypeError as error:
            messagebox.showerror(
                "暗區比例無效",
                str(error),
                parent=root,
            )
            return

        analyze_button.configure(state=tk.DISABLED)
        status.set("正在分析影像，請稍候……")
        root.update_idletasks()
        try:
            mask_path, overlay_path, cells_path, threshold, cell_count = (
                analyze_image(
                    selected_image,
                    output_directory=output_path.get().strip() or None,
                    min_dark_fraction=selected_fraction,
                )
            )
        except (OSError, ValueError, cv2.error) as error:
            status.set("分析失敗。")
            messagebox.showerror("分析失敗", str(error), parent=root)
        else:
            status.set(f"完成：Otsu 門檻 {threshold:g}，框選 {cell_count} 個方格。")
            messagebox.showinfo(
                "分析完成",
                (
                    f"Otsu 暗區亮度門檻：{threshold:g}\n"
                    f"框選方格數：{cell_count}\n\n"
                    f"暗區遮罩：\n{mask_path}\n\n"
                    f"方格框選預覽：\n{overlay_path}\n\n"
                    f"方格資料：\n{cells_path}"
                ),
                parent=root,
            )
        finally:
            analyze_button.configure(state=tk.NORMAL)

    root.columnconfigure(1, weight=1)
    tk.Label(root, text="日面底圖：", anchor="w").grid(
        row=0, column=0, padx=(12, 6), pady=8, sticky="w"
    )
    tk.Entry(root, textvariable=image_path, width=64).grid(
        row=0, column=1, padx=6, pady=8, sticky="ew"
    )
    tk.Button(root, text="瀏覽...", command=browse_image, width=10).grid(
        row=0, column=2, padx=(6, 12), pady=8
    )

    tk.Label(root, text="輸出資料夾（可留空）：", anchor="w").grid(
        row=1, column=0, padx=(12, 6), pady=8, sticky="w"
    )
    tk.Entry(root, textvariable=output_path, width=64).grid(
        row=1, column=1, padx=6, pady=8, sticky="ew"
    )
    tk.Button(
        root,
        text="瀏覽...",
        command=browse_output_directory,
        width=10,
    ).grid(row=1, column=2, padx=(6, 12), pady=8)

    tk.Label(root, text="方格暗像素比例門檻：", anchor="w").grid(
        row=2, column=0, padx=(12, 6), pady=8, sticky="w"
    )
    tk.Entry(
        root,
        textvariable=dark_fraction,
        width=12,
        validate="key",
        validatecommand=(decimal_entry_validator, "%P"),
    ).grid(
        row=2, column=1, padx=6, pady=8, sticky="w"
    )
    tk.Label(
        root,
        text=(
            f"0 到 1，預設 {_DEFAULT_MIN_DARK_FRACTION:g}"
            "（小數點可用 . 或 ,）"
        ),
        anchor="w",
    ).grid(row=2, column=2, padx=(6, 12), pady=8, sticky="w")

    analyze_button = tk.Button(
        root,
        text="開始 Otsu 暗區分析",
        command=start_analysis,
        width=24,
    )
    analyze_button.grid(row=3, column=0, columnspan=3, pady=(8, 4))
    tk.Label(root, textvariable=status, anchor="w").grid(
        row=4,
        column=0,
        columnspan=3,
        padx=12,
        pady=(4, 12),
        sticky="w",
    )
    root.mainloop()


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description=(
            "在與 Class 2 相同的 0.92R 可用範圍內，"
            "使用 Otsu 找暗區並標示符合比例的 32px 方格。"
        )
    )
    parser.add_argument(
        "image_path",
        nargs="?",
        default=None,
        help="輸入日面影像路徑；省略時開啟圖形介面選擇",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="輸出資料夾（預設為輸入影像所在資料夾）",
    )
    parser.add_argument(
        "--min-dark-fraction",
        type=_fraction_argument,
        default=_DEFAULT_MIN_DARK_FRACTION,
        help=(
            "方格內至少需有多少比例的 Otsu 暗像素才會框選"
            f"（預設 {_DEFAULT_MIN_DARK_FRACTION:g}）"
        ),
    )
    args = parser.parse_args(argv)

    if args.image_path is None:
        run_gui(
            output_directory=args.output_dir,
            min_dark_fraction=args.min_dark_fraction,
        )
        return

    mask_path, overlay_path, cells_path, threshold, cell_count = analyze_image(
        args.image_path,
        output_directory=args.output_dir,
        min_dark_fraction=args.min_dark_fraction,
    )
    print(f"Otsu 暗區亮度門檻：{threshold:g}")
    print(f"符合暗區比例的 {GRID_CELL_SIZE}px 方格數：{cell_count}")
    print(f"暗區遮罩：{mask_path}")
    print(f"暗區與方格預覽：{overlay_path}")
    print(f"方格座標與暗像素比例：{cells_path}")


if __name__ == "__main__":
    main()
