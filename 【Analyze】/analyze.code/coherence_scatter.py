"""Plot CSV patch centers, colored by coherence."""
import argparse
import csv
import os
from typing import List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle


_CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(os.path.dirname(_CURRENT_DIR))
_PROCESS_IMAGE_DIR = os.path.join(
    _PROJECT_ROOT, "【Process】", "process.export", "process.image"
)
_REGION_CATEGORY_COLORS = {
    "filament": "cyan",
    "sunspot": "magenta",
    "active-region": "yellow",
}


def load_patch_coordinates(csv_path: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load finite center_x, center_y, and coherence columns from a feature CSV."""
    with open(csv_path, newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        required = {"center_x", "center_y", "coherence"}
        if reader.fieldnames is None:
            raise ValueError("CSV 缺少標題列。")
        missing = required.difference(reader.fieldnames)
        if missing:
            raise ValueError(f"CSV 缺少必要欄位: {', '.join(sorted(missing))}")

        centers_x = []
        centers_y = []
        coherences = []
        for line_number, row in enumerate(reader, start=2):
            try:
                x = float(row["center_x"])
                y = float(row["center_y"])
                coherence = float(row["coherence"])
            except (TypeError, ValueError) as error:
                raise ValueError(f"CSV 第 {line_number} 列含有無效數值。") from error

            if np.isfinite(x) and np.isfinite(y) and np.isfinite(coherence):
                centers_x.append(x)
                centers_y.append(y)
                coherences.append(coherence)

    return (
        np.asarray(centers_x, dtype=float),
        np.asarray(centers_y, dtype=float),
        np.asarray(coherences, dtype=float),
    )


def validate_coordinates_fit_image(
    centers_x: np.ndarray,
    centers_y: np.ndarray,
    image_width: int,
    image_height: int,
) -> None:
    """Raise when any CSV patch center falls outside the image pixel bounds."""
    outside_image = (
        (centers_x < 0)
        | (centers_x >= image_width)
        | (centers_y < 0)
        | (centers_y >= image_height)
    )
    if np.any(outside_image):
        raise ValueError(
            "CSV 座標與底圖尺寸不吻合："
            f"底圖為 {image_width}x{image_height}，"
            f"{int(np.count_nonzero(outside_image))}/{len(centers_x)} "
            "個座標超出底圖範圍。請確認底圖與 CSV 來自同一張影像。"
        )


def _find_matching_background(csv_path: str) -> Optional[str]:
    filename = os.path.basename(csv_path)
    suffix = "_features.csv"
    base_name = filename[:-len(suffix)] if filename.endswith(suffix) else os.path.splitext(filename)[0]
    candidate = os.path.join(_PROCESS_IMAGE_DIR, f"{base_name}_background.png")
    return candidate if os.path.isfile(candidate) else None


def plot_coherence_scatter(
    csv_path: str,
    output_path: Optional[str] = None,
    image_path: Optional[str] = None,
    use_background: bool = True,
    top_percent: float = 5.0,
    point_size: float = 32.0,
    show: bool = False,
    pick_ranges: bool = False,
    bottom_percent: float = 0.0,
    selected_ranges: Optional[List[Tuple[int, int, int, int]]] = None,
    selected_range_categories: Optional[List[str]] = None,
) -> str:
    """Color highest/lowest coherence percentiles red/orange, others blue."""
    if (
        not np.isfinite(top_percent)
        or top_percent <= 0.0
        or top_percent > 100.0
    ):
        raise ValueError("top_percent 必須大於 0 且不超過 100。")
    if (
        not np.isfinite(bottom_percent)
        or bottom_percent < 0.0
        or bottom_percent > 100.0
    ):
        raise ValueError("bottom_percent 必須介於 0 至 100。")
    if top_percent + bottom_percent > 100.0:
        raise ValueError("top_percent 與 bottom_percent 加總不可超過 100。")
    if not np.isfinite(point_size) or point_size <= 0:
        raise ValueError("point_size 必須是大於 0 的有限數值。")

    centers_x, centers_y, coherences = load_patch_coordinates(csv_path)
    if centers_x.size == 0:
        raise ValueError("CSV 中沒有可繪製的有效座標與 coherence 資料。")

    threshold = float(np.percentile(coherences, 100.0 - top_percent))
    high_coherence = coherences >= threshold
    if bottom_percent > 0.0:
        bottom_threshold = float(np.percentile(coherences, bottom_percent))
        low_coherence = (coherences <= bottom_threshold) & ~high_coherence
    else:
        bottom_threshold = None
        low_coherence = np.zeros(coherences.shape, dtype=bool)
    remaining = ~(high_coherence | low_coherence)

    if image_path is None and use_background:
        image_path = _find_matching_background(csv_path)

    background = None
    if image_path is not None:
        import cv2

        try:
            encoded = np.fromfile(image_path, dtype=np.uint8)
        except OSError as error:
            raise FileNotFoundError(f"無法讀取底圖: {image_path}") from error
        background = cv2.imdecode(encoded, cv2.IMREAD_UNCHANGED)
        if background is None:
            raise ValueError(f"無效或不支援的底圖檔案: {image_path}")
        if background.ndim == 3 and background.shape[2] == 3:
            background = cv2.cvtColor(background, cv2.COLOR_BGR2RGB)
        elif background.ndim == 3 and background.shape[2] == 4:
            background = cv2.cvtColor(background, cv2.COLOR_BGRA2RGBA)

        image_height, image_width = background.shape[:2]
        validate_coordinates_fit_image(
            centers_x, centers_y, image_width, image_height
        )

    if selected_ranges is None:
        selected_ranges = []
    if selected_range_categories is None:
        selected_range_categories = []
    if selected_range_categories and len(selected_range_categories) != len(
        selected_ranges
    ):
        raise ValueError(
            "selected_range_categories 必須與 selected_ranges 數量相同。"
        )
    if any(
        not isinstance(category, str)
        or category not in _REGION_CATEGORY_COLORS
        for category in selected_range_categories
    ):
        raise ValueError("選取區域包含不支援的日面類別。")
    if pick_ranges and not selected_ranges:
        if image_path is None:
            raise FileNotFoundError(
                "框選區域需要底圖；請提供 --image 或使用與 CSV 同名的背景圖。"
            )
        from image_range_picker import pick_image_ranges

        selected_ranges = pick_image_ranges(image_path)

    if output_path is None:
        base_name = os.path.splitext(os.path.basename(csv_path))[0]
        output_path = os.path.join(
            os.path.dirname(os.path.abspath(csv_path)),
            (
                f"{base_name}_coherence_top_{top_percent:g}pct_"
                f"bottom_{bottom_percent:g}pct_scatter.png"
                if bottom_percent > 0.0
                else f"{base_name}_coherence_top_{top_percent:g}pct_scatter.png"
            ),
        )
    output_path = os.path.abspath(output_path)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    fig, axis = plt.subplots(figsize=(10, 10))
    if background is not None and use_background:
        axis.imshow(background, origin="upper", cmap="gray")
    else:
        axis.set_aspect("equal", adjustable="box")

    axis.scatter(
        centers_x[remaining],
        centers_y[remaining],
        color="blue",
        s=point_size,
        edgecolors="none",
    )
    if bottom_threshold is not None:
        axis.scatter(
            centers_x[low_coherence],
            centers_y[low_coherence],
            color="orange",
            s=point_size,
            edgecolors="none",
        )
    axis.scatter(
        centers_x[high_coherence],
        centers_y[high_coherence],
        color="red",
        s=point_size,
        edgecolors="none",
    )
    for index, (x1, y1, x2, y2) in enumerate(selected_ranges):
        edge_color = (
            _REGION_CATEGORY_COLORS[selected_range_categories[index]]
            if selected_range_categories
            else "lime"
        )
        axis.add_patch(
            Rectangle(
                (x1 - 0.5, y1 - 0.5),
                x2 - x1 + 1,
                y2 - y1 + 1,
                fill=False,
                edgecolor=edge_color,
                linewidth=1.5,
                zorder=3,
            )
        )

    legend_handles = [
        Line2D(
            [0], [0], marker="o", linestyle="none", color="red",
            label=f"Top {top_percent:g}% (coherence >= {threshold:.4g})",
        ),
    ]
    if bottom_threshold is not None:
        legend_handles.append(
            Line2D(
                [0], [0], marker="o", linestyle="none", color="orange",
                label=(
                    f"Bottom {bottom_percent:g}% "
                    f"(coherence <= {bottom_threshold:.4g})"
                ),
            )
        )
    legend_handles.append(
        Line2D(
            [0], [0], marker="o", linestyle="none", color="blue",
            label="Remaining",
        )
    )
    if selected_ranges and selected_range_categories:
        for category, color in _REGION_CATEGORY_COLORS.items():
            if category in selected_range_categories:
                legend_handles.append(
                    Patch(
                        facecolor="none",
                        edgecolor=color,
                        linewidth=1.5,
                        label=category,
                    )
                )
    elif selected_ranges:
        legend_handles.append(
            Patch(
                facecolor="none",
                edgecolor="lime",
                linewidth=1.5,
                label="Selected image ranges",
            )
        )
    axis.legend(
        handles=legend_handles,
        loc="upper right",
    )
    if selected_ranges and background is not None:
        background_height, background_width = background.shape[:2]
        axis.set_xlim(-0.5, background_width - 0.5)
        axis.set_ylim(background_height - 0.5, -0.5)
    else:
        axis.set_xlim(0, 2000)
        axis.set_ylim(2000, 0)
    axis.set_xlabel("center_x (pixel)")
    axis.set_ylabel("center_y (pixel)")
    if bottom_threshold is not None:
        title = (
            f"Patch Centers by Coherence "
            f"(top {top_percent:g}%, bottom {bottom_percent:g}%)"
        )
    else:
        title = f"Patch Centers by Coherence (top {top_percent:g}%)"
    axis.set_title(title)
    axis.grid(False)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)

    if show:
        plt.show()
    plt.close(fig)
    print(f"有效方格數: {len(centers_x)}")
    print(f"第 {100.0 - top_percent:g} 百分位 coherence 門檻: {threshold:g}")
    print(f"紅點（達到或高於門檻）: {int(np.count_nonzero(high_coherence))}")
    if bottom_threshold is not None:
        print(f"第 {bottom_percent:g} 百分位 coherence 門檻: {bottom_threshold:g}")
        print(f"橘點（達到或低於底標）: {int(np.count_nonzero(low_coherence))}")
    print(f"藍點（其餘）: {int(np.count_nonzero(remaining))}")
    if selected_ranges:
        print(f"已框選並標示的區域數: {len(selected_ranges)}")
    print(f"散佈圖已儲存: {output_path}")
    return output_path


def plot_coherence_distribution(
    csv_path: str,
    output_path: Optional[str] = None,
    top_percent: float = 5.0,
    bottom_percent: float = 0.0,
    show: bool = False,
) -> str:
    """Plot patch counts by coherence, with summary and percentile markers."""
    if (
        not np.isfinite(top_percent)
        or top_percent <= 0.0
        or top_percent > 100.0
    ):
        raise ValueError("top_percent 必須大於 0 且不超過 100。")
    if (
        not np.isfinite(bottom_percent)
        or bottom_percent < 0.0
        or bottom_percent > 100.0
    ):
        raise ValueError("bottom_percent 必須介於 0 至 100。")
    if top_percent + bottom_percent > 100.0:
        raise ValueError("top_percent 與 bottom_percent 加總不可超過 100。")

    _, _, coherences = load_patch_coordinates(csv_path)
    if coherences.size == 0:
        raise ValueError("CSV 中沒有可繪製的有效 coherence 資料。")

    top_threshold = float(np.percentile(coherences, 100.0 - top_percent))
    bottom_threshold = (
        float(np.percentile(coherences, bottom_percent))
        if bottom_percent > 0.0
        else None
    )
    mean_coherence = float(np.mean(coherences))
    median_coherence = float(np.median(coherences))

    if output_path is None:
        base_name = os.path.splitext(os.path.basename(csv_path))[0]
        output_path = os.path.join(
            os.path.dirname(os.path.abspath(csv_path)),
            f"{base_name}_coherence_distribution.png",
        )
    output_path = os.path.abspath(output_path)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    fig, axis = plt.subplots(figsize=(10, 6))
    axis.hist(
        coherences,
        bins=30,
        color="steelblue",
        edgecolor="white",
        alpha=0.85,
        label="Patch count",
    )
    axis.axvline(
        mean_coherence,
        color="green",
        linestyle="-.",
        linewidth=1.5,
        label=f"Mean = {mean_coherence:.4g}",
    )
    axis.axvline(
        median_coherence,
        color="purple",
        linestyle=":",
        linewidth=1.8,
        label=f"Median = {median_coherence:.4g}",
    )
    axis.axvline(
        top_threshold,
        color="red",
        linestyle="--",
        linewidth=1.5,
        label=f"Top {top_percent:g}% threshold = {top_threshold:.4g}",
    )
    if bottom_threshold is not None:
        axis.axvline(
            bottom_threshold,
            color="orange",
            linestyle="--",
            linewidth=1.5,
            label=(
                f"Bottom {bottom_percent:g}% threshold "
                f"= {bottom_threshold:.4g}"
            ),
        )

    axis.set_xlabel("Coherence")
    axis.set_ylabel("Number of patches")
    axis.set_title(f"Coherence Distribution (n={coherences.size})")
    axis.set_axisbelow(True)
    axis.grid(axis="y", alpha=0.25)
    axis.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)

    if show:
        plt.show()
    plt.close(fig)
    print(f"coherence 分布圖已儲存: {output_path}")
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="依 feature CSV 的 center_x/center_y 繪圖，並用顏色表示 coherence。"
    )
    parser.add_argument("csv_path", help="Class 4 輸出的 *_features.csv")
    parser.add_argument("--output", default=None, help="PNG 輸出路徑")
    parser.add_argument("--image", default=None, help="選擇疊加的底圖；省略時自動找同名底圖")
    parser.add_argument(
        "--no-background",
        action="store_true",
        help="不疊加日面底圖，只繪製座標散佈圖",
    )
    parser.add_argument(
        "--top-percent",
        type=float,
        default=5.0,
        help="將 coherence 排名前百分之幾的方格標紅（預設 5）",
    )
    parser.add_argument(
        "--bottom-percent",
        type=float,
        default=0.0,
        help="將 coherence 排名最後百分之幾的方格標橘；0 表示停用（預設 0）",
    )
    parser.add_argument("--point-size", type=float, default=32.0, help="散點大小（預設 32）")
    parser.add_argument(
        "--pick-ranges",
        action="store_true",
        help="在底圖上框選區域，並將範圍標示於散佈圖",
    )
    parser.add_argument("--show", action="store_true", help="儲存後顯示圖形視窗")
    args = parser.parse_args()

    plot_coherence_scatter(
        args.csv_path,
        output_path=args.output,
        image_path=args.image,
        use_background=not args.no_background,
        top_percent=args.top_percent,
        bottom_percent=args.bottom_percent,
        point_size=args.point_size,
        show=args.show or args.pick_ranges,
        pick_ranges=args.pick_ranges,
    )


if __name__ == "__main__":
    main()
