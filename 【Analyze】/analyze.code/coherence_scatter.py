"""Plot CSV patch centers, colored by coherence."""
import argparse
import csv
import os
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch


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
_CATEGORY_COMPARISON_COLORS = {
    "filament": "tab:blue",
    "sunspot": "tab:orange",
    "active-region": "tab:green",
}


def _selected_range_outline_segments(
    selected_ranges: List[Tuple[int, int, int, int]],
    selected_range_categories: List[str],
) -> List[
    Tuple[
        Optional[str],
        Tuple[float, float],
        Tuple[float, float],
    ]
]:
    edge_counts: Dict[
        Tuple[
            Optional[str],
            Tuple[Tuple[float, float], Tuple[float, float]],
        ],
        int,
    ] = {}
    seen_ranges = set()
    for index, (x1, y1, x2, y2) in enumerate(selected_ranges):
        category = (
            selected_range_categories[index]
            if selected_range_categories
            else None
        )
        range_key = (category, x1, y1, x2, y2)
        if range_key in seen_ranges:
            continue
        seen_ranges.add(range_key)

        left, right = x1 - 0.5, x2 + 0.5
        top, bottom = y1 - 0.5, y2 + 0.5
        corners = (
            ((left, top), (right, top)),
            ((right, top), (right, bottom)),
            ((right, bottom), (left, bottom)),
            ((left, bottom), (left, top)),
        )
        for start, end in corners:
            edge = tuple(sorted((start, end)))
            edge_key = (category, edge)
            edge_counts[edge_key] = edge_counts.get(edge_key, 0) + 1

    return [
        (category, edge[0], edge[1])
        for (category, edge), count in edge_counts.items()
        if count == 1
    ]


def _selected_region_statistics_rows(
    centers_x: np.ndarray,
    centers_y: np.ndarray,
    coherences: np.ndarray,
    high_coherence: np.ndarray,
    high_coherence_threshold: float,
    selected_ranges: List[Tuple[int, int, int, int]],
    selected_range_categories: List[str],
) -> List[Dict[str, object]]:
    from image_range_picker import group_image_ranges

    range_categories = {
        region: selected_range_categories[index]
        for index, region in enumerate(selected_ranges)
    } if selected_range_categories else {}
    high_coherence_total = int(np.count_nonzero(high_coherence))

    def mask_for_ranges(
        ranges: List[Tuple[int, int, int, int]],
    ) -> np.ndarray:
        mask = np.zeros(centers_x.shape, dtype=bool)
        for x1, y1, x2, y2 in ranges:
            mask |= (
                (centers_x >= x1 - 0.5)
                & (centers_x < x2 + 0.5)
                & (centers_y >= y1 - 0.5)
                & (centers_y < y2 + 0.5)
            )
        return mask

    def make_row(
        scope: str,
        region_id: str,
        category: str,
        ranges: List[Tuple[int, int, int, int]],
        mask: np.ndarray,
    ) -> Dict[str, object]:
        values = coherences[mask]
        selected_high_count = int(np.count_nonzero(high_coherence & mask))
        return {
            "scope": scope,
            "region_id": region_id,
            "category": category,
            "x1": min(region[0] for region in ranges),
            "y1": min(region[1] for region in ranges),
            "x2": max(region[2] for region in ranges),
            "y2": max(region[3] for region in ranges),
            "patch_count": int(values.size),
            "coherence_mean": float(np.mean(values)) if values.size else "",
            "coherence_median": float(np.median(values)) if values.size else "",
            "high_coherence_threshold": high_coherence_threshold,
            "high_coherence_count": selected_high_count,
            "high_coherence_rate_within_region_pct": (
                100.0 * selected_high_count / values.size if values.size else ""
            ),
            "share_of_all_high_coherence_in_region_pct": (
                100.0 * selected_high_count / high_coherence_total
                if high_coherence_total
                else ""
            ),
        }

    rows = []
    components = group_image_ranges(selected_ranges)
    for region_number, component in enumerate(components, start=1):
        category = range_categories.get(component[0], "")
        rows.append(
            make_row(
                "region",
                str(region_number),
                category,
                component,
                mask_for_ranges(component),
            )
        )
    rows.append(
        make_row(
            "all_selected",
            "",
            "",
            selected_ranges,
            mask_for_ranges(selected_ranges),
        )
    )
    return rows


def _selected_region_statistics_path(scatter_path: str) -> str:
    scatter_stem, _ = os.path.splitext(scatter_path)
    return f"{scatter_stem}_selected_region_statistics.csv"


def _selected_region_probability_chart_path(scatter_path: str) -> str:
    scatter_stem, _ = os.path.splitext(scatter_path)
    return f"{scatter_stem}_selected_region_high_coherence_probability.png"


def _selected_region_classifications_path(scatter_path: str) -> str:
    scatter_stem, _ = os.path.splitext(scatter_path)
    return f"{scatter_stem}_selected_region_classifications.csv"


def _selected_category_comparison_paths(scatter_path: str) -> Tuple[str, str]:
    scatter_stem, _ = os.path.splitext(scatter_path)
    return (
        f"{scatter_stem}_category_comparison.csv",
        f"{scatter_stem}_category_comparison.png",
    )


def _wilson_interval(
    success_count: int,
    sample_count: int,
) -> Tuple[float, float]:
    """Return a 95% Wilson interval for a proportion."""
    if sample_count <= 0:
        raise ValueError("sample_count 必須大於 0。")
    if not 0 <= success_count <= sample_count:
        raise ValueError("success_count 必須介於 0 與 sample_count 之間。")

    z_score = 1.959963984540054
    proportion = success_count / sample_count
    denominator = 1.0 + z_score**2 / sample_count
    center = (
        proportion + z_score**2 / (2.0 * sample_count)
    ) / denominator
    margin = (
        z_score
        * np.sqrt(
            proportion * (1.0 - proportion) / sample_count
            + z_score**2 / (4.0 * sample_count**2)
        )
        / denominator
    )
    return max(0.0, center - margin), min(1.0, center + margin)


def _selected_category_comparison_data(
    centers_x: np.ndarray,
    centers_y: np.ndarray,
    coherences: np.ndarray,
    high_coherence: np.ndarray,
    high_coherence_threshold: float,
    selected_ranges: List[Tuple[int, int, int, int]],
    selected_range_categories: List[str],
) -> Tuple[List[Dict[str, object]], Dict[str, np.ndarray]]:
    from image_range_picker import group_image_ranges

    categories_by_range = {
        region: selected_range_categories[index]
        for index, region in enumerate(selected_ranges)
    }
    ranges_by_category: Dict[
        str, List[Tuple[int, int, int, int]]
    ] = {}
    region_counts: Dict[str, int] = {}
    for component in group_image_ranges(selected_ranges):
        category = categories_by_range.get(component[0])
        if category not in _CATEGORY_COMPARISON_COLORS:
            continue
        ranges_by_category.setdefault(category, []).extend(component)
        region_counts[category] = region_counts.get(category, 0) + 1

    rows: List[Dict[str, object]] = []
    values_by_category: Dict[str, np.ndarray] = {}
    for category in _CATEGORY_COMPARISON_COLORS:
        category_ranges = ranges_by_category.get(category)
        if not category_ranges:
            continue
        mask = np.zeros(centers_x.shape, dtype=bool)
        for x1, y1, x2, y2 in category_ranges:
            mask |= (
                (centers_x >= x1 - 0.5)
                & (centers_x < x2 + 0.5)
                & (centers_y >= y1 - 0.5)
                & (centers_y < y2 + 0.5)
            )
        values = coherences[mask]
        category_high_count = int(np.count_nonzero(high_coherence & mask))
        sample_count = int(values.size)
        if sample_count:
            ci_low, ci_high = _wilson_interval(
                category_high_count,
                sample_count,
            )
            rate_pct: object = 100.0 * category_high_count / sample_count
            ci_low_pct: object = 100.0 * ci_low
            ci_high_pct: object = 100.0 * ci_high
            mean: object = float(np.mean(values))
            median: object = float(np.median(values))
        else:
            rate_pct = ""
            ci_low_pct = ""
            ci_high_pct = ""
            mean = ""
            median = ""
        values_by_category[category] = values
        rows.append(
            {
                "category": category,
                "region_count": region_counts[category],
                "patch_count": sample_count,
                "coherence_mean": mean,
                "coherence_median": median,
                "high_coherence_threshold": high_coherence_threshold,
                "high_coherence_count": category_high_count,
                "high_coherence_rate_pct": rate_pct,
                "high_coherence_rate_ci95_low_pct": ci_low_pct,
                "high_coherence_rate_ci95_high_pct": ci_high_pct,
                "confidence_interval_method": (
                    "Wilson 95% (assumes independent patches)"
                ),
            }
        )
    return rows, values_by_category


def _plot_selected_category_comparison(
    rows: List[Dict[str, object]],
    values_by_category: Dict[str, np.ndarray],
    output_path: str,
    save_output: bool,
    show: bool,
    included_categories: Optional[List[str]] = None,
) -> str:
    plotted_rows = [
        row
        for row in rows
        if int(row["patch_count"]) > 0
        and (
            included_categories is None
            or row["category"] in included_categories
        )
    ]
    categories = [str(row["category"]) for row in plotted_rows]
    positions = np.arange(len(categories))
    fig, (distribution_axis, rate_axis) = plt.subplots(
        1,
        2,
        figsize=(13, 5.5),
    )
    if categories:
        boxplot = distribution_axis.boxplot(
            [values_by_category[category] for category in categories],
            patch_artist=True,
            showmeans=True,
        )
        for patch, category in zip(boxplot["boxes"], categories):
            patch.set_facecolor(_CATEGORY_COMPARISON_COLORS[category])
            patch.set_alpha(0.65)
        distribution_axis.set_xticks(
            positions,
            [
                f"{category}\nn={row['patch_count']}"
                for category, row in zip(categories, plotted_rows)
            ],
        )
        distribution_axis.set_ylabel("Coherence")
        distribution_axis.set_title("Coherence Distribution")
        distribution_axis.grid(axis="y", alpha=0.25)
        distribution_axis.set_axisbelow(True)

        rates = np.asarray(
            [float(row["high_coherence_rate_pct"]) for row in plotted_rows]
        )
        ci_low = np.asarray(
            [
                float(row["high_coherence_rate_ci95_low_pct"])
                for row in plotted_rows
            ]
        )
        ci_high = np.asarray(
            [
                float(row["high_coherence_rate_ci95_high_pct"])
                for row in plotted_rows
            ]
        )
        rate_axis.bar(
            positions,
            rates,
            color=[
                _CATEGORY_COMPARISON_COLORS[category]
                for category in categories
            ],
            alpha=0.75,
        )
        rate_axis.errorbar(
            positions,
            rates,
            yerr=np.vstack((rates - ci_low, ci_high - rates)),
            fmt="none",
            ecolor="black",
            capsize=4,
        )
        rate_axis.bar_label(
            rate_axis.containers[0],
            labels=[f"{rate:.1f}%" for rate in rates],
            padding=3,
            fontsize=8,
        )
        rate_axis.set_xticks(positions, categories, rotation=15, ha="right")
        rate_axis.set_ylim(0, 110)
        rate_axis.set_ylabel("High coherence patches (%)")
        rate_axis.set_title("High Coherence Rate (95% Wilson CI)")
        rate_axis.grid(axis="y", alpha=0.25)
        rate_axis.set_axisbelow(True)
    else:
        distribution_axis.text(
            0.5,
            0.5,
            "No CSV patches fall inside the classified regions.",
            ha="center",
            va="center",
            wrap=True,
            transform=distribution_axis.transAxes,
        )
        rate_axis.axis("off")

    fig.suptitle("Coherence Comparison by Region Category")
    fig.tight_layout()
    if save_output:
        fig.savefig(output_path, dpi=180)
    if show:
        plt.show()
    plt.close(fig)
    return output_path


def _selected_region_classification_rows(
    selected_ranges: List[Tuple[int, int, int, int]],
    selected_range_categories: List[str],
) -> List[Dict[str, object]]:
    from image_range_picker import group_image_ranges

    categories_by_range = {
        region: selected_range_categories[index]
        for index, region in enumerate(selected_ranges)
    } if selected_range_categories else {}
    rows = []
    for region_id, component in enumerate(
        group_image_ranges(selected_ranges),
        start=1,
    ):
        for x1, y1, x2, y2 in component:
            rows.append(
                {
                    "region_id": region_id,
                    "category": categories_by_range.get((x1, y1, x2, y2), ""),
                    "x1": x1,
                    "y1": y1,
                    "x2": x2,
                    "y2": y2,
                }
            )
    return rows


def _plot_selected_region_probabilities(
    statistics_rows: List[Dict[str, object]],
    output_path: str,
    save_output: bool,
    show: bool,
    omit_zero_zero_regions: bool,
    show_within_region_rate: bool,
    show_high_coherence_share: bool,
) -> str:
    plotted_rows = [
        row
        for row in statistics_rows
        if not (
            omit_zero_zero_regions
            and row["scope"] == "region"
            and row["high_coherence_rate_within_region_pct"] == 0.0
            and row["share_of_all_high_coherence_in_region_pct"] == 0.0
        )
    ]
    labels = []
    within_region_rates = []
    share_of_high_coherence = []
    for row in plotted_rows:
        if row["scope"] == "all_selected":
            labels.append("All selected")
        else:
            category = row["category"]
            suffix = f" ({category})" if category else ""
            labels.append(f"Region {row['region_id']}{suffix}")
        within_region_rates.append(
            float(row["high_coherence_rate_within_region_pct"])
            if row["high_coherence_rate_within_region_pct"] != ""
            else np.nan
        )
        share_of_high_coherence.append(
            float(row["share_of_all_high_coherence_in_region_pct"])
            if row["share_of_all_high_coherence_in_region_pct"] != ""
            else np.nan
        )

    positions = np.arange(len(labels))
    bar_width = 0.38
    fig, axis = plt.subplots(figsize=(max(9, len(labels) * 1.5), 6))
    if show_within_region_rate and show_high_coherence_share:
        within_offset = -bar_width / 2
        share_offset = bar_width / 2
    else:
        within_offset = 0
        share_offset = 0
    if show_within_region_rate:
        within_bars = axis.bar(
            positions + within_offset,
            within_region_rates,
            width=bar_width,
            color="steelblue",
            label="High coherence / patches in region",
        )
        axis.bar_label(
            within_bars,
            labels=[
                f"{value:.1f}%" if np.isfinite(value) else "N/A"
                for value in within_region_rates
            ],
            padding=3,
            fontsize=8,
        )
    if show_high_coherence_share:
        share_bars = axis.bar(
            positions + share_offset,
            share_of_high_coherence,
            width=bar_width,
            color="darkorange",
            label=(
                "High coherence points in region / "
                "all high coherence points"
            ),
        )
        axis.bar_label(
            share_bars,
            labels=[
                f"{value:.1f}%" if np.isfinite(value) else "N/A"
                for value in share_of_high_coherence
            ],
            padding=3,
            fontsize=8,
        )
    axis.set_xticks(positions, labels, rotation=20, ha="right")
    axis.set_ylim(0, 110)
    axis.set_ylabel("Probability / share (%)")
    axis.set_title("High Coherence Probability in Selected Regions")
    axis.grid(axis="y", alpha=0.25)
    axis.set_axisbelow(True)
    axis.legend()
    fig.tight_layout()
    if save_output:
        fig.savefig(output_path, dpi=180)
    if show:
        plt.show()
    plt.close(fig)
    return output_path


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
    output_directory: Optional[str] = None,
    save_output: bool = True,
    generate_scatter: bool = True,
    generate_probability_graph: bool = True,
    generate_category_comparison_graph: bool = True,
    omit_zero_zero_regions: bool = False,
    show_coherence_legend: bool = True,
    show_selected_regions: bool = True,
    show_within_region_rate: bool = True,
    show_high_coherence_share: bool = True,
    included_categories: Optional[List[str]] = None,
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
    if generate_probability_graph and not (
        show_within_region_rate or show_high_coherence_share
    ):
        raise ValueError("區域機率圖至少要選擇一種比例資訊。")
    if included_categories is not None and any(
        category not in _CATEGORY_COMPARISON_COLORS
        for category in included_categories
    ):
        raise ValueError("包含的區域分類中有不支援的類別。")
    if (
        generate_category_comparison_graph
        and included_categories is not None
        and not included_categories
    ):
        raise ValueError("類別比較圖至少要選擇一種區域分類。")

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
        destination_directory = os.path.abspath(
            output_directory or os.path.dirname(os.path.abspath(csv_path))
        )
        output_path = os.path.join(
            destination_directory,
            (
                f"{base_name}_coherence_top_{top_percent:g}pct_"
                f"bottom_{bottom_percent:g}pct_scatter.png"
                if bottom_percent > 0.0
                else f"{base_name}_coherence_top_{top_percent:g}pct_scatter.png"
            ),
        )
    output_path = os.path.abspath(output_path)
    if save_output and (generate_scatter or selected_ranges):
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
    outline_segments = (
        _selected_range_outline_segments(
            selected_ranges,
            selected_range_categories,
        )
        if show_selected_regions
        else []
    )
    for category, start, end in outline_segments:
        edge_color = (
            _REGION_CATEGORY_COLORS[category]
            if category is not None
            else "lime"
        )
        axis.plot(
            [start[0], end[0]],
            [start[1], end[1]],
            color=edge_color,
            linewidth=1.5,
            zorder=3,
        )

    legend_handles = []
    if show_coherence_legend:
        legend_handles.append(
            Line2D(
                [0], [0], marker="o", linestyle="none", color="red",
                label=f"Top {top_percent:g}% (coherence >= {threshold:.4g})",
            )
        )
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
    if show_selected_regions and selected_ranges and selected_range_categories:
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
    elif show_selected_regions and selected_ranges:
        legend_handles.append(
            Patch(
                facecolor="none",
                edgecolor="lime",
                linewidth=1.5,
                label="Selected image ranges",
            )
        )
    if legend_handles:
        axis.legend(handles=legend_handles, loc="upper right")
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
    if save_output and generate_scatter:
        fig.savefig(output_path, dpi=180)

    if show and generate_scatter:
        plt.show()
    plt.close(fig)
    if selected_ranges:
        classifications_path = _selected_region_classifications_path(output_path)
        if save_output:
            classification_rows = _selected_region_classification_rows(
                selected_ranges,
                selected_range_categories,
            )
            with open(
                classifications_path,
                "w",
                newline="",
                encoding="utf-8-sig",
            ) as classifications_file:
                writer = csv.DictWriter(
                    classifications_file,
                    fieldnames=["region_id", "category", "x1", "y1", "x2", "y2"],
                )
                writer.writeheader()
                writer.writerows(classification_rows)

        statistics_rows = _selected_region_statistics_rows(
            centers_x,
            centers_y,
            coherences,
            high_coherence,
            threshold,
            selected_ranges,
            selected_range_categories,
        )
        statistics_path = _selected_region_statistics_path(output_path)
        if save_output:
            with open(
                statistics_path,
                "w",
                newline="",
                encoding="utf-8-sig",
            ) as statistics_file:
                writer = csv.DictWriter(
                    statistics_file,
                    fieldnames=list(statistics_rows[0]),
                )
                writer.writeheader()
                writer.writerows(statistics_rows)

        probability_chart_path = None
        if generate_probability_graph:
            probability_chart_path = _selected_region_probability_chart_path(
                output_path
            )
            _plot_selected_region_probabilities(
                statistics_rows,
                probability_chart_path,
                save_output=save_output,
                show=show and not save_output,
                omit_zero_zero_regions=omit_zero_zero_regions,
                show_within_region_rate=show_within_region_rate,
                show_high_coherence_share=show_high_coherence_share,
            )
        if selected_range_categories and (
            save_output or generate_category_comparison_graph
        ):
            category_rows, values_by_category = (
                _selected_category_comparison_data(
                    centers_x,
                    centers_y,
                    coherences,
                    high_coherence,
                    threshold,
                    selected_ranges,
                    selected_range_categories,
                )
            )
            category_csv_path, category_chart_path = (
                _selected_category_comparison_paths(output_path)
            )
            if save_output:
                with open(
                    category_csv_path,
                    "w",
                    newline="",
                    encoding="utf-8-sig",
                ) as category_file:
                    writer = csv.DictWriter(
                        category_file,
                        fieldnames=list(category_rows[0]),
                    )
                    writer.writeheader()
                    writer.writerows(category_rows)
            if generate_category_comparison_graph:
                _plot_selected_category_comparison(
                    category_rows,
                    values_by_category,
                    category_chart_path,
                    save_output=save_output,
                    show=show,
                    included_categories=included_categories,
                )
            if save_output:
                print(f"類別 coherence 比較已儲存: {category_csv_path}")
                if generate_category_comparison_graph:
                    print(f"類別 coherence 比較圖已儲存: {category_chart_path}")
        overall = statistics_rows[-1]
        print(
            "選取區域 coherence 統計："
            f"n={overall['patch_count']}, "
            f"mean={overall['coherence_mean']}, "
            f"median={overall['coherence_median']}, "
            f"high coherence within selected="
            f"{overall['high_coherence_rate_within_region_pct']}%"
        )
        print(
            "全部高 coherence 點位於選取區域的比例："
            f"{overall['share_of_all_high_coherence_in_region_pct']}%"
        )
        if save_output:
            print(f"選取區域統計已儲存: {statistics_path}")
            if probability_chart_path is not None:
                print(f"高 coherence 機率圖已儲存: {probability_chart_path}")
            print(f"選取區域分類已儲存: {classifications_path}")
    print(f"有效方格數: {len(centers_x)}")
    print(f"第 {100.0 - top_percent:g} 百分位 coherence 門檻: {threshold:g}")
    print(f"紅點（達到或高於門檻）: {int(np.count_nonzero(high_coherence))}")
    if bottom_threshold is not None:
        print(f"第 {bottom_percent:g} 百分位 coherence 門檻: {bottom_threshold:g}")
        print(f"橘點（達到或低於底標）: {int(np.count_nonzero(low_coherence))}")
    print(f"藍點（其餘）: {int(np.count_nonzero(remaining))}")
    if selected_ranges:
        print(f"已框選並標示的區域數: {len(selected_ranges)}")
    if save_output and generate_scatter:
        print(f"散佈圖已儲存: {output_path}")
    elif not save_output:
        print("分析圖表與 CSV 未儲存。")
    return output_path


def plot_coherence_distribution(
    csv_path: str,
    output_path: Optional[str] = None,
    top_percent: float = 5.0,
    bottom_percent: float = 0.0,
    show: bool = False,
    save_output: bool = True,
    show_mean: bool = True,
    show_median: bool = True,
    show_top_threshold: bool = True,
    show_bottom_threshold: bool = True,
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
    if save_output:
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
    if show_mean:
        axis.axvline(
            mean_coherence,
            color="green",
            linestyle="-.",
            linewidth=1.5,
            label=f"Mean = {mean_coherence:.4g}",
        )
    if show_median:
        axis.axvline(
            median_coherence,
            color="purple",
            linestyle=":",
            linewidth=1.8,
            label=f"Median = {median_coherence:.4g}",
        )
    if show_top_threshold:
        axis.axvline(
            top_threshold,
            color="red",
            linestyle="--",
            linewidth=1.5,
            label=f"Top {top_percent:g}% threshold = {top_threshold:.4g}",
        )
    if show_bottom_threshold and bottom_threshold is not None:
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

    axis.set_xlim(left=0.0)
    axis.set_xlabel("Coherence")
    axis.set_ylabel("Number of patches")
    axis.set_title(f"Coherence Distribution (n={coherences.size})")
    axis.set_axisbelow(True)
    axis.grid(axis="y", alpha=0.25)
    axis.legend()
    fig.tight_layout()
    if save_output:
        fig.savefig(output_path, dpi=180)

    if show:
        plt.show()
    plt.close(fig)
    if save_output:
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
