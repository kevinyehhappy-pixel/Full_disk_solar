"""Select image regions by toggling fixed-size grid cells."""

import argparse
import hashlib
import json
import math
import os
from typing import Callable, Dict, List, Optional, Set, Tuple

import cv2
import numpy as np

from image_coordinate_picker import (
    cursor_to_image_pixel,
    find_default_image,
    load_image,
)


_WINDOW_TITLE = "Solar image range picker"
GRID_CELL_SIZE = 32
_GRID_CELL_SIZE = GRID_CELL_SIZE
_GRID_LINE_ALPHA = 0.18
REGION_CATEGORIES = ("filament", "sunspot", "active-region")

ImageRange = Tuple[int, int, int, int]
RegionClassificationCallback = Callable[
    [int, int, List[ImageRange]],
    bool,
]


class RegionClassificationCancelled(Exception):
    """Raised when the user cancels region classification."""


class ImageRangeSelectionCancelled(Exception):
    """Raised when the user cancels image range selection."""


def _is_fits_path(image_path: str) -> bool:
    return image_path.lower().endswith(
        (".fits", ".fit", ".fts", ".fits.fz", ".fits.gz", ".fit.gz", ".fts.gz")
    )


def _selection_orientation(image_path: str) -> str:
    return "solar_north_up" if _is_fits_path(image_path) else "native"


def _range_to_cells(
    ranges: List[Tuple[int, int, int, int]],
    cell_size: int,
) -> Set[Tuple[int, int]]:
    cells: Set[Tuple[int, int]] = set()
    for x1, y1, x2, y2 in ranges:
        for row in range(y1 // cell_size, y2 // cell_size + 1):
            for column in range(x1 // cell_size, x2 // cell_size + 1):
                cells.add((column, row))
    return cells


def _grid_cells_between(
    start: Tuple[int, int],
    end: Tuple[int, int],
) -> Set[Tuple[int, int]]:
    start_column, start_row = start
    end_column, end_row = end
    return {
        (column, row)
        for column in range(min(start_column, end_column), max(start_column, end_column) + 1)
        for row in range(min(start_row, end_row), max(start_row, end_row) + 1)
    }


def _cell_to_range(
    cell: Tuple[int, int],
    cell_size: int,
    image_width: int,
    image_height: int,
) -> Tuple[int, int, int, int]:
    column, row = cell
    x1, y1 = column * cell_size, row * cell_size
    return (
        x1,
        y1,
        min(x1 + cell_size - 1, image_width - 1),
        min(y1 + cell_size - 1, image_height - 1),
    )


def _normalize_display_image(display_image: np.ndarray) -> np.ndarray:
    if display_image.dtype != np.uint8:
        raise ValueError("選取器顯示影像必須是 uint8 格式。")
    if display_image.ndim == 2:
        return cv2.cvtColor(display_image, cv2.COLOR_GRAY2BGR)
    if display_image.ndim == 3 and display_image.shape[2] == 1:
        return cv2.cvtColor(display_image[:, :, 0], cv2.COLOR_GRAY2BGR)
    if display_image.ndim == 3 and display_image.shape[2] == 3:
        return display_image
    raise ValueError("選取器顯示影像必須是灰階或三通道 BGR 影像。")


def _estimate_solar_disk_geometry(
    image: np.ndarray,
) -> Tuple[float, float, float]:
    """Estimate disk geometry with class2's morphology-based fallback."""
    if image.ndim == 2:
        gray_image = image
    elif image.ndim == 3 and image.shape[2] == 3:
        gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        raise ValueError("日面幾何估算需要灰階或三通道 BGR 影像。")

    image_height, image_width = gray_image.shape
    fit_image = gray_image.copy()
    fit_image[int(image_height * 0.85) :, int(image_width * 0.8) :] = 0
    _, threshold = cv2.threshold(fit_image, 30, 255, cv2.THRESH_BINARY)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    threshold = cv2.morphologyEx(threshold, cv2.MORPH_OPEN, kernel)
    threshold = cv2.morphologyEx(threshold, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(
        threshold,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_NONE,
    )
    if not contours:
        raise ValueError("無法估計日面中心與半徑，不能限制選取範圍至 0.92R。")

    moments = cv2.moments(max(contours, key=cv2.contourArea))
    if moments["m00"] <= 0:
        raise ValueError("日面輪廓面積無效，不能限制選取範圍至 0.92R。")
    center_x = float(moments["m10"] / moments["m00"])
    center_y = float(moments["m01"] / moments["m00"])
    radius = float(math.sqrt(moments["m00"] / math.pi))
    if not (
        0 <= center_x < image_width
        and 0 <= center_y < image_height
        and 0.25 * min(image.shape[:2]) < radius < 0.55 * min(image.shape[:2])
    ):
        raise ValueError(
            "估算的日面中心或半徑不合理，不能限制選取範圍至 0.92R。"
        )
    return center_x, center_y, radius


def _allowed_cells_for_selection(
    image: np.ndarray,
    max_radius_ratio: Optional[float],
    inset_pixels: float,
    disk_geometry_override: Optional[Tuple[float, float, float]] = None,
) -> Tuple[
    Optional[Set[Tuple[int, int]]],
    Optional[Tuple[float, float, float]],
    Optional[float],
]:
    if not np.isfinite(inset_pixels) or inset_pixels < 0:
        raise ValueError("inset_pixels 必須是大於或等於 0 的有限數值。")
    if max_radius_ratio is None:
        return None, None, None
    if (
        not np.isfinite(max_radius_ratio)
        or not 0.0 < max_radius_ratio <= 1.0
    ):
        raise ValueError("max_radius_ratio 必須大於 0 且不超過 1。")

    image_height, image_width = image.shape[:2]
    if disk_geometry_override is None:
        disk_geometry = _estimate_solar_disk_geometry(image)
    else:
        center_x, center_y, radius = disk_geometry_override
        image_height, image_width = image.shape[:2]
        min_dimension = min(image_height, image_width)
        if not (
            np.isfinite(center_x)
            and np.isfinite(center_y)
            and np.isfinite(radius)
            and 0.0 <= center_x < image_width
            and 0.0 <= center_y < image_height
            and 0.25 * min_dimension < radius < 0.55 * min_dimension
        ):
            raise ValueError("提供的日面中心或半徑不合理。")
        disk_geometry = (float(center_x), float(center_y), float(radius))
    center_x, center_y, radius = disk_geometry
    selection_radius = max_radius_ratio * radius - inset_pixels
    if selection_radius <= 0:
        raise ValueError("0.92R 內縮後沒有可選取範圍。")

    allowed_cells = set()
    for row in range(
        (image_height + _GRID_CELL_SIZE - 1) // _GRID_CELL_SIZE
    ):
        for column in range(
            (image_width + _GRID_CELL_SIZE - 1) // _GRID_CELL_SIZE
        ):
            x1, y1, x2, y2 = _cell_to_range(
                (column, row),
                _GRID_CELL_SIZE,
                image_width,
                image_height,
            )
            cell_center_x = (x1 + x2 + 1) / 2.0
            cell_center_y = (y1 + y2 + 1) / 2.0
            if (
                math.hypot(
                    cell_center_x - center_x,
                    cell_center_y - center_y,
                )
                <= selection_radius
            ):
                allowed_cells.add((column, row))
    if not allowed_cells:
        raise ValueError("0.92R 內縮後沒有可選取的方格。")
    return allowed_cells, disk_geometry, selection_radius


def get_selectable_image_ranges(
    display_image: np.ndarray,
    max_radius_ratio: float,
    inset_pixels: float = 0.0,
    disk_geometry: Optional[Tuple[float, float, float]] = None,
) -> List[ImageRange]:
    """Return all grid cells the picker would allow for this image."""
    image = _normalize_display_image(display_image)
    image_height, image_width = image.shape[:2]
    allowed_cells, _, _ = _allowed_cells_for_selection(
        image,
        max_radius_ratio,
        inset_pixels,
        disk_geometry,
    )
    if allowed_cells is None:
        raise ValueError("max_radius_ratio is required to determine selectable cells.")
    return sorted(
        (
            _cell_to_range(
                cell,
                _GRID_CELL_SIZE,
                image_width,
                image_height,
            )
            for cell in allowed_cells
        ),
        key=lambda region: (region[1], region[0]),
    )


def group_image_ranges(
    ranges: List[Tuple[int, int, int, int]],
) -> List[List[Tuple[int, int, int, int]]]:
    """Group selected grid cells into separate 4-connected image regions."""
    ranges_by_cell = {
        (x1 // _GRID_CELL_SIZE, y1 // _GRID_CELL_SIZE): (x1, y1, x2, y2)
        for x1, y1, x2, y2 in ranges
    }
    remaining = set(ranges_by_cell)
    components: List[List[Tuple[int, int, int, int]]] = []
    while remaining:
        seed = min(remaining, key=lambda cell: (cell[1], cell[0]))
        remaining.remove(seed)
        stack = [seed]
        component_cells = []
        while stack:
            column, row = stack.pop()
            component_cells.append((column, row))
            for neighbor in (
                (column - 1, row),
                (column + 1, row),
                (column, row - 1),
                (column, row + 1),
            ):
                if neighbor in remaining:
                    remaining.remove(neighbor)
                    stack.append(neighbor)
        components.append(
            [ranges_by_cell[cell] for cell in component_cells]
        )
    return components


def _validate_region_classifications(
    raw_classifications: object,
    image_width: int,
    image_height: int,
) -> Dict[Tuple[int, int], str]:
    if not isinstance(raw_classifications, list):
        raise ValueError("框選紀錄的 region_classifications 格式無效。")

    classifications: Dict[Tuple[int, int], str] = {}
    for item in raw_classifications:
        if not isinstance(item, dict):
            raise ValueError("框選紀錄含有無效的區域分類。")
        anchor = item.get("anchor")
        category = item.get("category")
        if (
            not isinstance(anchor, list)
            or len(anchor) != 2
            or any(type(value) is not int for value in anchor)
            or not isinstance(category, str)
            or category not in REGION_CATEGORIES
        ):
            raise ValueError("框選紀錄含有無效的區域分類。")
        normalized_anchor = (anchor[0], anchor[1])
        if not (
            0 <= normalized_anchor[0] < image_width
            and 0 <= normalized_anchor[1] < image_height
        ):
            raise ValueError("框選紀錄含有超出底圖範圍的區域分類。")
        if normalized_anchor in classifications:
            raise ValueError("框選紀錄含有重複的區域分類。")
        classifications[normalized_anchor] = category
    return classifications


def image_ranges_json_path(
    image_path: str,
    output_directory: Optional[str] = None,
) -> str:
    """Return the sidecar JSON path used to store an image's selected regions."""
    absolute_path = os.path.abspath(image_path)
    image_stem, _ = os.path.splitext(absolute_path)
    filename = f"{os.path.basename(image_stem)}_ranges.json"
    destination = os.path.abspath(output_directory or os.path.dirname(image_stem))
    return os.path.join(destination, filename)


def _image_identity(image_path: str) -> Tuple[str, str, int, int]:
    path = os.path.normcase(os.path.realpath(os.path.abspath(image_path)))
    if _is_fits_path(path):
        from astropy.io import fits

        with fits.open(path) as hdus:
            image_hdu = next(
                (
                    hdu
                    for hdu in hdus
                    if hdu.data is not None and getattr(hdu.data, "ndim", 0) == 2
                ),
                None,
            )
            if image_hdu is None:
                raise ValueError(f"FITS 檔案沒有二維影像資料：{path}")
            image_height, image_width = image_hdu.data.shape
    else:
        image = load_image(path)
        image_height, image_width = image.shape[:2]

    digest = hashlib.sha256()
    with open(path, "rb") as image_file:
        for chunk in iter(lambda: image_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return path, digest.hexdigest(), image_width, image_height


def _validate_ranges(
    ranges: List[Tuple[int, int, int, int]],
    image_width: int,
    image_height: int,
) -> None:
    for x1, y1, x2, y2 in ranges:
        if not (
            0 <= x1 <= x2 < image_width
            and 0 <= y1 <= y2 < image_height
        ):
            raise ValueError("框選座標超出底圖範圍或格式無效。")


def save_image_ranges(
    image_path: str,
    ranges: List[Tuple[int, int, int, int]],
    region_classifications: Optional[
        Dict[Tuple[int, int], str]
    ] = None,
    output_directory: Optional[str] = None,
) -> str:
    """Save selected image-coordinate ranges to a validated JSON sidecar."""
    path, image_hash, image_width, image_height = _image_identity(image_path)
    _validate_ranges(ranges, image_width, image_height)
    selected_cell_origins = {
        (column * _GRID_CELL_SIZE, row * _GRID_CELL_SIZE)
        for column, row in _range_to_cells(ranges, _GRID_CELL_SIZE)
    }
    classifications = region_classifications or {}
    normalized_classifications = []
    for anchor, category in classifications.items():
        if (
            not isinstance(anchor, tuple)
            or len(anchor) != 2
            or any(type(value) is not int for value in anchor)
            or not isinstance(category, str)
            or category not in REGION_CATEGORIES
        ):
            raise ValueError("區域分類資料無效。")
        if not (
            0 <= anchor[0] < image_width
            and 0 <= anchor[1] < image_height
        ):
            raise ValueError("區域分類座標超出底圖範圍。")
        if anchor not in selected_cell_origins:
            raise ValueError("區域分類必須對應到已選取的方格。")
        normalized_classifications.append(
            {"anchor": list(anchor), "category": category}
        )

    json_path = image_ranges_json_path(path, output_directory)
    os.makedirs(os.path.dirname(json_path), exist_ok=True)
    data = {
        "version": 1,
        "image": {
            "path": path,
            "sha256": image_hash,
            "width": image_width,
            "height": image_height,
            "coordinate_orientation": _selection_orientation(path),
        },
        "selection_mode": "grid",
        "grid_cell_size": _GRID_CELL_SIZE,
        "ranges": [list(region) for region in ranges],
        "region_classifications": normalized_classifications,
    }
    with open(json_path, "w", encoding="utf-8") as json_file:
        json.dump(data, json_file, ensure_ascii=False, indent=2)
        json_file.write("\n")
    return json_path


def load_image_range_data(
    image_path: str,
    output_directory: Optional[str] = None,
) -> Optional[
    Tuple[
        List[Tuple[int, int, int, int]],
        Dict[Tuple[int, int], str],
    ]
]:
    """Load saved ranges and labels only when the image identity still matches."""
    json_path = image_ranges_json_path(image_path, output_directory)
    if not os.path.isfile(json_path):
        return None

    try:
        with open(json_path, encoding="utf-8") as json_file:
            data = json.load(json_file)
    except json.JSONDecodeError as error:
        raise ValueError(f"框選紀錄 JSON 格式無效：{json_path}") from error

    if not isinstance(data, dict) or data.get("version") != 1:
        raise ValueError(f"框選紀錄格式或版本不支援：{json_path}")

    saved_image = data.get("image")
    if not isinstance(saved_image, dict):
        raise ValueError(f"框選紀錄缺少底圖資訊：{json_path}")

    path, image_hash, image_width, image_height = _image_identity(image_path)
    if (
        saved_image.get("path") != path
        or saved_image.get("sha256") != image_hash
        or saved_image.get("width") != image_width
        or saved_image.get("height") != image_height
    ):
        raise ValueError(
            "找到既有框選紀錄，但底圖路徑或內容已不同；請重新框選。"
        )
    saved_orientation = saved_image.get("coordinate_orientation")
    expected_orientation = _selection_orientation(path)
    if saved_orientation != expected_orientation and (
        saved_orientation is not None or expected_orientation != "native"
    ):
        raise ValueError(
            "找到既有框選紀錄，但影像座標方向與目前顯示方向不同；請重新選取。"
        )

    raw_ranges = data.get("ranges")
    if not isinstance(raw_ranges, list):
        raise ValueError(f"框選紀錄缺少有效的 ranges 清單：{json_path}")

    ranges: List[Tuple[int, int, int, int]] = []
    for region in raw_ranges:
        if (
            not isinstance(region, list)
            or len(region) != 4
            or any(type(value) is not int for value in region)
        ):
            raise ValueError(f"框選紀錄含有無效座標：{json_path}")
        ranges.append((region[0], region[1], region[2], region[3]))
    _validate_ranges(ranges, image_width, image_height)
    cells = _range_to_cells(ranges, _GRID_CELL_SIZE)
    normalized_ranges = sorted(
        (
            _cell_to_range(cell, _GRID_CELL_SIZE, image_width, image_height)
            for cell in cells
        ),
        key=lambda region: (region[1], region[0]),
    )
    classifications = _validate_region_classifications(
        data.get("region_classifications", []),
        image_width,
        image_height,
    )
    selected_cell_origins = {(region[0], region[1]) for region in normalized_ranges}
    if not set(classifications).issubset(selected_cell_origins):
        raise ValueError("框選紀錄的區域分類與已選取方格不符。")
    return normalized_ranges, classifications


def load_image_ranges(
    image_path: str,
    output_directory: Optional[str] = None,
) -> Optional[List[Tuple[int, int, int, int]]]:
    """Load saved ranges only when their image path and content still match."""
    saved_data = load_image_range_data(image_path, output_directory)
    return saved_data[0] if saved_data is not None else None


def pick_image_ranges(
    image_path: Optional[str] = None,
    initial_ranges: Optional[List[ImageRange]] = None,
    on_region_classification: Optional[RegionClassificationCallback] = None,
    max_radius_ratio: Optional[float] = None,
    inset_pixels: float = 0.0,
    disk_geometry: Optional[Tuple[float, float, float]] = None,
) -> List[ImageRange]:
    """Toggle grid cells and return their inclusive image-coordinate bounds."""
    path = os.path.abspath(image_path or find_default_image())
    image = load_image(path)
    return pick_array_ranges(
        image,
        path,
        initial_ranges,
        on_region_classification=on_region_classification,
        max_radius_ratio=max_radius_ratio,
        inset_pixels=inset_pixels,
        disk_geometry=disk_geometry,
    )


def pick_array_ranges(
    display_image: np.ndarray,
    display_name: str = "Image",
    initial_ranges: Optional[List[ImageRange]] = None,
    on_region_classification: Optional[RegionClassificationCallback] = None,
    max_radius_ratio: Optional[float] = None,
    inset_pixels: float = 0.0,
    disk_geometry: Optional[Tuple[float, float, float]] = None,
) -> List[ImageRange]:
    """Toggle grid cells on a display-ready BGR image array."""
    path = display_name
    image = _normalize_display_image(display_image)
    image_height, image_width = image.shape[:2]
    allowed_cells, disk_geometry, selection_radius = (
        _allowed_cells_for_selection(
            image,
            max_radius_ratio,
            inset_pixels,
            disk_geometry,
        )
    )

    max_width, max_height = 1200, 680
    scale = min(1.0, max_width / image_width, max_height / image_height)
    display_width = max(1, int(round(image_width * scale)))
    display_height = max(1, int(round(image_height * scale)))
    if (display_width, display_height) == (image_width, image_height):
        display_image = image
    else:
        display_image = cv2.resize(
            image, (display_width, display_height), interpolation=cv2.INTER_AREA
        )

    cv2.namedWindow(_WINDOW_TITLE, cv2.WINDOW_AUTOSIZE)
    cv2.setWindowTitle(_WINDOW_TITLE, f"{_WINDOW_TITLE} - {os.path.basename(path)}")

    initial_ranges = list(initial_ranges or [])
    _validate_ranges(initial_ranges, image_width, image_height)
    selected_cells = _range_to_cells(initial_ranges, _GRID_CELL_SIZE)
    if allowed_cells is not None:
        excluded_count = len(selected_cells.difference(allowed_cells))
        selected_cells.intersection_update(allowed_cells)
        if excluded_count:
            print(
                f"已忽略 {excluded_count} 個 0.92R 範圍外的既有選取方格。"
            )
    drag_start_cell: Optional[Tuple[int, int]] = None
    drag_end_cell: Optional[Tuple[int, int]] = None

    def cell_display_bounds(
        cell: Tuple[int, int],
    ) -> Tuple[Tuple[int, int], Tuple[int, int]]:
        x1, y1, x2, y2 = _cell_to_range(
            cell, _GRID_CELL_SIZE, image_width, image_height
        )
        display_x1 = x1 * display_width // image_width
        display_y1 = y1 * display_height // image_height
        display_x2 = min(
            display_width - 1,
            ((x2 + 1) * display_width + image_width - 1) // image_width - 1,
        )
        display_y2 = min(
            display_height - 1,
            ((y2 + 1) * display_height + image_height - 1) // image_height - 1,
        )
        return (display_x1, display_y1), (display_x2, display_y2)

    selection_background = display_image.copy()
    if allowed_cells is not None:
        restricted_overlay = selection_background.copy()
        for row in range((image_height + _GRID_CELL_SIZE - 1) // _GRID_CELL_SIZE):
            for column in range(
                (image_width + _GRID_CELL_SIZE - 1) // _GRID_CELL_SIZE
            ):
                if (column, row) in allowed_cells:
                    continue
                start, end = cell_display_bounds((column, row))
                cv2.rectangle(
                    restricted_overlay,
                    start,
                    end,
                    (0, 0, 0),
                    -1,
                )
        selection_background = cv2.addWeighted(
            restricted_overlay,
            0.45,
            selection_background,
            0.55,
            0,
        )

    def render_selection(
        preview_cells: Optional[Set[Tuple[int, int]]] = None,
        active_cells: Optional[Set[Tuple[int, int]]] = None,
    ) -> np.ndarray:
        overlay = selection_background.copy()
        for cell in selected_cells:
            start, end = cell_display_bounds(cell)
            cv2.rectangle(overlay, start, end, (0, 255, 0), -1)
        if preview_cells is not None:
            for cell in preview_cells.difference(selected_cells):
                start, end = cell_display_bounds(cell)
                cv2.rectangle(overlay, start, end, (0, 255, 255), -1)
        preview = cv2.addWeighted(overlay, 0.24, selection_background, 0.76, 0)

        grid_overlay = preview.copy()
        for x in range(0, image_width, _GRID_CELL_SIZE):
            display_x = x * display_width // image_width
            cv2.line(
                grid_overlay,
                (display_x, 0),
                (display_x, display_height - 1),
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
        for y in range(0, image_height, _GRID_CELL_SIZE):
            display_y = y * display_height // image_height
            cv2.line(
                grid_overlay,
                (0, display_y),
                (display_width - 1, display_y),
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
        preview = cv2.addWeighted(
            grid_overlay,
            _GRID_LINE_ALPHA,
            preview,
            1.0 - _GRID_LINE_ALPHA,
            0,
        )
        if disk_geometry is not None and selection_radius is not None:
            center_x, center_y, _ = disk_geometry
            circle_center = (
                int(round(center_x * display_width / image_width)),
                int(round(center_y * display_height / image_height)),
            )
            circle_radius = int(
                round(
                    selection_radius * display_width / image_width
                )
            )
            cv2.circle(
                preview,
                circle_center,
                circle_radius,
                (0, 255, 255),
                2,
                cv2.LINE_AA,
            )
        for cell in selected_cells:
            start, end = cell_display_bounds(cell)
            cv2.rectangle(preview, start, end, (0, 255, 0), 2)
        if active_cells is not None:
            active_overlay = preview.copy()
            for cell in active_cells:
                start, end = cell_display_bounds(cell)
                cv2.rectangle(active_overlay, start, end, (0, 0, 255), -1)
            preview = cv2.addWeighted(active_overlay, 0.42, preview, 0.58, 0)
            for cell in active_cells:
                start, end = cell_display_bounds(cell)
                cv2.rectangle(preview, start, end, (0, 0, 255), 3)
        if preview_cells is not None:
            for cell in preview_cells.difference(selected_cells):
                start, end = cell_display_bounds(cell)
                cv2.rectangle(preview, start, end, (0, 255, 255), 1)
        return preview

    def position_to_cell(x: int, y: int) -> Tuple[int, int]:
        display_x = min(max(x, 0), display_width - 1)
        display_y = min(max(y, 0), display_height - 1)
        image_x, image_y = cursor_to_image_pixel(
            display_x,
            display_y,
            (display_width, display_height),
            (image_width, image_height),
        )
        return image_x // _GRID_CELL_SIZE, image_y // _GRID_CELL_SIZE

    def is_allowed_cell(cell: Tuple[int, int]) -> bool:
        return allowed_cells is None or cell in allowed_cells

    radius_note = ""
    if max_radius_ratio is not None:
        radius_note = f" | selection limit={max_radius_ratio:g}R"
        if inset_pixels:
            radius_note += f"-{inset_pixels:g}px"

    def show_preview(preview_cells: Optional[Set[Tuple[int, int]]] = None) -> None:
        cv2.imshow(_WINDOW_TITLE, render_selection(preview_cells))
        cv2.setWindowTitle(
            _WINDOW_TITLE,
            f"{os.path.basename(path)} | click toggles; drag adds cells "
            f"({_GRID_CELL_SIZE}px) "
            f"| Q=done, Esc=cancel | selected cells={len(selected_cells)}"
            f"{radius_note}",
        )

    def on_mouse(event: int, x: int, y: int, flags: int, _param: object) -> None:
        nonlocal drag_start_cell, drag_end_cell
        del _param

        cell = position_to_cell(x, y)
        if event == cv2.EVENT_LBUTTONDOWN:
            if not is_allowed_cell(cell):
                drag_start_cell = None
                drag_end_cell = None
                show_preview()
                return
            drag_start_cell = cell
            drag_end_cell = cell
            show_preview({cell})
            return

        if event == cv2.EVENT_MOUSEMOVE:
            if drag_start_cell is None or not flags & cv2.EVENT_FLAG_LBUTTON:
                return
            drag_end_cell = cell
            show_preview(_grid_cells_between(drag_start_cell, drag_end_cell))
            return

        if event != cv2.EVENT_LBUTTONUP or drag_start_cell is None:
            return

        drag_end_cell = cell
        if drag_end_cell == drag_start_cell:
            if cell in selected_cells:
                selected_cells.remove(cell)
                action = "deselected"
            else:
                selected_cells.add(cell)
                action = "selected"
            print(f"{action} cell: row={cell[1]}, column={cell[0]}")
        else:
            cells_to_add = _grid_cells_between(drag_start_cell, drag_end_cell)
            if allowed_cells is not None:
                cells_to_add.intersection_update(allowed_cells)
            selected_cells.update(cells_to_add)
            print(f"Added {len(cells_to_add)} cells by dragging.")

        drag_start_cell = None
        drag_end_cell = None
        print(f"selected cells={len(selected_cells)}")
        show_preview()

    cv2.setMouseCallback(_WINDOW_TITLE, on_mouse)
    cv2.imshow(_WINDOW_TITLE, render_selection())
    cv2.setWindowTitle(
        _WINDOW_TITLE,
        f"{os.path.basename(path)} | click toggles; drag adds cells "
        f"({_GRID_CELL_SIZE}px) "
        f"| Q=done, Esc=cancel | selected cells={len(selected_cells)}"
        f"{radius_note}",
    )
    print(f"Image: {path}")
    print(
        f"Click {_GRID_CELL_SIZE}px cells to toggle; "
        "drag to add a rectangular group of cells."
    )
    if (
        disk_geometry is not None
        and max_radius_ratio is not None
        and selection_radius is not None
    ):
        print(
            f"Selection is limited to cell centers within "
            f"{max_radius_ratio:g}R - {inset_pixels:g}px; "
            f"center=({disk_geometry[0]:.2f}, {disk_geometry[1]:.2f}), "
            f"radius={disk_geometry[2]:.2f}px."
        )
    print(
        "Click a selected cell again to deselect it; press Q when done or Esc to cancel. "
        "The image window stays open while each connected region is classified."
    )
    try:
        while True:
            key = cv2.waitKey(0)
            if key < 0:
                continue
            key &= 0xFF
            if key == 27:
                raise ImageRangeSelectionCancelled()
            if key in (ord("q"), ord("Q")):
                break

        selected_ranges = sorted(
            (
                _cell_to_range(cell, _GRID_CELL_SIZE, image_width, image_height)
                for cell in selected_cells
            ),
            key=lambda region: (region[1], region[0]),
        )
        if on_region_classification is not None and selected_ranges:
            components = group_image_ranges(selected_ranges)
            for index, component in enumerate(components, start=1):
                active_cells = {
                    (x1 // _GRID_CELL_SIZE, y1 // _GRID_CELL_SIZE)
                    for x1, y1, _, _ in component
                }
                cv2.imshow(_WINDOW_TITLE, render_selection(active_cells=active_cells))
                cv2.setWindowTitle(
                    _WINDOW_TITLE,
                    f"{os.path.basename(path)} | classifying region "
                    f"{index}/{len(components)} - highlighted in red",
                )
                cv2.waitKey(1)
                if not on_region_classification(index, len(components), component):
                    raise RegionClassificationCancelled()
    finally:
        cv2.destroyAllWindows()
    return selected_ranges


def main(image_path: Optional[str] = None) -> None:
    try:
        pick_image_ranges(image_path)
    except ImageRangeSelectionCancelled:
        print("Image range selection cancelled.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Select image regions by clicking grid cells."
    )
    parser.add_argument(
        "image",
        nargs="?",
        default=None,
        help="Image path; defaults to the latest unmarked solar background.",
    )
    args = parser.parse_args()
    main(args.image)
