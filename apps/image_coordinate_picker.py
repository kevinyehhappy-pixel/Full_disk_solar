"""Display image pixel coordinates under the mouse cursor."""

import argparse
import glob
import os
from typing import Optional, Tuple

import cv2
import numpy as np


_CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
<<<<<<<< HEAD:apps/image_coordinate_picker.py
_PROJECT_ROOT = os.path.dirname(_CURRENT_DIR)
========
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(_CURRENT_DIR)))
>>>>>>>> origin/main:src/stats/shared/image_coordinate_picker.py
_DEFAULT_IMAGE_PATTERN = os.path.join(
    _PROJECT_ROOT,
    "outputs",
    "process",
    "process.image",
    "*_background.png",
)
_WINDOW_TITLE = "Solar image coordinate picker"


def find_default_image() -> str:
    """Find the most recently exported unmarked solar background."""
    matches = glob.glob(_DEFAULT_IMAGE_PATTERN)
    if not matches:
        raise FileNotFoundError(
            "No unmarked solar background found. Run the main pipeline first "
            "to export *_background.png, or pass an image path."
        )
    return max(matches, key=os.path.getmtime)


def load_image(path: str) -> np.ndarray:
    """Load an image, including paths containing non-ASCII characters."""
    try:
        encoded = np.fromfile(path, dtype=np.uint8)
    except OSError as error:
        raise FileNotFoundError(f"Cannot read image file: {path}") from error

    image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Unsupported or invalid image file: {path}")
    return image


def cursor_to_image_pixel(
    cursor_x: int,
    cursor_y: int,
    displayed_size: Tuple[int, int],
    original_size: Tuple[int, int],
) -> Tuple[int, int]:
    """Map a displayed-image cursor position to original-image pixel indices."""
    display_width, display_height = displayed_size
    image_width, image_height = original_size
    if min(display_width, display_height, image_width, image_height) <= 0:
        raise ValueError("Image dimensions must be positive.")

    x = int(cursor_x * image_width / display_width)
    y = int(cursor_y * image_height / display_height)
    return min(max(x, 0), image_width - 1), min(max(y, 0), image_height - 1)


def main(image_path: Optional[str] = None) -> None:
    path = os.path.abspath(image_path or find_default_image())
    image = load_image(path)
    image_height, image_width = image.shape[:2]

    max_width, max_height = 1400, 900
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

    def on_mouse(event: int, x: int, y: int, _flags: int, _param: object) -> None:
        if event not in (cv2.EVENT_MOUSEMOVE, cv2.EVENT_LBUTTONDOWN):
            return
        center_x, center_y = cursor_to_image_pixel(
            x,
            y,
            (display_width, display_height),
            (image_width, image_height),
        )
        cv2.setWindowTitle(
            _WINDOW_TITLE,
            f"{os.path.basename(path)} | center_x={center_x}, center_y={center_y}",
        )
        if event == cv2.EVENT_LBUTTONDOWN:
            print(f"center_x={center_x}, center_y={center_y}")

    cv2.setMouseCallback(_WINDOW_TITLE, on_mouse)
    cv2.imshow(_WINDOW_TITLE, display_image)
    print(f"Image: {path}")
    print("Move the mouse over the image to see pixel coordinates in the title.")
    print("Left-click prints the coordinates here; press Q or Esc to close.")
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Show original-image center_x and center_y under the mouse."
    )
    parser.add_argument(
        "image",
        nargs="?",
        default=None,
        help="Image path; defaults to the latest unmarked solar background.",
    )
    args = parser.parse_args()
    main(args.image)
