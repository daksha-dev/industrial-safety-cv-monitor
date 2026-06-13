"""
Utility functions for geometric calculations and image operations.
"""

import math
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np

# Default restricted zone polygon vertices (normalized 0-1 coordinates).
# Represents a danger zone in the bottom-right quadrant of the image.
DEFAULT_RESTRICTED_ZONE: List[Tuple[float, float]] = [
    (0.55, 0.55),
    (0.95, 0.50),
    (0.95, 0.95),
    (0.55, 0.95),
]


def scale_zone_to_image(
    zone: List[Tuple[float, float]],
    img_width: int,
    img_height: int,
) -> np.ndarray:
    """Convert normalized (0-1) zone coordinates to pixel coordinates."""
    scaled = [(int(x * img_width), int(y * img_height)) for x, y in zone]
    return np.array(scaled, dtype=np.int32)


def is_point_in_polygon(point: Tuple[float, float], polygon: np.ndarray) -> bool:
    """Check if a point lies inside a polygon using OpenCV pointPolygonTest."""
    pt = (int(point[0]), int(point[1]))
    return cv2.pointPolygonTest(polygon, pt, False) >= 0


def bbox_distance(
    bbox1: Tuple[float, float, float, float],
    bbox2: Tuple[float, float, float, float],
) -> float:
    """Calculate Euclidean distance between centers of two bounding boxes."""
    cx1 = (bbox1[0] + bbox1[2]) / 2
    cy1 = (bbox1[1] + bbox1[3]) / 2
    cx2 = (bbox2[0] + bbox2[2]) / 2
    cy2 = (bbox2[1] + bbox2[3]) / 2
    return math.hypot(cx2 - cx1, cy2 - cy1)


def ensure_dir(path: Path) -> Path:
    """Create directory if it doesn't exist and return the path."""
    path.mkdir(parents=True, exist_ok=True)
    return path
