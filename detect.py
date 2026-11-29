"""Coin/banknote segmentation, shape classification and overlap detection."""

from typing import Any

import cv2
import numpy as np

from image_processing.filters import apply_low_pass_filter, to_grayscale

Detection = dict[str, Any]


def detect_objects(image: np.ndarray) -> list[Detection]:
    """Detect candidate objects and estimate their DZD values.

    The current academic prototype uses contour geometry and fixed pixel
    thresholds. It is therefore sensitive to image scale, lighting and setup.
    """
    gray = to_grayscale(image)
    blurred = apply_low_pass_filter(gray)

    _, binary = cv2.threshold(
        blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    binary = cv2.bitwise_not(binary)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    cleaned = cv2.morphologyEx(
        binary, cv2.MORPH_OPEN, kernel, iterations=2
    )

    contours, _ = cv2.findContours(
        cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    detections: list[Detection] = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if area <= 1000:
            continue

        x, y, width, height = cv2.boundingRect(contour)
        aspect_ratio = float(width) / height
        perimeter = cv2.arcLength(contour, True)
        circularity = 4 * np.pi * area / (perimeter**2 + 1e-5)

        # Geometric rule inherited from the original project.
        kind = (
            "coin"
            if 0.85 <= aspect_ratio <= 1.15 and circularity > 0.7
            else "banknote"
        )
        value = estimate_value(kind, area, width)

        detections.append(
            {
                "bbox": (x, y, width, height),
                "type": kind,
                "value": value,
                "contour": contour,
                "center": (x + width // 2, y + height // 2),
            }
        )

    return detections


def estimate_value(kind: str, area: float, width: int) -> int:
    """Estimate a denomination using the prototype's fixed pixel thresholds."""
    if kind == "coin":
        if area < 3000:
            return 10
        if area < 6000:
            return 20
        return 50

    if width < 200:
        return 100
    if width < 300:
        return 200
    return 500


def detect_overlaps(detections: list[Detection]) -> list[list[Detection]]:
    """Find connected groups of detections whose bounding boxes overlap."""
    groups: list[list[Detection]] = []
    visited: set[int] = set()

    for start in range(len(detections)):
        if start in visited:
            continue

        stack = [start]
        visited.add(start)
        group_indices: list[int] = []

        while stack:
            current = stack.pop()
            group_indices.append(current)
            current_rect = _as_rectangle(detections[current]["bbox"])

            for candidate in range(len(detections)):
                if candidate in visited:
                    continue
                candidate_rect = _as_rectangle(detections[candidate]["bbox"])
                if rectangles_overlap(current_rect, candidate_rect):
                    visited.add(candidate)
                    stack.append(candidate)

        if len(group_indices) > 1:
            groups.append([detections[index] for index in group_indices])

    return groups


def _as_rectangle(bbox: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    x, y, width, height = bbox
    return x, y, x + width, y + height


def rectangles_overlap(
    rect1: tuple[int, int, int, int], rect2: tuple[int, int, int, int]
) -> bool:
    """Return whether two axis-aligned rectangles have a positive overlap."""
    x1_min, y1_min, x1_max, y1_max = rect1
    x2_min, y2_min, x2_max, y2_max = rect2
    return not (
        x1_max <= x2_min
        or x1_min >= x2_max
        or y1_max <= y2_min
        or y1_min >= y2_max
    )
