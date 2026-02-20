"""
Utility functions for image processing and bounding box operations
"""
import cv2
import numpy as np
from typing import Tuple, List


def resize_image(image: np.ndarray, width: int, height: int) -> np.ndarray:
    """
    Resizes an image while maintaining aspect ratio
    
    Args:
        image: Input image (numpy array)
        width: Target width
        height: Target height
    
    Returns:
        Resized image
    """
    return cv2.resize(image, (width, height), interpolation=cv2.INTER_LINEAR)


def draw_bounding_box(
    image: np.ndarray,
    bbox: Tuple[int, int, int, int],
    label: str,
    confidence: float = None,
    color: Tuple[int, int, int] = (0, 255, 0),
    thickness: int = 2
) -> np.ndarray:
    """
    Draws a bounding box and label on an image
    
    Args:
        image: Image to draw on
        bbox: Bounding box coordinates (x, y, width, height)
        label: Label text
        confidence: Detection confidence (optional)
        color: Box color in BGR
        thickness: Line thickness
    
    Returns:
        Image with drawn bounding box
    """
    x, y, w, h = bbox
    x, y, w, h = int(x), int(y), int(w), int(h)
    
    # Draw rectangle
    cv2.rectangle(image, (x, y), (x + w, y + h), color, thickness)
    
    # Format label text
    if confidence is not None:
        text = f"{label} {confidence:.2f}"
    else:
        text = label
    
    # Draw background for text
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.6
    font_thickness = 2
    (text_width, text_height), baseline = cv2.getTextSize(
        text, font, font_scale, font_thickness
    )
    
    # Background for text
    cv2.rectangle(
        image,
        (x, y - text_height - baseline - 5),
        (x + text_width, y),
        color,
        -1  # Filled rectangle
    )
    
    # Text
    cv2.putText(
        image,
        text,
        (x, y - 5),
        font,
        font_scale,
        (0, 0, 0),  # Black text
        font_thickness
    )
    
    return image


def calculate_iou(box1: Tuple[int, int, int, int], 
                  box2: Tuple[int, int, int, int]) -> float:
    """
    Calculates Intersection over Union (IoU) between two bounding boxes
    
    IoU = intersection area / union area
    
    Args:
        box1: First box (x, y, width, height)
        box2: Second box (x, y, width, height)
    
    Returns:
        IoU value from 0.0 (no intersection) to 1.0 (complete overlap)
    """
    x1, y1, w1, h1 = box1
    x2, y2, w2, h2 = box2
    
    # Intersection coordinates
    x_left = max(x1, x2)
    y_top = max(y1, y2)
    x_right = min(x1 + w1, x2 + w2)
    y_bottom = min(y1 + h1, y2 + h2)
    
    # No intersection
    if x_right < x_left or y_bottom < y_top:
        return 0.0
    
    # Intersection area
    intersection_area = (x_right - x_left) * (y_bottom - y_top)
    
    # Area of each box
    box1_area = w1 * h1
    box2_area = w2 * h2
    
    # Union area
    union_area = box1_area + box2_area - intersection_area
    
    # IoU
    iou = intersection_area / union_area if union_area > 0 else 0.0
    
    return iou


def get_bbox_center(bbox: Tuple[int, int, int, int]) -> Tuple[int, int]:
    """
    Calculates the center of a bounding box
    
    Args:
        bbox: Bounding box coordinates (x, y, width, height)
    
    Returns:
        Center coordinates (cx, cy)
    """
    x, y, w, h = bbox
    cx = int(x + w / 2)
    cy = int(y + h / 2)
    return (cx, cy)


def calculate_distance(point1: Tuple[int, int], 
                       point2: Tuple[int, int]) -> float:
    """
    Calculates Euclidean distance between two points
    
    Args:
        point1: First point (x, y)
        point2: Second point (x, y)
    
    Returns:
        Distance between points
    """
    x1, y1 = point1
    x2, y2 = point2
    return np.sqrt((x2 - x1)**2 + (y2 - y1)**2)
