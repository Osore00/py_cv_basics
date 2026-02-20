"""
Configuration for object detection and tracking system
"""

# YOLO Model
YOLO_MODEL = "yolov8n.pt"  # n=nano (fastest), s=small, m=medium, l=large, x=extra large
CONFIDENCE_THRESHOLD = 0.5  # Minimum confidence for detection (0.0-1.0)

# Image Processing
INPUT_SIZE = (640, 640)  # Input size for model (width, height)
TARGET_FPS = 30  # Target FPS for processing

# Object Classes (COCO dataset)
# 0: person, 2: car, 3: motorcycle, 5: bus, 7: truck
CLASSES_OF_INTEREST = [0, 2, 3, 5, 7]  # None = all classes, or list of class IDs
CLASS_NAMES = {
    0: 'person',
    1: 'bicycle',
    2: 'car',
    3: 'motorcycle',
    5: 'bus',
    7: 'truck',
    16: 'dog',
    17: 'cat',
}

# Tracking
IOU_THRESHOLD = 0.3  # Minimum IoU for object matching
MAX_DISAPPEARED = 30  # Maximum frames without detection before removing track

# Visualization
BOX_COLOR = (0, 255, 0)  # Box color (BGR: green)
BOX_THICKNESS = 2
FONT_SCALE = 0.6
FONT_THICKNESS = 2
DISPLAY_CONFIDENCE = True  # Show confidence in label

# Translation to Ukrainian (optional)
TRANSLATIONS = {
    'person': 'людина',
    'bicycle': 'велосипед',
    'car': 'автомобіль',
    'motorcycle': 'мотоцикл',
    'bus': 'автобус',
    'truck': 'вантажівка',
    'dog': 'собака',
    'cat': 'кіт',
}

USE_UKRAINIAN = False  # Set to True for Ukrainian labels
