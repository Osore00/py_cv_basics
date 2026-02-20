"""
Object detection module using YOLO
"""
from ultralytics import YOLO
import numpy as np
from typing import List, Dict, Optional
import config


class ObjectDetector:
    """
    Class for detecting objects in images using YOLO
    """
    
    def __init__(
        self,
        model_path: str = config.YOLO_MODEL,
        conf_threshold: float = config.CONFIDENCE_THRESHOLD,
        classes_of_interest: Optional[List[int]] = config.CLASSES_OF_INTEREST
    ):
        """
        Initialize detector
        
        Args:
            model_path: Path to YOLO model (e.g. 'yolov8n.pt')
            conf_threshold: Minimum confidence for detection (0.0-1.0)
            classes_of_interest: List of class IDs to detect (None = all classes)
        """
        print(f"Loading YOLO model: {model_path}")
        self.model = YOLO(model_path)
        self.conf_threshold = conf_threshold
        self.classes_of_interest = classes_of_interest
        print("Model loaded successfully!")
    
    def detect(self, frame: np.ndarray) -> List[Dict]:
        """
        Performs object detection on a frame
        
        Args:
            frame: Input image (numpy array)
        
        Returns:
            List of detections, each containing:
            {
                'bbox': (x, y, width, height),
                'class_id': int,
                'class_name': str,
                'confidence': float
            }
        """
        # Run YOLO on frame
        results = self.model(
            frame,
            conf=self.conf_threshold,
            classes=self.classes_of_interest,
            verbose=False  # Disable console output
        )
        
        detections = []
        
        # Process results
        for result in results:
            boxes = result.boxes
            
            for box in boxes:
                # Get coordinates (x1, y1, x2, y2)
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                
                # Convert to (x, y, width, height)
                x = int(x1)
                y = int(y1)
                width = int(x2 - x1)
                height = int(y2 - y1)
                
                # Get class and confidence
                class_id = int(box.cls[0])
                confidence = float(box.conf[0])
                class_name = self.model.names[class_id]
                
                # Add detection
                detection = {
                    'bbox': (x, y, width, height),
                    'class_id': class_id,
                    'class_name': class_name,
                    'confidence': confidence
                }
                detections.append(detection)
        
        return detections
    
    def get_class_name(self, class_id: int, translate: bool = config.USE_UKRAINIAN) -> str:
        """
        Gets class name by its ID
        
        Args:
            class_id: Class ID
            translate: Whether to use translation
        
        Returns:
            Class name (possibly translated)
        """
        class_name = self.model.names[class_id]
        
        if translate and class_name in config.TRANSLATIONS:
            return config.TRANSLATIONS[class_name]
        
        return class_name
