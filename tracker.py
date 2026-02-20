"""
Object tracking module for maintaining object identity across frames
"""
from typing import List, Dict
import config
from utils import calculate_iou


class TrackedObject:
    """
    Class representing a tracked object
    """
    
    def __init__(self, object_id: int, detection: Dict):
        """
        Initialize tracked object
        
        Args:
            object_id: Unique object ID
            detection: Detection containing object information
        """
        self.id = object_id
        self.bbox = detection['bbox']
        self.class_id = detection['class_id']
        self.class_name = detection['class_name']
        self.confidence = detection['confidence']
        self.disappeared = 0  # Counter for frames without detection
    
    def update(self, detection: Dict):
        """
        Updates object information with new detection
        
        Args:
            detection: New detection
        """
        self.bbox = detection['bbox']
        self.confidence = detection['confidence']
        self.disappeared = 0
    
    def mark_disappeared(self):
        """
        Marks that the object was not found in the current frame
        """
        self.disappeared += 1
    
    def to_dict(self) -> Dict:
        """
        Converts object to dictionary
        
        Returns:
            Dictionary with object information
        """
        return {
            'id': self.id,
            'bbox': self.bbox,
            'class_id': self.class_id,
            'class_name': self.class_name,
            'confidence': self.confidence
        }


class ObjectTracker:
    """
    Class for tracking objects across frames
    Uses simple IoU-based matching algorithm
    """
    
    def __init__(
        self,
        iou_threshold: float = config.IOU_THRESHOLD,
        max_disappeared: int = config.MAX_DISAPPEARED
    ):
        """
        Initialize tracker
        
        Args:
            iou_threshold: Minimum IoU for matching
            max_disappeared: Maximum frames without detection before removal
        """
        self.next_id = 0
        self.tracked_objects = {}  # {id: TrackedObject}
        self.iou_threshold = iou_threshold
        self.max_disappeared = max_disappeared
    
    def update(self, detections: List[Dict]) -> List[Dict]:
        """
        Updates list of tracked objects based on new detections
        
        Args:
            detections: List of detections from current frame
        
        Returns:
            List of tracked objects with assigned IDs
        """
        # If no detections
        if len(detections) == 0:
            # Mark all existing objects as disappeared
            for obj_id in list(self.tracked_objects.keys()):
                self.tracked_objects[obj_id].mark_disappeared()
                
                # Remove if disappeared for too long
                if self.tracked_objects[obj_id].disappeared > self.max_disappeared:
                    del self.tracked_objects[obj_id]
            
            return self._get_tracked_objects_list()
        
        # If no tracked objects, create new ones
        if len(self.tracked_objects) == 0:
            for detection in detections:
                self._register_new_object(detection)
            
            return self._get_tracked_objects_list()
        
        # Match existing objects with new detections
        matched_pairs = self._match_detections(detections)
        
        # Update matched objects
        matched_detection_indices = set()
        matched_object_ids = set()
        
        for obj_id, detection_idx in matched_pairs:
            self.tracked_objects[obj_id].update(detections[detection_idx])
            matched_detection_indices.add(detection_idx)
            matched_object_ids.add(obj_id)
        
        # Mark unmatched objects as disappeared
        for obj_id in list(self.tracked_objects.keys()):
            if obj_id not in matched_object_ids:
                self.tracked_objects[obj_id].mark_disappeared()
                
                # Remove if disappeared for too long
                if self.tracked_objects[obj_id].disappeared > self.max_disappeared:
                    del self.tracked_objects[obj_id]
        
        # Register new objects for unmatched detections
        for i, detection in enumerate(detections):
            if i not in matched_detection_indices:
                self._register_new_object(detection)
        
        return self._get_tracked_objects_list()
    
    def _match_detections(self, detections: List[Dict]) -> List[tuple]:
        """
        Finds matches between existing objects and new detections
        
        Args:
            detections: List of new detections
        
        Returns:
            List of pairs (object_id, detection_idx)
        """
        matched_pairs = []
        
        # For each detection, find best match
        for det_idx, detection in enumerate(detections):
            best_iou = 0.0
            best_obj_id = None
            
            # Search among existing objects
            for obj_id, tracked_obj in self.tracked_objects.items():
                iou = calculate_iou(tracked_obj.bbox, detection['bbox'])
                
                # If IoU above threshold and best match
                if iou > self.iou_threshold and iou > best_iou:
                    best_iou = iou
                    best_obj_id = obj_id
            
            # If match found
            if best_obj_id is not None:
                matched_pairs.append((best_obj_id, det_idx))
        
        return matched_pairs
    
    def _register_new_object(self, detection: Dict):
        """
        Registers new object for tracking
        
        Args:
            detection: Detection of new object
        """
        obj = TrackedObject(self.next_id, detection)
        self.tracked_objects[self.next_id] = obj
        self.next_id += 1
    
    def _get_tracked_objects_list(self) -> List[Dict]:
        """
        Returns list of all tracked objects as dictionaries
        
        Returns:
            List of dictionaries with object information
        """
        return [obj.to_dict() for obj in self.tracked_objects.values()]
    
    def reset(self):
        """
        Resets tracker (removes all tracks)
        """
        self.tracked_objects = {}
        self.next_id = 0
