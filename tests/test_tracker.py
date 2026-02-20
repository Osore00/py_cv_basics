"""
Unit tests for tracking module (tracker.py)
"""
import pytest
from tracker import ObjectTracker, TrackedObject


class TestTrackedObject:
    """Tests for TrackedObject class"""
    
    def test_initialization(self):
        """Test object initialization"""
        detection = {
            'bbox': (10, 10, 50, 50),
            'class_id': 0,
            'class_name': 'person',
            'confidence': 0.95
        }
        
        obj = TrackedObject(1, detection)
        
        assert obj.id == 1
        assert obj.bbox == (10, 10, 50, 50)
        assert obj.class_id == 0
        assert obj.class_name == 'person'
        assert obj.confidence == 0.95
        assert obj.disappeared == 0
    
    def test_update(self):
        """Test object update"""
        detection1 = {
            'bbox': (10, 10, 50, 50),
            'class_id': 0,
            'class_name': 'person',
            'confidence': 0.95
        }
        
        obj = TrackedObject(1, detection1)
        
        detection2 = {
            'bbox': (15, 15, 50, 50),
            'class_id': 0,
            'class_name': 'person',
            'confidence': 0.92
        }
        
        obj.update(detection2)
        
        assert obj.bbox == (15, 15, 50, 50)
        assert obj.confidence == 0.92
        assert obj.disappeared == 0
    
    def test_mark_disappeared(self):
        """Test marking as disappeared"""
        detection = {
            'bbox': (10, 10, 50, 50),
            'class_id': 0,
            'class_name': 'person',
            'confidence': 0.95
        }
        
        obj = TrackedObject(1, detection)
        
        obj.mark_disappeared()
        assert obj.disappeared == 1
        
        obj.mark_disappeared()
        assert obj.disappeared == 2
    
    def test_to_dict(self):
        """Test conversion to dictionary"""
        detection = {
            'bbox': (10, 10, 50, 50),
            'class_id': 0,
            'class_name': 'person',
            'confidence': 0.95
        }
        
        obj = TrackedObject(1, detection)
        result = obj.to_dict()
        
        assert result['id'] == 1
        assert result['bbox'] == (10, 10, 50, 50)
        assert result['class_id'] == 0
        assert result['class_name'] == 'person'
        assert result['confidence'] == 0.95


class TestObjectTracker:
    """Tests for ObjectTracker class"""
    
    def test_initialization(self):
        """Test tracker initialization"""
        tracker = ObjectTracker()
        
        assert tracker.next_id == 0
        assert len(tracker.tracked_objects) == 0
    
    def test_first_detections(self):
        """Test first detection (creating new objects)"""
        tracker = ObjectTracker()
        
        detections = [
            {
                'bbox': (10, 10, 50, 50),
                'class_id': 0,
                'class_name': 'person',
                'confidence': 0.95
            },
            {
                'bbox': (100, 100, 50, 50),
                'class_id': 2,
                'class_name': 'car',
                'confidence': 0.88
            }
        ]
        
        tracked = tracker.update(detections)
        
        assert len(tracked) == 2
        assert tracked[0]['id'] == 0
        assert tracked[1]['id'] == 1
    
    def test_tracking_same_objects(self):
        """Test tracking same objects across frames"""
        tracker = ObjectTracker(iou_threshold=0.3)
        
        # First frame
        detections1 = [
            {
                'bbox': (10, 10, 50, 50),
                'class_id': 0,
                'class_name': 'person',
                'confidence': 0.95
            }
        ]
        
        tracked1 = tracker.update(detections1)
        first_id = tracked1[0]['id']
        
        # Second frame - object moved slightly
        detections2 = [
            {
                'bbox': (12, 12, 50, 50),
                'class_id': 0,
                'class_name': 'person',
                'confidence': 0.93
            }
        ]
        
        tracked2 = tracker.update(detections2)
        
        # ID should remain the same
        assert len(tracked2) == 1
        assert tracked2[0]['id'] == first_id
        assert tracked2[0]['bbox'] == (12, 12, 50, 50)
    
    def test_new_object_appears(self):
        """Test appearance of new object"""
        tracker = ObjectTracker()
        
        # First frame - 1 object
        detections1 = [
            {
                'bbox': (10, 10, 50, 50),
                'class_id': 0,
                'class_name': 'person',
                'confidence': 0.95
            }
        ]
        
        tracker.update(detections1)
        
        # Second frame - 2 objects
        detections2 = [
            {
                'bbox': (12, 12, 50, 50),
                'class_id': 0,
                'class_name': 'person',
                'confidence': 0.93
            },
            {
                'bbox': (200, 200, 50, 50),
                'class_id': 2,
                'class_name': 'car',
                'confidence': 0.88
            }
        ]
        
        tracked2 = tracker.update(detections2)
        
        assert len(tracked2) == 2
        # First object has ID 0
        # New object has ID 1
        ids = [obj['id'] for obj in tracked2]
        assert 0 in ids
        assert 1 in ids
    
    def test_object_disappears(self):
        """Test object disappearance"""
        tracker = ObjectTracker(max_disappeared=2)
        
        # First frame - 1 object
        detections1 = [
            {
                'bbox': (10, 10, 50, 50),
                'class_id': 0,
                'class_name': 'person',
                'confidence': 0.95
            }
        ]
        
        tracker.update(detections1)
        
        # Frames without detections
        tracked2 = tracker.update([])
        assert len(tracked2) == 1  # Still kept
        
        tracked3 = tracker.update([])
        assert len(tracked2) == 1  # Still kept
        
        tracked4 = tracker.update([])
        assert len(tracked4) == 0  # Removed after max_disappeared
    
    def test_reset(self):
        """Test tracker reset"""
        tracker = ObjectTracker()
        
        detections = [
            {
                'bbox': (10, 10, 50, 50),
                'class_id': 0,
                'class_name': 'person',
                'confidence': 0.95
            }
        ]
        
        tracker.update(detections)
        assert len(tracker.tracked_objects) > 0
        
        tracker.reset()
        assert len(tracker.tracked_objects) == 0
        assert tracker.next_id == 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
