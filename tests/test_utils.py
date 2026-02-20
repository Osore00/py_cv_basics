"""
Unit tests for utility functions (utils.py)
"""
import pytest
import numpy as np
import cv2
from utils import (
    resize_image,
    calculate_iou,
    get_bbox_center,
    calculate_distance,
    draw_bounding_box
)


class TestResizeImage:
    """Tests for resize_image function"""
    
    def test_resize_to_smaller(self):
        """Test resizing image to smaller size"""
        # Create test image 100x100
        image = np.zeros((100, 100, 3), dtype=np.uint8)
        
        # Resize to 50x50
        resized = resize_image(image, 50, 50)
        
        # Check size
        assert resized.shape == (50, 50, 3)
    
    def test_resize_to_larger(self):
        """Test resizing image to larger size"""
        # Create test image 50x50
        image = np.zeros((50, 50, 3), dtype=np.uint8)
        
        # Resize to 100x100
        resized = resize_image(image, 100, 100)
        
        # Check size
        assert resized.shape == (100, 100, 3)
    
    def test_resize_same_size(self):
        """Test resizing to same size"""
        image = np.zeros((100, 100, 3), dtype=np.uint8)
        resized = resize_image(image, 100, 100)
        assert resized.shape == (100, 100, 3)


class TestCalculateIOU:
    """Tests for calculate_iou function"""
    
    def test_identical_boxes(self):
        """Test for identical boxes (IoU = 1.0)"""
        box1 = (0, 0, 10, 10)
        box2 = (0, 0, 10, 10)
        
        iou = calculate_iou(box1, box2)
        
        assert iou == 1.0
    
    def test_no_overlap(self):
        """Test for boxes with no overlap (IoU = 0.0)"""
        box1 = (0, 0, 10, 10)
        box2 = (20, 20, 10, 10)
        
        iou = calculate_iou(box1, box2)
        
        assert iou == 0.0
    
    def test_partial_overlap(self):
        """Test for partial overlap"""
        # Box1: (0,0) to (10,10)
        # Box2: (5,5) to (15,15)
        # Intersection: (5,5) to (10,10) = 5x5 = 25
        # Union: 100 + 100 - 25 = 175
        # IoU = 25/175 ≈ 0.143
        box1 = (0, 0, 10, 10)
        box2 = (5, 5, 10, 10)
        
        iou = calculate_iou(box1, box2)
        
        expected_iou = 25.0 / 175.0
        assert abs(iou - expected_iou) < 0.001
    
    def test_one_inside_another(self):
        """Test when one box is inside another"""
        box1 = (0, 0, 20, 20)  # Larger
        box2 = (5, 5, 5, 5)    # Smaller inside
        
        iou = calculate_iou(box1, box2)
        
        # Intersection = 25, Union = 400 + 25 - 25 = 400
        # IoU = 25/400 = 0.0625
        expected_iou = 25.0 / 400.0
        assert abs(iou - expected_iou) < 0.001


class TestGetBboxCenter:
    """Tests for get_bbox_center function"""
    
    def test_center_calculation(self):
        """Test center calculation"""
        bbox = (0, 0, 10, 10)
        center = get_bbox_center(bbox)
        
        assert center == (5, 5)
    
    def test_center_with_offset(self):
        """Test center calculation with offset"""
        bbox = (10, 20, 30, 40)
        center = get_bbox_center(bbox)
        
        # Center: (10 + 30/2, 20 + 40/2) = (25, 40)
        assert center == (25, 40)


class TestCalculateDistance:
    """Tests for calculate_distance function"""
    
    def test_same_point(self):
        """Test distance from point to itself (0.0)"""
        point1 = (0, 0)
        point2 = (0, 0)
        
        distance = calculate_distance(point1, point2)
        
        assert distance == 0.0
    
    def test_horizontal_distance(self):
        """Test horizontal distance"""
        point1 = (0, 0)
        point2 = (10, 0)
        
        distance = calculate_distance(point1, point2)
        
        assert distance == 10.0
    
    def test_vertical_distance(self):
        """Test vertical distance"""
        point1 = (0, 0)
        point2 = (0, 10)
        
        distance = calculate_distance(point1, point2)
        
        assert distance == 10.0
    
    def test_diagonal_distance(self):
        """Test diagonal distance"""
        point1 = (0, 0)
        point2 = (3, 4)
        
        distance = calculate_distance(point1, point2)
        
        # 3-4-5 triangle
        assert distance == 5.0


class TestDrawBoundingBox:
    """Tests for draw_bounding_box function"""
    
    def test_draws_without_error(self):
        """Test that function draws without errors"""
        image = np.zeros((100, 100, 3), dtype=np.uint8)
        bbox = (10, 10, 30, 30)
        
        # Should not raise error
        result = draw_bounding_box(image, bbox, "test", 0.95)
        
        assert result.shape == image.shape
    
    def test_draws_without_confidence(self):
        """Test drawing without confidence"""
        image = np.zeros((100, 100, 3), dtype=np.uint8)
        bbox = (10, 10, 30, 30)
        
        result = draw_bounding_box(image, bbox, "test", None)
        
        assert result.shape == image.shape
    
    def test_modifies_image(self):
        """Test that function modifies image"""
        image = np.zeros((100, 100, 3), dtype=np.uint8)
        bbox = (10, 10, 30, 30)
        
        result = draw_bounding_box(image, bbox, "test", 0.95)
        
        # Image should be modified
        assert not np.array_equal(image, np.zeros((100, 100, 3), dtype=np.uint8))


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
