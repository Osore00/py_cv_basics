"""
Main program for real-time object detection and tracking
"""
import cv2
import argparse
import time
from typing import Optional
import config
from detector import ObjectDetector
from tracker import ObjectTracker
from utils import draw_bounding_box


class VideoProcessor:
    """
    Class for video processing with object detection and tracking
    """
    
    def __init__(
        self,
        source: str = "0",
        output_path: Optional[str] = None,
        show_fps: bool = True,
        headless: bool = False
    ):
        """
        Initialize video processor
        
        Args:
            source: Video source ('0' for webcam, or path to file)
            output_path: Path to save result (optional)
            show_fps: Whether to display FPS
            headless: If True, skip display window (useful for file output)
        """
        self.source = source
        self.output_path = output_path
        self.show_fps = show_fps
        self.headless = headless
        
        # Initialize detector and tracker
        self.detector = ObjectDetector()
        self.tracker = ObjectTracker()
        
        # Open video source
        if source == "0":
            self.cap = cv2.VideoCapture(0)
        else:
            self.cap = cv2.VideoCapture(source)
        
        if not self.cap.isOpened():
            raise ValueError(f"Failed to open video source: {source}")
        
        # Get video parameters
        self.frame_width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.frame_height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.fps = int(self.cap.get(cv2.CAP_PROP_FPS)) or 30
        
        print(f"Video opened: {self.frame_width}x{self.frame_height} @ {self.fps} FPS")
        
        # Initialize writer for saving (if needed)
        self.video_writer = None
        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            self.video_writer = cv2.VideoWriter(
                output_path, fourcc, self.fps,
                (self.frame_width, self.frame_height)
            )
            print(f"Result will be saved to: {output_path}")
    
    def process(self):
        """
        Main video processing loop
        """
        print("\nStarting video processing...")
        if self.headless:
            print("Running in headless mode (no display window)\n")
        else:
            print("Press 'q' to quit\n")
        
        frame_count = 0
        start_time = time.time()
        
        try:
            while True:
                # Read frame
                ret, frame = self.cap.read()
                
                if not ret:
                    print("End of video or read error")
                    break
                
                frame_count += 1
                frame_start_time = time.time()
                
                # Detect objects
                detections = self.detector.detect(frame)
                
                # Track objects
                tracked_objects = self.tracker.update(detections)
                
                # Visualize results
                frame = self._visualize(frame, tracked_objects)
                
                # Add FPS if needed
                if self.show_fps:
                    frame_time = time.time() - frame_start_time
                    fps = 1.0 / frame_time if frame_time > 0 else 0
                    cv2.putText(
                        frame,
                        f"FPS: {fps:.1f}",
                        (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1.0,
                        (0, 255, 0),
                        2
                    )
                
                # Save frame if needed
                if self.video_writer:
                    self.video_writer.write(frame)

                if self.headless:
                    # Print progress every 100 frames
                    if frame_count % 100 == 0:
                        elapsed = time.time() - start_time
                        print(f"  Processed {frame_count} frames ({elapsed:.1f}s)...")
                else:
                    # Display frame
                    cv2.imshow('Object Detection & Tracking', frame)
                    # Check key press
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord('q'):
                        print("\nExiting by user request")
                        break
        
        finally:
            # Statistics
            total_time = time.time() - start_time
            avg_fps = frame_count / total_time if total_time > 0 else 0
            
            print(f"\n{'='*50}")
            print(f"Statistics:")
            print(f"  Processed frames: {frame_count}")
            print(f"  Processing time: {total_time:.2f} sec")
            print(f"  Average FPS: {avg_fps:.2f}")
            print(f"{'='*50}\n")
            
            # Clean up resources
            self.cleanup()
    
    def _visualize(self, frame, tracked_objects):
        """
        Draws bounding boxes and labels on frame
        
        Args:
            frame: Frame for visualization
            tracked_objects: List of tracked objects
        
        Returns:
            Frame with visualization
        """
        for obj in tracked_objects:
            # Format label
            class_name = obj['class_name']
            if config.USE_UKRAINIAN and class_name in config.TRANSLATIONS:
                class_name = config.TRANSLATIONS[class_name]
            
            label = f"ID:{obj['id']} {class_name}"
            
            # Draw bounding box
            frame = draw_bounding_box(
                frame,
                obj['bbox'],
                label,
                obj['confidence'] if config.DISPLAY_CONFIDENCE else None,
                config.BOX_COLOR,
                config.BOX_THICKNESS
            )
        
        # Add object counter
        cv2.putText(
            frame,
            f"Objects: {len(tracked_objects)}",
            (10, self.frame_height - 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )
        
        return frame
    
    def cleanup(self):
        """
        Cleans up resources
        """
        if self.cap:
            self.cap.release()
        if self.video_writer:
            self.video_writer.release()
        cv2.destroyAllWindows()


def main():
    """
    Program entry point
    """
    parser = argparse.ArgumentParser(
        description='Real-time object detection and tracking system'
    )
    parser.add_argument(
        '--source',
        type=str,
        default='0',
        help='Video source: "0" for webcam or path to video file'
    )
    parser.add_argument(
        '--output',
        type=str,
        default=None,
        help='Path to save result (optional)'
    )
    parser.add_argument(
        '--no-fps',
        action='store_true',
        help='Do not display FPS'
    )
    parser.add_argument(
        '--headless',
        action='store_true',
        help='Run without display window (useful when saving to file)'
    )
    
    args = parser.parse_args()
    
    # Display configuration info
    print("\n" + "="*60)
    print("🎯 Object Detection and Tracking System")
    print("="*60)
    print(f"Model: {config.YOLO_MODEL}")
    print(f"Confidence threshold: {config.CONFIDENCE_THRESHOLD}")
    print(f"IoU threshold: {config.IOU_THRESHOLD}")
    print(f"Source: {'Webcam' if args.source == '0' else args.source}")
    if args.output:
        print(f"Output: {args.output}")
    print(f"Mode: {'Headless' if args.headless else 'Display'}")
    print("="*60 + "\n")
    
    # Create and run processor
    try:
        processor = VideoProcessor(
            source=args.source,
            output_path=args.output,
            show_fps=not args.no_fps,
            headless=args.headless
        )
        processor.process()
    except KeyboardInterrupt:
        print("\n\nInterrupted by user (Ctrl+C)")
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
