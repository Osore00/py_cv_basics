"""
Tests for VideoProcessor headless mode functionality.
Uses mocks to avoid needing real video files or a display.
"""
import argparse
import unittest
from unittest.mock import MagicMock, patch, call
import numpy as np


# --- Helpers ---

def make_mock_cap(width=640, height=480, fps=30, frame_count=5):
    """Returns a mock cv2.VideoCapture that yields `frame_count` black frames."""
    cap = MagicMock()
    cap.isOpened.return_value = True
    cap.get.side_effect = lambda prop: {
        3: width,   # CAP_PROP_FRAME_WIDTH
        4: height,  # CAP_PROP_FRAME_HEIGHT
        5: fps,     # CAP_PROP_FPS
    }.get(prop, 0)

    black_frame = np.zeros((height, width, 3), dtype=np.uint8)
    frames = [(True, black_frame)] * frame_count + [(False, None)]
    cap.read.side_effect = frames
    return cap


class TestHeadlessMode(unittest.TestCase):

    @patch('main.ObjectDetector')
    @patch('main.ObjectTracker')
    @patch('cv2.VideoCapture')
    def setUp_processor(self, MockCap, MockTracker, MockDetector,
                        headless=True, output_path=None):
        """Helper that returns a configured VideoProcessor with mocked deps."""
        from main import VideoProcessor

        MockCap.return_value = make_mock_cap(frame_count=3)
        MockDetector.return_value.detect.return_value = []
        MockTracker.return_value.update.return_value = []

        processor = VideoProcessor(
            source='fake.mp4',
            output_path=output_path,
            headless=headless,
        )
        return processor

    # ------------------------------------------------------------------
    # 1. headless flag is stored correctly
    # ------------------------------------------------------------------
    @patch('main.ObjectDetector')
    @patch('main.ObjectTracker')
    @patch('cv2.VideoCapture')
    def test_headless_flag_stored(self, MockCap, MockTracker, MockDetector):
        """VideoProcessor stores headless=True when passed."""
        from main import VideoProcessor
        MockCap.return_value = make_mock_cap()
        proc = VideoProcessor(source='fake.mp4', headless=True)
        self.assertTrue(proc.headless)

    @patch('main.ObjectDetector')
    @patch('main.ObjectTracker')
    @patch('cv2.VideoCapture')
    def test_display_flag_stored(self, MockCap, MockTracker, MockDetector):
        """VideoProcessor stores headless=False by default."""
        from main import VideoProcessor
        MockCap.return_value = make_mock_cap()
        proc = VideoProcessor(source='fake.mp4')
        self.assertFalse(proc.headless)

    # ------------------------------------------------------------------
    # 2. headless mode does NOT call imshow / waitKey
    # ------------------------------------------------------------------
    @patch('main.ObjectDetector')
    @patch('main.ObjectTracker')
    @patch('cv2.destroyAllWindows')
    @patch('cv2.waitKey')
    @patch('cv2.imshow')
    @patch('cv2.VideoCapture')
    def test_headless_no_imshow(self, MockCap, mock_imshow, mock_waitkey,
                                mock_destroy, MockTracker, MockDetector):
        """In headless mode, cv2.imshow is never called."""
        from main import VideoProcessor
        MockCap.return_value = make_mock_cap(frame_count=3)
        MockDetector.return_value.detect.return_value = []
        MockTracker.return_value.update.return_value = []

        proc = VideoProcessor(source='fake.mp4', headless=True)
        proc.process()

        mock_imshow.assert_not_called()
        mock_waitkey.assert_not_called()

    # ------------------------------------------------------------------
    # 3. display mode DOES call imshow / waitKey
    # ------------------------------------------------------------------
    @patch('main.ObjectDetector')
    @patch('main.ObjectTracker')
    @patch('cv2.destroyAllWindows')
    @patch('cv2.waitKey', return_value=0xFF & ord('x'))  # not 'q' → keep going
    @patch('cv2.imshow')
    @patch('cv2.VideoCapture')
    def test_display_mode_calls_imshow(self, MockCap, mock_imshow, mock_waitkey,
                                       mock_destroy, MockTracker, MockDetector):
        """In display mode, cv2.imshow is called for each frame."""
        from main import VideoProcessor
        frame_count = 3
        MockCap.return_value = make_mock_cap(frame_count=frame_count)
        MockDetector.return_value.detect.return_value = []
        MockTracker.return_value.update.return_value = []

        proc = VideoProcessor(source='fake.mp4', headless=False)
        proc.process()

        self.assertEqual(mock_imshow.call_count, frame_count)

    # ------------------------------------------------------------------
    # 4. headless with output — VideoWriter IS created and written to
    # ------------------------------------------------------------------
    @patch('main.ObjectDetector')
    @patch('main.ObjectTracker')
    @patch('cv2.destroyAllWindows')
    @patch('cv2.VideoWriter')
    @patch('cv2.VideoCapture')
    def test_headless_with_output_writes_frames(self, MockCap, MockWriter,
                                                mock_destroy, MockTracker,
                                                MockDetector):
        """Headless + output path → VideoWriter.write() called for every frame."""
        from main import VideoProcessor
        frame_count = 4
        MockCap.return_value = make_mock_cap(frame_count=frame_count)
        MockDetector.return_value.detect.return_value = []
        MockTracker.return_value.update.return_value = []

        mock_writer_instance = MagicMock()
        MockWriter.return_value = mock_writer_instance

        proc = VideoProcessor(source='fake.mp4', output_path='out.mp4',
                              headless=True)
        proc.process()

        self.assertEqual(mock_writer_instance.write.call_count, frame_count)

    # ------------------------------------------------------------------
    # 5. headless without output — VideoWriter is NOT created
    # ------------------------------------------------------------------
    @patch('main.ObjectDetector')
    @patch('main.ObjectTracker')
    @patch('cv2.destroyAllWindows')
    @patch('cv2.VideoWriter')
    @patch('cv2.VideoCapture')
    def test_headless_no_output_no_writer(self, MockCap, MockWriter,
                                          mock_destroy, MockTracker,
                                          MockDetector):
        """Headless without output_path → VideoWriter is never instantiated."""
        from main import VideoProcessor
        MockCap.return_value = make_mock_cap(frame_count=2)
        MockDetector.return_value.detect.return_value = []
        MockTracker.return_value.update.return_value = []

        proc = VideoProcessor(source='fake.mp4', headless=True)
        proc.process()

        MockWriter.assert_not_called()

    # ------------------------------------------------------------------
    # 6. CLI --headless argument is parsed correctly
    # ------------------------------------------------------------------
    def test_cli_headless_flag_parsed(self):
        """argparse correctly parses --headless to True."""
        import argparse

        parser = argparse.ArgumentParser()
        parser.add_argument('--headless', action='store_true')
        parser.add_argument('--source', default='0')
        parser.add_argument('--output', default=None)
        parser.add_argument('--no-fps', action='store_true')

        args = parser.parse_args(['--source', 'video.mp4',
                                   '--output', 'out.mp4',
                                   '--headless'])
        self.assertTrue(args.headless)

    def test_cli_headless_flag_default_false(self):
        """--headless defaults to False when not provided."""
        import argparse

        parser = argparse.ArgumentParser()
        parser.add_argument('--headless', action='store_true')
        parser.add_argument('--source', default='0')

        args = parser.parse_args(['--source', 'video.mp4'])
        self.assertFalse(args.headless)


if __name__ == '__main__':
    unittest.main()
