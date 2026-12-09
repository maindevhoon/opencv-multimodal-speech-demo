import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np

from speech_demo.vision import CROP_SIZE, extract_mouth_frames, mouth_crop, video_frame_time


class MouthCropTests(unittest.TestCase):
    def test_square_grayscale_crop_preserves_a_mouth_at_the_image_edge(self):
        frame = np.zeros((80, 120, 3), dtype=np.uint8)
        frame[30:50, :22] = (0, 0, 255)
        result = mouth_crop(frame, [(-0.02, 0.40), (0.16, 0.60)])

        self.assertIsNotNone(result)
        crop, bounds = result
        self.assertEqual(crop.shape, (CROP_SIZE, CROP_SIZE))
        self.assertEqual(crop.dtype, np.uint8)
        self.assertEqual(bounds[0], 0)
        self.assertEqual(crop[CROP_SIZE // 2, 0], 76)
        self.assertEqual(crop[CROP_SIZE // 2, CROP_SIZE // 2], 76)

    def test_unusable_points_yield_a_tracking_miss(self):
        frame = np.zeros((80, 120, 3), dtype=np.uint8)
        for points in ([], [(0.2, 0.2), (0.2, 0.2)], [(1.2, 0.2), (1.4, 0.3)]):
            with self.subTest(points=points):
                self.assertIsNone(mouth_crop(frame, points))


class FrameManifestTests(unittest.TestCase):
    def test_manifest_preserves_the_frame_with_no_tracking(self):
        frame = np.zeros((80, 120, 3), dtype=np.uint8)
        points = [(0.25, 0.45), (0.5, 0.55)]
        positions = iter([0.0, 0.0, 90.0])
        properties = {cv2.CAP_PROP_FPS: 25.0, cv2.CAP_PROP_FRAME_COUNT: 3.0}

        def get_property(prop):
            if prop == cv2.CAP_PROP_POS_MSEC:
                return next(positions)
            return properties[prop]

        capture = Mock()
        capture.read.side_effect = [(True, frame)] * 3 + [(False, None)]
        capture.get.side_effect = get_property
        locate_lips = Mock(side_effect=[points, [], points])

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "extraction"
            self.assertEqual(extract_mouth_frames(capture, locate_lips, output), (3, 2))
            with (output / "frames.csv").open(newline="", encoding="utf-8") as manifest:
                rows = list(csv.reader(manifest))

            self.assertEqual(rows, [
                ["timestamp_ms", "crop"],
                ["0", "mouth/000000.png"],
                ["40", ""],
                ["90", "mouth/000002.png"],
            ])
            self.assertEqual([call.args[1] for call in locate_lips.call_args_list], [0, 40, 90])
            image = cv2.imread(str(output / rows[1][1]), cv2.IMREAD_UNCHANGED)
            self.assertEqual(image.shape, (CROP_SIZE, CROP_SIZE))
            self.assertEqual(len(list((output / "mouth").glob("*.png"))), 2)
            with self.assertRaises(FileExistsError):
                extract_mouth_frames(capture, locate_lips, output)

    def test_unusable_video_timing_is_reported(self):
        with self.assertRaisesRegex(RuntimeError, "usable frame rate"):
            video_frame_time(float("nan"), 0.0, 40.0)

    def test_camera_uses_elapsed_time_since_first_frame_and_stops_at_duration(self):
        frame = np.zeros((80, 120, 3), dtype=np.uint8)
        capture = Mock()
        capture.read.return_value = (True, frame)
        locate_lips = Mock(return_value=[])

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "capture"
            with patch("speech_demo.vision.time.monotonic", side_effect=[50.0, 50.1, 50.25, 50.5]):
                result = extract_mouth_frames(capture, locate_lips, output, camera=True, seconds=0.4)

            self.assertEqual(result, (2, 0))
            with (output / "frames.csv").open(newline="", encoding="utf-8") as manifest:
                self.assertEqual(list(csv.reader(manifest)), [["timestamp_ms", "crop"], ["0", ""], ["250", ""]])
            capture.get.assert_not_called()


if __name__ == "__main__":
    unittest.main()
