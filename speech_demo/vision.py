"""Extract timestamped mouth regions from a video file or camera."""

from __future__ import annotations

import argparse
import csv
import math
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Sequence

import cv2
import numpy as np

if TYPE_CHECKING:
    from mediapipe.tasks.python.vision import FaceLandmarker


DEFAULT_MODEL = Path("models/face_landmarker.task")
CROP_SIZE = 96
PREVIEW_WINDOW = "Mouth tracking (Q or Esc to stop)"

LipPoints = Sequence[tuple[float, float]]
Bounds = tuple[int, int, int, int]


def mouth_crop(
    frame: np.ndarray, lip_points: LipPoints
) -> tuple[np.ndarray, Bounds] | None:
    """Return a grayscale square and its frame bounds from normalized lip points."""
    if len(lip_points) < 2:
        return None

    height, width = frame.shape[:2]
    points = np.asarray(lip_points, dtype=float) * (width, height)
    if not np.isfinite(points).all():
        return None

    min_x, min_y = np.clip(points.min(axis=0), (0, 0), (width - 1, height - 1))
    max_x, max_y = np.clip(points.max(axis=0), (0, 0), (width - 1, height - 1))
    if max_x - min_x < 2 or max_y - min_y < 2:
        return None

    # Preserve the same aspect ratio at the edge of the image by padding the crop.
    side = math.ceil(1.5 * max(max_x - min_x, max_y - min_y))
    left = math.floor((min_x + max_x - side) / 2)
    top = math.floor((min_y + max_y - side) / 2)
    right, bottom = left + side, top + side
    x0, y0, x1, y1 = max(0, left), max(0, top), min(width, right), min(height, bottom)
    gray = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    square = cv2.copyMakeBorder(
        gray, y0 - top, bottom - y1, x0 - left, right - x1, cv2.BORDER_REPLICATE
    )
    interpolation = cv2.INTER_AREA if side >= CROP_SIZE else cv2.INTER_LINEAR
    resized = cv2.resize(square, (CROP_SIZE, CROP_SIZE), interpolation=interpolation)
    return resized, (x0, y0, x1, y1)


def lip_locator(landmarker: FaceLandmarker) -> Callable[[np.ndarray, int], LipPoints]:
    import mediapipe as mp

    connections = mp.tasks.vision.FaceLandmarksConnections.FACE_LANDMARKS_LIPS
    lip_indices = sorted({index for pair in connections for index in (pair.start, pair.end)})

    def locate(frame: np.ndarray, timestamp_ms: int) -> LipPoints:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        faces = landmarker.detect_for_video(image, timestamp_ms).face_landmarks
        if not faces:
            return ()
        return [(faces[0][index].x, faces[0][index].y) for index in lip_indices]

    return locate


def video_frame_time(position_ms: float, fps: float, previous_ms: float | None) -> float:
    if math.isfinite(position_ms) and position_ms >= 0:
        if previous_ms is None or position_ms > previous_ms:
            return position_ms
    if previous_ms is None:
        return 0.0
    if math.isfinite(fps) and fps > 0:
        return previous_ms + 1_000 / fps
    raise RuntimeError("Video provides neither increasing timestamps nor a usable frame rate.")


def extract_mouth_frames(
    capture: cv2.VideoCapture,
    locate_lips: Callable[[np.ndarray, int], LipPoints],
    output: Path,
    *,
    camera: bool = False,
    seconds: float = 10.0,
    preview: bool = False,
) -> tuple[int, int]:
    """Write one manifest row per frame and return the frame and crop counts."""
    fps = 0.0 if camera else capture.get(cv2.CAP_PROP_FPS)
    expected_frames = 0.0 if camera else capture.get(cv2.CAP_PROP_FRAME_COUNT)
    output.mkdir(parents=True, exist_ok=False)
    (output / "mouth").mkdir()
    processed = tracked = 0
    previous_ms = None
    timestamp_ms = -1
    camera_start = None
    with (output / "frames.csv").open("x", encoding="utf-8", newline="") as manifest:
        writer = csv.writer(manifest)
        writer.writerow(("timestamp_ms", "crop"))
        while True:
            if camera_start is not None and time.monotonic() - camera_start >= seconds:
                break
            ok, frame = capture.read()
            if not ok:
                if not processed:
                    raise RuntimeError("Could not read the first frame from the input.")
                if camera:
                    raise RuntimeError(f"Camera stopped delivering frames after {processed} frames.")
                if processed < expected_frames:
                    print(
                        f"Warning: Video ended after {processed} decoded frames. "
                        f"The container reported {expected_frames:g} frames.",
                        file=sys.stderr,
                    )
                break

            if camera:
                now = time.monotonic()
                if camera_start is None:
                    camera_start = now
                frame_time = (now - camera_start) * 1_000
            else:
                frame_time = video_frame_time(capture.get(cv2.CAP_PROP_POS_MSEC), fps, previous_ms)

            previous_ms = frame_time
            timestamp_ms = max(timestamp_ms + 1, round(frame_time))
            result = mouth_crop(frame, locate_lips(frame, timestamp_ms))
            crop_path = ""
            if result is not None:
                crop, bounds = result
                crop_path = f"mouth/{processed:06d}.png"
                encoded, image_bytes = cv2.imencode(".png", crop)
                if not encoded:
                    raise RuntimeError(f"Could not encode the mouth crop for frame {processed}.")
                (output / crop_path).write_bytes(image_bytes.tobytes())
                tracked += 1
                if preview:
                    x0, y0, x1, y1 = bounds
                    cv2.rectangle(frame, (x0, y0), (x1 - 1, y1 - 1), (90, 255, 0), 2)

            writer.writerow((timestamp_ms, crop_path))
            processed += 1
            if preview:
                cv2.imshow(PREVIEW_WINDOW, frame)
                if (cv2.waitKey(1) & 0xFF) in (27, ord("q"), ord("Q")):
                    break

    return processed, tracked


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--video", type=Path, help="Video file to process")
    source.add_argument("--camera", type=int, help="Camera index (usually 0)")
    parser.add_argument("--output", type=Path, required=True, help="New output directory")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="MediaPipe .task model")
    parser.add_argument("--seconds", type=float, help="Camera duration in seconds (default: 10)")
    parser.add_argument("--preview", action="store_true", help="Show tracking. Press Q or Esc to stop.")
    args = parser.parse_args(argv)

    if args.camera is not None and args.camera < 0:
        parser.error("--camera must be a nonnegative index")
    if args.seconds is not None:
        if args.camera is None:
            parser.error("--seconds is for camera input")
        if not math.isfinite(args.seconds) or args.seconds <= 0:
            parser.error("--seconds must be a positive number")

    model_path = args.model.expanduser()
    output_path = args.output.expanduser()
    try:
        if output_path.exists():
            raise FileExistsError(f"Output directory already exists: {output_path}")
        if not model_path.is_file():
            raise FileNotFoundError(f"Model file not found at {model_path}. Supply it with --model.")
        if args.video is not None and not args.video.expanduser().is_file():
            raise FileNotFoundError(f"Video file not found: {args.video}")

        import mediapipe as mp

        vision = mp.tasks.vision
        options = vision.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=1,
        )
        with vision.FaceLandmarker.create_from_options(options) as landmarker:
            input_source = args.camera if args.video is None else str(args.video.expanduser())
            capture = cv2.VideoCapture(input_source)
            try:
                if not capture.isOpened():
                    raise RuntimeError(f"Could not open input {input_source!r}.")
                processed, tracked = extract_mouth_frames(
                    capture,
                    lip_locator(landmarker),
                    output_path,
                    camera=args.camera is not None,
                    seconds=args.seconds if args.seconds is not None else 10.0,
                    preview=args.preview,
                )
            finally:
                capture.release()
                if args.preview:
                    cv2.destroyAllWindows()
    except KeyboardInterrupt:
        print("Capture interrupted. Completed rows remain in the output directory.", file=sys.stderr)
        return 130
    except (ImportError, OSError, ValueError, RuntimeError, cv2.error) as err:
        print(f"Error: {err}", file=sys.stderr)
        return 1

    print(f"Tracked a mouth in {tracked}/{processed} frames. Manifest: {output_path / 'frames.csv'}")
    if not tracked:
        print("Warning: No mouth crops were found in this input.", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
