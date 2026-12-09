import csv
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from speech_demo.benchmark import CommandRecognizer, run_benchmark


def make_fixture(directory: Path, *, shared_audio: bool = False) -> Path:
    """Write synthetic tones and crop sequences for testing, with no human recordings."""
    directory.mkdir(parents=True, exist_ok=True)
    manifest = directory / "manifest.csv"
    with manifest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("split", "command", "audio", "crops"))
        for split, sample_rate in (("train", 16000), ("test", 12000)):
            for command, frequency in (("nod", 390), ("wave", 970)):
                stem = f"{split}_{command}"
                audio = directory / f"{stem}.wav"
                frequency = 390 if shared_audio else frequency
                time = np.arange(sample_rate // 3) / sample_rate
                samples = 16000 * np.sin(2 * np.pi * frequency * time)
                with wave.open(str(audio), "wb") as wav:
                    wav.setparams((1, 2, sample_rate, 0, "NONE", "not compressed"))
                    wav.writeframes(samples.astype("<i2").tobytes())

                crops = directory / f"{stem}_crops"
                (crops / "mouth").mkdir(parents=True)
                with (crops / "frames.csv").open("w", encoding="utf-8", newline="") as frames:
                    frame_writer = csv.writer(frames)
                    frame_writer.writerow(("timestamp_ms", "crop"))
                    for frame_index, timestamp in enumerate((0, 90, 185, 280)):
                        if frame_index == 1:
                            frame_writer.writerow((timestamp, ""))
                            continue
                        crop = np.full((24, 24), 170, dtype=np.uint8)
                        if command == "nod":
                            crop[10:14, 4 + frame_index:20 - frame_index] = 30
                        else:
                            crop[4 + frame_index:20 - frame_index, 10:14] = 30
                        image_path = f"mouth/{frame_index:06}.png"
                        if not cv2.imwrite(str(crops / image_path), crop):
                            raise OSError(f"Could not write {crops / image_path}")
                        frame_writer.writerow((timestamp, image_path))
                writer.writerow((split, command, audio.name, crops.name))
    return manifest


class BenchmarkTests(unittest.TestCase):
    def test_audio_recognizes_distinct_signals_and_av_falls_back_after_all_crops_miss(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = make_fixture(root)
            crops = root / "test_wave_crops"
            (crops / "frames.csv").write_text("timestamp_ms,crop\n0,\n10,\n", encoding="utf-8")
            recognizer = CommandRecognizer.from_manifest(manifest)
            wav = root / "test_wave.wav"
            self.assertEqual(recognizer.predict(wav, root / "missing", mode="audio"), "wave")
            self.assertEqual(recognizer.predict(wav, crops), "wave")

            report = run_benchmark(manifest)
            clean = report["conditions"][0]
            self.assertEqual(report["test_utterances"], 2)
            self.assertEqual(clean["audio"]["accuracy"], 1.0)
            self.assertEqual(clean["av"]["accuracy"], 1.0)
            self.assertEqual(clean["av"]["audio_fallbacks"], 1)
            self.assertEqual([row["valid_crops"] for row in clean["utterances"]], [3, 0])

    def test_mouth_crops_disambiguate_identical_audio(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = make_fixture(root, shared_audio=True)
            recognizer = CommandRecognizer.from_manifest(manifest)
            self.assertEqual(recognizer.predict(root / "test_wave.wav", mode="audio"), "nod")
            self.assertEqual(recognizer.predict(root / "test_wave.wav", root / "test_wave_crops"), "wave")

    def test_modes_share_seeded_waveform_at_requested_snr(self):
        with tempfile.TemporaryDirectory() as directory:
            manifest = make_fixture(Path(directory))
            original = CommandRecognizer._predict_samples

            def run_and_capture():
                seen = []

                def track(recognizer, samples, sample_rate, mouth):
                    seen.append(samples)
                    return original(recognizer, samples, sample_rate, mouth)

                with patch.object(CommandRecognizer, "_predict_samples", track):
                    result = run_benchmark(manifest, snr_db=(6, -4), seed=51)
                return result, seen

            report, seen = run_and_capture()
            _, repeated = run_and_capture()
            self.assertEqual([condition["snr_db"] for condition in report["conditions"]], [None, 6, -4])
            for index in range(0, len(seen), 2):
                self.assertIs(seen[index], seen[index + 1])
                np.testing.assert_array_equal(seen[index], repeated[index])
            for index in (0, 6):
                clean = seen[index]
                for offset, snr in ((2, 6), (4, -4)):
                    perturbation = seen[index + offset] - clean
                    measured_snr = 10 * np.log10(np.mean(clean**2) / np.mean(perturbation**2))
                    self.assertAlmostEqual(measured_snr, snr)
            for condition in report["conditions"]:
                for row in condition["utterances"]:
                    self.assertGreater(row["audio"]["inference_ms"], 0)
                    self.assertGreater(row["av"]["inference_ms"], 0)

    def test_manifest_rejects_recording_reuse_and_unseen_test_commands(self):
        with tempfile.TemporaryDirectory() as directory:
            manifest = make_fixture(Path(directory))
            content = manifest.read_text(encoding="utf-8")
            with self.subTest("audio reuse"):
                manifest.write_text(content.replace("test_wave.wav", "train_wave.wav"), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "reuses audio recording"):
                    run_benchmark(manifest)
            with self.subTest("crop reuse"):
                manifest.write_text(content.replace("test_wave_crops", "train_wave_crops"), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "reuses mouth crop directory"):
                    run_benchmark(manifest)
            with self.subTest("unseen command"):
                manifest.write_text(content.replace("test,wave,", "test,turn,"), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "test commands absent from training: turn"):
                    run_benchmark(manifest)

    def test_invalid_crop_index_and_absent_visual_class_are_reported(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = make_fixture(root)
            recognizer = CommandRecognizer.from_manifest(manifest)
            crops = root / "test_wave_crops"
            (crops / "frames.csv").write_text("timestamp_ms,crop\n0,missing.png\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "cannot read crop"):
                recognizer.predict(root / "test_wave.wav", crops)

            (root / "train_wave_crops" / "frames.csv").write_text("timestamp_ms,crop\n0,\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "No valid training mouth crops for: wave"):
                CommandRecognizer.from_manifest(manifest)


if __name__ == "__main__":
    unittest.main()
