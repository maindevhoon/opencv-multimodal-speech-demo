"""Compare closed-set command recognition on paired audio and mouth crops."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import wave
from collections.abc import Iterator
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from time import perf_counter_ns
from typing import Literal

import cv2
import numpy as np
from numpy.typing import NDArray

COMMANDS = frozenset({"wave", "nod", "turn"})
TIME_STEPS = 8
MEL_BANDS = 24
MOUTH_SIZE = (12, 8)
LATENCY_SCOPE = (
    "Per-utterance wall time in milliseconds for feature extraction and command scoring "
    "from decoded inputs. Excludes file I/O, image decoding, noise generation, and training."
)

FloatArray = NDArray[np.float64]
Mode = Literal["audio", "av"]


@dataclass(frozen=True)
class _Recording:
    split: str
    command: str
    audio: Path
    crops: Path | None


@dataclass(frozen=True)
class _MouthFrames:
    images: list[NDArray[np.uint8]]
    timestamps: FloatArray
    start_ms: float
    end_ms: float


def _csv_rows(path: Path, columns: tuple[str, ...]) -> Iterator[tuple[int, dict[str, str]]]:
    try:
        with path.open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle, strict=True)
            fields = reader.fieldnames or []
            if len(set(fields)) != len(fields) or not set(columns).issubset(fields):
                raise ValueError(f"{path} requires CSV columns {', '.join(columns)}")
            for row in reader:
                if None in row or any(row[column] is None for column in columns):
                    raise ValueError(f"{path}:{reader.line_num} has an invalid number of fields")
                yield reader.line_num, {column: row[column].strip() for column in columns}
    except (OSError, UnicodeError, csv.Error) as exc:
        raise ValueError(f"Cannot read CSV {path}: {exc}") from exc


def _read_manifest(path: Path) -> list[_Recording]:
    recordings = []
    used_audio = set()
    used_crops = set()
    for line, row in _csv_rows(path, ("split", "command", "audio", "crops")):
        split, command = row["split"], row["command"]
        if split not in {"train", "test"}:
            raise ValueError(f"{path}:{line} split must be train or test")
        if command not in COMMANDS:
            raise ValueError(f"{path}:{line} command must be wave, nod, or turn")
        if not row["audio"]:
            raise ValueError(f"{path}:{line} audio path is required")
        audio = (path.parent / row["audio"]).resolve()
        crops = (path.parent / row["crops"]).resolve() if row["crops"] else None
        if audio in used_audio:
            raise ValueError(f"{path}:{line} reuses audio recording {audio}")
        if crops in used_crops:
            raise ValueError(f"{path}:{line} reuses mouth crop directory {crops}")
        used_audio.add(audio)
        if crops is not None:
            used_crops.add(crops)
        recordings.append(_Recording(split, command, audio, crops))

    train_commands = {recording.command for recording in recordings if recording.split == "train"}
    test_commands = {recording.command for recording in recordings if recording.split == "test"}
    if len(train_commands) < 2:
        raise ValueError(f"{path} requires at least two training commands")
    if test_commands - train_commands:
        unknown = ", ".join(sorted(test_commands - train_commands))
        raise ValueError(f"{path} has test commands absent from training: {unknown}")
    return recordings


def _read_wav(path: Path) -> tuple[FloatArray, int]:
    try:
        with wave.open(str(path), "rb") as wav:
            if (wav.getnchannels(), wav.getsampwidth(), wav.getcomptype()) != (1, 2, "NONE"):
                raise ValueError(f"{path} must be a mono 16-bit PCM WAV")
            sample_rate = wav.getframerate()
            frame_count = wav.getnframes()
            data = wav.readframes(frame_count)
    except (OSError, EOFError, wave.Error) as exc:
        raise ValueError(f"Cannot read WAV {path}: {exc}") from exc
    if sample_rate < 8000:
        raise ValueError(f"{path} requires a sample rate of at least 8000 Hz")
    if frame_count <= 0 or len(data) != 2 * frame_count:
        raise ValueError(f"{path} has empty or truncated WAV audio")
    samples = np.frombuffer(data, dtype=np.int16).astype(np.float64) / 32768.0
    return samples, sample_rate


def _read_mouth_frames(directory: Path | None) -> _MouthFrames | None:
    if directory is None:
        return None
    directory = directory.resolve()
    csv_path = directory / "frames.csv"
    images = []
    timestamps = []
    start = None
    previous = 0.0
    for line, row in _csv_rows(csv_path, ("timestamp_ms", "crop")):
        try:
            timestamp = float(row["timestamp_ms"])
        except ValueError as exc:
            raise ValueError(f"{csv_path}:{line} has an invalid timestamp") from exc
        if not math.isfinite(timestamp) or timestamp < previous:
            raise ValueError(f"{csv_path}:{line} timestamps must be finite and nondecreasing from zero")
        if start is None:
            start = timestamp
        previous = timestamp
        if not row["crop"]:
            continue
        relative = Path(row["crop"])
        crop = (directory / relative).resolve()
        if relative.is_absolute() or not crop.is_relative_to(directory):
            raise ValueError(f"{csv_path}:{line} crop must be relative to {directory}")
        if not crop.is_file():
            raise ValueError(f"{csv_path}:{line} cannot read crop {crop}")
        try:
            image = cv2.imread(str(crop), cv2.IMREAD_GRAYSCALE)
        except cv2.error as exc:
            raise ValueError(f"{csv_path}:{line} cannot decode crop {crop}") from exc
        if image is None or not image.size:
            raise ValueError(f"{csv_path}:{line} cannot decode crop {crop}")
        images.append(image)
        timestamps.append(timestamp)
    if not images:
        return None
    assert start is not None
    return _MouthFrames(images, np.asarray(timestamps), start, previous)


@lru_cache(maxsize=8)
def _spectral_analysis(sample_rate: int) -> tuple[int, FloatArray, FloatArray]:
    window_size = round(sample_rate * 0.025)
    fft_size = 1 << (window_size - 1).bit_length()
    frequencies = np.fft.rfftfreq(fft_size, d=1 / sample_rate)[:, None]
    mel_bounds = 2595 * np.log10(1 + np.array([60, 3800]) / 700)
    mel_points = np.linspace(*mel_bounds, MEL_BANDS + 2)
    edges = 700 * (10 ** (mel_points / 2595) - 1)
    lower, center, upper = edges[:-2], edges[1:-1], edges[2:]
    rising = (frequencies - lower) / (center - lower)
    falling = (upper - frequencies) / (upper - center)
    filters = np.maximum(0, np.minimum(rising, falling))
    return fft_size, np.hanning(window_size), filters


def _audio_features(samples: FloatArray, sample_rate: int) -> FloatArray:
    fft_size, window, filters = _spectral_analysis(sample_rate)
    hop = round(sample_rate * 0.010)
    samples = samples - samples.mean()
    remainder = (samples.size - window.size) % hop
    padding = max(window.size - samples.size, (hop - remainder) % hop)
    padded = np.pad(samples, (0, padding))
    frames = np.lib.stride_tricks.sliding_window_view(padded, window.size)[::hop]
    power = np.abs(np.fft.rfft(frames * window, n=fft_size, axis=1)) ** 2
    mel = power @ filters
    mel /= max(float(mel.max()), np.finfo(np.float64).tiny)
    log_mel = np.log10(np.maximum(mel, 1e-6))
    # Average neighboring frames in equally spaced portions of the utterance.
    bins = np.array_split(log_mel, min(TIME_STEPS, len(log_mel)))
    pooled = np.stack([part.mean(axis=0) for part in bins])
    if len(pooled) < TIME_STEPS:
        indices = np.rint(np.linspace(0, len(pooled) - 1, TIME_STEPS)).astype(int)
        pooled = pooled[indices]
    return pooled.ravel()


def _visual_features(mouth: _MouthFrames) -> FloatArray:
    images = np.stack([
        cv2.resize(image, MOUTH_SIZE, interpolation=cv2.INTER_AREA).ravel()
        for image in mouth.images
    ]).astype(np.float64) / 255.0
    images -= images.mean(axis=1, keepdims=True)
    # Interpolate across missed crops. Hold the nearest observed crop at each end.
    # If timestamps repeat, use the first observation at that instant.
    times, indices = np.unique(mouth.timestamps, return_index=True)
    images = images[indices]
    targets = np.linspace(mouth.start_ms, mouth.end_ms, TIME_STEPS)
    pooled = np.column_stack([
        np.interp(targets, times, pixel) for pixel in images.T
    ])
    return pooled.ravel()


@dataclass(frozen=True)
class _Centroids:
    means: FloatArray
    scale: float

    @classmethod
    def fit(cls, features: list[list[FloatArray]]) -> _Centroids:
        means = np.stack([np.mean(group, axis=0) for group in features])
        # Use a modality-wide scale so nearly constant features cannot dominate.
        scale = max(float(np.sqrt(np.var(np.concatenate(features), axis=0).mean())), 1e-2)
        return cls(means, scale)

    def distances(self, features: FloatArray) -> FloatArray:
        return np.mean(((self.means - features) / self.scale) ** 2, axis=1)


@dataclass(frozen=True)
class CommandRecognizer:
    """Nearest-centroid recognizer trained on the manifest's train split."""

    commands: tuple[str, ...]
    _audio: _Centroids
    _visual: _Centroids

    @classmethod
    def from_manifest(cls, path: str | Path) -> CommandRecognizer:
        """Train from clean, labeled WAV recordings and their mouth crops."""
        return cls._fit(_read_manifest(Path(path)))

    @classmethod
    def _fit(cls, recordings: list[_Recording]) -> CommandRecognizer:
        training = [recording for recording in recordings if recording.split == "train"]
        commands = tuple(sorted({recording.command for recording in training}))
        audio = {command: [] for command in commands}
        visual = {command: [] for command in commands}
        for recording in training:
            samples, sample_rate = _read_wav(recording.audio)
            audio[recording.command].append(_audio_features(samples, sample_rate))
            mouth = _read_mouth_frames(recording.crops)
            if mouth is not None:
                visual[recording.command].append(_visual_features(mouth))
        missing = [command for command in commands if not visual[command]]
        if missing:
            raise ValueError(f"No valid training mouth crops for: {', '.join(missing)}")
        return cls(commands, _Centroids.fit(list(audio.values())), _Centroids.fit(list(visual.values())))

    def predict(
        self,
        audio_path: str | Path,
        crops_dir: str | Path | None = None,
        *,
        mode: Mode = "av",
    ) -> str:
        """Predict one segmented utterance. AV falls back when all mouth crops are absent."""
        if mode not in {"audio", "av"}:
            raise ValueError("mode must be audio or av")
        samples, sample_rate = _read_wav(Path(audio_path))
        mouth = _read_mouth_frames(Path(crops_dir)) if mode == "av" and crops_dir else None
        return self._predict_samples(samples, sample_rate, mouth)

    def _predict_samples(
        self, samples: FloatArray, sample_rate: int, mouth: _MouthFrames | None
    ) -> str:
        distances = self._audio.distances(_audio_features(samples, sample_rate))
        if mouth is not None:
            visual_distances = self._visual.distances(_visual_features(mouth))
            distances = (distances + visual_distances) / 2
        return self.commands[int(np.argmin(distances))]


def _noise_at_snr(samples: FloatArray, noise: FloatArray, snr_db: float) -> FloatArray:
    signal_rms = float(np.sqrt(np.mean(samples**2)))
    noise_rms = float(np.sqrt(np.mean(noise**2)))
    if signal_rms == 0:
        raise ValueError("Cannot add noise at a defined SNR to entirely silent audio")
    return samples + noise * (signal_rms / noise_rms * 10 ** (-snr_db / 20))


def _timed_prediction(
    recognizer: CommandRecognizer,
    samples: FloatArray,
    sample_rate: int,
    mouth: _MouthFrames | None,
) -> dict:
    start = perf_counter_ns()
    prediction = recognizer._predict_samples(samples, sample_rate, mouth)
    inference_ms = (perf_counter_ns() - start) / 1_000_000
    return {"prediction": prediction, "inference_ms": inference_ms}


def _summarize(utterances: list[dict], mode: Mode) -> dict:
    correct = sum(row[mode]["prediction"] == row["command"] for row in utterances)
    return {
        "correct": correct,
        "accuracy": correct / len(utterances),
        "mean_inference_ms": sum(row[mode]["inference_ms"] for row in utterances) / len(utterances),
    }


def run_benchmark(
    manifest: str | Path, *, snr_db: tuple[float, ...] = (), seed: int = 0
) -> dict:
    """Evaluate both modes on clean and seeded Gaussian-noise conditions."""
    if any(not -120 <= snr <= 120 for snr in snr_db):
        raise ValueError("SNR values must be finite and between -120 and 120 dB")
    if len(set(snr_db)) != len(snr_db):
        raise ValueError("SNR values must be unique")
    if seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    manifest = Path(manifest).resolve()
    recordings = _read_manifest(manifest)
    held_out = [recording for recording in recordings if recording.split == "test"]
    if not held_out:
        raise ValueError(f"{manifest} requires held-out test recordings")
    recognizer = CommandRecognizer._fit(recordings)
    rng = np.random.default_rng(seed)
    conditions = {snr: [] for snr in (None, *snr_db)}

    for index, recording in enumerate(held_out):
        samples, sample_rate = _read_wav(recording.audio)
        mouth = _read_mouth_frames(recording.crops)
        gaussian = rng.standard_normal(samples.size) if snr_db else None
        if gaussian is not None and not samples.any():
            raise ValueError(f"{recording.audio} is silent and has no defined SNR")
        for condition_index, (snr, utterances) in enumerate(conditions.items()):
            observed = samples if snr is None else _noise_at_snr(samples, gaussian, snr)
            row = {
                "audio_path": os.path.relpath(recording.audio, manifest.parent),
                "command": recording.command,
                "valid_crops": len(mouth.images) if mouth is not None else 0,
            }
            modes: tuple[Mode, Mode] = ("audio", "av")
            # Alternate which mode runs first to balance cache and warm-up effects.
            if (index + condition_index) % 2:
                modes = ("av", "audio")
            for mode in modes:
                row[mode] = _timed_prediction(recognizer, observed, sample_rate, mouth if mode == "av" else None)
            utterances.append(row)

    return {
        "commands": recognizer.commands,
        "training_utterances": len(recordings) - len(held_out),
        "test_utterances": len(held_out),
        "seed": seed,
        "latency_scope": LATENCY_SCOPE,
        "conditions": [
            {
                "snr_db": snr,
                "audio": _summarize(utterances, "audio"),
                "av": {
                    **_summarize(utterances, "av"),
                    "audio_fallbacks": sum(row["valid_crops"] == 0 for row in utterances),
                },
                "utterances": utterances,
            }
            for snr, utterances in conditions.items()
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True, help="CSV with train and test recordings")
    parser.add_argument(
        "--snr", type=float, action="append", default=[], metavar="DB",
        help="add a Gaussian-noise condition at this SNR (repeatable, clean is always included)",
    )
    parser.add_argument("--seed", type=int, default=0, help="seed for Gaussian noise (default: 0)")
    args = parser.parse_args()
    try:
        report = run_benchmark(args.manifest, snr_db=tuple(args.snr), seed=args.seed)
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
