# OpenCV Multimodal Speech Demo

Compare audio-only and audio-visual recognition of three spoken commands: **wave**, **nod**, and **turn**. OpenCV extracts timestamped mouth crops, a small classifier tests the value of the visual input, and a local OSC bridge sends predicted commands to Unreal Engine.

![Audio-visual command pipeline from a recorded utterance through audio and OpenCV features, command classification, and OSC to a planned MetaHuman animation.](docs/figures/command-pipeline.png)

## Setup

Use Python 3.12 and [uv](https://docs.astral.sh/uv/). FFmpeg is needed to extract WAV audio from recordings.

```sh
uv sync --locked
mkdir -p models
curl -fL https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task \
  -o models/face_landmarker.task
```

Run the commands below from the repository root. The detector comes from [MediaPipe Face Landmarker](https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker?tab=Python).

## 1. Track the mouth with OpenCV

Preview the tracker with your webcam. Capture runs for 10 seconds by default. Change the duration with `--seconds` or stop with Q, Esc, or Ctrl-C.

```sh
uv run python -m speech_demo.vision --camera 0 --output runs/camera --preview
```

For the classifier, record one spoken command per video with synchronized audio. Keep your mouth in view and leave a similar amount of silence at the start and end of each clip. Prepare each clip separately. The following example assumes you recorded `data/wave-01.mp4`.

```sh
uv run python -m speech_demo.vision --video data/wave-01.mp4 --output data/wave-01-crops
ffmpeg -i data/wave-01.mp4 -vn -ac 1 -ar 16000 -c:a pcm_s16le data/wave-01.wav
```

The crop directory contains grayscale PNGs and a `frames.csv` index. Each row records a timestamp in milliseconds and a relative crop path. An empty path marks a frame where the tracker missed the mouth. For video files, timestamps come from OpenCV playback positions, with a frame-rate fallback. Choose a new output folder for each run. The webcam mode saves crops and the index. Use a video with an audio track for paired samples.

## 2. Compare audio and audio-visual accuracy

![Paired experiment comparing command accuracy and inference time on the same held-out clips in clean and noisy audio conditions.](docs/figures/paired-evaluation.png)

Create `data/manifest.csv` with one row per utterance. Paths are relative to the manifest. This example shows two commands and the smallest split layout. Record multiple train and test clips for each command, including `turn` for the full demo.

```csv
split,command,audio,crops
train,wave,wave-01.wav,wave-01-crops
train,nod,nod-01.wav,nod-01-crops
test,wave,wave-02.wav,wave-02-crops
test,nod,nod-02.wav,nod-02-crops
```

```sh
uv run python -m speech_demo.benchmark --manifest data/manifest.csv --snr 10 --snr 0 --snr -5
```

The baseline scores each utterance against per-command averages in log-mel audio and low-resolution mouth features. Audio-visual mode averages the two normalized distances. Each training command needs at least one clip with valid crops. Audio-visual mode falls back to the audio prediction when a test clip has no valid crops, and the report counts those fallbacks.

The benchmark compares both modes on the same held-out clips and the same seeded Gaussian audio noise. It includes a clean condition and reports classification accuracy and inference time per condition as JSON. The reported time covers feature extraction and scoring on decoded inputs. Recording, crop extraction, disk reads, training, and Unreal animation are outside that interval.

Keep sessions separate between training and test. For a speaker-independent experiment, hold out entire speakers. Record enough clips per class to report the test count alongside accuracy. Use recordings from consenting participants and keep raw audio, video, and crops local. The benchmark starts from your recordings and includes no human accuracy figures.

## 3. Trigger a MetaHuman animation over OSC

1. Add a MetaHuman and your wave, nod, and turn animations to an Unreal Engine project. Enable the **OSC (Open Sound Control)** plugin and restart the editor if prompted.
2. In a Blueprint Actor placed in the level, use **Create OSCServer** on **BeginPlay**. Set the receive address to `127.0.0.1`, the port to `9000`, and enable **Start Listening**. Store the returned server in a variable.
3. Bind the server's OSC message event. Read the message address using **Get OSC Message Address**, then **Convert OSC Address To String**. For `/speech/command`, use **Get OSC Message String at Index** at index `0` and switch on the resulting string. Route each case to its corresponding animation on the MetaHuman. Start with a **Print String** per case to verify the routing in Play mode.

See [Epic’s OSC plugin overview](https://dev.epicgames.com/documentation/unreal-engine/osc-plugin-overview-for-unreal-engine) and [Create OSCServer Blueprint reference](https://dev.epicgames.com/documentation/unreal-engine/BlueprintAPI/Audio/OSC/CreateOSCServer).

Send a manual test event while Unreal is in Play mode.

```sh
uv run python -m speech_demo.unreal --command wave
```

Or classify one held-out WAV and mouth-crop sequence and send the predicted command.

```sh
uv run python -m speech_demo.unreal --manifest data/manifest.csv \
  --audio data/wave-02.wav --crops data/wave-02-crops
```

The bridge accepts pre-segmented utterances. The automated test verifies receipt of the OSC packet on loopback. The Blueprint and animation hookup need to be exercised in Unreal.

## Tests

```sh
uv run python -m unittest discover -s tests
```

## Related work

The earlier [Multimodal Speech Emotion Recognition project](https://github.com/maindevhoon/Multimodal-Speech-Emotion-Recognition) uses acoustic and transcript features to classify emotions. This project uses audio and mouth video to classify a small command vocabulary.
