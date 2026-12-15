# Piano Vision

**CSC173 Deep Computer Vision Final Project** · MSU-Iligan Institute of Technology  
**Student:** Bobeth Jr. B. Maghuyop (2023-0246) · AY 2026–2027, First Semester

Piano Vision transcribes a silent overhead view of an **88-key A0–C8 keyboard**. The Android app uses the live rear camera, aligns the keyboard, highlights detected keys, shows hand skeletons and a left/right/unknown note timeline, records note events, and exports raw JSON or an editable MusicXML score. It does not use the microphone, import video, or capture the screen.

[Project proposal](docs/proposal.md) · [Progress and results](docs/progress.md) · [Android guide](docs/android.md) · [Training guide](docs/training-guide.md)

## What is implemented

- **Dataset preparation:** [`scripts/prepare_dataset.py`](scripts/prepare_dataset.py) downloads standard PianoVAM videos, TSV note labels, keyboard corners from metadata, and optionally hand landmarks. It skips existing source files and can build or repair a local prepared cache. Recording counts, seconds per recording, and sample FPS are configurable. Special blurry and four-hands recordings are excluded; canonical train, validation, and test splits remain separate.
- **Local training:** [`training/run.py`](training/run.py) uses a prepared `PianoVision/data/` cache directly. It auto-selects CUDA when available, trains one- and three-frame whole-keyboard models with validation onset-F1 early stopping, selects decoding thresholds on validation, evaluates held-out test recordings, and verifies exported ONNX against PyTorch. `--hands` trains a separate model with 89 fingertip hints. Training and evaluation run through the local `uv` project in `training/`.
- **Android:** [`android/`](android/) accepts **three-frame** visual or hand-guided ONNX models plus their matching settings JSON. It rectifies the keyboard to **624 × 80** grayscale pixels, tracks up to two hands with CPU MediaPipe, and displays measured camera, hand, and processed FPS. The full-screen camera has translucent controls and an independently toggleable note timeline. Model management supports import, selection, replacement, renaming, and deletion.
- **Demo:** [`demo/replay.py`](demo/replay.py) can render an explicitly labeled offline replay from a PianoVAM MP4 and exported model. It is a Python visualization, not an APK recording.

The APK includes the hand-landmarker task but **does not include trained key-model weights**. The data cache, MP4s, ONNX weights, and APK binaries are not committed here.

## Prepare the local dataset

From the **`final-project/`** directory, install [uv](https://docs.astral.sh/uv/) and use Python 3.11 or 3.12:

```bash
uv run --project training --extra prepare python scripts/prepare_dataset.py --list-only
uv run --project training --extra prepare python scripts/prepare_dataset.py \
  --mode cache --hands --train 30 --valid 5 --test 5 --fps 30 --seconds 120
```

The command above is an example subset. Omit a split count to select all standard recordings for that split, and omit `--seconds` to process whole recordings. Use `--mode sources` to download only source MP4, TSV, metadata, and optional hand landmarks. `--mode cache` prepares `PianoVision/data/manifest.json` and per-recording arrays; it reuses matching source files and caches. Run `--repair-existing --hands` to check and rebuild incomplete selected recordings without downloading valid sources again.

See the [training quick start](docs/training.md) for cache structure, CPU setup, and resume behavior.

## Train and export

For a compatible NVIDIA GPU, run from `final-project/`:

```bash
uv sync --project training --extra cu126
uv run --project training --extra cu126 python training/run.py \
  --data PianoVision/data --output PianoVision/models --hands --windows 3 --fresh
```

Use `--extra cpu --device cpu` on a CPU-only computer. Omit `--hands` for the visual-only model. Omit `--windows 3` to compare the one- and three-frame training variants. The app loads **three-frame** models only; the one-frame exports are for offline comparison. Remove `--fresh` to resume a compatible checkpoint. An Android-compatible export requires a **30 fps prepared cache**; `--skip-export` permits experiments at other rates.

Import `PianoVision/models/keynet_hands_3.onnx` and `keynet_hands_3.json` into the app for the guided model, or `keynet_3.onnx` and `keynet_3.json` for the visual model. The JSON stores the selected on/off thresholds; importing only the ONNX file uses generic defaults. The training run also writes `metrics.json` and plots. See the [local training guide](docs/training-guide.md) for data shapes, loss, event matching, checkpoints, and export checks.

## Use the Android app

Open `android/` in Android Studio with JDK 17 and Android SDK 35; install the app on an Android 8+ device with a rear camera. Import a compatible model and its matching JSON in **Models** and **Settings**. Frame the whole keyboard, use **Auto align** or mark its four image corners in LT → RT → RB → LB order, then play. **Record** and **Stop** delimit saved events. Export JSON or set BPM and meter and export MusicXML.

The app shows **camera**, **hand**, and **completed processing** FPS separately; it does not force a capture rate. Hand detection runs on CPU even if ONNX uses another backend. The current phone demo shows about 30 *camera* FPS, which does not establish hand or transcription throughput. See the [Android guide](docs/android.md) for controls, model contract, measurement export, and troubleshooting.

## Demo and measured results

[Watch the 2 min 27 s Android live-camera recording](https://drive.google.com/file/d/1VVebMFJetGteDB_Yo2DiW9zm1OqLzs1I/view?usp=drivesdk). It shows calibration, two hand skeletons, key highlights, recording, and the note timeline. The separate [offline replay instructions](docs/demo.md) explain how to render a PianoVAM clip without the app.

On the selected 60-second-per-recording cache, the **three-frame hand-guided** model reached **0.734 held-out test onset F1** at ±100 ms; the **single-frame visual** model reached **0.726**. These are offline results with validation-selected thresholds and are not measurements of on-device note accuracy. The complete four-model comparison, pitch coverage, and evaluation limits are in [progress.md](docs/progress.md). Android hand and processed FPS still require a measurement report from the target phone.

Dataset: [PianoVAM v1.2](https://huggingface.co/datasets/PianoVAM/PianoVAM_v1), Kim et al., ISMIR 2025, **CC BY-NC 4.0**. Source videos and derived models require rights appropriate to their use.
