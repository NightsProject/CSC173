# Piano Vision: Silent Full-Keyboard Transcription

**CSC173 Intelligent Systems Final Project**  
*Mindanao State University – Iligan Institute of Technology*  
**Student:** Bobeth Jr. B. Maghuyop, 2023-0246  
**Semester:** AY 2026–2027, First Semester  
[![Python](https://img.shields.io/badge/Python-3.11--3.12-blue)](https://python.org) [![PyTorch](https://img.shields.io/badge/PyTorch-2.6--2.7-orange)](https://pytorch.org)

## Abstract

Piano Vision investigates whether a silent overhead view of an entire 88-key piano can be converted into note events and an editable score on an Android phone. The project uses standard PianoVAM recordings with timestamped key annotations and keyboard corner metadata. A local Python pipeline downloads reusable sources, rectifies each keyboard to a 624 × 80 grayscale image, and prepares recording-level train, validation, and test caches at 30 sampled frames per second. A compact PyTorch network predicts the pressed state of all 88 keys from either one frame or a causal three-frame window. An optional variant also receives a vector of fingertip-to-key proximity hints derived from MediaPipe hand landmarks. The Android app runs a three-frame ONNX export on the live camera, draws key and hand overlays, records detected events, and exports JSON or MusicXML. On nine held-out test recordings sampled for up to 60 seconds each, the best tested configuration, three frames with hand hints, reached **0.734 note-onset F1** at a ±100 ms tolerance. This is an offline test result; the live app has not yet been scored against synchronized ground truth. A phone recording shows about 30 camera FPS but does not establish hand-detection or completed transcription FPS.

## Table of Contents

- [Introduction](#introduction)
- [Related Work](#related-work)
- [Methodology](#methodology)
- [Experiments & Results](#experiments--results)
- [Discussion](#discussion)
- [Ethical Considerations](#ethical-considerations)
- [Conclusion](#conclusion)
- [Installation](#installation)
- [References](#references)

## Introduction

### Problem Statement

Audio transcription cannot recover notes from a performance whose audio is absent or unusable. A top-down video can show the full keyboard, but a vision model must distinguish a press from a hovering fingertip, a shadow, or an occluded key while also tracking simultaneous notes. Piano Vision addresses this with a whole-keyboard model and a live Android interface for an 88-key piano.

### Objectives

1. Align the complete A0–C8 keyboard and predict the pressed state of MIDI pitches 21–108 without audio.
2. Compare one-frame and causal three-frame models, with and without fingertip guidance, using recording-separated held-out onset F1.
3. Run a three-frame model in a live Android camera app, display key and hand overlays, and record note events.
4. Export raw event JSON and editable MusicXML, and measure camera, hand-tracking, and completed-processing rates separately.

[Watch the presentation + demo](https://youtu.be/6Gi7OL9IWQs) or the [standalone Android live-camera recording](https://drive.google.com/file/d/1VVebMFJetGteDB_Yo2DiW9zm1OqLzs1I/view?usp=drivesdk). See the [project proposal](proposal.md) and [progress report](progress.md).

## Related Work

[PianoVAM][1] supplies synchronized overhead video, note timing, hand landmarks, and metadata for piano-performance research. [V2N][2] studies visual piano transcription from top-view video and predicts a richer set of note attributes. Piano Vision uses PianoVAM for a narrower comparison of 88-key press states and fingertip hints, then connects its three-frame export to a live Android recording and MusicXML workflow. The held-out results below compare only this project's four configurations, not V2N's results.

## Methodology

### Dataset

The pipeline selects standard PianoVAM `train` and `ext-train` recordings for training, with the canonical `valid` and `test` recordings kept separate. Special blurry and four-hands recordings are excluded. The recorded experiment used **81 train, 9 validation, and 9 test recordings**, sampling up to **60 seconds per recording at 30 fps** for **175,959 frames**. The source files include MP4 video, TSV note labels, optional hand landmarks, and four keyboard corner points in metadata.

[`scripts/prepare_dataset.py`](scripts/prepare_dataset.py) can select a count per split, a duration per recording, and a sample FPS. It skips valid downloaded sources, rectifies the full keyboard to 624 × 80 grayscale, writes the selected `manifest.json` and arrays under `PianoVision/data/`, and repairs incomplete selected caches. Labels represent 88 independent pressed/not-pressed key states. The hand-guided variant adds an 89-value fingertip vector.

### Architecture

```mermaid
flowchart TD
    A["Overhead piano frame"] --> B["Four-corner keyboard rectification"]
    B --> C["One or three grayscale frames"]
    C --> D["Shared key-state network"]
    D --> E["88 key logits"]
    F["Optional fingertip landmarks"] --> D
    E --> G["On/off note decoder"]
    G --> H["Live overlay and JSON or MusicXML"]
```

The compact PyTorch network samples two local 3 × 3 feature regions per key and returns 88 logits in one pass. The causal three-frame model reads the current and two preceding frames; it never uses future video. The hand-guided model accepts an additional `fingertips [batch,89]` input. Android accepts only the **three-frame** visual or hand-guided ONNX exports: `frames [1,3,80,624]`, optional `fingertips [1,89]`, and `logits [1,88]`. MediaPipe detects hands on the phone's CPU; ONNX inference uses a selectable backend. The APK contains the hand-landmarker task but no trained key-model weights.

### Hyperparameters

| Parameter | Local pipeline default |
| --- | ---: |
| Training batch size | 16 |
| Learning rate | 0.001 |
| Optimizer | AdamW |
| Epoch limit | None; validation onset-F1 early stopping |
| Patience / minimum improvement | 3 / 0.005 |
| Seed | 42 |
| Positive-key loss weight | Computed from selected training labels, capped at 8 |

These are code defaults, not a claim that every reported run used the same batch size. Thresholds are chosen on validation after fitting and applied unchanged to the test set. The [training guide](docs/training-guide.md) explains the data shapes, loss, event matching, checkpoint handling, and ONNX parity checks.

### Training Code Snippet

From the `final-project/` directory, use the local `uv` pipeline:

```bash
uv run --project training --extra prepare python scripts/prepare_dataset.py \
  --mode cache --hands --train 30 --valid 5 --test 5 --fps 30 --seconds 120
uv sync --project training --extra cu126
uv run --project training --extra cu126 python training/run.py \
  --data PianoVision/data --output PianoVision/models --hands --windows 3 --fresh
```

The counts and duration above are an example, not the 99-recording experiment. Omit counts and `--seconds` for all standard recordings at full length. Use `--extra cpu --device cpu` for CPU-only training, omit `--hands` for the visual baseline, and omit `--fresh` to resume a compatible checkpoint. Android-compatible export requires a 30 fps cache.

## Experiments & Results

### Metrics

The held-out test set contains nine recordings not used for fitting. Onset matching requires the same pitch within ±100 ms; validation selects the on/off thresholds. Nineteen pitches were absent from the test excerpts, so pitch coverage is **69/88** for every row.

| Model | Test onset precision | Recall | F1 (±100 ms) | Mean duration error |
| --- | ---: | ---: | ---: | ---: |
| One frame, visual | 0.771 | 0.686 | 0.726 | 51 ms |
| Three frames, visual | 0.753 | 0.671 | 0.710 | 57 ms |
| One frame, hand-guided | 0.727 | 0.734 | 0.731 | 60 ms |
| **Three frames, hand-guided** | **0.773** | 0.698 | **0.734** | 65 ms |

The run writes `PianoVision/models/metrics.json`, `loss_curves.png`, and `cache_audit.png` locally. They are not included in this repository. These offline figures do not measure live-phone accuracy or speed; the 0.75 onset-F1 project target was not met on this selection.

### Presentation + Demo

[Watch the project presentation + demo](https://youtu.be/6Gi7OL9IWQs).

[Android screen recording, 2 min 27 s](https://drive.google.com/file/d/1VVebMFJetGteDB_Yo2DiW9zm1OqLzs1I/view?usp=drivesdk): live camera, calibration, two hand skeletons, key overlays, recording, and left/right note timeline. It shows about 30 **camera** FPS, without a hand-FPS or processed-FPS report. The [offline replay utility](docs/demo.md) renders a separate labeled visualization from a PianoVAM MP4; it is not an APK recording.

## Discussion

The hand hint raised three-frame test onset F1 from **0.710 to 0.734** in this run. The two hand-guided models differ by only **0.003 F1**, which is too small on nine test excerpts to establish that three frames are consistently better. Missing test pitches, occlusion, glare, blur, uncertain corner alignment, and hand-tracking gaps limit the conclusions. Android briefly retains a visible skeleton across a missed detection, but that does not increase the detector's actual frame rate. Phone hand FPS, completed-processing FPS, latency, and note accuracy still need measurements on the same build and filmed performance.

## Ethical Considerations

The app requests camera access but does not request microphone access. Its live view may contain a player or a room, so demonstrations should use footage with permission. PianoVAM is distributed under **CC BY-NC 4.0**; the source videos, cache, and trained model files are not committed here. The 60-second test excerpts omit 19 pitches, so the measured score must not be presented as verified performance across all 88 pitches.

## Conclusion

The current system prepares reusable PianoVAM caches, trains and verifies local ONNX models, and transcribes a live 88-key keyboard into note events and editable MusicXML. The highest held-out onset F1 among the four reported models is **0.734**. The next evaluation is to export phone measurements and compare the phone's predicted events with aligned ground truth from the same performance.

## Installation

1. Clone the course repository and enter `final-project/`:

   ```bash
   git clone https://github.com/NightsProject/CSC173.git
   cd CSC173/final-project
   ```

2. Install [uv](https://docs.astral.sh/uv/) and Python 3.11 or 3.12. List available recordings, then prepare the local cache with the command in [Training Code Snippet](#training-code-snippet). Existing valid source files are reused. The [training guide](docs/training-guide.md) covers CPU, CUDA, and cache repair.
3. Train and export the ONNX model and matching JSON. Transfer `keynet_3.onnx` with `keynet_3.json`, or `keynet_hands_3.onnx` with `keynet_hands_3.json`, to the phone.
4. Open `android/` in Android Studio with JDK 17 and Android SDK 35; install on an Android 8+ device with a rear camera. Import the ONNX model in **Models**, then its matching JSON in **Settings**. Frame the complete keyboard and choose **Auto align** or mark LT → RT → RB → LB. Press **Record**, play, **Stop**, and export JSON or MusicXML. See the [Android guide](docs/android.md).

## References

[1]: https://huggingface.co/datasets/PianoVAM/PianoVAM_v1 "PianoVAM v1.2 dataset; Kim et al., ISMIR 2025"
[2]: https://arxiv.org/abs/2608.03419 "Kim et al., Multi-Task Multi-Frame Visual Piano Transcription, 2026"
