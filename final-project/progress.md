# Progress Report — Piano Vision

**Course:** CSC173 Deep Computer Vision
**Student:** Bobeth Jr. B. Maghuyop (2023-0246)
**Updated:** 15 December 2026
**Course repository:** `NightsProject/CSC173/final-project`  
**Development repository:** `NightsProject/pianio-vision` (private)

> **Progress report.** The offline accuracy table preserves the 12 December results from `PianoVision/models/metrics.json`. The Android implementation and video observations below describe the newer live-camera app; they are separate measurements and do not update the held-out test F1.

---

## 1. What the project is

A silent-piano transcription system. An Android phone films the whole 88-key keyboard from above. The app straightens that view into one wide image, and a small neural network reads all 88 keys at once. It then draws the notes on screen, records when each note starts and stops, and exports the performance as an editable score (MusicXML) or as raw event data (JSON). The microphone is never used.

Two questions run side by side. The first is temporal: does a model that looks at **three frames in a row** beat one that looks at **a single frame**, when both are otherwise the same? The second is whether **hand position** helps, given as a hint rather than learned from the image.

## 2. How it works

- **One image, not 88 separate crops.** The keyboard is straightened into a single 624 × 80 picture (`training/pianovision/pipeline.py`: `MODEL_WIDTH, MODEL_HEIGHT = 624, 80`).
- **One pass gives all 88 key states.** A compact network uses two 3 × 3 feature patches per key and returns every key at once.
- **30 frames per second**, sampled from 60 fps source video. Every cache entry reports `sample_fps: 30.0` and `representation: full_keyboard_624x80_roi3x3_30fps_v2`.
- **The three-frame model only looks backwards** — the current frame and the two before it, so it can run live.
- **The hand-guided variant takes a second input.** A fingertip vector of 89 numbers, holding a proximity value for each of the 88 keys plus one presence flag, is fed alongside the frame. `KeyNet.forward()` takes `frames` and an optional `fingertips` tensor and rejects a hint whose shape is not `[batch, 89]`.

## 3. What is finished

**The Android application** (`android/app/src/main/java/com/nightsproject/pianovision/`):

- 88-key geometry, asserted in `Keyboard.kt` (`check(whiteIndex == 52 && size == 88)`).
- **Auto align**, which reports when it is uncertain, plus manual marking of four corners in the order LT → RT → RB → LB (`MainActivity.kt`).
- An overlay that labels and highlights pressed keys, a piano roll, and a MusicXML writer that rounds to the nearest sixteenth, splits treble and bass at MIDI 60, gives overlapping notes separate voices, and ties across bars.
- A model library: import, select, replace, rename and delete. Each model keeps its own thresholds.
- **Either model shape can be imported.** `PressEngine.kt` inspects the ONNX input names and accepts `frames` alone or `frames` with `fingertips`, so the visual model and the hand-guided model both load into the same build.
- **Hand detection on the phone** (`HandHints.kt`): MediaPipe finds hands and fingertips on a bounded image to keep the cost down, then produces the same 89-value representation the training pipeline uses.
- The **full-screen live rear camera** has translucent, independently toggleable controls and note timeline. Video import and screen capture modes were removed. Live transcription runs continuously; **Record** and **Stop** delimit the events saved for export.
- Hand skeletons and fingertips are color-coded by left/right hand. The detector runs on CPU, searches the calibrated keyboard and nearby playing area, and briefly holds a last visible result through an occasional miss. Its note gate expires sooner than the drawing. The on-screen camera, hand, and processed rates are measured separately.

**Speed measurement inside the app** (`Metrics.kt`): camera, hand-detection, and completed key-analysis FPS; ONNX inference and total analysis mean/p95; and JSON export of the device measurements. The same-pitch ±100 ms event matcher remains in code for offline evaluation, but the current live-camera UI does not score accuracy against a reference video.

**The data pipeline** (`scripts/prepare_dataset.py`). It lists the available recordings, then either downloads only the source videos and labels or also builds the prepared cache. Existing files are reused. It repairs a damaged cache with `--repair-existing`, which reads the manifest, compares each recording's `done.json` against it, and rebuilds only the mismatches from files already on disk. It also now writes the MediaPipe hand landmarks into the cache, so the hand-guided variant trains from the same prepared data.

**The dataset.** 99 PianoVAM recordings — **81 train, 9 validation, 9 test** — with **60 seconds sampled from each** performance at 30 fps, giving **175,959 sampled frames** and an **8.3 GB** cache. Every entry carries its own four keyboard corners and a per-pitch note count, so a missing pitch is visible before training. Splits stay per recording.

**A local training pipeline** (`training/`). It runs the same model, thresholds, matching and ONNX checks as the notebook, from the command line with `uv`. `training/pyproject.toml` defines `cpu` and `cu126` extras and declares them mutually exclusive; TorchVision wheels are pinned to match, because the MediaPipe path needs them. It writes one checkpoint per model, so a stopped run resumes; `--fresh` archives earlier outputs. Model selection uses `validation_onset_f1` with patience 3. Export runs `onnx.checker.check_model` and an `onnxruntime` session, and a parity test compares ONNX against PyTorch near the press threshold, where a small numerical difference would flip a note on or off.

**The Colab notebook** remains a separate standalone pipeline of 53 cells.

**The build pipeline.** Every push checks the notebook's JSON and cell syntax, runs preparation and training tests and Android unit tests, builds debug and release-mode test APKs, and publishes both to a private GitHub pre-release.

**Documentation and demos.** [Android app guide](android/ANDROID_GUIDE.md) covers setup, model inputs, controls, measurement and troubleshooting. [Offline replay utility](demo/README.md) uses local OpenCV DNN and MediaPipe to illustrate the model on a PianoVAM clip, clearly labeled as a Python replay. The [actual Android screen recording](https://drive.google.com/file/d/1VVebMFJetGteDB_Yo2DiW9zm1OqLzs1I/view?usp=drivesdk) lasts 2 min 27 s and shows calibration, hands, key overlays, recording and the left/right timeline. Its Drive access is currently owner-only.

## 4. Results

Held-out test, 9 recordings never used in training, thresholds chosen on the 9 validation recordings and applied unchanged. All four rows use the same 60-second cache, so the visual and hand-guided variants differ only in whether the fingertip hint is supplied.

| Model | Input | Precision | Recall | Onset F1 | Duration error | Pitches covered |
| --- | --- | --- | --- | --- | --- | --- |
| Single frame, visual only | frames | 0.771 | 0.686 | 0.726 | 51 ms | 69 / 88 |
| Three frames, visual only | frames | 0.753 | 0.671 | 0.710 | 57 ms | 69 / 88 |
| Single frame, hand-guided | frames + fingertips | 0.727 | 0.734 | 0.731 | 60 ms | 69 / 88 |
| Three frames, hand-guided | frames + fingertips | 0.773 | 0.698 | **0.734** | 65 ms | 69 / 88 |

Training detail: the visual single-frame model ran 6 epochs (best validation F1 0.643 at epoch 3) and the visual three-frame model 5 epochs (best 0.611 at epoch 2). The hand-guided models ran longer, 11 epochs with the best at epoch 8 for single frame and 13 epochs with the best at epoch 10 for three frames, and their validation F1 was 0.633 and 0.624.

**Hand hints help the temporal model and barely move the single-frame one.** Adding the fingertip vector raised three-frame F1 from 0.710 to 0.734 (+2.4 points) and single-frame from 0.726 to 0.731 (+0.5). With hands, the three-frame model becomes the best of the four, which is the first time the temporal model has won a comparison in this project.

**That reversal is small enough to be fragile.** Three-frame leads single-frame by 0.003 F1 on nine held-out recordings with 60-second samples, and it has worse recall and duration error. This small difference does not establish that three frames are consistently better.

**No model reaches the 0.75 onset-F1 target on this 60-second data.** A separate experiment with five-minute samples and the visual-only pipeline did reach 0.804 and 0.776, but it differs in data length and in pipeline, so it cannot be used to claim the hand-guided models are worse. The clean comparison is the table above.

Nineteen pitches never appear in the 60-second test recordings and are reported as unrepresented rather than scored, which is why coverage is 69 of 88 here and 80 of 88 in the longer-sample experiment.

## 5. What is measured on the phone

The new **2 min 27 s Android screen recording** shows the top bar reading approximately **30 camera FPS** during live play. Calibration, two colored hand skeletons, pressed-key overlays, the Record state, and populated left/right note lanes are visible. The recording does **not** open the device-measurement panel or include an exported measurement JSON. It therefore does not establish hand-detector FPS, completed key-analysis FPS, latency, or the 15 FPS transcription target. The video file itself is 1612 × 720; its encoded frame-rate metadata should not be treated as the app's processing rate.

An earlier phone report described **5–8 hand detections per second at a 640 × 360 hand input** and visible delay when moving between octaves. A still earlier debug build measured **4–7 processed FPS**. Those are historical observations from earlier configurations, not measurements extracted from this video or a verified speed result for the latest CPU-only build.

The current code now offers ONNX **XNNPACK, NNAPI, and CPU** choices, requests a **960 × 540** camera analysis image by default (with 640 × 360 and 1280 × 720 options), and runs MediaPipe Hands on **CPU** in video-tracking mode on a calibrated keyboard-area crop. ONNX XNNPACK is limited to two internal threads to leave CPU capacity for hand tracking. A brief visual hand hold reduces blinking, while a shorter-lived hint is used for note gating. These implementation changes still need a paired device measurement to show their actual speed or stability effect.

## 5a. What is still not finished

**No quantified on-device accuracy or post-change speed comparison.** Export the app's measurement JSON from the exact build and phone used in the screen recording, including camera, processed, and hand FPS plus ONNX and analysis latency. Repeat at 640, 480, and 320 px hand input with the same scene and light. The screen recording is a visual demonstration, not a ground-truth comparison.

## 6. How the evaluation is done

1. **Held-out accuracy on the machine.** Onset precision, recall and F1 at ±100 ms, mean note-length error, and pitch coverage, measured on the 9 test recordings that were never trained on. Thresholds are chosen on the 9 validation recordings only, then applied unchanged to test, so the test score is never tuned. Training stops on validation onset F1 — patience 3, minimum improvement 0.005.
2. **On-device speed.** Use the app's measurement panel/export on the real phone. Record the model and thresholds, camera resolution, hand-input size, ONNX backend, build type, camera FPS, hand FPS, processed FPS, and latency for each trial.
3. **On-device accuracy.** Align predicted and ground-truth timestamps for the *same* filmed performance, then run same-pitch onset matching offline. This is not implemented as an in-app live accuracy check, and no phone F1 is claimed here.

## 7. Known limits, stated up front

- Four GB of GPU memory is the machine's constraint, but not its bottleneck: measured on this card, batch 128 uses about 0.75 GB and batch 256 about 1.5 GB. The small model is what limits accuracy.
- Sixty-second samples are shorter than the performances they come from. Nineteen of the 88 pitches never appear in the test recordings at this length, which is a property of the sampling, not of the model.
- Press thresholds are selected per model and they move a lot: 0.80/0.48 for the hand-guided single-frame model against 0.90/0.72 for the hand-guided three-frame one. A 0.90 press threshold is aggressive, so some quiet presses will be missed.
- Hands are now used as an input, so the hand-guided model depends on MediaPipe finding the hand. When detection fails the hint degrades and the model sees a wrong one.
- The 4–7 processed FPS and 5–8 hand FPS figures came from earlier runs and settings. The new recording only shows about 30 **camera** FPS; it cannot validate the hand or processed rate. Briefly holding a hand drawing can mask misses but cannot make a fast octave jump track at camera speed.
- Glare, shadows and motion blur still hide key movement.
- Automatic alignment is cautious and may refuse an unclear image; marking the four corners by hand is the fallback.
- On-device accuracy needs ground-truth timestamps aligned to the **same filmed performance**. The live camera demo alone cannot be scored that way.
- The score does not infer pedal, velocity or expressive timing.

## 8. Next steps

1. Export a device measurement JSON on the current build. Compare hand FPS, processed FPS, and inference latency at 640, 480, and 320 px using the same camera scene. Include a release-mode test APK run and record the phone model.
2. Capture short failure clips around octave jumps and missed hands. If hand FPS or motion lag remains limiting, evaluate fingertip motion tracking between MediaPipe results with a confidence limit and fast re-detection; do not count interpolated positions as detector frames.
3. Score a labeled performance on the phone by matching its exported predicted events to aligned ground truth **offline**. Report onset precision, recall, F1, and unknown-hand attribution separately.
4. Repeat the hand-versus-visual comparison on the five-minute cache, where more pitches are represented, with the same recordings and evaluation settings. Update the final report with both offline and measured phone results.
