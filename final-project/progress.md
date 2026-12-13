# Progress Report — Piano Vision

**Course:** CSC173 Deep Computer Vision
**Student:** Bobeth Jr. B. Maghuyop (2023-0246)
**Date:** 12 December 2026
**Repository:** `NightsProject/pianio-vision` (private)

> **Draft. Code at commit `074b0fa`. Every number below comes from `PianoVision/models/metrics.json` written by the runs of 12 December.**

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
- **An imported video can be scrubbed and played back**, and live-camera transcription runs continuously rather than only after a recording is saved.

**Speed and accuracy measurement inside the app** (`Metrics.kt`). Processed frames per second, ONNX inference mean and 95th percentile, full key-analysis mean and 95th percentile, and same-pitch one-to-one onset matching at ±100 ms reporting precision, recall, F1, false positives, misses, duration error and pitch coverage.

**The data pipeline** (`scripts/prepare_dataset.py`). It lists the available recordings, then either downloads only the source videos and labels or also builds the prepared cache. Existing files are reused. It repairs a damaged cache with `--repair-existing`, which reads the manifest, compares each recording's `done.json` against it, and rebuilds only the mismatches from files already on disk. It also now writes the MediaPipe hand landmarks into the cache, so the hand-guided variant trains from the same prepared data.

**The dataset.** 99 PianoVAM recordings — **81 train, 9 validation, 9 test** — with **60 seconds sampled from each** performance at 30 fps, giving **175,959 sampled frames** and an **8.3 GB** cache. Every entry carries its own four keyboard corners and a per-pitch note count, so a missing pitch is visible before training. Splits stay per recording.

**A local training pipeline** (`training/`). It runs the same model, thresholds, matching and ONNX checks as the notebook, from the command line with `uv`. `training/pyproject.toml` defines `cpu` and `cu126` extras and declares them mutually exclusive; TorchVision wheels are pinned to match, because the MediaPipe path needs them. It writes one checkpoint per model, so a stopped run resumes; `--fresh` archives earlier outputs. Model selection uses `validation_onset_f1` with patience 3. Export runs `onnx.checker.check_model` and an `onnxruntime` session, and a parity test compares ONNX against PyTorch near the press threshold, where a small numerical difference would flip a note on or off.

**The Colab notebook** remains a separate standalone pipeline of 53 cells.

**The build pipeline.** Every push checks the notebook's JSON and that each cell compiles, runs the preparation and training tests, runs the Android unit tests, builds a debug APK, and publishes it as a private GitHub Release.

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

**That reversal is small enough to be fragile.** Three-frame leads single-frame by 0.003 F1, well inside what one 129-row test set can resolve, and it costs 5 ms more per note and worse recall. The honest statement is that hands make the two models equivalent rather than that three frames win.

**No model reaches the 0.75 onset-F1 target on this 60-second data.** A separate experiment with five-minute samples and the visual-only pipeline did reach 0.804 and 0.776, but it differs in data length and in pipeline, so it cannot be used to claim the hand-guided models are worse. The clean comparison is the table above.

Nineteen pitches never appear in the 60-second test recordings and are reported as unrepresented rather than scored, which is why coverage is 69 of 88 here and 80 of 88 in the longer-sample experiment.

## 5. What is measured on the phone

**The app runs on the device, but well below the 15 fps target.** A first run on the real phone gives **4 to 7 processed frames per second**, against a proposal target of 15. That number is an aggregate: the app's own panel records processed fps, ONNX inference time, and total analysis time separately, and the split decides what the bottleneck actually is.

**Three causes are visible in the code, in order of likely cost.**

1. **The ONNX session is created with default options.** `PressEngine.loadModel()` calls `env.createSession(bytes)` with no `SessionOptions`, so there is no XNNPACK delegate and no NNAPI. That is ONNX Runtime's slowest Android path, and the usual cost is a factor of two to five.
2. **The camera analysis runs at 1280 × 720 RGBA**, and every frame is converted to a Bitmap and then perspective-warped at full resolution before being downscaled to 624 × 80. The warp therefore processes about ten times more pixels than the model ever sees.
3. **The build tested was a debug APK.** Debug builds skip optimisation and can be roughly twice as slow; the number has not yet been taken on a release build.

**So the measured shortfall is not yet attributable to the model.** The model itself is small (400 KB ONNX, a 624 × 80 input and a few convolutional layers), and the memory sweep showed batching is nowhere near the GPU or CPU limit. Until the inference time and the analysis time are separated and a release build is measured, the honest statement is that end-to-end throughput on the demo device is 4 to 7 fps against a 15 fps target, with three identified, unfixed causes.

## 5a. What is still not finished

**No on-device accuracy and no second speed run.** The accuracy check has not been run on the phone, and the optimisation pass above has not been applied or re-measured.

## 6. How the evaluation is done

1. **Held-out accuracy on the machine.** Onset precision, recall and F1 at ±100 ms, mean note-length error, and pitch coverage, measured on the 9 test recordings that were never trained on. Thresholds are chosen on the 9 validation recordings only, then applied unchanged to test, so the test score is never tuned. Training stops on validation onset F1 — patience 3, minimum improvement 0.005.
2. **On-device speed and accuracy.** The app's own measurement panel and accuracy check, on a real phone with a real piano.

## 7. Known limits, stated up front

- Four GB of GPU memory is the machine's constraint, but not its bottleneck: measured on this card, batch 128 uses about 0.75 GB and batch 256 about 1.5 GB. The small model is what limits accuracy.
- Sixty-second samples are shorter than the performances they come from. Nineteen of the 88 pitches never appear in the test recordings at this length, which is a property of the sampling, not of the model.
- Press thresholds are selected per model and they move a lot: 0.80/0.48 for the hand-guided single-frame model against 0.90/0.72 for the hand-guided three-frame one. A 0.90 press threshold is aggressive, so some quiet presses will be missed.
- Hands are now used as an input, so the hand-guided model depends on MediaPipe finding the hand. When detection fails the hint degrades and the model sees a wrong one.
- The phone measures 4 to 7 fps against a 15 fps target. That figure comes from a debug build with a default ONNX session and a full-resolution warp, so it describes this build rather than the method.
- Glare, shadows and motion blur still hide key movement.
- Automatic alignment is cautious and may refuse an unclear image; marking the four corners by hand is the fallback.
- On-device accuracy needs ground-truth timestamps for the **same video**; a live camera session cannot be scored that way.
- The score does not infer pedal, velocity or expressive timing.

## 8. Next steps

1. Apply the three throughput fixes and re-measure: session options with XNNPACK and NNAPI, a smaller camera analysis resolution, then a release build. Record the inference and analysis split before and after.
2. Score one labelled video through the app's accuracy check and keep the exported report.
3. Repeat the hand-versus-visual comparison on the five-minute cache, where coverage is 80 of 88, so the effect of hand hints is measured without the sampling change.
4. Collect failure cases for the final report on 15 December, particularly frames where hand detection fails or where a key press is hidden.
