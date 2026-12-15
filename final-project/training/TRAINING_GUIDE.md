# Piano Vision training pipeline: code and rationale

This guide explains the **local `uv` pipeline as implemented in this repository**. It follows a recording from PianoVAM source files to a prepared cache, PyTorch training, event-based evaluation, ONNX export, and Android import. For short commands see [README.md](README.md). The [Colab notebook](../colab/Train_PianoVision_T4.ipynb) is a separate standalone implementation; changing one pipeline does not automatically change the other.

## 1. What is being learned?

The input is a top-down view of the **entire 88-key keyboard**, rectified to one grayscale image of **80 × 624 pixels**. The classifier returns **88 independent logits**, one for each MIDI note 21–108 (A0–C8). Applying a sigmoid gives a press probability for each key. These are independent probabilities because a chord can press several keys simultaneously; a softmax over keys would be wrong.

The experiment compares:

| Choice | Model input | Question answered |
| --- | --- | --- |
| Visual, one frame | `frames [B, 1, 80, 624]` | How much can the current image explain? |
| Visual, three frames | `frames [B, 3, 80, 624]` | Do the current and two preceding frames help detect motion? |
| Hand-guided, one frame | `frames` plus `fingertips [B, 89]` | Does hand position add useful evidence to the image? |
| Hand-guided, three frames | Both inputs | Do hand hints and short temporal context help together? |

`B` is batch size. Three frames are **causal**: the model never looks into the future, which allows live use. The Android app currently imports the **three-frame** export; one-frame models are useful for an offline comparison. A 30 fps training cache determines the time spacing between frames. It does **not** force the phone to process 30 frames per second.

The hand hint is 88 fingertip-to-key proximity values plus one hand-present value. The image remains the main press signal. This is a hand-guided *input*, not a separate model trained to detect hands: the dataset supplies saved MediaPipe tracks and Android runs MediaPipe at inference time.

## 2. Where each piece of code lives

| File | Main code | What it does and why |
| --- | --- | --- |
| [`scripts/prepare_dataset.py`](../scripts/prepare_dataset.py) | `select_rows`, `prepare_one`, `repair_existing_cache` | Downloads reusable sources, preserves official recording splits, rectifies video, and creates labeled arrays. Preparation is separate from fitting so experiments can reuse the same cache. |
| [`training/pianovision/prepare_hands.py`](pianovision/prepare_hands.py) | `sampled_hints`, `prepare_hand_cache` | Streams large PianoVAM Handskeleton JSON, aligns landmarks to sampled frames, writes `fingertips.npy`. It does not decode the video again. |
| [`training/pianovision/hands.py`](pianovision/hands.py) | `key_boxes`, `fingertip_prior` | Defines the 88 key regions and converts five fingertips per detected hand into a 89-value hint. Geometry is shared by hand-cache preparation and model code. |
| [`training/prepare_hands.py`](prepare_hands.py) | CLI wrapper | Adds or repairs hand hints for an existing manifest. |
| [`training/run.py`](run.py) | `validate_cache`, `run`, `parse_args` | Checks inputs, selects CPU/CUDA, runs experiments, picks final thresholds, evaluates test, exports ONNX, and writes reports. |
| [`training/pianovision/pipeline.py`](pianovision/pipeline.py) | `KeyNet`, `RecordingDataset`, `fit`, `evaluate_cached`, `export_onnx_model` | Contains the actual model, data loader, optimization, event decoder, metrics, checkpoints, export checks, plots, and audit. |
| [`training/pyproject.toml`](pyproject.toml) | `cpu`, `cu126`, `prepare` extras | Pins a compatible Python range and separates preparation packages from CPU and CUDA PyTorch/TorchVision wheels. `cpu` and `cu126` cannot be selected together. |
| [`training/tests/`](tests/) and [`tests/`](../tests/) | Unit tests | Check hand geometry, training/export assumptions, and cache preparation without requiring the full dataset in CI. |

The notebook and local code share the intended representation, decoding, and evaluation rules. When changing geometry, thresholds, or ONNX I/O, review both implementations and the Android consumer.

## 3. A complete run

Run these commands **from the repository root**. Use Python 3.11 or 3.12 and [uv](https://docs.astral.sh/uv/). A compatible NVIDIA driver is needed for the `cu126` extra.

### Step 1: Inspect the available standard recordings

```bash
uv run --project training --extra prepare python scripts/prepare_dataset.py --list-only
```

This downloads/reuses `metadata.json` to print the counts. The train pool includes original `train` and `ext-train`. Special blurry and four-hands recordings are excluded. Validation and test retain their canonical split assignments.

### Step 2: Download sources and prepare the cache

For a manageable hand-guided example:

```bash
uv run --project training --extra prepare python scripts/prepare_dataset.py \
  --mode cache --train 30 --valid 5 --test 5 --seconds 120 --fps 30 --hands
```

This selects 30/5/5 recordings, uses the **first** two minutes of each, prepares 30 sampled frames per second, and creates fingertip hints. Remove `--hands` for the visual-only experiment. Omit `--seconds` to use each entire performance; omit any split count to use **all** standard recordings in that split. With `--mode sources`, the command saves metadata, MP4, TSV, and optionally Handskeleton JSON **without** creating a trainable cache. Without `--mode` it prompts for source-only or cache preparation.

Default paths are `PianoVision/source/` for persistent source files and `PianoVision/data/` for the prepared cache. A nonempty existing source is skipped rather than redownloaded. An existing prepared recording is reused only if its representation, FPS, duration, and required arrays match. Source reuse checks nonzero file size, not a remote checksum; cache validation checks array structure, not every pixel's correctness.

### Step 3: Install the training environment and train

```bash
uv sync --project training --extra cu126
uv run --project training --extra cu126 python training/run.py \
  --data PianoVision/data --output PianoVision/models \
  --hands --windows 3 --batch 8 --eval-batch 8 --fresh
```

This example trains the **hand-guided three-frame** variant. For the visual baseline, omit `--hands`. To train both windows, omit `--windows 3`. On a CPU machine, replace `cu126` with `cpu` in both commands and add `--device cpu` to `run.py`. The default device choice is `auto` and uses CUDA when PyTorch detects it; an explicit `--device cuda` fails clearly if CUDA is unavailable.

Start with batch 8 on a 4 GB GPU; raise it only if memory and throughput permit. `--eval-batch` controls the separate validation/test inference batch. `--workers 0` is the portable default; try `--workers 2` if data loading is a measured bottleneck, bearing in mind that workers may increase RAM use. There is **no fixed epoch count**: training continues until the early-stopping rule fires.

### Step 4: Continue or start a new experiment

Omit `--fresh` to resume a compatible checkpoint after an interrupted run:

```bash
uv run --project training --extra cu126 python training/run.py \
  --data PianoVision/data --output PianoVision/models --hands --windows 3 --batch 8 --eval-batch 8
```

A checkpoint is written **after each complete epoch**; an interruption during an epoch restarts that epoch. If a run has already early-stopped, its best weights are reused while threshold selection, test evaluation, and export can run again. The checkpoint checks batch, learning rate, patience, minimum improvement, hand mode, representation, window, and a signature of the selected manifest. It does **not** hash the bytes of every frame/label or guarantee bit-for-bit reproducibility across hardware. Keep `--seed` and dataset content fixed for comparisons.

`--fresh` archives existing `keynet_*.pt/.onnx/.json`, `metrics.json`, and plots under `PianoVision/models/archives/`. It archives **both visual and hand outputs in that output directory**. To retain side-by-side models, either use separate `--output` directories, or finish the visual run and start the hand run in the same output **without** `--fresh` when its checkpoints are compatible with the unchanged cache.

## 4. How raw recordings become arrays

PianoVAM source material consists of:

1. `Video/<recording>.mp4`: visual keyboard and hands.
2. `TSV/<recording>.tsv`: note `onset`, `key_offset`, `frame_offset`, MIDI note, and velocity. This pipeline uses **onset and key_offset** for pressed-key labels.
3. `metadata.json`: official split and four keyboard corners `Point_LT`, `Point_RT`, `Point_RB`, `Point_LB`. The corners are **metadata**, not detected from the video.
4. Optional `Handskeleton/<recording>.json`: MediaPipe landmarks on original video frames.

`select_rows()` selects within official splits. When a limit is set, it shuffles that split with a seed and keeps the requested number; it does not reassign test recordings to training. `sample_positions()` chooses frame indices from the video's native FPS at the requested sample rate. `frame_labels()` marks a key pressed for sampled timestamps from onset up to (but excluding) key offset. `prepare_one()` perspective-warps the whole keyboard directly to **624 × 80 grayscale**, saving the selected frames and annotations.

For every selected recording, `PianoVision/data/<split>/<stem>/` contains:

| File | Shape and type | Meaning |
| --- | --- | --- |
| `frames.npy` | `[T, 80, 624]`, `uint8` | Rectified grayscale frames; stored compactly and divided by 255 at load time. |
| `labels.npy` | `[T, 88]`, `uint8` | Simultaneous pressed-key targets, MIDI 21–108. |
| `times.npy` | `[T]`, `float32` | Timestamps from the original video's frame positions. |
| `groups.npy` | `[T]`, `uint8` | Segment IDs used to avoid carrying temporal context across discontinuities. Current normal preparation writes group 0. |
| `fingertips.npy` | `[T, 89]`, `float32`; optional | Hand-guided model input. First 88 entries are key proximity, last entry reports a detected hand. |
| `done.json` | JSON | Cache settings, counts, corners, note intervals, source dimensions, and optional hand-feature version. |

`PianoVision/data/manifest.json` selects the active recordings. Old recording folders can remain on disk but are ignored by `selected_recordings()`. A per-recording `done.json` is written last after arrays are successfully staged. `run.py` checks the manifest, required files, representation, array shapes, split presence, and one common sample FPS before training. For Android export it requires **30 fps**; `--skip-export` permits another FPS for a local-only experiment.

For hand features, `sampled_hints()` streams the source JSON with `ijson` instead of loading a huge file into memory. It maps each cached timestamp back to a native video frame, transforms five fingertips per hand (landmark indices 4, 8, 12, 16, 20) into rectified keyboard coordinates, and computes a smooth proximity for every key. If no hand is found, the hint is all zero. Matching existing `fingertips.npy` arrays are reused. `scripts/prepare_dataset.py --repair-existing --hands` is the integrated repair path; `training/prepare_hands.py` only fills hand hints for the current manifest.

## 5. Model and loader, line by line in concept

`RecordingDataset` memory-maps arrays, indexes every sampled frame, and loads a **full-keyboard** example on demand. It uses **all selected frames**, including frames without pressed keys: those negatives teach the model when a key is at rest and expose false positives. For window 3, it stacks the current frame with the two previous frames; at a segment boundary, missing predecessors are replaced by the current frame. `infer_video()` uses the same causal rule, but batches frames for efficient validation/test inference.

`KeyNet` has a small convolutional feature extractor:

- A 5 × 5 convolution with stride 2 makes 16 channels.
- Depthwise 3 × 3 plus pointwise 1 × 1 convolutions make 32 channels while limiting compute.
- Another depthwise/pointwise block makes 48 channels on an approximately **20 × 156** spatial feature map.
- Two positions inside each of 88 key regions sample a 3 × 3 patch. That gives **18 positions × 48 features per key**.
- The **same** MLP head (`864 → 96 → 1`) scores every key. The hand-guided head gets two more features per key: proximity and hand presence.

Sharing the CNN and head avoids 88 separate models and permits one inference to score a chord. The geometry still assumes the **fixed 88-key layout**; the code does not support a user-selected 61- or 76-key range. The model returns logits, not already-decoded notes.

With hands enabled, the learned head receives proximity and presence, then `KeyNet.forward()` multiplies its sigmoid probability by a distance-dependent cap. With a hand present and zero proximity, the cap is **0.25** because `GATE_STRENGTH = 0.75`; with no detected hand it is 1.0. This is a **soft** spatial prior, not proof that a fingertip pressed a key. The Android app may also apply a stricter visible-fingertip gate, which can change live behavior relative to the offline test; compare those settings separately.

## 6. Optimization and choosing the best epoch

`fit()` creates `KeyNet(window, hands=...)`, AdamW, and a shuffled PyTorch `DataLoader`. It trains with binary cross-entropy on all 88 outputs per frame. The positive-key weight is computed from the training split's class frequency and **capped at 8**. This counters the many unpressed keys without letting very rare positives dominate the gradients. Validation BCE is **unweighted** and is a diagnostic; its numerical value is not directly comparable to weighted training BCE.

After **every epoch**, the complete validation recordings are inferred. `decode()` turns probabilities into notes using a press threshold `on`, a lower release threshold `off` (hysteresis), and a 30 ms minimum note duration. Hysteresis reduces rapid on/off flicker around a single threshold. The decoder resets active keys at a group boundary and avoids creating an artificial onset on the first frame of a segment.

`event_reference()` excludes onsets too close to the beginning/end of a segment, where complete evidence is unavailable. `score_events()` matches prediction to truth **one-to-one at the same MIDI pitch** when onset times differ by at most **100 ms**. `evaluate_cached()` aggregates matched notes, false positives, missed notes, precision, recall, F1, duration error, and represented/missing pitches across the selected recordings. In particular:

```text
precision = matched / (matched + false_positives)
recall    = matched / (matched + missed)
F1        = 2 * precision * recall / (precision + recall)
```

The epoch checkpoint is chosen by **validation onset F1** from a small fixed grid (`on` in 0.10, 0.20, 0.30, 0.40, 0.50, 0.65, 0.80; `off` at 50% or 80% of `on`). This targets decoded notes rather than individual frame labels. The default patience is **3** and `min_delta` is **0.005**. The code records any new best score, but resets the patience counter only when the current score exceeds the *previous* best by more than `min_delta`. Thus several small improvements can still lead to an early stop; read the printed best epoch and F1, rather than assuming patience means three epochs without any improvement. No fixed maximum epoch is imposed.

At the end, `fit()` restores the **best validation checkpoint**, not the last weights. `keynet_*.pt` stores both best and latest states, optimizer state, history, epoch, threshold, configuration, and early-stop status so a compatible run can resume.

## 7. Final thresholds, held-out test, and reports

`run.py` re-infers **validation** with the restored best weights and searches a wider grid: `on` 0.10–0.90 in steps of 0.05, with `off` at 40%, 60%, or 80% of `on`. It picks highest validation F1 (precision breaks ties). Only then does it infer **test once with those chosen thresholds**. Do not select a model or alter thresholds using the test results and call the same test an unbiased final estimate.

This separation answers two different questions:

- **Checkpoint selection:** Which trained epoch gives the best decoded events on validation?
- **Threshold selection:** For that frozen model, which press/release rule works best on validation?
- **Test:** How does the frozen combination generalize to unseen official recordings?

`metrics.json` includes a report per run: `"1"` and `"3"` for visual models, `"hands_1"` and `"hands_3"` for hand-guided models. Read `validation` and `test` separately, alongside `thresholds`, `training.best_epoch`, `history`, `unrepresented_pitches`, and `data_signature`. Missing pitches are **unmeasured**, not correctly predicted. `cache_audit.png` illustrates three validation frames around a labeled onset. `loss_curves.png` shows training/validation BCE and validation onset F1; it is diagnostic, not the final score. The current plotter has two panels and draws only the first two sorted report entries if all four variants share one output folder; `metrics.json` and the printed table retain all four.

When comparing visual and hand-guided variants, use the **same manifest, FPS, duration, official split, and event scoring**. Compare precision and recall as well as F1. A small F1 gap should be described as small; it does not establish robustness across keyboards or phones.

## 8. ONNX export and Android handoff

Unless `--skip-export` is given, `export_onnx_model()` exports the selected best weights at **opset 18**, with dynamic batch, input name `frames` and optional `fingertips`, and output name `logits`. It checks the ONNX graph, runtime-compatible IR/opset limits, I/O names, output shape, and ONNX Runtime probabilities against PyTorch for batches of **1, 3, and 8**. The exported file replaces the previous one only after verification. This catches format or numerical problems before phone import; it does **not** measure Android latency or prove identical decisions at every possible threshold boundary.

Typical outputs in `PianoVision/models/`:

| Artifact | Use |
| --- | --- |
| `keynet_3.pt` or `keynet_hands_3.pt` | Resumable PyTorch checkpoint; not imported on the phone. |
| `keynet_3.onnx` + `keynet_3.json` | Three-frame visual model and its selected press/release settings. |
| `keynet_hands_3.onnx` + `keynet_hands_3.json` | Three-frame hand-guided model and matching settings; requires live MediaPipe hints. |
| `keynet_1.*` / `keynet_hands_1.*` | One-frame research comparison; the current Android app expects three frames. |
| `metrics.json`, `loss_curves.png`, `cache_audit.png` | Evaluation, learning history, and cache diagnostics. |

Import a **matching ONNX and JSON pair** in Android. The JSON declares window, image dimensions, representation, hand-feature version, and selected thresholds. The app expects `[1,3,80,624]` for the camera model; the 3 means **time frames**, not RGB color channels. A hand model also expects `[1,89]` fingertips. The app's measured **camera FPS**, **processed FPS**, and **hand-tracker FPS** are different quantities; use processed FPS for end-to-end transcription speed. The hand detector runs on CPU; the app offers camera-resolution, ONNX-backend, and 320/480/640-pixel hand-input-size choices, so report these settings alongside measurements. After calibration it crops hand detection to the keyboard and nearby playing area. A short last-good hand hold reduces flickering when MediaPipe misses a result; the model gate expires sooner than the displayed skeleton to limit stale-key presses. Hand FPS depends on the phone and input size; the visual hold does not increase detector throughput.

## 9. CLI options that change the experiment

| Command and option | Default | Meaning |
| --- | --- | --- |
| Preparation `--train / --valid / --test` | All available | Number of recordings within each official split. A limit samples reproducibly with `--seed`. |
| Preparation `--seconds` | Full performance | Use this many seconds **from the start** of each selected video. |
| Preparation `--fps` | 30 | Sampling rate; a 30 fps cache is required for current Android export. |
| Preparation `--mode sources / cache` | Interactive | Download only reusable sources or also build the selected cache. |
| Preparation `--hands` | Off | Save source hand tracks and, in cache mode, prepare 89-value hints. |
| Preparation `--repair-existing` | Off | Check the existing manifest and rebuild damaged cache entries without reselecting recordings. |
| Training `--data / --output` | `PianoVision/data` / `PianoVision/models` | Cache input and generated artifacts. |
| Training `--windows` | `1 3` | Model variants; `--windows 3` only trains the Android-compatible temporal model. |
| Training `--hands` | Off | Require prepared `fingertips.npy` and train the separate guided variant. |
| Training `--device` | `auto` | CUDA if available, otherwise CPU; can force either. |
| Training `--batch / --eval-batch` | `16 / 16` | Training and validation/test inference batch sizes. |
| Training `--workers` | 0 | Data loader worker processes. |
| Training `--lr` | 0.001 | AdamW learning rate. |
| Training `--patience / --min-delta` | `3 / 0.005` | Validation onset-F1 early stopping. |
| Training `--seed` | 42 | Seeds PyTorch, NumPy, and Python random generators. |
| Training `--fresh` | Off | Archive existing results in this output folder and start new weights. |
| Training `--skip-export` | Off | Evaluate locally without ONNX/JSON export; permits a non-30-fps cache. |
| Training `--no-audit` | Off | Skip label audit and example figure. |

## 10. Diagnosing common failures

- **`mmap length is greater than file size` / incomplete `.npy`:** A cache array is truncated or does not match its header. Run `uv run --project training --extra prepare python scripts/prepare_dataset.py --repair-existing` from the repo root. Add `--hands` if the hand arrays also need checking and regeneration. It uses the existing manifest and saved sources.
- **`No manifest.json` or no validation/test recording:** Run cache preparation first. Training requires at least one recording in **each** official split, even if `--windows 3` is used.
- **FPS or representation mismatch:** Reprepare with `--fps 30` for Android export. `--skip-export` is for local experiments at other rates. A cache from an old per-key representation is incompatible.
- **Missing `fingertips.npy`:** Prepare with `--mode cache --hands`, or use `--repair-existing --hands` for the existing manifest. The hand tracks are dataset annotations; they are not generated by the training command.
- **Checkpoint uses different settings:** Resume only the same selected cache and fitting configuration, or use a new `--output` directory / `--fresh`. Note that `--fresh` archives previous exports too.
- **CUDA unavailable or out of memory:** Check that `uv` installed the `cu126` extra and the driver supports it. Reduce `--batch` and `--eval-batch` (for example 8 or 4), or select `--extra cpu --device cpu`.
- **F1 looks high but pitch coverage is low:** Read `unrepresented_pitches` and the recording duration. A 60-second prefix cannot test pitches that never occur there. More examples and longer performances may change both coverage and the score.
- **Offline F1 and live phone output disagree:** Compare camera alignment, lighting, actual processed FPS, threshold JSON, model window, fingertip detection, and Android's optional strict gate. The recorded test metric is on PianoVAM videos; a phone on a different keyboard is a different evaluation setting.

The pipeline does not yet include automatic label-offset sweeping, reference-frame calibration, frame-difference channels, or a variable-size keyboard layout. Those are possible future experiments, not switches already implemented here.
