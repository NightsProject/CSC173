# Train Piano Vision locally

For the code-level explanation of every stage, its purpose, data shapes,
evaluation rules, and troubleshooting, read the [complete training guide](TRAINING_GUIDE.md).

This pipeline reads **only** the prepared cache and current `manifest.json` from
`PianoVision/data/`. It does not fetch videos, TSV labels, or metadata. Prepare
those with [`scripts/prepare_dataset.py`](../scripts/prepare_dataset.py) first.
The notebook remains a separate, standalone Colab pipeline; the model,
training, validation, test matching, and ONNX checks here are extracted from it.

Run from the **repository root** with [uv](https://docs.astral.sh/uv/):

```bash
uv run --project training --extra prepare python scripts/prepare_dataset.py --mode cache --train 30 --valid 5 --test 5 --fps 30 --seconds 120
uv sync --project training --extra cu126
uv run --project training --extra cu126 python training/run.py --data PianoVision/data --output PianoVision/models --fresh
```

The `cu126` extra selects PyTorch's CUDA 12.6 wheels for a compatible NVIDIA
driver and the matching TorchVision wheel. The `cpu` extra also includes
TorchVision; both provide the ONNX exporter with TorchVision operator
registrations. Run `uv sync` again after pulling dependency updates. For
CPU-only training, use `--extra cpu` in **both** uv commands and
`--device cpu` in the run command. Use Python 3.11 or 3.12. A laptop with 4 GB
VRAM can lower `--batch` and `--eval-batch` from the default 16 to 4 or 8.

```bash
# Continue an interrupted run with the same cache and settings (omit --fresh):
uv run --project training --extra cu126 python training/run.py --data PianoVision/data --output PianoVision/models

# Run only the causal three-frame model; reduce GPU memory use:
uv run --project training --extra cu126 python training/run.py --windows 3 --batch 8 --eval-batch 8 --fresh
```

The command audits the selected recordings, trains the one-frame and
three-frame models until validation onset F1 early stopping (patience 3; **no
fixed epoch limit**), chooses press/release thresholds on validation, evaluates
test once, then verifies ONNX against PyTorch. Results and the Android import
files `keynet_3.onnx` and `keynet_3.json` are written to `PianoVision/models/`.
`--fresh` archives earlier weights, exports, and metrics; without it, compatible
checkpoints resume and completed ones are reused. Changing the cache selection
or training settings requires `--fresh`. You can use `--skip-export` for a cache
sampled at another FPS, but the Android pipeline requires **30 fps**.

The selected cache contains `manifest.json` and `train/`, `valid/`, and `test/`
recording folders with `done.json`, `frames.npy`, `labels.npy`, `times.npy`, and
`groups.npy`. Cache validation checks every selected file before training.

### Hand-guided model

PianoVAM provides MediaPipe landmarks in `Handskeleton/<recording>.json`: 21
normalized points per detected hand on native video frames. To try the hand
ablation, add `--hands` to the normal dataset script. In source-only mode it
also saves `Handskeleton/*.json`; in cache mode it creates the small
`fingertips.npy` arrays. Train the separate guided model afterward:

```bash
uv run --project training --extra prepare python scripts/prepare_dataset.py --mode cache --hands --train 30 --valid 5 --test 5 --fps 30 --seconds 120
uv run --project training --extra cu126 python training/run.py --data PianoVision/data --output PianoVision/models --hands --windows 3 --fresh
```

For an existing cache and selected manifest, run `uv run --project training
--extra prepare python scripts/prepare_dataset.py --repair-existing --hands`.
The separate `training/prepare_hands.py` command also remains available if
you only need to add fingertip arrays without checking the frame cache. Both
paths skip existing source JSON and compatible per-recording features. The
original videos need no additional decoding for hand features. Selected
`Handskeleton` files can be large. The training command
uses the prepared local cache without network access. Specify `--extra cpu`
instead of `--extra cu126` on CPU-only systems. The model receives 88 per-key
fingertip proximity values and a detected-hand flag alongside the keyboard
frame. It keeps visual press evidence and caps far-key probabilities when a
hand is present; when landmarks are missing, the image path remains active.
Compare its **test onset F1 and recall** with the visual baseline before using
`keynet_hands_3.onnx` and `keynet_hands_3.json` in Android. The app runs
MediaPipe on live camera frames and supplies the same 89 hints.
MediaPipe detection adds per-frame cost, so compare the app's analysis FPS.
The standalone Colab notebook continues to use its own visual baseline.

### Repair an incomplete cache

If training reports an incomplete or corrupt `.npy`, note the printed file path.
Run the repair command from the repository root:

```bash
uv run --project training --extra prepare python scripts/prepare_dataset.py --repair-existing
```

The command reads your existing `manifest.json`, so you do not need to recall
the split counts, FPS, duration, or seed. It checks each selected array's header,
shape, and file length, then rebuilds damaged recordings from the saved
`PianoVision/source/Video/*.mp4` and `TSV/*.tsv` without redownloading existing
sources. If you used custom paths, pass the same `--output` and `--source-dir`
as before. Ensure enough free space for the replacement cache, then rerun
training; compatible checkpoints remain available.
