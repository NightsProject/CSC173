#!/usr/bin/env python3
"""Train, evaluate, and export Piano Vision from an existing local cache."""

import argparse
import hashlib
import json
import random
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from pianovision.pipeline import (
    FINAL_THRESHOLDS, MODEL_HEIGHT, MODEL_WIDTH, REPRESENTATION,
    archive_previous_run, audit_dataset, build_report, collect_predictions,
    evaluate_cached, export_onnx_model, fit, render_results,
)
from pianovision.hands import HAND_FEATURES, HINT_SIZE

REPAIR_HINT = ("From the repository root, run: uv run --project training "
               "--extra prepare python scripts/prepare_dataset.py --repair-existing "
               "(add your custom --output and --source-dir paths if used).")


def validate_cache(root: Path, android_export: bool = True) -> tuple[list[dict], float]:
    """Validate the selected manifest and prepared arrays before model training."""
    path = root / "manifest.json"
    if not path.is_file():
        raise FileNotFoundError(
            f"No {path}. Run scripts/prepare_dataset.py --mode cache first."
        )
    manifest = json.loads(path.read_text())
    if not isinstance(manifest, list) or not manifest:
        raise ValueError("The cache manifest is empty")
    if len({(row['split'], row['stem']) for row in manifest}) != len(manifest):
        raise ValueError("Duplicate recordings in the cache manifest")
    rates = {row['sample_fps'] for row in manifest}
    if len(rates) != 1:
        raise ValueError(f"Mixed FPS in the selected cache: {rates}")
    rate = rates.pop()
    if android_export and rate != 30:
        raise ValueError("Android export requires a 30 fps cache. Reprepare at --fps 30 "
                         "or pass --skip-export for a local experiment.")
    for split in ('train', 'valid', 'test'):
        if not any(row['split'] == split for row in manifest):
            raise ValueError(f"No {split} recording in the selected cache")
    for row in manifest:
        if row['split'] not in ('train', 'valid', 'test'):
            raise ValueError(f"Unexpected split in manifest: {row['split']}")
        folder = root / row['split'] / row['stem']
        marker = folder / 'done.json'
        if not marker.is_file():
            raise FileNotFoundError(f"Incomplete selected recording: {folder}. {REPAIR_HINT}")
        info = json.loads(marker.read_text())
        for key in ('stem', 'split', 'sample_fps', 'sampled_frames',
                    'max_seconds', 'representation'):
            if info.get(key) != row.get(key):
                raise ValueError(f"Manifest/cache mismatch at {folder}: {key}")
        if info['representation'] != REPRESENTATION:
            raise ValueError(f"Unsupported keyboard representation in {folder}")
        if not info.get('ground_truth'):
            raise ValueError(f"Missing note labels in {marker}")
        for name, shape in (
            ('frames.npy', (row['sampled_frames'], MODEL_HEIGHT, MODEL_WIDTH)),
            ('labels.npy', (row['sampled_frames'], 88)),
            ('times.npy', (row['sampled_frames'],)),
            ('groups.npy', (row['sampled_frames'],)),
        ):
            file = folder / name
            if not file.is_file():
                raise FileNotFoundError(f"Missing selected cache file: {file}. {REPAIR_HINT}")
            try:
                array = np.load(file, mmap_mode='r', allow_pickle=False)
            except (OSError, ValueError, EOFError) as exc:
                raise ValueError(
                    f"Incomplete or corrupt cache file: {file} "
                    f"({file.stat().st_size:,} bytes). {exc}. {REPAIR_HINT}"
                ) from exc
            if array.shape != shape:
                raise ValueError(f"Unexpected {file} shape: {array.shape}; "
                                 f"expected {shape}. {REPAIR_HINT}")
            del array
    return manifest, rate


def signature(manifest: list[dict]) -> str:
    stable = [{key: row.get(key) for key in (
        'split', 'stem', 'sampled_frames', 'full_recording', 'max_seconds',
        'sample_fps', 'representation')}
        for row in manifest]
    return hashlib.sha256(json.dumps(stable, sort_keys=True).encode()).hexdigest()


def device_from_choice(choice: str) -> torch.device:
    if choice == 'auto':
        choice = 'cuda' if torch.cuda.is_available() else 'cpu'
    if choice == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in this uv environment; use --device cpu or "
                           "sync with the cu126 extra and a compatible NVIDIA driver")
    return torch.device(choice)


def run(options: argparse.Namespace) -> dict:
    manifest, fps = validate_cache(options.data, not options.skip_export)
    options.hands = getattr(options, 'hands', False)
    if options.hands:
        for row in manifest:
            folder = options.data / row['split'] / row['stem']
            marker = json.loads((folder / 'done.json').read_text())
            if marker.get('hand_features') != HAND_FEATURES:
                raise ValueError(f'Missing fingertip features in {folder}. '
                                 'Run training/prepare_hands.py first.')
            hints = np.load(folder / 'fingertips.npy', mmap_mode='r', allow_pickle=False)
            if hints.shape != (row['sampled_frames'], HINT_SIZE) or hints.dtype != np.float32:
                raise ValueError(f'Invalid fingertip features in {folder}')
            del hints
    data_signature = signature(manifest)
    options.output.mkdir(parents=True, exist_ok=True)
    if options.fresh:
        archive_previous_run(options.output)
    device = device_from_choice(options.device)
    print(f"Selected {len(manifest)} recordings at {fps:g} fps; "
          f"device={device}; windows={options.windows}; no fixed epoch limit", flush=True)
    torch.manual_seed(options.seed)
    np.random.seed(options.seed)
    random.seed(options.seed)
    if options.audit:
        audit_dataset(options.data, options.output)
    args = SimpleNamespace(batch=options.batch, lr=options.lr,
                           patience=options.patience, min_delta=options.min_delta,
                           hands=options.hands,
                           data_signature=data_signature,
                           workers=options.workers, eval_batch=options.eval_batch)
    report_file = options.output / 'metrics.json'
    results = json.loads(report_file.read_text()) if report_file.exists() else {}
    results = {key: report for key, report in results.items()
               if report.get('data_signature') == data_signature}
    mode = 'fresh' if options.fresh else 'continue'
    for window in options.windows:
        model, history = fit(options.data, options.output, window, args, device)
        valid, _ = collect_predictions(options.data, 'valid', model, device,
                                       window, frames_per_batch=options.eval_batch)
        grid = evaluate_cached(valid, FINAL_THRESHOLDS)
        selected = max(grid, key=lambda pair: (grid[pair]['f1'],
                                                grid[pair]['precision'], pair))
        print(f"window={window}: validation on/off={selected}, F1={grid[selected]['f1']:.4f}")
        test, _ = collect_predictions(options.data, 'test', model, device,
                                      window, frames_per_batch=options.eval_batch)
        test_score = evaluate_cached(test, [selected])[selected]
        print(f"window={window}: test onset F1={test_score['f1']:.4f}; "
              f"precision={test_score['precision']:.4f}; recall={test_score['recall']:.4f}")
        if not options.skip_export:
            export_onnx_model(model, window, options.output)
            name = f'keynet_hands_{window}' if options.hands else f'keynet_{window}'
            (options.output / f'{name}.json').write_text(json.dumps({
                'representation': REPRESENTATION, 'window': window,
                'height': MODEL_HEIGHT, 'width': MODEL_WIDTH,
                'hand_features': HAND_FEATURES if options.hands else None,
                'threshold_on': selected[0], 'threshold_off': selected[1],
                'input': ['frames', 'fingertips'] if options.hands else 'frames',
                'output': 'logits'}, indent=2))
        name = f'keynet_hands_{window}' if options.hands else f'keynet_{window}'
        checkpoint = torch.load(options.output / f'{name}.pt',
                                map_location='cpu', weights_only=True)
        results[f'hands_{window}' if options.hands else str(window)] = build_report(window, selected, grid, test_score,
                                            history, checkpoint, data_signature, mode, args)
        report_file.write_text(json.dumps(results, indent=2))
    render_results(results, options.output)
    print(f"Results: {report_file}")
    if not options.skip_export:
        name = 'keynet_hands_3' if options.hands else 'keynet_3'
        print(f"Android imports: {options.output / (name + '.onnx')} and "
              f"{options.output / (name + '.json')} (when window 3 is selected)")
    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('PianoVision/data'),
                        help='Local prepared cache directory containing manifest.json')
    parser.add_argument('--output', type=Path, default=Path('PianoVision/models'),
                        help='Checkpoint, ONNX, metrics, and plots directory')
    parser.add_argument('--hands', action='store_true',
                        help='Use PianoVAM MediaPipe hand tracks and export a two-input ONNX model')
    parser.add_argument('--windows', type=int, nargs='+', choices=(1, 3), default=[1, 3])
    parser.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto')
    parser.add_argument('--batch', type=int, default=16)
    parser.add_argument('--eval-batch', type=int, default=16)
    parser.add_argument('--workers', type=int, default=0,
                        help='DataLoader processes; 0 works on Windows and limits RAM use')
    parser.add_argument('--lr', type=float, default=.001)
    parser.add_argument('--patience', type=int, default=3)
    parser.add_argument('--min-delta', type=float, default=.005)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--fresh', action='store_true', help='Archive older model outputs and restart')
    parser.add_argument('--skip-export', action='store_true',
                        help='Train and evaluate without Android ONNX export (permits other FPS)')
    parser.add_argument('--no-audit', dest='audit', action='store_false',
                        help='Skip cache label audit and example image')
    options = parser.parse_args()
    if (options.batch < 1 or options.eval_batch < 1 or options.workers < 0 or
            options.patience < 1 or options.lr <= 0 or options.min_delta < 0):
        parser.error('Batch sizes, patience, and LR must be positive; workers and min-delta >= 0')
    return options


if __name__ == '__main__':
    run(parse_args())
