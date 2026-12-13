"""Local training code extracted from the standalone Colab notebook.

Keep model geometry, event matching, and ONNX I/O in sync with the notebook.
Only the CLI, cache validation, and headless reporting differ.
"""
import json
import random
import shutil
from pathlib import Path
from collections import defaultdict
from types import SimpleNamespace

import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')  # Save plots without requiring a desktop display.
from torch import nn
from torch.utils.data import Dataset, DataLoader
from .hands import GATE_STRENGTH, HINT_SIZE, key_boxes

WIDTH, HEIGHT = 1248, 160

MODEL_WIDTH, MODEL_HEIGHT = 624, 80
REPRESENTATION = 'full_keyboard_624x80_roi3x3_30fps_v2'

BOXES = key_boxes()



class KeyNet(nn.Module):
    """One shared CNN over the complete rectified keyboard, with 88 output logits."""
    def __init__(self, window: int = 3, hands: bool = False):
        super().__init__()
        if window not in (1, 3):
            raise ValueError('window must be 1 or 3')
        self.window = window
        self.hands = hands
        self.features = nn.Sequential(
            nn.Conv2d(window, 16, 5, stride=2, padding=2),
            nn.BatchNorm2d(16), nn.ReLU(),
            nn.Conv2d(16, 16, 3, stride=2, padding=1, groups=16),
            nn.Conv2d(16, 32, 1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1, groups=32),
            nn.Conv2d(32, 48, 1), nn.BatchNorm2d(48), nn.ReLU(),
        )
        feature_h, feature_w = MODEL_HEIGHT // 4, MODEL_WIDTH // 4
        indices = []
        for x0, y0, x1, y1 in BOXES:
            x = min(feature_w - 1, round((x0 + x1) / 2 / (WIDTH - 1) * (feature_w - 1)))
            for fraction in (.35, .75):
                y = min(feature_h - 1, round((y0 + (y1 - y0) * fraction) /
                                             (HEIGHT - 1) * (feature_h - 1)))
                # Each anchor sees a 3x3 feature patch, including neighboring keys.
                for dy in (-1, 0, 1):
                    for dx in (-1, 0, 1):
                        xx = min(feature_w - 1, max(0, x + dx))
                        yy = min(feature_h - 1, max(0, y + dy))
                        indices.append(yy * feature_w + xx)
        self.register_buffer('sample_index', torch.tensor(indices, dtype=torch.long))
        self.head = nn.Sequential(nn.Linear(48 * 18 + (2 if hands else 0), 96),
                                  nn.ReLU(), nn.Linear(96, 1))

    def forward(self, frames: torch.Tensor, fingertips: torch.Tensor | None = None) -> torch.Tensor:
        # [batch, time, full-keyboard height, width] -> [batch, 88].
        n, t, h, w = frames.shape
        if t != self.window or h != MODEL_HEIGHT or w != MODEL_WIDTH:
            raise ValueError('Expected complete rectified keyboard frames')
        features = self.features(frames)
        selected = features.flatten(2).index_select(2, self.sample_index)
        selected = selected.reshape(n, 48, 88, 18).permute(0, 2, 1, 3).reshape(n, 88, 48 * 18)
        if not self.hands:
            return self.head(selected).squeeze(-1)
        if fingertips is None or fingertips.shape != (n, HINT_SIZE):
            raise ValueError('Expected fingertip hints [batch,89]')
        proximity = fingertips[:, :88].unsqueeze(-1)
        present = fingertips[:, 88:].unsqueeze(1).expand(-1, 88, -1)
        logits = self.head(torch.cat((selected, proximity, present), dim=-1)).squeeze(-1)
        # The visual CNN still estimates a press. A present hand limits
        # far-away probabilities; absent/undetected hands retain full vision.
        cap = 1 - GATE_STRENGTH * present.squeeze(-1) * (1 - proximity.squeeze(-1))
        return torch.logit((torch.sigmoid(logits) * cap).clamp(1e-6, 1 - 1e-6))

def selected_recordings(root: Path, split: str):
    """Read only the current manifest, ignoring older cached recordings."""
    manifest = json.loads((root / 'manifest.json').read_text())
    chosen = [root / split / row['stem'] for row in manifest if row['split'] == split]
    if not chosen or any(not (folder / 'done.json').exists() for folder in chosen):
        raise ValueError(f'Missing selected {split} recordings; rerun preparation')
    return chosen

class RecordingDataset(Dataset):
    def __init__(self, root: Path, split: str, window: int, hands: bool = False):
        self.window = window
        self.hands = hands
        self.data = []
        self.index = []
        self.positive_count = 0
        for rec in selected_recordings(root, split):
            marker = rec / 'done.json'
            if not marker.exists():
                continue
            if json.loads(marker.read_text()).get('representation') != REPRESENTATION:
                raise ValueError(f'{rec} uses the old per-key cache; rerun preparation')
            frames = np.load(rec / 'frames.npy', mmap_mode='r')
            labels = np.load(rec / 'labels.npy', mmap_mode='r')
            groups = np.load(rec / 'groups.npy', mmap_mode='r')
            if frames.shape[1:] != (MODEL_HEIGHT, MODEL_WIDTH) or labels.shape[1:] != (88,):
                raise ValueError(f'Unexpected cache shape in {rec}')
            hints = np.load(rec / 'fingertips.npy', mmap_mode='r') if hands else None
            if hands and hints.shape != (len(frames), HINT_SIZE):
                raise ValueError(f'Unexpected fingertip hints in {rec}')
            self.data.append((frames, labels, groups, hints))
            file_id = len(self.data) - 1
            self.positive_count += int(labels.sum())
            self.index.extend((file_id, i) for i in range(len(frames)))

    def __len__(self):
        return len(self.index)

    def __getitem__(self, idx):
        f, i = self.index[idx]
        frames, labels, groups, hints = self.data[f]
        previous = [max(0, i - d) if i >= d and groups[i - d] == groups[i] else i
                    for d in reversed(range(self.window))]
        x = np.stack([frames[p] for p in previous]).astype(np.float32) / 255.
        y = np.asarray(labels[i], np.float32).copy()
        if self.hands:
            return torch.from_numpy(x), torch.from_numpy(np.asarray(hints[i]).copy()), torch.from_numpy(y)
        return torch.from_numpy(x), torch.from_numpy(y)


def infer_video(model, folder: Path, device, window, labels=None, frames_per_batch=64):
    """Predict all 88 keys in small frame batches; optionally score full-frame BCE."""
    frames = np.load(folder / 'frames.npy', mmap_mode='r')
    groups = np.load(folder / 'groups.npy', mmap_mode='r')
    hints = np.load(folder / 'fingertips.npy', mmap_mode='r') if model.hands else None
    probs = np.zeros((len(frames), 88), np.float32)
    loss_sum = 0.
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(frames), frames_per_batch):
            stop = min(start + frames_per_batch, len(frames))
            current = np.arange(start, stop)
            indices = [
                np.where((current >= d) &
                         (groups[np.maximum(0, current - d)] == groups[current]),
                         np.maximum(0, current - d), current)
                for d in reversed(range(window))
            ]
            # [batch, time, complete keyboard height, width].
            batch = np.stack([frames[positions] for positions in indices],
                             axis=1).astype(np.float32) / 255.
            extra = (torch.from_numpy(np.asarray(hints[start:stop]).copy()).to(device),) if model.hands else ()
            logits = model(torch.from_numpy(batch).to(device), *extra)
            probs[start:stop] = logits.sigmoid().cpu().numpy()
            if labels is not None:
                target = torch.from_numpy(
                    np.asarray(labels[start:stop], np.float32)).to(device)
                loss_sum += nn.functional.binary_cross_entropy_with_logits(
                    logits, target, reduction='sum').item()
    if labels is not None:
        return probs, loss_sum, len(frames) * 88
    return probs

MIN_NOTE_SECONDS = .03  # One sampled frame at 30 fps; match Android.

def decode(probs, times, groups, on, off):
    """Apply the same press/release hysteresis and 30 ms minimum as Android."""
    active = np.zeros(88, bool)
    starts = np.zeros(88, np.float64)
    events = []
    for i, t in enumerate(times):
        if i and groups[i] != groups[i - 1]:
            ending = np.flatnonzero(active & (times[i - 1] - starts >= MIN_NOTE_SECONDS))
            events.extend((int(k + 21), float(starts[k]), float(times[i - 1]))
                          for k in ending)
            active[:] = False
        if i == 0 or groups[i] != groups[i - 1]:
            continue  # No artificial onset on the first frame of a segment.
        pressed = np.flatnonzero(~active & (probs[i] >= on))
        active[pressed] = True
        starts[pressed] = t
        released = np.flatnonzero(active & (probs[i] < off))
        ending = released[t - starts[released] >= MIN_NOTE_SECONDS]
        events.extend((int(k + 21), float(starts[k]), float(t)) for k in ending)
        active[released] = False
    if len(times):
        ending = np.flatnonzero(active & (times[-1] - starts >= MIN_NOTE_SECONDS))
        events.extend((int(k + 21), float(starts[k]), float(times[-1]))
                      for k in ending)
    return events


def event_reference(folder):
    info = json.loads((folder / 'done.json').read_text())
    times = np.load(folder / 'times.npy')
    groups = np.load(folder / 'groups.npy')
    intervals = []
    for g in np.unique(groups):
        t = times[groups == g]
        intervals.append((float(t[0]) + .25, float(t[-1]) - .1))
    # A truncated video cannot provide evidence about a note's later release.
    last_frame = float(times[-1])
    ground_truth = [(int(p), float(s), min(float(e), last_frame))
                    for s, e, p in info['ground_truth']
                    if any(lo <= s <= hi for lo, hi in intervals)]
    return times, groups, intervals, ground_truth

def score_events(reference, probs, on, off):
    times, groups, intervals, gt = reference
    pred = [p for p in decode(probs, times, groups, on, off)
            if any(lo <= p[1] <= hi for lo, hi in intervals)]
    # One-to-one matching by pitch and onset within 100 ms.
    from bisect import bisect_left, bisect_right
    by_pitch = defaultdict(list)
    for gi, note in enumerate(gt):
        by_pitch[note[0]].append((gi, note))
    for pitch in by_pitch:
        by_pitch[pitch].sort(key=lambda item: item[1][1])
    onset_times = {pitch: [note[1] for _, note in notes]
                   for pitch, notes in by_pitch.items()}
    edges = []
    for pi, p in enumerate(pred):
        starts = onset_times.get(p[0], [])
        notes = by_pitch.get(p[0], [])
        for pos in range(bisect_left(starts, p[1] - .1), bisect_right(starts, p[1] + .1)):
            gi, g = notes[pos]
            edges.append((abs(p[1] - g[1]), pi, gi))
    edges.sort()
    used_p, used_g, errors = set(), set(), []
    for _, pi, gi in edges:
        if pi not in used_p and gi not in used_g:
            used_p.add(pi); used_g.add(gi)
            errors.append(abs((pred[pi][2] - pred[pi][1]) - (gt[gi][2] - gt[gi][1])))
    return len(used_p), len(pred) - len(used_p), len(gt) - len(used_g), errors, {p[0] for p in gt}

def collect_predictions(root, split, model, device, window, with_loss=False, frames_per_batch=64):
    cached = []
    loss_sum = count = 0
    for folder in selected_recordings(root, split):
        reference = event_reference(folder)
        if with_loss:
            labels = np.load(folder / 'labels.npy', mmap_mode='r')
            probabilities, this_loss, this_count = infer_video(
                model, folder, device, window, labels=labels, frames_per_batch=frames_per_batch)
            loss_sum += this_loss
            count += this_count
        else:
            probabilities = infer_video(model, folder, device, window, frames_per_batch=frames_per_batch)
        cached.append((reference, probabilities))
    if not cached:
        raise ValueError(f'No completed recordings in {root / split}')
    return cached, loss_sum / count if with_loss else None

def evaluate_cached(cached, thresholds):
    summaries = {}
    for on, off in thresholds:
        tp = fp = fn = 0
        errors = []
        covered = set()
        for reference, probs in cached:
            a, b, c, d, e = score_events(reference, probs, on, off)
            tp += a; fp += b; fn += c; errors.extend(d); covered.update(e)
        precision = tp / max(1, tp + fp)
        recall = tp / max(1, tp + fn)
        summaries[(on, off)] = {
            'precision': precision, 'recall': recall,
            'f1': 2 * precision * recall / max(1e-9, precision + recall),
            'matched': tp, 'false_positives': fp, 'missed': fn,
            'mean_duration_error_seconds': float(np.mean(errors)) if errors else None,
            'pitch_coverage': sorted(covered),
            'unrepresented_pitches': sorted(set(range(21, 109)) - covered),
        }
    return summaries

# A small fixed grid chooses epochs; a broader independent on/off grid is used
# once on the selected validation checkpoint. Test recordings are never tuned on.
EPOCH_THRESHOLDS = [(on, on * fraction) for on in (.10, .20, .30, .40, .50, .65, .80)
                    for fraction in (.50, .80)]
FINAL_THRESHOLDS = [
    (round(on / 100, 2), round(on * fraction / 100, 3))
    for on in range(10, 91, 5) for fraction in (.40, .60, .80)
]


def training_config(args):
    return {'batch': args.batch, 'lr': args.lr,
            'patience': args.patience, 'min_delta': args.min_delta,
            'selection_metric': 'validation_onset_f1',
            'hands': args.hands,
            'representation': REPRESENTATION,
            'data_signature': args.data_signature}

def fit(root, output, window, args, device):
    """Select best weights by validation onset F1; retain BCE as a diagnostic."""
    name = f'keynet_hands_{window}' if args.hands else f'keynet_{window}'
    checkpoint_path = output / f'{name}.pt'
    model = KeyNet(window, hands=args.hands).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    config = training_config(args)
    history, start_epoch, best, best_epoch, stale = [], 0, -1., 0, 0
    best_state, best_threshold = None, None
    if checkpoint_path.exists():
        saved = torch.load(checkpoint_path, map_location=device, weights_only=True)
        if saved.get('representation') != REPRESENTATION:
            raise ValueError('Old per-key checkpoint; choose a fresh run')
        if saved.get('window') != window:
            raise ValueError(f'Window mismatch in {checkpoint_path}')
        if saved.get('config') != config:
            raise ValueError(f'{checkpoint_path} uses different training settings. '
                             'Choose a fresh run to change the experiment.')
        history = saved['history']
        start_epoch = saved['epoch']
        best = saved['best_event_f1']
        best_epoch = saved['best_epoch']
        stale = saved['stale_epochs']
        best_state = saved['state_dict']
        best_threshold = tuple(saved['best_threshold'])
        model.load_state_dict(saved.get('last_state_dict', best_state))
        optimizer.load_state_dict(saved['optimizer_state_dict'])
        if saved.get('completed') and saved.get('stopped_early'):
            model.load_state_dict(best_state)
            print(f'window={window}: checkpoint complete, best epoch {best_epoch}; '
                  'reusing event-F1-selected weights', flush=True)
            return model, history
        print(f'window={window}: resuming at epoch {start_epoch + 1}', flush=True)

    train = RecordingDataset(root, 'train', window, hands=args.hands)
    loader = DataLoader(train, batch_size=args.batch, shuffle=True,
                        pin_memory=device.type == 'cuda',
                        num_workers=args.workers, persistent_workers=args.workers > 0)
    pos_weight = min(8., max(1., (len(train) * 88 - train.positive_count) /
                                 max(1, train.positive_count)))
    positive_weight = torch.tensor(pos_weight, dtype=torch.float32, device=device)
    print(f'train frames {len(train)}, positive-key weight {pos_weight:.2f}; '
          'validation uses all full-keyboard frames', flush=True)

    def save(epoch, completed, stopped_early=False):
        current = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        record = {'window': window, 'state_dict': best_state, 'last_state_dict': current,
                  'optimizer_state_dict': optimizer.state_dict(), 'history': history,
                  'epoch': epoch, 'best_epoch': best_epoch, 'best_event_f1': best,
                  'best_threshold': best_threshold, 'stale_epochs': stale,
                  'config': config, 'representation': REPRESENTATION,
                  'completed': completed, 'stopped_early': stopped_early}
        temporary = checkpoint_path.with_suffix('.pt.tmp')
        torch.save(record, temporary)
        temporary.replace(checkpoint_path)

    from itertools import count
    for epoch in count(start_epoch):
        model.train()
        running = 0.
        for item in loader:
            x, y = item[0].to(device, non_blocking=True), item[-1].to(device, non_blocking=True)
            extra = (item[1].to(device, non_blocking=True),) if args.hands else ()
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.binary_cross_entropy_with_logits(
                model(x, *extra), y, pos_weight=positive_weight)
            loss.backward()
            optimizer.step()
            running += loss.item()
        cached, valid_loss = collect_predictions(root, 'valid', model, device, window,
                                                 with_loss=True, frames_per_batch=args.eval_batch)
        onset = evaluate_cached(cached, EPOCH_THRESHOLDS)
        threshold = max(onset, key=lambda key: onset[key]['f1'])
        event_f1 = onset[threshold]['f1']
        train_loss = running / len(loader)
        history.append({'epoch': epoch + 1, 'train_loss': train_loss,
                        'valid_loss': valid_loss, 'valid_onset_f1': event_f1})
        print(f'window={window} epoch={epoch+1} train={train_loss:.4f} '
              f'valid_bce={valid_loss:.4f} valid_onset_f1={event_f1:.4f}',
              flush=True)
        previous_best = best
        if event_f1 > best:
            best, best_epoch, best_threshold = event_f1, epoch + 1, threshold
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        stale = 0 if event_f1 > previous_best + args.min_delta else stale + 1
        stopped_early = stale >= args.patience
        save(epoch + 1, completed=stopped_early, stopped_early=stopped_early)
        if stopped_early:
            print(f'window={window}: early stop at epoch {epoch+1}; '
                  f'best epoch {best_epoch} (validation onset F1={best:.4f})',
                  flush=True)
            break
    model.load_state_dict(best_state)
    return model, history


def assert_onnx_probability_parity(actual, expected):
    """Compare the press probabilities used by the decoder, including tiny logits."""
    if actual.shape != expected.shape:
        raise AssertionError(f'ONNX output shape {actual.shape} != PyTorch {expected.shape}')
    if not np.isfinite(actual).all() or not np.isfinite(expected).all():
        raise AssertionError('ONNX or PyTorch produced non-finite logits')
    actual_prob = torch.from_numpy(actual).sigmoid().numpy()
    expected_prob = torch.from_numpy(expected).sigmoid().numpy()
    np.testing.assert_allclose(actual_prob, expected_prob, rtol=1e-3, atol=1e-5)


def export_onnx_model(model, window, output):
    """Export best weights and validate the Android-compatible ONNX file."""
    import onnx
    import onnxruntime as ort
    import numpy as np

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    name = f'keynet_hands_{window}' if model.hands else f'keynet_{window}'
    path = output / f'{name}.onnx'
    temporary = output / f'{name}.onnx.tmp'
    model = model.cpu().eval()
    sample = torch.zeros(4, window, MODEL_HEIGHT, MODEL_WIDTH, dtype=torch.float32)
    hint_sample = torch.zeros(4, HINT_SIZE, dtype=torch.float32)
    inputs = (sample, hint_sample) if model.hands else (sample,)
    input_names = ['frames', 'fingertips'] if model.hands else ['frames']
    dynamic_shapes = {name: {0: torch.export.Dim('batch', min=1, max=16)}
                      for name in input_names}
    try:
        torch.onnx.export(
            model, inputs, str(temporary),
            input_names=input_names, output_names=['logits'],
            dynamic_shapes=dynamic_shapes,
            opset_version=18, dynamo=True, external_data=False)

        graph = onnx.load(str(temporary))
        onnx.checker.check_model(graph)
        assert graph.ir_version <= 10, f'Android ONNX Runtime 1.20 supports IR <=10, got {graph.ir_version}'
        opset = next(item.version for item in graph.opset_import if item.domain in ('', 'ai.onnx'))
        assert opset <= 21, f'Android ONNX Runtime 1.20 supports opset <=21, got {opset}'
        assert [item.name for item in graph.graph.input] == input_names
        assert [item.name for item in graph.graph.output] == ['logits']
        assert graph.graph.input[0].type.tensor_type.shape.dim[0].dim_param, 'Frame batch must be dynamic'

        session = ort.InferenceSession(str(temporary), providers=['CPUExecutionProvider'])
        for count in (1, 3, 8):
            batch = torch.linspace(0, 1, count * window * MODEL_HEIGHT * MODEL_WIDTH,
                                   dtype=torch.float32).reshape(
                                       count, window, MODEL_HEIGHT, MODEL_WIDTH)
            hint = torch.zeros(count, HINT_SIZE)
            if model.hands:
                hint[:, 88] = 1
                hint[:, 40:43] = .8
            with torch.inference_mode():
                expected = model(batch, hint).numpy() if model.hands else model(batch).numpy()
            feeds = {'frames': batch.numpy()}
            if model.hands:
                feeds['fingertips'] = hint.numpy()
            actual = session.run(['logits'], feeds)[0]
            assert_onnx_probability_parity(actual, expected)
            assert actual.shape == (count, 88)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    print(f'window={window}: ONNX verified against PyTorch for 1, 3, 8 full-keyboard frames; '
          f'opset={opset}, IR={graph.ir_version}, {path.stat().st_size / 1e6:.2f} MB',
          flush=True)
    return path


import matplotlib.pyplot as plt

def audit_cached_split(root, split):
    records = [folder / 'done.json' for folder in selected_recordings(root, split)]
    if not records:
        raise ValueError(f'No cached {split} recordings')
    total_keys = total_positive = aligned = eligible = 0
    pitches = set()
    example = None
    for marker in records:
        folder = marker.parent
        frame = np.load(folder / 'frames.npy', mmap_mode='r')
        labels = np.load(folder / 'labels.npy', mmap_mode='r')
        times = np.load(folder / 'times.npy')
        groups = np.load(folder / 'groups.npy')
        assert frame.shape == (len(times), MODEL_HEIGHT, MODEL_WIDTH)
        assert labels.shape == (len(times), 88) and groups.shape == (len(times),)
        assert np.all(times[1:] >= times[:-1])
        assert set(np.unique(labels)).issubset({0, 1})
        total_keys += labels.size
        total_positive += int(labels.sum())
        for onset, offset, pitch in json.loads(marker.read_text())['ground_truth']:
            idx = int(np.searchsorted(times, onset, side='left'))
            if idx >= len(times) or times[idx] >= offset:
                continue  # No sampled frame during this short note or segment.
            if idx > 0 and groups[idx] == groups[idx-1] and times[idx] - onset <= .08:
                eligible += 1
                aligned += int(labels[idx, pitch-21] == 1)
                pitches.add(pitch)
                if example is None and 2 <= idx < len(times)-3:
                    example = (folder, idx, pitch)
    print(f'{split}: {len(records)} recordings, {total_keys:,} labeled keys, '
          f'{total_positive/max(1,total_keys):.2%} pressed, '
          f'{len(pitches)}/88 onset pitches; '
          f'onset/frame label agreement {aligned}/{eligible}')
    if eligible and aligned < eligible:
        print('Inspect mismatches: short notes, frame timing, cache revision, or whole-frame alignment.')
    return example


def audit_dataset(root, output):
    audit_cached_split(root, 'train')
    example = audit_cached_split(root, 'valid')
    if example is not None:
        folder, index, pitch = example
        frames = np.load(folder / 'frames.npy', mmap_mode='r')
        labels = np.load(folder / 'labels.npy', mmap_mode='r')
        times = np.load(folder / 'times.npy')
        fig, axes = plt.subplots(3, 1, figsize=(15, 4))
        for ax, offset in zip(axes, (-1, 0, 1)):
            j = index + offset
            ax.imshow(frames[j], cmap='gray', vmin=0, vmax=255, aspect='auto')
            ax.set_title(f'MIDI {pitch} / {times[j]:.2f}s / pressed={labels[j,pitch-21]}')
            ax.axis('off')
        fig.suptitle(f'Whole-keyboard validation frames: {folder.name}')
        plt.tight_layout()
        fig.savefig(output / 'cache_audit.png', dpi=140)
        plt.close(fig)


def render_results(metrics, output):
    import pandas as pd
    import matplotlib.pyplot as plt

    rows = []
    for window, report in metrics.items():
        for split in ('validation', 'test'):
            m = report[split]
            rows.append({'frames': window, 'split': split,
                         'onset_precision': m['precision'], 'onset_recall': m['recall'],
                         'onset_F1_100ms': m['f1'],
                         'matched': m['matched'], 'false_positives': m['false_positives'],
                         'missed': m['missed'], 'mean_duration_error_s': m['mean_duration_error_seconds'],
                         'represented_pitches': len(m['pitch_coverage']),
                         'missing_pitches': m['unrepresented_pitches'],
                         'on/off thresholds': report['thresholds']})
    print(pd.DataFrame(rows).to_string(index=False))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, (window, report) in zip(axes, sorted(metrics.items())):
        history = pd.DataFrame(report['history'])
        if not history.empty:
            ax.plot(history['epoch'], history['train_loss'], marker='o', label='train')
            ax.plot(history['epoch'], history['valid_loss'], marker='o', label='validation')
            ax.legend()
        else:
            ax.text(.5, .5, 'Legacy loss history unavailable',
                    ha='center', va='center', transform=ax.transAxes)
        ax.set(title=f'{window}-frame key classifier', xlabel='Epoch', ylabel='BCE loss')
        if 'valid_onset_f1' in history and history['valid_onset_f1'].notna().any():
            right = ax.twinx()
            right.plot(history['epoch'], history['valid_onset_f1'], color='purple',
                       marker='x', label='validation onset F1')
            right.set_ylabel('Onset F1')
            right.set_ylim(0, 1)
        ax.grid(alpha=.25)
    plt.tight_layout()
    plt.savefig(output / 'loss_curves.png', dpi=160)
    plt.close(fig)
    if '3' in metrics:
        print('Held-out onset F1 target achieved:', metrics['3']['test']['f1'] >= .75)
    print('Mobile fps target: benchmark with the exported model on an Android device')


def archive_previous_run(output):
    from datetime import datetime, timezone
    from uuid import uuid4
    import shutil

    names = [f'{prefix}_{window}.{ext}' for prefix in ('keynet', 'keynet_hands') for window in (1, 3)
             for ext in ('pt', 'onnx', 'json')]
    names += ['metrics.json', 'loss_curves.png', 'cache_audit.png']
    existing = [output / name for name in names if (output / name).exists()]
    if not existing:
        return None
    archive = output / 'archives' / (
        datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '_' + uuid4().hex[:8])
    archive.mkdir(parents=True, exist_ok=False)
    for original in existing:
        shutil.move(str(original), str(archive / original.name))
    print(f'Archived {len(existing)} previous files in {archive}', flush=True)
    return archive


def build_report(window, selected, validation, test, history, checkpoint, data_signature, mode, args):
    on, off = selected
    return {'data_signature': data_signature,
            'thresholds': {'on': on, 'off': off},
            'validation': validation[selected], 'test': test, 'history': history,
            'validation_top_thresholds': [
                {'on': pair[0], 'off': pair[1], 'f1': validation[pair]['f1'],
                 'precision': validation[pair]['precision'], 'recall': validation[pair]['recall']}
                for pair in sorted(validation, key=lambda p: validation[p]['f1'], reverse=True)[:5]],
            'training': {'run_mode': mode,
                         'selection_metric': 'validation_onset_f1',
                         'best_validation_event_f1': checkpoint['best_event_f1'],
                         'epochs_completed': checkpoint['epoch'],
                         'best_epoch': checkpoint['best_epoch'],
                         'stopped_early': checkpoint['stopped_early'],
                         'patience': args.patience, 'min_delta': args.min_delta}}

