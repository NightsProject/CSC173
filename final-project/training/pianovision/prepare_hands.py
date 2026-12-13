"""Build reusable fingertip hints from PianoVAM's MediaPipe hand tracks.

The dataset's Handskeleton JSON maps native video frame numbers to Left/Right
lists of 21 normalized (x, y, z) landmarks. Stream it: full files can be huge.
"""
import json
import os
from pathlib import Path
from urllib.request import urlopen
from urllib.parse import quote

import numpy as np

from .hands import FINGERTIPS, HAND_FEATURES, HINT_SIZE, fingertip_prior, key_boxes

DATASET_URL = 'https://huggingface.co/datasets/PianoVAM/PianoVAM_v1/resolve/main/'
BOXES = key_boxes()


def selected_recordings(root: Path, split: str):
    manifest = json.loads((root / 'manifest.json').read_text())
    folders = [root / split / row['stem'] for row in manifest if row['split'] == split]
    if not folders or any(not (folder / 'done.json').is_file() for folder in folders):
        raise ValueError(f'Missing selected {split} recordings in {root}')
    return folders


def skeleton_file(source_dir: Path, stem: str) -> Path:
    destination = source_dir / 'Handskeleton' / f'{stem}.json'
    if destination.is_file() and destination.stat().st_size:
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix('.json.part')
    try:
        with urlopen(DATASET_URL + quote(f'Handskeleton/{stem}.json'), timeout=120) as response, temporary.open('wb') as stream:
            import shutil
            shutil.copyfileobj(response, stream)
        if not temporary.stat().st_size:
            raise ValueError(f'Empty Handskeleton file: {stem}')
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)
    return destination


def sampled_hints(stream, times, native_fps, corners, width, height, boxes):
    """Match each cached frame to its native frame; stream JSON in order."""
    import ijson
    selected = np.rint(np.asarray(times, dtype=np.float64) * native_fps).astype(int)
    if np.any(np.diff(selected) < 0):
        raise ValueError('Cached frame indices must be ordered')
    hints = np.zeros((len(times), HINT_SIZE), np.float32)
    position = 0
    for key, hands in ijson.kvitems(stream, ''):
        frame = int(key)
        while position < len(selected) and selected[position] < frame:
            position += 1
        if position >= len(selected):
            break
        if selected[position] != frame:
            continue
        points = [(landmarks[index][0], landmarks[index][1])
                  for side in ('Left', 'Right')
                  if (landmarks := hands.get(side)) is not None and len(landmarks) == 21
                  for index in FINGERTIPS]
        hint = fingertip_prior(points, corners, width, height, boxes)
        while position < len(selected) and selected[position] == frame:
            hints[position] = hint
            position += 1
    return hints


def prepare_hand_cache(root: Path, source_dir: Path):
    """Fill only missing/incompatible hints using existing/downloaded hand tracks."""
    for split in ('train', 'valid', 'test'):
        for folder in selected_recordings(root, split):
            info = json.loads((folder / 'done.json').read_text())
            count = info['sampled_frames']
            destination = folder / 'fingertips.npy'
            if info.get('hand_features') == HAND_FEATURES and destination.exists():
                try:
                    existing = np.load(destination, mmap_mode='r', allow_pickle=False)
                    if existing.shape == (count, HINT_SIZE) and existing.dtype == np.float32:
                        del existing
                        print(f'Fingertips exist: {split}/{folder.name}', flush=True)
                        continue
                except (OSError, ValueError, EOFError):
                    pass
            skeleton = skeleton_file(source_dir, folder.name)
            timestamps = np.load(folder / 'times.npy', allow_pickle=False)
            if len(timestamps) != count:
                raise ValueError(f'Frame count disagrees with {folder}')
            # Older caches predate stored dimensions; standard PianoVAM video
            # is 1920x1080. New caches retain the actual decoded dimensions.
            with skeleton.open('rb') as stream:
                hints = sampled_hints(stream, timestamps, info['fps'], info['corners'],
                                      info.get('source_width', 1920),
                                      info.get('source_height', 1080), BOXES)
            temporary = destination.with_suffix('.npy.tmp')
            with temporary.open('wb') as stream:
                np.save(stream, hints)
            os.replace(temporary, destination)
            info['hand_features'] = HAND_FEATURES
            (folder / 'done.json').write_text(json.dumps(info))
            print(f'Fingertips prepared: {split}/{folder.name}: '
                  f'{int(hints[:, -1].sum())}/{count} frames with hands', flush=True)
