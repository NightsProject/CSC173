#!/usr/bin/env python3
"""Download PianoVAM's saved hand tracks and build selected 30 fps key hints."""
import argparse
from pathlib import Path
from pianovision.prepare_hands import prepare_hand_cache


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('PianoVision/data'))
    parser.add_argument('--source-dir', type=Path, default=Path('PianoVision/source'))
    args = parser.parse_args()
    prepare_hand_cache(args.data, args.source_dir)
