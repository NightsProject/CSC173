import argparse
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from scripts import prepare_dataset as prep


class OfflineSession:
    def get(self, *_args, **_kwargs):
        raise AssertionError('Existing source files must not be downloaded')


class PreparationTest(unittest.TestCase):
    def test_prompt_selects_source_only_or_cache_preparation(self):
        with patch('builtins.input', return_value='1'):
            self.assertEqual(prep.prompt_preparation_mode(), 'sources')
        with patch('builtins.input', return_value='2'):
            self.assertEqual(prep.prompt_preparation_mode(), 'cache')
        with patch('builtins.input', return_value='3'):
            with self.assertRaisesRegex(ValueError, 'Choose exactly'):
                prep.prompt_preparation_mode()

    def test_selection_is_reproducible_and_excludes_special_splits(self):
        rows = [{'record_time': str(i), 'split': split}
                for i, split in enumerate(('train', 'ext-train', 'train',
                                           'valid', 'valid', 'test', 'blurry'))]
        limits = {'train': 2, 'valid': 1, 'test': 1}
        selected = prep.select_rows(rows, limits, 42)
        self.assertEqual(selected, prep.select_rows(rows, limits, 42))
        self.assertEqual({s: sum(r['split'] == s for r in selected)
                          for s in prep.SPLITS}, limits)
        self.assertEqual(len(prep.select_rows(
            rows, {'train': None, 'valid': None, 'test': None}, 42)), 6)

    def test_prepares_and_reuses_saved_video_labels_and_corners(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            sources, cache = root / 'source', root / 'data'
            rows = {}
            for stem, split in [('a', 'train'), ('b', 'ext-train'),
                                ('c', 'valid'), ('d', 'test')]:
                row = {'record_time': stem, 'split': split,
                       'Point_LT': '0,0', 'Point_RT': '63,0',
                       'Point_RB': '63,31', 'Point_LB': '0,31'}
                rows[stem] = row
                (sources / 'TSV').mkdir(parents=True, exist_ok=True)
                (sources / 'Video').mkdir(parents=True, exist_ok=True)
                (sources / 'TSV' / f'{stem}.tsv').write_text(
                    'onset\tkey_offset\tframe_offset\tnote\tvelocity\n'
                    '0.2\t0.6\t0.6\t60\t100\n')
                video = sources / 'Video' / f'{stem}.mp4'
                writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*'mp4v'),
                                         30, (64, 32))
                self.assertTrue(writer.isOpened())
                for index in range(60):
                    writer.write(np.full((32, 64, 3), index * 3, np.uint8))
                writer.release()
            (sources / 'metadata.json').write_text(json.dumps(rows))
            args = argparse.Namespace(source_dir=sources, output=cache, train=1,
                                      valid=1, test=1, fps=15, seconds=1.,
                                      seed=42, list_only=False, mode='sources')
            with patch.object(prep.cv2, 'VideoCapture', side_effect=AssertionError('no preparation')):
                self.assertEqual(prep.prepare_dataset(args, OfflineSession()), [])
            self.assertFalse((cache / 'manifest.json').exists())
            args.mode = 'cache'
            manifest = prep.prepare_dataset(args, OfflineSession())
            self.assertEqual(len(manifest), 3)
            self.assertEqual({item['split'] for item in manifest},
                             {'train', 'valid', 'test'})
            item = manifest[0]
            folder = cache / item['split'] / item['stem']
            self.assertEqual(np.load(folder / 'frames.npy').shape, (15, 80, 624))
            self.assertEqual(np.load(folder / 'labels.npy').shape, (15, 88))
            self.assertEqual(np.load(folder / 'labels.npy')[4, 60 - 21], 1)
            self.assertEqual(json.loads((folder / 'done.json').read_text())['corners'],
                             [[0., 0.], [63., 0.], [63., 31.], [0., 31.]])
            self.assertEqual(json.loads((cache / 'manifest.json').read_text()), manifest)
            with patch.object(prep.cv2, 'VideoCapture', side_effect=AssertionError('cache reused')):
                self.assertEqual(prep.prepare_dataset(args, OfflineSession()), manifest)
            # An interrupted copy can leave done.json beside a truncated .npy.
            with (folder / 'frames.npy').open('r+b') as stream:
                stream.truncate(1024)
            args.repair_existing = True
            repaired = prep.prepare_dataset(args, OfflineSession())
            self.assertEqual(np.load(folder / 'frames.npy').shape, (15, 80, 624))
            self.assertEqual(repaired[0]['sampled_frames'], 15)
            self.assertEqual([entry['stem'] for entry in repaired],
                             [entry['stem'] for entry in manifest])
            args.repair_existing = False
            # A different frame rate rebuilds the cache from the same saved .mp4.
            args.fps = 20
            next_manifest = prep.prepare_dataset(args, OfflineSession())
            self.assertEqual(next_manifest[0]['sampled_frames'], 20)
            self.assertEqual(np.load(folder / 'frames.npy').shape, (20, 80, 624))

            # The same source/cache command optionally prepares MediaPipe hints.
            (sources / 'Handskeleton').mkdir()
            landmarks = [[.5, .5, 0.] for _ in range(21)]
            skeleton = {str(i): {'Left': landmarks if i == 2 else None,
                                 'Right': None} for i in range(60)}
            for entry in next_manifest:
                (sources / 'Handskeleton' / f"{entry['stem']}.json").write_text(
                    json.dumps(skeleton))
            args.hands = True
            with patch.object(prep.cv2, 'VideoCapture', side_effect=AssertionError('cache reused')):
                guided = prep.prepare_dataset(args, OfflineSession())
            self.assertTrue(all(row['hand_features'] ==
                                'fingertip_proximity_88_presence_v1' for row in guided))
            hints = np.load(folder / 'fingertips.npy')
            self.assertEqual(hints.shape, (20, 89))
            self.assertEqual(hints[:3, 88].tolist(), [0., 1., 0.])
            self.assertGreater(hints[1, :88].max(), 0)
            args.repair_existing = True
            with patch.object(prep.cv2, 'VideoCapture', side_effect=AssertionError('repair reused')):
                self.assertEqual(prep.prepare_dataset(args, OfflineSession()), guided)
            args.repair_existing = False
            with patch.object(prep.cv2, 'VideoCapture', side_effect=AssertionError('sources only')):
                args.mode = 'sources'
                self.assertEqual(prep.prepare_dataset(args, OfflineSession()), [])


if __name__ == '__main__':
    unittest.main()
