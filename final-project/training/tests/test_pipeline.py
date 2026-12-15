import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from run import run, validate_cache  # noqa: E402
from pianovision.pipeline import KeyNet, RecordingDataset, assert_onnx_probability_parity  # noqa: E402


def synthetic_cache(root):
    manifest = []
    for split in ('train', 'valid', 'test'):
        stem = f'{split}-sample'
        folder = root / split / stem
        folder.mkdir(parents=True)
        frames = np.tile(np.arange(18, dtype=np.uint8)[:, None, None], (1, 80, 624))
        labels = np.zeros((18, 88), np.uint8)
        labels[9:14, 60 - 21] = 1
        np.save(folder / 'frames.npy', frames)
        np.save(folder / 'labels.npy', labels)
        np.save(folder / 'times.npy', np.arange(18, dtype=np.float32) / 30)
        np.save(folder / 'groups.npy', np.zeros(18, np.uint8))
        info = {'stem': stem, 'split': split, 'sample_fps': 30,
                'sampled_frames': 18, 'max_seconds': 0.6,
                'full_recording': False,
                'representation': 'full_keyboard_624x80_roi3x3_30fps_v2',
                'ground_truth': [[0.3, 0.46, 60]], 'note_counts': {'60': 1}}
        (folder / 'done.json').write_text(json.dumps(info))
        manifest.append({key: value for key, value in info.items() if key != 'ground_truth'})
    (root / 'manifest.json').write_text(json.dumps(manifest))
    return manifest


class LocalTrainingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_onnx_parity_ignores_irrelevant_extreme_logit_drift(self):
        expected = np.array([[-12.96824, 0., 1.3862944]], dtype=np.float32)
        actual = np.array([[-12.94790, 0., 1.3862944]], dtype=np.float32)
        assert_onnx_probability_parity(actual, expected)
        actual[0, 2] = 1.2  # A meaningful change near the 0.8 press threshold.
        with self.assertRaises(AssertionError):
            assert_onnx_probability_parity(actual, expected)
        actual[0, 2] = np.nan
        with self.assertRaisesRegex(AssertionError, 'non-finite'):
            assert_onnx_probability_parity(actual, expected)

    def test_manifest_controls_training_and_rejects_bad_cache(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = synthetic_cache(root)
            self.assertEqual(validate_cache(root)[0], manifest)
            self.assertEqual(len(RecordingDataset(root, 'train', 3)), 18)
            self.assertEqual(KeyNet(3)(torch.zeros(2, 3, 80, 624)).shape, (2, 88))
            # A stale completed recording must be ignored when absent from manifest.
            stale = root / 'train' / 'stale'
            stale.mkdir()
            (stale / 'done.json').write_text('{}')
            self.assertEqual(len(RecordingDataset(root, 'train', 1)), 18)
            frames_file = root / 'train' / 'train-sample' / 'frames.npy'
            with frames_file.open('r+b') as stream:
                stream.truncate(1024)
            with self.assertRaisesRegex(ValueError, r'corrupt cache file: .*frames\.npy'):
                validate_cache(root)
            np.save(frames_file, np.zeros((18, 80, 624), np.uint8))
            manifest[0]['sampled_frames'] = 19
            (root / 'manifest.json').write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, 'Manifest/cache mismatch'):
                validate_cache(root)

    def test_full_cpu_pipeline_exports_verified_onnx_and_resumes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data, output = root / 'data', root / 'models'
            data.mkdir()
            synthetic_cache(data)
            options = SimpleNamespace(
                data=data, output=output, fresh=True, device='cpu', windows=[1],
                batch=4, eval_batch=4, workers=0, lr=.001,
                patience=1, min_delta=.005, seed=42, audit=False, skip_export=False)
            report = run(options)
            self.assertIn('1', report)
            self.assertTrue((output / 'keynet_1.onnx').is_file())
            self.assertTrue((output / 'keynet_1.json').is_file())
            self.assertTrue((output / 'metrics.json').is_file())
            self.assertTrue((output / 'loss_curves.png').is_file())
            options.fresh = False
            resumed = run(options)
            self.assertEqual(report['1']['training']['best_epoch'],
                             resumed['1']['training']['best_epoch'])


if __name__ == '__main__':
    unittest.main()
