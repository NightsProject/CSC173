import io
import json
import sys
import tempfile
from types import SimpleNamespace
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pianovision.hands import HAND_FEATURES, fingertip_prior
from pianovision.pipeline import BOXES, KeyNet, export_onnx_model
from pianovision.prepare_hands import sampled_hints
from training.tests.test_pipeline import synthetic_cache
from run import run


class HandGuidanceTest(unittest.TestCase):
    def test_native_frame_alignment_and_missing_hands(self):
        corners = [[0, 0], [1920, 0], [1920, 1080], [0, 1080]]
        landmarks = [[.5, .5, 0.] for _ in range(21)]
        rows = {str(i): {'Left': landmarks if i == 2 else None, 'Right': None}
                for i in range(5)}
        hints = sampled_hints(io.BytesIO(json.dumps(rows).encode()),
                              np.array([0., 1/30, 2/30], np.float32),
                              60., corners, 1920, 1080, BOXES)
        self.assertEqual(hints.shape, (3, 89))
        self.assertEqual(hints[:, 88].tolist(), [0., 1., 0.])
        self.assertGreater(hints[1, :88].max(), 0)

    def test_hand_gate_caps_far_keys_and_falls_back_when_missing(self):
        torch.set_num_threads(1)
        model = KeyNet(1, hands=True).eval()
        frame = torch.zeros(1, 1, 80, 624)
        missing = torch.zeros(1, 89)
        present = missing.clone()
        present[0, 88] = 1
        with torch.no_grad():
            baseline = model(frame, missing).sigmoid()
            guided = model(frame, present).sigmoid()
        self.assertEqual(baseline.shape, (1, 88))
        self.assertLessEqual(float(guided.max()), .251)

    def test_key_geometry_consistent_for_mapped_tips(self):
        corners = [[0, 0], [1920, 0], [1920, 1080], [0, 1080]]
        hint = fingertip_prior([(.5, .5)], corners, 1920, 1080, BOXES)
        self.assertEqual(hint[88], 1.)
        self.assertTrue(np.all((hint[:88] >= 0) & (hint[:88] <= 1)))

    def test_guided_model_exports_both_inputs(self):
        with tempfile.TemporaryDirectory() as directory:
            path = export_onnx_model(KeyNet(3, hands=True), 3, directory)
            import onnx
            graph = onnx.load(path)
            self.assertEqual([tensor.name for tensor in graph.graph.input],
                             ['frames', 'fingertips'])

    def test_guided_training_uses_local_cache(self):
        with tempfile.TemporaryDirectory() as directory:
            data, output = Path(directory) / 'data', Path(directory) / 'models'
            data.mkdir()
            manifest = synthetic_cache(data)
            for entry in manifest:
                folder = data / entry['split'] / entry['stem']
                np.save(folder / 'fingertips.npy', np.zeros((18, 89), np.float32))
                marker = folder / 'done.json'
                info = json.loads(marker.read_text())
                info['hand_features'] = HAND_FEATURES
                marker.write_text(json.dumps(info))
            opts = SimpleNamespace(data=data, output=output, fresh=True, device='cpu',
                windows=[3], batch=4, eval_batch=4, workers=0, lr=.001,
                patience=1, min_delta=.005, seed=42, audit=False, skip_export=False,
                hands=True)
            report = run(opts)
            self.assertIn('hands_3', report)
            self.assertTrue((output / 'keynet_hands_3.onnx').is_file())


if __name__ == '__main__':
    unittest.main()
