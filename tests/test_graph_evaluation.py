"""APCD-07/08/09: graf, GConvLSTM a zhodne vyhodnotenie."""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from apcd.data import Dataset
from apcd.evaluation import MODELS, load_aligned, prepare_comparison, score_groups, training_weather_thresholds
from apcd.export import build_predictions, write_predictions
from apcd.graph import build_graph, normalized_adjacency
from apcd.synthetic import make_synthetic_dataset

try:
    import torch
except ModuleNotFoundError:
    torch = None
if torch is not None:
    from apcd.gconvlstm import GConvLSTM, GridGraphAdapter
    from apcd.training import sanity_check, set_seed, split_tensors


class GraphEvaluationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.dataset = Dataset(make_synthetic_dataset(cls.root / "data"))
        cls.nodes, cls.edges = build_graph(cls.dataset.grid)
        cls.support = normalized_adjacency(len(cls.nodes), cls.edges)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_graph(self):
        self.assertEqual(len(self.nodes), 252)
        self.assertEqual(len(self.edges), 472)
        pairs = set(zip(self.edges.source, self.edges.target))
        self.assertNotIn((17, 18), pairs)  # no wrap across rows
        self.assertIn((0, 18), pairs)
        self.assertIn((0, 1), pairs)
        self.assertFalse(self.edges.duplicated(["source", "target"]).any())
        np.testing.assert_allclose(self.support, self.support.T)
        self.assertTrue((np.diag(self.support) > 0).all())
        self.assertEqual(int((self.support > 0).sum()), 252 + 2*472)
        np.testing.assert_array_equal(self.nodes.cell_id, np.arange(252))

    def test_weather_thresholds_ignore_test(self):
        original = training_weather_thresholds(self.dataset)
        test_indices = self.dataset.samples("test").target_index.to_numpy()
        weather = self.dataset.arrays["weather"]
        old = weather[test_indices].copy()
        try:
            weather[test_indices] = 1000000
            self.assertEqual(original, training_weather_thresholds(self.dataset))
        finally:
            weather[test_indices] = old

    def test_groups_and_alignment(self):
        directory = self.root / "predictions"
        for name in MODELS:
            frame = build_predictions(self.dataset, "test", self.dataset.reference_prediction)
            if name == "gconvlstm":
                frame = frame.sample(frac=1, random_state=0)
            write_predictions(frame, directory / f"{name}_test.csv")
        frames = load_aligned(self.dataset, "test", directory)
        frame, _ = prepare_comparison(self.dataset, "test", frames)
        scores = score_groups(frame, self.dataset.arrays["weather_names"])
        for model in MODELS:
            rows = scores[scores.model == model]
            self.assertEqual(rows[rows.dimension == "overall"].n.iloc[0], len(frame))
            self.assertEqual(rows[rows.dimension == "fire"].n.sum(), len(frame))
            for weather in self.dataset.arrays["weather_names"]:
                self.assertEqual(rows[rows.dimension == weather].n.sum(), len(frame))
        self.assertEqual(scores[scores.dimension == "overall"].mae.nunique(), 1)

        path = directory / "gconvlstm_test.csv"
        broken = pd.read_csv(path)
        broken.loc[0, "cell_id"] = -1
        broken.to_csv(path, index=False)
        with self.assertRaises(ValueError):
            load_aligned(self.dataset, "test", directory)

    @unittest.skipIf(torch is None, "PyTorch required")
    def test_model_and_training(self):
        torch.set_num_threads(2)
        set_seed(0)
        data = split_tensors(self.dataset, "train")
        model = GConvLSTM(data.x.shape[2], self.support, (4, 4))
        adapter = GridGraphAdapter(model)
        x = data.x[:2]
        nodes = x.permute(0, 1, 3, 4, 2).reshape(2, 4, 252, -1)
        torch.testing.assert_close(adapter(x).reshape(2, 252), model(nodes))
        self.assertEqual(tuple(model(nodes).shape), (2, 252))
        self.assertTrue(torch.isfinite(model(nodes)).all())
        checks = sanity_check(adapter, data, self.dataset, "mse", .001, torch.device("cpu"))
        self.assertEqual(checks["output_shape"], [4, 14, 18])

    @unittest.skipIf(torch is None, "PyTorch required")
    def test_neighbor_influence(self):
        set_seed(0)
        model = GConvLSTM(1, self.support, (4,), order=2).eval()
        x = torch.zeros(1, 1, 252, 1)
        y1 = model(x)
        x[0, 0, 1, 0] = 10
        y2 = model(x)
        self.assertNotAlmostEqual(float(y1[0, 0].detach()), float(y2[0, 0].detach()), places=6)
        torch.testing.assert_close(y1[:, 251], y2[:, 251])


if __name__ == "__main__":
    unittest.main()
