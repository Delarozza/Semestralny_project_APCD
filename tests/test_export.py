"""Testy formatu a exportu na syntetickych datach (bez realnych CSV)."""

from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from apcd.data import Dataset  # noqa: E402
from apcd.export import COLUMNS, build_predictions, read_predictions, validate_predictions, write_predictions  # noqa: E402
from apcd.synthetic import make_synthetic_dataset  # noqa: E402


class ExportTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.dataset = Dataset(make_synthetic_dataset(cls.tmp.name))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_window_shapes(self):
        sample = next(self.dataset.samples("train").itertuples())
        channels = self.dataset.inputs.shape[1]
        self.assertEqual(self.dataset.conv_window(sample).shape, (4, channels, 14, 18))
        self.assertEqual(self.dataset.graph_window(sample).shape, (4, 252, channels))

    def test_graph_window_keeps_cell_order(self):
        sample = next(self.dataset.samples("train").itertuples())
        conv, graph = self.dataset.conv_window(sample), self.dataset.graph_window(sample)
        cell = 3 * 18 + 5
        np.testing.assert_array_equal(graph[:, cell], conv[:, :, 3, 5])

    def test_reference_export_roundtrip(self):
        frame = build_predictions(self.dataset, "test", self.dataset.reference_prediction)
        self.assertEqual(list(frame.columns), COLUMNS)
        path = write_predictions(frame, Path(self.tmp.name) / "p.csv")
        validate_predictions(read_predictions(path), self.dataset, "test")

    def test_validator_rejects_bad_exports(self):
        good = build_predictions(self.dataset, "test", self.dataset.reference_prediction)
        for name, broken in {
            "missing_rows": good.iloc[:-1],
            "wrong_mask": good.assign(mask=~good["mask"]),
            "nan_pred": good.assign(y_pred=np.where(good.index == 0, np.nan, good.y_pred)),
            "wrong_true": good.assign(y_true=good.y_true + 1),
            "negative": good.assign(y_pred=-1.0),
        }.items():
            with self.subTest(name), self.assertRaises(ValueError):
                validate_predictions(broken, self.dataset, "test")


if __name__ == "__main__":
    unittest.main()
