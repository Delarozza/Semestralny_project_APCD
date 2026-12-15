"""Integration checks for the real-data output of scripts/prepare_data.py."""

from pathlib import Path
import unittest

import numpy as np
import pandas as pd


OUTPUT = Path(__file__).resolve().parents[1] / "artifacts/data"


@unittest.skipUnless((OUTPUT / "dataset.npz").exists(), "spustite scripts/prepare_data.py")
class PreparedDataTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with np.load(OUTPUT / "dataset.npz") as data:
            cls.data = dict(data)
        cls.manifest = pd.read_csv(OUTPUT / "splits.csv")
        cls.grid = pd.read_csv(OUTPUT / "grid.csv")
        cls.cells = pd.read_csv(OUTPUT / "weekly_cells.csv")

    def test_grid_matches_raster(self):
        target = self.data["target"]
        self.assertEqual(target.shape[1:], (14, 18))
        np.testing.assert_array_equal(self.grid.cell_id, np.arange(252))
        np.testing.assert_array_equal(self.data["cell_ids"].ravel(), self.grid.cell_id)
        np.testing.assert_array_equal(self.grid.cell_id, self.grid.row * 18 + self.grid.col)
        np.testing.assert_allclose(self.grid.latitude, 42 + (self.grid.row + 0.5) * 0.5)
        np.testing.assert_allclose(self.grid.longitude, -125 + (self.grid.col + 0.5) * 0.5)
        self.assertFalse(self.cells.duplicated(["week", "row", "col"]).any())
        np.testing.assert_array_equal(target.ravel(), self.cells.observations)

    def test_windows_have_four_prior_weeks_and_disjoint_splits(self):
        weeks = self.data["weeks"]
        manifest = self.manifest
        self.assertTrue(manifest.sample_id.is_unique)
        np.testing.assert_array_equal(
            np.diff(weeks).astype("timedelta64[D]").astype(int), 7
        )
        self.assertEqual(set(manifest.split), {"train", "validation", "test"})
        indices_by_split = {}
        for sample in manifest.itertuples():
            first, target = sample.input_start_index, sample.target_index
            self.assertGreaterEqual(first, 0)
            self.assertLess(target, len(weeks))
            self.assertEqual(target - first, 4)
            self.assertEqual(sample.horizon_weeks, 1)
            self.assertEqual(str(weeks[first]), sample.input_start)
            self.assertEqual(str(weeks[target - 1]), sample.input_end)
            self.assertEqual(str(weeks[target]), sample.target_time)
            self.assertEqual(sample.sample_id, sample.target_time)
            indices_by_split.setdefault(sample.split, set()).update(range(first, target + 1))
        ordered = [indices_by_split[name] for name in ("train", "validation", "test")]
        for earlier, later in zip(ordered, ordered[1:]):
            self.assertLess(max(earlier), min(later))

    def test_missing_values_have_explicit_masks(self):
        data = self.data
        inputs = data["inputs"]
        weather_count = len(data["weather_names"])
        self.assertTrue(np.isfinite(inputs).all())
        np.testing.assert_array_equal(data["target_mask"], np.isfinite(data["fire"]))
        np.testing.assert_array_equal(inputs[:, 2], data["target_mask"])
        available = np.isfinite(data["weather"])
        np.testing.assert_array_equal(inputs[:, -weather_count:], available)
        self.assertTrue((inputs[:, 4:4 + weather_count][~available] == 0).all())
        self.assertTrue((inputs[:, 1][~data["target_mask"]] == 0).all())

    def test_scaling_uses_only_training_input_weeks(self):
        data = self.data
        train = self.manifest[self.manifest.split == "train"]
        weeks = sorted({
            week
            for sample in train.itertuples()
            for week in range(sample.input_start_index, sample.target_index)
        })
        raw = np.concatenate([
            data["target"][:, None],
            self.cells.fire_points.to_numpy().reshape(data["target"].shape)[:, None],
            data["weather"],
        ], axis=1)[weeks]
        continuous = [0, 3, *range(4, len(data["means"]))]
        expected_means = np.nanmean(raw, axis=(0, 2, 3))
        expected_scales = np.nanstd(raw, axis=(0, 2, 3))
        np.testing.assert_allclose(data["means"][continuous], expected_means, rtol=2e-6)
        np.testing.assert_allclose(
            data["scales"][continuous],
            np.where(expected_scales > 0, expected_scales, 1),
            rtol=2e-6,
        )


if __name__ == "__main__":
    unittest.main()
