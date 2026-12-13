"""Testy ConvLSTM, maskovanej straty a exportu na syntetickych datach (vyzaduje torch)."""

from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

try:
    import torch
except ModuleNotFoundError:  # torch je v requirements-models.txt
    torch = None

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from apcd.data import Dataset  # noqa: E402
from apcd.synthetic import make_synthetic_dataset  # noqa: E402

if torch is not None:
    from apcd.convlstm import ConvLSTM  # noqa: E402
    from apcd.export import check_same_rows, read_predictions  # noqa: E402
    from apcd.training import (denormalize, masked_loss, masked_metrics, predict_split,  # noqa: E402
                               sanity_check, set_seed, split_tensors)


@unittest.skipIf(torch is None, "nainstalujte requirements-models.txt")
class ConvLSTMTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.dataset = Dataset(make_synthetic_dataset(cls.tmp.name))
        cls.train = split_tensors(cls.dataset, "train")
        cls.channels = cls.train.x.shape[2]

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def model(self):
        set_seed(0)
        return ConvLSTM(self.channels, (6, 6), 3)

    def test_output_shape(self):
        out = self.model()(self.train.x[:3])
        self.assertEqual(tuple(out.shape), (3, 14, 18))

    def test_rejects_wrong_rank(self):
        with self.assertRaises(ValueError):
            self.model()(self.train.x[0])

    def test_loss_ignores_cells_outside_mask(self):
        pred = torch.randn(2, 14, 18)
        target = torch.randn(2, 14, 18)
        mask = torch.rand(2, 14, 18) < 0.4
        base = masked_loss(pred, target, mask)
        noisy = torch.where(mask, target, target + 100)
        nan_pred = torch.where(mask, pred, torch.full_like(pred, float("nan")))
        self.assertAlmostEqual(float(base), float(masked_loss(pred, noisy, mask)), places=6)
        self.assertAlmostEqual(float(base), float(masked_loss(nan_pred, target, mask)), places=6)

    def test_loss_value_and_empty_mask(self):
        pred, target = torch.tensor([[1.0, 3.0]]), torch.tensor([[0.0, 0.0]])
        self.assertAlmostEqual(float(masked_loss(pred, target, torch.tensor([[True, False]]))), 1.0)
        self.assertEqual(float(masked_loss(pred, target, torch.tensor([[False, False]]))), 0.0)

    def test_gradient_is_zero_outside_mask(self):
        pred = torch.randn(1, 14, 18, requires_grad=True)
        mask = torch.zeros(1, 14, 18, dtype=torch.bool)
        mask[0, 2, 3] = True
        masked_loss(pred, torch.zeros_like(pred), mask).backward()
        self.assertEqual(int((pred.grad != 0).sum()), 1)

    def test_sanity_check_passes_and_keeps_weights(self):
        model = self.model()
        before = [p.clone() for p in model.parameters()]
        info = sanity_check(model, self.train, self.dataset, "mse", 1e-3, torch.device("cpu"))
        self.assertEqual(info["output_shape"][1:], [14, 18])
        for a, b in zip(before, model.parameters()):
            self.assertTrue(torch.equal(a, b))

    def test_predictions_nonnegative_original_units(self):
        preds = predict_split(self.model(), self.train, self.dataset, torch.device("cpu"))
        self.assertEqual(preds.shape, (len(self.train.x), 14, 18))
        self.assertTrue(np.isfinite(preds).all() and (preds >= 0).all())
        self.assertTrue((denormalize(torch.tensor([-1e6]), self.dataset) == 0).all())

    def test_masked_metrics(self):
        m = masked_metrics([1.0, 5.0], [0.0, 0.0], [True, False])
        self.assertEqual((m["n"], m["mae"], m["rmse"]), (1, 1.0, 1.0))
        self.assertIsNone(masked_metrics([1.0], [0.0], [False])["mae"])

    def test_script_exports_same_rows_for_both_models(self):
        import train_convlstm
        with tempfile.TemporaryDirectory() as tmp:
            config = Path(tmp) / "c.yaml"
            config.write_text(
                (ROOT / "configs/convlstm_smoke.yaml").read_text()
                .replace("artifacts/convlstm_smoke/predictions", f"{tmp}/pred")
                .replace("artifacts/convlstm_smoke", f"{tmp}/out")
                .replace("epochs: 3", "epochs: 1"))
            train_convlstm.main(["--config", str(config)])
            for split in ("validation", "test"):
                a = read_predictions(Path(tmp) / f"pred/persistence_last_week_{split}.csv")
                b = read_predictions(Path(tmp) / f"pred/convlstm_{split}.csv")
                check_same_rows(a, b)
                self.assertTrue((b.horizon == 1).all())
                self.assertEqual(list(a.sample_id.unique()), list(b.sample_id.unique()))
            first = (Path(tmp) / "pred/convlstm_test.csv").read_bytes()
            # rovnaky seed -> rovnake predikcie
            train_convlstm.main(["--config", str(config)])
            self.assertEqual(first, (Path(tmp) / "pred/convlstm_test.csv").read_bytes())
            # nacitanie ulozenych vah -> rovnake predikcie bez trenovania
            train_convlstm.main(["--config", str(config), "--weights", f"{tmp}/out/convlstm_best.pt"])
            self.assertEqual(first, (Path(tmp) / "pred/convlstm_test.csv").read_bytes())
            self.assertTrue((Path(tmp) / "out/metrics.json").exists())
            self.assertTrue((Path(tmp) / "out/run.json").exists())

    def test_selection_uses_validation_and_is_reproducible(self):
        import json
        import select_convlstm
        import train_convlstm
        with tempfile.TemporaryDirectory() as tmp:
            text = (ROOT / "configs/convlstm_search_smoke.yaml").read_text()
            text = text.replace("artifacts/convlstm_search_smoke", f"{tmp}/out").replace("epochs: 3", "epochs: 2")
            config = Path(tmp) / "search.yaml"
            config.write_text(text)
            select_convlstm.main(["--config", str(config)])
            info = json.loads((Path(tmp) / "out/selection.json").read_text())
            best = min(info["candidates"], key=lambda c: (c["validation_mae"], c["parameters"]))
            self.assertEqual(info["selected"], best["name"])
            self.assertEqual(info["seed"], 0)
            self.assertIn("total_seconds", info)
            self.assertIn("hardware", info)
            # zopakovanie z ulozenej konfiguracie da rovnake testovacie predikcie
            train_convlstm.main(["--config", str(Path(tmp) / "out/config_selected.yaml")])
            self.assertEqual((Path(tmp) / "out/predictions/convlstm_test.csv").read_bytes(),
                             (Path(tmp) / "out/repro/predictions/convlstm_test.csv").read_bytes())

    def test_merge_overrides_nested(self):
        from select_convlstm import merge
        merged = merge({"model": {"a": 1, "b": 2}, "x": 1}, {"model": {"b": 3}})
        self.assertEqual(merged, {"model": {"a": 1, "b": 3}, "x": 1})

    def test_check_same_rows_detects_mismatch(self):
        from apcd.export import build_predictions
        frame = build_predictions(self.dataset, "test", self.dataset.reference_prediction)
        with self.assertRaises(ValueError):
            check_same_rows(frame, frame.iloc[:-1])
        with self.assertRaises(ValueError):
            check_same_rows(frame, frame.assign(horizon=2))


if __name__ == "__main__":
    unittest.main()
