"""Overenie spustenia na CPU: dataset -> referencna predikcia -> export -> kontrola.

    python3 scripts/smoke_cpu.py --config configs/smoke.yaml
"""

import argparse
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from apcd.data import Dataset  # noqa: E402
from apcd.export import build_predictions, read_predictions, validate_predictions, write_predictions  # noqa: E402
from apcd.synthetic import make_synthetic_dataset  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/smoke.yaml")
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text())

    output = ROOT / cfg["output_dir"]
    if cfg["data"]["synthetic"]:
        data_dir = make_synthetic_dataset(output / "synthetic_data", cfg["data"]["n_weeks"], cfg["seed"])
    else:
        data_dir = ROOT / cfg["data"]["data_dir"]
    dataset = Dataset(data_dir)
    name = cfg["reference"]["name"]

    for split in cfg["splits"]:
        frame = build_predictions(dataset, split, dataset.reference_prediction)
        path = write_predictions(frame, output / "predictions" / f"{name}_{split}.csv")
        validate_predictions(read_predictions(path), dataset, split)
        masked = frame[frame["mask"]]
        mae = (masked.y_true - masked.y_pred).abs().mean()
        print(f"{split}: {len(frame)} riadkov, {len(masked)} pod maskou, MAE={mae:.3f} -> {path.relative_to(ROOT)}")
    print("OK: export je platny")


if __name__ == "__main__":
    main()
