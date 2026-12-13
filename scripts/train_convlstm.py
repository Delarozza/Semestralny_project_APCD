"""Trenovanie ConvLSTM, referencna predikcia a spolocny export (APCD-05).

    python3 scripts/train_convlstm.py --config configs/convlstm.yaml
    python3 scripts/train_convlstm.py --config configs/convlstm.yaml --sanity-only
    python3 scripts/train_convlstm.py --config configs/convlstm.yaml --weights artifacts/convlstm/convlstm_best.pt

Postup: kontrola rozmerov, masky a jedneho kroku -> trenovanie (alebo nacitanie vah) ->
export ConvLSTM a referencnej predikcie pre rovnake `sample_id` a horizont -> metriky.
"""

import argparse
import json
import platform
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from apcd.convlstm import ConvLSTM  # noqa: E402
from apcd.data import Dataset  # noqa: E402
from apcd.export import (build_predictions, check_same_rows, read_predictions,  # noqa: E402
                         validate_predictions, write_predictions)
from apcd.synthetic import make_synthetic_dataset  # noqa: E402
from apcd.training import (get_device, masked_metrics, predict_split, predictor_from_array,  # noqa: E402
                           sanity_check, set_seed, split_tensors, train_model)

MODEL_NAME = "convlstm"


def resolve(path):
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def export_and_score(model, data, dataset, cfg, device, predictions_dir):
    """Zapise export ConvLSTM aj referencie pre kazdu mnozinu, skontroluje ho a vrati metriky."""
    reference_name, metrics = cfg["reference"]["name"], {}
    for split in cfg["splits"]:
        tensors = data[split]
        convlstm_pred = predict_split(model, tensors, dataset, device)
        exports = {
            MODEL_NAME: build_predictions(dataset, split, predictor_from_array(tensors, convlstm_pred)),
            reference_name: build_predictions(dataset, split, dataset.reference_prediction),
        }
        frames = {}
        for name, frame in exports.items():
            path = write_predictions(frame, predictions_dir / f"{name}_{split}.csv")
            frames[name] = read_predictions(path)
            validate_predictions(frames[name], dataset, split)
        check_same_rows(frames[reference_name], frames[MODEL_NAME])
        metrics[split] = {
            name: masked_metrics(f.y_pred.to_numpy(), f.y_true.to_numpy(), f["mask"].to_numpy())
            for name, f in frames.items()
        }
        for name, m in metrics[split].items():
            print(f"{split:10s} {name:22s} n={m['n']} MAE={m['mae']:.4f} RMSE={m['rmse']:.4f}")
    return metrics


def load_dataset(cfg, output):
    if cfg["data"]["synthetic"]:
        return Dataset(make_synthetic_dataset(output / "synthetic_data", cfg["data"]["n_weeks"], cfg["seed"]))
    data_dir = resolve(cfg["data"]["data_dir"])
    if not (data_dir / "dataset.npz").exists():
        sys.exit(f"Chyba {data_dir / 'dataset.npz'}. Najprv spustite: python3 scripts/prepare_data.py")
    return Dataset(data_dir)


def build_model(cfg, channels, device):
    m = cfg["model"]
    return ConvLSTM(channels, tuple(m["hidden_channels"]), m["kernel_size"], m["dropout"]).to(device)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/convlstm.yaml")
    parser.add_argument("--sanity-only", action="store_true", help="iba kontrola rozmerov, masky a jedneho kroku")
    parser.add_argument("--weights", type=Path, help="nacita vahy a preskoci trenovanie")
    args = parser.parse_args(argv)
    cfg = yaml.safe_load(args.config.read_text())

    set_seed(cfg["seed"])
    device = get_device(cfg["device"])
    output, predictions_dir = resolve(cfg["output_dir"]), resolve(cfg["predictions_dir"])
    output.mkdir(parents=True, exist_ok=True)

    dataset = load_dataset(cfg, output)
    data = {name: split_tensors(dataset, name) for name in {"train", "validation", *cfg["splits"]}}
    channels = data["train"].x.shape[2]
    model = build_model(cfg, channels, device)
    tcfg = cfg["train"]

    checks = sanity_check(model, data["train"], dataset, tcfg["loss"], tcfg["lr"], device)
    print("kontrola OK:", json.dumps(checks))
    if args.sanity_only:
        return

    if args.weights:
        model.load_state_dict(torch.load(resolve(args.weights), map_location=device))
        history, best_epoch, train_seconds = [], None, None
        print(f"vahy nacitane z {args.weights}")
    else:
        started = time.perf_counter()
        result = train_model(
            model, data["train"], data["validation"], dataset,
            epochs=tcfg["epochs"], batch_size=tcfg["batch_size"], lr=tcfg["lr"],
            weight_decay=tcfg["weight_decay"], grad_clip=tcfg["grad_clip"], loss_kind=tcfg["loss"],
            patience=tcfg["patience"], device=device,
        )
        train_seconds = time.perf_counter() - started
        history, best_epoch = result.history, result.best_epoch
        weights_path = output / f"{MODEL_NAME}_best.pt"
        torch.save(model.state_dict(), weights_path)
        print(f"najlepsia epocha {best_epoch}, vahy: {weights_path.relative_to(ROOT) if weights_path.is_relative_to(ROOT) else weights_path}")

    metrics = export_and_score(model, data, dataset, cfg, device, predictions_dir)
    shutil.copyfile(args.config, output / "config.yaml")
    command = f"python3 scripts/train_convlstm.py --config {args.config.relative_to(ROOT) if args.config.is_absolute() and args.config.is_relative_to(ROOT) else args.config}"
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (output / "run.json").write_text(json.dumps({
        "command": command, "seed": cfg["seed"], "device": str(device), "best_epoch": best_epoch, "train_seconds": train_seconds,
        "channels": channels, "sanity_check": checks, "history": history,
        "versions": {"python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__},
    }, indent=2))
    print("OK: export je platny, ConvLSTM a referencia maju rovnake riadky")


if __name__ == "__main__":
    main()
