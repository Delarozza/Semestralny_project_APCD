"""Vyber a finalne trenovanie ConvLSTM podla validacnej mnoziny (APCD-06).

    python3 scripts/select_convlstm.py --config configs/convlstm_search.yaml

Kazdy kandidat z `candidates` sa natrenuje na trenovacej mnozine a porovna podla validacneho MAE
(testovacia mnozina sa na vyber nepouziva). Najlepsi kandidat sa ulozi vratane predikcii na validacii
a teste, vah, uplnej konfiguracie, pociatocneho seedu, casu a udajov o hardveri.
"""

import argparse
import copy
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from apcd.training import (get_device, masked_metrics, predict_split, sanity_check,  # noqa: E402
                           set_seed, split_tensors, train_model)
from train_convlstm import MODEL_NAME, build_model, export_and_score, load_dataset, resolve  # noqa: E402


def merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in override.items():
        out[key] = merge(out[key], value) if isinstance(value, dict) and isinstance(out.get(key), dict) else value
    return out


def hardware(device) -> dict:
    info = {"device": str(device), "cpu_count": os.cpu_count(), "torch_threads": torch.get_num_threads(),
            "platform": platform.platform(), "processor": platform.processor()}
    if device.type == "cuda":
        info["gpu"] = torch.cuda.get_device_name(device)
    return info


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/convlstm_search.yaml")
    args = parser.parse_args(argv)
    search = yaml.safe_load(args.config.read_text())
    candidates = search.pop("candidates")
    names = [c["name"] for c in candidates]
    if len(set(names)) != len(names):
        sys.exit("Nazvy kandidatov musia byt unikatne")

    device = get_device(search["device"])
    output, predictions_dir = resolve(search["output_dir"]), resolve(search["predictions_dir"])
    output.mkdir(parents=True, exist_ok=True)
    dataset = load_dataset(search, output)
    data = {n: split_tensors(dataset, n) for n in {"train", "validation", *search["splits"]}}
    channels = data["train"].x.shape[2]

    total_start = time.perf_counter()
    results, best = [], None
    for candidate in candidates:
        cfg = merge(search, {k: v for k, v in candidate.items() if k != "name"})
        set_seed(cfg["seed"])
        model = build_model(cfg, channels, device)
        t = cfg["train"]
        sanity_check(model, data["train"], dataset, t["loss"], t["lr"], device)
        print(f"\n=== kandidat {candidate['name']} (seed {cfg['seed']}) ===")
        started = time.perf_counter()
        run = train_model(model, data["train"], data["validation"], dataset,
                          epochs=t["epochs"], batch_size=t["batch_size"], lr=t["lr"],
                          weight_decay=t["weight_decay"], grad_clip=t["grad_clip"],
                          loss_kind=t["loss"], patience=t["patience"], device=device)
        seconds = time.perf_counter() - started
        val = masked_metrics(predict_split(model, data["validation"], dataset, device),
                             data["validation"].y.numpy(), data["validation"].mask.numpy())
        parameters = sum(p.numel() for p in model.parameters())
        row = {"name": candidate["name"], "overrides": {k: v for k, v in candidate.items() if k != "name"},
               "parameters": parameters, "best_epoch": run.best_epoch, "epochs_run": len(run.history),
               "train_seconds": round(seconds, 2), "validation_mae": val["mae"], "validation_rmse": val["rmse"]}
        results.append(row)
        print(f"-> validation MAE={val['mae']:.4f} RMSE={val['rmse']:.4f}, {seconds:.1f} s")
        # vyber iba podla validacneho MAE; pri zhode mensi model
        if best is None or (val["mae"], parameters) < (best["row"]["validation_mae"], best["row"]["parameters"]):
            best = {"row": row, "cfg": cfg, "model": model}

    winner, cfg, model = best["row"], best["cfg"], best["model"]
    print(f"\nVybrany kandidat: {winner['name']} (validation MAE={winner['validation_mae']:.4f})")
    torch.save(model.state_dict(), output / f"{MODEL_NAME}_best.pt")
    metrics = export_and_score(model, data, dataset, cfg, device, predictions_dir)
    total = time.perf_counter() - total_start

    selected = copy.deepcopy(cfg)
    selected["output_dir"] = str(Path(search["output_dir"]) / "repro")
    selected["predictions_dir"] = str(Path(search["output_dir"]) / "repro" / "predictions")
    (output / "config_selected.yaml").write_text(
        "# Vybrana konfiguracia (vystup scripts/select_convlstm.py). Zopakovanie:\n"
        "#   python3 scripts/train_convlstm.py --config <tento subor>\n" + yaml.safe_dump(selected, sort_keys=False))
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (output / "selection.json").write_text(json.dumps({
        "command": f"python3 scripts/select_convlstm.py --config {args.config.name}",
        "selection_rule": "najnizsie validacne MAE (povodne jednotky, pod maskou); pri zhode menej parametrov",
        "selected": winner["name"], "seed": cfg["seed"], "candidates": results,
        "final_parameters": selected, "test_metrics": metrics.get("test"),
        "total_seconds": round(total, 2), "hardware": hardware(device),
        "versions": {"python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__},
    }, indent=2))
    print(f"Ulozene: {output}\nPredikcie: {predictions_dir}\nOK")


if __name__ == "__main__":
    main()
