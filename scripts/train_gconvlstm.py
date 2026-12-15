"""APCD-08: vyber GConvLSTM podla validacie, trenovanie a spolocny export."""
import argparse
import copy
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from apcd.graph import save_graph
from apcd.gconvlstm import GConvLSTM, GridGraphAdapter
from apcd.export import (build_predictions, check_same_rows, read_predictions,
                         validate_predictions, write_predictions)
from apcd.training import (get_device, masked_metrics, predict_split, predictor_from_array,
                           sanity_check, set_seed, split_tensors, train_model)
from train_convlstm import load_dataset, resolve
from select_convlstm import merge, hardware


def build_model(cfg, dataset, output, device):
    m = cfg["model"]
    adjacency = save_graph(dataset.grid, output, m["connectivity"])
    return GridGraphAdapter(GConvLSTM(dataset.inputs.shape[1], adjacency,
                                      tuple(m["hidden_channels"]), m["order"],
                                      m["dropout"])).to(device)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/gconvlstm.yaml")
    parser.add_argument("--weights", type=Path, help="Nacitanie vah namiesto trenovania")
    parser.add_argument("--sanity-only", action="store_true")
    args = parser.parse_args(argv)
    base = yaml.safe_load(args.config.read_text())
    candidates = base.pop("candidates", [{"name": "default"}])
    if not candidates or len({c["name"] for c in candidates}) != len(candidates):
        parser.error("Zadajte kandidatov s unikatnymi nazvami")
    if args.weights and len(candidates) != 1:
        parser.error("--weights vyzaduje konfiguraciu jedneho modelu")
    output, predictions = resolve(base["output_dir"]), resolve(base["predictions_dir"])
    output.mkdir(parents=True, exist_ok=True)
    dataset = load_dataset(base, output)
    train, val = (split_tensors(dataset, split) for split in ("train", "validation"))
    device = get_device(base["device"])
    if "threads" in base:
        torch.set_num_threads(base["threads"])

    best, rows = None, []
    started = time.perf_counter()
    for candidate in candidates:
        # Kandidati mozu menit len model a trenovanie, nie data alebo rozdelenie.
        overrides = {k: v for k, v in candidate.items() if k != "name"}
        if set(overrides) - {"model", "train"}:
            raise ValueError("Kandidat moze menit iba model a train")
        cfg = merge(base, overrides)
        set_seed(cfg["seed"])
        model = build_model(cfg, dataset, output / "graphs" / candidate["name"], device)
        t = cfg["train"]
        checks = sanity_check(model, train, dataset, t["loss"], t["lr"], device)
        print(f"{candidate['name']}: kontrola OK {checks}", flush=True)
        if args.sanity_only:
            continue
        start = time.perf_counter()
        if args.weights:
            model.load_state_dict(torch.load(resolve(args.weights), map_location=device))
            epoch, history = None, []
        else:
            run = train_model(model, train, val, dataset, epochs=t["epochs"],
                              batch_size=t["batch_size"], lr=t["lr"],
                              weight_decay=t["weight_decay"], grad_clip=t["grad_clip"],
                              loss_kind=t["loss"], patience=t["patience"], device=device)
            epoch, history = run.best_epoch, run.history
        score = masked_metrics(predict_split(model, val, dataset, device),
                               val.y.numpy(), val.mask.numpy())
        if score["mae"] is None or not np.isfinite(score["mae"]):
            raise ValueError("Validacia nema platne MAE")
        row = {"name": candidate["name"], "validation": score, "best_epoch": epoch,
               "parameters": sum(p.numel() for p in model.parameters()),
               "train_seconds": time.perf_counter() - start, "history": history,
               "sanity_check": checks, "config": cfg}
        rows.append(row)
        key = (score["mae"], row["parameters"])
        if best is None or key < best[0]:
            best = (key, row, copy.deepcopy(model.state_dict()))
    if args.sanity_only:
        return

    _, winner, state = best
    cfg = winner["config"]
    graph_dir = output / "graph"
    model = build_model(cfg, dataset, graph_dir, device)
    model.load_state_dict(state)
    torch.save(model.state_dict(), output / "gconvlstm_best.pt")
    metrics = {}
    # Testovacia mnozina sa nacita az po vybere.
    for split in cfg["splits"]:
        tensors = split_tensors(dataset, split)
        values = predict_split(model, tensors, dataset, device)
        frame = build_predictions(dataset, split, predictor_from_array(tensors, values))
        path = write_predictions(frame, predictions / f"gconvlstm_{split}.csv")
        frame = read_predictions(path)
        validate_predictions(frame, dataset, split)
        reference = build_predictions(dataset, split, dataset.reference_prediction)
        check_same_rows(reference, frame)
        metrics[split] = {"gconvlstm": masked_metrics(frame.y_pred, frame.y_true, frame["mask"])}
        print(split, metrics[split])
    selected = copy.deepcopy(cfg)
    selected["output_dir"] = str(Path(cfg["output_dir"]) / "repro")
    # Export reprodukcie nesmie prepisovat finalne predikcie.
    selected["predictions_dir"] = str(Path(selected["output_dir"]) / "predictions")
    (output / "config_selected.yaml").write_text(yaml.safe_dump(selected, sort_keys=False))
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False))
    (output / "selection.json").write_text(json.dumps({
        "synthetic": cfg["data"]["synthetic"], "selected": winner["name"],
        "selection_rule": "validacne MAE, pri zhode mensi pocet parametrov",
        "candidates": rows, "metrics": metrics, "seed": cfg["seed"],
        "hardware": hardware(device), "total_seconds": time.perf_counter() - started,
        "versions": {"python": platform.python_version(), "torch": torch.__version__,
                     "numpy": np.__version__},
    }, indent=2, allow_nan=False))
    print(f"Vybrany kandidat: {winner['name']}; vystup: {output}")


if __name__ == "__main__":
    main()
