"""Spolocna logika trenovania a vyhodnotenia: tenzory, maskovana strata, kontroly, cyklus."""

import copy
import random
from dataclasses import dataclass, field

import numpy as np
import torch

from .data import H, LOOKBACK, W, Dataset


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_device(name: str) -> torch.device:
    if name.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(f"Zariadenie {name} nie je dostupne; nastavte device: cpu")
    return torch.device(name)


# --- data -------------------------------------------------------------------------------

@dataclass
class SplitTensors:
    sample_ids: list
    x: torch.Tensor      # [N, 4, C, 14, 18]
    y: torch.Tensor      # [N, 14, 18], povodne jednotky
    mask: torch.Tensor   # [N, 14, 18], bool


def split_tensors(dataset: Dataset, split: str) -> SplitTensors:
    samples = list(dataset.samples(split).itertuples())
    if not samples:
        raise ValueError(f"Mnozina {split!r} nema ziadne priklady")
    x = np.stack([dataset.conv_window(s) for s in samples]).astype(np.float32)
    idx = np.array([s.target_index for s in samples])
    y = np.nan_to_num(dataset.target[idx].astype(np.float32), nan=0.0)
    mask = dataset.target_mask[idx].astype(bool)
    return SplitTensors([s.sample_id for s in samples], torch.from_numpy(x),
                        torch.from_numpy(y), torch.from_numpy(mask))


def target_stats(dataset: Dataset) -> tuple[float, float]:
    """Priemer a smerodajna odchylka cielovej premennej (kanal 0) z trenovacich tyzdnov."""
    return float(dataset.arrays["means"][0]), float(dataset.arrays["scales"][0])


def normalize(y, dataset: Dataset):
    mean, scale = target_stats(dataset)
    return (y - mean) / scale


def denormalize(out, dataset: Dataset):
    """Spat do povodnych jednotiek; pocet zaznamov nemoze byt zaporny."""
    mean, scale = target_stats(dataset)
    return (out * scale + mean).clamp(min=0)


# --- strata a metriky --------------------------------------------------------------------

def masked_loss(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor,
                kind: str = "mse", delta: float = 1.0) -> torch.Tensor:
    """Priemer chyby iba cez bunky s `mask = True`. Bunky mimo masky nemaju vplyv ani na gradient."""
    if pred.shape != target.shape or pred.shape != mask.shape:
        raise ValueError(f"Tvary {tuple(pred.shape)}, {tuple(target.shape)}, {tuple(mask.shape)} sa lisia")
    mask = mask.bool()
    # torch.where (a nie nasobenie): NaN/inf mimo masky nesmie prejst do gradientu
    safe_pred = torch.where(mask, pred, torch.zeros_like(pred))
    safe_target = torch.where(mask, target, torch.zeros_like(target))
    if kind == "mse":
        error = (safe_pred - safe_target) ** 2
    elif kind == "huber":
        error = torch.nn.functional.huber_loss(safe_pred, safe_target, reduction="none", delta=delta)
    else:
        raise ValueError(f"Neznama strata {kind!r}")
    error = torch.where(mask, error, torch.zeros_like(error))
    return error.sum() / mask.sum().clamp(min=1)


def masked_metrics(pred, target, mask) -> dict:
    """MAE a RMSE v povodnych jednotkach iba pod maskou."""
    pred, target, mask = (np.asarray(a) for a in (pred, target, mask))
    diff = (pred - target)[mask.astype(bool)]
    if diff.size == 0:
        return {"n": 0, "mae": None, "rmse": None}
    return {"n": int(diff.size), "mae": float(np.abs(diff).mean()),
            "rmse": float(np.sqrt((diff ** 2).mean()))}


# --- predikcia ---------------------------------------------------------------------------

@torch.no_grad()
def predict_split(model, data: SplitTensors, dataset: Dataset, device, batch_size: int = 64) -> np.ndarray:
    """Predikcie `[N, 14, 18]` v povodnych jednotkach."""
    model.eval()
    parts = []
    for start in range(0, len(data.x), batch_size):
        out = model(data.x[start:start + batch_size].to(device))
        parts.append(denormalize(out, dataset).cpu().numpy())
    return np.concatenate(parts).astype(np.float64)


def predictor_from_array(data: SplitTensors, predictions: np.ndarray):
    """Adapter pre `export.build_predictions`: `predict(sample) -> [14, 18]`."""
    lookup = {sid: predictions[i] for i, sid in enumerate(data.sample_ids)}
    return lambda sample: lookup[sample.sample_id]


# --- kontroly pred trenovanim -------------------------------------------------------------

def sanity_check(model, data: SplitTensors, dataset: Dataset, loss_kind: str, lr: float, device) -> dict:
    """Overi rozmery, maskovanu stratu a jeden krok trenovania. Pri chybe vyhodi `AssertionError`.

    Pracuje na kopii modelu, vahy povodneho modelu sa nemenia.
    """
    model = copy.deepcopy(model).to(device).train()
    batch = min(4, len(data.x))
    x = data.x[:batch].to(device)
    y = normalize(data.y[:batch], dataset).to(device)
    mask = data.mask[:batch].to(device)
    channels = x.shape[2]

    assert x.shape == (batch, LOOKBACK, channels, H, W), f"vstup {tuple(x.shape)}"
    out = model(x)
    assert out.shape == (batch, H, W), f"vystup {tuple(out.shape)}, ocakavane {(batch, H, W)}"
    assert torch.isfinite(out).all(), "vystup obsahuje NaN/inf"

    loss = masked_loss(out, y, mask, loss_kind)
    assert torch.isfinite(loss) and loss.ndim == 0, "strata nie je konecny skalar"

    # bunky mimo masky nesmu menit stratu
    outside = ~mask
    if outside.any():
        changed = torch.where(outside, y + 1000.0, y)
        assert torch.allclose(loss, masked_loss(out, changed, mask, loss_kind)), "strata zavisi od buniek mimo masky"
        changed = torch.where(outside, torch.full_like(out, float("nan")), out)
        assert torch.isfinite(masked_loss(changed, y, mask, loss_kind)), "NaN mimo masky prenikol do straty"

    # jeden krok optimalizacie
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    before = [p.detach().clone() for p in model.parameters()]
    optimizer.zero_grad()
    loss.backward()
    grads = [p.grad for p in model.parameters()]
    assert all(g is not None and torch.isfinite(g).all() for g in grads), "gradient je neplatny"
    optimizer.step()
    assert any(not torch.equal(b, p) for b, p in zip(before, model.parameters())), "krok nezmenil vahy"
    after = masked_loss(model(x), y, mask, loss_kind)
    assert torch.isfinite(after), "strata po kroku nie je konecna"
    return {"input_shape": list(x.shape), "output_shape": list(out.shape),
            "masked_cells": int(mask.sum()), "cells": int(mask.numel()),
            "loss_before": float(loss.detach()), "loss_after_one_step": float(after.detach())}


# --- trenovanie ---------------------------------------------------------------------------

@dataclass
class TrainResult:
    best_epoch: int
    best_state: dict
    history: list = field(default_factory=list)


def train_model(model, train: SplitTensors, validation: SplitTensors, dataset: Dataset, *,
                epochs, batch_size, lr, weight_decay=0.0, grad_clip=1.0, loss_kind="mse",
                patience=None, device, log=print) -> TrainResult:
    """Adam + maskovana strata. Najlepsia epocha sa vybera podla validacneho MAE (povodne jednotky)."""
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    y_train = normalize(train.y, dataset)
    result = TrainResult(best_epoch=-1, best_state=copy.deepcopy(model.state_dict()))
    best_mae, waited = float("inf"), 0
    for epoch in range(1, epochs + 1):
        model.train()
        order = torch.randperm(len(train.x))
        total, count = 0.0, 0
        for start in range(0, len(order), batch_size):
            idx = order[start:start + batch_size]
            mask = train.mask[idx].to(device)
            if not mask.any():
                continue
            loss = masked_loss(model(train.x[idx].to(device)), y_train[idx].to(device), mask, loss_kind)
            optimizer.zero_grad()
            loss.backward()
            if grad_clip:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            cells = int(mask.sum())
            total, count = total + float(loss.detach()) * cells, count + cells
        pred = predict_split(model, validation, dataset, device)
        val = masked_metrics(pred, validation.y.numpy(), validation.mask.numpy())
        row = {"epoch": epoch, "train_loss": total / max(count, 1),
               "validation_mae": val["mae"], "validation_rmse": val["rmse"]}
        result.history.append(row)
        log(f"epoch {epoch:3d}  train_loss={row['train_loss']:.4f}  val_MAE={val['mae']:.4f}  val_RMSE={val['rmse']:.4f}")
        if val["mae"] is not None and val["mae"] < best_mae:
            best_mae, waited = val["mae"], 0
            result.best_epoch, result.best_state = epoch, copy.deepcopy(model.state_dict())
        else:
            waited += 1
            if patience and waited >= patience:
                log(f"zastavene: {patience} epoch bez zlepsenia validacneho MAE")
                break
    model.load_state_dict(result.best_state)
    return result
