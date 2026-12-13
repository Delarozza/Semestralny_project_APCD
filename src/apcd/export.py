"""Spolocny export predikcii a jeho kontrola. Pouzivaju ho vsetky modely."""

from pathlib import Path

import numpy as np
import pandas as pd

from .data import N_CELLS, Dataset

COLUMNS = ["sample_id", "target_time", "cell_id", "horizon", "y_true", "y_pred", "mask"]


def build_predictions(dataset: Dataset, split: str, predict) -> pd.DataFrame:
    """Vytvori export pre jednu mnozinu.

    `predict(sample)` vrati pole `[14, 18]` v povodnych jednotkach (pocet zaznamov).
    """
    frames = []
    for sample in dataset.samples(split).itertuples():
        y_pred = np.asarray(predict(sample), dtype=np.float64)
        if y_pred.shape != dataset.target.shape[1:]:
            raise ValueError(f"{sample.sample_id}: predikcia ma tvar {y_pred.shape}")
        frames.append(pd.DataFrame({
            "sample_id": sample.sample_id,
            "target_time": sample.target_time,
            "cell_id": dataset.arrays["cell_ids"].ravel(),
            "horizon": sample.horizon_weeks,
            "y_true": dataset.target[sample.target_index].ravel().astype(np.float64),
            "y_pred": y_pred.ravel(),
            "mask": dataset.target_mask[sample.target_index].ravel(),
        }))
    return pd.concat(frames, ignore_index=True)[COLUMNS]


def write_predictions(frame: pd.DataFrame, path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    return path


def validate_predictions(frame: pd.DataFrame, dataset: Dataset, split: str) -> None:
    """Vyhodi `ValueError`, ak export nesuhlasi s datasetom."""
    if list(frame.columns) != COLUMNS:
        raise ValueError(f"Stlpce: {list(frame.columns)}, ocakavane {COLUMNS}")
    samples = dataset.samples(split)
    if len(frame) != len(samples) * N_CELLS:
        raise ValueError(f"Pocet riadkov {len(frame)}, ocakavane {len(samples) * N_CELLS}")
    if frame.duplicated(["sample_id", "cell_id"]).any():
        raise ValueError("Duplicitny kluc (sample_id, cell_id)")
    if set(frame.sample_id) != set(samples.sample_id):
        raise ValueError("sample_id nesuhlasi s splits.csv")
    if not frame["mask"].dtype == bool:
        raise ValueError("Stlpec mask musi byt boolean")
    if not np.isfinite(frame[["y_true", "y_pred"]].to_numpy(dtype=float)).all():
        raise ValueError("y_true a y_pred musia byt konecne (aj mimo masky)")
    if (frame.y_pred < 0).any():
        raise ValueError("y_pred musi byt nezaporne")
    if not (frame.horizon == 1).all():
        raise ValueError("horizon musi byt 1")
    by_id = samples.set_index("sample_id")
    target_index = frame.sample_id.map(by_id.target_index).to_numpy()
    cell = frame.cell_id.to_numpy()
    if not (frame.target_time == frame.sample_id.map(by_id.target_time)).all():
        raise ValueError("target_time nesuhlasi s splits.csv")
    expected_true = dataset.target[target_index, cell // 18, cell % 18]
    expected_mask = dataset.target_mask[target_index, cell // 18, cell % 18]
    if not np.allclose(frame.y_true, expected_true):
        raise ValueError("y_true nesuhlasi s datasetom")
    if not (frame["mask"].to_numpy() == expected_mask).all():
        raise ValueError("mask nesuhlasi s datasetom")


def read_predictions(path) -> pd.DataFrame:
    return pd.read_csv(path, dtype={"sample_id": str, "target_time": str}).astype({"mask": bool})


def check_same_rows(reference: pd.DataFrame, other: pd.DataFrame) -> None:
    """Overi, ze dva exporty maju rovnake identifikatory, bunky, horizont, `y_true` a masku.

    Porovnanie modelov je platne iba nad rovnakou mnozinou riadkov.
    """
    keys = ["sample_id", "target_time", "cell_id", "horizon", "mask"]
    if len(reference) != len(other):
        raise ValueError(f"Rozny pocet riadkov: {len(reference)} a {len(other)}")
    if not reference[keys].equals(other[keys]):
        raise ValueError("Exporty maju rozne sample_id, target_time, cell_id, horizon alebo mask")
    if not np.allclose(reference.y_true, other.y_true):
        raise ValueError("Exporty maju rozne y_true")
