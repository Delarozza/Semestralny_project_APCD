"""Porovnanie na totoznych testovacich riadkoch (APCD-09)."""
import numpy as np
import pandas as pd

from .export import check_same_rows, validate_predictions

MODELS = ("persistence_last_week", "convlstm", "gconvlstm")
WEATHER_LABELS = ("low", "medium", "high", "missing")


def load_aligned(dataset, split, directory, graph_directory=None):
    frames = {}
    for model in MODELS:
        source = graph_directory if model == "gconvlstm" and graph_directory is not None else directory
        path = source / f"{model}_{split}.csv"
        frame = pd.read_csv(path, dtype={"sample_id": str, "target_time": str})
        if (not pd.api.types.is_integer_dtype(frame["cell_id"]) or
                not frame.cell_id.between(0, dataset.target.shape[1]*dataset.target.shape[2]-1).all()):
            raise ValueError(f"{path}: neplatne cell_id")
        frame = frame.sort_values(["sample_id", "cell_id"]).reset_index(drop=True)
        validate_predictions(frame, dataset, split)
        if frames:
            check_same_rows(frames[MODELS[0]], frame)
        frames[model] = frame
    return frames


def training_weather_thresholds(dataset):
    """Tercily iba z trenovacich vstupnych tyzdnov pod maskou."""
    weeks = sorted({i for sample in dataset.samples("train").itertuples()
                    for i in range(sample.input_start_index, sample.target_index)})
    result = {}
    for i, name in enumerate(dataset.arrays["weather_names"]):
        values = dataset.arrays["weather"][weeks, i]
        valid = dataset.target_mask[weeks] & np.isfinite(values)
        result[str(name)] = (np.quantile(values[valid], [1/3, 2/3]).tolist()
                             if valid.any() else [None, None])
    return result


def weather_group(values, thresholds):
    a, b = thresholds
    result = np.full(len(values), "missing", dtype=object)
    finite = np.isfinite(values)
    if a is not None:
        result[finite & (values <= a)] = "low"
        result[finite & (values > a) & (values <= b)] = "medium"
        result[finite & (values > b)] = "high"
    return result


def prepare_comparison(dataset, split, frames):
    reference = frames[MODELS[0]]
    frame = reference.drop(columns="y_pred").copy()
    for name in MODELS:
        check_same_rows(reference, frames[name])
        frame[name] = frames[name].y_pred.to_numpy()
    manifest = dataset.samples(split).set_index("sample_id")
    index = frame.sample_id.map(manifest.target_index).to_numpy()
    cell = frame.cell_id.to_numpy()
    w = dataset.target.shape[-1]
    fire = dataset.arrays["fire"][index, cell // w, cell % w]
    frame["fire_group"] = np.where(fire == 1, "yes", np.where(fire == 0, "no", "missing"))
    thresholds = training_weather_thresholds(dataset)
    for i, name in enumerate(dataset.arrays["weather_names"]):
        values = dataset.arrays["weather"][index, i, cell // w, cell % w]
        frame[str(name)] = weather_group(values, thresholds[str(name)])
    return frame.loc[frame["mask"]].reset_index(drop=True), thresholds


def score_groups(frame, weather_names):
    rows = []

    def add(dimension, group, subset):
        for model in MODELS:
            errors = subset[model].to_numpy(dtype=float) - subset.y_true.to_numpy(dtype=float)
            rows.append({"dimension": dimension, "group": group, "model": model,
                         "n": len(subset),
                         "mae": np.abs(errors).mean() if len(errors) else np.nan,
                         "rmse": np.sqrt(np.square(errors).mean()) if len(errors) else np.nan})

    add("overall", "all", frame)
    for fire in ("no", "yes", "missing"):
        add("fire", fire, frame[frame.fire_group == fire])
    for name in weather_names:
        for group in WEATHER_LABELS:
            subset = frame[frame[name] == group]
            add(name, group, subset)
            for fire in ("no", "yes", "missing"):
                add(f"fire_x_{name}", f"{fire}/{group}", subset[subset.fire_group == fire])
    return pd.DataFrame(rows)
