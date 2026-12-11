"""Maly syntakticky dataset v rovnakom formate ako vystup `prepare_data.py`.

Sluzi len na overenie spustenia a formatu. Neobsahuje realne data a jeho vysledky
sa nesmu uvadzat ako vysledky experimentu.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from .data import H, LOOKBACK, W

WEATHER = ["pr", "rmax", "tmmx", "vs", "vpd", "erc"]
FEATURES = ["observations", "fire", "fire_available", "fire_points", *WEATHER]
SPLITS = {"train": 0.6, "validation": 0.15, "test": 0.25}


def make_synthetic_dataset(out, n_weeks=60, seed=0) -> Path:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    weeks = np.datetime64("2020-01-06") + 7 * np.arange(n_weeks)

    covered = rng.random((H, W)) < 0.5                      # bunky s poziarnym zdrojom
    fire_available = np.broadcast_to(covered, (n_weeks, H, W))
    fire = ((rng.random((n_weeks, H, W)) < 0.15) & fire_available).astype(np.float32)
    weather = rng.normal(size=(n_weeks, len(WEATHER), H, W)).astype(np.float32)
    weather[rng.random(weather.shape) < 0.05] = np.nan
    rate = 0.7 + 0.5 * np.sin(np.arange(n_weeks) / 8)[:, None, None] + 0.3 * fire
    target = rng.poisson(np.clip(rate, 0.05, None) * rng.uniform(0.2, 2, (H, W))).astype(np.float32)
    fire_points = (fire * rng.integers(1, 5, fire.shape)).astype(np.float32)

    raw = np.concatenate([
        target[:, None], fire[:, None], fire_available[:, None].astype(np.float32),
        fire_points[:, None], weather,
    ], axis=1)
    raw[:, 1][~fire_available] = np.nan                       # chybajuci poziarny zdroj
    mask = fire_available.copy()

    # rozdelenie na bloky: prve styri tyzdne bloku su historia
    manifest, edges, start = [], {}, 0
    for name, share in SPLITS.items():
        stop = start + int(n_weeks * share)
        edges[name] = (start, stop)
        for target_index in range(start + LOOKBACK, stop):
            manifest.append({
                "sample_id": str(weeks[target_index]), "split": name,
                "input_start_index": target_index - LOOKBACK, "target_index": target_index,
                "input_start": str(weeks[target_index - LOOKBACK]),
                "input_end": str(weeks[target_index - 1]),
                "target_time": str(weeks[target_index]), "horizon_weeks": 1,
            })
        start = stop
    manifest = pd.DataFrame(manifest)

    cont = [0, 3, *range(4, len(FEATURES))]
    train = raw[:edges["train"][1]][:, cont]
    means = np.zeros(len(FEATURES), np.float32)
    scales = np.ones(len(FEATURES), np.float32)
    means[cont] = np.nanmean(train, axis=(0, 2, 3))
    std = np.nanstd(train, axis=(0, 2, 3))
    scales[cont] = np.where(std > 0, std, 1)
    normalized = np.nan_to_num((raw - means[None, :, None, None]) / scales[None, :, None, None])
    inputs = np.concatenate([normalized, np.isfinite(raw[:, 4:])], axis=1).astype(np.float32)

    np.savez_compressed(
        out / "dataset.npz", inputs=inputs, target=raw[:, 0], target_mask=mask,
        fire=raw[:, 1], weather=raw[:, 4:], weeks=weeks,
        feature_names=np.array(FEATURES + [f"{n}_available" for n in WEATHER]),
        weather_names=np.array(WEATHER), means=means, scales=scales,
        cell_ids=np.arange(H * W).reshape(H, W),
    )
    manifest.to_csv(out / "splits.csv", index=False)
    pd.DataFrame([
        {"cell_id": r * W + c, "row": r, "col": c,
         "latitude": 42 + (r + 0.5) * 0.5, "longitude": -125 + (c + 0.5) * 0.5}
        for r in range(H) for c in range(W)
    ]).to_csv(out / "grid.csv", index=False)
    return out
