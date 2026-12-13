"""Build the common weekly raster and initial analysis from both source CSVs."""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
FIRE = "Wildfire_Dataset.csv"
WILDLIFE = "wildlife_all_mammals_observations.csv"
BOUNDS = (42, 49, -125, -116)
START, END = pd.Timestamp("2019-05-06"), pd.Timestamp("2022-12-26")
WEEKS = pd.date_range(START, END, freq="W-MON", inclusive="left")
WEATHER = ["pr", "rmax", "tmmx", "vs", "vpd", "erc"]
LOOKBACK = 4
SPLITS = {
    "train": ("2019-05-06", "2021-06-28"),
    "validation": ("2021-07-05", "2021-12-27"),
    "test": ("2022-01-03", "2022-12-19"),
}


def read_region(path, date_col, columns):
    stats = {"rows": 0, "valid_coordinates_and_date": 0, "region_period_rows": 0}
    parts = []
    south, north, west, east = BOUNDS
    for part in pd.read_csv(path, usecols=columns, chunksize=250_000, low_memory=False):
        stats["rows"] += len(part)
        date = pd.to_datetime(part[date_col], format="%Y-%m-%d", errors="coerce")
        lat, lon = part["latitude"], part["longitude"]
        valid = date.notna() & lat.between(-90, 90) & lon.between(-180, 180)
        stats["valid_coordinates_and_date"] += int(valid.sum())
        keep = valid & (date >= START) & (date < END)
        keep &= (lat >= south) & (lat < north) & (lon >= west) & (lon < east)
        selected = part.loc[keep].rename(columns={date_col: "date"}).copy()
        selected["date"] = date[keep]
        stats["region_period_rows"] += len(selected)
        parts.append(selected)
    return pd.concat(parts, ignore_index=True), stats


def locate(frame, step):
    south, _, west, _ = BOUNDS
    return frame.assign(
        row=np.floor((frame.latitude - south) / step).astype(int),
        col=np.floor((frame.longitude - west) / step).astype(int),
        week=frame.date - pd.to_timedelta(frame.date.dt.weekday, unit="D"),
    )


def coverage_table(fire, wildlife):
    fire_week = fire.groupby(["week", "row", "col"]).fire.max()
    wildlife_week = wildlife.groupby(["week", "row", "col"]).size()
    status = fire_week.reindex(wildlife_week.index)
    return {
        "fire_cells": int(len(fire_week)),
        "wildlife_cells": int(len(wildlife_week)),
        "overlap": int(status.notna().sum()),
        "overlap_with_fire": int(status.eq(1).sum()),
        "overlap_without_fire": int(status.eq(0).sum()),
        "wildlife_records_in_overlap": int(wildlife_week[status.notna()].sum()),
    }


def export_dataset(fire, wildlife, out, step):
    south, north, west, east = BOUNDS
    height, width = round((north - south) / step), round((east - west) / step)
    keys = ["week", "row", "col"]
    index = pd.MultiIndex.from_product([WEEKS, range(height), range(width)], names=keys)
    weekly_fire = fire.groupby(keys).agg(
        fire=("fire", "max"), fire_points=("fire", "size"),
        **{name: (name, "mean") for name in WEATHER},
    ).reindex(index)
    cells = weekly_fire.join(wildlife.groupby(keys).size().rename("observations"))
    cells["observations"] = cells.observations.fillna(0).astype(int)
    cells["fire_available"] = cells.fire.notna()
    cells["fire_points"] = cells.fire_points.fillna(0).astype(int)
    cells.to_csv(out / "weekly_cells.csv")

    def array(columns):
        values = cells[columns].to_numpy(dtype=np.float32)
        return values.reshape(len(WEEKS), height, width, len(columns)).transpose(0, 3, 1, 2)

    features = ["observations", "fire", "fire_available", "fire_points", *WEATHER]
    raw = array(features)
    manifest_rows = []
    for split, (start, end) in SPLITS.items():
        indices = np.flatnonzero((WEEKS >= start) & (WEEKS <= end))
        for target in indices[LOOKBACK:]:
            manifest_rows.append({
                "sample_id": WEEKS[target].date().isoformat(),
                "split": split,
                "input_start_index": target - LOOKBACK,
                "target_index": target,
                "input_start": WEEKS[target - LOOKBACK].date().isoformat(),
                "input_end": WEEKS[target - 1].date().isoformat(),
                "target_time": WEEKS[target].date().isoformat(),
                "horizon_weeks": 1,
            })
    manifest = pd.DataFrame(manifest_rows)
    manifest.to_csv(out / "splits.csv", index=False)

    train = manifest.loc[manifest.split.eq("train")]
    start, stop = train.input_start_index.min(), train.target_index.max()
    continuous = [0, 3, *range(4, len(features))]
    train_inputs = raw[start:stop, continuous]
    means = np.zeros(len(features), dtype=np.float32)
    scales = np.ones(len(features), dtype=np.float32)
    means[continuous] = np.nanmean(train_inputs, axis=(0, 2, 3))
    standard_deviation = np.nanstd(train_inputs, axis=(0, 2, 3))
    scales[continuous] = np.where(standard_deviation > 0, standard_deviation, 1)
    if not np.isfinite(means).all() or not np.isfinite(scales).all():
        raise ValueError("A training feature has no finite observations.")
    normalized = (raw - means[None, :, None, None]) / scales[None, :, None, None]
    weather_available = np.isfinite(raw[:, 4:])
    inputs = np.concatenate([np.nan_to_num(normalized, nan=0), weather_available], axis=1)
    target = raw[:, 0]
    target_mask = (raw[:, 2] == 1) & np.isfinite(target)
    np.savez_compressed(
        out / "dataset.npz",
        inputs=inputs, target=target, target_mask=target_mask,
        fire=raw[:, 1], weather=raw[:, 4:], weeks=WEEKS.to_numpy(dtype="datetime64[D]"),
        feature_names=np.array(features + [f"{name}_available" for name in WEATHER]),
        weather_names=np.array(WEATHER), means=means, scales=scales,
        cell_ids=np.arange(height * width).reshape(height, width),
    )
    grid = pd.DataFrame([
        {"cell_id": row * width + col, "row": row, "col": col,
         "latitude": south + (row + 0.5) * step,
         "longitude": west + (col + 0.5) * step}
        for row in range(height) for col in range(width)
    ])
    grid.to_csv(out / "grid.csv", index=False)
    return cells, manifest


def analyze(cells, manifest, out):
    scored = cells.loc[cells.fire_available]
    groups = scored.groupby("fire").observations.agg(["size", "sum", "mean", "median"])
    groups.to_csv(out / "fire_groups.csv")
    comparable = scored.reset_index()
    comparable["period"] = comparable.week.dt.to_period("M")
    strata = comparable.groupby(["row", "col", "period", "fire"]).observations.agg(
        mean="mean", weeks="size",
    ).unstack("fire")
    columns = pd.MultiIndex.from_product([["mean", "weeks"], [0, 1]])
    pairs = strata.reindex(columns=columns).dropna(subset=[("mean", 0), ("mean", 1)])
    pairs.columns = ["mean_no", "mean_yes", "weeks_no", "weeks_yes"]
    pairs = pairs.astype({"weeks_no": int, "weeks_yes": int})
    pairs["difference_yes_minus_no"] = pairs.mean_yes - pairs.mean_no
    pairs.to_csv(out / "matched_fire_comparison.csv")
    summary = {
        "windows": manifest.groupby("split").size().to_dict(),
        "target_cells_by_split": {
            name: int(scored.index.get_level_values("week").isin(pd.to_datetime(group.target_time)).sum())
            for name, group in manifest.groupby("split")
        },
        "paired_cell_months": len(pairs),
        "paired_difference_in_mean_weekly_registrations": float(pairs.difference_yes_minus_no.mean()) if len(pairs) else None,
    }
    yearly = comparable.assign(year=comparable.week.dt.year)
    yearly.groupby(["year", "fire"]).observations.agg(["size", "sum", "mean"]).to_csv(
        out / "fire_groups_by_year.csv"
    )

    spatial = cells.groupby(["row", "col"])[["observations", "fire_available"]].sum()
    south, north, west, east = BOUNDS
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for ax, name, title in zip(axes, spatial.columns, ["Zaznamy o cicavcoch", "Tyzdne s poziarnymi datami"]):
        plotted = ax.imshow(spatial[name].unstack().to_numpy(), origin="lower",
                            extent=(west, east, south, north), aspect="auto")
        ax.set(title=title, xlabel="Zemepisna dlzka", ylabel="Zemepisna sirka")
        fig.colorbar(plotted, ax=ax)
    fig.savefig(out / "coverage.png", dpi=150)
    plt.close(fig)

    difference = pairs.groupby(["row", "col"]).difference_yes_minus_no.mean()
    difference = difference.reindex(spatial.index).unstack().to_numpy()
    limit = max(float(pairs.difference_yes_minus_no.abs().max()), 0.1) if len(pairs) else 1
    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    colors = plt.get_cmap("RdBu_r").with_extremes(bad="lightgray")
    plotted = ax.imshow(difference, origin="lower", extent=(west, east, south, north),
                        aspect="auto", cmap=colors, vmin=-limit, vmax=limit)
    ax.set(title="Porovnanie v rovnakej bunke a mesiaci",
           xlabel="Zemepisna dlzka", ylabel="Zemepisna sirka")
    fig.colorbar(plotted, ax=ax, label="Rozdiel zaznamov za tyzden (Yes minus No)")
    fig.savefig(out / "matched_fire_map.png", dpi=150)
    plt.close(fig)

    weekly = cells.groupby("week").observations.sum()
    fire_weekly = comparable.groupby(["week", "fire"]).observations.size().unstack(fill_value=0)
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True, layout="constrained")
    axes[0].plot(weekly.index, weekly)
    axes[0].set_ylabel("Zaznamy o cicavcoch")
    for flag, text in [(0, "Bez priznaku poziaru"), (1, "S priznakom poziaru")]:
        if flag in fire_weekly:
            axes[1].plot(fire_weekly.index, fire_weekly[flag], label=text)
    axes[1].set(xlabel="Tyzden", ylabel="Bunky s datami")
    axes[1].legend()
    fig.savefig(out / "weekly_coverage.png", dpi=150)
    plt.close(fig)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fire", type=Path, default=ROOT / FIRE / FIRE)
    parser.add_argument("--wildlife", type=Path, default=ROOT / WILDLIFE / WILDLIFE)
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/data")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    coordinates = ["latitude", "longitude"]
    fire, fire_stats = read_region(args.fire, "datetime", [*coordinates, "datetime", "Wildfire", *WEATHER])
    wildlife, animal_stats = read_region(
        args.wildlife, "observed_on",
        [*coordinates, "observed_on", "id", "scientific_name", "geoprivacy", "public_positional_accuracy"],
    )
    fire["fire"] = fire.pop("Wildfire").map({"Yes": 1, "No": 0})
    fire_stats["unknown_labels"] = int(fire.fire.isna().sum())
    fire = fire.dropna(subset=["fire"])
    fire_stats["duplicate_selected_rows"] = int(fire.duplicated().sum())
    fire = fire.drop_duplicates()
    for feature in WEATHER:
        fire[feature] = pd.to_numeric(fire[feature], errors="coerce")
    fire_stats["missing_weather"] = fire[WEATHER].isna().sum().to_dict()
    point_day = ["latitude", "longitude", "date"]
    grouped = fire.groupby(point_day)
    fire_stats["conflicting_point_day_labels"] = int(grouped.fire.nunique().gt(1).sum())
    fire = grouped.agg(fire=("fire", "max"), **{name: (name, "mean") for name in WEATHER}).reset_index()
    fire_stats["retained_point_days"] = len(fire)

    animal_stats["missing_ids"] = int(wildlife.id.isna().sum())
    wildlife = wildlife.dropna(subset=["id"])
    animal_stats["duplicate_ids"] = int(wildlife.id.duplicated().sum())
    wildlife = wildlife.drop_duplicates("id")
    accuracy = pd.to_numeric(wildlife.public_positional_accuracy, errors="coerce")
    obscured = wildlife.geoprivacy.isin(["obscured", "private"])
    animal_stats["missing_public_accuracy"] = int(accuracy.isna().sum())
    animal_stats["excluded_low_precision_or_obscured"] = int((obscured | accuracy.gt(10_000)).sum())
    wildlife = wildlife.loc[~obscured & ~accuracy.gt(10_000)]
    animal_stats["retained_records"] = len(wildlife)
    animal_stats["top_taxa"] = wildlife.scientific_name.value_counts().head(5).to_dict()

    coverage = {str(step): coverage_table(locate(fire, step), locate(wildlife, step))
                for step in (0.25, 0.5, 1.0)}
    step = 0.5
    cells, manifest = export_dataset(locate(fire, step), locate(wildlife, step), args.output, step)
    summary = analyze(cells, manifest, args.output)
    result = {"fire": fire_stats, "wildlife": animal_stats, "coverage": coverage, **summary}
    (args.output / "audit.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
