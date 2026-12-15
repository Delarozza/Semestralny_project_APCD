"""APCD-09: jednotne metriky, grafy a automaticky report v Markdown."""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from apcd.data import Dataset
from apcd.evaluation import MODELS, load_aligned, prepare_comparison, score_groups
from apcd.graph import build_graph

LABELS = {"persistence_last_week": "Persistence", "convlstm": "ConvLSTM", "gconvlstm": "GConvLSTM"}
COLORS = ["#64748b", "#2563eb", "#059669"]


def graph_plot(dataset, output):
    nodes, edges = build_graph(dataset.grid)
    pos = nodes.set_index("cell_id")[["longitude", "latitude"]]
    segments = [[pos.loc[e.source].to_numpy(), pos.loc[e.target].to_numpy()]
                for e in edges.itertuples()]
    fig, ax = plt.subplots(figsize=(8, 6), layout="constrained")
    ax.add_collection(LineCollection(segments, color="#94a3b8", linewidth=.6))
    ax.scatter(nodes.longitude, nodes.latitude, s=15, color=COLORS[2])
    ax.set(title=f"Graf mriezky: {len(nodes)} uzlov, {len(edges)} hran",
           xlabel="Zemepisna dlzka", ylabel="Zemepisna sirka", aspect="equal")
    fig.savefig(output / "graph.png", dpi=150)
    plt.close(fig)


def figures(dataset, frame, metrics, output):
    overall = metrics[metrics.dimension == "overall"].set_index("model").reindex(MODELS)
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), layout="constrained")
    for ax, metric in zip(axes, ["mae", "rmse"]):
        bars = ax.bar([LABELS[m] for m in MODELS], overall[metric], color=COLORS)
        ax.bar_label(bars, fmt="%.3f", padding=3)
        ax.set(title=metric.upper(), ylabel="Pocet zaznamov", ylim=(0, max(overall[metric])*1.18 + 1e-6))
        ax.grid(axis="y", alpha=.25)
    fig.savefig(output / "overall.png", dpi=150)
    plt.close(fig)

    # Po tyzdnoch: priemer cez bunky pod maskou.
    fig, ax = plt.subplots(figsize=(10, 4), layout="constrained")
    for model, color in zip(MODELS, COLORS):
        weekly = frame.assign(error=(frame[model] - frame.y_true).abs()).groupby("target_time").error.mean()
        ax.plot(np.arange(len(weekly)), weekly, label=LABELS[model], color=color)
    ticks = np.unique(np.linspace(0, len(weekly)-1, min(7, len(weekly))).astype(int))
    ax.set_xticks(ticks, list(weekly.index[ticks]), rotation=30, ha="right")
    ax.set(title="Testovacie MAE po tyzdnoch", ylabel="MAE (zaznamy)", xlabel="Cielovy tyzden")
    ax.legend()
    ax.grid(alpha=.25)
    fig.savefig(output / "weekly_mae.png", dpi=150)
    plt.close(fig)

    # Jednotna mierka pre vsetky modely, prazdne bunky su sive.
    maps = []
    shape = dataset.target.shape[1:]
    for model in MODELS:
        by_cell = frame.assign(error=(frame[model] - frame.y_true).abs()).groupby("cell_id").error.mean()
        arr = by_cell.reindex(np.arange(np.prod(shape))).to_numpy().reshape(shape)
        maps.append(arr)
    vmax = max(float(np.nanmax(a)) for a in maps)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad("#e2e8f0")
    for ax, model, values in zip(axes, MODELS, maps):
        im = ax.imshow(values, origin="lower", cmap=cmap, vmin=0, vmax=max(vmax, 1e-6),
                       extent=[-125, -116, 42, 49])
        ax.set(title=LABELS[model], xlabel="Dlzka")
    axes[0].set_ylabel("Sirka")
    fig.colorbar(im, ax=axes.tolist(), label="MAE (zaznamy)", shrink=.75)
    fig.savefig(output / "spatial_mae.png", dpi=150)
    plt.close(fig)

    # Vsetky meteorologicke priznaky a poziar, bez krizovych (tie ostavaju v CSV).
    dims = ["fire", *map(str, dataset.arrays["weather_names"])]
    fig, axes = plt.subplots(4, 2, figsize=(11, 11), layout="constrained")
    for ax, dim in zip(axes.flat, dims):
        table = metrics[metrics.dimension == dim]
        groups = list(table.group.unique())
        for i, (model, color) in enumerate(zip(MODELS, COLORS)):
            group_metrics = table[table.model == model].set_index("group").reindex(groups)
            ax.bar(np.arange(len(groups)) + (i-1)*.25, group_metrics.mae, width=.25,
                   label=LABELS[model], color=color)
        counts = table[table.model == MODELS[0]].set_index("group").reindex(groups).n
        ax.set_xticks(np.arange(len(groups)), [f"{g}\n(n={int(n)})" for g,n in zip(groups,counts)])
        ax.set(title=dim, ylabel="MAE")
        ax.grid(axis="y", alpha=.2)
    for ax in axes.flat[len(dims):]:
        ax.axis("off")
    axes.flat[0].legend(fontsize=8)
    fig.savefig(output / "grouped_mae.png", dpi=150)
    plt.close(fig)


def table(metrics):
    lines = ["| Skupina | n | Persistence MAE / RMSE | ConvLSTM MAE / RMSE | GConvLSTM MAE / RMSE |",
             "| --- | ---: | ---: | ---: | ---: |"]
    for (dim, group), subset in metrics.groupby(["dimension", "group"], sort=False):
        subset = subset.set_index("model")
        vals = []
        for model in MODELS:
            r = subset.loc[model]
            vals.append(f"{r.mae:.3f} / {r.rmse:.3f}" if r.n else "—")
        lines.append(f"| {dim}: {group} | {int(subset.iloc[0].n)} | " + " | ".join(vals) + " |")
    return "\n".join(lines)


def report(dataset, metrics, thresholds, output, synthetic, split):
    overall = metrics[metrics.dimension == "overall"].sort_values("mae")
    best = overall.iloc[0]
    baseline = overall[overall.model == MODELS[0]].iloc[0]
    difference = baseline.mae - best.mae
    status = ("**SYNTETICKE DATA – iba overenie pipeline, nie vysledok semestralneho experimentu.**"
              if synthetic else "**Vysledky na pripravenych realnych datach.**")
    # Zakladna sprava integruje audit A, metodu B a vysledky C; audit nie je synteticky.
    text = f"""# APCD – porovnanie ConvLSTM a GConvLSTM

{status}

## Ciel a data

Predikcia poctu zaznamov cicavcov v bunke za nasledujuci tyzden, z predchadzajucich styroch
tyzdnov. V realnom experimente pouzivame oblast 42–49° N, 125–116° W, mriezku 14 × 18,
rozdelenie 2019–2022 bez prekryvu casovych blokov a 16 vstupnych kanalov.
Audit zdrojov a volbu ciela popisuje [docs/data_audit.md](../../docs/data_audit.md).
Pocet zaznamov nenahradza meranie hustoty populacie ani pohyb jednotlivych zvierat.

## Modely a metodologia

Persistence: posledny pozorovany tyzden. ConvLSTM: priestorove konvolucie 3 × 3
a rekurentne LSTM. GConvLSTM: 252 uzlov v poradi cell_id; neorientovany graf
geograficky susednych buniek, normalizovana susednost so self-loops a grafove konvolucie v LSTM branach.
Oba modely pouzivaju spolocne vstupy, ciele, masky a rozdelenia. Vyber modelu a epochy
podla validacneho MAE; predikcie sa porovnavaju na totoznych riadkoch v mnozine {split}.
MAE a RMSE su v povodnych jednotkach; n je pocet kombinacii bunka–tyzden pod maskou.

![Graf](graph.png)

## Celkove vysledky

{table(overall)}

Najmensie MAE v tomto behu ma **{LABELS[best.model]}** ({best.mae:.3f});
rozdiel oproti persistence je {difference:.3f} zaznamu.
Poradie podla RMSE sa moze lisit. Nizsie su opisne metriky, nie test statistickej vyznamnosti.

![Celkove metriky](overall.png)
![Casove MAE](weekly_mae.png)
![Priestorove MAE](spatial_mae.png)

## Poziarne a meteorologicke podmienky

Skupiny fire yes/no oznacuju dostupne poziarne priznaky v cielovom tyzdni.
Meteorologicke low/medium/high su tercily zo **vstupnych trenovacich tyzdnov**:
hodnoty <= dolna hranica, medzi hranicami, nad hornou hranicou; chybajuce hodnoty zvlast.
Cielovy tyzden sa pouziva len na spatnu stratifikaciu, nie ako vstup modelu.
Pri n=0 metrika nie je definovana; male skupiny su potencialne nestabilne.

| Priznak | Dolna hranica | Horna hranica |
| --- | ---: | ---: |
"""
    for name, (a,b) in thresholds.items():
        text += f"| {name} | {a:.4g} | {b:.4g} |\n" if a is not None else f"| {name} | — | — |\n"
    text += "\n" + table(metrics[(metrics.dimension != "overall") & ~metrics.dimension.str.startswith("fire_x_")])
    text += """

![Rozdelenie MAE](grouped_mae.png)

Podrobne krizove skupiny poziar × pocasie su v `metrics_by_group.csv`.

## Obmedzenia a zaver

Pocet pozorovani zavisi od pozorovatelov, pristupnosti miesta, sezonnosti a pokrytia zdroja.
Nulovy pocet neznamena neprítomnost zvierat. Maska poziarneho pokrytia nezarucuje, ze
prebiehalo pozorovanie cicavcov. Rozdiely skupin nepreukazuju pricinnu suvislost
s poziarom. Graf je staticky a nezahrna bariery, nadmorsku vysku ani trasy jedincov.
Vysledky hodnotime ako predikciu zaznamenanej aktivity, nie ako model migracie.

"""
    if synthetic:
        text += "**Realny zaver vyzaduje oba povodne CSV a zopakovanie treningu a vyhodnotenia.**\n"
    (output / "report.md").write_text(text, encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "artifacts/data")
    parser.add_argument("--predictions-dir", type=Path, default=ROOT / "artifacts/predictions")
    parser.add_argument("--gconvlstm-dir", type=Path, help="Alternativny adresar grafovych predikcii (smoke)")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/evaluation")
    parser.add_argument("--split", choices=["validation", "test"], default="test")
    parser.add_argument("--synthetic", action="store_true", help="Oznac vyhodnotenie syntetiky")
    args = parser.parse_args(argv)
    dataset = Dataset(args.data_dir)
    frames = load_aligned(dataset, args.split, args.predictions_dir, args.gconvlstm_dir)
    frame, thresholds = prepare_comparison(dataset, args.split, frames)
    if frame.empty:
        raise ValueError("Ziadne platne testovacie bunky")
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    metrics = score_groups(frame, list(map(str, dataset.arrays["weather_names"])))
    metrics.to_csv(output / "metrics_by_group.csv", index=False)
    metrics[metrics.dimension == "overall"].to_csv(output / "metrics_overall.csv", index=False)
    (output / "weather_thresholds.json").write_text(json.dumps(thresholds, indent=2))
    synthetic = args.synthetic or "synthetic_data" in args.data_dir.parts
    (output / "evaluation.json").write_text(json.dumps({"synthetic": synthetic, "split": args.split,
        "n": len(frame), "models": list(MODELS), "data_dir": str(args.data_dir),
        "predictions_dir": str(args.predictions_dir), "gconvlstm_dir": str(args.gconvlstm_dir or args.predictions_dir)}, indent=2))
    graph_plot(dataset, output)
    figures(dataset, frame, metrics, output)
    report(dataset, metrics, thresholds, output, synthetic, args.split)
    print(metrics[metrics.dimension == "overall"].to_string(index=False))
    print(f"Vystupy: {output}")


if __name__ == "__main__":
    main()
