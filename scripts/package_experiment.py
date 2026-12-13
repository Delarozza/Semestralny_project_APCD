"""Zabali experiment do jedneho ZIP: konfiguracia, metriky, predikcie, navod. Vahy iba s `--with-weights`.

    python3 scripts/package_experiment.py --config configs/convlstm.yaml
"""

import argparse
import zipfile
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def resolve(path):
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/convlstm.yaml")
    parser.add_argument("--with-weights", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    output, predictions = resolve(cfg["output_dir"]), resolve(cfg["predictions_dir"])
    if not (output / "metrics.json").exists():
        raise SystemExit(f"Chyba {output / 'metrics.json'}; najprv spustite scripts/train_convlstm.py")

    files = [(args.config, "config.yaml")]
    files += [(output / n, n) for n in ("metrics.json", "run.json", "selection.json", "config_selected.yaml") if (output / n).exists()]
    files += [(p, f"predictions/{p.name}") for p in sorted(predictions.glob("*.csv"))]
    if args.with_weights:
        files += [(p, p.name) for p in sorted(output.glob("*.pt"))]
    target = resolve(args.out) if args.out else output / "experiment.zip"
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as archive:
        for source, name in files:
            archive.write(source, name)
        archive.writestr("REPRODUCE.txt", (
            "Zopakovanie experimentu z korena repozitara:\n"
            "  python3 -m pip install -r requirements-models.txt\n"
            "  python3 scripts/prepare_data.py\n"
            f"  python3 scripts/train_convlstm.py --config {args.config.name if args.config.parent == ROOT / 'configs' else args.config}\n"
            "Pri zhodnom seede a rovnakych datach vzniknu rovnake predikcie na CPU.\n"
            "Vahy: " + ("v archive (*.pt)." if args.with_weights else
                        "nie su v archive; vzniknu trenovanim, alebo ich nacitajte cez --weights.") + "\n"))
    print(f"{target}: {len(files) + 1} suborov")


if __name__ == "__main__":
    main()
