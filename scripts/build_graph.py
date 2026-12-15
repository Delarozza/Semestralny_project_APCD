"""Generovanie grafu buniek (APCD-07)."""
import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from apcd.graph import save_graph  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grid", type=Path, default=ROOT / "artifacts/data/grid.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/graph")
    parser.add_argument("--connectivity", type=int, choices=[4, 8], default=4)
    args = parser.parse_args()
    support = save_graph(pd.read_csv(args.grid), args.output, args.connectivity)
    print(f"Graf: {len(support)} uzlov, {(int((support > 0).sum()) - len(support)) // 2} hran")
    print(args.output)


if __name__ == "__main__":
    main()
