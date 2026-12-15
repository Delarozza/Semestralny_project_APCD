"""Staticky graf z rovnakej mriezky ako ConvLSTM (APCD-07)."""
from pathlib import Path

import numpy as np
import pandas as pd


def build_graph(grid: pd.DataFrame, connectivity: int = 4):
    """Vrati uzly v poradi cell_id a neorientovane hrany (kazda iba raz).

    Graf zavisi iba od suradnic mriezky, nie od cielov, pocasia ani testovych dat.
    """
    if connectivity not in (4, 8):
        raise ValueError("connectivity musi byt 4 alebo 8")
    nodes = grid.sort_values("cell_id").reset_index(drop=True).copy()
    n = len(nodes)
    if n == 0 or not np.array_equal(nodes.cell_id, np.arange(n)):
        raise ValueError("cell_id musi byt suvisle poradie 0..N-1")
    if nodes.duplicated(["row", "col"]).any():
        raise ValueError("Duplicitne bunky")
    position = {(int(a.row), int(a.col)): int(a.cell_id) for a in nodes.itertuples()}
    offsets = [(0, 1), (1, 0)]
    if connectivity == 8:
        offsets += [(1, -1), (1, 1)]
    edges = []
    for (row, col), source in position.items():
        for dr, dc in offsets:
            destination = position.get((row + dr, col + dc))
            if destination is not None:
                edges.append((min(source, destination), max(source, destination)))
    frame = pd.DataFrame(sorted(edges), columns=["source", "target"])
    frame["weight"] = 1.0
    return nodes, frame


def normalized_adjacency(n: int, edges: pd.DataFrame) -> np.ndarray:
    """D^(-1/2)(A+I)D^(-1/2). Self-loops zachovavaju vlastny signal."""
    adjacency = np.eye(n, dtype=np.float32)
    for edge in edges.itertuples():
        adjacency[edge.source, edge.target] = edge.weight
        adjacency[edge.target, edge.source] = edge.weight
    degree = adjacency.sum(axis=1) ** -0.5
    return adjacency * degree[:, None] * degree[None, :]


def save_graph(grid, output, connectivity=4):
    nodes, edges = build_graph(grid, connectivity)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    degree = np.bincount(np.concatenate([edges.source, edges.target]).astype(int),
                         minlength=len(nodes))
    nodes["degree"] = degree
    nodes.to_csv(output / "nodes.csv", index=False)
    edges.to_csv(output / "edges.csv", index=False)
    adjacency = normalized_adjacency(len(nodes), edges)
    np.savez_compressed(output / "graph.npz", adjacency=adjacency,
                        cell_ids=nodes.cell_id.to_numpy())
    return adjacency
