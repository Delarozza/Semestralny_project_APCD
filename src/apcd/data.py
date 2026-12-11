"""Nacitanie spolocneho datasetu a vyber okien podla `splits.csv`."""

from pathlib import Path

import numpy as np
import pandas as pd

H, W = 14, 18
N_CELLS = H * W
LOOKBACK = 4


class Dataset:
    """Obal nad `dataset.npz`, `splits.csv` a `grid.csv` z jedneho adresara."""

    def __init__(self, directory):
        directory = Path(directory)
        with np.load(directory / "dataset.npz") as data:
            self.arrays = dict(data)
        self.manifest = pd.read_csv(directory / "splits.csv")
        self.grid = pd.read_csv(directory / "grid.csv")
        self.inputs = self.arrays["inputs"]
        self.target = self.arrays["target"]
        self.target_mask = self.arrays["target_mask"]
        self.weeks = self.arrays["weeks"]

    def samples(self, split):
        return self.manifest[self.manifest.split == split]

    def conv_window(self, sample):
        """ConvLSTM vstup `[4, C, 14, 18]`."""
        return self.inputs[sample.input_start_index:sample.target_index]

    def graph_window(self, sample):
        """GConvLSTM vstup `[4, 252, C]`; poradie uzlov = `cell_id`."""
        window = self.conv_window(sample).transpose(0, 2, 3, 1)
        return window.reshape(window.shape[0], N_CELLS, window.shape[-1])

    def reference_prediction(self, sample):
        """Referencna predikcia: pocet zaznamov z posledneho vstupneho tyzdna."""
        return self.target[sample.target_index - 1]
