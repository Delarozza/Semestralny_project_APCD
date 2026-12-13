"""ConvLSTM pre predikciu poctu zaznamov na mriezke 14 x 18.

Vstup `[B, T, C, 14, 18]` (T = 4 tyzdne historie, C = kanaly z `dataset.npz`),
vystup `[B, 14, 18]` v standardizovanych jednotkach cielovej premennej.
Prevod do povodnych jednotiek robi `apcd.training.denormalize`.
"""

import torch
from torch import nn


class ConvLSTMCell(nn.Module):
    def __init__(self, in_channels: int, hidden_channels: int, kernel_size: int = 3):
        super().__init__()
        if kernel_size % 2 == 0:
            raise ValueError("kernel_size musi byt neparne, aby sa zachoval rozmer mriezky")
        self.hidden_channels = hidden_channels
        self.gates = nn.Conv2d(in_channels + hidden_channels, 4 * hidden_channels,
                               kernel_size, padding=kernel_size // 2)
        with torch.no_grad():  # forget gate na zaciatku otvorena
            self.gates.bias[hidden_channels:2 * hidden_channels].fill_(1.0)

    def init_state(self, batch: int, height: int, width: int, like: torch.Tensor):
        shape = (batch, self.hidden_channels, height, width)
        return like.new_zeros(shape), like.new_zeros(shape)

    def forward(self, x, state):
        h, c = state
        i, f, o, g = self.gates(torch.cat([x, h], dim=1)).chunk(4, dim=1)
        c = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(g)
        h = torch.sigmoid(o) * torch.tanh(c)
        return h, c


class ConvLSTM(nn.Module):
    def __init__(self, in_channels: int, hidden_channels=(32, 32), kernel_size: int = 3,
                 dropout: float = 0.0):
        super().__init__()
        sizes = [in_channels, *hidden_channels]
        self.cells = nn.ModuleList(
            ConvLSTMCell(sizes[i], sizes[i + 1], kernel_size) for i in range(len(hidden_channels))
        )
        self.dropout = nn.Dropout2d(dropout)
        self.head = nn.Conv2d(hidden_channels[-1], 1, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 5:
            raise ValueError(f"Ocakavany vstup [B, T, C, H, W], dostal {tuple(x.shape)}")
        batch, steps, _, height, width = x.shape
        sequence = x
        for cell in self.cells:
            h, c = cell.init_state(batch, height, width, x)
            outputs = []
            for t in range(steps):
                h, c = cell(sequence[:, t], (h, c))
                outputs.append(h)
            sequence = torch.stack(outputs, dim=1)
        return self.head(self.dropout(sequence[:, -1])).squeeze(1)
