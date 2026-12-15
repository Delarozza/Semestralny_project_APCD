"""Graph convolutional LSTM implementovana priamo v PyTorch (APCD-08)."""
import torch
from torch import nn


class GraphConvLSTMCell(nn.Module):
    """LSTM brany s polynomickou grafovou konvoluciou.

    Pre Z=[X,H] kombinuje Z, SZ, ..., S^(K-1)Z; S je normalizovana
    matica susednosti. Vsetky uzly zdielaju vahy.
    """
    def __init__(self, input_channels, hidden_channels, order=2):
        super().__init__()
        if order < 1:
            raise ValueError("order musi byt >= 1")
        self.hidden_channels = hidden_channels
        self.order = order
        self.gates = nn.Linear(order * (input_channels + hidden_channels),
                               4 * hidden_channels)

    def forward(self, x, state, support):
        h, c = state
        z = torch.cat((x, h), dim=-1)
        hops = [z]
        for _ in range(1, self.order):
            hops.append(torch.matmul(support, hops[-1]))
        i, f, g, o = self.gates(torch.cat(hops, dim=-1)).chunk(4, dim=-1)
        c = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(g)
        h = torch.sigmoid(o) * torch.tanh(c)
        return h, c


class GConvLSTM(nn.Module):
    """[B,T,N,C] -> [B,N]; podporuje viac rekurentnych vrstiev."""
    def __init__(self, input_channels, adjacency, hidden_channels=(32, 32),
                 order=2, dropout=0.0):
        super().__init__()
        support = torch.as_tensor(adjacency, dtype=torch.float32)
        if support.ndim != 2 or support.shape[0] != support.shape[1]:
            raise ValueError("adjacency musi byt stvorcova")
        if not hidden_channels or min(hidden_channels) <= 0:
            raise ValueError("hidden_channels musi obsahovat kladne velkosti")
        self.register_buffer("support", support)
        self.input_channels = input_channels
        self.layers = nn.ModuleList()
        channels = input_channels
        for hidden in hidden_channels:
            self.layers.append(GraphConvLSTMCell(channels, hidden, order))
            channels = hidden
        self.dropout = nn.Dropout(dropout)
        self.readout = nn.Linear(channels, 1)

    def forward(self, x):
        if x.ndim != 4 or x.shape[2:] != (self.support.shape[0], self.input_channels):
            raise ValueError("Ocakavany vstup [B,T,N,C] podla grafu")
        if x.shape[1] == 0:
            raise ValueError("Prazdne casove okno")
        b, _, n, _ = x.shape
        states = [(x.new_zeros(b, n, layer.hidden_channels),
                   x.new_zeros(b, n, layer.hidden_channels)) for layer in self.layers]
        for step in x.unbind(dim=1):
            for j, layer in enumerate(self.layers):
                states[j] = layer(step, states[j], self.support)
                step = states[j][0]
                if j < len(self.layers) - 1:
                    step = self.dropout(step)
        return self.readout(states[-1][0]).squeeze(-1)


class GridGraphAdapter(nn.Module):
    """Spolocny treningovy format: [B,T,C,H,W] -> [B,H,W].

    Interny model dostane [B,T,H*W,C] presne v poradi cell_id.
    """
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        if x.ndim != 5:
            raise ValueError("Ocakavany vstup [B,T,C,H,W]")
        b, t, c, h, w = x.shape
        nodes = x.permute(0, 1, 3, 4, 2).reshape(b, t, h*w, c)
        return self.model(nodes).reshape(b, h, w)
