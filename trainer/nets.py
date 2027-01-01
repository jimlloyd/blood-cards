"""The nets. Each reads the 525 inputs and gives 5 numbers for each of the 52 cards.

The names of the layers are the names in the saved file, and the program that plays with a net looks for them.
"""
import torch
from torch import nn

OUTPUTS = 5


class Plain(nn.Module):
    """Two hidden layers over the whole input."""

    def __init__(self, width):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(525, width), nn.ReLU(), nn.Linear(width, width), nn.ReLU(),
                                 nn.Linear(width, 52 * OUTPUTS))

    def forward(self, x):
        return self.net(x).view(-1, 52, OUTPUTS)


class Window(nn.Module):
    """One window of 12 ranks, the same weights for all four suits, then dense layers. 12 ranks have 2 places in a
    suit, without padding. `join` turns the two into one, again with the same weights for all four suits."""

    def __init__(self, width):
        super().__init__()
        w = width // 4
        self.look = nn.Linear(12 * 10, w)
        self.join = nn.Linear(2 * w, w)
        self.dense = nn.Linear(4 * w + 5, width)
        self.last = nn.Linear(width, 52 * OUTPUTS)

    def suits(self, x):
        """What the dense layer gets for each suit."""
        cards = x[:, :520].view(len(x), 4, 130)
        h = torch.relu(self.look(torch.stack([cards[:, :, :120], cards[:, :, 10:]], 2)))
        return torch.relu(self.join(h.reshape(len(x), 4, -1)))

    def forward(self, x):
        h = torch.relu(self.dense(torch.cat([self.suits(x).reshape(len(x), -1), x[:, 520:]], 1)))
        return self.last(h).view(-1, 52, OUTPUTS)


NETS = {"plain": Plain, "window12x2": Window}
