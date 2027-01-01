"""The numbers in src/net/net_tests.blood, worked out by PyTorch: python tools/net_reference.py

Two small nets, one of each kind the player reads, with weights and an input given by a formula, so that no file has to be
kept. The test builds the same nets and must get the same answers.
"""
import torch
from torch.nn.functional import linear, relu

WIDTH = 8
CARDS = [0, 12, 13, 30, 51]


def made(number, *shape):
    n = int(torch.tensor(shape).prod())
    i = torch.arange(n, dtype=torch.int64)
    return (((i * 7919 + number * 104729 + 17) % 2003 - 1001).double() / 4004).float().view(shape)


def layers(sizes):
    """Each layer's weight and bias: tensors number 2k and 2k + 1 for layer k."""
    return [(made(2 * k, o, i), made(2 * k + 1, o)) for k, (i, o) in enumerate(sizes)]


x = torch.tensor([(i * i * 7 + 3 * i) % 256 if i % 3 else 0 for i in range(525)]).float()[None] / 255


def plain():
    a, b, c = layers([(525, WIDTH), (WIDTH, WIDTH), (WIDTH, 260)])
    return linear(relu(linear(relu(linear(x, *a)), *b)), *c)


def window12x2():
    q = WIDTH // 4 + 1
    look, join, dense, last = layers([(120, q), (2 * q, q), (4 * q + 5, WIDTH), (WIDTH, 260)])
    suits = x[:, :520].view(1, 4, 130)
    h = relu(linear(torch.stack([suits[:, :, 10 * r:10 * r + 120] for r in range(2)], 2), *look))
    h = relu(linear(h.reshape(1, 4, -1), *join))
    return linear(relu(linear(torch.cat([h.reshape(1, -1), x[:, 520:]], 1), *dense)), *last)


for f in (plain, window12x2):
    print(f.__name__)
    for card in CARDS:
        o = f().view(52, 5)[card].double()
        p = torch.sigmoid(o)
        print(f"    [{13 * o[0]:.5f}, {p[4]:.6f}, {p[1]:.6f}, {p[2]:.6f}, {p[3]:.6f}],  // card {card}")
