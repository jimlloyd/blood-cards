"""Reads the training files and works out what the net should answer.

Each PREFIX is two files: PREFIX.input.safetensors, what the player knew, and PREFIX.facts.safetensors, what the
simulations found for each legal card. A row is one decision. A row of cards with room to spare ends in 255s.
"""
import glob

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import load_file

FACTS, INPUT = ".facts.safetensors", ".input.safetensors"
POINTS = np.arange(27, dtype=np.float32)
ROWS = 20000    # rows at once


def averages(facts, i):
    """For each card of ROWS rows from i: my points, the queen, wins the trick, my moon, another's moon, and what to
    divide them by. Version 1 files count every outcome; version 2 files hold the averages already."""
    if "chances" in facts:
        c = facts["chances"][i:i + ROWS].numpy().astype(np.float32)
        real = facts["legal"][i:i + ROWS].numpy() != 255
        if not (np.isfinite(c[real]).all() and c[real].min() >= 0):
            raise ValueError("a chance is missing or below 0")
        if not (c[real][:, 0].max() <= 13.001 and c[real][:, 1:].max() <= 1.001):
            raise ValueError("a chance is too large")
        c = np.where(real[:, :, None], c, 0)
        hearts, queen, win, moon, other = (c[:, :, k] for k in range(5))
        return hearts + 13 * queen, queen.clip(max=1), win.clip(max=1), moon.clip(max=1), other.clip(max=1), 1
    c = facts["counts"][i:i + ROWS].numpy().astype(np.float32)
    n = np.maximum(c[:, 0, :28].sum(1), 1)[:, None]
    return (c[:, :, :27] * POINTS).sum(2), c[:, :, 29], c[:, :, 28], c[:, :, 26], c[:, :, 27], n


def targets(facts):
    """For each legal card, the net's five answers: the hearts I end the hand with / 13, wins the trick, my moon,
    another's moon, the queen. And the edge: how many points better than the other three's average I end."""
    rows = len(facts["deal"])
    y = np.zeros((rows, 13, 5), np.float32)
    edge = np.zeros((rows, 13), np.float32)
    for i in range(0, rows, ROWS):
        points, queen, win, moon, other, n = averages(facts, i)
        mean, queen, other = points / n, queen / n, other / n
        y[i:i + ROWS] = np.stack([(mean - 13 * queen) / 13, win / n, moon / n, other, queen], 2)
        edge[i:i + ROWS] = (26 - 4 * mean + 156 * moon / n - 52 * other) / 3
    return torch.from_numpy(y), torch.from_numpy(edge)


def load(prefix, below=None):
    """One pair of files as (input, legal cards, answers, edge, deal). With `below`, only the deals under it."""
    facts = load_file(prefix + FACTS)
    x = load_file(prefix + INPUT)["input"]
    if len(x) != len(facts["deal"]):
        raise ValueError(f"{prefix} has {len(x)} decisions in its input file and {len(facts['deal'])} in its facts file")
    if below is not None:
        k = int((facts["deal"].long() < below).sum())
        facts, x = {name: t[:k] for name, t in facts.items()}, x[:k].clone()
    y, edge = targets(facts)
    return x, facts["legal"].clone(), y, edge, facts["deal"].long().clone()


def rows_below(path, deals):
    with safe_open(path, "pt") as f:
        return int((f.get_tensor("deal").long() < deals).sum())


def load_train(folder, deals):
    """Every train*.facts.safetensors in the folder and its input, joined, without the deals numbered `deals` or more."""
    files = [(f, rows_below(f, deals)) for f in sorted(glob.glob(folder + "/train*" + FACTS))]
    files = [(f, n) for f, n in files if n]
    if not files:
        raise ValueError(f"{folder} has no training deal numbered below {deals}")
    total = sum(n for _, n in files)
    # Filled in place, one file at a time: joining the parts would hold everything twice.
    whole = (torch.empty((total, 525), dtype=torch.uint8), torch.empty((total, 13), dtype=torch.uint8),
             torch.empty((total, 13, 5)), torch.empty((total, 13)), torch.empty(total, dtype=torch.int64))
    at = 0
    for f, n in files:
        part = load(f[:-len(FACTS)], deals)
        for to, piece in zip(whole, part):
            to[at:at + n] = piece
        at += n
        del part, piece
    return whole


def load_folder(folder, deals):
    """The training, validation and test rows. No deal may be in two of them."""
    train, val, test = load_train(folder, deals), load(folder + "/val"), load(folder + "/test")
    a, b, c = (set(part[4].tolist()) for part in (train, val, test))
    for one, other, names in ((a, b, "training and validation"), (a, c, "training and test"), (b, c, "validation and test")):
        if one & other:
            raise ValueError(f"deal {min(one & other)} is in both {names}")
    return train, val, test
