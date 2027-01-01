"""Small training files for the tests."""
import numpy as np
import torch
from safetensors.torch import save_file

QUEEN = 49


def write(folder, name, legal, deal, x=None, counts=None, chances=None):
    """One pair of files. `counts` makes them version 1, `chances` version 2."""
    n = len(deal)
    facts = {"deal": torch.tensor(np.asarray(deal).astype(np.int64)).to(torch.uint32),
             "legal": torch.tensor(np.asarray(legal, np.uint8))}
    if counts is not None:
        facts["counts"] = torch.tensor(np.asarray(counts, np.uint16))
    if chances is not None:
        facts["chances"] = torch.tensor(np.asarray(chances, np.float32))
    save_file(facts, f"{folder}/{name}.facts.safetensors")
    x = np.zeros((n, 525), np.uint8) if x is None else np.asarray(x, np.uint8)
    save_file({"input": torch.tensor(x)}, f"{folder}/{name}.input.safetensors")


def row(*cards, width, dtype):
    """13 rows of `width` numbers: the given cards', then zeros."""
    out = np.zeros((13, width), dtype)
    for k, card in enumerate(cards):
        out[k] = card
    return out


def tally(win, queen, **worlds):
    """A card's 30 counts: p5=3 is 3 worlds that ended with 5 points, `moon` is mine and `other` someone else's."""
    out = np.zeros(30, np.uint16)
    for name, n in worlds.items():
        out[{"moon": 26, "other": 27}.get(name) or int(name[1:])] = n
    out[28], out[29] = win, queen
    return out


def legal_row(*cards):
    return list(cards) + [255] * (13 - len(cards))


def toy(folder, name, rows, first_deal, seed):
    """Decisions a net can learn: a high card wins the trick and takes hearts, and more of them when hearts are broken."""
    rng = np.random.default_rng(seed)
    x = np.zeros((rows, 525), np.uint8)
    legal = np.full((rows, 13), 255, np.uint8)
    chances = np.zeros((rows, 13, 5), np.float32)
    for i in range(rows):
        cards = np.sort(rng.choice(52, rng.integers(2, 14), replace=False))
        broken = rng.integers(2)
        x[i, cards * 10] = x[i, cards * 10 + 1] = 255
        x[i, 524] = 255 * broken
        legal[i, :len(cards)] = cards
        high = cards % 13 / 12
        chances[i, :len(cards)] = np.stack([high * (2 + 6 * broken), .6 * (cards == QUEEN) + .1, high, high * .1, .1 - high * .1], 1)
    write(folder, name, legal, first_deal + np.arange(rows) // 10, x, chances=chances)


def toy_folder(folder):
    toy(folder, "train0", 700, 0, 1)
    toy(folder, "train1", 300, 1000, 2)
    toy(folder, "val", 300, 8000, 3)
    toy(folder, "test", 200, 9000, 4)
    return str(folder)
