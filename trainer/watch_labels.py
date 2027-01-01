"""Watch a folder that `--mode data` is filling, and report each part when it's finished.

    python -m trainer.watch_labels FOLDER [--every SECONDS] [--parts N]

It prints a line for each part: its size, the seconds since the part before it was finished, and averages that would
show bad labels early. It only reads FOLDER. With WANDB_PROJECT set it also logs each part to Weights & Biases.
Parts already there are reported first, oldest first. Each start is a new W&B run, so no run gets a part twice.
Ctrl-C ends it.
"""
import argparse
import os
import time

import torch
from safetensors import SafetensorError

from trainer.data import FACTS, INPUT, load
from trainer.train import start_wandb


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folder", help="where the parts appear, each an .input and a .facts file")
    p.add_argument("--every", type=int, default=30, help="look again after this many seconds")
    p.add_argument("--parts", type=int, help="stop after this many parts")
    return p.parse_args(argv)


def written(folder, name):
    """When the later of a part's two files was last written."""
    return max(os.path.getmtime(f"{folder}/{name}{end}") for end in (FACTS, INPUT))


def pairs(folder):
    """The parts that have both their files, finished or not, oldest first."""
    files = os.listdir(folder)
    names = [f.removesuffix(FACTS) for f in files if f.endswith(FACTS) and f.removesuffix(FACTS) + INPUT in files]
    return sorted(names, key=lambda name: (written(folder, name), name))


def summary(part):
    """A part's size, and its averages: over the legal cards, and for `gap`, the best card's edge less the next best's,
    over the decisions."""
    _, legal, y, edge, deal = part
    real = legal != 255
    hearts, win, moon, other, queen = y[real].mean(0).tolist()
    best, next_best = edge.masked_fill(~real, -torch.inf).topk(2).values.mean(0).tolist()
    means = {"points": 13 * hearts + 13 * queen, "queen": queen, "win": win, "my_moon": moon, "other_moon": other,
             "gap": best - next_best}
    return {"decisions": len(legal), "deals": len(deal.unique()), **{k: round(v, 4) for k, v in means.items()}}


def watch(a, run, wait):
    done, before = set(), None
    while True:
        for name in pairs(a.folder):
            if name in done:
                continue
            try:
                numbers = summary(load(f"{a.folder}/{name}"))
            except (SafetensorError, OSError):
                continue    # not finished yet
            except (ValueError, KeyError) as e:
                why = f"it has no {e}" if isinstance(e, KeyError) else e
                print(f"{name}: refused, {why}", flush=True)
                numbers = None
            done.add(name)
            now = written(a.folder, name)
            if numbers:
                if before is not None:
                    numbers["seconds"] = round(now - before)
                print(f"{name}: " + ", ".join(f"{k} {v}" for k, v in numbers.items()), flush=True)
                if run:
                    run.log({"part": name, **numbers}, step=len(done))
            before = now
            if len(done) == a.parts:
                return
        wait(a.every)


def main(argv=None, wait=time.sleep):
    a = arguments(argv)
    run = start_wandb("labels " + os.path.basename(os.path.abspath(a.folder)), vars(a))
    try:
        watch(a, run, wait)
    except KeyboardInterrupt:
        pass
    if run:
        run.finish()


if __name__ == "__main__":
    main()
