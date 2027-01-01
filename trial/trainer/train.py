"""Train a Hearts net on files from `--mode data` and score it on deals it never saw.

    train.py DATA_DIR OUT --net plain|suits|window|window12|window12x2 --heads points|split|one --deals N --steps N [--width W]

The validation deals pick the checkpoint. The test deals are read once, at the end.
With --init the starting net is a checkpoint too, so the result is never worse than it on the validation deals.
A run that is killed goes on from OUT.part when started again with the same arguments.
With WANDB_PROJECT set it also logs to Weights & Biases, as a run named after OUT.
"""
import argparse
import glob
import json
import os
import time

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from torch import nn
from torch.nn.functional import binary_cross_entropy as bce

p = argparse.ArgumentParser()
p.add_argument("dir")
p.add_argument("out")
p.add_argument("--net", default="plain", choices=["plain", "suits", "window", "window12", "window12x2"])
p.add_argument("--heads", default="points", choices=["points", "split", "one"])
p.add_argument("--deals", type=int, default=40000)
p.add_argument("--steps", type=int, default=3100)
p.add_argument("--width", type=int, default=256)
p.add_argument("--batch", type=int, default=4096)
p.add_argument("--lr", type=float, default=3e-3)
p.add_argument("--seed", type=int, default=1)
p.add_argument("--threads", type=int, default=4)
p.add_argument("--device", default="cpu", choices=["cpu", "mps", "cuda"])
p.add_argument("--init", help="start from this net's weights: the same --net, --heads and --width")
a = p.parse_args()
torch.manual_seed(a.seed)
torch.set_num_threads(a.threads)

PTS = np.arange(27, dtype=np.float32)


def averages(facts, i):
    """For each card of 20,000 rows: my points, the queen, wins the trick, my moon, another's moon, and what to divide
    them by. Version 1 files hold a count of every outcome; version 2 files hold the averages, since a hand that
    stopped early has no count."""
    if "chances" in facts:
        c = facts["chances"][i:i + 20000].numpy().astype(np.float32)
        real = facts["legal"][i:i + 20000].numpy() != 255
        assert np.isfinite(c[real]).all() and c[real].min() >= 0, "a chance is missing or below 0"
        assert c[real][:, 0].max() <= 13.001 and c[real][:, 1:].max() <= 1.001, "a chance is too large"
        c = np.where(real[:, :, None], c, 0)
        hearts, queen, win, moon, other = (c[:, :, k] for k in range(5))
        return hearts + 13 * queen, queen.clip(max=1), win.clip(max=1), moon.clip(max=1), other.clip(max=1), 1
    c = facts["counts"][i:i + 20000].numpy().astype(np.float32)
    n = np.maximum(c[:, 0, :28].sum(1), 1)[:, None]
    return (c[:, :, :27] * PTS).sum(2), c[:, :, 29], c[:, :, 28], c[:, :, 26], c[:, :, 27], n


def targets(facts, x):
    """For each legal card: points to come / 26, wins the trick, my moon, another's moon, hearts to
    come / 13, the queen; and the edge in points."""
    n_rows = len(facts["deal"])
    y = np.zeros((n_rows, 13, 6), np.float32)
    edge = np.zeros((n_rows, 13), np.float32)
    for i in range(0, n_rows, 20000):
        points, queen, win, moon, other, n = averages(facts, i)
        mean, queen, other = points / n, queen / n, other / n
        g = x[i:i + 20000, 520].numpy().astype(np.float32)[:, None] / 9
        came = mean - g * (1 - other)
        y[i:i + 20000] = np.stack([came / 26, win / n, moon / n, other, (mean - 13 * queen) / 13, queen], 2)
        edge[i:i + 20000] = (26 - 4 * mean + 156 * moon / n - 52 * other) / 3
    return torch.from_numpy(y), torch.from_numpy(edge)


def load(prefix, below=None):
    facts = load_file(prefix + ".facts.safetensors")
    x = load_file(prefix + ".input.safetensors")["input"]
    if below is not None:
        k = int((facts["deal"].long() < below).sum())
        facts, x = {n: t[:k] for n, t in facts.items()}, x[:k].clone()
    y, edge = targets(facts, x)
    return x, facts["legal"].clone(), y, edge, facts["deal"].long().clone()


def rows_of(path):
    with safe_open(path, "pt") as f:
        return int((f.get_tensor("deal").long() < a.deals).sum())


# Filled in place, one file at a time: joining the parts would hold everything twice.
files = [(f, rows_of(f)) for f in sorted(glob.glob(a.dir + "/train*.facts.safetensors"))]
files = [(f, n) for f, n in files if n]
total = sum(n for _, n in files)
X, L = torch.empty((total, 525), dtype=torch.uint8), torch.empty((total, 13), dtype=torch.uint8)
Y, S, D = torch.empty((total, 13, 6)), torch.empty((total, 13)), torch.empty(total, dtype=torch.int64)
at = 0
for f, n in files:
    part = load(f[:-len(".facts.safetensors")], a.deals)
    for whole, piece in zip((X, L, Y, S, D), part):
        whole[at:at + n] = piece
    at += n
    del part, piece
VAL, TEST = load(a.dir + "/val"), load(a.dir + "/test")
seen = set(D.unique().tolist())
assert not seen & set(VAL[4].tolist()) and not seen & set(TEST[4].tolist()) and not set(VAL[4].tolist()) & set(TEST[4].tolist())
print(json.dumps({"args": vars(a), "decisions": len(X), "deals": len(seen), "torch": torch.__version__}), flush=True)


class Plain(nn.Module):
    """The trial's net: two hidden layers over the whole input."""

    def __init__(self, w, k):
        super().__init__()
        self.k = k
        self.net = nn.Sequential(nn.Linear(525, w), nn.ReLU(), nn.Linear(w, w), nn.ReLU(), nn.Linear(w, 52 * k))

    def forward(self, x):
        return self.net(x).view(-1, 52, self.k)


class Along(nn.Module):
    """A convolution over 5 neighbouring ranks. On a CPU it's one matrix product, since Torch's own is slow
    there; on a GPU it's Torch's own, with the same weights, since the product keeps 5 copies of its input."""

    def __init__(self, w_in, w_out):
        super().__init__()
        self.lin = nn.Linear(5 * w_in, w_out)

    def forward(self, h):    # rows, ranks, channels
        if h.device.type != "cpu":
            w = self.lin.weight.view(self.lin.out_features, 5, -1).transpose(1, 2).contiguous()
            return nn.functional.conv1d(h.transpose(1, 2).contiguous(), w, self.lin.bias, padding=2).transpose(1, 2).contiguous()
        return self.product(h)

    def product(self, h):
        h = nn.functional.pad(h, (0, 0, 2, 2))
        return self.lin(torch.cat([h[:, k:k + 13] for k in range(5)], 2))


class Suits(nn.Module):
    """The same weights read each suit along its ranks; each layer also sees what the other suits hold."""

    def __init__(self, w, k, layers=3):
        super().__init__()
        # suits run clubs, diamonds, hearts, spades; which one it is matters only through hearts and the queen of spades
        self.register_buffer("kind", torch.tensor([[0., 0.], [0., 0.], [1., 0.], [0., 1.]]))
        self.first = Along(10 + 2 + 5, w)
        self.along = nn.ModuleList(Along(w, w) for _ in range(layers))
        self.own = nn.ModuleList(nn.Linear(w, w) for _ in range(layers))
        self.all = nn.ModuleList(nn.Linear(w, w) for _ in range(layers))
        self.norm = nn.ModuleList(nn.LayerNorm(w) for _ in range(layers))
        self.last = nn.Linear(w, k)
        self.k = k

    def forward(self, x):
        b = len(x)
        cards = x[:, :520].view(b, 4, 13, 10)
        kind = self.kind[None, :, None, :].expand(b, 4, 13, 2)
        rest = x[:, None, None, 520:].expand(b, 4, 13, 5)
        h = torch.relu(self.first(torch.cat([cards, kind, rest], 3).reshape(b * 4, 13, 17)))
        for along, own, every, norm in zip(self.along, self.own, self.all, self.norm):
            suit = h.mean(1)
            whole = suit.view(b, 4, -1).sum(1)
            mix = own(suit) + every(whole).repeat_interleave(4, 0)
            h = h + torch.relu(along(norm(h)) + mix[:, None])
        return self.last(h).view(b, 52, self.k)


class Window(nn.Module):
    """One window of 11 ranks, or 12, the same weights for all four suits, then dense
    layers. There's no padding, so 11 ranks have 3 places in each suit; the dense layer sees every place and knows which
    is which. With `join`, one more layer first turns a suit's places into one, again with the same weights for all four."""

    def __init__(self, w, k, ranks=11, join=False):
        super().__init__()
        self.k, self.ranks = k, ranks
        self.look = nn.Linear(ranks * 10, w // 4)
        self.join = nn.Linear((14 - ranks) * (w // 4), w // 4) if join else None
        self.dense = nn.Linear(4 * (1 if join else 14 - ranks) * (w // 4) + 5, w)
        self.last = nn.Linear(w, 52 * k)

    def forward(self, x):
        b = len(x)
        cards = x[:, :520].view(b, 4, 130)
        h = torch.relu(self.look(torch.stack([cards[:, :, 10 * r:10 * (r + self.ranks)] for r in range(14 - self.ranks)], 2)))
        if self.join:
            h = torch.relu(self.join(h.reshape(b, 4, -1)))
        h = torch.relu(self.dense(torch.cat([h.reshape(b, -1), x[:, 520:]], 1)))
        return self.last(h).view(b, 52, self.k)


K = {"points": 4, "split": 5, "one": 1}[a.heads]
net = {"plain": Plain, "suits": Suits, "window": Window, "window12": lambda w, k: Window(w, k, 12),
       "window12x2": lambda w, k: Window(w, k, 12, True)}[a.net](a.width, K).to(a.device)
print("weights", sum(q.numel() for q in net.parameters()), flush=True)
if a.net == "suits" and a.device != "cpu":
    with torch.no_grad():
        h = torch.randn(64, 13, a.width, device=a.device)
        apart = float((net.along[0](h) - net.along[0].product(h)).abs().max())
    assert apart < 1e-3, f"the two ways to read along the ranks differ by {apart}"
    del h


def gpu():
    """What the GPU holds, in GB, for the log."""
    return f" gpu {torch.mps.driver_allocated_memory() / 1e9:.1f}GB" if a.device == "mps" else ""


def answers(x, legal):
    """The predictions for each legal card, and the edge they add up to. With one output that is the edge itself, / 26."""
    o = net(x).gather(1, legal.long().clamp(max=51)[:, :, None].expand(-1, -1, K))
    if K == 1:
        return None, None, None, None, None, o[..., 0] * 26
    g = x[:, 520:521] * 255 / 9
    win, moon, other = torch.sigmoid(o[..., 1]), torch.sigmoid(o[..., 2]), torch.sigmoid(o[..., 3])
    if K == 4:
        q = None
        mean = o[..., 0] * 26 + g * (1 - other)
    else:
        q = torch.sigmoid(o[..., 4])
        mean = o[..., 0] * 13 + 13 * q
    return o[..., 0], win, moon, other, q, (26 - 4 * mean + 156 * moon - 52 * other) / 3


def loss_of(said, legal, y, s):
    """What training makes smaller: a mean over the legal cards, and how many of them there were."""
    first, win, moon, other, q, e = said
    mk = (legal != 255).float()
    n = mk.sum()
    chance = lambda got, k: (bce(got.clamp(1e-6, 1 - 1e-6), y[..., k], reduction="none") * mk).sum() / n
    d = e - s
    loss = ((d / 10) ** 2 * mk).sum() / n
    if K > 1:
        loss = loss + .2 * (chance(win, 1) + chance(moon, 2) + chance(other, 3))
    if K == 4:
        loss = loss + 10 * ((first - y[..., 0]) ** 2 * mk).sum() / n
    elif K == 5:
        loss = loss + 5 * ((first - y[..., 4]) ** 2 * mk).sum() / n + .2 * chance(q, 5)
    d = d - ((d * mk).sum(1) / mk.sum(1))[:, None]
    loss = loss + ((d / 2) ** 2 * mk).sum() / n
    return loss, n


SCORED = 8192 if a.device == "cpu" else 2048    # rows at once


@torch.no_grad()
def measure(data):
    x, legal, y, edge, _ = data
    net.eval()
    e, lost, cards = [], 0., 0.
    for i in range(0, len(x), SCORED):
        b, l, t, s = (v[i:i + SCORED].to(a.device) for v in (x, legal, y, edge))
        said = answers(b.float() / 255, l)
        loss, n = loss_of(said, l, t, s)
        lost, cards = lost + loss.item() * n.item(), cards + n.item()
        e.append(said[5].cpu())
    e = torch.cat(e)
    if a.device == "mps":
        torch.mps.empty_cache()
    net.train()
    m = legal != 255
    best = edge.masked_fill(~m, -torch.inf).max(1).values
    got = edge.gather(1, e.masked_fill(~m, -torch.inf).argmax(1)[:, None])[:, 0]
    return {"rmse": round(float(((e - edge)[m] ** 2).mean().sqrt()), 4), "gives_up": round(float((best - got).mean()), 4),
            "loss": round(lost / cards, 4)}


if a.init:
    net.load_state_dict(load_file(a.init))
opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
sch = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.steps, pct_start=.1)
t0, best, kept = time.time(), 1e9, None
perm, at, done = torch.randperm(len(X)), 0, 0
part = a.out + ".part"
run_id = None
if os.path.exists(part):
    held = torch.load(part, weights_only=False)
    if held["args"] == vars(a):
        net.load_state_dict(held["net"])
        opt.load_state_dict(held["opt"])
        sch.load_state_dict(held["sch"])
        torch.set_rng_state(held["rng"])
        perm, at, done, best, kept = (held[k] for k in ("perm", "at", "done", "best", "kept"))
        t0 = time.time() - held["seconds"]
        run_id = held.get("wandb")
        print("goes on after step", done, flush=True)
    del held
run = None
if os.environ.get("WANDB_PROJECT"):
    import wandb
    # the numbers, the settings and how busy the machine is: no source, git remote, host details or console text
    run = wandb.init(name=os.path.basename(a.out).removesuffix(".safetensors"), id=run_id, resume="allow",
                     config={**vars(a), "weights": sum(q.numel() for q in net.parameters())},
                     settings=wandb.Settings(console="off", disable_git=True, disable_code=True,
                                             x_disable_meta=True, x_save_requirements=False))
    run_id = run.id


def log(step, **numbers):
    if run:
        run.log({**numbers, "seconds": time.time() - t0}, step=step)


if a.init and not done:
    v = measure(VAL)
    print(f"start from {a.init} val {v}", flush=True)
    log(0, **{"val/" + k: n for k, n in v.items()})
    best, kept = v["gives_up"], {k: t.detach().clone() for k, t in net.state_dict().items()}


for step in range(done + 1, a.steps + 1):
    if at + a.batch > len(X):
        perm, at = torch.randperm(len(X)), 0
    j = perm[at:at + a.batch]
    at += a.batch
    x, legal, y, s = (t[j].to(a.device) for t in (X, L, Y, S))
    x = x.float() / 255
    loss, _ = loss_of(answers(x, legal), legal, y, s)
    opt.zero_grad()
    loss.backward()
    opt.step()
    sch.step()
    if run and step % 50 == 0:
        log(step, loss=loss.item(), lr=sch.get_last_lr()[0])
    if step == done + 50:
        print(f"step {step} {time.time() - t0:.0f}s{gpu()}", flush=True)
    if step % max(1, a.steps // 12) == 0 or step == a.steps:
        v = measure(VAL)
        print(f"step {step} {time.time() - t0:.0f}s loss {loss.item():.4f} val {v}{gpu()}", flush=True)
        log(step, **{"val/" + k: n for k, n in v.items()})
        if v["gives_up"] < best:
            best, kept = v["gives_up"], {k: t.detach().clone() for k, t in net.state_dict().items()}
    if step % max(1, a.steps // 48) == 0:
        torch.save({"args": vars(a), "net": net.state_dict(), "opt": opt.state_dict(), "sch": sch.state_dict(),
                    "rng": torch.get_rng_state(), "perm": perm, "at": at, "done": step, "best": best, "kept": kept,
                    "seconds": time.time() - t0, "wandb": run_id}, part + ".new")
        os.replace(part + ".new", part)
net.load_state_dict(kept)
last = measure(TEST)
print("TEST", json.dumps({**last, "val": best, "seconds": round(time.time() - t0)}), flush=True)
if run:
    run.summary.update({"test/" + k: n for k, n in last.items()} | {"val/best_gives_up": best})
save_file({k: t.cpu().contiguous() for k, t in kept.items()}, a.out)
if os.path.exists(part):
    os.remove(part)
if run:
    run.finish()
