"""Train a Hearts net on files from `--mode data` and score it on deals it never saw.

    python -m trainer.train DATA_DIR OUT --net plain|window12x2 --deals N --steps N [--width W]

The validation deals pick the checkpoint. The test deals are scored once, at the end.
With --init the starting net is a checkpoint too, so the result is never worse than it on the validation deals.
A run that is killed goes on from OUT.part when started again with the same arguments.
With WANDB_PROJECT set it also logs to Weights & Biases, as a run named after OUT.
"""
import argparse
import json
import os
import time

import torch
from safetensors.torch import load_file, save_file
from torch.nn.functional import binary_cross_entropy as bce

from trainer.data import load_folder
from trainer.nets import NETS, OUTPUTS


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("dir", help="holds train*, val and test, each an .input and a .facts file")
    p.add_argument("out", help="where to save the net, a .safetensors file")
    p.add_argument("--net", default="plain", choices=list(NETS))
    p.add_argument("--deals", type=int, default=40000, help="train only on deals numbered below this")
    p.add_argument("--steps", type=int, default=3100)
    p.add_argument("--width", type=int, default=256)
    p.add_argument("--batch", type=int, default=4096)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--device", default="cpu", choices=["cpu", "mps", "cuda"])
    p.add_argument("--init", help="start from this net's weights: the same --net and --width")
    return p.parse_args(argv)


def answers(net, x, legal):
    """The five predictions for each legal card, and the edge they add up to."""
    o = net(x).gather(1, legal.long().clamp(max=51)[:, :, None].expand(-1, -1, OUTPUTS))
    hearts = o[..., 0]
    win, moon, other, queen = (torch.sigmoid(o[..., k]) for k in range(1, OUTPUTS))
    mean = hearts * 13 + 13 * queen
    return (hearts, win, moon, other, queen), (26 - 4 * mean + 156 * moon - 52 * other) / 3


def loss_of(said, said_edge, legal, y, edge):
    """What training makes smaller: a mean over the legal cards, and how many of them there were."""
    hearts, win, moon, other, queen = said
    real = (legal != 255).float()
    n = real.sum()

    def chance(got, k):
        return (bce(got.clamp(1e-6, 1 - 1e-6), y[..., k], reduction="none") * real).sum() / n

    off = said_edge - edge
    loss = ((off / 10) ** 2 * real).sum() / n
    loss = loss + .2 * (chance(win, 1) + chance(moon, 2) + chance(other, 3))
    loss = loss + 5 * ((hearts - y[..., 0]) ** 2 * real).sum() / n + .2 * chance(queen, 4)
    # Only the differences between a decision's own cards decide which one is played, so they count again.
    off = off - ((off * real).sum(1) / real.sum(1))[:, None]
    loss = loss + ((off / 2) ** 2 * real).sum() / n
    return loss, n


@torch.no_grad()
def measure(net, data, device):
    """How far off the edges are (rmse), how many points a decision the net's choice gives up, and the loss."""
    rows = 8192 if device == "cpu" else 2048    # at once
    x, legal, y, edge, _ = data
    net.eval()
    said_edge, lost, cards = [], 0., 0.
    for i in range(0, len(x), rows):
        b, l, t, s = (v[i:i + rows].to(device) for v in (x, legal, y, edge))
        said, e = answers(net, b.float() / 255, l)
        loss, n = loss_of(said, e, l, t, s)
        lost, cards = lost + loss.item() * n.item(), cards + n.item()
        said_edge.append(e.cpu())
    said_edge = torch.cat(said_edge)
    if device == "mps":
        torch.mps.empty_cache()
    net.train()
    real = legal != 255
    best = edge.masked_fill(~real, -torch.inf).max(1).values
    got = edge.gather(1, said_edge.masked_fill(~real, -torch.inf).argmax(1)[:, None])[:, 0]
    return {"rmse": round(float(((said_edge - edge)[real] ** 2).mean().sqrt()), 4),
            "gives_up": round(float((best - got).mean()), 4), "loss": round(lost / cards, 4)}


def copy_of(net):
    return {k: t.detach().clone() for k, t in net.state_dict().items()}


def gpu(device):
    """What the GPU holds, in GB, for the log."""
    return f" gpu {torch.mps.driver_allocated_memory() / 1e9:.1f}GB" if device == "mps" else ""


def start_wandb(a, weights, run_id):
    """The Weights & Biases run, or None without WANDB_PROJECT. It gets the numbers, the settings and how busy the
    machine is: no source, git remote, host details or console text."""
    if not os.environ.get("WANDB_PROJECT"):
        return None
    import wandb
    return wandb.init(name=os.path.basename(a.out).removesuffix(".safetensors"), id=run_id, resume="allow",
                      config={**vars(a), "weights": weights},
                      settings=wandb.Settings(console="off", disable_git=True, disable_code=True,
                                              x_disable_meta=True, x_save_requirements=False))


def main(argv=None):
    a = arguments(argv)
    torch.manual_seed(a.seed)
    torch.set_num_threads(a.threads)
    train, val, test = load_folder(a.dir, a.deals)
    rows = len(train[0])
    print(json.dumps({"args": vars(a), "decisions": rows, "deals": len(train[4].unique()), "torch": torch.__version__}),
          flush=True)

    net = NETS[a.net](a.width).to(a.device)
    weights = sum(q.numel() for q in net.parameters())
    print("weights", weights, flush=True)
    if a.init:
        net.load_state_dict(load_file(a.init))
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.steps, pct_start=.1)
    t0, best, kept = time.time(), 1e9, None
    perm, at, done = torch.randperm(rows), 0, 0
    part, run_id = a.out + ".part", None
    if os.path.exists(part):
        held = torch.load(part, weights_only=False)
        if held["args"] == vars(a):
            net.load_state_dict(held["net"])
            opt.load_state_dict(held["opt"])
            sch.load_state_dict(held["sch"])
            torch.set_rng_state(held["rng"])
            perm, at, done, best, kept = (held[k] for k in ("perm", "at", "done", "best", "kept"))
            t0 = time.time() - held["seconds"]
            run_id = held["wandb"]
            print("goes on after step", done, flush=True)
        del held
    run = start_wandb(a, weights, run_id)
    if run:
        run_id = run.id

    def log(step, **numbers):
        if run:
            run.log({**numbers, "seconds": time.time() - t0}, step=step)

    if a.init and not done:
        v = measure(net, val, a.device)
        print(f"start from {a.init} val {v}", flush=True)
        log(0, **{"val/" + k: n for k, n in v.items()})
        best, kept = v["gives_up"], copy_of(net)

    for step in range(done + 1, a.steps + 1):
        if at + a.batch > rows:
            perm, at = torch.randperm(rows), 0
        j = perm[at:at + a.batch]
        at += a.batch
        x, legal, y, edge = (t[j].to(a.device) for t in train[:4])
        loss, _ = loss_of(*answers(net, x.float() / 255, legal), legal, y, edge)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sch.step()
        if run and step % 50 == 0:
            log(step, loss=loss.item(), lr=sch.get_last_lr()[0])
        if step == done + 50:
            print(f"step {step} {time.time() - t0:.0f}s{gpu(a.device)}", flush=True)
        if step % max(1, a.steps // 12) == 0 or step == a.steps:
            v = measure(net, val, a.device)
            print(f"step {step} {time.time() - t0:.0f}s loss {loss.item():.4f} val {v}{gpu(a.device)}", flush=True)
            log(step, **{"val/" + k: n for k, n in v.items()})
            if v["gives_up"] < best:
                best, kept = v["gives_up"], copy_of(net)
        if step % max(1, a.steps // 48) == 0:
            torch.save({"args": vars(a), "net": net.state_dict(), "opt": opt.state_dict(), "sch": sch.state_dict(),
                        "rng": torch.get_rng_state(), "perm": perm, "at": at, "done": step, "best": best, "kept": kept,
                        "seconds": time.time() - t0, "wandb": run_id}, part + ".new")
            os.replace(part + ".new", part)

    net.load_state_dict(kept)
    last = measure(net, test, a.device)
    print("TEST", json.dumps({**last, "val": best, "seconds": round(time.time() - t0)}), flush=True)
    if run:
        run.summary.update({"test/" + k: n for k, n in last.items()} | {"val/best_gives_up": best})
    save_file({k: t.cpu().contiguous() for k, t in kept.items()}, a.out)
    if os.path.exists(part):
        os.remove(part)
    if run:
        run.finish()


if __name__ == "__main__":
    main()
