"""The loss, the scores, and whole runs on toy data."""
import ast
import json
import math
import re
import sys
import types

import numpy as np
import pytest
import torch
from make import legal_row, row, toy_folder, write
from safetensors.torch import load_file, save_file

from trainer import data, train
from trainer.nets import NETS

SMALL = ["--width", "32", "--batch", "128", "--threads", "1"]


@pytest.fixture(autouse=True)
def no_wandb(monkeypatch):
    monkeypatch.delenv("WANDB_PROJECT", raising=False)


@pytest.fixture(scope="session")
def folder(tmp_path_factory):
    return toy_folder(tmp_path_factory.mktemp("toy"))


@pytest.fixture(scope="session")
def good(folder, tmp_path_factory):
    """A net that has learned the toy data."""
    out = str(tmp_path_factory.mktemp("good") / "good.safetensors")
    train.main([folder, out, *SMALL, "--steps", "240", "--lr", "1e-2"])
    return out


def scores(text):
    """The validation scores a run printed, in order."""
    return [ast.literal_eval(v) for v in re.findall(r"val (\{.*?\})", text)]


def bytes_of(path):
    with open(path, "rb") as f:
        return f.read()


class Says(torch.nn.Module):
    """A net that always gives these numbers."""

    def __init__(self, out):
        super().__init__()
        self.out = out

    def forward(self, x):
        return self.out


def test_edge_from_the_outputs_is_the_edge_from_the_targets(tmp_path):
    """Random chances go through the targets; the net says just those targets, for the right cards."""
    rng = np.random.default_rng(3)
    legal = np.stack([np.sort(rng.choice(52, 13, replace=False)) for _ in range(20)])
    chances = rng.random((20, 13, 5)) * [13, 1, 1, .5, .5]
    chances[0, :2] = [[13, 1, 1, 1, 0], [0, 0, 0, 0, 1]]
    write(tmp_path, "val", legal, range(20), chances=chances)
    x, legal, y, edge, _ = data.load(f"{tmp_path}/val")
    out = torch.full((20, 52, 5), 9.)
    exact = torch.cat([y[..., :1], torch.logit(y[..., 1:])], 2)
    out.scatter_(1, legal.long()[:, :, None].expand(-1, -1, 5), exact)
    said, said_edge = train.answers(Says(out), x.float() / 255, legal)
    torch.testing.assert_close(said_edge, edge, atol=1e-3, rtol=0)
    torch.testing.assert_close(torch.stack(said, 2), y, atol=1e-5, rtol=0)


def test_loss_by_hand():
    """Two legal cards. The net says 0 for all: half a chance of each thing and an edge of (26 - 26 + 78 - 26) / 3."""
    legal = torch.tensor([legal_row(5, 9)], dtype=torch.uint8)
    y = torch.rand(1, 13, 5)
    y[0, :2, 0] = torch.tensor([.2, .4])
    edge = torch.zeros(1, 13)
    edge[0, :2] = torch.tensor([16. / 3, 4. / 3])
    said, said_edge = train.answers(Says(torch.zeros(1, 52, 5)), torch.zeros(1, 525), legal)
    torch.testing.assert_close(said_edge[0, :2], torch.tensor([52 / 3, 52 / 3]))
    loss, n = train.loss_of(said, said_edge, legal, y, edge)
    # the edges are 12 and 16 too high; the hearts are .2 and .4 off; the edges' mean is 14 off, so 2 either way
    want = (1.44 + 2.56) / 2 + .2 * 4 * math.log(2) + 5 * (.04 + .16) / 2 + 1
    assert n == 2 and float(loss) == pytest.approx(want, rel=1e-5)


@pytest.mark.parametrize("output, chance", [(1, 1), (2, 2), (3, 3), (4, 4)])
def test_each_chance_is_compared_with_its_own_answer(output, chance):
    """The loss is lowest when a chance is right, and only that answer moves it."""
    legal = torch.tensor([legal_row(5)], dtype=torch.uint8)
    y = torch.tensor([0., .3, .3, .3, .3]).repeat(1, 13, 1)
    said = [torch.full((1, 13), .3) for _ in range(5)]
    said[0][:] = 0
    edge = torch.zeros(1, 13)
    right = float(train.loss_of(said, edge, legal, y, edge)[0])
    said[output] = torch.full((1, 13), .9)
    wrong = float(train.loss_of(said, edge, legal, y, edge)[0])
    cost = -.3 * math.log(.9 / .3) - .7 * math.log(.1 / .7)
    assert wrong - right == pytest.approx(.2 * cost, rel=1e-4)
    y[..., chance] = .9
    assert float(train.loss_of(said, edge, legal, y, edge)[0]) < wrong


def test_an_illegal_card_never_affects_the_loss():
    torch.manual_seed(2)
    legal = torch.tensor([legal_row(5, 9, 30), legal_row(0, 50)], dtype=torch.uint8)
    used = torch.zeros(2, 52, dtype=torch.bool)
    for i, cards in enumerate(legal.tolist()):
        used[i, [c for c in cards if c != 255]] = True
    out, y, edge = torch.randn(2, 52, 5), torch.rand(2, 13, 5), torch.randn(2, 13) * 9

    def loss_and_slope(out, y, edge):
        out = out.clone().requires_grad_()
        loss, n = train.loss_of(*train.answers(Says(out), torch.zeros(2, 525), legal), legal, y, edge)
        loss.backward()
        return loss.detach(), n, out.grad

    loss, n, slope = loss_and_slope(out, y, edge)
    assert n == 5 and not slope[~used].any() and slope[used].abs().min() > 0
    other_out = torch.where(used[:, :, None], out, torch.full_like(out, 7.))
    other_y = torch.where((legal != 255)[:, :, None], y, 1 - y)
    other_edge = torch.where(legal != 255, edge, edge + 500)
    again, _, same_slope = loss_and_slope(other_out, other_y, other_edge)
    assert torch.equal(loss, again) and torch.equal(slope, same_slope)


def test_measure_by_hand(tmp_path):
    """The net's best legal card gives up 4 points in one row and none in the other. Its favourite is never an
    illegal card, and the edge of an illegal card is in none of the scores."""
    legal = torch.tensor([legal_row(5, 9), legal_row(0, 50)], dtype=torch.uint8)
    out = torch.zeros(2, 52, 5)
    out[..., 0] = -5
    # an edge of 52 / 3 with no hearts, and 4 / 3 less for each one
    out[0, 5, 0], out[0, 9, 0] = 0, 3 / 13
    out[1, 0, 0], out[1, 50, 0] = 6 / 13, 0
    edge = torch.full((2, 13), 99.)
    edge[0, :2] = torch.tensor([52 / 3, 52 / 3 + 4])
    edge[1, :2] = torch.tensor([28 / 3, 52 / 3])
    got = train.measure(Says(out), (torch.zeros(2, 525, dtype=torch.uint8), legal, torch.zeros(2, 13, 5), edge, None), "cpu")
    assert got["gives_up"] == 2
    assert got["rmse"] == pytest.approx(math.sqrt(8 ** 2 / 4), abs=1e-4)


def test_measure_reads_every_row_as_training_does():
    """More rows than go in at once. Only the last 1,000 give anything up, and their inputs are 255, which is 1."""
    rows, seen = 9192, []
    x = torch.zeros(rows, 525, dtype=torch.uint8)
    x[-1000:] = 255

    class Hears(torch.nn.Module):
        def forward(self, x):
            seen.append(x)
            return torch.zeros(len(x), 52, 5)

    legal = torch.tensor([legal_row(5, 9)], dtype=torch.uint8).repeat(rows, 1)
    edge = torch.zeros(rows, 13)
    edge[-1000:, 1] = 9.192
    got = train.measure(Hears(), (x, legal, torch.zeros(rows, 13, 5), edge, None), "cpu")
    assert len(seen) == 2 and torch.equal(torch.cat(seen), x.float() / 255)
    assert got["gives_up"] == 1


def test_the_test_score_is_the_saved_net_on_the_test_deals(folder, tmp_path, capsys):
    out = str(tmp_path / "net.safetensors")
    train.main([folder, out, *SMALL, "--steps", "24"])
    printed = json.loads(re.search(r"TEST (.*)", capsys.readouterr().out)[1])
    net = NETS["plain"](32)
    net.load_state_dict(load_file(out))
    val, test = (train.measure(net, data.load(f"{folder}/{part}"), "cpu") for part in ("val", "test"))
    assert {k: printed[k] for k in test} == test != val
    assert printed["val"] == val["gives_up"]


@pytest.mark.parametrize("net", NETS)
def test_the_seed_decides_the_net(folder, tmp_path, net):
    files = [str(tmp_path / f"{k}.safetensors") for k in range(3)]
    for out, seed in zip(files, ("1", "1", "2")):
        train.main([folder, out, "--net", net, *SMALL, "--steps", "4", "--seed", seed])
    assert bytes_of(files[0]) == bytes_of(files[1]) != bytes_of(files[2])


@pytest.mark.parametrize("net", NETS)
def test_training_lowers_the_validation_loss(folder, tmp_path, capsys, net):
    out = str(tmp_path / "net.safetensors")
    train.main([folder, out, "--net", net, *SMALL, "--steps", "240", "--lr", "1e-2"])
    v = scores(capsys.readouterr().out)
    assert len(v) == 12
    assert v[-1]["loss"] < .6 * v[0]["loss"] and v[-1]["rmse"] < .6 * v[0]["rmse"]
    assert v[-1]["gives_up"] < .6 * v[0]["gives_up"]


class Killed(Exception):
    pass


def killed_at(monkeypatch, step, args):
    """Run until the given step's loss, then die: as a kill does, with nothing tidied."""
    real, steps = train.loss_of, []

    def loss_of(*a):
        if torch.is_grad_enabled():
            steps.append(1)
            if len(steps) == step:
                raise Killed
        return real(*a)

    with monkeypatch.context() as m:
        m.setattr(train, "loss_of", loss_of)
        with pytest.raises(Killed):
            train.main(args)


@pytest.mark.parametrize("net", NETS)
def test_a_killed_run_goes_on_to_the_same_bytes(folder, tmp_path, monkeypatch, capsys, net):
    """Killed between two saves, and in the middle of a pass over the rows."""
    args = ["--net", net, *SMALL, "--steps", "96", "--lr", "1e-2"]
    whole, parts = str(tmp_path / "whole.safetensors"), str(tmp_path / "parts.safetensors")
    train.main([folder, whole, *args])
    full = scores(capsys.readouterr().out)
    killed_at(monkeypatch, 40, [folder, parts, *args])
    assert not (tmp_path / "parts.safetensors").exists()
    capsys.readouterr()
    train.main([folder, parts, *args])
    text = capsys.readouterr().out
    assert "goes on after step 38\n" in text
    assert scores(text) == full[4:]
    assert bytes_of(whole) == bytes_of(parts)
    assert not (tmp_path / "parts.safetensors.part").exists()


def test_the_best_net_from_before_a_kill_is_kept(folder, good, tmp_path, monkeypatch):
    """Steps this long spoil the starting net at once, so the best one is from before the kill."""
    out = str(tmp_path / "net.safetensors")
    args = [folder, out, *SMALL, "--steps", "48", "--lr", "3", "--init", good]
    killed_at(monkeypatch, 30, args)
    train.main(args)
    assert bytes_of(out) == bytes_of(good)


def test_a_changed_argument_starts_over(folder, tmp_path, monkeypatch, capsys):
    args = [*SMALL, "--steps", "48"]
    fresh, out = str(tmp_path / "fresh.safetensors"), str(tmp_path / "net.safetensors")
    train.main([folder, fresh, *args, "--seed", "2"])
    killed_at(monkeypatch, 30, [folder, out, *args])
    assert (tmp_path / "net.safetensors.part").exists()
    capsys.readouterr()
    train.main([folder, out, *args, "--seed", "2"])
    assert "goes on" not in capsys.readouterr().out
    assert bytes_of(fresh) == bytes_of(out)


@pytest.mark.parametrize("lr", ["1e-3", "3"])
def test_init_is_the_first_score_and_a_floor(folder, good, tmp_path, capsys, lr):
    net = NETS["plain"](32)
    net.load_state_dict(load_file(good))
    val = data.load(folder + "/val")
    start = train.measure(net, val, "cpu")
    out = str(tmp_path / "net.safetensors")
    train.main([folder, out, *SMALL, "--steps", "24", "--lr", lr, "--init", good])
    text = capsys.readouterr().out
    assert f"start from {good} val {start}\n" in text and scores(text)[0] == start
    net.load_state_dict(load_file(out))
    assert train.measure(net, val, "cpu")["gives_up"] <= start["gives_up"]
    if lr == "3":
        assert min(v["gives_up"] for v in scores(text)[1:]) > start["gives_up"]


def test_init_refuses_another_width_or_net(folder, good, tmp_path):
    out = str(tmp_path / "net.safetensors")
    with pytest.raises(RuntimeError, match="size mismatch"):
        train.main([folder, out, *SMALL, "--width", "64", "--steps", "4", "--init", good])
    with pytest.raises(RuntimeError, match="Missing key"):
        train.main([folder, out, *SMALL, "--net", "window12x2", "--steps", "4", "--init", good])


def test_the_best_checkpoint_is_saved_not_the_last(folder, tmp_path, monkeypatch, capsys):
    """The scores are made up, best at the 5th of 12 and again at the 7th. The first of two equals is kept."""
    gives_up, nets = [9, 8, 7, 6, 2, 3, 2, 4, 5, 5, 5, 5, 0], []

    def measure(net, rows, device):
        nets.append(train.copy_of(net))
        return {"gives_up": gives_up[len(nets) - 1]}

    monkeypatch.setattr(train, "measure", measure)
    out = str(tmp_path / "net.safetensors")
    train.main([folder, out, *SMALL, "--steps", "12"])
    assert len(nets) == 13
    saved = load_file(out)
    same = [all(torch.equal(saved[k], n[k]) for k in saved) for n in nets]
    assert same == [k in (4, 12) for k in range(13)]    # the 13th is the test score, of the net that's saved
    assert '"val": 2' in capsys.readouterr().out


def test_defaults():
    a = vars(train.arguments(["data", "out"]))
    assert a == {"dir": "data", "out": "out", "net": "plain", "deals": 40000, "steps": 3100, "width": 256, "batch": 4096,
                 "lr": 3e-3, "seed": 1, "threads": 4, "device": "cpu", "init": None}


def test_wandb_gets_numbers_and_settings_only(folder, tmp_path, monkeypatch):
    """A stand-in for wandb that keeps what it's given."""
    logged, asked = [], {}

    class Run:
        id, summary = "abc", {}

        def log(self, numbers, step):
            logged.append((step, sorted(numbers)))

        def finish(self):
            asked["finished"] = True

    fake = types.SimpleNamespace(Settings=dict, init=lambda **k: asked.update(k) or Run())
    monkeypatch.setitem(sys.modules, "wandb", fake)
    monkeypatch.setenv("WANDB_PROJECT", "toy")
    args = [folder, str(tmp_path / "toy-1.safetensors"), *SMALL, "--steps", "100"]
    killed_at(monkeypatch, 60, args)
    assert asked["id"] is None
    train.main(args)
    assert asked["settings"] == {"console": "off", "disable_git": True, "disable_code": True, "x_disable_meta": True,
                                 "x_save_requirements": False}
    assert asked["name"] == "toy-1" and asked["id"] == "abc" and asked["resume"] == "allow" and asked["finished"]
    assert asked["config"] == {**vars(train.arguments(args)), "weights": 26468}
    assert (50, ["loss", "lr", "seconds"]) in logged and (8, ["seconds", "val/gives_up", "val/loss", "val/rmse"]) in logged
    assert set(Run.summary) == {"test/rmse", "test/gives_up", "test/loss", "val/best_gives_up"}
