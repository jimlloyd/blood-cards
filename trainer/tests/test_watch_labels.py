"""Watching a folder of labels fill up. Nothing here sleeps: each test says what happens at every wait."""
import os
import sys
import types

import numpy as np
import pytest
from make import legal_row, row, write

from trainer import watch_labels

LEGAL = [legal_row(3, 10, 49), legal_row(5, 9)]
# hearts, the queen, wins the trick, my moon, another's moon
CHANCES = [row([3, 0, .6, 0, 0], [0, 1, 1, 0, 0], [13, 1, 1, 1, 0], width=5, dtype=np.float32),
           row([2, 0, .5, 0, 0], [0, 0, 0, 0, .5], width=5, dtype=np.float32)]
# The points are 3, 13, 26, 2 and 0. The edges are 14/3, -26/3 and 26, then 6 and 0, so the gaps are 64/3 and 6.
MEANS = {"points": 8.8, "queen": .4, "win": .62, "my_moon": .2, "other_moon": .1, "gap": 13.6667}
SAID = "decisions 2, deals 1, points 8.8, queen 0.4, win 0.62, my_moon 0.2, other_moon 0.1, gap 13.6667"


@pytest.fixture(autouse=True)
def no_wandb(monkeypatch):
    """Without WANDB_PROJECT, importing wandb at all is an error."""
    monkeypatch.delenv("WANDB_PROJECT", raising=False)
    monkeypatch.setitem(sys.modules, "wandb", None)


@pytest.fixture
def wandb(monkeypatch):
    """A stand-in for wandb that keeps what it's given."""
    kept = types.SimpleNamespace(logged=[], asked=[], finished=0)

    class Run:
        def log(self, numbers, step):
            kept.logged.append((step, numbers))

        def finish(self):
            kept.finished += 1

    fake = types.SimpleNamespace(Settings=dict, init=lambda **k: kept.asked.append(k) or Run())
    monkeypatch.setitem(sys.modules, "wandb", fake)
    monkeypatch.setenv("WANDB_PROJECT", "toy")
    return kept


def part(folder, name, facts_at, input_at, chances=CHANCES):
    write(folder, name, LEGAL, [7, 7], chances=chances)
    os.utime(folder / f"{name}.facts.safetensors", (facts_at, facts_at))
    os.utime(folder / f"{name}.input.safetensors", (input_at, input_at))


def waits(*steps):
    """A wait that does the next of these steps each time, and is ctrl-C when none is left."""
    left = list(steps)

    def wait(seconds):
        if not left:
            raise KeyboardInterrupt
        left.pop(0)()
    return wait


def never(seconds):
    pytest.fail("it waited")


def nothing():
    pass


def watched(capsys, folder, *args, wait):
    watch_labels.main([str(folder), *args], wait)
    return capsys.readouterr().out.splitlines()


def test_numbers_by_hand(tmp_path, capsys, wandb):
    part(tmp_path, "val", 1000, 1000)
    assert watched(capsys, tmp_path, "--parts", "1", wait=never) == ["val: " + SAID]
    assert wandb.logged == [(1, {"part": "val", "decisions": 2, "deals": 1, **MEANS})]


def test_parts_are_reported_in_finishing_order(tmp_path, capsys, wandb):
    """A part is finished when the later of its files is. Two are there at the start, and one comes later."""
    part(tmp_path, "val", 1000, 900)
    part(tmp_path, "test", 950, 1090)
    lines = watched(capsys, tmp_path, wait=waits(nothing, lambda: part(tmp_path, "train0", 1100, 1095), nothing))
    assert lines == ["val: " + SAID, f"test: {SAID}, seconds 90", f"train0: {SAID}, seconds 10"]
    assert [(step, n["part"], n.get("seconds")) for step, n in wandb.logged] == [(1, "val", None), (2, "test", 90), (3, "train0", 10)]
    assert wandb.finished == 1


def test_it_stops_after_the_parts_it_was_asked_for(tmp_path, capsys, wandb):
    for k in range(3):
        part(tmp_path, f"train{k}", 1000 + k, 1000 + k)
    assert len(watched(capsys, tmp_path, "--parts", "2", wait=never)) == 2
    assert wandb.finished == 1


@pytest.mark.parametrize("end", ["facts", "input"])
def test_an_unfinished_part_waits_until_it_is_whole(tmp_path, capsys, end):
    """Missing, empty, cut short, and as the labeller leaves it until the end: zeros where the header goes."""
    part(tmp_path, "val", 1000, 1000)
    path = tmp_path / f"val.{end}.safetensors"
    whole = path.read_bytes()
    header = 8 + int.from_bytes(whole[:8], "little")
    path.unlink()
    part(tmp_path, "test", 1100, 1100)
    unfinished = [b"", whole[:5], whole[:header - 9], whole[:-1], bytes(header), bytes(header) + whole[header:]]
    lines = []

    def leave(content):
        lines.append(capsys.readouterr().out)
        path.write_bytes(content)
        os.utime(path, (1130, 1130))

    steps = [lambda content=content: leave(content) for content in [*unfinished, whole]]
    last = watched(capsys, tmp_path, wait=waits(*steps, nothing))
    assert lines == [f"test: {SAID}\n"] + [""] * len(unfinished)
    assert last == [f"val: {SAID}, seconds 30"]


def test_a_refused_part_is_said_once_and_not_logged(tmp_path, capsys, wandb):
    """It still counts as a part, and the next one's seconds start from it."""
    part(tmp_path, "val", 1000, 1000)
    part(tmp_path, "test", 1050, 1050, chances=[CHANCES[0], CHANCES[1] * 9])
    lines = watched(capsys, tmp_path, "--parts", "3", wait=waits(nothing, lambda: part(tmp_path, "train0", 1070, 1070)))
    assert lines == ["val: " + SAID, "test: refused, a chance is too large", f"train0: {SAID}, seconds 20"]
    assert [n["part"] for _, n in wandb.logged] == ["val", "train0"]


def test_a_whole_part_with_no_labels_is_refused(tmp_path, capsys):
    part(tmp_path, "val", 1000, 1000, chances=None)
    part(tmp_path, "test", 1050, 1050)
    lines = watched(capsys, tmp_path, "--parts", "2", wait=never)
    assert lines == ["val: refused, it has no 'counts'", f"test: {SAID}, seconds 50"]


def test_it_changes_nothing_in_the_folder(tmp_path, capsys, wandb):
    part(tmp_path, "val", 1000, 1000)
    part(tmp_path, "test", 1100, 1100)
    (tmp_path / "test.input.safetensors").write_bytes(b"half")

    def contents():
        return {f.name: (f.read_bytes(), f.stat().st_mtime_ns) for f in tmp_path.iterdir()}

    before = contents()
    assert len(watched(capsys, tmp_path, wait=waits(nothing))) == 1
    assert contents() == before


def test_wandb_gets_a_new_run_and_no_details_of_the_machine(tmp_path, wandb):
    folder = str(tmp_path) + "/"
    for _ in range(2):
        watch_labels.main([folder, "--every", "5"], waits())
    assert len(wandb.asked) == 2 and wandb.finished == 2
    for asked in wandb.asked:
        assert asked["id"] is None and asked["name"] == "labels " + tmp_path.name
        assert asked["config"] == {"folder": folder, "every": 5, "parts": None}
        assert asked["settings"] == {"console": "off", "disable_git": True, "disable_code": True, "x_disable_meta": True,
                                     "x_save_requirements": False}


def test_it_waits_as_long_as_it_was_told(tmp_path):
    asked = []

    def wait(seconds):
        asked.append(seconds)
        raise KeyboardInterrupt

    watch_labels.main([str(tmp_path), "--every", "5"], wait)
    watch_labels.main([str(tmp_path)], wait)
    assert asked == [5, 30]
