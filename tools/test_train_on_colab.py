"""Tests for train_on_colab.py, on a fake machine (fake_colab) with a fake trainer. From the top of the repo:

    uv run --project trainer python -m pytest tools -q

Nothing here reaches Colab or the network: git is told that this checkout is the repo on GitHub.
"""
import hashlib
import json
import shutil
import signal
import subprocess
import time

import pytest

from train_on_colab import GPUS
from test_label_on_colab import TOOLS, Seat, watched

NETS = ["w40-s1", "w40-s2", "w100-s1", "w100-s2"]
HIGH, L4, G4 = [["--gpu", "T4", "--high-mem"], ["--gpu", "L4"], ["--gpu", "G4"]]


class NetSeat(Seat):
    """Two folders of data, a starting net, a place for the nets, and a fake Colab. The starting net is the first upload, then
    come the 6 files of w40 and the 6 of w100."""

    def __init__(self, folder):
        super().__init__(folder)
        self.w40, self.w100 = self.data("labels/w40"), self.data("labels/w100")
        self.args = ["--data", self.w40, 480000, "--data", self.w100, 544000, "--init", self.net, "--seeds", 1, 2]

    def data(self, name):
        folder = self.home / name
        folder.mkdir(parents=True)
        for part in ("val", "test", "train0"):
            for kind in ("facts", "input"):
                (folder / f"{part}.{kind}.safetensors").write_text(f"{name} {part} {kind}")
        return folder

    def start(self, *more, args=None, **how):
        return self.command("train_on_colab", self.out, *(args or self.args), "--every", .05, *more, **how)

    def nets(self):
        return sorted(f.name.removesuffix(".safetensors") for f in self.out.glob("*.safetensors"))

    def trained(self):
        return [line.split()[5].split("/")[-1].removesuffix(".new") for line in (self.home / "ran").read_text().splitlines()
                if line.startswith("trainer")]

    def whole(self, names=NETS, init="a net"):
        """Is each of these nets here, and no other, and was it trained on what it should have been? Is nothing else left?"""
        commit = subprocess.run(["git", "-C", TOOLS, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        for name in names:
            folder, seed = name.split("-s")
            data = {f.name: f.read_text() for f in (self.home / "labels" / folder).iterdir()}
            assert json.loads((self.out / f"{name}.safetensors").read_text()) == {
                "net": "window12x2", "width": "512", "deals": {"w40": "480000", "w100": "544000"}[folder], "steps": "37200",
                "device": "cuda", "seed": seed, "init": init, "commit": commit, "data": data}
        return {f.name for f in self.out.iterdir()} - {"MACHINE-MAY-BE-RUNNING.txt"} \
            == {"settings.json", *(f"{name}.{kind}" for name in names for kind in ("safetensors", "log"))} \
            and all((self.out / f"{name}.log").read_text() == f"TEST {name}.new\n" for name in names)


@pytest.fixture
def seat(tmp_path):
    yield from watched(NetSeat(tmp_path))


def until(p, true):
    while not true():
        assert p.poll() is None
        time.sleep(.01)


def asked(seat):
    """The options of each request for a machine."""
    return [call[3:] for call in seat.calls("new")]


def test_what_each_gpu_is_asked_for_by_and_called():
    """A wrong name here would mean that a machine of ours with no name is never recognised."""
    assert {name: tuple(kind) for name, kind in GPUS.items()} == {
        "T4": (("--gpu", "T4"), "T4"), "T4+": (("--gpu", "T4", "--high-mem"), "T4"), "L4": (("--gpu", "L4"), "L4"),
        "G4": (("--gpu", "G4"), "G4"), "A100": (("--gpu", "A100"), "A100"),
        "A100+": (("--gpu", "A100", "--high-mem"), "A100"), "H100": (("--gpu", "H100"), "H100")}


def test_a_whole_run_and_then_the_same_again(seat):
    code, said = seat.run()
    assert code == 0 and seat.whole(), said
    assert seat.trained() == NETS and asked(seat) == [HIGH] and len(seat.calls("upload")) == 13
    assert seat.calls("new")[0][2].startswith("nets-") and [c[0] for c in seat.calls()[-2:]] == ["stop", "sessions"]
    settings = json.loads((seat.out / "settings.json").read_text())
    assert settings["init_sha256"] == hashlib.sha256(b"a net").hexdigest() and settings["w40 below"] == 480000
    assert settings["w40/val.facts.safetensors"] == hashlib.sha256(b"labels/w40 val facts").hexdigest()

    seat.plan()
    code, said = seat.run()
    assert code == 0 and "no machine is needed" in said and seat.calls() == [] and seat.whole()


def test_a_folder_and_nothing_else(seat):
    code, said = seat.run(args=["--data", seat.w40, 480000])
    assert code == 0 and seat.whole(["w40-s1"], init=None) and len(seat.calls("upload")) == 6


def test_seeds_can_be_added(seat):
    assert seat.run("--seeds", 1)[0] == 0 and seat.whole(["w40-s1", "w100-s1"])
    seat.plan()
    assert seat.run()[0] == 0 and seat.whole() and seat.trained() == ["w40-s2", "w100-s2"]


def test_only_the_data_that_is_needed_goes_up(seat):
    assert seat.run()[0] == 0
    (seat.out / "w100-s2.safetensors").unlink()
    seat.plan()
    assert seat.run()[0] == 0 and seat.whole() and seat.trained() == ["w100-s2"] and len(seat.calls("upload")) == 7


def test_training_begins_while_the_rest_goes_up(seat):
    seat.plan(upload_8="slow", slow_seconds=4)
    p = seat.start()
    until(p, lambda: "w40-s2" in seat.trained())
    assert len(seat.calls("upload")) == 8
    assert p.wait(timeout=30) == 0 and seat.whole()


def test_a_net_comes_home_while_the_rest_goes_up(seat):
    """Each upload takes longer than the time between looks."""
    seat.plan(**{f"upload_{i}": "slow" for i in range(8, 14)}, slow_seconds=.5)
    p = seat.start()
    until(p, lambda: "w40-s1" in (seat.nets() if seat.out.exists() else []))
    assert len(seat.calls("upload")) < 13
    assert p.wait(timeout=30) == 0 and seat.whole()


def test_a_machine_is_lost_after_one_net(seat):
    """The second net never comes down, and the next machine trains only what isn't here."""
    seat.plan(download_2="die", seconds=.3)
    code, said = seat.run()
    assert code == 0 and seat.whole() and "LOST A MACHINE" in said and "1 nets came from it" in said
    assert len(seat.calls("new")) == 2 and seat.trained().count("w40-s1") == 1
    assert seat.trained()[-3:] == NETS[1:] and "Machines lost on the way: 1." in said.splitlines()[-1]


def test_a_machine_is_lost_in_an_upload(seat):
    seat.plan(upload_5="die")
    code, said = seat.run()
    assert code == 0 and seat.whole() and "0 nets came from it" in said and len(seat.calls("upload")) == 5 + 13


def test_two_machines_in_a_row_with_nothing_done(seat):
    seat.plan(upload_3="die", upload_6="die")
    code, said = seat.run()
    assert code == 1 and "two machines in a row were lost before a net was finished" in said
    assert len(seat.calls("new")) == 2 and seat.whole([])


@pytest.mark.parametrize("damage", ["damage", "swap"])
@pytest.mark.parametrize("number, home", [(1, []), (4, []), (10, NETS[:2])], ids=["the net", "the first folder", "the second"])
def test_a_file_is_damaged_on_the_way_there(seat, number, home, damage):
    """Once with a byte changed, and once with a whole file that isn't the right one."""
    seat.plan(**{f"upload_{number}": damage})
    code, said = seat.run()
    assert code == 1 and "ended early, with exit code" in said and seat.whole(home) and seat.trained() == home
    seat.plan()
    assert seat.run()[0] == 0 and seat.whole() and seat.trained() == [name for name in NETS if name not in home]


def test_a_net_is_damaged_on_the_way_back(seat):
    seat.plan(download_1="damage")
    code, said = seat.run()
    assert code == 0 and seat.whole() and said.count("damaged on the way") == 1 and len(seat.calls("download")) == 5


def test_a_net_that_never_comes_right(seat):
    seat.plan(**{f"download_{i}": "damage" for i in range(1, 99)})
    code, said = seat.run()
    assert code == 1 and "in 5 tries" in said and seat.nets() == []


def test_refused_kinds_are_tried_in_turn(seat):
    seat.plan(**{f"new_{i}": "refuse" for i in range(1, 7)})
    code, said = seat.run()
    assert code == 0 and seat.whole() and asked(seat) == [HIGH, L4, G4, HIGH, L4, G4, HIGH]
    lines = [line.split(" ", 1)[1] for line in said.splitlines() if " refused " in line]
    assert len(lines) == 3 and lines[1] == "refused 2 times, last: --gpu L4: [colab] Allocation refused (precondition failed)"


def test_other_kinds_can_be_named(seat):
    seat.plan(new_1="503")
    code, said = seat.run("--gpus", "H100", "T4")
    assert code == 0 and asked(seat) == [["--gpu", "H100"], ["--gpu", "T4"]]


def stray(hardware):
    return f"[?] m-s-stray | Hardware: {hardware}"


REFUSED = {"new_1": "503", "new_2": "503", "new_3": "503"}     # a T4, an L4 and a G4. The list after the third is the seventh


@pytest.mark.parametrize("hardware, since", [("T4", 3), ("T4", 7), ("L4", 5), ("L4", 7), ("G4", 7)])
def test_a_refused_request_grants_a_machine_all_the_same(seat, hardware, since):
    """It's of the kind just asked for, or of one asked for before that. It's stopped only with --only-us."""
    seat.plan(**REFUSED, others={stray(hardware): since})
    code, said = seat.run()
    assert code == 1 and "a GPU machine with no name has appeared, and we won't rent a second" in said and seat.nets() == []
    assert seat.stops("m-s-stray") == 0 and "stop -s m-s-stray\n" in seat.alarm() and len(seat.calls("new")) == since // 2
    seat.plan(**REFUSED, others={stray(hardware): since})
    code, said = seat.run("--only-us")
    assert code == 0 and seat.whole() and seat.stops("m-s-stray") == 1 and "!!!" not in said and not seat.alarm()
    assert said.index("m-s-stray is gone") < said.index("got one")


@pytest.mark.parametrize("hardware", ["T4", "L4", "G4"])
def test_it_comes_while_a_machine_trains(seat, hardware):
    """A machine of another kind was granted by then."""
    seat.plan(**REFUSED, others={stray(hardware): 10}, seconds=.3)
    code, said = seat.run("--only-us", setup="t.LATE = 9")
    assert code == 0 and seat.whole() and seat.stops("m-s-stray") == 1
    assert said.index("got one") < said.index("m-s-stray is gone") < said.index("w100-s2 is here")
    (seat.out / "w40-s1.safetensors").unlink()
    seat.plan(**REFUSED, others={stray(hardware): 10})
    code, said = seat.run()
    assert code == 1 and seat.whole() and seat.stops("m-s-stray") == 0 and "stop -s m-s-stray\n" in seat.alarm()


def test_a_kind_that_an_earlier_machine_was_asked_for(seat):
    """The first machine is an L4. The second is a T4, and then another L4 comes: the ninth list is the one after the T4."""
    seat.plan(new_1="refuse", exec_2="die", others={stray("L4"): 10})
    code, said = seat.run("--only-us")
    assert code == 0 and seat.whole() and asked(seat) == [HIGH, L4, HIGH] and seat.stops("m-s-stray")


@pytest.mark.parametrize("more", [[], ["--only-us"]], ids=["", "only us"])
@pytest.mark.parametrize("line, since", [
    (stray("V5E1"), 4), (stray("H100"), 4), (stray("A100"), 4), (stray("T4"), 1), ("[other] m-s-stray | Hardware: T4", 4),
], ids=["a v5e-1", "another GPU", "a GPU we'd have asked for later", "there before", "another session of the tool"])
def test_machines_that_are_not_ours_are_left_alone(seat, line, since, more):
    seat.plan(others={line: since}, seconds=.1)
    code, said = seat.run(*more, setup="t.LATE = 9")
    assert code == 0 and seat.whole() and "m-s-stray" not in said and seat.stops("m-s-stray") == 0


def test_an_alarm_stays_while_its_machine_may_be_there(seat):
    who = "[?] m-s-who | Hardware: L4"
    seat.plan(new_1="refuse", others={who: 6}, seconds=.1)
    assert seat.run()[0] == 1 and "stop -s m-s-who" in seat.alarm()
    for line, gpus, stays in ((who, ["T4"], True), ("[?] m-s-jim | Hardware: L4", ["T4", "L4"], True),
                              ("[labels-old] m-s-old | Hardware: V5E1", ["T4"], True),
                              ("[nets-old] m-s-old | Hardware: L4", ["T4"], True), ("[?] m-s-jim | Hardware: L4", ["T4"], False)):
        (seat.out / "w40-s1.safetensors").unlink()
        seat.plan(others={line: 1})
        code, said = seat.run("--gpus", *gpus)
        assert code == 0 and "WARNING: an earlier run left" in said and bool(seat.alarm()) == stays, line


@pytest.mark.parametrize("name", ["labels-old", "nets-old"])
def test_a_machine_from_an_earlier_run_is_named(seat, name):
    seat.plan(others={f"[{name}] m-s-old | Hardware: V5E1": 1, "[mine] m-s-mine | Hardware: T4": 1})
    code, said = seat.run()
    assert code == 0 and said.count("WARNING") == 1 and f"stop -s {name}" in said and seat.stops(name) == 0


def test_the_trainer_fails(seat):
    seat.plan(trainer_fails_at="w40-s2")
    code, said = seat.run()
    assert code == 1 and "machine: train.py: no" in said and "ended early, with exit code 1" in said
    assert seat.whole(["w40-s1"]) and len(seat.calls("new")) == 1
    seat.plan()
    assert seat.run()[0] == 0 and seat.whole() and seat.trained() == NETS[1:]


@pytest.mark.parametrize("number", [signal.SIGINT, signal.SIGTERM])
@pytest.mark.parametrize("upload", [1, 3, 9], ids=["of the net", "of the first folder", "of the second"])
def test_a_signal_in_an_upload(seat, number, upload):
    seat.plan(**{f"upload_{upload}": "slow"})
    p = seat.start()
    until(p, lambda: len(seat.calls("upload")) == upload)
    began = time.monotonic()
    p.send_signal(number)
    said = p.communicate(timeout=20)[0]
    assert p.returncode == 1 and f"stopped by {number.name}" in said and time.monotonic() - began < 10
    assert seat.calls("stop") and not seat.rented() and not list(seat.out.glob("compressed-*")) and "!!!" not in said


def test_the_time_limit_in_an_upload(seat):
    seat.plan(upload_3="slow")
    code, said = seat.run("--hours", "0.0008")
    assert code == 1 and "the time limit is up" in said and seat.calls("stop")


def test_it_shouts_when_the_machine_will_not_stop(seat):
    seat.plan(**{f"stop_{i}": "fail" for i in range(1, 99)})
    code, said = seat.run()
    assert code == 1 and seat.whole() and "MAY STILL BE RUNNING" in said and "stop -s m-s-fake" in seat.alarm()
    (seat.home / "session").unlink()


@pytest.mark.parametrize("more, why", [
    (["--net", "plain"], "net was window12x2 and is now plain"),
    (["--width", 256], "width was 512 and is now 256"),
    (["--steps", 100], "steps was 37200 and is now 100"),
    (["--commit", "HEAD~1"], "commit was"),
    (["--data", "labels/w5", 5], "w5 below was not recorded and is now 5; w5/val.facts.safetensors was not recorded"),
])
def test_other_settings_are_refused(seat, more, why):
    assert seat.run()[0] == 0
    before = (seat.out / "settings.json").read_text()
    seat.plan()
    seat.data("labels/w5")
    code, said = seat.run(*(seat.home / arg if arg == "labels/w5" else arg for arg in more))
    assert code == 1 and why in said and seat.calls() == [] and (seat.out / "settings.json").read_text() == before


def test_other_data_or_another_starting_net_is_refused(seat):
    assert seat.run()[0] == 0
    seat.plan()
    train, more = seat.w40 / "train0.input.safetensors", [seat.w40 / f"train1.{kind}.safetensors" for kind in ("facts", "input")]
    kept = train.read_text()

    def refused(why, args=seat.args):
        code, said = seat.run(args=args)
        return code == 1 and why in said and seat.calls() == []
    assert refused("w40 below was 480000 and is now 480001", [*seat.args[:2], 480001, *seat.args[3:]])
    assert refused("w100 below was 544000 and is now not used", [*seat.args[:3], *seat.args[6:]])
    assert refused("init_sha256 was", seat.args[:6])
    train.write_text("other labels")
    assert refused("w40/train0.input.safetensors was")
    train.write_text(kept)
    for file in more:
        file.write_text("more labels")
    assert refused("w40/train1.facts.safetensors was not recorded")
    for file in more:
        file.unlink()
    seat.net.write_text("another net")
    assert refused("init_sha256 was")
    seat.net.write_text("a net")
    (seat.out / "settings.json").unlink()
    assert refused("and 14 more")


@pytest.mark.parametrize("name", ["w40", "W40"])
def test_two_folders_with_the_same_name(seat, name):
    code, said = seat.run("--data", seat.data(f"others/{name}"), 480000)
    assert code == 2 and "rename one" in said and seat.calls() == [] and not seat.out.exists()


@pytest.mark.parametrize("more, why", [
    (["--data", "{home}/labels", 5], "has no val.facts.safetensors"),
    (["--data", "{home}/empty", 5], "has no train*.facts.safetensors"),
    (["--data", "{home}/two words", 5], "may only have letters"),
    (["--data", "{home}/labels/w40", "5k"], "needs a deal number after it, not 5k"),
    (["--init", "{home}/nothing"], "there's no net at"),
    (["--gpus", "L4+"], "invalid choice"),
    (["--steps", 0], "a number is too small"),
    (["--commit", "nonsense"], "isn't a commit"),
    (["--colab", "/no/such/colab"], "there's no /no/such/colab command"),
])
def test_bad_arguments_rent_nothing(seat, more, why):
    for name in ("empty", "two words"):
        shutil.copytree(seat.w40, seat.home / name)
    for kind in ("facts", "input"):
        (seat.home / f"empty/train0.{kind}.safetensors").unlink()
    code, said = seat.run(*(str(arg).replace("{home}", str(seat.home)) for arg in more), args=seat.args[3:])
    assert code != 0 and why in said and seat.calls() == [] and not seat.out.exists()


def test_a_commit_that_is_not_on_github(seat, tmp_path):
    subprocess.run(["git", "init", "-q", "--bare", tmp_path / "bare"], check=True)
    seat.on_github(tmp_path / "bare")
    code, said = seat.run()
    assert code == 1 and "Push it first" in said and seat.calls() == []
