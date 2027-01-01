"""Tests for label_on_colab.py, on a fake machine (fake_colab). From the top of the repo:

    uv run --project trainer python -m pytest tools -q

Nothing here reaches Colab or the network: git is told that this checkout is the repo on GitHub.
"""
import hashlib
import json
import os
import pathlib
import signal
import subprocess
import sys
import time

import pytest

TOOLS = pathlib.Path(__file__).resolve().parent
REPO = "https://github.com/rheged-project/blood-cards"
NAMES = ["val", "test", "train0", "train1", "train2"]
SMALL = ["--deals", "30", "--part", "10", "--held-out", "4", "--every", "0.05"]


class Seat:
    """A folder with a net, a place for the files, and a fake Colab."""

    def __init__(self, folder):
        self.home, self.net, self.out = folder, folder / "net.safetensors", folder / "out"
        self.net.write_text("a net")
        self.env = {**os.environ, "FAKE_COLAB": str(folder)}
        self.on_github(TOOLS.parent)
        self.plan()

    def on_github(self, repo):
        self.env |= {"GIT_CONFIG_COUNT": "1", "GIT_CONFIG_KEY_0": f"url.file://{repo}.insteadOf", "GIT_CONFIG_VALUE_0": REPO}

    def plan(self, **wrong):
        """What goes wrong from here on. The calls so far are checked and forgotten."""
        self.only_our_machine_was_stopped()
        (self.home / "plan.json").write_text(json.dumps({k.replace("_", " "): v for k, v in wrong.items()}))
        (self.home / "calls").write_text("")
        (self.home / "ran").write_text("")

    def start(self, *more, first=320000, setup="pass"):
        code = f"import sys; sys.path.insert(0, {str(TOOLS)!r}); import label_on_colab as t; {setup}; t.main()"
        fake = ["--colab", str(TOOLS / "fake_colab")]
        return subprocess.Popen([sys.executable, "-c", code, str(self.net), str(self.out), str(first), *fake, *SMALL, *more],
                                env=self.env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)

    def run(self, *more, **how):
        """The exit code, and everything it printed."""
        p = self.start(*more, **how)
        try:
            said = p.communicate(timeout=40)[0]
        finally:
            p.kill()
        return p.returncode, said

    def calls(self, command=""):
        calls = self.home / "calls"
        lines = calls.read_text().splitlines() if calls.exists() else []
        return [c for c in map(json.loads, lines) if command in ("", c[0])]

    def only_our_machine_was_stopped(self):
        for command in self.calls("stop"):
            assert command in (["stop", "-s", self.calls("new")[0][2]], ["stop", "-s", "m-s-fake"])

    def ran(self, command):
        """How many times the machine ran this."""
        return (self.home / "ran").read_text().split().count(command)

    def rented(self):
        return (self.home / "session").exists()

    def parts(self):
        facts, inputs = ({f.name.split(".")[0] for f in self.out.glob(f"*.{kind}.safetensors")} for kind in ("facts", "input"))
        return sorted(facts & inputs)

    def whole(self):
        """Is every part here, and each file what the labeller wrote for it?"""
        commit = subprocess.run(["git", "-C", TOOLS, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        rows = [("val", 800000, 4, 40), ("test", 900000, 4, 200), *((f"train{i}", 320000 + 10 * i, 10, 40) for i in range(3))]
        files = {f"{name}.{kind}.safetensors": {"kind": kind, "net": "a net", "commit": commit, "worlds": worlds, "seed": 1001,
                                                "first-deal": first, "trials": deals}
                 for name, first, deals, worlds in rows for kind in ("facts", "input")}
        return {f.name: json.loads(f.read_text()) for f in self.out.iterdir() if f.name != "settings.json"} == files


@pytest.fixture
def seat(tmp_path):
    seat = Seat(tmp_path)
    yield seat
    seat.only_our_machine_was_stopped()
    assert not seat.rented()


def test_a_whole_run_and_then_the_same_again(seat):
    code, said = seat.run()
    assert code == 0, said
    assert seat.whole()
    assert json.loads((seat.out / "settings.json").read_text())["net_sha256"] == hashlib.sha256(b"a net").hexdigest()
    assert [said.index(f" {name} is here") for name in NAMES] == sorted(said.index(f" {name} is here") for name in NAMES)
    assert "5 parts, 38 deals" in said and "/{val,test} " in said and "/train{0..2} --sample" in said
    assert [c[0] for c in seat.calls()[-2:]] == ["stop", "sessions"]
    assert seat.calls("new") == [["new", "-s", seat.calls("stop")[0][2], "--tpu", "v5e1"]]

    seat.plan()
    code, said = seat.run()
    assert code == 0 and "no machine is needed" in said and seat.calls() == []


def test_it_makes_only_the_parts_that_are_missing(seat):
    """A part with one of its files is missing."""
    assert seat.run()[0] == 0
    for gone in ("test.facts", "test.input", "train1.input"):
        (seat.out / f"{gone}.safetensors").unlink()
    seat.plan()
    code, said = seat.run()
    assert code == 0 and seat.whole()
    assert "2 of 5 parts" in said and len(seat.calls("download")) == 4 and seat.ran("cards") == 2


def test_refused_and_then_given_a_machine(seat):
    seat.plan(new_1="refuse", new_2="refuse")
    code, said = seat.run()
    assert code == 0 and seat.whole()
    assert said.count("HTTP 503 while allocating V5E1") == 2 and len(seat.calls("new")) == 3


def test_it_stops_asking_in_the_end(seat):
    seat.plan(**{f"new_{i}": "refuse" for i in range(1, 99)})
    code, said = seat.run("--wait", "0.01")
    assert code == 1 and "no v5e-1 in 0.01 minutes" in said and len(seat.calls("new")) > 1


def test_a_machine_with_no_name_is_not_asked_for_twice(seat):
    """The request timed out, but Colab gave us a machine. It isn't ours for certain, so it's reported and left."""
    seat.plan(new_1="lose")
    code, said = seat.run()
    assert code == 1 and "stop -s m-s-fake" in said and len(seat.calls("new")) == 1
    assert seat.rented()
    (seat.home / "session").unlink()


def test_lost_connections(seat):
    """The first `exec` does its work and the answer is lost; later ones and a download never arrive."""
    seat.plan(upload_1="fail", exec_1="lose", exec_3="fail", exec_4="lose", download_2="fail", sessions_4="fail")
    code, said = seat.run()
    assert code == 0 and seat.whole(), said
    assert said.count("machine: labelling with") == 1 and seat.ran("curl") == 1


@pytest.mark.parametrize("damage", ["damage", "swap"])
def test_a_damaged_download_is_fetched_again(seat, damage):
    """Once with a byte changed, and once with a whole file that isn't the right one."""
    seat.plan(download_1=damage)
    code, said = seat.run()
    assert code == 0 and seat.whole()
    assert said.count("damaged on the way") == 1


def test_a_download_that_never_comes_right(seat):
    """The first of the two files is whole every time, and isn't kept without the other."""
    seat.plan(**{f"download_{i}": "damage" for i in range(2, 99, 2)})
    code, said = seat.run()
    assert code == 1 and "in 5 tries" in said and list(seat.out.glob("*.safetensors")) == []


def test_the_machine_dies_and_the_same_command_carries_on(seat):
    seat.plan(download_6="die", seconds=.2)
    code, said = seat.run()
    assert code == 1 and "the machine is gone" in said
    kept = seat.parts()
    assert kept == ["test", "val"]
    seat.plan()
    code, said = seat.run()
    assert code == 0 and seat.whole() and "3 of 5 parts" in said


def test_the_tool_forgets_our_name(seat):
    """The machine is still rented then, and only its endpoint can stop it."""
    seat.plan(exec_2="forget")
    code, said = seat.run()
    assert code == 1 and not seat.rented()
    assert seat.calls("stop")[-1] == ["stop", "-s", "m-s-fake"]


def test_the_machine_stops_answering(seat):
    seat.plan(**{f"exec_{i}": "fail" for i in range(2, 99)})
    code, said = seat.run(setup="t.SILENCE = .5")
    assert code == 1 and "stopped answering" in said


def test_the_labeller_fails(seat):
    seat.plan(labeller_fails_at="320010")
    code, said = seat.run()
    assert code == 1 and "machine: cards: no" in said and "ended early, with exit code 1" in said
    assert seat.parts() == ["test", "train0", "val"]


@pytest.mark.parametrize("number", [signal.SIGINT, signal.SIGTERM])
@pytest.mark.parametrize("closed", [False, True], ids=["", "with nobody reading"])
def test_a_signal_stops_the_machine(seat, number, closed):
    seat.plan(seconds=.5)
    p = seat.start()
    while "val is here" not in p.stdout.readline():
        assert p.poll() is None
    if closed:
        p.stdout.close()
    p.send_signal(number)
    assert p.wait(timeout=20) not in (0, None)
    assert seat.calls("stop") and not seat.rented()
    assert closed or f"stopped by {number.name}" in p.stdout.read()


def test_a_signal_while_asking_waits_for_the_machine(seat):
    seat.plan(new_seconds=1)
    p = seat.start()
    while not seat.rented():
        time.sleep(.01)
    p.send_signal(signal.SIGINT)
    assert "stopped by SIGINT" in p.communicate(timeout=20)[0] and p.returncode == 1
    assert len(seat.calls("new")) == 1 and len(seat.calls("stop")) == 1 and seat.calls("exec") == []


def test_a_second_signal_does_not_interrupt_the_stop(seat):
    seat.plan(seconds=.5, stop_1="fail", stop_2="fail")
    p = seat.start("--every", "0.5")
    while "val is here" not in p.stdout.readline():
        assert p.poll() is None
    p.send_signal(signal.SIGINT)
    while not seat.calls("stop"):
        time.sleep(.01)
    p.send_signal(signal.SIGINT)
    p.communicate(timeout=20)
    assert p.returncode == 1 and not seat.rented()


def test_the_time_limit(seat):
    seat.plan(seconds=5)
    code, said = seat.run("--hours", "0.0005")
    assert code == 1 and "the time limit is up" in said and seat.calls("stop")


def test_it_shouts_when_the_machine_will_not_stop(seat):
    """Even though every part came home."""
    seat.plan(**{f"stop_{i}": "fail" for i in range(1, 99)})
    code, said = seat.run()
    assert code == 1 and seat.whole()
    assert "MAY STILL BE RUNNING" in said and "stop -s m-s-fake" in said
    (seat.home / "session").unlink()


def test_it_shouts_when_it_cannot_tell(seat):
    """The list fails from the third time on: after the machine is stopped, nothing says so."""
    seat.plan(**{f"sessions_{i}": "fail" for i in range(3, 99)})
    code, said = seat.run()
    assert code == 1 and "MAY STILL BE RUNNING" in said


@pytest.mark.parametrize("more, why", [
    (["--worlds", "41"], "worlds was 40 and is now 41"),
    (["--deals", "40"], "deals was 30 and is now 40"),
    (["--seed", "1"], "seed was 1001 and is now 1"),
    (["--commit", "HEAD~1"], "commit was"),
])
def test_other_settings_are_refused(seat, more, why):
    seat.plan(download_3="die")
    seat.run()
    before = (seat.out / "settings.json").read_text()
    seat.plan()
    code, said = seat.run(*more)
    assert code == 1 and why in said and seat.calls() == []
    assert (seat.out / "settings.json").read_text() == before


def test_another_net_is_refused_and_so_are_parts_from_elsewhere(seat):
    seat.run()
    seat.plan()
    seat.net.write_text("another net")
    code, said = seat.run()
    assert code == 1 and "net_sha256 was" in said and seat.calls() == []
    (seat.out / "settings.json").unlink()
    code, said = seat.run()
    assert code == 1 and "not recorded" in said and seat.calls() == []


@pytest.mark.parametrize("more, first, why", [
    (["--deals", "25"], 320000, "don't divide into parts of 10"),
    ([], 799971, "the training deals, 799971 to 800000, run into the val deals"),
    ([], 800003, "the val deals, 800000 to 800003, run into the training deals"),
    ([], 899971, "run into the test deals"),
    ([], 900003, "the test deals, 900000 to 900003, run into the training deals"),
    (["--held-out", "100001"], 320000, "the val deals, 800000 to 900000, run into the test deals"),
    (["--test-worlds", "0"], 320000, "worlds must be"),
    (["--commit", "nonsense"], 320000, "isn't a commit"),
    (["--colab", "/no/such/colab"], 320000, "there's no /no/such/colab command"),
])
def test_bad_arguments_rent_nothing(seat, more, first, why):
    code, said = seat.run(*more, first=first)
    assert code != 0 and why in said and seat.calls() == [] and not seat.out.exists()


@pytest.mark.parametrize("first", [799970, 800004, 899970, 900004])
def test_deals_right_beside_val_and_test_are_fine(seat, first):
    assert seat.run(first=first)[0] == 0


def test_a_missing_net_and_a_commit_that_is_not_on_github(seat, tmp_path):
    subprocess.run(["git", "init", "-q", "--bare", tmp_path / "empty"], check=True)
    seat.on_github(tmp_path / "empty")
    code, said = seat.run()
    assert code == 1 and "Push it first" in said and seat.calls() == []
    seat.net.unlink()
    code, said = seat.run()
    assert code == 2 and "there's no net" in said and seat.calls() == []
