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
        self.started = []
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
        for kept in ("calls", "ran", "stopped"):
            (self.home / kept).write_text("")

    def start(self, *more, first=320000, **how):
        return self.command("label_on_colab", self.net, self.out, first, *SMALL, *more, **how)

    def command(self, name, *args, setup="pass", stderr=subprocess.STDOUT):
        code = f"import sys; sys.path.insert(0, {str(TOOLS)!r}); import colab_machine as t, {name}; " \
               f"t.QUIET, t.TRYING, t.LATE = .3, 2.5, .3; {setup}; {name}.main()"
        args = ["--colab", str(TOOLS / "fake_colab"), *map(str, args)]
        p = subprocess.Popen([sys.executable, "-c", code, *args], env=self.env, stdout=subprocess.PIPE, stderr=stderr, text=True)
        self.started.append(p)
        return p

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
        """Or a stray: the tests call those m-s-stray, and nothing else."""
        names = [c[2] for c in self.calls("new")]
        for command in self.calls("stop"):
            assert command in [["stop", "-s", name] for name in [*names, "m-s-fake", "m-s-stray", "m-s-stray2"]]

    def ran(self, *words):
        """How many commands with these words the machines ran."""
        return sum(set(words) <= set(line.split()) for line in (self.home / "ran").read_text().splitlines())

    def rented(self):
        return (self.home / "session").exists()

    def parts(self):
        facts, inputs = ({f.name.split(".")[0] for f in self.out.glob(f"*.{kind}.safetensors")} for kind in ("facts", "input"))
        return sorted(facts & inputs)

    def stops(self, endpoint):
        return self.calls("stop").count(["stop", "-s", endpoint])

    def alarm(self):
        file = self.out / "MACHINE-MAY-BE-RUNNING.txt"
        return file.read_text() if file.exists() else ""

    def whole(self, playout="net"):
        """Is every part here, and each file what the labeller wrote for it?"""
        commit = subprocess.run(["git", "-C", TOOLS, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        rows = [("val", 800000, 4, 40), ("test", 900000, 4, 200), *((f"train{i}", 320000 + 10 * i, 10, 40) for i in range(3))]
        files = {f"{name}.{kind}.safetensors": {"kind": kind, "playout": playout, "net": "a net", "commit": commit,
                                                "worlds": worlds, "seed": 1001, "first-deal": first, "trials": deals}
                 for name, first, deals, worlds in rows for kind in ("facts", "input")}
        return {f.name: json.loads(f.read_text()) for f in self.out.iterdir() if f.suffix not in (".json", ".txt")} == files


def too_long(*_):
    raise TimeoutError("this test has run for a minute")


def watched(seat):
    """What every test ends with: the machine was stopped, and nothing else was."""
    signal.signal(signal.SIGALRM, too_long)
    signal.alarm(60)
    yield seat
    signal.alarm(0)
    for p in seat.started:
        p.kill()
    seat.only_our_machine_was_stopped()
    assert not seat.rented()


@pytest.fixture
def seat(tmp_path):
    yield from watched(Seat(tmp_path))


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


def test_hands_played_to_the_end(seat):
    code, said = seat.run("--to-the-end")
    assert code == 0 and seat.whole("net-to-end"), said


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
    assert len(seat.calls("new")) == 3


def test_a_long_wait_does_not_fill_the_log(seat):
    """A line for the first refusal, for each new reason, and for every tenth."""
    seat.plan(**{f"new_{i}": "503" for i in range(1, 12)}, new_12="504")
    code, said = seat.run()
    lines = [line.split(" ", 1)[1] for line in said.splitlines() if "refused" in line]
    why = "last: [colab] Backend returned HTTP 50{} while allocating V5E1"
    assert code == 0 and lines == [f"refused 1 time, {why.format(3)}", f"refused 10 times, {why.format(3)}",
                                   f"refused 12 times, {why.format(4)}"]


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


def nameless(seat, code, said):
    """Did the run end by naming the machine that may be ours, without a word of it being stopped?"""
    (seat.home / "session").unlink()
    return code == 1 and "MAY STILL BE RUNNING" in said and "stop -s m-s-fake" in said and "stopped:" not in said \
        and len(seat.calls("new")) == 1


@pytest.mark.parametrize("more", [{}, {"sessions_3": "fail"}], ids=["", "and the list fails once"])
def test_a_lost_answer_and_ctrl_c(seat, more):
    seat.plan(new_1="lose", new_seconds=1, **more)
    p = seat.start()
    while not seat.rented():
        time.sleep(.01)
    p.send_signal(signal.SIGINT)
    said = p.communicate(timeout=20)[0]
    assert nameless(seat, p.returncode, said) and "stopped by SIGINT" in said


def test_the_alarm_is_heard_when_nobody_reads_the_output(seat):
    """Ctrl-C ends `tee` as well."""
    seat.plan(new_1="lose", new_seconds=1)
    p = seat.start(stderr=subprocess.PIPE)
    while not seat.rented():
        time.sleep(.01)
    p.stdout.close()
    p.send_signal(signal.SIGINT)
    said = p.stderr.read()
    assert p.wait(timeout=20) and "stop -s m-s-fake" in said
    (seat.home / "session").unlink()


def test_the_alarm_is_kept_when_stderr_is_gone_too(seat):
    seat.plan(**{f"stop_{i}": "fail" for i in range(1, 99)}, seconds=.5)
    p = seat.start()
    while "val is here" not in p.stdout.readline():
        assert p.poll() is None
    p.stdout.close()
    p.send_signal(signal.SIGINT)
    assert p.wait(timeout=20)
    assert seat.alarm().count("stop -s m-s-fake") == 2 and len(seat.calls("stop")) > 5
    (seat.home / "session").unlink()


def test_the_alarm_file_stays_until_nothing_may_be_ours(seat):
    left = "[?] m-s-who | Hardware: V5E1"
    seat.plan(others={left: 3})
    assert seat.run()[0] == 1 and "stop -s m-s-who" in seat.alarm()
    for line, stays in ((left, True), ("[labels-old] m-s-who | Hardware: V5E1", True), ("[?] m-s-jim | Hardware: T4", False)):
        (seat.out / "val.facts.safetensors").unlink()
        seat.plan(others={line: 1})
        code, said = seat.run()
        assert code == 0 and "WARNING: an earlier run left" in said and "stop -s m-s-who" in said
        assert bool(seat.alarm()) == stays
    assert "WARNING" not in seat.run()[1]


def test_a_machine_from_an_earlier_run_is_named(seat):
    seat.plan(others={"[labels-old] m-s-old | Hardware: V5E1": 1, "[mine] m-s-mine | Hardware: V5E1": 1})
    code, said = seat.run()
    assert code == 0 and seat.whole() and said.count("WARNING") == 1 and "stop -s labels-old" in said


def test_a_machine_that_trains_nets_is_known_too(seat):
    """It's named at the start, and the alarm of an earlier run stays, for it may be about that machine."""
    seat.plan(others={"[?] m-s-who | Hardware: V5E1": 3})
    assert seat.run()[0] == 1 and seat.alarm()
    (seat.out / "val.facts.safetensors").unlink()
    seat.plan(others={"[nets-old] m-s-nets | Hardware: T4": 1})
    code, said = seat.run()
    assert code == 0 and seat.whole() and "stop -s nets-old" in said and seat.alarm() and seat.stops("nets-old") == 0


def test_one_unreadable_list_does_not_cost_a_machine(seat):
    seat.plan(exec_3="fail", sessions_4="fail")
    code, said = seat.run()
    assert code == 0 and seat.whole() and len(seat.calls("new")) == 1 and "LOST" not in said


@pytest.mark.parametrize("what", ["stop", "sessions"])
def test_it_keeps_trying_to_stop_the_machine(seat, what):
    """The alarm sounds on the way, and is taken back when the stop has worked."""
    seat.plan(**{f"{what}_{i}": "fail" for i in range(4 if what == "sessions" else 1, 18)})
    code, said = seat.run(setup="t.TRYING = 30")
    assert code == 0 and seat.whole() and not seat.rented()
    assert said.count("MAY STILL BE RUNNING") == 1 and "Still trying" in said and seat.alarm() == ""


def test_a_lost_answer_and_the_time_limit(seat):
    seat.plan(new_1="lose", new_seconds=2)
    code, said = seat.run("--hours", "0.0003")
    assert nameless(seat, code, said) and "the time limit is up" in said


def test_a_lost_answer_to_the_last_request(seat):
    seat.plan(new_1="lose", sessions_3="fail")
    code, said = seat.run("--wait", "0")
    assert nameless(seat, code, said) and "no v5e-1 in 0 minutes" in said


def test_a_machine_we_never_saw_listed_is_forgotten(seat):
    seat.plan(sessions_3="fail", exec_2="forget")
    code, said = seat.run()
    assert nameless(seat, code, said) and "None" not in said


def test_the_endpoint_is_learned_from_a_later_list(seat):
    seat.plan(sessions_3="fail", exec_2="fail", exec_4="forget")
    code, said = seat.run()
    assert code == 0 and seat.whole() and ["stop", "-s", "m-s-fake"] in seat.calls("stop")


@pytest.mark.parametrize("answer", ["no answer", "502", "503", "504"])
def test_no_clear_answer_and_no_machine_yet(seat, answer):
    """Colab may still grant one, so the run looks for a while before it says that all is well."""
    seat.plan(new_1=answer)
    began = time.monotonic()
    code, said = seat.run("--wait", "0", setup="t.LATE = 3")
    assert code == 1 and "no v5e-1 in 0 minutes" in said and time.monotonic() - began > 3
    assert said.index("a machine may still come") < said.index("stopped:") and "!!!" not in said and seat.alarm() == ""
    assert len(seat.calls("new")) == 1 and seat.calls()[-1] == ["sessions"] and len(seat.calls("sessions")) > 5


def test_a_plain_refusal_needs_no_second_look(seat):
    seat.plan(new_1="refuse")
    code, said = seat.run("--wait", "0", setup="t.LATE = 99")
    assert code == 1 and "may still come" not in said and "!!!" not in said and "stopped:" in said


def test_a_refusal_does_not_answer_an_earlier_request(seat):
    seat.plan(new_1="503", **{f"new_{i}": "refuse" for i in range(2, 99)})
    code, said = seat.run("--wait", "0.01", setup="t.LATE = 4")
    assert code == 1 and len(seat.calls("new")) > 1 and "may still come" in said and "stopped:" in said


def test_a_long_spell_of_503_ends_cleanly(seat):
    seat.plan(**{f"new_{i}": "503" for i in range(1, 99)})
    code, said = seat.run("--only-us", "--wait", "0.02")
    assert code == 1 and "no v5e-1 in 0.02 minutes" in said and len(seat.calls("new")) > 1
    assert "stopped:" in said and "!!!" not in said and seat.alarm() == ""


STRAY, SECOND = "[?] m-s-stray | Hardware: V5E1", "[?] m-s-stray2 | Hardware: V5E1"


def test_a_stray_is_stopped_and_the_run_finishes(seat):
    """Colab answers 503 and grants a machine all the same. No other is asked for until that one is gone."""
    seat.plan(new_1="503", others={STRAY: 3})
    code, said = seat.run("--only-us")
    assert code == 0 and seat.whole() and "!!!" not in said and seat.alarm() == ""
    assert said.index("m-s-stray, a v5e-1 with no name") < said.index("m-s-stray is gone") < said.index("got one")
    assert [c[0] for c in seat.calls()[:7]] == ["sessions", "sessions", "new", "sessions", "sessions", "stop", "sessions"]
    assert seat.stops("m-s-stray") == 1 and len(seat.calls("new")) == 2


def test_a_lost_answer_is_a_stray_too(seat):
    """Here the fake has the machine itself, and can't give a second one before the first is stopped."""
    seat.plan(new_1="lose", new_2="lose")
    code, said = seat.run("--only-us")
    assert code == 0 and seat.whole() and seat.stops("m-s-fake") == 2 and len(seat.calls("new")) == 3


@pytest.mark.parametrize("second", [3, 6], ids=["at once", "one after the other"])
def test_two_strays(seat, second):
    seat.plan(new_1="503", new_2="503", others={STRAY: 3, SECOND: second})
    code, said = seat.run("--only-us")
    assert code == 0 and seat.whole() and said.count("is gone from the account's list") == 2
    assert seat.stops("m-s-stray") == seat.stops("m-s-stray2") == 1 and len(seat.calls("new")) == 3


def test_strays_do_not_make_the_wait_longer(seat):
    """Every request brings one. The last is stopped twice when the wait runs out before a list has shown that it's gone."""
    seat.plan(**{f"new_{i}": "lose" for i in range(1, 99)})
    code, said = seat.run("--only-us", "--wait", "0.03")
    assert code == 1 and "no v5e-1 in 0.03 minutes" in said and "stopped:" in said and "!!!" not in said
    assert 1 < len(seat.calls("new")) < 20 and seat.stops("m-s-fake") - len(seat.calls("new")) in (0, 1)


@pytest.mark.parametrize("more, code, stops", [(["--only-us"], 1, 1), ([], 1, 0)], ids=["ours", "as far as we know"])
def test_a_stray_after_the_wait_has_run_out(seat, more, code, stops):
    """The first list after the last request, and the first one after the stop, don't have it yet."""
    seat.plan(new_1="503", others={STRAY: 6})
    got, said = seat.run("--wait", "0", *more, setup="t.LATE = 4")
    assert got == code and "no v5e-1 in 0 minutes" in said and seat.stops("m-s-stray") == stops
    assert ("m-s-stray is gone" in said and "stopped:" in said) == bool(stops)
    assert ("MAY STILL BE RUNNING" in said and "stop -s m-s-stray\n" in seat.alarm()) != bool(stops)


@pytest.mark.parametrize("how", ["fail", "ignore"])
def test_a_stray_that_will_not_stop(seat, how):
    """The stop is an error, or it says that it worked and the list has the machine still."""
    seat.plan(new_1="503", others={STRAY: 3}, **{f"stop_{i}": how for i in range(1, 99)})
    code, said = seat.run("--only-us")
    assert code == 1 and len(seat.calls("new")) == 1 and "we won't rent a second" in said and "stopped:" not in said
    assert "MAY STILL BE RUNNING" in said and "is gone" not in said
    assert seat.alarm().count("stop -s m-s-stray\n") == 2 and "stop -s labels-" not in seat.alarm()


def test_a_stray_that_stops_at_the_third_try(seat):
    seat.plan(new_1="503", others={STRAY: 3}, stop_1="fail", stop_2="ignore")
    code, said = seat.run("--only-us")
    assert code == 0 and seat.whole() and seat.stops("m-s-stray") == 3 and said.count("no name, came") == 1


def test_a_stray_is_not_forgotten_when_the_list_fails(seat):
    seat.plan(new_1="503", others={STRAY: 3}, **{f"sessions_{i}": "fail" for i in range(4, 99)})
    code, said = seat.run("--only-us", "--wait", "0")
    assert code == 1 and seat.stops("m-s-stray") and "stop -s m-s-stray\n" in seat.alarm()


def test_a_stray_beside_a_machine_that_works(seat):
    """It comes after the next request was granted, and is stopped before the labelling is done."""
    seat.plan(new_1="503", others={STRAY: 6}, seconds=.3)
    code, said = seat.run("--only-us", setup="t.LATE = 9")
    assert code == 0 and seat.whole() and len(seat.calls("new")) == 2
    assert said.index("got one") < said.index("m-s-stray is gone") < said.index("train2 is here")


def test_a_stray_long_after_the_request(seat):
    """The wait for it is over before the labelling starts. It's first listed after a part is fetched."""
    seat.plan(new_1="503", others={STRAY: 6}, seconds=.3)
    code, said = seat.run("--only-us", setup="t.LATE = 0")
    assert code == 0 and seat.whole() and seat.stops("m-s-stray") == 1 and len(seat.calls("new")) == 2
    assert said.index("val is here") < said.index("m-s-stray, a v5e-1") < said.index("m-s-stray is gone") < said.index("train2 is here")


def test_a_failed_look_is_tried_again_after_the_next_part(seat):
    seat.plan(others={STRAY: 4}, sessions_4="fail", seconds=.3)
    code, said = seat.run("--only-us")
    assert code == 0 and seat.whole() and seat.stops("m-s-stray") == 1 and len(seat.calls("new")) == 1
    assert said.index("test is here") < said.index("m-s-stray, a v5e-1") < said.index("train2 is here")


def test_failed_looks_at_a_stray_do_not_end_the_run(seat):
    """It was stopped, and for a while no list can say that it's gone."""
    seat.plan(others={STRAY: 4}, **{f"sessions_{i}": "fail" for i in range(5, 13)}, seconds=.6)
    code, said = seat.run("--only-us", setup="t.TRYING = 30")
    assert code == 0 and seat.whole() and len(seat.calls("new")) == 1 and "m-s-stray is gone" in said


def test_a_stray_at_the_end_of_a_good_run(seat):
    """One part is missing, so it's first seen when the machine is given back."""
    assert seat.run()[0] == 0
    (seat.out / "train2.facts.safetensors").unlink()
    seat.plan(others={STRAY: 4})
    code, said = seat.run("--only-us")
    assert code == 0 and seat.whole() and seat.stops("m-s-stray") == 1
    assert said.index("train2 is here") < said.index("m-s-stray is gone") < said.index("stopped:")


def test_a_stray_after_a_machine_was_lost(seat):
    """It's first listed when the second machine is about to be asked for."""
    seat.plan(exec_2="die", others={STRAY: 6})
    code, said = seat.run("--only-us")
    assert code == 0 and seat.whole() and seat.stops("m-s-stray") == 1 and len(seat.calls("new")) == 2
    assert said.index("LOST A MACHINE") < said.index("m-s-stray is gone") < said.index("got one", said.index("LOST A MACHINE"))


def test_the_wait_for_a_late_machine_starts_after_the_request(seat):
    """The request takes as long as the wait, so a wait that began with it would be over."""
    seat.plan(new_1="lose", new_seconds=2)
    code, said = seat.run("--only-us", "--wait", "0", setup="t.LATE = 2")
    assert code == 1 and "a machine may still come" in said and "stopped:" in said


def test_a_stray_and_nobody_reading(seat):
    """A closed output is no reason to leave it running."""
    seat.plan(new_1="lose", new_seconds=1)
    p = seat.start("--only-us")
    while not seat.rented():
        time.sleep(.01)
    p.stdout.close()
    p.send_signal(signal.SIGINT)
    assert p.wait(timeout=20) and seat.stops("m-s-fake") and not seat.rented()


def test_without_the_flag_a_stray_is_left_and_named(seat):
    seat.plan(new_1="503", others={STRAY: 3})
    code, said = seat.run()
    assert code == 1 and "a v5e-1 with no name has appeared, and we won't rent a second" in said and "stopped:" not in said
    assert len(seat.calls("new")) == 1 and seat.stops("m-s-stray") == 0 and "stop -s m-s-stray\n" in seat.alarm()


def test_a_failed_write_of_the_alarm_does_not_end_the_run(seat):
    seat.plan(**{f"stop_{i}": "fail" for i in range(1, 18)})
    code, said = seat.run(setup="t.TRYING, t.ALARM = 30, 'no such folder/alarm.txt'")
    assert code == 0 and seat.whole() and not seat.rented()
    assert said.count("MAY STILL BE RUNNING") == 1 and "stopped:" in said and "Traceback" not in said


def test_no_second_machine_beside_a_nameless_one(seat):
    """It's first listed after a refusal, and then after a machine was lost."""
    seat.plan(new_1="refuse", others={"[?] m-s-late | Hardware: V5E1": 4})
    code, said = seat.run()
    assert code == 1 and "stop -s m-s-late" in said and len(seat.calls("new")) == 1
    seat.plan(exec_2="die", others={"[?] m-s-late | Hardware: V5E1": 4})
    code, said = seat.run()
    assert code == 1 and "stop -s m-s-late" in said and len(seat.calls("new")) == 1


def test_it_does_not_ask_while_it_cannot_list(seat):
    seat.plan(sessions_2="fail", sessions_3="fail")
    code, said = seat.run()
    assert code == 0 and said.count("not asking for one yet") == 2 and len(seat.calls("new")) == 1


def test_a_nameless_machine_that_came_during_a_good_run(seat):
    seat.plan(others={"[?] m-s-who | Hardware: V5E1": 3})
    code, said = seat.run()
    assert code == 1 and seat.whole() and "MAY STILL BE RUNNING" in said
    assert "stop -s m-s-who" in said and "stop -s m-s-fake" not in said


@pytest.mark.parametrize("more", [[], ["--only-us"]], ids=["", "only us"])
@pytest.mark.parametrize("line, since", [
    ("[?] m-s-jim | Hardware: V5E1", 1),
    ("[?] m-s-jim | Hardware: T4", 2),
    ("[other] m-s-jim | Hardware: V5E1", 2),
], ids=["there before", "another kind", "another session of the tool"])
def test_machines_that_are_not_ours_are_left_alone(seat, line, since, more):
    seat.plan(new_1="503", others={line: since})
    code, said = seat.run(*more)
    assert code == 0 and seat.whole() and "m-s-jim" not in said and seat.stops("m-s-jim") == 0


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


def test_machines_are_taken_back_and_it_carries_on(seat):
    """Four machines: the first and the third finish nothing, and the second finishes val."""
    seat.plan(download_1="die", download_4="die", download_5="die", seconds=.3)
    code, said = seat.run()
    assert code == 0 and seat.whole()
    assert said.count("LOST A MACHINE: it's gone from the account's list") == 3
    assert "Machines lost on the way: 3." in said.splitlines()[-1]
    assert "0 parts came from it" in said and "1 parts came from it" in said and "another machine: 4 parts to go" in said
    assert len({c[2] for c in seat.calls("new")}) == 4
    assert seat.ran("cards", "800000") == 2


def test_two_machines_in_a_row_with_nothing_done(seat):
    seat.plan(exec_2="die", exec_4="die")
    code, said = seat.run()
    assert code == 1 and "two machines in a row" in said and len(seat.calls("new")) == 2 and seat.parts() == []


def test_a_silent_machine_that_is_still_listed(seat):
    """It's stopped before another is asked for."""
    seat.plan(exec_2="silence")
    code, said = seat.run(setup="t.SILENCE = .5")
    assert code == 0 and seat.whole() and said.count("LOST A MACHINE: it stopped answering") == 1
    calls = [c for c in seat.calls() if c[0] in ("new", "stop")]
    assert [c[0] for c in calls] == ["new", "stop"] * 2 and calls[0][2] == calls[1][2] != calls[2][2] == calls[3][2]


def test_a_lost_machine_that_will_not_stop_is_not_replaced(seat):
    seat.plan(exec_2="silence", **{f"stop_{i}": "fail" for i in range(1, 99)})
    code, said = seat.run(setup="t.SILENCE = .5")
    assert code == 1 and "MAY STILL BE RUNNING" in said and len(seat.calls("new")) == 1
    (seat.home / "session").unlink()


def test_a_signal_between_two_machines(seat):
    """It waits until the first one is stopped, and no other is asked for."""
    seat.plan(exec_2="silence", stop_1="fail")
    p = seat.start("--every", "0.5", setup="t.SILENCE = .1")
    while not seat.calls("stop"):
        time.sleep(.01)
    p.send_signal(signal.SIGTERM)
    said = p.communicate(timeout=20)[0]
    assert p.returncode == 1 and "stopped by SIGTERM" in said and not seat.rented()
    assert len(seat.calls("new")) == 1 and len(seat.calls("stop")) == 2


def test_the_tool_forgets_our_name(seat):
    """The machine is still rented then, and only its endpoint can stop it."""
    seat.plan(exec_2="forget")
    code, said = seat.run()
    assert code == 0 and seat.whole() and len(seat.calls("new")) == 2
    assert "LOST A MACHINE: it's still in the account's list, but the colab command has forgotten it" in said
    assert seat.calls("stop")[1] == ["stop", "-s", "m-s-fake"]


def test_the_labeller_fails(seat):
    seat.plan(labeller_fails_at="320010")
    code, said = seat.run()
    assert code == 1 and "machine: cards: no" in said and "ended early, with exit code 1" in said
    assert seat.parts() == ["test", "train0", "val"] and len(seat.calls("new")) == 1
    seat.plan()
    code, said = seat.run()
    assert code == 0 and seat.whole() and "2 of 5 parts" in said and seat.ran("cards") == 2


@pytest.mark.parametrize("number", [signal.SIGINT, signal.SIGTERM, signal.SIGQUIT])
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
    assert code == 1 and said.count("MAY STILL BE RUNNING") == 2 and "Traceback" not in said


@pytest.mark.parametrize("more, why", [
    (["--worlds", "41"], "worlds was 40 and is now 41"),
    (["--deals", "40"], "deals was 30 and is now 40"),
    (["--seed", "1"], "seed was 1001 and is now 1"),
    (["--commit", "HEAD~1"], "commit was"),
    (["--to-the-end"], "playout was net and is now net-to-end"),
])
def test_other_settings_are_refused(seat, more, why):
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
