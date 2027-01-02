"""Rent a machine on Google Colab, do a list of things on it, and stop it however the run ends.

label_on_colab.py and train_on_colab.py are the commands. Each has a Job, which says what machines it rents, and a list of what
it wants, which on_machines works through. Everything that rents, watches or stops a machine is here.
"""
import collections
import contextlib
import json
import pathlib
import re
import secrets
import signal
import subprocess
import sys
import tempfile
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
REPO = "https://github.com/rheged-project/blood-cards"
SILENCE = 600                   # give up when the machine hasn't answered for this many seconds
SIGNALS = [signal.SIGINT, signal.SIGTERM, signal.SIGHUP, signal.SIGQUIT, signal.SIGALRM]
REFUSALS = "Allocation refused|Backend rejected"      # `new` got an answer, and it was no
LATE = 300                      # seconds after any other failed `new` in which its machine may still come
ALARM = "MACHINE-MAY-BE-RUNNING.txt"
PREFIXES = ("labels-", "nets-")     # how the names of the commands' machines start
QUIET, TRYING = 180, 3600       # seconds of trying to stop a machine: before the alarm, and in all
LIMITS = {"new": 1200, "upload": 900, "download": 900}      # seconds for one colab command; 120 for the others

# A machine to ask for: its options for `new`, and its name after "Hardware:" in `sessions`.
Kind = collections.namedtuple("Kind", "options hardware")
# What a command rents: how its machines' names start, what to call one, the kinds to ask for in turn, and what it makes.
Job = collections.namedtuple("Job", "prefix what kinds makes")

# Running it twice starts the work once, so it can be sent again when the answer was lost.
START = """
import os, subprocess
if not os.path.exists("/content/work.sh"):
    with open("/content/work.sh", "w") as f:
        f.write({work!r})
    subprocess.Popen(["bash", "/content/work.sh"], stdin=subprocess.DEVNULL, stdout=open("/content/work.log", "w"),
                     stderr=subprocess.STDOUT, start_new_session=True)
"""


def say(text):
    print(time.strftime("%H:%M:%S"), text, flush=True)


def add_arguments(p, what, hours):
    p.add_argument("--colab", default="colab", help="the colab command (default: colab)")
    p.add_argument("--wait", type=float, default=120, help="minutes to keep asking for each machine (default: 120)")
    p.add_argument("--only-us", action="store_true", help="nobody else opens machines on this account, and no other run of this "
                   f"is going: stop any {what} with no name that comes during the run, and carry on. Nobody else includes the other "
                   "seat: colab keeps the names in a local file, so a machine rented there has no name here and would be stopped")
    p.add_argument("--hours", type=float, default=hours, help=f"stop everything after this long (default: {hours})")
    p.add_argument("--every", type=float, default=30, help="seconds between looks at the machine (default: 30)")


def full_commit(name):
    p = subprocess.run(["git", "-C", ROOT, "rev-parse", "--verify", name + "^{commit}"], capture_output=True, text=True)
    if p.returncode:
        sys.exit(f"{name} isn't a commit in {ROOT}")
    return p.stdout.strip()


def warn_of_alarm(out):
    if (out / ALARM).exists():
        say(f"WARNING: an earlier run left {out / ALARM}:\n{(out / ALARM).read_text()}")


def check_folder(out, settings, files, makes):
    """Refuse a folder whose files came from other settings."""
    if any(out.glob(files)):
        kept = out / "settings.json"
        before = json.loads(kept.read_text()) if kept.exists() else {}
        changed = [f"{k} was {before.get(k, 'not recorded')} and is now {settings.get(k, 'not used')}"
                   for k in {**settings, **before} if before.get(k) != settings.get(k)]
        if len(changed) > 5:
            changed[5:] = [f"and {len(changed) - 5} more"]
        if changed:
            sys.exit(f"{out} has {makes}s made with other settings: {'; '.join(changed)}. Use another folder, or the same settings.")


def check_on_github(commit):
    """The machine gets the code from GitHub, so a commit that's only here can't be built."""
    with tempfile.TemporaryDirectory() as empty:
        subprocess.run(["git", "init", "-q", "--bare", empty], check=True)
        p = subprocess.run(["git", "-C", empty, "fetch", "-q", "--depth", "1", "--filter=tree:0", REPO, commit],
                           capture_output=True, text=True)
    if p.returncode:
        sys.exit(f"Can't get commit {commit} from {REPO}. Push it first, or name another with --commit. Git says: {p.stderr.strip()}")


class Lost(Exception):
    """The machine is gone, or has stopped answering."""


@contextlib.contextmanager
def interruptible():
    """Let a signal end the run here. Everywhere else it waits: a request for a machine that's cut short can leave one that
    we have no name for, and a stop that's cut short leaves one running."""
    try:
        signal.pthread_sigmask(signal.SIG_UNBLOCK, SIGNALS)
        yield
    finally:
        signal.pthread_sigmask(signal.SIG_BLOCK, SIGNALS)


class Machine:
    """One rented machine, by a name no other session has."""

    def __init__(self, colab, every, out, job, asked, before=(), only_us=False):
        self.colab, self.every, self.out, self.job = colab, every, out, job
        self.asked = asked      # the hardware this run has asked for, on any machine
        self.before = before    # the account's machines before the run first asked for one
        self.name = job.prefix + secrets.token_hex(3)
        self.endpoint = None    # the name Colab itself gives it, once a list has shown it
        self.only_us = only_us  # is every unexplained machine ours?
        self.strays = {}        # those machines, as {endpoint: how often we've tried to stop it}
        self.unanswered_until = 0   # when a request that got no clear answer can't bring a machine any more

    def run(self, command, *args):
        """One colab command, as (did it work, what it said). A ctrl-C in the terminal doesn't reach it."""
        limit = LIMITS.get(command, 120)
        try:
            p = subprocess.run([self.colab, command, *args], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True, errors="replace", timeout=limit, start_new_session=True)
        except subprocess.TimeoutExpired:
            return False, f"no answer in {limit} seconds"
        return p.returncode == 0, p.stdout.strip()

    def listed(self):
        """Every machine the account has, as {endpoint: (name, hardware)}, or None if the tool can't say."""
        ok, said = self.run("sessions")
        found = re.findall(r"^\[(.+?)\] (\S+) \| Hardware: (\S+)", said, re.M)
        self.endpoint = next((endpoint for name, endpoint, _ in found if ok and name == self.name), self.endpoint)
        if not ok:
            return None
        machines = {endpoint: (name, hardware) for name, endpoint, hardware in found}
        if self.only_us:
            strays = {e: self.strays.get(e, 0) for e in self.unexplained(machines)}
            for e in [e for e in strays if e not in self.strays]:
                self.note(f"{e}, a {self.job.what} with no name, came during the run, so it's ours and will be stopped")
            for e in [e for e in self.strays if e not in strays]:
                self.note(f"{e} is gone from the account's list")
            self.strays = strays
        return machines

    def note(self, text):
        """For where a closed output mustn't keep us from stopping a machine."""
        with contextlib.suppress(OSError):
            say(text)

    def ours(self, machines):
        return [e for e, (name, _) in machines.items() if e == self.endpoint or name == self.name or e in self.strays]

    def unexplained(self, machines):
        """The machines of the kinds we've asked for that came during the run and have no name here. Each may be ours, from a
        request whose answer was lost, or may have been opened by hand."""
        return [e for e, (name, hardware) in machines.items()
                if e not in self.before and e != self.endpoint and name == "?" and hardware in self.asked]

    def stop_strays(self):
        """Try once to stop each stray. The next list shows whether it's gone."""
        for endpoint in self.strays:
            if self.strays[endpoint] == 5:
                sys.exit(f"FAILED: a {self.job.what} with no name is still there after 5 tries to stop it, and we won't rent a second")
            self.strays[endpoint] += 1
            self.run("stop", "-s", endpoint)

    def rent(self, minutes):
        until, times, why, last = time.monotonic() + minutes * 60, 0, "", {}
        say(f"asking for a {self.job.what} (ctrl-C waits for the answer)")
        while True:
            kind = self.job.kinds[times % len(self.job.kinds)]
            self.asked.add(kind.hardware)
            machines = self.listed()
            if machines is None:
                say("can't list the account's machines, so not asking for one yet")
            elif self.strays:
                self.stop_strays()
            elif self.unexplained(machines):
                sys.exit(f"FAILED: a {self.job.what} with no name has appeared, and we won't rent a second")
            else:
                ok, said = self.run("new", "-s", self.name, *kind.options)
                if not ok and not re.search(REFUSALS, said):
                    self.unanswered_until = time.monotonic() + LATE
                self.listed()
                if ok:
                    return say(f"got one: {self.name}, {self.endpoint or 'but the list of machines failed'}")
                times, previous = times + 1, last.get(kind)
                why = "".join(said.splitlines()[-1:]).split(". ")[0][:100]
                if len(self.job.kinds) > 1:
                    why = f"{' '.join(kind.options)}: {why}"
                last[kind] = why
                if why != previous or times % 10 == 0:
                    say(f"refused {times} time{'s' * (times > 1)}, last: {why}")
            if time.monotonic() > until:
                sys.exit(f"FAILED: no {self.job.what} in {minutes:g} minutes, refused {times} times, last: {why}. "
                         f"The same command carries on from the {self.job.makes}s that are here.")
            with interruptible():
                time.sleep(self.every)

    def insist(self, command, *args):
        """Run a command on the machine until it works, or the machine is lost."""
        since = time.monotonic()
        while True:
            ok, said = self.run(command, "-s", self.name, *args)
            if ok:
                return said
            say(f"{command} didn't work, trying again: {''.join(said.splitlines()[-1:])}")
            machines = self.listed()
            if machines is not None and self.name not in [name for name, _ in machines.values()]:
                if self.endpoint in machines:
                    raise Lost("it's still in the account's list, but the colab command has forgotten it")
                raise Lost("it's gone from the account's list, so Colab may have taken it back")
            if time.monotonic() - since > SILENCE:
                raise Lost("it stopped answering")
            time.sleep(self.every)

    def execute(self, code):
        with tempfile.NamedTemporaryFile("w", suffix=".py") as f:
            f.write(code)
            f.flush()
            return self.insist("exec", "-f", f.name, "--timeout", "60")

    def stop_ours(self):
        """Stop the machine and any strays. Gives the endpoints that may still be ours, and the last list. The endpoint is for
        when the tool has forgotten our name."""
        began, names, alarmed = time.monotonic(), [self.name, *self.strays], False
        while True:
            for name in names:
                self.run("stop", "-s", name)
            machines, spent = self.listed(), time.monotonic() - began
            names = [self.endpoint or self.name, *self.strays] if machines is None else self.ours(machines)
            if not names or spent > TRYING:
                return names + [e for e in self.unexplained(machines or {}) if e not in names], machines
            if spent > QUIET and not alarmed:
                self.alarm(names, f"Still trying to stop it, for up to {TRYING / 60:.0f} minutes in all.")
                alarmed = True
            time.sleep(self.every)

    def give_back(self):
        """Stop what's ours, and look whether anything that may be ours is still listed, or still comes. Nothing is said before
        the stop: ctrl-C also ends a `tee` that reads this, and then printing is an error."""
        left, machines = self.stop_ours()
        seconds = self.unanswered_until - time.monotonic()
        if not left and seconds > 0:
            self.note(f"a request got no clear answer, so a machine may still come: looking for {seconds:.0f} more seconds "
                      "(ctrl-C waits for that)")
        while not left and time.monotonic() < self.unanswered_until:
            time.sleep(self.every)
            left, machines = self.stop_ours()
        if left:
            self.alarm(left)
            return False
        # An earlier alarm stays while a machine it may be about is listed: one with no name of a kind we rent, one with a name
        # like ours, or one it names, which may be of a kind that only the earlier run asked for.
        alarm, kinds = self.out / ALARM, [kind.hardware for kind in self.job.kinds]
        text = alarm.read_text() if alarm.exists() else ""
        if not any(name.startswith(PREFIXES) or name == "?" and hardware in kinds or endpoint in text
                   for endpoint, (name, hardware) in machines.items()):
            alarm.unlink(missing_ok=True)
        say("stopped: the account's list has no machine of ours from this run")
        return True

    def alarm(self, names, more=""):
        self.shout(f"A MACHINE MAY STILL BE RUNNING, AND COSTING MONEY\nLook with: {self.colab} sessions\n"
                   "Unless somebody else opened it, stop it with:\n"
                   + "".join(f"  {self.colab} stop -s {name}\n" for name in names) + "Or stop it at https://colab.research.google.com\n" + more)

    def shout(self, text):
        """To a file first, because a ctrl-C can take the output and stderr away. Neither may end the tries to stop it."""
        text = f"{time.strftime('%d %B, %H:%M:%S')}\n{text}"
        with contextlib.suppress(OSError), open(self.out / ALARM, "a") as f:
            f.write(text.rstrip() + "\n\n")
        with contextlib.suppress(OSError):
            print("\n" + "".join(f"!!! {line}\n" for line in text.splitlines()), file=sys.stderr, flush=True)


def collect(machine, todo, look, fetch, uploads=()):
    """Watch the work, and fetch each thing on `todo` once it's finished. What's here comes off `todo`.

    `look` is code for the machine that prints STATUS and {"done": {name: sums}, "log": text, "exit": code}. `fetch(thing, sums)`
    gives a few words about what came, or nothing if it has to be fetched again. `uploads` sends a file at each step, between
    looks."""
    uploads = iter(uploads)
    tries, shown, fetched = collections.Counter(), 0, False
    while True:
        if machine.strays or machine.only_us and (fetched or time.monotonic() < machine.unanswered_until):
            if machine.listed() is not None:    # or failed lists would use up the five tries, and end the run
                machine.stop_strays()
        fetched = False
        status = json.loads(re.search("^STATUS (.*)", machine.execute(look), re.M)[1])
        log = status["log"].splitlines()
        for line in log[shown:]:
            say("  machine: " + line)
        shown = len(log)
        ready = [thing for thing in todo if thing.name in status["done"]]
        for thing in ready:
            came = fetch(thing, status["done"][thing.name])
            if came:
                todo.remove(thing)
                fetched = True
                say(f"{thing.name} is here: {came}, {len(todo)} {machine.job.makes}s to go")
                continue
            tries[thing.name] += 1
            if tries[thing.name] == 5:
                sys.exit(f"FAILED: {thing.name} didn't come down whole in 5 tries")
        if status["exit"] and not ready:
            sys.exit(f"FAILED: the work on the machine ended early, with exit code {status['exit']}. Its last lines are above.")
        if not todo:
            return
        until = time.monotonic() + machine.every
        for _ in uploads:
            if time.monotonic() > until:
                break
        else:
            time.sleep(max(0, until - time.monotonic()))


def on_machines(a, job, todo, work):
    """Call work(machine) until nothing is left on `todo`, on as many machines as it takes. Gives how many of them were lost."""
    asked = set()
    before = Machine(a.colab, a.every, a.out, job, asked).listed()
    if before is None:
        sys.exit("FAILED: the colab command can't list the account's machines. Is it signed in?")
    for endpoint, (name, _) in before.items():
        if name.startswith(PREFIXES):
            say(f"WARNING: {name}, {endpoint}, is from an earlier run, or from one that's still going. "
                f"If nothing is using it, stop it with: {a.colab} stop -s {name}")
    lost = in_vain = 0
    while True:
        with interruptible():
            pass    # a signal may have come while the last machine was stopped
        machine, had = Machine(a.colab, a.every, a.out, job, asked, before, a.only_us), len(todo)
        try:
            machine.rent(a.wait)
            with interruptible():
                work(machine)
        except Lost as e:
            say(f"LOST A MACHINE: {e}. {had - len(todo)} {job.makes}s came from it.")
            lost += 1
        finally:
            stopped = machine.give_back()
        if not stopped:
            sys.exit(1)
        if not todo:
            return lost
        in_vain = in_vain + 1 if len(todo) == had else 0
        if in_vain == 2:
            sys.exit(f"FAILED: two machines in a row were lost before a {job.makes} was finished, so the fault may be ours. "
                     f"The same command carries on from the {job.makes}s that are here.")
        say(f"carrying on with another machine: {len(todo)} {job.makes}s to go")


def interrupted(number, _):
    for s in SIGNALS:
        signal.signal(s, signal.SIG_IGN)
    sys.exit("FAILED: the time limit is up" if number == signal.SIGALRM else f"stopped by {signal.Signals(number).name}")


def catch_signals(hours):
    for s in SIGNALS:
        if s != signal.SIGHUP or signal.getsignal(s) != signal.SIG_IGN:     # nohup ignores it, and so do we
            signal.signal(s, interrupted)
    signal.setitimer(signal.ITIMER_REAL, hours * 3600)
