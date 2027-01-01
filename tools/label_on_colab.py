"""Label a generation of Hearts training deals on a rented Colab v5e-1, and bring the files home.

    python3 tools/label_on_colab.py NET OUT FIRST_DEAL [--deals N] [--worlds W] [--part N] ...

It rents the machine, builds the labeller there, labels val, test, train0, train1 and so on, downloads each part into OUT
as it's finished, and stops the machine however the run ends. It needs Google's `colab` command, signed in. The same
command again carries on from the parts already in OUT. Only `kill -9`, or this computer going to sleep or off, can leave
the machine running: then look at `colab sessions`.
"""
import argparse
import collections
import hashlib
import json
import pathlib
import re
import secrets
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import zlib

ROOT = pathlib.Path(__file__).resolve().parent.parent
REPO = "https://github.com/rheged-project/blood-cards"
FACTS, INPUT = ".facts.safetensors", ".input.safetensors"
VAL, TEST = 800000, 900000      # their first deals
SILENCE = 600                   # give up when the machine hasn't answered for this many seconds
SIGNALS = [signal.SIGINT, signal.SIGTERM, signal.SIGHUP, signal.SIGALRM]
LIMITS = {"new": 1200, "upload": 900, "download": 900}      # seconds for one colab command; 120 for the others

Part = collections.namedtuple("Part", "name first deals worlds")

# Runs on the machine, on its own. A part's folder gets its real name once everything is in it.
WORK = """
set -euo pipefail
trap 'echo $? > /content/exit' EXIT
cd /content
echo "{net}  net.safetensors" | sha256sum -c
curl -fsSLO https://github.com/anomalyco/blood/releases/download/v0.0.26/blood-0.0.26-linux-x86_64.tar.gz
echo '48d8559540831112ae35d5699db990eec5176566eee8e3ac29505fd34e62c1e6  blood-0.0.26-linux-x86_64.tar.gz' | sha256sum -c
mkdir -p b bin parts
tar xzf blood-0.0.26-linux-x86_64.tar.gz -C b
(apt-get -qq update && apt-get -qq install -y clang-20 lld-20) > apt.log 2>&1 || {{ tail apt.log; exit 1; }}
ln -sf /usr/bin/clang-20 bin/clang; ln -sf /usr/bin/clang++-20 bin/clang++; ln -sf /usr/bin/ld.lld-20 bin/ld.lld
git clone -q {repo} bc
git -C bc fetch -q origin {commit}
git -C bc checkout -q {commit}
git -C bc log -1 --oneline
export PATH=/content/bin:/content/b:$PATH BLOOD_THREADS=$(nproc)
(cd bc && blood build --release -o /content/cards 2>&1 | tail -15)
echo "labelling with $BLOOD_THREADS threads"
while read -r name first deals worlds; do
  new=parts/$name.new
  mkdir $new
  ./cards --mode data --playout net:net.safetensors --worlds $worlds --seed {seed} --first-deal $first --trials $deals --out $new/$name < /dev/null
  (cd $new && sha256sum *.safetensors > sums && gzip -1 *.safetensors)
  mv $new parts/$name
done <<END
{parts}
END
"""

# Running it twice starts the work once, so it can be sent again when the answer was lost.
START = """
import os, subprocess
if not os.path.exists("/content/work.sh"):
    with open("/content/work.sh", "w") as f:
        f.write({work!r})
    subprocess.Popen(["bash", "/content/work.sh"], stdin=subprocess.DEVNULL, stdout=open("/content/work.log", "w"),
                     stderr=subprocess.STDOUT, start_new_session=True)
"""

LOOK = """
import glob, json, os
def text(path):
    return open(path).read() if os.path.exists(path) else ""
ended = text("/content/exit").strip()     # before the parts, so that none can be finished in between and missed
print("STATUS " + json.dumps({
    "parts": {os.path.basename(p): text(p + "/sums") for p in glob.glob("/content/parts/*") if not p.endswith(".new")},
    "log": text("/content/work.log"), "exit": ended}))
"""


def say(text):
    print(time.strftime("%H:%M:%S"), text, flush=True)


def arguments():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("net", type=pathlib.Path, help="the net that plays and labels the deals")
    p.add_argument("out", type=pathlib.Path, help="the folder for the files")
    p.add_argument("first_deal", type=int, help="the first training deal")
    p.add_argument("--deals", type=int, default=160000, help="training deals (default: 160000)")
    p.add_argument("--worlds", type=int, default=40, help="simulated hands a card, for train and val (default: 40)")
    p.add_argument("--test-worlds", type=int, default=200, help="the same for test (default: 200)")
    p.add_argument("--held-out", type=int, default=2000, help="deals in val, and in test (default: 2000)")
    p.add_argument("--part", type=int, default=10000, help="deals in each train part (default: 10000)")
    p.add_argument("--seed", type=int, default=1001, help="default: 1001")
    p.add_argument("--commit", default="HEAD", help="the blood-cards commit to build (default: this checkout's)")
    p.add_argument("--colab", default="colab", help="the colab command (default: colab)")
    p.add_argument("--wait", type=float, default=30, help="minutes to keep asking for a machine (default: 30)")
    p.add_argument("--hours", type=float, default=6, help="stop everything after this long (default: 6)")
    p.add_argument("--every", type=float, default=30, help="seconds between looks at the machine (default: 30)")
    a = p.parse_args()
    if not a.net.is_file():
        p.error(f"there's no net at {a.net}")
    if not shutil.which(a.colab):
        p.error(f"there's no {a.colab} command")
    if min(a.deals, a.held_out, a.part, a.hours, a.every) <= 0 or min(a.first_deal, a.seed) < 0:
        p.error("a number is too small")
    if not (1 <= a.worlds <= 65535 and 1 <= a.test_worlds <= 65535):
        p.error("worlds must be from 1 to 65535")
    if a.deals % a.part:
        p.error(f"{a.deals} training deals don't divide into parts of {a.part}: change --deals or --part")
    ranges = sorted([(a.first_deal, a.deals, "training"), (VAL, a.held_out, "val"), (TEST, a.held_out, "test")])
    for (first, deals, name), (after, _, other) in zip(ranges, ranges[1:]):
        if first + deals > after:
            p.error(f"the {name} deals, {first} to {first + deals - 1}, run into the {other} deals, from {after}")
    return a


def all_parts(a):
    """Every part, the small ones first."""
    train = [Part(f"train{i}", a.first_deal + i * a.part, a.part, a.worlds) for i in range(a.deals // a.part)]
    return [Part("val", VAL, a.held_out, a.worlds), Part("test", TEST, a.held_out, a.test_worlds), *train]


def check_folder(out, settings):
    """Refuse a folder whose parts came from other settings."""
    if any(out.glob("*" + FACTS)):
        kept = out / "settings.json"
        before = json.loads(kept.read_text()) if kept.exists() else {}
        changed = [f"{k} was {before.get(k, 'not recorded')} and is now {v}" for k, v in settings.items() if before.get(k) != v]
        if changed:
            sys.exit(f"{out} has parts made with other settings: {'; '.join(changed)}. Use another folder, or the same settings.")


def check_on_github(commit):
    """The machine gets the code from GitHub, so a commit that's only here can't be built."""
    with tempfile.TemporaryDirectory() as empty:
        subprocess.run(["git", "init", "-q", "--bare", empty], check=True)
        p = subprocess.run(["git", "-C", empty, "fetch", "-q", "--depth", "1", "--filter=tree:0", REPO, commit],
                           capture_output=True, text=True)
    if p.returncode:
        sys.exit(f"Can't get commit {commit} from {REPO}. Push it first, or name another with --commit. Git says: {p.stderr.strip()}")


class Machine:
    """One rented machine, by a name no other session has."""

    def __init__(self, colab, every):
        self.colab, self.every = colab, every
        self.name = "labels-" + secrets.token_hex(3)
        self.endpoint = None    # the name Colab itself gives it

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
        return {endpoint: (name, hardware) for name, endpoint, hardware in found} if ok else None

    def rent(self, minutes):
        before, until = self.listed(), time.monotonic() + minutes * 60
        if before is None:
            sys.exit("FAILED: the colab command can't list the account's machines. Is it signed in?")
        while True:
            say("asking for a v5e-1 (ctrl-C waits for the answer)")
            # Cut short, a request can leave a machine that we have no name for.
            signal.pthread_sigmask(signal.SIG_BLOCK, SIGNALS)
            try:
                ok, said = self.run("new", "-s", self.name, "--tpu", "v5e1")
                now = self.listed() or {}
                self.endpoint = next((e for e, (name, _) in now.items() if name == self.name), None)
            finally:
                signal.pthread_sigmask(signal.SIG_UNBLOCK, SIGNALS)
            if ok:
                return say(f"got one: {self.name}, {self.endpoint}")
            say(f"refused: {said}")
            for endpoint, (name, hardware) in now.items():
                if endpoint not in before and name == "?" and hardware == "V5E1":
                    sys.exit(f"FAILED: a v5e-1 with no name, {endpoint}, appeared while we asked. It may be ours, and it costs "
                             f"money. If nobody else opened it, run: {self.colab} stop -s {endpoint}")
            if time.monotonic() > until:
                sys.exit(f"FAILED: no v5e-1 in {minutes:g} minutes")
            before = now or before
            time.sleep(self.every)

    def insist(self, command, *args):
        """Run a command on the machine until it works. Ends the run if the machine is gone or stays silent."""
        since = time.monotonic()
        while True:
            ok, said = self.run(command, "-s", self.name, *args)
            if ok:
                return said
            say(f"{command} didn't work, trying again: {''.join(said.splitlines()[-1:])}")
            machines = self.listed()
            if machines is not None and self.name not in [name for name, _ in machines.values()]:
                sys.exit("FAILED: the machine is gone. The same command carries on from the parts that are here.")
            if time.monotonic() - since > SILENCE:
                sys.exit("FAILED: the machine stopped answering. The same command carries on from the parts that are here.")
            time.sleep(self.every)

    def execute(self, code):
        with tempfile.NamedTemporaryFile("w", suffix=".py") as f:
            f.write(code)
            f.flush()
            return self.insist("exec", "-f", f.name, "--timeout", "60")

    def give_back(self):
        """Stop the machine, and look whether it's gone. The endpoint is for when the tool has forgotten our name.
        Nothing is printed before that: ctrl-C also ends a `tee` that reads this, and then printing is an error."""
        for attempt in range(10):
            if attempt:
                time.sleep(self.every)
            self.run("stop", "-s", self.endpoint if attempt and self.endpoint else self.name)
            machines = self.listed()
            names = [name for name, _ in (machines or {}).values()]
            if machines is not None and self.endpoint not in machines and self.name not in names:
                say(f"stopped: {self.name} isn't in the account's list of machines")
                return True
        say(f"\n\n!!! THE MACHINE MAY STILL BE RUNNING, AND COSTING MONEY !!!\n!!! Run: {self.colab} sessions\n"
            f"!!! Then: {self.colab} stop -s {self.endpoint or self.name}\n!!! Or stop it at https://colab.research.google.com\n")
        return False


def fetch(machine, name, sums, out):
    """Download a part's two files. They get their real names once both are whole."""
    files = {file: digest for digest, file in map(str.split, sums.splitlines())}
    if set(files) != {name + FACTS, name + INPUT}:
        sys.exit(f"FAILED: {name} should be two files, and the machine has {sorted(files)}")
    zipped = out / "download.part"
    for file, digest in files.items():
        ok, said = machine.run("download", "-s", machine.name, f"/content/parts/{name}/{file}.gz", str(zipped))
        if not ok:
            say(f"{file} didn't download: {said}")
            return False
        try:
            content = zlib.decompress(zipped.read_bytes(), 31)      # 31 is gzip
        except zlib.error as e:
            say(f"{file} was damaged on the way: {e}")
            return False
        if hashlib.sha256(content).hexdigest() != digest:
            say(f"{file} was damaged on the way: its sha256 is wrong")
            return False
        (out / (file + ".part")).write_bytes(content)
    zipped.unlink()
    for file in (name + FACTS, name + INPUT):
        (out / (file + ".part")).replace(out / file)
    return True


def label(machine, net, work, todo, out):
    """Start the work on the machine, and collect each part as it's finished."""
    machine.insist("upload", str(net), "/content/net.safetensors")
    machine.execute(START.format(work=work))
    todo, tries, shown = list(todo), collections.Counter(), 0
    while todo:
        status = json.loads(re.search("^STATUS (.*)", machine.execute(LOOK), re.M)[1])
        log = status["log"].splitlines()
        for line in log[shown:]:
            say("  machine: " + line)
        shown = len(log)
        ready = [part for part in todo if part.name in status["parts"]]
        for part in ready:
            if fetch(machine, part.name, status["parts"][part.name], out):
                todo.remove(part)
                say(f"{part.name} is here: {part.deals} deals, {len(todo)} parts to go")
                continue
            tries[part.name] += 1
            if tries[part.name] == 5:
                sys.exit(f"FAILED: {part.name} didn't come down whole in 5 tries")
        if status["exit"] and not ready:
            sys.exit(f"FAILED: the work on the machine ended early, with exit code {status['exit']}. Its last lines are above.")
        if todo:
            time.sleep(machine.every)


def interrupted(number, _):
    for s in SIGNALS:
        signal.signal(s, signal.SIG_IGN)
    sys.exit("FAILED: the time limit is up" if number == signal.SIGALRM else f"stopped by {signal.Signals(number).name}")


def main():
    a, began = arguments(), time.monotonic()
    commit = subprocess.run(["git", "-C", ROOT, "rev-parse", "--verify", a.commit + "^{commit}"], capture_output=True, text=True)
    if commit.returncode:
        sys.exit(f"{a.commit} isn't a commit in {ROOT}")
    settings = {"net_sha256": hashlib.sha256(a.net.read_bytes()).hexdigest(), "commit": commit.stdout.strip(), "seed": a.seed, "first_deal": a.first_deal,
                "deals": a.deals, "part": a.part, "worlds": a.worlds, "held_out": a.held_out, "test_worlds": a.test_worlds}
    check_folder(a.out, settings)
    parts = all_parts(a)
    todo = [p for p in parts if not all((a.out / (p.name + end)).exists() for end in (FACTS, INPUT))]
    if todo:
        check_on_github(settings["commit"])
        a.out.mkdir(parents=True, exist_ok=True)
        (a.out / "settings.json").write_text(json.dumps(settings, indent=2) + "\n")
        say(f"{len(todo)} of {len(parts)} parts to label, with the labeller from {settings['commit'][:7]}")
        work = WORK.format(net=settings["net_sha256"], repo=REPO, commit=settings["commit"], seed=a.seed,
                           parts="\n".join(" ".join(map(str, p)) for p in todo))
        for s in SIGNALS:
            if s != signal.SIGHUP or signal.getsignal(s) != signal.SIG_IGN:     # nohup ignores it, and so do we
                signal.signal(s, interrupted)
        signal.setitimer(signal.ITIMER_REAL, a.hours * 3600)
        machine, stopped = Machine(a.colab, a.every), False
        try:
            machine.rent(a.wait)
            label(machine, a.net, work, todo, a.out)
        finally:
            for s in SIGNALS:
                signal.signal(s, signal.SIG_IGN)
            stopped = machine.give_back()
        if not stopped:
            sys.exit(1)
    else:
        say("every part is already here, so no machine is needed")
    minutes = (time.monotonic() - began) / 60
    out, last = shlex.quote(str(a.out)), a.deals // a.part - 1
    say(f"{len(parts)} parts, {sum(p.deals for p in parts)} deals, in {a.out}. Labelled {len(todo)} parts in {minutes:.1f} minutes.")
    say("To check the files:\n  uv run --project trainer python tools/check_training_data.py "
        f"{out}/{{val,test}} {out}/train{{0..{last}}} --sample 500")


if __name__ == "__main__":
    main()
