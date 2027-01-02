"""Label a generation of Hearts training deals on a rented Colab v5e-1, and bring the files home.

    python3 tools/label_on_colab.py NET OUT FIRST_DEAL [--deals N] [--worlds W] [--part N] ...

It rents the machine, builds the labeller there, labels val, test, train0, train1 and so on, downloads each part into OUT
as it's finished, and stops the machine however the run ends. When Colab takes a machine back, it asks for another and
carries on. It needs Google's `colab` command, signed in. The same command again carries on from the parts already in OUT.

Colab may grant a machine although it answered a request with an error. It then has no name here. If a v5e-1 like that comes
during the run, the run ends and says how to stop it, because somebody else may have opened it. With --only-us it's ours: the
run stops it and carries on. After a request that got no clear answer, the run looks for such a machine for five minutes
before it says "stopped". With --only-us it also looks each time it has fetched a part, so that a later one doesn't cost
money until the run ends. One that comes after the last look isn't seen.

If a machine may have been left running, the run says so, here and in OUT/MACHINE-MAY-BE-RUNNING.txt, with the command that
stops it. It tries to stop it for an hour first, and ctrl-C doesn't end that. Only `kill -9`, or this computer going to
sleep or off, can leave one without a word: then look at `colab sessions`. That says "No active sessions found" and exits 0
when the sign-in has failed, too, so a run that says "stopped" then can be wrong.
"""
import argparse
import collections
import hashlib
import json
import pathlib
import shlex
import shutil
import sys
import time
import zlib

from colab_machine import (REPO, START, Job, Kind, add_arguments, catch_signals, check_folder, check_on_github, collect,
                           full_commit, on_machines, say, warn_of_alarm)

FACTS, INPUT = ".facts.safetensors", ".input.safetensors"
VAL, TEST = 800000, 900000      # their first deals
LABELS = Job("labels-", "v5e-1", [Kind(("--tpu", "v5e1"), "V5E1")], "part")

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
  ./cards --mode data --playout {playout}:net.safetensors --worlds $worlds --seed {seed} --first-deal $first --trials $deals --out $new/$name < /dev/null
  (cd $new && sha256sum *.safetensors > sums && gzip -1 *.safetensors)
  mv $new parts/$name
done <<END
{parts}
END
"""

LOOK = """
import glob, json, os
def text(path):
    return open(path).read() if os.path.exists(path) else ""
ended = text("/content/exit").strip()     # before the parts, so that none can be finished in between and missed
print("STATUS " + json.dumps({
    "done": {os.path.basename(p): text(p + "/sums") for p in glob.glob("/content/parts/*") if not p.endswith(".new")},
    "log": text("/content/work.log"), "exit": ended}))
"""


def arguments():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("net", type=pathlib.Path, help="the net that plays and labels the deals")
    p.add_argument("out", type=pathlib.Path, help="the folder for the files")
    p.add_argument("first_deal", type=int, help="the first training deal")
    p.add_argument("--deals", type=int, default=160000, help="training deals (default: 160000)")
    p.add_argument("--worlds", type=int, default=40, help="simulated hands a card, for train and val (default: 40)")
    p.add_argument("--test-worlds", type=int, default=200, help="the same for test (default: 200)")
    p.add_argument("--to-the-end", action="store_true",
                   help="play each simulated hand to its end, instead of letting the net guess the rest; it takes about 5 times "
                        "as long a hand, so lower --worlds and --test-worlds")
    p.add_argument("--held-out", type=int, default=2000, help="deals in val, and in test (default: 2000)")
    p.add_argument("--part", type=int, default=10000, help="deals in each train part (default: 10000)")
    p.add_argument("--seed", type=int, default=1001, help="default: 1001")
    p.add_argument("--commit", default="HEAD", help="the blood-cards commit to build (default: this checkout's)")
    add_arguments(p, "v5e-1", hours=10)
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


def fetch(machine, name, sums, out):
    """Download a part's two files. They get their real names once both are whole. Says if they came."""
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


def label_all(a, settings, todo):
    """Label every part on `todo`, on as many machines as it takes. Gives how many of them were lost."""
    def work(machine):
        text = WORK.format(net=settings["net_sha256"], repo=REPO, commit=settings["commit"], seed=a.seed,
                           playout=settings["playout"],
                           parts="\n".join(" ".join(map(str, p)) for p in todo))
        machine.insist("upload", str(a.net), "/content/net.safetensors")
        machine.execute(START.format(work=text))
        collect(machine, todo, LOOK, lambda part, sums: fetch(machine, part.name, sums, a.out) and f"{part.deals} deals")
    return on_machines(a, LABELS, todo, work)


def main():
    a, began = arguments(), time.monotonic()
    settings = {"net_sha256": hashlib.sha256(a.net.read_bytes()).hexdigest(), "commit": full_commit(a.commit),
                "seed": a.seed, "first_deal": a.first_deal, "deals": a.deals, "part": a.part, "worlds": a.worlds,
                "held_out": a.held_out, "test_worlds": a.test_worlds,
                "playout": "net-to-end" if a.to_the_end else "net"}
    warn_of_alarm(a.out)
    check_folder(a.out, settings, "*" + FACTS, "part")
    parts, lost = all_parts(a), 0
    todo = [p for p in parts if not all((a.out / (p.name + end)).exists() for end in (FACTS, INPUT))]
    if todo:
        check_on_github(settings["commit"])
        a.out.mkdir(parents=True, exist_ok=True)
        (a.out / "settings.json").write_text(json.dumps(settings, indent=2) + "\n")
        say(f"{len(todo)} of {len(parts)} parts to label, with the labeller from {settings['commit'][:7]}")
        catch_signals(a.hours)
        lost = label_all(a, settings, list(todo))
    else:
        say("every part is already here, so no machine is needed")
    minutes = (time.monotonic() - began) / 60
    out, last = shlex.quote(str(a.out)), a.deals // a.part - 1
    say(f"{len(parts)} parts, {sum(p.deals for p in parts)} deals, in {a.out}.")
    say("To check the files:\n  uv run --project trainer python tools/check_training_data.py "
        f"{out}/{{val,test}} {out}/train{{0..{last}}} --sample 500")
    say(f"Labelled {len(todo)} parts in {minutes:.1f} minutes. Machines lost on the way: {lost}.")


if __name__ == "__main__":
    main()
