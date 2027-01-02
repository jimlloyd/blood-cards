"""Train Hearts nets on a rented Colab GPU, and bring them home.

    python3 tools/train_on_colab.py OUT --data FOLDER BELOW [--data FOLDER BELOW ...] [--seeds 1 2] [--init NET] ...

It makes one net for each folder and seed, and calls it after both: --data labels/w40 480000 --seeds 1 2 makes w40-s1 and
w40-s2. What the trainer printed, with the net's scores at the end, is in w40-s1.log. BELOW is the trainer's --deals: it trains only on deals NUMBERED below it. It isn't how many deals to use. For 160,000
deals that start at number 320000, it's 480000.

It rents a machine, sends the data, trains the nets one after another, downloads each into OUT as it's finished, and stops the
machine however the run ends. When Colab takes a machine back, it asks for another and carries on. It needs Google's `colab`
command, signed in. The same command again trains only the nets that aren't in OUT. More --seeds can be added later.

Colab may grant a machine although it answered a request with an error. It then has no name here. If a machine like that
comes, of a kind this run has asked for, the run ends and says how to stop it, because somebody else may have opened it. With
--only-us it's ours: the run stops it and carries on. After a request that got no clear answer, the run looks for such a
machine for five minutes before it says "stopped". With --only-us it also looks each time a net has come home. One that comes
after the last look isn't seen.

If a machine may have been left running, the run says so, here and in OUT/MACHINE-MAY-BE-RUNNING.txt, with the command that
stops it. It tries to stop it for an hour first, and ctrl-C doesn't end that. Only `kill -9`, or this computer going to
sleep or off, can leave one without a word: then look at `colab sessions`. That says "No active sessions found" and exits 0
when the sign-in has failed, too, so a run that says "stopped" then can be wrong.
"""
import argparse
import collections
import gzip
import hashlib
import json
import pathlib
import re
import shutil
import sys
import tempfile
import time

from colab_machine import (REPO, START, Job, Kind, add_arguments, catch_signals, check_folder, check_on_github, collect,
                           full_commit, on_machines, say, warn_of_alarm)

GPUS = {"T4": Kind(("--gpu", "T4"), "T4"), "T4+": Kind(("--gpu", "T4", "--high-mem"), "T4"),
        "L4": Kind(("--gpu", "L4"), "L4"), "G4": Kind(("--gpu", "G4"), "G4"),
        "A100": Kind(("--gpu", "A100"), "A100"), "A100+": Kind(("--gpu", "A100", "--high-mem"), "A100"),
        "H100": Kind(("--gpu", "H100"), "H100")}

Net = collections.namedtuple("Net", "name folder seed")     # folder is its number in --data

# Runs on the machine, on its own. Folder 0 is set0 there. Its files come as set0.NAME.gz, and then set0.ready. A net's .sum
# comes last, when the net is whole.
WORK = """
set -euo pipefail
trap 'echo $? > /content/exit' EXIT
cd /content
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo "$(nproc) processors"
free -g | sed -n 2p
{check_init}
git clone -q {repo} bc
git -C bc fetch -q origin {commit}
git -C bc checkout -q {commit}
git -C bc log -1 --oneline
mkdir nets
cat > sums <<'END'
{sums}
END
while read -r set seed deals name; do
  until [ -e $set.ready ]; do sleep 3; done
  if [ ! -d $set ]; then
    mkdir $set
    grep " $set/" sums > $set.sums
    while read -r _ file; do gunzip -c "$set.$(basename "$file").gz" > "$file"; done < $set.sums
    sha256sum -c --quiet $set.sums
  fi
  echo "training $name on $(wc -l < $set.sums) whole files"
  (cd bc && python3 -u -m trainer.train ../$set ../nets/$name.new --net {net} --width {width} --deals $deals --steps {steps} --device cuda --seed $seed {init} < /dev/null) 2>&1 | tee nets/$name.log
  mv nets/$name.new nets/$name.safetensors
  sha256sum nets/$name.safetensors > nets/$name.new
  mv nets/$name.new nets/$name.sum
done <<'END'
{nets}
END
"""

LOOK = """
import glob, json, os
def text(path):
    return open(path).read() if os.path.exists(path) else ""
ended = text("/content/exit").strip()     # before the nets, so that none can be finished in between and missed
print("STATUS " + json.dumps({
    "done": {os.path.basename(p)[:-4]: [text(p).split()[0], text(p[:-4] + ".log")] for p in glob.glob("/content/nets/*.sum")},
    "log": text("/content/work.log"), "exit": ended}))
"""


def data_files(folder):
    """The names of the files the trainer reads."""
    parts = ["val", "test", *sorted(f.name.removesuffix(".facts.safetensors") for f in folder.glob("train*.facts.safetensors"))]
    return [f"{part}.{kind}.safetensors" for part in parts for kind in ("facts", "input")]


def arguments():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out", type=pathlib.Path, help="the folder for the nets")
    p.add_argument("--data", nargs=2, action="append", required=True, metavar=("FOLDER", "BELOW"),
                   help="a folder of labelled deals, and the number its training deals must be below: a limit on the deals' "
                   "numbers, not how many to use. Give --data once for each folder")
    p.add_argument("--seeds", type=int, nargs="+", default=[1], help="train a net with each of these (default: 1)")
    p.add_argument("--init", type=pathlib.Path, metavar="NET",
                   help="start from this net's weights: the same --net and --width (default: start from nothing)")
    p.add_argument("--net", default="window12x2", choices=["plain", "window12x2"], help="default: window12x2")
    p.add_argument("--width", type=int, default=512, help="default: 512")
    p.add_argument("--steps", type=int, default=37200, help="default: 37200")
    p.add_argument("--gpus", nargs="+", default=["T4+", "L4", "G4"], choices=list(GPUS), metavar="GPU",
                   help=f"what to ask for, in turn, until one is granted: {', '.join(GPUS)}. + is one with more memory "
                   "(default: T4+ L4 G4; nobody has checked what an A100 or H100 costs)")
    p.add_argument("--commit", default="HEAD", help="the blood-cards commit to train with (default: this checkout's)")
    add_arguments(p, "GPU machine", hours=4)
    a = p.parse_args()
    if a.init and not a.init.is_file():
        p.error(f"there's no net at {a.init}")
    if not shutil.which(a.colab):
        p.error(f"there's no {a.colab} command")
    if min(a.width, a.steps, a.hours, a.every) <= 0 or min(a.seeds) < 0:
        p.error("a number is too small")
    a.seeds = list(dict.fromkeys(a.seeds))
    names = set()
    for i, (folder, below) in enumerate(a.data):
        folder = pathlib.Path(folder).resolve()
        if not below.isdecimal():
            p.error(f"--data {folder} needs a deal number after it, not {below}")
        if not re.fullmatch(r"[\w.-]+", folder.name, re.A):
            p.error(f"the nets are called after {folder.name!r}, so it may only have letters, digits, dots, - and _")
        if folder.name.lower() in names:    # some disks take W40 and w40 for the same file
            p.error(f"two data folders are called {folder.name}, so their nets would be too: rename one")
        names.add(folder.name.lower())
        files = data_files(folder)
        missing = [f for f in files if not (folder / f).is_file()]
        if missing or len(files) == 4:
            p.error(f"{folder} has no {missing[0] if missing else 'train*.facts.safetensors'}")
        a.data[i] = folder, int(below)
    return a


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def zip_data(a, todo, into):
    """A gzipped copy of each file that the nets on `todo` need, called as it will be on the machine."""
    for i in dict.fromkeys(net.folder for net in todo):
        folder = a.data[i][0]
        say(f"compressing {folder}")
        for file in data_files(folder):
            with open(folder / file, "rb") as f, gzip.open(into / f"set{i}.{file}.gz", "wb", compresslevel=1) as zipped:
                shutil.copyfileobj(f, zipped, 1 << 20)


def uploads(machine, a, todo, zipped):
    """Send the data a file at a time. The machine starts on a folder's nets once all of it is there."""
    for i in list(dict.fromkeys(net.folder for net in todo)):
        began = time.monotonic()
        for file in data_files(a.data[i][0]):
            machine.insist("upload", str(zipped / f"set{i}.{file}.gz"), f"/content/set{i}.{file}.gz")
            yield
        machine.execute(f'open("/content/set{i}.ready", "w").close()')
        say(f"{a.data[i][0].name} is uploaded, in {time.monotonic() - began:.0f} seconds")


def fetch(machine, net, made, out):
    """Download a net. It gets its real name once it's whole, and what the trainer printed is kept beside it. Gives its
    sha256, or nothing if it has to be fetched again."""
    digest, log = made
    new = out / f"{net.name}.part"
    ok, said = machine.run("download", "-s", machine.name, f"/content/nets/{net.name}.safetensors", str(new))
    if not ok:
        say(f"{net.name} didn't download: {said}")
        return ""
    if sha256(new) != digest:
        say(f"{net.name} was damaged on the way: its sha256 is wrong")
        return ""
    (out / f"{net.name}.log").write_text(log)
    new.replace(out / f"{net.name}.safetensors")
    return "sha256 " + digest


def train_all(a, settings, todo, zipped):
    """Train every net on `todo`, on as many machines as it takes. Gives how many of them were lost."""
    sums = "\n".join(f"{settings[f'{folder.name}/{file}']}  set{i}/{file}"
                     for i, (folder, _) in enumerate(a.data) for file in data_files(folder))

    def work(machine):
        text = WORK.format(check_init=f'echo "{settings["init_sha256"]}  net.safetensors" | sha256sum -c' if a.init else "",
                           init="--init ../net.safetensors" if a.init else "", repo=REPO, commit=settings["commit"], sums=sums,
                           net=a.net, width=a.width, steps=a.steps,
                           nets="\n".join(f"set{net.folder} {net.seed} {a.data[net.folder][1]} {net.name}" for net in todo))
        if a.init:
            machine.insist("upload", str(a.init), "/content/net.safetensors")
        machine.execute(START.format(work=text))
        collect(machine, todo, LOOK, lambda net, made: fetch(machine, net, made, a.out), uploads(machine, a, todo, zipped))
    return on_machines(a, Job("nets-", "GPU machine", [GPUS[name] for name in a.gpus], "net"), todo, work)


def main():
    a, began = arguments(), time.monotonic()
    settings = {"net": a.net, "width": a.width, "steps": a.steps, "commit": full_commit(a.commit),
                "init_sha256": sha256(a.init) if a.init else "none"}
    for folder, below in a.data:
        say(f"reading {folder}, to take every file's sha256")
        settings[f"{folder.name} below"] = below
        settings |= {f"{folder.name}/{file}": sha256(folder / file) for file in data_files(folder)}
    warn_of_alarm(a.out)
    check_folder(a.out, settings, "*.safetensors", "net")
    nets, lost = [Net(f"{folder.name}-s{seed}", i, seed) for i, (folder, _) in enumerate(a.data) for seed in a.seeds], 0
    todo = [net for net in nets if not (a.out / f"{net.name}.safetensors").exists()]
    if todo:
        check_on_github(settings["commit"])
        a.out.mkdir(parents=True, exist_ok=True)
        (a.out / "settings.json").write_text(json.dumps(settings, indent=2) + "\n")
        say(f"{len(todo)} of {len(nets)} nets to train, with the trainer from {settings['commit'][:7]}, on one of: {' '.join(a.gpus)}")
        catch_signals(a.hours)
        with tempfile.TemporaryDirectory(prefix="compressed-", dir=a.out) as zipped:
            zip_data(a, todo, pathlib.Path(zipped))
            lost = train_all(a, settings, list(todo), pathlib.Path(zipped))
    else:
        say("every net is already here, so no machine is needed")
    say(f"{len(nets)} nets in {a.out}: {' '.join(net.name for net in nets)}")
    say(f"Trained {len(todo)} nets in {(time.monotonic() - began) / 60:.1f} minutes. Machines lost on the way: {lost}.")


if __name__ == "__main__":
    main()
