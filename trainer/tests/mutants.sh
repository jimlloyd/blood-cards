#!/bin/bash
# Break the trainer one line at a time and check that the named tests notice. Run it where the tests run:
#     uv run --project trainer bash trainer/tests/mutants.sh
# Each mutant gets its own temporary copy and a minute. It is caught only if a test fails: a mutant that stops the
# tests from loading, or runs out of time, is not. Exits 1 unless all are caught.
set -eu
cd "$(dirname "$0")/../.."
exec timeout 900 python - <<'EOF'
import os
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

# number of the point it tests, file, the line's old text, its new text, the tests that should notice
MUTANTS = [
    (1, "data.py", "c[:, :, :27] * POINTS", "c[:, :, :26] * POINTS[:26]", "version_1_targets"),
    (1, "data.py", "c[:, :, 29], c[:, :, 28]", "c[:, :, 28], c[:, :, 29]", "version_1_targets"),
    (1, "data.py", "c[:, :, 26], c[:, :, 27], n", "c[:, :, 27], c[:, :, 26], n", "version_1_targets"),
    (1, "data.py", "c[:, 0, :28]", "c[:, 0, :27]", "version_1_targets"),
    (1, "data.py", "(mean - 13 * queen) / 13", "mean / 13", "version_1_targets"),
    (1, "data.py", "+ 156 * moon / n", "", "version_1_targets"),
    (1, "data.py", "- 52 * other) / 3\n    return", "+ 52 * other) / 3\n    return", "version_1_targets"),
    (1, "data.py", "y, edge = targets(facts)\n", "y, edge = targets(facts)\n    y[..., 0] -= x[:, 520:521] / 9 / 13\n",
     "points_already_taken"),
    (2, "data.py", "hearts, queen, win, moon, other =", "hearts, win, queen, moon, other =", "version_2_targets"),
    (2, "data.py", "return hearts + 13 * queen", "return hearts", "version_2_targets or same_targets"),
    (2, "data.py", "moon.clip(max=1), other.clip(max=1)", "other.clip(max=1), moon.clip(max=1)", "same_targets"),
    (2, "data.py", "win.clip(max=1)", "win", "just_over_1"),
    (2, "data.py", "facts[\"counts\"][i:i + ROWS]", "facts[\"counts\"][:ROWS]", "a_part_at_a_time"),
    (2, "data.py", "facts[\"chances\"][i:i + ROWS]", "facts[\"chances\"][:ROWS]", "a_part_at_a_time"),
    (3, "data.py", "np.isfinite(c[real]).all() and ", "", "refuses_a_bad_number"),
    (3, "data.py", "c[real].min() >= 0", "True", "refuses_a_bad_number"),
    (3, "data.py", "c[real][:, 0].max() <= 13.001", "True", "refuses_a_bad_number"),
    (3, "data.py", "c[real][:, 1:].max()", "c[real][:, 1:4].max()", "refuses_a_bad_number"),
    (3, "data.py", "c = np.where(real[:, :, None], c, 0)", "pass", "ignores_junk"),
    (3, "data.py", "!= 255\n        if", "!= 254\n        if", "ignores_junk"),
    (4, "data.py", "if \"chances\" in facts:", "if False:", "mix_both"),
    (4, "data.py", "        at += n\n", "", "mix_both"),
    (4, "data.py", "sorted(glob.glob(folder + \"/train*\" + FACTS))", "sorted(glob.glob(folder + \"/train*\" + FACTS))[:1]", "mix_both"),
    (5, "data.py", ".long() < below", ".long() <= below", "ceiling"),
    (5, "data.py", ".long() < deals", ".long() <= deals", "ceiling"),
    (5, "data.py", "for f, n in files if n]", "for f, n in files]", "ceiling"),
    (5, "data.py", "load(folder + \"/val\")", "load(folder + \"/val\", deals)", "does_not_cut"),
    (5, "data.py", "if not files:", "if False:", "under_the_ceiling_stops"),
    (4, "data.py", "if len(x) != len(facts[\"deal\"]):", "if len(x) < len(facts[\"deal\"]):", "another_length"),
    (4, "data.py", "if len(x) != len(facts[\"deal\"]):", "if len(x) > len(facts[\"deal\"]):", "another_length"),
    (6, "data.py", "(a, b, \"training and validation\"), ", "", "shared_deal"),
    (6, "data.py", "(a, c, \"training and test\"), ", "", "shared_deal"),
    (6, "data.py", ", (b, c, \"validation and test\")", "", "shared_deal"),
    (7, "nets.py", "OUTPUTS = 5", "OUTPUTS = 4", "weight_count"),
    (7, "nets.py", "self.join = nn.Linear(2 * w, w)", "self.join = nn.Linear(2 * w, w, bias=False)", "weight_count"),
    (7, "nets.py", "self.net = nn", "self.layers = self.net = nn", "weight_count"),
    (7, "nets.py", "x[:, 520:]], 1", "x[:, 520:] * 0], 1", "every_input"),
    (8, "nets.py", "return torch.relu(self.join(h.reshape(len(x), 4, -1)))",
     "return torch.relu(self.join(h.reshape(len(x), 4, -1)) + torch.arange(4)[:, None])", "same_weights"),
    (8, "nets.py", "cards = x[:, :520].view(len(x), 4, 130)", "cards = x[:, :520].view(len(x), 4, 130).cumsum(1)", "same_weights"),
    (8, "nets.py", "[cards[:, :, :120], cards[:, :, 10:]]", "[cards[:, :, 10:], cards[:, :, :120]]", "looks_at_ranks"),
    (9, "train.py", "real = (legal != 255).float()", "real = (legal != 254).float()", "illegal_card"),
    (9, "train.py", "loss = ((off / 10) ** 2 * real)", "loss = ((off / 10) ** 2)", "illegal_card"),
    (9, "train.py", "reduction=\"none\") * real)", "reduction=\"none\"))", "illegal_card"),
    (9, "train.py", "(off * real).sum(1)", "off.sum(1)", "illegal_card"),
    (9, "train.py", "(hearts - y[..., 0]) ** 2 * real", "(hearts - y[..., 0]) ** 2", "illegal_card"),
    (9, "train.py", "said_edge.masked_fill(~real, -torch.inf)", "said_edge", "measure_by_hand"),
    (10, "train.py", "mean = hearts * 13 + 13 * queen", "mean = hearts * 26 + 13 * queen", "edge_from_the_outputs"),
    (10, "train.py", "+ 156 * moon - 52 * other", "+ 156 * moon + 52 * other", "edge_from_the_outputs"),
    (10, "train.py", "clamp(max=51)", "clamp(max=48)", "edge_from_the_outputs"),
    (11, "train.py", "        opt.step()\n", "", "lowers_the_validation_loss"),
    (11, "train.py", "        opt.zero_grad()\n        loss.backward()\n", "        (-loss).backward()\n", "lowers_the_validation_loss"),
    (11, "train.py", "+ 5 * ((hearts", "+ 4 * ((hearts", "loss_by_hand"),
    (11, "train.py", "chance(moon, 2) + chance(other, 3)", "chance(moon, 3) + chance(other, 2)", "its_own_answer"),
    (12, "train.py", "            net.load_state_dict(held[\"net\"])\n", "", "same_bytes"),
    (12, "train.py", "            opt.load_state_dict(held[\"opt\"])\n", "", "same_bytes"),
    (12, "train.py", "            sch.load_state_dict(held[\"sch\"])\n", "", "same_bytes"),
    (12, "train.py", "            torch.set_rng_state(held[\"rng\"])\n", "", "same_bytes"),
    (12, "train.py", "perm, at, done, best, kept = (held[k] for k in (\"perm\", \"at\", \"done\", \"best\", \"kept\"))",
     "done, best, kept = (held[k] for k in (\"done\", \"best\", \"kept\"))", "same_bytes"),
    (12, "train.py", "perm, at, done, best, kept = (held[k] for k in (\"perm\", \"at\", \"done\", \"best\", \"kept\"))",
     "perm, at, done = (held[k] for k in (\"perm\", \"at\", \"done\"))", "before_a_kill"),
    (12, "train.py", "if held[\"args\"] == vars(a):", "if False:", "same_bytes"),
    (12, "train.py", "if held[\"args\"] == vars(a):", "if True:", "starts_over"),
    (12, "train.py", "        os.remove(part)", "        pass", "same_bytes"),
    (13, "train.py", "        net.load_state_dict(load_file(a.init))", "        pass", "first_score"),
    (13, "train.py", "        best, kept = v[\"gives_up\"], copy_of(net)\n\n", "\n", "first_score"),
    (13, "train.py", "net.load_state_dict(load_file(a.init))",
     "net.load_state_dict({k: t for k, t in load_file(a.init).items() if k in net.state_dict() and t.shape == net.state_dict()[k].shape}, strict=False)",
     "refuses_another"),
    (14, "train.py", "if v[\"gives_up\"] < best:", "if True:", "not_the_last"),
    (14, "train.py", "if v[\"gives_up\"] < best:", "if v[\"gives_up\"] <= best:", "not_the_last"),
    (14, "train.py", "t.detach().clone()", "t.detach()", "not_the_last"),
    (14, "train.py", "    net.load_state_dict(kept)\n", "", "not_the_last"),
    (15, "data.py", "x[:k].clone()", "x[-k:].clone()", "its_own_row"),
    (15, "train.py", "last = measure(net, test, a.device)", "last = measure(net, val, a.device)", "on_the_test_deals"),
    (15, "train.py", "said, e = answers(net, b.float() / 255, l)", "said, e = answers(net, b.float() / 128, l)", "every_row"),
    (15, "train.py", "for i in range(0, len(x), rows):", "for i in range(0, min(rows, len(x)), rows):", "every_row"),
    (15, "train.py", "torch.manual_seed(a.seed)", "torch.manual_seed(1)", "seed_decides"),
    (15, "nets.py", "nn.Linear(width, width), nn.ReLU(),", "nn.Linear(width, width), nn.Tanh(),", "without_torch"),
    (15, "nets.py", "h = torch.relu(self.dense(", "h = torch.tanh(self.dense(", "without_torch"),
    ("wandb", "train.py", "disable_git=True", "disable_git=False", "wandb"),
    ("defaults", "train.py", "default=3e-3", "default=1e-3", "defaults"),
    ("watch", "watch_labels.py", "13 * hearts + 13 * queen", "13 * hearts", "numbers_by_hand"),
    ("watch", "watch_labels.py", "hearts, win, moon, other, queen =", "hearts, win, other, moon, queen =", "numbers_by_hand"),
    ("watch", "watch_labels.py", "y[real].mean(0)", "y.mean((0, 1))", "numbers_by_hand"),
    ("watch", "watch_labels.py", "edge.masked_fill(~real, -torch.inf)", "edge", "numbers_by_hand"),
    ("watch", "watch_labels.py", "return max(", "return min(", "finishing_order"),
    ("watch", "watch_labels.py", "key=lambda name: (written(folder, name), name)", "key=str", "finishing_order"),
    ("watch", "watch_labels.py", "            before = now\n", "            before = before or now\n", "finishing_order"),
    ("watch", "watch_labels.py", "            done.add(name)\n", "            done.add(len(done))\n", "finishing_order"),
    ("watch", "watch_labels.py", " and f.removesuffix(FACTS) + INPUT in files", "", "until_it_is_whole"),
    ("watch", "watch_labels.py", "continue    # not finished yet", "numbers = None", "until_it_is_whole"),
    ("watch", "watch_labels.py", "except (ValueError, KeyError) as e:", "except ValueError as e:", "no_labels"),
    ("watch", "watch_labels.py", "except (SafetensorError, OSError):", "except (SafetensorError, OSError, KeyError):", "no_labels"),
    ("watch", "watch_labels.py", "os.path.abspath(a.folder)", "a.folder", "new_run"),
    ("watch", "watch_labels.py", "if len(done) == a.parts:", "if False:", "asked_for"),
    ("watch", "watch_labels.py", "        run.finish()", "        pass", "asked_for"),
]


def tests(folder, pick):
    """Pytest's exit code: 0 passed, 1 a test failed, anything else the tests didn't run."""
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "OMP_NUM_THREADS": "1"}
    args = [sys.executable, "-m", "pytest", "trainer/tests", "-x", "-q", "-p", "no:cacheprovider"] + (["-k", pick] if pick else [])
    try:
        return subprocess.run(args, cwd=folder, env=env, timeout=60, capture_output=True).returncode
    except subprocess.TimeoutExpired:
        return "out of time"


def copy(top):
    shutil.copytree("trainer", top + "/trainer", ignore=shutil.ignore_patterns("__pycache__", ".*"))
    return top


def try_one(mutant):
    _, name, old, new, pick = mutant
    with tempfile.TemporaryDirectory() as top:
        path = copy(top) + "/trainer/" + name
        with open(path) as f:
            text = f.read()
        if text.count(old) != 1:
            return f"did not apply: the old text is there {text.count(old)} times"
        with open(path, "w") as f:
            f.write(text.replace(old, new))
        code = tests(top, pick)
    return {0: "SURVIVED", 1: "caught"}.get(code, f"did not run: {code}")


with tempfile.TemporaryDirectory() as top:
    if tests(copy(top), "") != 0:
        sys.exit("the tests fail before any change")
with ThreadPoolExecutor(max(1, (os.cpu_count() or 2) // 2)) as pool:
    said = []
    for (point, name, old, new, pick), what in zip(MUTANTS, pool.map(try_one, MUTANTS)):
        said.append(what)
        print(f"{what:9} {point}: {name}: {old.strip()!r} -> {new.strip()!r} [{pick}]", flush=True)
missing = set(range(1, 16)) - {m[0] for m in MUTANTS}
caught = said.count("caught")
print(f"{caught} of {len(said)} caught" + (f", no mutant for {sorted(missing)}" if missing else ""))
sys.exit(caught != len(said) or bool(missing))
EOF
