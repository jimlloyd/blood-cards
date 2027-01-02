"""Check files made by `--mode data` without using any of the Blood code.

    python tools/check_training_data.py PREFIX [PREFIX ...] [--sample N]

For each PREFIX: Torch reads both files back byte for byte, the headers follow the safetensors
rules, and every decision (or N of them, picked at random) is rebuilt from the facts: the tricks,
the passes, the legal cards and the whole input. With several prefixes, no deal may be in two.
"""

import argparse
import json
import random
import struct
import sys
from math import comb

from safetensors.torch import load_file

HEARTS, QUEEN = 2, 49
SIZE = {"U8": 1, "U16": 2, "U32": 4, "F32": 4}
LABEL = {"1": {"counts": ("U16", [13, 30])}, "2": {"chances": ("F32", [13, 5])}}
FACTS = {
    "deal": ("U32", []), "seat": ("U8", []), "leader": ("U8", []),
    "hand": ("U8", [13]), "passed": ("U8", [3]), "received": ("U8", [3]), "pass_dir": ("U8", []),
    "legal": ("U8", [13]), "plays": ("U8", [52]),
}
META = ["format", "version", "seed", "first_deal", "deals", "worlds", "passing", "playout"]


def need(ok, *what):
    if not ok:
        sys.exit("FAILED: " + " ".join(map(str, what)))


def suit(c):
    return c // 13


def points(c):
    return 13 if c == QUEEN else int(suit(c) == HEARTS)


def cards(row):
    out = [c for c in row if c < 52]
    need(row == out + [255] * (len(row) - len(out)), "cards, then 255s:", row)
    return out


def best(trick):
    return max(c for c in trick if suit(c) == suit(trick[0]))


def load(path, want):
    with open(path, "rb") as f:
        raw = f.read()
    size = struct.unpack("<Q", raw[:8])[0]
    need(size % 8 == 0 and raw[8:9] == b"{", path, "header")
    head, data = json.loads(raw[8:8 + size]), raw[8 + size:]
    meta, tensors, at = head.pop("__metadata__"), load_file(path), 0
    version = meta.get("version")
    need(version in LABEL and list(meta) == META + ["net_sha256"] * (version == "2"), path, "metadata", meta)
    need((meta["playout"] in ("net", "net-to-end")) == (version == "2"), path, "playout", meta["playout"])
    if want is FACTS:
        want = LABEL[version] | FACTS
    need(list(head) == list(want), path, "tensors", list(head))
    for name, t in head.items():
        start, end = t["data_offsets"]
        rows = len(tensors[name])
        need(start == at and start % SIZE[t["dtype"]] == 0, path, name, "starts at", start)
        need((t["dtype"], t["shape"]) == (want[name][0], [rows] + want[name][1]), path, name, t)
        need(tensors[name].numpy().tobytes() == data[start:end], path, name, "as Torch reads it")
        at = end
    need(at == len(data), path, "length")
    return meta, tensors


def ways(kinds, sizes):
    """How many ways to deal {who may hold them: how many cards} into hands of these sizes."""
    left = {(0, 0): 1}
    dealt = 0
    for who, n in kinds.items():
        after = {}
        dealt += n
        for (a, b), w in left.items():
            for i in range(n + 1 if 0 in who else 1):
                for j in range(n - i + 1 if 1 in who else 1):
                    x, y = a + i, b + j
                    if (i + j == n or 2 in who) and x <= sizes[0] and y <= sizes[1] and dealt - x - y <= sizes[2]:
                        after[x, y] = after.get((x, y), 0) + w * comb(n, i) * comb(n - i, j)
        left = after
    return left.get((sizes[0], sizes[1]), 0)


def chances(unseen, sizes, may):
    """For each unseen card, 255 times the chance that left, across and right holds it."""
    kinds, out = {}, {}
    for c in unseen:
        kinds.setdefault(tuple(k for k in range(3) if may(k, c)), []).append(c)
    total = ways({who: len(cs) for who, cs in kinds.items()}, sizes)
    for who, cs in kinds.items():
        rest = {w: len(v) - (w == who) for w, v in kinds.items()}
        row = [ways(rest, [s - (j == k) for j, s in enumerate(sizes)]) if k in who else 0 for k in range(3)]
        for c in cs:
            out[c] = [(510 * n + total) // (2 * total) for n in row]
    return out


def replay(plays, leader):
    """Who played and took what, who has shown out of what, and the trick on the table."""
    by, taken, out = [[[] for _ in range(4)] for _ in range(3)]
    only_points, broken, lead, trick = set(), False, leader, []
    for i, c in enumerate(plays):
        s = (lead + len(trick)) % 4
        by[s].append(c)
        if not trick and suit(c) == HEARTS and not broken:
            out[s] += [0, 1, 3]
        if trick and suit(c) != suit(trick[0]):
            out[s].append(suit(trick[0]))
            if i < 4 and points(c):
                only_points.add(s)
        broken = broken or suit(c) == HEARTS
        trick.append(c)
        if len(trick) == 4:
            lead = (lead + trick.index(best(trick))) % 4
            taken[lead] += trick
            trick = []
    return by, taken, out, only_points, broken, lead, trick


def legal_cards(hand, plays, trick, broken):
    if trick:
        follow = [c for c in hand if suit(c) == suit(trick[0])]
        clean = [c for c in hand if not points(c)]
        return follow or (len(plays) < 4 and clean) or hand
    return [0] if not plays else hand if broken else [c for c in hand if suit(c) != HEARTS] or hand


def check_chances(rows, me, hand, legal, plays, taken, lead, trick, where):
    """What the cards already settle about each legal card's five numbers: hearts, queen, trick, my moon, another's moon."""
    need(not any(map(any, rows[len(legal):])), where, "chances past the legal cards")
    for c, row in zip(legal, rows):
        hearts, queen, *rest = row
        need(all(0 <= v <= 1 + 1e-6 for v in [queen, *rest]), where, "chances", row)
        loses = trick and (suit(c) != suit(trick[0]) or c < best(trick))
        beaten_by = [k for k in range(52) if suit(k) == suit(c) and k > c and k not in plays and k not in hand]
        need(loses and rest[0] < 1e-6 or not loses and (beaten_by and len(trick) < 3 or abs(rest[0] - 1) < 1e-6), where, "who wins the trick", c, row)
        now = taken
        if len(trick) == 3:  # I play last, so the cards say who takes the trick
            full = trick + [c]
            winner = (lead + full.index(best(full))) % 4
            now = [cs + full * (s == winner) for s, cs in enumerate(taken)]
        hearts_in = [sum(suit(k) == HEARTS for k in cs) for cs in now]
        mine, others = hearts_in[me], sum(hearts_in) - hearts_in[me]
        need(mine - 1e-5 <= hearts <= 13 - others + 1e-5, where, "hearts", c, row)
        need(not any(QUEEN in cs for cs in now) or abs(queen - (QUEEN in now[me])) < 1e-6, where, "queen", c, row)
        has = [sum(map(points, now[(me + k) % 4])) for k in range(4)]
        need(not (rest[1] and any(has[1:])) and not (rest[2] and (has[0] or sum(map(bool, has[1:])) > 1)), where, "moons", c, row)
        need(26 not in has or abs(rest[1 if has[0] == 26 else 2] - 1) < 1e-6, where, "a moon already shot", c, row)


def check_decision(d, got, meta):
    """Rebuild one decision from its facts, and compare the input and the legal cards."""
    me, where = d["seat"], f"deal {d['deal']}, seat {d['seat']}, after {52 - d['plays'].count(255)} plays:"
    start, plays, passed, received = [cards(d[k]) for k in ("hand", "plays", "passed", "received")]
    need(len(start) == 13 and start == sorted(set(start)), where, "hand", start)
    need(d["pass_dir"] == (d["deal"] % 4 if meta["passing"] == "rotate" else 3), where, "pass direction")
    to = [1, 3, 2, None][d["pass_dir"]]
    need(len(passed) == len(received) == (3 if to else 0), where, "passes")
    need(set(received) <= set(start) and not set(passed) & set(start), where, "passes and hand")

    by, taken, out, only_points, broken, lead, trick = replay(plays, d["leader"])
    need((lead + len(trick)) % 4 == me and plays[:1] in ([], [0]), where, "leader")
    need(all((c in start) == (c in by[me]) for c in plays), where, "hand and plays")
    hand = [c for c in start if c not in plays]
    legal = legal_cards(hand, plays, trick, broken)
    need(len(legal) > 1 and cards(d["legal"]) == legal, where, "legal", legal)

    x = [[0] * 10 for _ in range(52)]
    sizes = [13 - len(by[(me + k) % 4]) for k in (1, 2, 3)]
    unseen = [c for c in range(52) if c not in plays and c not in hand]
    for c in passed:
        if c in unseen:
            x[c][1 + to] = 255
            unseen.remove(c)
            sizes[to - 1] -= 1
        else:
            need(c in by[(me + to) % 4], where, "passed to")

    def may(k, c):
        s = (me + 1 + k) % 4
        return suit(c) not in out[s] and (points(c) > 0 or s not in only_points)

    for c, row in chances(unseen, sizes, may).items():
        x[c][2:5] = row
    for c in legal:
        x[c][0] = 255
    for c in hand:
        x[c][1] = 255
    for j, c in enumerate(trick):
        x[c][4 + (lead + j - me) % 4] = 255
        x[c][8] = 255 * (c == best(trick))
    for c in set(range(52)) - set(sum(taken, [])):
        x[c][9] = 255 if c == QUEEN else 20 * points(c)
    for c in range(52):
        need(got[c * 10:c * 10 + 10] == x[c], where, "input, card", c, got[c * 10:c * 10 + 10], x[c])
    took = [sum(map(points, taken[(me + k) % 4])) for k in range(4)]
    need(got[520:] == [9 * p for p in took] + [255 * broken], where, "input, the hand", got[520:])

    gone = [QUEEN in cs for cs in taken]
    if "chances" in d:
        check_chances(d["chances"], me, hand, legal, plays, taken, lead, trick, where)
        return

    n, worlds = sum(d["counts"][0][:28]), int(meta["worlds"])
    need(0 < n <= worlds and (n == worlds or meta["playout"] == "heuristic") and not any(map(any, d["counts"][len(legal):])),
         where, "simulations", n)
    for row in d["counts"][:len(legal)]:
        need(sum(row[:28]) == n and row[28] <= n and not any(row[:took[0]]), where, "counts", row)
        need(sum(row[14:27]) <= row[29] <= sum(row[13:27]) and (not any(gone) or row[29] == n * gone[me]), where, "queen", row)
        need(not (row[27] and took[0]) and not (row[26] and any(took[1:])), where, "moons", row)


def check(prefix, sample):
    meta, facts = load(prefix + ".facts.safetensors", FACTS)
    meta_x, x = load(prefix + ".input.safetensors", {"input": ("U8", [525])})
    need(meta == meta_x and meta["format"] == "blood-cards-hearts", prefix, meta, meta_x)
    n, deals = len(x["input"]), facts["deal"].tolist()
    first = int(meta["first_deal"])
    need(n == len(deals) and deals == sorted(deals), prefix, "order")
    need(sorted(set(deals)) == list(range(first, first + int(meta["deals"]))), prefix, "deals missing or extra")
    picked = random.Random(1).sample(range(n), min(n, sample or n))
    for i in picked:
        d = {k: v[i].tolist() for k, v in facts.items()}
        check_decision(d, x["input"][i].tolist(), meta)
    print(f"ok: {prefix}, {meta['deals']} deals, {n} decisions, {len(picked)} rebuilt")
    return {(meta["seed"], k) for k in deals}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("prefix", nargs="+")
    p.add_argument("--sample", type=int, help="rebuild only this many decisions from each prefix")
    a = p.parse_args()
    seen = set()
    for prefix in a.prefix:
        deals = check(prefix, a.sample)
        need(not deals & seen, prefix, "shares deals with an earlier file")
        seen |= deals
