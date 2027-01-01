"""Tests for the label checks in check_training_data.py. From the top of the repo:

    uv run --project trainer python -m pytest tools -q

Each label here is the average of a few ways the hand could really have ended, so the checker must accept it. Then it
is broken in one known way, and the checker must refuse it for the right reason.
"""
import random
from unittest.mock import ANY

import pytest

import check_training_data as c


def finish(hands, plays, leader, rng):
    """Play legal cards at random to the end of the hand. Gives every play, and what each seat took."""
    plays = list(plays)
    while len(plays) < 52:
        _, _, _, _, broken, lead, trick = c.replay(plays, leader)
        hand = [k for k in hands[(lead + len(trick)) % 4] if k not in plays]
        plays.append(rng.choice(c.legal_cards(hand, plays, trick, broken)))
    return plays, c.replay(plays, leader)[1]


def label(hands, plays, leader, me, card, rng):
    """The five numbers for one card: the average of three ways the hand could end."""
    ends = []
    for _ in range(3):
        all_plays, took = finish(hands, plays + [card], leader, rng)
        whole = all_plays[:len(plays) // 4 * 4 + 4]
        points = [sum(map(c.points, t)) for t in took]
        ends.append([sum(c.suit(k) == c.HEARTS for k in took[me]), c.QUEEN in took[me], card in c.replay(whole, leader)[1][me],
                     points[me] == 26, 26 in points and points[me] != 26])
    return [sum(v) / 3 for v in zip(*ends)]


def decisions(deals, strong, seed):
    """Every decision of some random hands. With `strong`, one seat holds the high cards, so it often takes every point."""
    rng, out = random.Random(seed), []
    for _ in range(deals):
        deck = rng.sample(range(52), 52)
        if strong:
            deck.sort(key=lambda k: k % 13 < 10)
        hands = [sorted(deck[i * 13:i * 13 + 13]) for i in range(4)]
        leader = next(s for s in range(4) if 0 in hands[s])
        plays = finish(hands, [0], leader, rng)[0]
        for n in range(1, 52):
            so_far = plays[:n]
            _, taken, _, _, broken, lead, trick = c.replay(so_far, leader)
            me = (lead + len(trick)) % 4
            hand = [k for k in hands[me] if k not in so_far]
            legal = c.legal_cards(hand, so_far, trick, broken)
            if len(legal) > 1:
                rows = [label(hands, so_far, leader, me, k, rng) for k in legal] + [[0] * 5] * (13 - len(legal))
                out.append((rows, me, hand, legal, so_far, taken, lead, trick))
    return out


PLAIN, STRONG = decisions(12, False, 1), decisions(12, True, 2)


def refusals(cases, change=lambda rows: rows):
    """What the checker says about each decision it refuses, once `change` is made to the legal cards' rows."""
    said = []
    for rows, me, hand, legal, *rest in cases:
        n = len(legal)
        try:
            c.check_chances(change([list(r) for r in rows[:n]]) + rows[n:], me, hand, legal, *rest, "here:")
        except SystemExit as e:
            said.append(str(e))
    return said


def each(f):
    return lambda rows: [f(*r) for r in rows]


def last(case):
    return len(case[-1]) == 3


def shot(case):
    """Has one player all 26 points already?"""
    return 26 in [sum(map(c.points, t)) for t in case[5]]


def mine(case):
    return any(map(c.points, case[5][case[1]]))


def test_accepts_every_way_a_hand_can_end():
    assert len(PLAIN) > 300 and len(STRONG) > 300
    assert refusals(PLAIN + STRONG) == []


@pytest.mark.parametrize("change, why", [
    (lambda rows: rows[::-1], "who wins the trick"),
    (lambda rows: rows[1:] + rows[:1], "who wins the trick"),
    (lambda rows: [[sum(v) / len(v) for v in zip(*rows)]] * len(rows), "who wins the trick"),
    (each(lambda h, q, w, m, o: [0] * 5), "who wins the trick"),
    (each(lambda h, q, w, m, o: [h, q, 1 - w, m, o]), "who wins the trick"),
    (each(lambda h, q, w, m, o: [h, w, q, m, o]), "who wins the trick"),
    (each(lambda h, q, w, m, o: [h, q, m, w, o]), "who wins the trick"),
], ids=["reversed", "moved by one", "average", "zero", "trick upside down", "queen and trick", "trick and moon"])
@pytest.mark.parametrize("when", [last, lambda case: not last(case)], ids=["I play last", "I don't play last"])
def test_refuses_labels_on_the_wrong_cards(change, why, when):
    assert any(why in s for s in refusals(filter(when, PLAIN), change))


@pytest.mark.parametrize("change, why", [
    (each(lambda h, q, w, m, o: [float("nan")] * 5), "chances"),
    (each(lambda h, q, w, m, o: [h, q + 1.01, w, m, o]), "chances"),
    (each(lambda h, q, w, m, o: [h, q, w, m, -.01]), "chances"),
    (each(lambda h, q, w, m, o: [h + 13.1, q, w, m, o]), "hearts"),
    (each(lambda h, q, w, m, o: [0, q, w, m, o]), "hearts"),
    (each(lambda h, q, w, m, o: [h, 1 - q, w, m, o]), "queen"),
    (each(lambda h, q, w, m, o: [h, q, w, 1, o]), "moons"),
    (each(lambda h, q, w, m, o: [h, q, w, m, 1]), "moons"),
], ids=["nan", "over 1", "under 0", "too many hearts", "no hearts", "queen upside down", "my moon", "another's moon"])
def test_refuses_what_the_cards_rule_out(change, why):
    assert any(f": {why} " in s for s in refusals(PLAIN, change))


def test_a_sure_win_or_loss_is_certain():
    """A card's chance of taking the trick can be a half only if cards I can't see decide it."""
    for rows, me, hand, legal, plays, taken, lead, trick in PLAIN:
        unseen = set(range(52)) - set(plays) - set(hand)
        for i, k in enumerate(legal):
            wins_so_far = not trick or c.best(trick + [k]) == k
            open_still = wins_so_far and len(trick) < 3 and any(c.suit(u) == c.suit(k) and u > k for u in unseen)
            half = [r[:2] + [.5] + r[3:] if j == i else r for j, r in enumerate(rows)]
            assert len(refusals([(half, me, hand, legal, plays, taken, lead, trick)])) == (not open_still)


def test_what_the_others_took_counts():
    """The hearts they hold can't be mine, and one of them can't shoot the moon once I or two of them have points."""
    hearts = [case for case in PLAIN if any(c.suit(k) == c.HEARTS for s in range(4) if s != case[1] for k in case[5][s])]
    assert hearts and len(refusals(hearts, each(lambda h, q, w, m, o: [13, q, w, m, o]))) == len(hearts)
    for only_mine in (True, False):
        cases = [case for case in PLAIN if mine(case) == only_mine
                 and (sum(any(map(c.points, t)) for s, t in enumerate(case[5]) if s != case[1]) == (0 if only_mine else 2))]
        said = refusals(cases, each(lambda h, q, w, m, o: [h, q, w, m, .5]))
        assert cases and len(said) == len(cases) and all(": moons " in s for s in said)


@pytest.mark.parametrize("change, when", [
    (each(lambda h, q, w, m, o: [h, q, w, 0, o]), mine),
    (each(lambda h, q, w, m, o: [h, q, w, m / 2, o / 2]), mine),
    (each(lambda h, q, w, m, o: [h, q, w, m, 0]), lambda case: not mine(case)),
    (each(lambda h, q, w, m, o: [h, q, w, m / 2, o / 2]), lambda case: not mine(case)),
], ids=["mine, 0", "mine, halved", "another's, 0", "another's, halved"])
def test_a_moon_already_shot_is_certain(change, when):
    cases = [case for case in STRONG if shot(case) and when(case)]
    said = refusals(cases, change)
    assert cases and len(said) == len(cases)
    assert all("a moon already shot" in s for s in said)


def test_the_trick_i_finish_counts():
    """Playing last, the hearts and the queen on the table are settled too."""
    for what, why in ((lambda k: c.suit(k) == c.HEARTS, "hearts"), (lambda k: k == c.QUEEN, "queen")):
        cases = [case for case in PLAIN if last(case) and any(map(what, case[-1])) and not any(what(k) for t in case[5] for k in t)]
        said = refusals(cases, each(lambda h, q, w, m, o: [13 * (1 - w), 1 - w, w, 0, 0]))
        assert cases and any(f": {why} " in s for s in said)


def test_my_own_card_counts_in_the_trick_i_finish():
    """Each row here is right but for leaving out the heart or the queen I play, whoever takes it."""
    seen = set()
    for rows, me, hand, legal, plays, taken, lead, trick in filter(last, PLAIN):
        table = sum(c.suit(k) == c.HEARTS for k in trick)
        others = sum(c.suit(k) == c.HEARTS for s in range(4) if s != me for k in taken[s])
        mine = sum(c.suit(k) == c.HEARTS for k in taken[me])
        for i, k in enumerate(legal):
            if not c.points(k):
                continue
            wins, (h, q, *rest) = c.best(trick + [k]) == k, rows[i]
            if k == c.QUEEN:
                why, row = "queen", [h, 1 - wins, *rest]
            else:
                why, row = "hearts", [mine + table if wins else 13 - others - table, q, *rest]
            said = refusals([(rows[:i] + [row] + rows[i + 1:], me, hand, legal, plays, taken, lead, trick)])
            assert len(said) == 1 and f": {why} " in said[0]
            seen.add((why, wins))
    assert len(seen) == 4


def test_refuses_numbers_past_the_legal_cards():
    rows, *rest = next(case for case in PLAIN if len(case[3]) < 13)
    with pytest.raises(SystemExit, match="past the legal cards"):
        c.check_chances(rows[:-1] + [[0, 0, 0, 0, .5]], *rest, "here:")


def test_a_whole_decision_has_its_labels_checked():
    class Input:  # the net's input isn't what this is about, so any will do
        def __getitem__(self, _):
            return ANY

    rows, me, hand, legal, plays, _, lead, trick = next(case for case in PLAIN if last(case))
    leader = next(s for s in range(4) if (c.replay(plays, s)[5] + 3) % 4 == me)
    start = sorted(hand + c.replay(plays, leader)[0][me])
    full = lambda cards, n: cards + [255] * (n - len(cards))
    d = {"deal": 0, "seat": me, "leader": leader, "hand": start, "passed": [255] * 3, "received": [255] * 3, "pass_dir": 3,
         "legal": full(legal, 13), "plays": full(plays, 52), "chances": rows}
    c.check_decision(d, Input(), {"passing": "none"})
    d["chances"] = [[h, q, 1 - w, m, o] for h, q, w, m, o in rows[:len(legal)]] + rows[len(legal):]
    with pytest.raises(SystemExit, match="who wins the trick"):
        c.check_decision(d, Input(), {"passing": "none"})
