"""Reading the files, and the answers worked out from them."""
import numpy as np
import pytest
import torch
from make import legal_row, row, tally, toy, write

from trainer import data

# Each card's ten worlds, and by hand: hearts / 13, wins the trick, my moon, another's moon, the queen; the edge.
# A world's edge is the other three's average less mine: (26 - 4 * points) / 3, and with a moon 26 or -26 / 3.
CARDS = {
    "a few hearts": (tally(win=6, queen=0, p3=10), [3 / 13, .6, 0, 0, 0], 14 / 3),
    "the queen alone": (tally(win=10, queen=10, p13=10), [0, 1, 0, 0, 1], -26 / 3),
    "my moon": (tally(win=10, queen=10, moon=10), [1, 1, 1, 0, 1], 26),
    "another's moon": (tally(win=0, queen=0, other=10), [0, 0, 0, 1, 0], -26 / 3),
    # 102 points in ten worlds and the queen in five of them: 10.2 - 6.5 = 3.7 hearts
    "some of each": (tally(win=6, queen=5, p3=4, p16=4, moon=1, other=1), [3.7 / 13, .6, .1, .1, .5], -4.4 / 3),
}
COUNTS, ANSWERS, EDGES = ([card[k] for card in CARDS.values()] for k in range(3))
# The same outcomes in version 2's order: hearts, the queen, wins the trick, my moon, another's moon.
CHANCES = [[3, 0, .6, 0, 0], [0, 1, 1, 0, 0], [13, 1, 1, 1, 0], [0, 0, 0, 0, 1], [3.7, .5, .6, .1, .1]]
LEGAL = legal_row(3, 10, 30, 31, 49)


def near(got, want):
    np.testing.assert_allclose(np.asarray(got), np.asarray(want, np.float32), atol=2e-6)


def test_version_1_targets(tmp_path):
    """The second row has the cards the other way round: its first one saw another's moon, which is a world too."""
    write(tmp_path, "val", [LEGAL] * 2, [7, 7], counts=[row(*c, width=30, dtype=np.uint16) for c in (COUNTS, COUNTS[::-1])])
    _, legal, y, edge, deal = data.load(f"{tmp_path}/val")
    near(y[0, :5], ANSWERS)
    near(edge[0, :5], EDGES)
    near(y[1, :5], ANSWERS[::-1])
    near(edge[1, :5], EDGES[::-1])
    assert not y[:, 5:].any() and legal[0].tolist() == LEGAL and deal.tolist() == [7, 7]


def test_version_1_points_already_taken(tmp_path):
    """With 5 points taken, the worlds end with 5 or more. The answers are for the whole hand, those 5 included."""
    x = np.zeros((1, 525))
    x[0, 520] = 5 * 9
    counts = [row(tally(win=3, queen=0, p5=5, p7=5), tally(win=8, queen=2, p6=8, p19=2), width=30, dtype=np.uint16)]
    write(tmp_path, "val", [legal_row(1, 2)], [0], x, counts=counts)
    x, _, y, edge, _ = data.load(f"{tmp_path}/val")
    near(y[0, :2], [[6 / 13, .3, 0, 0, 0], [6 / 13, .8, 0, 0, .2]])
    near(edge[0, :2], [2 / 3, (26 - 4 * 8.6) / 3])
    assert x[0, 520] == 45


def test_version_2_targets(tmp_path):
    write(tmp_path, "val", [LEGAL], [7], chances=[row(*CHANCES, width=5, dtype=np.float32)])
    _, legal, y, edge, deal = data.load(f"{tmp_path}/val")
    near(y[0, :5], ANSWERS)
    near(edge[0, :5], EDGES)
    assert not y[0, 5:].any() and legal[0].tolist() == LEGAL and deal.tolist() == [7]


def test_both_versions_give_the_same_targets(tmp_path):
    """Random worlds, tallied as version 1 and averaged as version 2."""
    rng = np.random.default_rng(5)
    counts, chances = np.zeros((4, 13, 30), np.uint16), np.zeros((4, 13, 5), np.float32)
    for i in range(4):
        for card in range(13):
            for _ in range(50):
                moon, other, win = rng.random() < .1, rng.random() < .1, rng.random() < .4
                other = other and not moon
                hearts, queen = (13, 1) if moon else (0, 0) if other else (rng.integers(13), rng.integers(2))
                counts[i, card, 26 if moon else 27 if other else hearts + 13 * queen] += 1
                counts[i, card, 28] += win
                counts[i, card, 29] += queen
                chances[i, card] += np.array([hearts, queen, win, moon, other]) / 50
    write(tmp_path, "one", [list(range(13))] * 4, range(4), counts=counts)
    write(tmp_path, "two", [list(range(13))] * 4, range(4), chances=chances)
    one, two = data.load(f"{tmp_path}/one"), data.load(f"{tmp_path}/two")
    near(one[2], two[2])
    np.testing.assert_allclose(one[3], two[3], atol=1e-4)
    assert one[3].std() > 1


@pytest.mark.parametrize("version", [1, 2])
def test_long_files_are_read_a_part_at_a_time(tmp_path, monkeypatch, version):
    if version == 1:
        counts = [row(*np.roll(COUNTS, i, 0), width=30, dtype=np.uint16) for i in range(50)]
        write(tmp_path, "val", [LEGAL] * 50, range(50), counts=counts)
    else:
        toy(tmp_path, "val", 50, 0, 1)
    whole = data.load(f"{tmp_path}/val")
    monkeypatch.setattr(data, "ROWS", 7)
    for a, b in zip(whole, data.load(f"{tmp_path}/val")):
        assert torch.equal(a, b)


@pytest.mark.parametrize("column, value, message", [
    (0, np.nan, "missing or below 0"), (3, np.nan, "missing or below 0"), (2, np.inf, "missing or below 0"),
    (0, -.01, "missing or below 0"), (4, -.01, "missing or below 0"),
    (0, 13.1, "too large"), (1, 1.1, "too large"), (2, 1.1, "too large"), (3, 1.1, "too large"), (4, 1.1, "too large")])
def test_version_2_refuses_a_bad_number_on_a_legal_card(tmp_path, column, value, message):
    chances = row(*CHANCES, width=5, dtype=np.float32)
    chances[4, column] = value
    write(tmp_path, "val", [LEGAL], [7], chances=[chances])
    with pytest.raises(ValueError, match=message):
        data.load(f"{tmp_path}/val")


@pytest.mark.parametrize("junk", [np.nan, np.inf, -5, 99])
def test_version_2_ignores_junk_on_an_illegal_card(tmp_path, junk):
    chances = row(*CHANCES, width=5, dtype=np.float32)
    chances[5:] = junk
    write(tmp_path, "val", [LEGAL], [7], chances=[chances])
    _, _, y, edge, _ = data.load(f"{tmp_path}/val")
    near(y[0, :5], ANSWERS)
    near(edge[0, :5], EDGES)
    assert not y[0, 5:].any() and torch.isfinite(edge).all()


def test_version_2_rounding_just_over_1_counts_as_1(tmp_path):
    write(tmp_path, "val", [legal_row(3, 4)], [7], chances=[row([0, 1.0005, 1.0005, 0, 0], [13, 1, 1, 1.0005, 0], width=5, dtype=np.float32)])
    y = data.load(f"{tmp_path}/val")[2]
    assert y[0, :, 1:].max() == 1


def numbered(folder, name, deals, version, mark):
    """Three rows a deal, with `mark` in the input to know the file by."""
    deal = np.repeat(list(deals), 3)
    x = np.full((len(deal), 525), mark)
    kind = {1: {"counts": [row(*COUNTS, width=30, dtype=np.uint16)] * len(deal)},
            2: {"chances": [row(*CHANCES, width=5, dtype=np.float32)] * len(deal)}}[version]
    write(folder, name, [LEGAL] * len(deal), deal, x, **kind)


def test_a_folder_may_mix_both_versions(tmp_path):
    numbered(tmp_path, "train0", range(0, 4), 1, 10)
    numbered(tmp_path, "train1", range(4, 9), 2, 11)
    numbered(tmp_path, "val", [800], 2, 12)
    numbered(tmp_path, "test", [900], 1, 13)
    train, val, test = data.load_folder(str(tmp_path), 100)
    assert train[4].tolist() == np.repeat(range(9), 3).tolist()
    assert train[0][:, 0].tolist() == [10] * 12 + [11] * 15
    for part in (train, val, test):
        for y, edge, legal in zip(part[2], part[3], part[1]):
            near(y[:5], ANSWERS)
            near(edge[:5], EDGES)
            assert legal.tolist() == LEGAL
    assert val[0][0, 0] == 12 and test[0][0, 0] == 13


def test_deals_is_a_ceiling(tmp_path):
    for k, version in enumerate((1, 2, 1)):
        numbered(tmp_path, f"train{k}", range(4 * k, 4 * k + 4), version, 10 + k)
    (tmp_path / "train2.input.safetensors").unlink()    # so the run fails if it reads this file at all
    x, legal, y, edge, deal = data.load_train(str(tmp_path), 6)
    assert deal.tolist() == np.repeat(range(6), 3).tolist()
    assert x[:, 0].tolist() == [10] * 12 + [11] * 6
    assert len(x) == len(legal) == len(y) == len(edge) == 18


def test_deals_keeps_each_input_with_its_own_row(tmp_path):
    """Every row is different, in its input and in its answers."""
    rows = np.arange(30)
    x = np.repeat(rows[:, None], 525, 1)
    chances = [row([k / 10, 0, 0, 0, 0], width=5, dtype=np.float32) for k in rows]
    write(tmp_path, "train0", [legal_row(k) for k in rows], rows // 3, x, chances=chances)
    x, legal, y, _, deal = data.load_train(str(tmp_path), 6)
    assert x[:, 0].tolist() == x[:, 524].tolist() == legal[:, 0].tolist() == list(range(18))
    near(y[:, 0, 0], np.arange(18) / 130)
    assert deal.tolist() == np.repeat(range(6), 3).tolist()


def test_deals_does_not_cut_validation_or_test(tmp_path):
    numbered(tmp_path, "train0", range(5), 1, 10)
    numbered(tmp_path, "val", range(800, 803), 1, 12)
    numbered(tmp_path, "test", range(900, 902), 1, 13)
    train, val, test = data.load_folder(str(tmp_path), 2)
    assert [len(part[0]) for part in (train, val, test)] == [6, 9, 6]


@pytest.mark.parametrize("train, val, test, names", [
    (range(0, 5), [4, 800], [900], "4 is in both training and validation"),
    (range(0, 5), [800], [3, 900], "3 is in both training and test"),
    (range(0, 5), [800, 801], [801, 900], "801 is in both validation and test")])
def test_a_shared_deal_stops_the_run(tmp_path, train, val, test, names):
    for name, deals in (("train0", train), ("val", val), ("test", test)):
        numbered(tmp_path, name, deals, 1, 0)
    with pytest.raises(ValueError, match=names):
        data.load_folder(str(tmp_path), 100)


def test_no_deal_under_the_ceiling_stops_the_run(tmp_path):
    toy(tmp_path, "train0", 20, 160000, 1)
    with pytest.raises(ValueError, match="no training deal numbered below 40000"):
        data.load_train(str(tmp_path), 40000)


@pytest.mark.parametrize("rows", [10, 30])
def test_an_input_file_of_another_length_stops_the_run(tmp_path, rows):
    toy(tmp_path, "train0", 20, 0, 1)
    toy(tmp_path, "other", rows, 0, 2)
    (tmp_path / "other.input.safetensors").rename(tmp_path / "train0.input.safetensors")
    with pytest.raises(ValueError, match=f"{rows} decisions in its input file and 20 in its facts file"):
        data.load_train(str(tmp_path), 40000)
