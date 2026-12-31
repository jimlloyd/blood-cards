# Task: save Hearts decisions as training data

You're adding to a card-game library written in Blood. It has a Hearts player that chooses by running simulations, and next we want a neural net that learns from it. Add a command that plays Hearts deals and saves every decision: what the player knew, and what the simulations found for each legal card. Torch reads the files.

First read, in `src/`: `sim/simulating_player.blood`, `hearts/state.blood`, `hearts/policy.blood`, `deal/undetermined.blood`, `contest/contest.blood` and `cli/main.blood`. Use the standard library: `blood guide std` lists it, and `blood show std.sys.Fs` shows how to write part of a file.

A card is saved as its index, 0 to 51 (`Card.index`), and a seat as 0 to 3 (`Seat.to_u8`). A row of cards with room to spare ends in 255s. "Left" is `seat.next()`, "across" is `seat.partner()` and "right" is `seat.prev()`.

## What must be true when you're done

**1. One piece of code runs the simulations.** In `src/sim/simulating_player.blood`:

```
@derive(Eq)
pub struct Outcomes {
    pub worlds: u64                // how many worlds each card was played in
    pub margins: [i64; 13]         // the sum simulated_play compares today
    pub counts: [[u64; 30]; 13]
}
pub fn simulated_outcomes(
    view: cards.hearts.HeartsView, legal: cards.core.CardSet, worlds: u64, playout: PolicyKind,
    mut rng: cards.rng.Xoshiro256,
) -> Outcomes
pub fn Outcomes.best(o: Outcomes, legal: cards.core.CardSet) -> cards.core.Card
```

- `playout` says who finishes each hand, in all four seats. `PolicyKind` is already in `sim/runner.blood`.
- One row for each legal card, lowest first. Unused rows are 0.
- In `counts`, columns 0 to 26 are how many worlds ended with me having taken that many points, so 26 is my own moon. Column 27 is someone else shooting the moon, and those are **not** counted in 0 to 26. Column 28 is me winning this trick. Column 29 is me ending the hand with the queen of spades among the cards I took, whenever I took it, so a net can learn the hearts and the queen apart.
- With `.Heuristic` it does just what `simulated_play` does today, draw for draw. `simulated_play` calls it that way and changes no answer, for any rules and any number of worlds. Keep its margins: with the jack of diamonds rule, the counts alone can't give its answer.
- With `.Random`, `play_hand_random` finishes each hand. **It always samples `worlds` times, however few arrangements there are**, since the same one can now end differently. For each world: `space.sample`, then `view.world`, then one `next_u64`, all from `rng`. Each legal card is played in that world with a new `Xoshiro256.from_seed` of that number for its playout. So every card meets the same world with the same luck.
- If nothing is possible or `worlds` is 0, `worlds` and the rest are 0. A net's playouts will come later. Don't build a third now.
- `best` is the card with the highest margin, the lowest card on a tie.

**2. Exact chances.** In `cards.deal`:

```
pub fn UndeterminedSpace.holder_counts(space: UndeterminedSpace) -> [[u64; 3]; 52]
```

For each card, how many of the space's arrangements give it to each opponent, in the space's order. A known card, such as one I passed, counts all of them for the player who has it. A card no opponent can hold is 0 for all three, and so is every card if nothing is possible. Don't list or sample the arrangements: there can be about 2^57.

**3. The net's input comes from a view.** In a new namespace, `cards.data`, in `src/data/`:

```
pub fn net_input(view: cards.hearts.HeartsView, legal: cards.core.CardSet) -> [u8; 525]
```

A player that uses the net will call this too. Card `c` has the 10 numbers from `c * 10`:

| Column | What it says |
|:--|:--|
| 0 | legal now |
| 1 | in my hand |
| 2, 3, 4 | the chance that left, across, right holds it, 0 to 255 |
| 5, 6, 7 | played to this trick by left, across, right |
| 8 | winning this trick so far |
| 9 | its points, until the trick it's in has been taken: a heart 20, the queen of spades 255, others 0 |

Columns 0, 1 and 5 to 8 are 255 for yes. 520 to 523 are the points taken so far by me, left, across and right, times 9. 524 is 255 if hearts are broken.

A chance is `255 * n / total`, from point 2's counts, rounded to the nearest whole number, **and an exact half goes up**: 1 in 2 is 127.5, so 128. Halves are common, and floating point gets some wrong, so use whole numbers. `255 * n` can pass 64 bits.

**4. A deal belongs to its number.**

```
@derive(Copy, Eq, Show)
pub enum Passing { None, Rotate }

@derive(Copy, Eq, Show)
pub struct DataConfig {
    pub seed: u64 = 1
    pub first_deal: u64 = 0    // plays deals first_deal .. first_deal + deals
    pub deals: u64 = 1000
    pub worlds: u64 = 100
    pub passing: Passing = .None
    pub playout: cards.sim.PolicyKind = .Heuristic
}

pub fn play_deal(cfg: DataConfig, deal_no: u64) -> Vec<Decision>
```

All the chance in deal `k` comes from one generator, `Xoshiro256.from_stream(seed, 4294967296 + k)`. So any split of a range gives the same decisions, and no training deal is a contest deal: the contest's deal `k` is stream `k` of its seed. Use the standard rules. First `Deal4.random_fast`. With `.None` there's no pass (`.Hold`). With `.Rotate` the direction is `PassDirection.for_hand(k % 4)`: left, right, across, none. Each player passes what `heuristic_pass` says, or with `.Random` playouts, seats 0 to 3 in turn draw `random_pass`.

**5. Which decisions are saved, and how the deal goes on.** On every turn, in this order, with that one generator:

1. Draw `below_u64(10)`, even when only one card is legal.
2. If two or more cards are legal, run `simulated_outcomes` with the config's playout and save the decision. A turn with one legal card isn't saved.
3. Play a card. On a draw of 5 to 9 it's the best simulated card, on 1 to 4 `heuristic_play`'s, and on 0 `random_play`'s, drawn now. **With `.Random` playouts, 0 to 4 are all `random_play`'s**: that data must owe nothing to the heuristic player. With one legal card, it's that card.

```
@derive(Eq)
pub struct Decision {
    pub deal: u64
    pub leader: cards.core.Seat         // who led the first trick
    pub hand: cards.core.CardSet        // the 13 cards the player held when play started
    pub plays: cards.core.CardList      // played before this decision, in order
    pub view: cards.hearts.HeartsView
    pub legal: cards.core.CardSet
    pub counts: [[u16; 30]; 13]
}
```

After a pass, `hand` has the cards received and not the cards passed.

**6. Two files.**

```
pub fn write_data(cfg: DataConfig, facts_path: str, input_path: str) -> u64
    needs { std.sys.Fs, std.tasks.Tasks } fails { BadConfig, std.sys.IoError }
```

It returns N, the number of decisions. Rows go by deal, then in order of play, and row `i` is the same decision in both files. The input file has one tensor, `input`, U8, N × 525. The facts file has these, in this order:

| Tensor | Type | Shape | What it holds |
|:--|:--|:--|:--|
| `counts` | U16 | N × 13 × 30 | as in point 1 |
| `deal` | U32 | N | the deal's number |
| `seat` | U8 | N | whose decision it is |
| `leader` | U8 | N | who led the first trick |
| `hand` | U8 | N × 13 | as in point 5, lowest first |
| `passed` | U8 | N × 3 | the cards this player passed, lowest first; 255s if there was no pass |
| `received` | U8 | N × 3 | the cards this player was passed, the same way |
| `pass_dir` | U8 | N | 0 left, 1 right, 2 across, 3 none |
| `legal` | U8 | N × 13 | the legal cards, lowest first: the rows of `counts` |
| `plays` | U8 | N × 52 | the cards played so far, in order |

**7. The files are [safetensors](https://github.com/huggingface/safetensors#format).** The header's length in 8 bytes, a JSON header, then the numbers, all little-endian.

- The header starts with `{` and may end in spaces. Its length is a multiple of 8.
- `data_offsets` count from the end of the header, with no gaps. Each tensor starts on a multiple of its number's size. The order above does that for any N.
- `__metadata__` comes first and is the same in both files. Every value is a string: `format` (`blood-cards-hearts`), `version` (`1`), `seed`, `first_deal`, `deals`, `worlds`, `passing` (`none` or `rotate`), `playout` (`heuristic` or `random`), in this order.
- The same config writes the same bytes, on any number of threads.

**8. It doesn't hold the files in memory.** 10,000 deals make about 400,000 decisions and 560 MB. Play them in parallel, a batch at a time, and write `counts` and `input` as you go. The other tensors are 91 bytes a decision and can wait in memory. N isn't known until the end, so leave room for the header and write it last. Then a file cut short won't load. 10,000 deals must peak under 200 MB.

**9. A way to run it.**

```
--mode data --out PREFIX [--trials DEALS] [--first-deal K] [--seed S] [--worlds W] [--passing none|rotate]
    [--playout heuristic|random]
```

It writes `PREFIX.facts.safetensors` and `PREFIX.input.safetensors`, and prints how many decisions it saved and where. The defaults are `--first-deal 0`, `--worlds 100`, `--passing none` and `--playout heuristic`; `--trials` and `--seed` keep theirs. Update the help.

```
pub struct BadConfig { pub msg: str }                         // @derive(Eq, Show), in cards.data
pub fn DataConfig.check(cfg: DataConfig) fails { BadConfig }
priv fn data_config(opts: CliOpts) -> cards.data.DataConfig   // in cards.cli
```

`check` refuses `worlds` outside 1 to 65535 (all that U16 can count), no deals, and any deal number past 4294967295 (all that U32 can hold), whatever 64-bit numbers it's given. Its message gives the limit. `write_data` calls it before it opens a file, and so does `parse_args`. A bad or missing option is an error message and exit code 2, like the others, and so is `--game spades`. A file that can't be written is a message with its path, and exit code 1.

## What to leave alone

- No training, no nets, no choosing what to pass, nothing for Spades. Those come later.
- Don't change the rules, the scoring, the built-in players, `src/sim/runner.blood` or the contest.
- Don't change `blood-lint.json` or `package.blood`, and don't silence a lint finding in the code. Fix what it points at.
- Don't change existing tests.
- No comments that cite this task or a review, and none that say what the next line does.

## Tests to add

Add these six files as they are. All existing tests must still pass, and `blood check` and `blood lint` must be clean. We have more tests that aren't shown here, on the same nine points.

The last one uses no Blood code. Build with `blood build --release -o cards`, then run this. It must print two lines that start with `ok`:

```
./cards --mode data --out /tmp/a --trials 300 --seed 5
./cards --mode data --out /tmp/b --trials 300 --seed 5 --first-deal 300 --passing rotate --playout random
uv run --with torch --with safetensors --with numpy python tools/check_training_data.py /tmp/a /tmp/b
```

`src/deal/holder_counts_tests.blood`:

```
namespace cards.deal

test "holder counts: a whole deal unseen, and an impossible one" {
    let full = cards.core.CardSet.full_deck()
    let empty = cards.core.CardSet.empty()
    let known = cards.core.CardSet.singleton(cards.core.QUEEN_OF_SPADES)
    let pool = full.difference(cards.core.CardSet.of_suit(.Diamonds)).difference(known)
    let space = UndeterminedSpace.build(pool, [empty, known, empty], [13, 13, 13], [full.difference(cards.core.CardSet.of_suit(.Hearts)), full, full])
    let total = space.count_u64()
    let counts = space.holder_counts()
    let held: [u64; 3] = [0; 3]
    for id in 0..52u64 {
        for k in 0..3u64 { held[k] += counts[id][k] }
        let mine = id / 13 == 1
        assert counts[id][0] + counts[id][1] + counts[id][2] == (if mine { 0 } else { total })
    }
    assert held == [13 * total, 13 * total, 13 * total]
    assert counts[cards.core.QUEEN_OF_SPADES.index_u64()] == [0, total, 0]
    let none = UndeterminedSpace.build(pool, [empty; 3], [13, 13, 13], [full; 3])
    assert none.holder_counts() == [[0; 3]; 52]
}
```

`src/sim/outcomes_tests.blood`:

```
namespace cards.sim

/// The worlds a decision should be simulated in, and each one's luck if the playout has any.
priv fn worlds_for(view: cards.hearts.HeartsView, n: u64, playout: PolicyKind, mut rng: cards.rng.Xoshiro256) -> (Vec<cards.hearts.HeartsState>, Vec<u64>) {
    let space = view.undetermined_space()
    let total = space.count_u64()
    let worlds: Vec<cards.hearts.HeartsState> = []
    let luck: Vec<u64> = []
    if playout == .Heuristic && total <= n {
        for id in 0..total { worlds.push(view.world(space.unrank_u64_unchecked(id), mut rng)) }
        return (worlds, luck)
    }
    for _ in 0..n {
        let (hands, _) = space.sample(mut rng)
        worlds.push(view.world(hands, mut rng))
        if playout == .Random { luck.push(rng.next_u64()) }
    }
    (worlds, luck)
}

/// The counts, told from the final scores.
priv fn counts_over(worlds: Vec<cards.hearts.HeartsState>, luck: Vec<u64>, me: cards.core.Seat) -> [[u64; 30]; 13] {
    let out: [[u64; 30]; 13] = [[0; 30]; 13]
    let scan = worlds[0].legal_moves()
    let row: u64 = 0
    while scan.pop_lowest() is .Some(card) {
        for i in 0..worlds.len() {
            let game = worlds[i].clone()
            game.apply_play_legal(card)
            let s = if luck.is_empty() {
                cards.hearts.play_hand_heuristic(mut game)
            } else {
                cards.hearts.play_hand_random(mut game, mut cards.rng.Xoshiro256.from_seed(luck[i]))
            }
            if game.taken_by[me.index()].contains(card) { out[row][28] += 1 }
            if game.taken_by[me.index()].contains(cards.core.QUEEN_OF_SPADES) { out[row][29] += 1 }
            let mine: u64 = s[me.index()].to_u64()
            let moon = s[0] + s[1] + s[2] + s[3] == 78
            out[row][if !moon { mine } else if mine == 0 { 26 } else { 27 }] += 1
        }
        row += 1
    }
    out
}

/// The best card by the counts alone.
priv fn best_by_counts(counts: [[u64; 30]; 13], legal: cards.core.CardSet) -> cards.core.Card {
    let scan = legal
    let best = cards.core.TWO_OF_CLUBS
    let best_total: i64 = -1_000_000_000
    let row: u64 = 0
    while scan.pop_lowest() is .Some(card) {
        let total: i64 = 78 * counts[row][26].to_i64() - 26 * counts[row][27].to_i64()
        for p in 0..26u64 { total += (26 - 4 * p.to_i64()) * counts[row][p].to_i64() }
        if total > best_total {
            best = card
            best_total = total
        }
        row += 1
    }
    best
}

test "outcomes: worlds are counted by points, moons and tricks" {
    let seen: [u64; 30] = [0; 30]
    let few: u64 = 0
    let differ: u64 = 0
    for seed in 0..300u64 {
        let st = hand_at(seed, (seed % 12).to_u8(), PASSES[seed % 4], cards.hearts.HeartsRules.standard())
        let legal = st.legal_moves()
        if legal.len() < 2 { continue }
        let me = st.current_seat()
        let view = st.observation(me)
        if view.undetermined_space().count_u64() < 20 { few += 1 }
        let before: [[u64; 30]; 13] = [[0; 30]; 13]
        for playout in [PolicyKind.Heuristic, PolicyKind.Random] {
            let rng = cards.rng.Xoshiro256.from_seed(seed + 900)
            let (worlds, luck) = worlds_for(view, 20, playout, mut rng)
            let want = counts_over(worlds, luck, me)
            let used = cards.rng.Xoshiro256.from_seed(seed + 900)
            let got = simulated_outcomes(view, legal, 20, playout, mut used)
            assert got.worlds == worlds.len()
            assert got.counts == want
            assert used == rng
            assert got.best(legal) == best_by_counts(want, legal)
            if playout == .Heuristic {
                let best = best_over(worlds, me.index(), false)
                assert got.best(legal) == best
                assert simulated_play(view, legal, 20, mut cards.rng.Xoshiro256.from_seed(seed + 900)) == best
            } else if want != before { differ += 1 }
            before = want
            for row in want { for col in 0..30u64 { seen[col] += row[col] } }
        }
    }
    assert few > 5 && differ > 100
    assert seen[0] > 0 && seen[13] > 0 && seen[26] > 0 && seen[27] > 0 && seen[28] > 0 && seen[29] > 0
}

test "outcomes: the player still scores by the rules it is given" {
    let odd: u64 = 0
    let rules = cards.hearts.HeartsRules { jack_of_diamonds: true, moon_scoring: .SubtractFromShooter }
    for seed in 0..120u64 {
        let st = hand_at(seed, (seed % 6).to_u8(), PASSES[seed % 4], rules)
        let legal = st.legal_moves()
        if legal.len() < 2 { continue }
        let me = st.current_seat()
        let view = st.observation(me)
        let (worlds, _) = worlds_for(view, 6, .Heuristic, mut cards.rng.Xoshiro256.from_seed(seed))
        let want = best_over(worlds, me.index(), false)
        assert simulated_play(view, legal, 6, mut cards.rng.Xoshiro256.from_seed(seed)) == want
        let got = simulated_outcomes(view, legal, 6, .Heuristic, mut cards.rng.Xoshiro256.from_seed(seed))
        if best_by_counts(got.counts, legal) != want { odd += 1 }
    }
    assert odd > 0
}

test "outcomes: more simulations than 16 bits can count" {
    let st = hand_at(133, 8, .Hold, cards.hearts.HeartsRules.standard())
    let view = st.observation(st.current_seat())
    let legal = st.legal_moves()
    assert legal.len() >= 2
    assert view.undetermined_space().count_u64() > 66_000
    let got = simulated_outcomes(view, legal, 66_000, .Heuristic, mut cards.rng.Xoshiro256.from_seed(1))
    assert got.counts[0][0] == 66_000
}
```

`src/data/net_input_tests.blood`:

```
namespace cards.data

/// 255 * n / total to the nearest whole number, a half going up, by adding and taking away.
priv fn rounded(n: u64, total: u64) -> (u8, bool) {
    let q: u8 = 0
    let r: u64 = total
    for _ in 0..510u64 {
        r += n
        if r >= 2 * total {
            r -= 2 * total
            q += 1
        }
    }
    (q, r == 0)
}

/// The input column by column, with chances from `held`: how many of `total` arrangements give each
/// card to the left, across and right.
priv fn table_input(v: cards.hearts.HeartsView, legal: cards.core.CardSet, held: [[u64; 3]; 52], total: u64) -> [u8; 525] {
    let x: [u8; 525] = [0; 525]
    let me = v.seat.index()
    for id in 0..52u64 {
        let c = cards.core.Card.from_index_unchecked(id.to_u8())
        if legal.contains(c) { x[id * 10] = 255 }
        if v.hand.contains(c) { x[id * 10 + 1] = 255 }
        for k in 0..3u64 {
            let (chance, _) = rounded(held[id][k], total)
            x[id * 10 + 2 + k] = chance
        }
        let gone = false
        for s in 0..4u64 { if v.taken_by[s].contains(c) { gone = true } }
        if !gone && c.suit() == .Hearts { x[id * 10 + 9] = 20 }
        if !gone && id == 49 { x[id * 10 + 9] = 255 }
    }
    for i in 0..v.trick.count.to_u64() {
        let from_me = (v.trick.leader.index() + i + 4 - me) % 4
        x[v.trick.cards[i].to_u64() * 10 + 4 + from_me] = 255
    }
    if v.trick.count > 0 { x[v.trick.winning_card.to_u64() * 10 + 8] = 255 }
    for k in 0..4u64 { x[520 + k] = v.points_taken[(me + k) % 4] * 9 }
    if v.hearts_broken { x[524] = 255 }
    x
}

test "net input: every column, with the chances from a list of the arrangements when there are few" {
    let halves: u64 = 0
    let listed: u64 = 0
    let passed: u64 = 0
    let deals: Vec<u64> = [435, 763, 1111, 1123]    // floating point gets a half wrong in each
    for k in 300..324u64 { deals.push(k) }
    for deal_no in deals {
        for d in play_deal(DataConfig { seed: 35, worlds: 1, passing: .Rotate }, deal_no) {
            let space = d.view.undetermined_space()
            let total = space.count_u64()
            let held = space.holder_counts()
            if total < 2000 {
                let counted: [[u64; 3]; 52] = [[0; 3]; 52]
                for id in 0..total {
                    let hands = space.unrank_u64_unchecked(id)
                    for k in 0..3u64 {
                        while hands[k].pop_lowest() is .Some(c) { counted[c.index_u64()][k] += 1 }
                    }
                }
                assert held == counted
                listed += 1
            }
            let x = net_input(d.view, d.legal)
            assert x == table_input(d.view, d.legal, held, total)
            for row in held {
                for n in row {
                    let (_, half) = rounded(n, total)
                    if half { halves += 1 }
                }
            }
            let mine = d.view.passed_by_me.difference(d.view.played)
            while mine.pop_lowest() is .Some(c) {
                assert x[c.index_u64() * 10 + [2u64, 4, 3][deal_no % 4]] == 255
                passed += 1
            }
        }
    }
    assert halves > 100 && listed > 100 && passed > 100
}
```

`src/data/training_data_tests.blood`:

```
namespace cards.data

const NAMES: [str; 10] = ["counts", "deal", "seat", "leader", "hand", "passed", "received", "pass_dir", "legal", "plays"]
const TYPES: [str; 10] = ["U16", "U32", "U8", "U8", "U8", "U8", "U8", "U8", "U8", "U8"]
const SHAPES: [str; 10] = [",13,30", "", "", "", ",13", ",3", ",3", "", ",13", ",52"]
const WIDTHS: [u64; 10] = [780, 4, 1, 1, 13, 3, 3, 1, 13, 52]
const MODES: [(Passing, cards.sim.PolicyKind); 4] = [
    (.None, .Heuristic), (.Rotate, .Heuristic), (.None, .Random), (.Rotate, .Random),
]

test "data: a deal's decisions, against a replay from its own stream" {
    let picks: [u64; 6] = [0; 6]
    let dirs: [cards.hearts.PassDirection; 4] = [.Left, .Right, .Across, .Hold]
    let giver: [u64; 3] = [3, 1, 2]
    for (passing, playout) in MODES {
        let plain = playout == .Random
        for deal_no in 40..56u64 {
            let got = play_deal(DataConfig { seed: 31, worlds: 6, passing, playout }, deal_no)
            let at: u64 = 0
            let rng = cards.rng.Xoshiro256.from_stream(31, 4_294_967_296 + deal_no)
            let dealt = cards.deal.Deal4.random_fast(mut rng)
            let turn: u64 = if passing == .None { 3 } else { deal_no % 4 }
            let st = cards.hearts.HeartsState.from_deal(dealt, dirs[turn], cards.hearts.HeartsRules.standard())
            let out: [cards.core.CardSet; 4] = [cards.core.CardSet.empty(); 4]
            let into: [cards.core.CardSet; 4] = [cards.core.CardSet.empty(); 4]
            if turn < 3 {
                for s in 0..4u64 {
                    out[s] = if plain { cards.hearts.random_pass(dealt.hands[s], mut rng) } else { cards.hearts.heuristic_pass(dealt.hands[s]) }
                }
                for s in 0..4u64 { into[s] = out[(s + giver[turn]) % 4] }
                st.apply_passes_legal(out)
            }
            let leader = st.current_seat()
            let plays = cards.core.CardList.new()
            while !st.is_hand_over() {
                let seat = st.current_seat()
                let s = seat.index()
                let legal = st.legal_moves()
                let how = rng.below_u64(10)
                let card = cards.hearts.heuristic_play(st.observation(seat), legal)
                if legal.len() > 1 {
                    let d = got[at]
                    at += 1
                    assert d.deal == deal_no && d.leader == leader && d.plays == plays
                    assert d.view == st.observation(seat) && d.legal == legal
                    assert d.hand == dealt.hands[s].difference(out[s]).union(into[s])
                    assert d.view.passed_by_me == out[s] && d.view.passed_to_me == into[s]
                    let found = cards.sim.simulated_outcomes(st.observation(seat), legal, 6, playout, mut rng)
                    for n in 0..390u64 { assert d.counts[n / 30][n % 30].to_u64() == found.counts[n / 30][n % 30] }
                    if how > 4 { card = found.best(legal) }
                    picks[(if plain { 3 } else { 0 }) + (if how == 0 { 0 } else if how < 5 { 1 } else { 2 })] += 1
                }
                if how == 0 || (plain && how < 5) { card = cards.hearts.random_play(legal, mut rng) }
                plays.push(card)?
                st.apply_play_legal(card)
            }
            assert at == got.len()
        }
    }
    for i in 0..2u64 { assert picks[3 * i] > 50 && picks[3 * i + 1] > 200 && picks[3 * i + 2] > 300 }
}

priv fn header_of(file: Vec<u8>) -> std.json.Value fails { std.json.Bad } {
    let size: u64 = 0
    for i in 0..8u64 { size += file[i].to_u64() << (8 * i) }
    assert size % 8 == 0 && file[8] == '{'
    std.json.Value.parse_bytes(file[8..8 + size])?
}

/// Each tensor of a facts file, after checking its type, shape and place.
priv fn tensors(file: Vec<u8>, rows: u64) -> Vec<Vec<u8>> fails { std.json.Bad, std.NotFound } {
    let head = header_of(file)?
    assert head.len() == 11
    let base = file.len() - rows * 871
    let from: u64 = 0
    let out: Vec<Vec<u8>> = []
    for i in 0..10u64 {
        let end = from + WIDTHS[i] * rows
        assert head.get(NAMES[i])?.encode() == "{\"dtype\":\"${TYPES[i]}\",\"shape\":[${rows}${SHAPES[i]}],\"data_offsets\":[${from},${end}]}"
        out.push(file.slice(base + from, base + end))
        from = end
    }
    out
}

priv fn push_padded(mut to: Vec<u8>, set: cards.core.CardSet, width: u8) {
    for k in 0..width { to.push(if set.nth_card(k) is .Some(c) { c.index() } else { 255 }) }
}

test "data: both files hold what the decisions say, and follow the safetensors rules" {
    for (passing, playout) in [MODES[1], MODES[2]] {
        let cfg = DataConfig { seed: 34, first_deal: 4_294_967_292, deals: 4, worlds: 300, passing, playout }
        let want: Vec<Vec<u8>> = [Vec.new<u8>() for _ in 0..10u64]
        let want_x: Vec<u8> = []
        let rows: u64 = 0
        for deal_no in cfg.first_deal..cfg.first_deal + 4 {
            for d in play_deal(cfg, deal_no) {
                for row in d.counts { for n in row { want[0].push_u16_le(n) } }
                want[1].push_u32_le(deal_no.to_u32())
                want[2].push(d.view.seat.to_u8())
                want[3].push(d.leader.to_u8())
                push_padded(mut want[4], d.hand, 13)
                push_padded(mut want[5], d.view.passed_by_me, 3)
                push_padded(mut want[6], d.view.passed_to_me, 3)
                want[7].push(if passing == .None { 3 } else { (deal_no % 4).to_u8() })
                push_padded(mut want[8], d.legal, 13)
                for k in 0..52u8 { want[9].push(if d.plays.get(k) is .Some(c) { c.index() } else { 255 }) }
                for n in net_input(d.view, d.legal) { want_x.push(n) }
                rows += 1
            }
        }
        provide { std.sys.MemFs, std.tasks.PoolTasks } {
            assert write_data(cfg, "f", "x")? == rows
            let facts = std.sys.Fs.read("f")?
            let input = std.sys.Fs.read("x")?
            assert tensors(facts, rows)? == want
            assert input.slice(input.len() - 525 * rows, input.len()) == want_x
            let mode = if passing == .None { "none\",\"playout\":\"random" } else { "rotate\",\"playout\":\"heuristic" }
            let meta = "{\"format\":\"blood-cards-hearts\",\"version\":\"1\",\"seed\":\"34\",\"first_deal\":\"4294967292\",\"deals\":\"4\",\"worlds\":\"300\",\"passing\":\"${mode}\"}"
            assert header_of(facts)?.get("__metadata__")?.encode() == meta
            assert header_of(input)?.encode() == "{\"__metadata__\":${meta},\"input\":{\"dtype\":\"U8\",\"shape\":[${rows},525],\"data_offsets\":[0,${rows * 525}]}}"
        }
    }
}

test "data: threads, repeats and splits don't change a decision" {
    for playout in [cards.sim.PolicyKind.Heuristic, cards.sim.PolicyKind.Random] {
        let cfg = DataConfig { seed: 33, first_deal: 90, deals: 300, worlds: 1, passing: .Rotate, playout }
        let (facts, input) = provide { std.sys.MemFs, std.tasks.Tasks.Deterministic } {
            let _ = write_data(cfg, "f", "x")?
            (std.sys.Fs.read("f")?, std.sys.Fs.read("x")?)
        }
        provide { std.sys.MemFs, std.tasks.PoolTasks } {
            let rows = write_data(cfg, "f", "x")?
            assert std.sys.Fs.read("f")? == facts
            assert std.sys.Fs.read("x")? == input
            let n1 = write_data(DataConfig { deals: 7, ..cfg }, "f1", "x1")?
            let n2 = write_data(DataConfig { first_deal: 97, deals: 293, ..cfg }, "f2", "x2")?
            assert n1 + n2 == rows
            let joined = tensors(std.sys.Fs.read("f1")?, n1)?
            let more = tensors(std.sys.Fs.read("f2")?, n2)?
            for i in 0..10u64 { joined[i].append_copy(more[i]) }
            assert joined == tensors(facts, rows)?
        }
    }
}

test "data: a config that can't be saved is refused before any file is made" {
    let ok = DataConfig { deals: 1, worlds: 65_535, first_deal: 4_294_967_295 }
    assert (try ok.check()).is_ok()
    for bad in [
        DataConfig { worlds: 0, ..ok },
        DataConfig { worlds: 65_536, ..ok },
        DataConfig { deals: 0, ..ok },
        DataConfig { deals: 2, ..ok },
        DataConfig { first_deal: 4_294_967_296, ..ok },
        DataConfig { first_deal: 5, deals: 18_446_744_073_709_551_615, ..ok },
    ] {
        assert (try bad.check()).is_err()
        provide { std.sys.MemFs, std.tasks.PoolTasks } {
            let refused = { let _ = write_data(bad, "f", "x")?; false } catch {
                BadConfig { .. } => true
                std.sys.IoError { .. } => false
            }
            assert refused && !std.sys.Fs.exists("f")? && !std.sys.Fs.exists("x")?
        }
    }
}
```

`src/cli/data_args_tests.blood`:

```
namespace cards.cli

priv fn data_args(more: Vec<str>) -> Vec<str> {
    let args: Vec<str> = ["--mode", "data"]
    for a in more { args.push(a.clone()) }
    args
}

priv fn refusal(more: Vec<str>) -> str {
    let _ = parse_args(data_args(more)) catch { CliError { msg } => return msg }
    ""
}

test "data options: good ones reach the config" {
    let plain = data_config(parse_args(data_args(["--out", "d/a"]))?)
    assert plain == cards.data.DataConfig { seed: 42, first_deal: 0, deals: 10_000, worlds: 100, passing: .None, playout: .Heuristic }
    let full = data_config(parse_args(data_args([
        "--out", "d/a", "--passing", "rotate", "--playout", "random", "--worlds", "65535", "--trials", "3",
        "--first-deal", "4294967293", "--seed", "18446744073709551615",
    ]))?)
    assert full == cards.data.DataConfig {
        seed: 18_446_744_073_709_551_615, first_deal: 4_294_967_293, deals: 3, worlds: 65_535, passing: .Rotate, playout: .Random,
    }
}

test "data options: bad ones are named" {
    assert refusal([]).contains("--out")
    assert refusal(["--out", "a", "--game", "spades"]).contains("hearts")
    assert refusal(["--out", "a", "--passing", "left"]).contains("--passing")
    assert refusal(["--out", "a", "--playout", "net"]).contains("--playout")
    assert refusal(["--out", "a", "--worlds", "many"]).contains("--worlds")
    assert refusal(["--out", "a", "--first-deal", "-1"]).contains("--first-deal")
    assert refusal(["--out", "a", "--worlds", "65536"]).contains("65535")
}
```

`tools/check_training_data.py`:

```python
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
SIZE = {"U8": 1, "U16": 2, "U32": 4}
FACTS = {
    "counts": ("U16", [13, 30]), "deal": ("U32", []), "seat": ("U8", []), "leader": ("U8", []),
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
    need(list(meta) == META, path, "metadata", meta)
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

    n, worlds = sum(d["counts"][0][:28]), int(meta["worlds"])
    need(0 < n <= worlds and (n == worlds or meta["playout"] == "heuristic") and not any(map(any, d["counts"][len(legal):])),
         where, "simulations", n)
    for row in d["counts"][:len(legal)]:
        need(sum(row[:28]) == n and row[28] <= n and not any(row[:took[0]]), where, "counts", row)
        gone = [QUEEN in cs for cs in taken]
        need(sum(row[14:27]) <= row[29] <= sum(row[13:27]) and (not any(gone) or row[29] == n * gone[me]), where, "queen", row)
        need(not (row[27] and took[0]) and not (row[26] and any(took[1:])), where, "moons", row)


def check(prefix, sample):
    meta, facts = load(prefix + ".facts.safetensors", FACTS)
    meta_x, x = load(prefix + ".input.safetensors", {"input": ("U8", [525])})
    need(meta == meta_x and (meta["format"], meta["version"]) == ("blood-cards-hearts", "1"), prefix, meta, meta_x)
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
```
