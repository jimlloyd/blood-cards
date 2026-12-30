# Task: a fair contest between two players

You're adding to a card-game library written in Blood. It can play Hearts hands with one kind of player in all four seats. Add a contest: two kinds of player, a **candidate** and a **baseline**, play the same deals from every side, and we learn which is stronger and by how much.

Later the players will be neural nets. For now they're the simple ones below.

## What must be true when you're done

Everything here goes in a new namespace, `cards.contest`, in `src/contest/`. Hearts only, one hand at a time, no passing (`HeartsState.single_hand`).

**1. A player, and any player in any seat.**

```
@derive(Copy, Eq, Show)
pub enum Player {
    Heuristic              // cards.hearts.heuristic_play
    Random                 // cards.hearts.random_play
    Lowest                 // the lowest legal card, by CardSet.lowest
    Noisy { one_in: u64 }  // Heuristic, but one choice in `one_in`, at random, is Random's
}

pub fn Player.choose(
    p: Player,
    view: cards.hearts.HeartsView,
    legal: cards.core.CardSet,
    mut rng: cards.rng.Xoshiro256,
) -> cards.core.Card

pub fn play_hand(
    deal: cards.deal.Deal4,
    players: [Player; 4],
    chance_seed: u64,
    rules: cards.hearts.HeartsRules,
) -> [i16; 4]
```

A player gets its view and its legal cards, never the state.

**2. Chance belongs to the seat and the trick, not to the player.** For each choice, give the player a new generator: `Xoshiro256.from_stream(chance_seed, seat.index() * 13 + trick_no)`. So when one deal is played several times, a seat has the same luck each time, whoever sits in it. This is what makes two copies of one player come out exactly even.

**3. A deal belongs to its number.** Deal number `k` comes from `Xoshiro256.from_stream(seed, k)`: first `Deal4.random_fast`, then one `next_u64` for the deal's `chance_seed`. Every game of that deal uses the same `chance_seed`. So deal 700 is the same deal however the work is divided.

**4. An edge, counted in whole numbers.**

```
@derive(Copy, Eq, Show)
pub struct Edge {
    pub deals: u64 = 0
    pub unit: i64 = 1    // how many of these make one point a hand
    pub sum: i64 = 0
    pub sum_sq: i64 = 0
}

pub fn Edge.mean(e: Edge) -> f64        // sum / (deals * unit)
pub fn Edge.std_error(e: Edge) -> f64   // of that mean; the sample variance, dividing by deals - 1
```

One deal is one sample: work out one whole number for the deal, and add it and its square. Never add a game, or a seat, as a sample of its own. With no deals the mean is 0, and with fewer than two the error is 0.

An edge is **positive when the candidate is better**, which means it takes fewer points: the baseline seats' average minus the candidate seats' average.

**5. The two contests.**

```
@derive(Copy, Eq, Show)
pub struct ContestConfig {
    pub deals: u64 = 10_000
    pub seed: u64 = 1
    pub first_deal: u64 = 0    // plays deals first_deal .. first_deal + deals
}

pub fn swapped_pair(candidate: Player, baseline: Player, cfg: ContestConfig, rules: cards.hearts.HeartsRules)
    -> SwappedPair needs { std.tasks.Tasks }
pub fn both_ways(candidate: Player, baseline: Player, cfg: ContestConfig, rules: cards.hearts.HeartsRules)
    -> BothWays needs { std.tasks.Tasks }
```

**Swapped pair,** two games a deal. The candidate takes two seats and the baseline the other two. Then they trade seats and play the same deal again. Which seats go together depends on the deal's number: when `k % 3` is 0 it's seats 0 and 1, when it's 1 it's seats 0 and 2, and when it's 2 it's seats 0 and 3. The candidate has that pair in the first game.

```
@derive(Copy, Eq, Show)
pub struct SwappedPair {
    pub edge: Edge    // unit 4: the baseline's points minus the candidate's, over both games
    pub wins: Edge    // unit 4: for each game, 2 if the candidate's two seats took fewer points
                      // in all than the baseline's two, 1 if the same, 0 if more
}
```

**Both ways,** eight games a deal. First the candidate sits alone among three baselines, once in each seat. Then the baseline sits alone among three candidates, once in each seat.

```
pub struct BothWays {     // @derive(Eq, Show)
    pub alone: Edge       // the first four games, unit 12
    pub crowd: Edge       // the last four, unit 12
    pub overall: Edge     // all eight, unit 24
}
```

In each game the edge is the average of the baseline's seats minus the average of the candidate's. Multiplied by 3 that's a whole number, and four games make the unit 12.

**6. Elo, from the swapped pair only.**

```
pub fn SwappedPair.elo(r: SwappedPair) -> Option<f64>
pub fn SwappedPair.elo_error(r: SwappedPair) -> Option<f64>
```

With `p` the mean of `wins`, Elo is `400 * log10(p / (1 - p))`, and its error is `400 / ln(10) * std_error / (p * (1 - p))`. Both are `.None` when there are no deals, or when `p` is 0 or 1. There's no Elo for both ways: a player sitting alone doesn't win half the time, even against its equal.

**7. The same answer on any machine.** The contests run in parallel through `std.tasks.par_map`. The result is the same, bit for bit, on any number of threads. Whole-number sums make that easy: add up floats and the order would show.

**8. A way to run it.** Add to the command line:

```
--mode contest --contest swapped|both-ways --candidate P --baseline P
```

`P` is `heuristic`, `random`, `lowest` or `noisy:N`, with N at least 1. `--trials` is the number of deals and `--seed` the seed. Print the players, the deals, each edge in points a hand with its error, and for the swapped pair the Elo with its error, or `n/a`. Say in the output that a positive edge means the candidate is better. A bad or missing player is an error message and exit code 2, like the other options. `--mode contest` with `--game spades` is an error too. Update the help text.

## What to leave alone

- No player that runs simulations, no nets, no matches to 100, no early stopping, and no verdict on who won. Those come later.
- Don't change the rules, the scoring, the built-in players, or anything in `src/sim`.
- Don't change `blood-lint.json` or `package.blood`, and don't silence a lint finding in the code. Fix what it points at.
- Don't change existing tests.
- No comments that cite this task or a review, and none that say what the next line does.

## Tests to add

Add this file as it is. All the existing tests must still pass, and `blood check` and `blood lint` must be clean. We have more tests that aren't shown here, and they check the same eight points.

The edges in the fourth test were measured over 100,000 deals with a separate program.

`src/contest/contest_tests.blood`:

```
namespace cards.contest

const PLAYERS: [Player; 4] = [.Heuristic, .Random, .Lowest, .Noisy { one_in: 10 }]

priv fn near(x: f64, want: f64, by: f64) -> bool {
    x - want < by && want - x < by
}

test "contest: two copies of one player come out exactly even" {
    provide { std.tasks.PoolTasks } {
        let rules = cards.hearts.HeartsRules.standard()
        let cfg = ContestConfig { deals: 300, seed: 11 }
        for p in PLAYERS {
            let pair = swapped_pair(p, p, cfg, rules)
            assert pair.edge.deals == 300
            assert pair.edge.sum == 0
            assert pair.wins.sum == 600
            assert (pair.elo() ?? 1.0) == 0.0
            let both = both_ways(p, p, cfg, rules)
            assert both.alone.deals == 300 && both.crowd.deals == 300 && both.overall.deals == 300
            assert both.alone.sum == 0
            assert both.crowd.sum == 0
            assert both.overall.sum == 0
        }
    }
}

test "contest: trading candidate and baseline turns the edge round" {
    provide { std.tasks.PoolTasks } {
        let rules = cards.hearts.HeartsRules.standard()
        let cfg = ContestConfig { deals: 300, seed: 12 }
        let a = swapped_pair(.Noisy { one_in: 3 }, .Heuristic, cfg, rules)
        let b = swapped_pair(.Heuristic, .Noisy { one_in: 3 }, cfg, rules)
        assert a.edge.sum == -b.edge.sum
        assert a.edge.sum_sq == b.edge.sum_sq
        assert a.wins.sum + b.wins.sum == 1200
        let c = both_ways(.Noisy { one_in: 3 }, .Heuristic, cfg, rules)
        let d = both_ways(.Heuristic, .Noisy { one_in: 3 }, cfg, rules)
        assert c.alone.sum == -d.crowd.sum
        assert c.crowd.sum == -d.alone.sum
        assert c.overall.sum == -d.overall.sum
    }
}

test "contest: the threads don't change the result, and more deals only add to it" {
    let rules = cards.hearts.HeartsRules.standard()
    let cfg = ContestConfig { deals: 1000, seed: 13 }
    let one = provide { std.tasks.Tasks.Deterministic } { swapped_pair(.Lowest, .Random, cfg, rules) }
    let many = provide { std.tasks.PoolTasks } { swapped_pair(.Lowest, .Random, cfg, rules) }
    assert one == many
    let sum: i64 = 0
    provide { std.tasks.PoolTasks } {
        for k in 0..20u64 {
            let part = swapped_pair(.Lowest, .Random, ContestConfig { deals: 50, seed: 13, first_deal: k * 50 }, rules)
            sum += part.edge.sum
        }
    }
    assert sum == one.edge.sum
}

test "contest: the edges match the ones measured on 30 December" {
    provide { std.tasks.PoolTasks } {
        let rules = cards.hearts.HeartsRules.standard()
        let cfg = ContestConfig { deals: 4000, seed: 14 }
        let small = swapped_pair(.Noisy { one_in: 10 }, .Heuristic, cfg, rules)
        assert near(small.edge.mean(), -0.466, 5.0 * small.edge.std_error())
        assert near(small.edge.std_error(), 0.055, 0.008)
        let big = swapped_pair(.Lowest, .Heuristic, cfg, rules)
        assert near(big.edge.mean(), -3.999, 5.0 * big.edge.std_error())
        let ways = both_ways(.Noisy { one_in: 3 }, .Heuristic, cfg, rules)
        assert near(ways.alone.mean(), -1.615, 5.0 * ways.alone.std_error())
        assert near(ways.overall.mean(), -1.565, 5.0 * ways.overall.std_error())
    }
}

test "contest: Elo and its error" {
    let half = SwappedPair { edge: Edge { deals: 4, unit: 4 }, wins: Edge { deals: 4, unit: 4, sum: 8, sum_sq: 24 } }
    assert (half.elo() ?? 1.0) == 0.0
    let ahead = SwappedPair { edge: Edge { deals: 4, unit: 4 }, wins: Edge { deals: 4, unit: 4, sum: 12, sum_sq: 40 } }
    assert near(ahead.elo() ?? 0.0, 190.848, 0.001)
    assert near(ahead.elo_error() ?? 0.0, 133.728, 0.001)
    let all = SwappedPair { edge: Edge { deals: 4, unit: 4 }, wins: Edge { deals: 4, unit: 4, sum: 16, sum_sq: 64 } }
    assert all.elo() is .None
    assert all.elo_error() is .None
}
```
