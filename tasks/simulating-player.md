# Task: a player that chooses by running simulations

You're adding to a card-game library written in Blood. It has simple Hearts players and a contest that measures which of two players is stronger. Add a stronger player: for each card it could play, it makes up hands for the other three, plays the hand out with the simple heuristic player, and picks the card that did best.

Read `src/hearts/state.blood`, `src/hearts/policy.blood`, `src/sim/runner.blood` and `src/contest/contest.blood` first. `evaluate_hearts_moves` in `runner.blood` does something close, but it takes the whole game and it scores differently. Leave it as it is.

Use the standard library's maths and string functions rather than writing your own. `blood guide std` lists them.

## What must be true when you're done

**1. A view is enough to list the hidden hands.** In `cards.hearts`:

```
pub fn HeartsView.undetermined_space(view: HeartsView) -> cards.deal.UndeterminedSpace
```

It gives what `HeartsState.undetermined_space(state, view.seat)` gives today, from the view alone. `HeartsState.undetermined_space` keeps its signature and calls it, so the rules live in one place.

**2. A view is enough to make up a whole game.**

```
pub fn HeartsView.world(
    view: HeartsView,
    opp_hands: [cards.core.CardSet; 3],    // clockwise: seat.next(), seat.partner(), seat.prev()
    mut rng: cards.rng.Xoshiro256,         // only for redrawing the two passes the seat can't see
) -> HeartsState
```

- The new game looks exactly like `view` to that seat.
- Passes are kept and redrawn as `HeartsState.with_opponent_hands` does today. That function keeps its signature and calls this one.
- `jack_diamond_winner` isn't in the view. Work it out from `taken_by`.

**3. The player.** In `cards.sim`, in a new file:

```
pub fn simulated_play(
    view: cards.hearts.HeartsView,
    legal: cards.core.CardSet,
    worlds: u64,
    mut rng: cards.rng.Xoshiro256,
) -> cards.core.Card
```

It never sees a `HeartsState` but the ones it makes from the view.

**4. Every card meets the same worlds.** Make one world, play every legal card in it, then make the next. For each world, first `space.sample(mut rng)`, then `view.world(hands, mut rng)`, on the generator you were given, and draw nothing else from it. After the card is played, `play_hand_heuristic` finishes the hand.

**5. When there are few arrangements, play each one once.** If the view's space has no more than `worlds` arrangements, play every one of them, by its number from 0 up, instead of sampling. Otherwise sample exactly `worlds` times.

**6. It scores against the table, so it wants a moon.** In each finished hand a card earns the average of the other three players' points minus its own player's points. Keep three times that, summed over the worlds, as a whole number. The highest sum wins, and on a tie the lowest card by `CardSet` order. A player's own points alone won't do: shooting the moon scores 0 and so does a clean hand, but the moon also gives everyone else 26.

**7. Nothing to decide.** With fewer than two legal cards, with `worlds` at 0, or with no possible arrangement, answer what `heuristic_play` answers.

**8. It can enter a contest.** Add `Simulating { worlds: u64 }` to `cards.contest.Player`, and `simulating:N` with N at least 1 to the command line's players, with the help text and the same kind of error messages as `noisy:N`. Don't add threads inside the player: the contest already plays its deals in parallel.

## What to leave alone

- No nets, no training data, no passing choices, nothing for Spades. Those come later.
- Don't change the rules, the scoring, the built-in players, `src/sim/runner.blood`, or how a contest plays and counts its deals.
- Don't change `blood-lint.json` or `package.blood`, and don't silence a lint finding in the code. Fix what it points at.
- Don't change existing tests.
- No comments that cite this task or a review, and none that say what the next line does.

## Tests to add

Add these two files as they are. All the existing tests must still pass, and `blood check` and `blood lint` must be clean. We have more tests that aren't shown here, and they check the same eight points.

`src/sim/simulating_player_tests.blood`:

```
namespace cards.sim

const PASSES: [cards.hearts.PassDirection; 4] = [.Hold, .Left, .Right, .Across]

priv fn hand_at(
    seed: u64,
    trick_no: u8,
    dir: cards.hearts.PassDirection,
    rules: cards.hearts.HeartsRules,
) -> cards.hearts.HeartsState {
    let rng = cards.rng.Xoshiro256.from_seed(seed)
    let st = cards.hearts.HeartsState.from_deal(cards.deal.Deal4.random_fast(mut rng), dir, rules)
    if st.phase == .Passing {
        st.apply_passes_legal([
            cards.hearts.heuristic_pass(st.hands[0]),
            cards.hearts.heuristic_pass(st.hands[1]),
            cards.hearts.heuristic_pass(st.hands[2]),
            cards.hearts.heuristic_pass(st.hands[3]),
        ])
    }
    while st.trick_no < trick_no {
        st.apply_play_legal(cards.hearts.random_play(st.legal_moves(), mut rng))
    }
    for _ in 0..seed % 4 {
        st.apply_play_legal(cards.hearts.random_play(st.legal_moves(), mut rng))
    }
    st
}

/// The best card over `worlds`, the lowest on a tie: by the others' average less the player's own
/// points, or by the player's own points alone.
priv fn best_over(worlds: Vec<cards.hearts.HeartsState>, me: u64, own_only: bool) -> cards.core.Card {
    let legal = worlds[0].legal_moves()
    let best = cards.core.TWO_OF_CLUBS
    let best_total: i64 = -1_000_000_000
    for id in 0..52u8 {
        let card = cards.core.Card.from_index_unchecked(id)
        if !legal.contains(card) { continue }
        let total: i64 = 0
        for w in worlds {
            let game = w.clone()
            game.apply_play_legal(card)
            let s = cards.hearts.play_hand_heuristic(mut game)
            for seat in 0..4u64 {
                if seat == me {
                    total -= 3 * s[seat].to_i64()
                } else if !own_only {
                    total += s[seat].to_i64()
                }
            }
        }
        if total > best_total {
            best = card
            best_total = total
        }
    }
    best
}

test "simulating: a world made from a view looks the same to its seat, and keeps the jack's winner" {
    let rng = cards.rng.Xoshiro256.from_seed(81)
    let jacks: u64 = 0
    let voids: u64 = 0
    let rules = cards.hearts.HeartsRules { jack_of_diamonds: true }
    for dir in PASSES {
        for seed in 0..40u64 {
            let st = hand_at(seed, (seed % 12).to_u8(), dir, rules)
            for seat in cards.core.ALL_SEATS {
                let view = st.observation(seat)
                let space = view.undetermined_space()
                assert space.count_u64() == st.undetermined_space(seat).count_u64()
                let (hands, _) = space.sample(mut rng)
                let world = view.world(hands, mut rng)
                assert world.observation(seat) == view
                assert world.jack_diamond_winner == st.jack_diamond_winner
                assert world.hands[seat.next().index()] == hands[0]
                assert world.hands[seat.partner().index()] == hands[1]
                assert world.hands[seat.prev().index()] == hands[2]
                let others: [cards.core.Seat; 3] = [seat.next(), seat.partner(), seat.prev()]
                for k in 0..3u64 {
                    let shown = view.voids[others[k].index()]
                    assert hands[k].is_subset_of(cards.trick.allowed_cards_from_voids(shown))
                    if shown != 0 { voids += 1 }
                }
                if st.jack_diamond_winner < 4 { jacks += 1 }
            }
        }
    }
    assert jacks > 0
    assert voids > 0
}

test "simulating: late in a hand it plays every arrangement once, and wants a moon" {
    let checked: u64 = 0
    let moons: u64 = 0
    for seed in 0..600u64 {
        let st = hand_at(seed, 10, .Hold, cards.hearts.HeartsRules.standard())
        let me = st.current_seat()
        let view = st.observation(me)
        let space = view.undetermined_space()
        let n = space.count_u64()
        if st.legal_moves().len() < 2 { continue }
        let worlds: Vec<cards.hearts.HeartsState> = []
        for id in 0..n {
            worlds.push(view.world(space.unrank_u64_unchecked(id), mut cards.rng.Xoshiro256.from_seed(id)))
        }
        let want = best_over(worlds, me.index(), false)
        assert simulated_play(view, st.legal_moves(), n, mut cards.rng.Xoshiro256.from_seed(1)) == want
        assert simulated_play(view, st.legal_moves(), n + 5, mut cards.rng.Xoshiro256.from_seed(2)) == want
        checked += 1
        if best_over(worlds, me.index(), true) != want { moons += 1 }
    }
    assert checked > 200
    assert moons > 0
}

test "simulating: early in a hand every card meets the same sampled worlds" {
    for seed in 0..60u64 {
        let dir = PASSES[seed % 4]
        let st = hand_at(seed, (seed % 6).to_u8(), dir, cards.hearts.HeartsRules.standard())
        if st.legal_moves().len() < 2 { continue }
        let me = st.current_seat()
        let view = st.observation(me)
        let space = view.undetermined_space()
        assert space.count_u64() > 7
        let rng = cards.rng.Xoshiro256.from_seed(seed + 500)
        let worlds: Vec<cards.hearts.HeartsState> = []
        for _ in 0..7u64 {
            let (hands, _) = space.sample(mut rng)
            worlds.push(view.world(hands, mut rng))
        }
        let card = simulated_play(view, st.legal_moves(), 7, mut cards.rng.Xoshiro256.from_seed(seed + 500))
        assert card == best_over(worlds, me.index(), false)
    }
}

test "simulating: with no worlds, or one legal card, it answers as the heuristic does" {
    let single: u64 = 0
    for seed in 0..80u64 {
        let st = hand_at(seed, 8, .Hold, cards.hearts.HeartsRules.standard())
        let view = st.observation(st.current_seat())
        let legal = st.legal_moves()
        let want = cards.hearts.heuristic_play(view, legal)
        assert simulated_play(view, legal, 0, mut cards.rng.Xoshiro256.from_seed(seed)) == want
        if legal.len() == 1 {
            assert simulated_play(view, legal, 9, mut cards.rng.Xoshiro256.from_seed(seed)) == want
            single += 1
        }
    }
    assert single > 0
}
```

The edge in the first test here was measured over 20,000 deals with a separate program.

`src/contest/simulating_contest_tests.blood`:

```
namespace cards.contest

test "contest: the simulating player beats the heuristic by the edge measured on 30 December" {
    let rules = cards.hearts.HeartsRules.standard()
    let cfg = ContestConfig { deals: 1000, seed: 21 }
    let five: Player = .Simulating { worlds: 5 }
    let one = provide { std.tasks.Tasks.Deterministic } { swapped_pair(five, .Heuristic, cfg, rules) }
    let many = provide { std.tasks.PoolTasks } { swapped_pair(five, .Heuristic, cfg, rules) }
    assert one == many
    let gap = many.edge.mean() - 1.622
    let by = 5.0 * many.edge.std_error()
    assert gap < by && -gap < by
    assert many.edge.mean() > 4.0 * many.edge.std_error()
    let even = provide { std.tasks.PoolTasks } { swapped_pair(five, five, ContestConfig { deals: 100, seed: 22 }, rules) }
    assert even.edge.sum == 0
}

test "contest: the simulating player gets the number of worlds it was given" {
    for seed in 0..40u64 {
        let deal = cards.deal.Deal4.random_fast(mut cards.rng.Xoshiro256.from_seed(seed))
        let st = cards.hearts.HeartsState.single_hand(deal, cards.hearts.HeartsRules.standard())
        st.apply_play_legal(cards.core.TWO_OF_CLUBS)
        let view = st.observation(st.current_seat())
        let legal = st.legal_moves()
        for worlds in 1..4u64 {
            let player: Player = .Simulating { worlds }
            let want = cards.sim.simulated_play(view, legal, worlds, mut cards.rng.Xoshiro256.from_seed(seed))
            assert player.choose(view, legal, mut cards.rng.Xoshiro256.from_seed(seed)) == want
        }
    }
}
```
