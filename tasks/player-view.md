# Task: every player chooses from its own view

You're changing a card-game library written in Blood. Today the built-in players are handed the whole game, other players' hands included. They don't look at those hands, but nothing stops them. Change it so that a player can only ever be given what its own seat can see.

The rule comes from `requirements.md`, sections 4.1, 8.2 and 10.1. Read those first.

## What must be true when you're done

**1. Players take a view, never a state.** In both games:

```
pub fn heuristic_play(view: HeartsView, legal: cards.core.CardSet) -> cards.core.Card
pub fn random_play(legal: cards.core.CardSet, mut rng: cards.rng.Xoshiro256) -> cards.core.Card
```

Spades is the same with `SpadesView`. The passing and bidding functions already take only the player's own hand, so leave them alone. `play_hand_heuristic` and `play_hand_random` keep their signatures: they own the game, and hand each player its view with `state.observation(seat)`.

**2. The view says who played each card and who took it.** Add to `HeartsState`, `HeartsView`, `SpadesState` and `SpadesView`:

```
pub played_by: [cards.core.CardSet; 4]   // cards each seat has played, the trick on the table included
pub taken_by: [cards.core.CardSet; 4]    // cards in the tricks each seat has won; finished tricks only
```

**3. The Hearts view says which cards the player was passed.** Add `pub passed_to_me: cards.core.CardSet` to `HeartsView`, next to `passed_by_me`. Both are empty when there was no pass.

**4. A sampled world has passes that fit it.** `HeartsState.with_opponent_hands` swaps in made-up hands for the other three players, but keeps the cards they really passed. That leaks hidden cards. Change it to:

```
pub fn HeartsState.with_opponent_hands(
    state: HeartsState,
    seat: cards.core.Seat,
    opp_hands: [cards.core.CardSet; 3],
    mut rng: cards.rng.Xoshiro256,
) -> HeartsState
```

- `seat` is the player who is choosing. Keep the three cards it passed and the three it was passed. It knows those.
- Redraw the other two passes. For each, pick three cards at random, all equally likely, from the 13 cards that the receiving player held just after the pass. In that world, those are the cards it holds now plus the cards it has played.
- Never reuse a real hidden pass on purpose, even when it fits.
- If there was no pass, or it hasn't happened yet, leave the passes as they are and draw nothing.

Spades has no passes, so its `with_opponent_hands` doesn't change.

**5. No result changes.** For the same seed, every simulation and every rollout gives exactly the numbers it gives today. So the redraw in point 4 must not take numbers from the generator that samples worlds, or from the one the players use. Make it a generator of its own: `Xoshiro256.from_stream(world_seed, 1)`. Don't use `from_seed(world_seed)`: the random players already do, so the passes and the play would come from the same numbers.

**6. It stays fast.** No heap allocation while a hand is being played. We'll run the benchmarks before and after, and we're hoping for less than 15% slower.

**7. The view holds nothing hidden.** Add no fields beyond the ones named here. Nothing in a view may depend on cards that its seat can't see.

## What to leave alone

- Don't add custom players, neural nets, or a player that sees every hand. Those come next.
- `evaluate_hearts_moves` and `evaluate_spades_moves` still take the whole state for now.
- Don't change the rules, the scoring, or how the built-in players choose.
- Don't change `blood-lint.json` or `package.blood`, and don't silence a lint finding in the code. Fix what it points at.
- Don't rewrite existing tests. Change only the calls that no longer compile, such as `heuristic_play(st)`, which becomes `heuristic_play(st.observation(st.current_seat()), st.legal_moves())`.

## Tests to add

Add these two files as they are. All the existing tests must still pass, and `blood check` and `blood lint` must be clean. We have more tests that aren't shown here, and they check the same seven points.

`src/hearts/view_tests.blood`:

```
namespace cards.hearts

const DIRECTIONS: [PassDirection; 4] = [.Left, .Right, .Across, .Hold]

priv fn started(dir: PassDirection, mut rng: cards.rng.Xoshiro256) -> HeartsState {
    let state = HeartsState.from_deal(cards.deal.Deal4.random_fast(mut rng), dir, HeartsRules.standard())
    if state.phase == .Passing {
        state.apply_passes_legal([
            random_pass(state.hands[0], mut rng),
            random_pass(state.hands[1], mut rng),
            random_pass(state.hands[2], mut rng),
            random_pass(state.hands[3], mut rng),
        ])
    }
    state
}

test "view: who played each card and who took it" {
    let rng = cards.rng.Xoshiro256.from_seed(71)
    for _ in 0..20u64 {
        let state = started(.Hold, mut rng)
        let empty = cards.core.CardSet.empty()
        let played: [cards.core.CardSet; 4] = [empty; 4]
        let taken: [cards.core.CardSet; 4] = [empty; 4]
        while state.phase == .Playing {
            let seat = state.current_seat()
            let trick = state.trick
            let card = random_play(state.legal_moves(), mut rng)
            state.apply_play(card)?
            let _ = trick.play_no_trump(card)
            played[seat.index()].insert(card)
            if trick.is_complete() {
                let w = trick.winning_seat.index()
                taken[w] = taken[w].union(trick.played_set())
            }
            for s in cards.core.ALL_SEATS {
                let view = state.observation(s)
                assert view.played_by == played
                assert view.taken_by == taken
            }
        }
    }
}

test "view: the cards a player passed and was passed" {
    let rng = cards.rng.Xoshiro256.from_seed(72)
    for dir in DIRECTIONS {
        let state = started(dir, mut rng)
        for s in cards.core.ALL_SEATS {
            let view = state.observation(s)
            if dir == .Hold {
                assert view.passed_by_me.is_empty() && view.passed_to_me.is_empty()
            } else {
                assert view.passed_by_me.len() == 3 && view.passed_to_me.len() == 3
                assert view.passed_to_me.is_subset_of(view.hand)
                assert state.observation(dir.recipient(s)).passed_to_me == view.passed_by_me
            }
        }
    }
}

test "a sampled world looks the same to the player choosing, and makes sense to the others" {
    let rng = cards.rng.Xoshiro256.from_seed(73)
    for dir in DIRECTIONS {
        for _ in 0..10u64 {
            let state = started(dir, mut rng)
            while state.phase == .Playing {
                let me = state.current_seat()
                let (hands, _) = state.undetermined_space(me).sample(mut rng)
                let world = state.with_opponent_hands(me, hands, mut rng)
                assert world.observation(me) == state.observation(me)
                assert heuristic_play(world.observation(me), world.legal_moves())
                    == heuristic_play(state.observation(me), state.legal_moves())
                for s in cards.core.ALL_SEATS {
                    let others: [cards.core.CardSet; 3] = [
                        world.hands[s.next().index()],
                        world.hands[s.partner().index()],
                        world.hands[s.prev().index()],
                    ]
                    assert (try world.undetermined_space(s).rank(others)).is_ok()
                }
                state.apply_play(random_play(state.legal_moves(), mut rng))?
            }
        }
    }
}
```

`src/spades/view_tests.blood`:

```
namespace cards.spades

test "view: who played each card and who took it, and a sampled world looks the same" {
    let rng = cards.rng.Xoshiro256.from_seed(74)
    for _ in 0..20u64 {
        let state = SpadesState.from_deal(cards.deal.Deal4.random_fast(mut rng), .North, SpadesRules.standard())
        while state.phase == .Bidding { state.apply_bid_legal(random_bid(mut rng)) }
        let empty = cards.core.CardSet.empty()
        let played: [cards.core.CardSet; 4] = [empty; 4]
        let taken: [cards.core.CardSet; 4] = [empty; 4]
        while state.phase == .Playing {
            let me = state.current_seat()
            let (hands, _) = state.undetermined_space(me).sample(mut rng)
            let world = state.with_opponent_hands(me, hands)
            assert world.observation(me) == state.observation(me)
            assert heuristic_play(world.observation(me), world.legal_moves())
                == heuristic_play(state.observation(me), state.legal_moves())

            let trick = state.trick
            let card = random_play(state.legal_moves(), mut rng)
            state.apply_play(card)?
            let _ = trick.play_with_trump(card, .Spades)
            played[me.index()].insert(card)
            if trick.is_complete() {
                let w = trick.winning_seat.index()
                taken[w] = taken[w].union(trick.played_set())
            }
            for s in cards.core.ALL_SEATS {
                let view = state.observation(s)
                assert view.played_by == played
                assert view.taken_by == taken
            }
        }
    }
}
```
