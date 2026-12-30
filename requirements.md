# Requirements: High-Performance 52-Card Game & Monte Carlo Library (`cards`)

This document captures the explicit, inferred, and confirmed requirements for a Blood library (plus a small CLI simulation runner) supporting standard 52-card games, with **Hearts** as the canonical game, **Spades** as a first-class second game, exact 128-bit deal indexing, exact mid-game undetermined-card subset bijections, and high-throughput multithreaded Monte Carlo simulation.

---

## 1. Goals & Scope

### 1.1 Primary Goals
- Provide a reusable, zero-allocation Blood library for games played with a standard 52-card deck.
- Support **4-player Hearts** completely (canonical use case) and **4-player Spades** as a first-class second game demonstrating library generality.
- Provide an exact, invertible bijection between 128-bit integers `0..D-1` and all `D` distinct deals using fast mixed-radix combinadics, plus unbiased random deal generation capable of producing every possible deal.
- Provide an exact, game-agnostic **mid-game undetermined-card subset solver & bijection** (`0..D_sub-1`) incorporating all hard logical constraints visible to the active player, enabling zero-rejection uniform determinization and late-hand exhaustive enumeration for mid-game rollouts.
- Optimize aggressively for **Monte Carlo simulation throughput** (single-threaded speed and multi-core scaling).
- Ship a small **CLI simulation runner** binary alongside the library and `blood bench` suites.
- Maintain clean separation between **core card primitives**, **deal combinatorics**, **game rules/state**, **player policies**, and the **parallel simulation runner**.

### 1.2 Non-Goals (Initial Release)
- Graphical UI / networking / interactive human frontend (clean formatting, parsing, and replay logs will make building a TUI/GUI on top straightforward).
- 3-player / 5-player Hearts variants in v1 (deferred to later releases; core `DealShape` already supports arbitrary 52-card partitions).
- Non-standard decks (Jokers, Pinochle double decks, Tarot) in v1.
- Neural network / deep RL training loops (the library provides the fast environment, legal moves, observations, subset bijection, and rollout engine that search/AI agents plug into).

---

## 2. Core Card & Deck Primitives

### 2.1 Card Representation
- **Standard 52-card deck**: 4 suits (`Clubs`, `Diamonds`, `Hearts`, `Spades`) × 13 ranks (`Two` through `Ace`, ordered `2 < 3 < ... < 10 < J < Q < K < A`).
- **Compact `Card` type**: `@derive(Copy, Eq, Ord, Hash)` backed by a single `u8` (`0..51`), with O(1) suit extraction, rank extraction, construction from `(Suit, Rank)`, and ASCII formatting/parsing (e.g., `"2C"`, `"TD"` / `"10D"`, `"QH"`, `"AS"`).
- **Suit and Rank types**: `@derive(Copy, Eq, Ord, Hash, Show)` enums (`@repr(u8)`) supporting ordered comparison and indexing.

### 2.2 Bitset Hand / Subset Representation (`CardSet`)
- **`CardSet`**: `@derive(Copy, Eq, Hash)` backed by a single `u64` (52 active bits).
- **O(1) bit-level operations** using hardware intrinsics (`std.u64.popcount`, `trailing_zeros`, `leading_zeros`):
  - Insert, remove, test membership, union, intersection, difference, symmetric difference, complement within the 52-card deck.
  - Card count (`len`), emptiness (`is_empty`), subset/disjoint checks.
  - Suit slicing / filtering: extract all cards of a given suit (`cards_of_suit`), check void (`is_void`), count cards in a suit.
  - Lowest and highest card in the set or within a given suit (`lowest`, `highest`, `lowest_in_suit`, `highest_in_suit`, `higher_than(card)`).
  - Zero-allocation bit iteration (clearing lowest set bit via `x & (x - 1)` + `trailing_zeros`).
  - Select the *k*-th set bit (`nth_card(k)`) for fast random move selection directly from a legal-move bitmask without allocating a `Vec`.

### 2.3 Ordered Deck & Fixed-Capacity Card Lists
- **`CardList` / `Deck`**: fixed-capacity stack-allocated array (`[u8; 52]` + `u8` length, `@derive(Copy)`) for games and helpers that need card order (draw piles, discard piles, stock, trick history, Fisher-Yates shuffles) with **zero heap allocation**.

### 2.4 Seats & Trick Primitives
- **`Seat`**: compact player index (`u8`, `0..N-1`; standard 4-player seats `North=0, East=1, South=2, West=3` with clockwise `next()` and `partner()` helpers).
- **`Trick`**: compact `@derive(Copy)` struct tracking lead seat, cards played (`0..4`), play order, lead suit, current winning seat, and current winning card, updated incrementally on each play.

---

## 3. Exact Combinatorics, 128-Bit Deal Indexing & Mid-Game Subset Bijection

### 3.1 Exact Number of Distinct Deals (`D`)
For a standard 4-player deal of 13 cards per labeled seat (Hearts, Spades, Bridge, Whist), where order within each hand does not matter:

$$D = \frac{52!}{(13!)^4} = \binom{52}{13} \times \binom{39}{13} \times \binom{26}{13} \times \binom{13}{13}$$

- $\binom{52}{13} = 635,013,559,600$ (40 bits)
- $\binom{39}{13} = 8,122,425,444$ (33 bits)
- $\binom{26}{13} = 10,400,600$ (24 bits)
- $\binom{13}{13} = 1$ (1 bit)
- **Exact $D$**:
  - Decimal: `53,644,737,765,488,792,839,237,440,000`
  - Hex: `0x0000_0000_ad55_e315_634d_da65_8bf4_9200`
  - Bit length: **96 bits** ($2^{95} < D < 2^{96}$)

Because $D > 2^{64}$, 64-bit integers are insufficient. The library uses 128-bit unsigned integers via Blood's first-party `uint.U128` (`limbs: [u64; 2]`), which provides `div_rem_u64`, `mul_wide`, `bit_len`, comparisons, and decimal/hex formatting.

### 3.2 Generalized Deal Shapes (`DealShape`)
To support a variety of 52-card games beyond 4×13, the deal engine supports general multinomial partitions $(k_0, k_1, \dots, k_{m-1})$ where $\sum k_i = 52$ (an undealt stock or kitty is modeled as a final bucket):

| Game / Variant | Partition | Exact $D$ | Bits | Fits in `U128`? |
|---|---|---:|---:|:---:|
| 4-player Hearts / Spades / Bridge | `(13, 13, 13, 13)` | `53,644,737,765,488,792,839,237,440,000` | 96 | Yes |
| 3-player Hearts (+ 1 kitty) | `(17, 17, 17, 1)` | `1,792,432,652,235,221,330,334,000` | 81 | Yes |
| 5-player Hearts (+ 2 kitty) | `(10, 10, 10, 10, 10, 2)` | `64,091,912,654,977,017,603,465,324,370,118,400` | 116 | Yes |
| 2-player full split | `(26, 26)` | `495,918,532,948,104` | 49 | Yes |
| 2-player Gin Rummy (+ 32 stock) | `(10, 10, 32)` | `23,278,263,471,208,806,060` | 65 | Yes |
| 6-player 8-card (+ 4 kitty) | `(8, 8, 8, 8, 8, 8, 4)` | `~7.82 × 10^38` | 130 | No (fails with `Overflow`) |

- `DealShape` validates $\sum k_i = 52$ and computes exact `deal_count() -> U128`, failing explicitly with `Overflow` if $D \ge 2^{128}$.
- A specialized, precomputed fast path is provided for the canonical `(13, 13, 13, 13)` 4-player deal.

### 3.3 Full-Deal Bijection: `0..D-1` ↔ Distinct Deals (Mixed-Radix Combinadic)
- **Algorithm (Confirmed)**: **Fast mixed-radix combinadic** ranking and unranking:
  - For 4×13, decompose `id: U128` via just **two** `U128.div_rem_u64` calls (`C(26,13)` and `C(39,13)`) into `(c0, c1, c2)` where each `c_i` fits in `u64`.
  - Unrank each `c_i` into a 13-card subset of the remaining pool using pure `u64` arithmetic, `CardSet` bitmasks, and a read-only `.rodata` Pascal's triangle `const C: [[u64; 14]; 53]` (fitting in L1 cache); assign the remaining 13 cards to Seat 3.
  - Same mixed-radix construction generalizes directly to any `DealShape` with $D < 2^{128}$.
- **API**:
  - `unrank(id: U128) -> Deal fails { DealOutOfRange }`
  - `rank(deal: Deal) -> U128 fails { InvalidDeal }`
- **Mandatory mathematical invariants**:
  - `rank(unrank(id)) == id` for all `id` in `0..D-1`.
  - `unrank(rank(deal)) == deal` for all valid deals.
  - `unrank(0)` and `unrank(D - 1)` succeed; `unrank(D)` and `unrank(U128.MAX)` fail with `DealOutOfRange`.
  - Zero heap allocation.

### 3.4 Unbiased Random Deal Generation Covering All `D` Deals
- **PRNG State Requirement ($\ge 256$ bits)**:
  - A 64-bit PRNG (such as `std.rand.Rng { state: u64 }`) has at most $2^{64}$ states and can never reach more than $\approx 3.4 \times 10^{-10}$ of all $D$ deals.
  - The library implements a fast, `@derive(Copy)` **256-bit PRNG (`Xoshiro256++`)**, seeded via SplitMix64 from 128-bit or 256-bit seeds (plus OS entropy seeding via `std.sys.Random` when requested).
  - Period $2^{256} - 1 \gg D$, with O(1) `.jump()` and `.long_jump()` for non-overlapping parallel worker streams.
- **Unbiased Uniform Sampling of `id` in `0..D-1`**:
  - Zero modulo bias (`rand_u128() % D` is forbidden).
  - Uses bit-masked rejection sampling over $2^{\lceil \log_2 D \rceil}$: for 4×13, mask to 96 bits and reject if `r >= D` (**67.7% acceptance on first draw**, expected ~1.48 draws, **zero 128-bit division**; always $> 50\%$ acceptance for any `DealShape`).
- **Two Dealing Modes**:
  1. **Indexed Deal (`random_deal_with_id`)**: samples uniform `id` in `0..D-1` and unranks it, returning `(Deal, U128)`.
  2. **Fast Unindexed Deal (`random_deal_fast`)**: direct Fisher-Yates / bit-level dealing using the same 256-bit PRNG for maximum throughput when Deal IDs are not needed upfront (caller can call `rank(deal)` on demand).

### 3.5 Mid-Game Undetermined-Card Subset Bijection (`UndeterminedSpace`)
Given a mid-game state where it is a specific player $P$'s turn to play, the library computes the exact set of all consistent arrangements of the undetermined cards among the 3 opponents $(A, B, C)$ and provides an exact, contiguous bijection over `0..D_sub-1`.

#### Hard Logical Constraints Extracted
1. **Played cards**: all cards played in completed tricks and the current trick.
2. **Active player's hand**: all cards currently held by $P$.
3. **Known passed cards (Hearts)**: if passing occurred this hand, any of the 3 cards $P$ passed to `pass_recipient` that `pass_recipient` has not yet played are **fixed** in `pass_recipient`'s hand (removed from the undetermined pool and subtracted from `pass_recipient`'s unknown count).
4. **Opponent remaining card counts**: exact unknown counts $(n_A, n_B, n_C)$ summing to $|U|$.
5. **Suit voids from failing to follow suit**: whenever opponent $X$ fails to follow a led suit $s$, $X$ cannot hold any remaining card of suit $s$.
6. **Voids from forced broken-suit leads**:
   - In Hearts, if opponent $X$ leads a Heart before Hearts are broken, $X$ must hold **only** Hearts (void in Clubs, Diamonds, and Spades).
   - In Spades, if opponent $X$ leads a Spade before Spades are broken, $X$ must hold **only** Spades (void in Clubs, Diamonds, and Hearts).
7. **Hearts Trick-1 penalty-only discard deduction**:
   - Under `no_points_on_trick_one`, if opponent $X$ is void in Clubs on Trick 1 and plays a Heart or `Q♠`, $X$'s remaining hand on Trick 1 contained **only penalty cards** — meaning $X$ is void in Clubs, Diamonds, and all non-`Q♠` Spades (while still eligible to hold `Q♠` and Hearts).

#### Game-Agnostic Exact Solver & Algorithm (in `cards.deal`)
- **Per-card eligibility representation**: Every undetermined card $c \in U$ has a 3-bit eligibility mask $m(c) \in \{1..7\}$ indicating which subset of the 3 opponents $\{A, B, C\}$ may legally hold $c$.
  - This single abstraction uniformly handles suit voids, fixed cards, Trick-1 `Q♠`/penalty-only deductions, and any future per-card exclusion constraint!
- **4-Group Mask DP**:
  - Cards with `m(c) == 0`: impossible ($D_{\text{sub}} = 0$).
  - Cards with 1 bit set (`1, 2, 4`): uniquely forced to that single opponent; assigned deterministically and subtracted from that opponent's remaining quota (if any quota goes negative, $D_{\text{sub}} = 0$).
  - All remaining undetermined cards partition into **at most 4 groups**:
    - $U_{AB}$ (mask `011`), $U_{AC}$ (mask `101`), $U_{BC}$ (mask `110`), and $U_{ABC}$ (mask `111`).
  - Dynamic programming over `(stage, rA, rB)` with `rA <= nA <= 13`, `rB <= nB <= 13`:
    - Stage 3 ($U_{ABC}$): closed-form $\binom{|U_{ABC}|}{r_A}\binom{|U_{ABC}|-r_A}{r_B}$ (no transition loop).
    - Stages 2, 1, 0 ($U_{BC}, U_{AC}, U_{AB}$): simple **1D** loops of length $\le 14$ (no 2D transition loops anywhere!).
    - Every intermediate value for $\le 39$ undetermined cards is strictly bounded by $\frac{39!}{(13!)^3} = 84,478,098,072,866,400 < 2^{57}$ — fits natively in `u64` with zero overflow risk (exposed as `U128` at the public API boundary for uniformity).
    - Entire DP table is stack-allocated (`@derive(Copy)`, zero heap allocations) and builds in ~microseconds per decision point.
- **API on `UndeterminedSpace`**:
  - `UndeterminedSpace.build(fixed: [CardSet; 3], need: [u8; 3], allowed: [CardSet; 3]) -> UndeterminedSpace` (game-agnostic)
  - `HeartsState.undetermined_space(state, seat: Seat) -> UndeterminedSpace` (extracts all 7 constraints automatically)
  - `SpadesState.undetermined_space(state, seat: Seat) -> UndeterminedSpace` (extracts all Spades constraints automatically)
  - `count() -> U128` (exact $D_{\text{sub}}$; `0` if constraints are contradictory)
  - `unrank(id: U128) -> [CardSet; 3] fails { DealOutOfRange }` (exact bijection `0..D_sub-1 -> OpponentHands`, including fixed cards)
  - `rank(hands: [CardSet; 3]) -> U128 fails { InvalidDeal }` (exact inverse)
  - `sample(mut rng: Xoshiro256) -> ([CardSet; 3], U128)` (zero-rejection, zero-bias uniform sample over `0..D_sub-1`)
  - **Automatic exhaustive mode**: when `D_sub <= rollout_budget` (common in Tricks 8–13), callers and the rollout engine can iterate `id` from `0` to `D_sub - 1` directly for **exact full-world evaluation** instead of random sampling!

---

## 4. Game State Data Structures & Engine Architecture

### 4.1 Design Principles
- **Lean, `@derive(Copy)` value-semantic states**: All game state structs contain only fixed-size primitive/array fields (`CardSet`, `u8`, `u16`, `i32`, `bool`). Cloning a state for mid-game rollouts or tree search is a fast stack copy with **zero heap allocations**.
- **`deal_id` stored alongside, not inside hot state (Confirmed)**: `HeartsState` and `SpadesState` omit `deal_id: U128` to keep hot simulation states maximally compact (~64–96 bytes, 1–2 cache lines). Deal IDs live alongside states in `DealRecord` / `ReplayLog` / simulation wrappers.
- **Rules vs. Policy separation**:
  - **Game engine** owns rules, legality, state transitions, constraint tracking, trick resolution, and scoring.
  - **Player policies** receive a read-only `PlayerView` plus legal move mask (`CardSet`) and return a chosen action. They never receive the full `GameState`.
- **A player chooses only from what it can see or infer**:
  - This holds for every policy: the built-in ones, custom strategies, and trained nets.
  - It holds inside rollouts too. The rollout engine deals the hidden cards, but each simulated player chooses from its own `PlayerView` of that sampled world, never from the other hands.
  - What a simulated player remembers must fit the sampled world. In Hearts, keep the cards the choosing player gave and was given. Redraw every other pass from the hands dealt there, and never reuse the real one, even when it fits.
  - An **oracle** that sees every hand is allowed only for analysis, such as an upper bound on play. It has its own type, so it can't be used as a player in a rollout or to make training data by mistake.
- **Imperfect-information safety**: `PlayerView` exposes only information legally visible to the acting seat (own hand, current trick, played cards, who played each one and who took it, public scores/bids, broken-suit flags, tracked voids, and in Hearts the cards that seat passed and was passed), preventing accidental hand leakage.

### 4.2 Common Game Lifecycle & Replay
Every trick-taking game module provides a consistent API:
- `from_deal(deal: Deal, rules: Rules) -> HandState`
- `phase(state) -> Phase` (`Passing` / `Bidding` / `Playing` / `HandOver` / `MatchOver`)
- `current_seat(state) -> Seat`
- `legal_moves(state) -> CardSet` (O(1) bitwise computation, zero allocations)
- `apply_play(mut state, card: Card) fails { IllegalMove }` (plus `apply_play_legal` fast path for rollouts where the card came directly from `legal_moves`)
- `is_hand_over(state) -> bool`
- `hand_scores(state) -> [i16; 4]` (or team scores)
- `observation(state, seat: Seat) -> PlayerView`
- `undetermined_space(state, seat: Seat) -> UndeterminedSpace`
- Optional compact **Replay Log** (`ActionLog`): fixed-capacity `[u8; 52]` play sequence + pass/bid records + `deal_id: U128` stored alongside state for exact deterministic replay without slowing down unlogged simulations.

---

## 5. Canonical Game: 4-Player Hearts

### 5.1 Rules & Confirmed Defaults
- **Players**: 4 seats, 13 cards each, 13 tricks per hand (v1 focuses on 4-player Hearts; 3/5-player variants deferred).
- **Passing Phase**:
  - **Multi-hand match default**: 4-hand rotation — Hand 0 = `Left (+1)`, Hand 1 = `Right (+3)`, Hand 2 = `Across (+2)`, Hand 3 = `Hold`, repeating mod 4.
  - **Single-hand simulation default**: `Hold` (no passing), configurable to any `PassDirection`.
  - Each player simultaneously selects 3 distinct cards (`CardSet` with `len() == 3`); passes are applied atomically before Trick 1.
  - `HeartsState` records `passed_cards: [CardSet; 4]` (or compact `[u8; 3]` per seat = 12 bytes) when passing occurs so `undetermined_space(seat)` knows exactly which passed cards remain unplayed in `pass_recipient`'s hand!
- **First Trick**:
  - Holder of `2♣` must lead `2♣` on Trick 1.
  - **No penalty cards on Trick 1** (default `no_points_on_trick_one: true`): Hearts and `Q♠` cannot be played on Trick 1 unless the player holds **only** penalty cards (in which case any card is legal).
- **Following Suit & Breaking Hearts**:
  - Must follow the led suit if able.
  - Hearts cannot be led until Hearts are broken, unless the leader holds **only** Hearts.
  - **`Q♠` does not break Hearts by default (Confirmed)**: `queen_breaks_hearts: false` (configurable). Playing any Heart sets `hearts_broken = true`; `Q♠` does so only when the option is on.
- **Trick Resolution**:
  - No trump suit; highest card of the led suit wins the trick and leads next.
- **Scoring**:
  - Each Heart = `1` pt; `Q♠` = `13` pts (26 total points/hand).
  - **Shooting the Moon**: taking all 26 penalty points gives `0` to shooter and `+26` to each opponent (`MoonScoring.AddToOpponents`, default) or `-26` to shooter (`MoonScoring.SubtractFromShooter`, configurable).
  - **Optional Jack of Diamonds (`J♦ = -10`)**: disabled by default (`jack_of_diamonds: false`).
- **Match Play**:
  - Continues until at least one player reaches `target_score` (default `100`); lowest cumulative score wins.

### 5.2 `HeartsState` Data Structure
- **Single-hand `HeartsState`** (`@derive(Copy)`, no `deal_id` inside):
  - `hands: [CardSet; 4]` (32 bytes)
  - `played: CardSet` (8 bytes)
  - `voids: [u8; 4]` (4 bytes — 4-bit suit void mask per seat)
  - `penalty_only_trick1: u8` (1 byte — 4-bit mask of seats proven to hold only penalty cards on Trick 1)
  - `passed_out: [[u8; 3]; 4]` (12 bytes — the 3 card indices each seat passed, if `pass_dir != Hold`, enabling exact passed-card knowledge in `undetermined_space`)
  - `trick: Trick` (~12 bytes)
  - `points_taken: [u8; 4]` (4 bytes)
  - `phase: HeartsPhase`, `turn: Seat`, `trick_no: u8`, `hearts_broken: bool`, `pass_dir: PassDirection`, `rules: HeartsRules`
- **Multi-hand `HeartsMatchState`** (`@derive(Copy)`):
  - Cumulative `scores: [i16; 4]`, `hand_no: u16`, `rules: HeartsRules`, current `HeartsState`.

---

## 6. First-Class Game: 4-Player Spades

### 6.1 Standard Rules & Defaults
- **Players & Partnerships**: 4 seats in 2 fixed partnerships — Team 0 `{0, 2}` (N/S), Team 1 `{1, 3}` (E/W); 13 cards each.
- **Dealer & Lead Rotation**: Dealer rotates clockwise each hand; seat left of dealer bids first and leads Trick 1.
- **Bidding Phase**:
  - Sequential bids `0` (Nil) through `13`, plus optional `BlindNil` (`allow_blind_nil: bool`).
  - Partnership contract = sum of non-nil bids of the two partners.
- **Trick Play**:
  - Must follow led suit if able. **Spades are always trump**.
  - Cannot lead Spades until Spades are broken (default `must_break_spades: true`), unless holding only Spades.
  - Trick winner: highest Spade if any Spade was played; otherwise highest card of led suit.
- **Scoring**:
  - Contract made (`team_tricks >= team_bid`): `+(10 * team_bid) + overtricks`, plus `overtricks` added to `team_bags`.
  - Contract set (`team_tricks < team_bid`): `-(10 * team_bid)`.
  - Nil: `+100` (0 tricks) / `-100` ($\ge 1$ tricks); Blind Nil: `+200` / `-200`. Configurable `nil_tricks_count_as_bags`.
  - Sandbagging penalty: `-100` for every `10` accumulated bags (configurable `bag_penalty_threshold`).
- **Match Play**:
  - Continues until a team reaches `target_score` (default `500`) or drops below optional `min_score` floor (e.g. `-200`), with tie-breaker hand if tied above target.

### 6.2 `SpadesState` Data Structure
- **Single-hand `SpadesState`** (`@derive(Copy)`, no `deal_id` inside):
  - `hands: [CardSet; 4]`, `played: CardSet`, `voids: [u8; 4]`
  - `trick: Trick`, `bids: [SpadesBid; 4]`, `tricks_won: [u8; 4]`
  - `phase: SpadesPhase`, `dealer: Seat`, `turn: Seat`, `trick_no: u8`, `spades_broken: bool`, `rules: SpadesRules`
- **Multi-hand `SpadesMatchState`** (`@derive(Copy)`):
  - `team_scores: [i32; 2]`, `team_bags: [u8; 2]`, `hand_no: u16`, `rules: SpadesRules`, current `SpadesState`.

---

## 7. Extensibility to Other 52-Card Games

- **Layer 1 (`cards.core`)**: `Suit`, `Rank`, `Card`, `CardSet`, `CardList`/`Deck`, `Seat` — completely game-agnostic.
- **Layer 2 (`cards.rng` & `cards.deal`)**: `Xoshiro256++`, `DealShape`, `Deal`, `U128` mixed-radix bijection (`rank`/`unrank`), unbiased random dealing, and `UndeterminedSpace` (exact mask-group DP bijection).
- **Layer 3 (`cards.trick`)**: reusable `Trick`, follow-suit & trump resolution helpers, void tracking — directly reusable for Bridge, Whist, Oh Hell, etc.
- **Layer 4 (`cards.hearts`, `cards.spades`, ...)**: game-specific states, rules, observations, constraint extractors, and policies.
- **Layer 5 (`cards.sim`)**: multithreaded Monte Carlo runner, mid-game rollout evaluator, statistical accumulators, and benchmarks.
- **Layer 6 (`cards.cli`)**: small CLI simulation runner binary.

---

## 8. Monte Carlo Simulation, Mid-Game Rollouts & Multithreading

### 8.1 Multithreaded Execution Model
- Built on Blood's `std.tasks.PoolTasks` (`par_for_chunks_mut` / `par_map_dynamic` / `scope`), automatically scaling to `std.tasks.Tasks.width()` and honoring `BLOOD_THREADS`.
- **Zero lock contention in hot loops**:
  - Partition work into coarse chunks (or `par_map_dynamic` for variable-length multi-hand matches).
  - Each chunk operates exclusively on local stack state (`Xoshiro256`, `GameState`, local stats accumulator); pad any per-worker shared slots with `std.sync.CachePadded<T>` / `@align(128)`.
  - Reduce partial accumulators once at completion.
- **Deterministic Reproducibility**:
  - Per-chunk / per-trial RNG streams derived deterministically from `(master_seed, chunk_index)` (via SplitMix64 / `.jump()`) so aggregate results are **bit-identical** across thread counts and thread scheduling orders.
  - Runs identically under `std.tasks.Tasks.Deterministic` in tests and `std.tasks.PoolTasks` in production.

### 8.2 Two Core Simulation Modes
1. **Batch Full-Hand / Full-Match Simulation**:
   - Simulate `N` independent hands or matches from unbiased `U128` random deals, fast shuffles, or a caller-supplied range/list of `U128` Deal IDs (enabling paired Common Random Numbers A/B comparisons on identical deals).
   - Collect online summary statistics (counts, win rates, Welford mean & variance, score histograms, Hearts moon-shoot rates, Spades nil/set/bag rates).
2. **Mid-Game Rollout / Determinization Engine**:
   - Given a mid-game state and active seat `P`:
     1. Build `space = state.undetermined_space(P)` (exact `D_sub` and bijection `0..D_sub-1`).
     2. If `D_sub <= rollout_budget`: evaluate **exhaustively** over every `id` in `0..D_sub-1`!
     3. Otherwise: sample `K` zero-rejection, uniformly distributed worlds from `0..D_sub-1` using `space.sample(rng)`.
     4. Using **Common Random Numbers (CRN)**, evaluate every legal move in `legal_moves(state)` across the same sampled/enumerated worlds, with every simulated player choosing from its own `PlayerView` (parallelizable across worlds via `PoolTasks`) and return per-move expected score, win rate, and standard error.

### 8.3 Built-In Baseline Policies
- **Uniform Random Policy**: picks uniformly from the legal move mask via `CardSet.nth_card(rng.below(legal.len()))` — zero allocations.
- **Fast Heuristic Policies**:
  - **Hearts Heuristic**: fast rule-based passing & play policy (dump `Q♠`/high Hearts when void, duck tricks when safe, play low under lead, track moon defense/attempts).
  - **Spades Heuristic**: hand-strength bidding + basic trump/follow-suit play.
- **Custom Policy Hook**: allows callers to plug in custom strategies, including trained nets, and pit policies against each other across seats. Each receives only a `PlayerView` and the legal move mask.

### 8.4 Small CLI Simulation Runner (`cards.cli`)
- Built with Blood's `@derive(cli.Command)` (`cli` package in `std`):
  - Select game (`--game hearts|spades`), mode (`--mode hand|match|rollout`), trials (`--trials N`), master seed (`--seed S`), policy matchup (`--policy random|heuristic`), thread count (via `BLOOD_THREADS` or `--threads`), optional specific `--deal-id <U128>` to inspect/simulate/replay a single deal.
  - Prints clean summary statistics (throughput in hands/sec, win rates, mean/stddev scores, moon-shoot / nil rates, elapsed wall time).

---

## 9. Performance & Resource Requirements

### 9.1 Hot-Path Guarantees
- **Zero heap allocations** inside:
  - `Xoshiro256` stepping & unbiased `U128` sampling
  - Full-deal mixed-radix `unrank` / `rank` and fast dealing
  - `UndeterminedSpace.build`, `unrank`, `rank`, and `sample`
  - `legal_moves`, `apply_play`, trick resolution, scoring, and full single-hand Hearts/Spades simulations
  - Enforced by automated tests wrapped with `@budget(max_heap_allocs: 0)`.
- **Cache-friendly layout & `.rodata` tables**:
  - Read-only `const` binomial tables (`C(n, k)` up to `n = 52`), suit masks, and card point tables live in `.rodata` without stack copies.
  - `@overflow(wrap)` isolated to PRNG / bit-mixing routines; checked arithmetic retained elsewhere unless profiling justifies targeted wrapping.

### 9.2 Benchmarks & Profiling
- `blood bench` suites (`bench_*`) measuring:
  - Full-deal `unrank` and `rank` throughput (deals/sec).
  - Unbiased random deal generation throughput.
  - `UndeterminedSpace.build` latency and `UndeterminedSpace.unrank` throughput.
  - Single-thread Hearts & Spades full-hand simulation throughput (random and heuristic).
- CLI / benchmark harness for multi-core scaling across `1..N` threads (`blood build --opt 3 --lto thin` with `BLOOD_CPU=native`).

---

## 10. Correctness, Verification & Quality Bar

### 10.1 Automated Test Suite
- **Full-Deal Combinatorics & Bijection**:
  - Exact verification of `D` against known decimal/hex constants for `4×13`, `3×17+1`, `5×10+2`, `2×26`, `10/10/32`.
  - **Exhaustive bijection tests** on small decks (`2/2/2/2` = 2,520 deals; `3/3/3/3` = 369,600 deals): enumerate every `id` in `0..D-1`, verify uniqueness, validity, conservation, and `rank(unrank(id)) == id`.
  - **Property-based tests** (`std.Tape`) on 52-card deals: random `id` in `0..D-1` round-trips `rank(unrank(id)) == id`; boundary tests at `0`, `1`, `D-2`, `D-1`, and rejection at `D` and `U128.MAX`.
  - **Statistical uniformity test**: marginal card-to-seat frequency $\chi^2$ check on random deals.
- **Mid-Game `UndeterminedSpace` Verification**:
  - **Brute-force equivalence tests** on constrained small hands (arbitrary 3-bit per-card masks, forced single-seat cards, multiple voids, inconsistent `D_sub == 0` cases): verify exact `D_sub`, exhaustive uniqueness of `unrank(0..D_sub-1)`, exact inverse `rank(unrank(id)) == id`, and every generated arrangement satisfies all constraints.
  - **Game-integration deduction tests**:
    - Hearts known passed cards fixed in recipient's hand until played.
    - Hearts Trick-1 penalty-only discard excludes Clubs, Diamonds, and non-`Q♠` Spades while still allowing `Q♠` and Hearts.
    - Forced broken-suit leads (Hearts & Spades) deduce voids in all 3 other suits.
    - True hidden opponent hands from any real simulated game ALWAYS satisfy `space.rank(actual_opponents)` without error (the real world is ALWAYS inside the subset!).
- **Hidden-Information Tests**: for every policy, changing what a player cannot see (the other hands and, in Hearts, the passes it took no part in), in any way that fits what it knows, never changes its choice. In a sampled world, each player's own `undetermined_space` contains the hands of that world.
- **Hearts & Spades Rules & Edge Cases**:
  - Hearts: `2♣` mandatory lead, Trick 1 no-blood + all-penalty exception, `Q♠` breaking Hearts only when configured, forced Hearts lead, Shooting the Moon (both modes), `J♦` variant, 4-hand pass rotation, 26-point conservation, match termination.
  - Spades: bidding, Nil/Blind Nil success & failure, making vs. setting contracts, 10-bag `-100` rollover, trump vs. led-suit resolution, Spades-broken lead restriction, match termination.
- **Zero-Allocation Tests**: `@budget(max_heap_allocs: 0)` wrappers for dealing, full-deal bijection, `UndeterminedSpace`, and full-hand simulations.
- **Concurrency & Determinism Tests**: bit-identical results across `BLOOD_THREADS=1` vs. multi-threaded `PoolTasks`, plus `std.tasks.Tasks.Deterministic` tests.
- **Blood Finish Gate**: clean `blood test`, `blood check`, `blood lint`, and `blood build`.

---

## 11. Package Layout

```text
cards/
├── package.blood          # Package manifest (depends on first-party `uint`, CLI entry)
├── requirements.md        # This specification
└── src/
    ├── core/              # Suit, Rank, Card, CardSet, CardList, Seat
    ├── rng/               # Xoshiro256++ (256-bit state, jumpable, unbiased U128)
    ├── deal/              # DealShape, Deal, mixed-radix U128 bijection, UndeterminedSpace DP solver
    ├── trick/             # Reusable Trick state, follow-suit & trump resolution helpers
    ├── hearts/            # 4-player Hearts rules, state, match state, PlayerView, constraint extractor, policies
    ├── spades/            # 4-player Spades rules, state, match state, PlayerView, constraint extractor, policies
    ├── sim/               # Multithreaded Monte Carlo runner, mid-game rollout evaluator, Welford stats, benchmarks
    └── cli/               # Small CLI simulation runner binary
```

---

## 12. Confirmed Design Decisions & Development Workflow

| Topic | Confirmed Decision |
|---|---|
| Full-deal bijection (`0..D-1`) | Fast mixed-radix combinadic (`2` `U128 / u64` divisions + pure `u64` inner loop + `.rodata` Pascal's triangle) |
| Hearts `Q♠` breaks Hearts | No by default (`queen_breaks_hearts: false`, configurable) |
| Hearts passing | Multi-hand matches default to Left/Right/Across/Hold; single-hand runs default to `Hold` (configurable) |
| Hearts player count | 4-player Hearts in v1; 3/5-player variants deferred |
| `deal_id: U128` placement | Stored alongside hot `GameState` (not inside `HeartsState`/`SpadesState`) |
| Deliverables | Blood library + `blood bench` suites + small CLI simulation runner |
| Mid-game subset bijection | Game-agnostic 4-group mask DP solver in `cards.deal` (`0..D_sub-1`), extracting full hard logical constraints (played cards, active hand, known passed cards, follow-suit voids, forced broken-suit leads, Trick-1 penalty-only discards) with helpers on `HeartsState` and `SpadesState` |
| Git workflow | All changes developed on feature branches and merged into `main` via GitHub PRs |
