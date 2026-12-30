# Requirements: High-Performance 52-Card Game & Monte Carlo Library (`cards`)

This document captures the explicit and inferred requirements for a Blood library supporting standard 52-card games, with **Hearts** as the canonical game, **Spades** as a first-class second game, exact 128-bit deal indexing, and high-throughput multithreaded Monte Carlo simulation.

---

## 1. Goals & Scope

### 1.1 Primary Goals
- Provide a reusable, zero-allocation Blood library for games played with a standard 52-card deck.
- Support **Hearts** completely (canonical use case) and **Spades** as a first-class game demonstrating library generality.
- Provide an exact, invertible bijection between 128-bit integers `0..D-1` and all `D` distinct deals, plus unbiased random deal generation capable of producing every possible deal.
- Optimize aggressively for **Monte Carlo simulation throughput** (single-threaded speed and multi-core scaling).
- Maintain clean separation between **core card primitives**, **deal combinatorics**, **game rules/state**, **player policies**, and the **parallel simulation runner**.

### 1.2 Non-Goals (Initial Release)
- Graphical UI / networking / human interactive frontend (though clean formatting, parsing, and replay logs will make building a CLI/TUI/GUI on top straightforward).
- Non-standard decks (e.g., Jokers, Pinochle double decks, Tarot) in v1, though card/deck internals should stay clean enough not to preclude future extensions.
- Game-specific neural networks or deep RL training loops (the library provides the fast environment, legal-move generation, observation views, and rollout engine that AI/search algorithms can plug into).

---

## 2. Core Card & Deck Primitives

### 2.1 Card Representation
- **Standard 52-card deck**: 4 suits (`Clubs`, `Diamonds`, `Hearts`, `Spades`) × 13 ranks (`Two` through `Ace`, ordered `2 < 3 < ... < 10 < J < Q < K < A`).
- **Compact `Card` type**: `@derive(Copy, Eq, Ord, Hash)` backed by a single `u8` (`0..51`), with O(1) suit extraction, rank extraction, construction from `(Suit, Rank)`, and ASCII formatting/parsing (e.g., `"2C"`, `"TD"` / `"10D"`, `"QH"`, `"AS"`).
- **Suit and Rank types**: `@derive(Copy, Eq, Ord, Hash, Show)` enums (`@repr(u8)`) supporting ordered comparison and indexing.

### 2.2 Bitset Hand / Subset Representation (`CardSet`)
- **`CardSet`**: `@derive(Copy, Eq, Hash)` backed by a single `u64` (52 active bits).
- **O(1) bit-level operations** using hardware intrinsics (`std.u64.popcount`, `trailing_zeros`, `leading_zeros`):
  - Insert, remove, test membership, union, intersection, difference, symmetric difference, complement within 52-card deck.
  - Card count (`len`), emptiness (`is_empty`), subset/disjoint checks.
  - Suit slicing / filtering: extract all cards of a given suit (`cards_of_suit`), check void (`is_void`), count cards in a suit.
  - Lowest and highest card in the set or within a given suit (`lowest`, `highest`, `lowest_in_suit`, `highest_in_suit`, `higher_than(card)`).
  - Zero-allocation iteration over set bits (e.g., popping lowest set bit via `x & (x - 1)` / `trailing_zeros`).
  - Select the *k*-th set bit (`nth_card(k)`) for O(1)/fast random move selection from a legal-move bitmask without building a `Vec`.

### 2.3 Ordered Deck & Fixed-Capacity Card Lists (Inferred)
- **`CardList` / `Deck`**: fixed-capacity stack-allocated array (`[u8; 52]` + `u8` length, `@derive(Copy)`) for games that need card order (draw piles, discard piles, stock, trick history, Fisher-Yates shuffles) with **zero heap allocation**.

### 2.4 Seats & Trick Primitives (Inferred)
- **`Seat`**: compact player index (`u8`, `0..N-1`; standard 4-player seats `North=0, East=1, South=2, West=3` with clockwise `next()` and partner `partner()` helpers).
- **`Trick`**: compact `@derive(Copy)` struct tracking:
  - Lead seat, number of cards played (`0..4` or `0..N`), cards played in seat/play order, lead suit, current winning seat, and current winning card.
  - Fast incremental updates on each card play (no rescanning on every query).

---

## 3. Exact Combinatorics, 128-Bit Deal Indexing & Random Dealing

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

Because $D > 2^{64}$, 64-bit integers are insufficient. The library will use 128-bit unsigned integers via Blood's first-party `uint.U128` (`limbs: [u64; 2]`), which provides `div_rem_u64`, `mul_wide`, `bit_len`, comparisons, and decimal/hex formatting.

### 3.2 Generalized Deal Shapes (`DealShape`) (Inferred)
To support a variety of 52-card games beyond 4×13, the deal engine will support general multinomial partitions $(k_0, k_1, \dots, k_{m-1})$ where $\sum k_i = 52$ (an undealt stock or kitty is modeled as a final bucket):

| Game / Variant | Partition | Exact $D$ | Bits | Fits in `U128`? |
|---|---|---:|---:|:---:|
| 4-player Hearts / Spades / Bridge | `(13, 13, 13, 13)` | `53,644,737,765,488,792,839,237,440,000` | 96 | Yes |
| 3-player Hearts (+ 1 kitty) | `(17, 17, 17, 1)` | `1,792,432,652,235,221,330,334,000` | 81 | Yes |
| 5-player Hearts (+ 2 kitty) | `(10, 10, 10, 10, 10, 2)` | `64,091,912,654,977,017,603,465,324,370,118,400` | 116 | Yes |
| 2-player full split | `(26, 26)` | `495,918,532,948,104` | 49 | Yes |
| 2-player Gin Rummy (+ 32 stock) | `(10, 10, 32)` | `23,278,263,471,208,806,060` | 65 | Yes |
| 6-player 8-card (+ 4 kitty) | `(8, 8, 8, 8, 8, 8, 4)` | `~7.82 × 10^38` | 130 | No (fails with `Overflow`) |

- `DealShape` validates $\sum k_i = 52$ and computes exact `deal_count() -> U128`, failing explicitly with `Overflow` if $D \ge 2^{128}$.
- A specialized, precomputed fast path will be provided for the canonical `(13, 13, 13, 13)` 4-player deal.

### 3.3 Bijection: `0..D-1` ↔ Distinct Deals
- **`unrank(id: U128) -> Deal fails { DealOutOfRange }`**:
  - Maps every integer `id` in `0..D-1` to a unique, valid `Deal` (array of disjoint `CardSet` hands covering all 52 cards with exact hand sizes).
  - Rejects `id >= D` with `DealOutOfRange`.
- **`rank(deal: Deal) -> U128 fails { InvalidDeal }`**:
  - Exact inverse of `unrank`: maps any valid `Deal` back to its canonical integer in `0..D-1`.
  - Rejects invalid deals (overlapping cards, wrong hand sizes, missing cards) with `InvalidDeal`.
- **Mandatory mathematical invariants**:
  - `rank(unrank(id)) == id` for all `id` in `0..D-1`.
  - `unrank(rank(deal)) == deal` for all valid deals.
  - `unrank(0)` and `unrank(D - 1)` succeed and represent distinct extremes of the ordering.
- **Performance requirement for unranking**:
  - Use a precomputed `const` Pascal's triangle (`C(n, k)` up to `n = 52`, fitting in L1 cache) and mixed-radix combinadic decomposition (only **two** `U128.div_rem_u64` calls for 4×13; all inner loops use pure `u64` arithmetic and bitmasks), OR Pavlicek's standard Bridge deal numbering (see Open Question #1).
  - Zero heap allocation.

### 3.4 Unbiased Random Deal Generation Covering All `D` Deals
- **PRNG State Requirement ($\ge 256$ bits)**:
  - A 64-bit PRNG (such as Blood's default `std.rand.Rng { state: u64 }`) has at most $2^{64}$ states and can never generate more than $\approx 3.4 \times 10^{-10}$ of all $D$ deals.
  - The library will implement a fast, `@derive(Copy)` **256-bit PRNG** (specifically **Xoshiro256++**, seeded via SplitMix64 from a 128-bit or 256-bit seed, plus OS entropy seeding via `std.sys.Random` when desired).
  - Period $2^{256} - 1 \gg D$ (and even $> 52!$), with built-in O(1) `.jump()` and `.long_jump()` operations for non-overlapping parallel worker streams!
- **Unbiased Uniform Sampling of `id` in `0..D-1`**:
  - Must have **zero modulo bias** (naive `rand_u128() % D` is forbidden).
  - Use bit-masked rejection sampling over $2^{\lceil \log_2 D \rceil}$ (for 4×13, mask to 96 bits and reject if `r >= D`: **67.7% acceptance on first draw**, expected 1.48 draws, **zero 128-bit division**; always $> 50\%$ acceptance for any `DealShape`).
- **Two Dealing Modes**:
  1. **Indexed Deal (`random_deal_with_id`)**: samples uniform `id` in `0..D-1` and unranks it, returning `(Deal, U128)` so any simulated deal can be logged, deduplicated, stratified, or replayed from its `U128` ID.
  2. **Fast Unindexed Deal (`random_deal_fast`)** (inferred): optional direct Fisher-Yates / bit-level shuffle using the same 256-bit PRNG for maximum throughput when Deal IDs are not needed up front (caller can still call `rank(deal)` on demand to obtain the exact `U128` ID of any notable deal).
- **Constrained / Partial Determinization Dealing (Inferred)**:
  - Given fixed cards (e.g., own hand + already-played cards) and per-opponent suit void constraints + remaining hand sizes, sample consistent opponent hands for mid-game imperfect-information Monte Carlo (PIMC / ISMCTS).

---

## 4. Game State Data Structures & Engine Architecture

### 4.1 Design Principles
- **Value-semantic, zero-allocation states**: All game state structs derive `Copy` and contain only fixed-size primitive/array fields (`CardSet`, `u8`, `u16`, `i32`, `bool`, `U128`). Cloning a state for tree search or rollout branching is a single stack copy with zero heap allocations.
- **Cache-line awareness**: Keep single-hand states compact (target $\le 128$ bytes, ideally $\le 96$ bytes) so thousands of states stay hot in L1/L2 cache.
- **Rules vs. Policy separation**:
  - **Game state / engine** owns rules, legality checks, state transitions, trick resolution, and scoring.
  - **Player policies** receive a read-only view of the state + legal move mask (`CardSet` or legal bids/passes) and return a chosen action.
- **Imperfect-information safety (Inferred)**:
  - Provide a `PlayerView` (observation struct) exposing **only** information legally visible to the acting seat (own hand, current trick, past played cards / card history, public scores, bids, broken-suit flags, tracked voids), preventing policies from accidentally leaking opponents' hidden hands.
  - Also allow omniscient/perfect-information policies (receiving full `GameState`) for double-dummy analysis and cheating-oracle upper-bound benchmarks.

### 4.2 Common Game Lifecycle & Interface
Every trick-taking game module follows a consistent, ergonomic Blood API pattern:
- `from_deal(deal: Deal, rules: Rules) -> HandState` / `from_deal_id(id: U128, rules: Rules) -> HandState`
- `phase(state) -> Phase` (e.g., `Passing` / `Bidding` / `Playing` / `HandOver` / `MatchOver`)
- `current_seat(state) -> Seat`
- `legal_moves(state) -> CardSet` (O(1) bitwise computation, zero allocations)
- `apply_play(mut state, card: Card) fails { IllegalMove }` (plus an unchecked/contract-guarded fast path `apply_play_legal` for hot rollouts where the move came directly from `legal_moves`)
- `is_hand_over(state) -> bool`
- `hand_scores(state) -> [i16; 4]` (or team scores)
- `observation(state, seat: Seat) -> PlayerView`
- Optional compact **Replay Log** (`ActionLog`): fixed-capacity array of played cards (`[u8; 52]`) + pass/bid records + `deal_id: U128` enabling exact deterministic game replay and debugging without slowing down unlogged Monte Carlo runs.

---

## 5. Canonical Game: Hearts

### 5.1 Standard Rules (Default Configuration)
- **Players**: 4 seats, 13 cards each (52 cards total, 13 tricks per hand).
- **Passing Phase** (multi-hand match):
  - Standard 4-hand rotation: Hand 0 = Pass Left (`+1`), Hand 1 = Pass Right (`+3`), Hand 2 = Pass Across (`+2`), Hand 3 = Hold (no pass), repeating mod 4.
  - Each player simultaneously selects 3 distinct cards from their hand (`CardSet` of popcount 3); all 4 passes are applied atomically before Trick 1.
  - Configurable to `PassDirection.Hold` (skip passing) for single-hand Monte Carlo simulations.
- **First Trick**:
  - Holder of `2♣` must lead `2♣` on Trick 1.
  - **No penalty cards on Trick 1** (default): Hearts and `Q♠` cannot be played on Trick 1 unless the player's entire hand consists solely of penalty cards (in which case any card is legal). Configurable via `HeartsRules`.
- **Following Suit & Breaking Hearts**:
  - Players must follow the led suit if holding any card of that suit.
  - When void in the led suit, any card may be discarded (subject to the Trick 1 rule above).
  - Hearts cannot be led until Hearts are broken, unless the leader holds **only** Hearts.
  - Playing any Heart breaks Hearts; configurable whether discarding `Q♠` also breaks Hearts (`queen_breaks_hearts: bool`, default configurable — see Open Question #2).
- **Trick Resolution**:
  - No trump suit; the highest card of the **led suit** wins the trick.
  - Winner collects any penalty cards in the trick and leads the next trick.
- **Scoring**:
  - Each Heart = `1` point; `Q♠` = `13` points (26 total points per hand).
  - **Shooting the Moon**: if one player takes all 26 penalty points in a hand, either:
    - `AddToOpponents` (standard default): shooter gets `0`, each of the 3 opponents gets `+26`.
    - `SubtractFromShooter` (configurable option): shooter gets `-26`, opponents get `0`.
  - **Optional Jack of Diamonds (`J♦ = -10`)**: disabled by default, toggleable via `HeartsRules.jack_of_diamonds`. (Clarify interaction with Shooting the Moon if enabled.)
- **Match Play**:
  - Multi-hand match continues until at least one player reaches or exceeds `target_score` (default `100`).
  - Lowest cumulative score wins (with clean tie handling).

### 5.2 `HeartsState` Data Structure
- **Single-hand `HeartsState`** (`@derive(Copy)`):
  - `hands: [CardSet; 4]` (32 bytes)
  - `played: CardSet` (8 bytes — union of all cards played so far)
  - `voids: [u8; 4]` (4 bytes — 4-bit suit void mask per seat, updated whenever a player fails to follow suit)
  - `trick: Trick` (~12 bytes)
  - `points_taken: [u8; 4]` (4 bytes — penalty points collected this hand per seat)
  - `phase: HeartsPhase`, `turn: Seat`, `trick_no: u8`, `hearts_broken: bool`, `pass_dir: PassDirection`
  - `deal_id: U128` (optional or stored alongside in `DealRecord` to keep hot state even tighter — see Open Question #3)
  - `rules: HeartsRules` (compact bitflags / 1–2 bytes)
- **Multi-hand `HeartsMatchState`** (`@derive(Copy)`):
  - Cumulative `scores: [i16; 4]`, `hand_no: u16`, `rules: HeartsRules`, current `HeartsState`.

---

## 6. First-Class Game: Spades

### 6.1 Standard Rules (Default Configuration)
- **Players & Partnerships**: 4 seats in 2 fixed partnerships: Team 0 = Seats `{0, 2}` (North/South), Team 1 = Seats `{1, 3}` (East/West); 13 cards each.
- **Dealer & Lead Rotation**: Dealer rotates clockwise each hand; seat left of dealer bids first and leads Trick 1.
- **Bidding Phase**:
  - Each player sequentially bids `0` (Nil) through `13`, or optional `BlindNil` (configurable via `SpadesRules.allow_blind_nil`).
  - Partnership contract = sum of non-nil bids of the two partners.
- **Trick Play**:
  - Must follow led suit if able.
  - **Spades are always trump**.
  - Cannot lead Spades until Spades are broken (a Spade has been played as a trump/discard on a prior trick), unless holding only Spades. (Configurable `must_break_spades: bool`, default `true`.)
  - Trick winner: highest Spade played if any Spade is in the trick; otherwise highest card of the led suit.
- **Scoring**:
  - **Partnership Contract** (non-nil bids combined):
    - If `team_tricks >= team_bid`: score `+(10 * team_bid) + overtricks`, and add `overtricks` to `team_bags`.
    - If `team_tricks < team_bid`: score `-(10 * team_bid)` (set).
  - **Nil / Blind Nil**:
    - Nil taking `0` tricks: `+100`; taking $\ge 1$ tricks: `-100`.
    - Blind Nil taking `0` tricks: `+200`; taking $\ge 1$ tricks: `-200`.
    - Configurable whether failed Nil tricks count toward the partner's contract or as bags (`nil_tricks_count_as_bags`).
  - **Sandbagging Penalty**: whenever `team_bags >= 10`, subtract `100` points and reduce `team_bags` by `10` (configurable `bag_penalty_threshold`, default `10`).
- **Match Play**:
  - Continues until a team reaches `target_score` (default `500`, configurable e.g. `250`/`300`) or drops below optional `min_score` floor (e.g. `-200`), with tie-breaker hand if both teams cross `target_score` tied.

### 6.2 `SpadesState` Data Structure
- **Single-hand `SpadesState`** (`@derive(Copy)`):
  - `hands: [CardSet; 4]`, `played: CardSet`, `voids: [u8; 4]`
  - `trick: Trick`, `bids: [SpadesBid; 4]`, `tricks_won: [u8; 4]`
  - `phase: SpadesPhase`, `dealer: Seat`, `turn: Seat`, `trick_no: u8`, `spades_broken: bool`
  - `rules: SpadesRules`
- **Multi-hand `SpadesMatchState`** (`@derive(Copy)`):
  - `team_scores: [i32; 2]`, `team_bags: [u8; 2]`, `hand_no: u16`, `rules: SpadesRules`, current `SpadesState`.

---

## 7. Extensibility to Other 52-Card Games (Inferred)

To ensure the library genuinely serves a variety of card games without forcing Hearts/Spades assumptions into the core:
- **Layer 1 (`cards.core`)**: `Suit`, `Rank`, `Card`, `CardSet`, `CardList`/`Deck`, `Seat` — completely game-agnostic.
- **Layer 2 (`cards.deal` & `cards.rng`)**: `Xoshiro256`, `DealShape`, `Deal`, `unrank`/`rank` over `U128`, unbiased random dealing, constrained determinization — works for any 52-card partition.
- **Layer 3 (`cards.trick`)**: reusable `Trick`, follow-suit legality helpers, trick-winner evaluation (trump and no-trump), void tracking — directly reusable for **Bridge**, **Whist**, **Oh Hell / Contract Whist**, **Euchre-style** trick games, etc.
- **Layer 4 (`cards.hearts`, `cards.spades`, ...)**: game-specific states, rules, phases, scoring, and baseline policies built cleanly on Layers 1–3.
- **Layer 5 (`cards.sim`)**: parallel Monte Carlo runner and statistical accumulators parameterized over generic simulation kernels/outcomes so any game can run concurrently at full speed.

---

## 8. Monte Carlo Simulation & Multithreading

### 8.1 Multithreaded Execution Model
- Built on Blood's `std.tasks.PoolTasks` (`par_for_chunks_mut` / `par_map_dynamic` / `scope`), automatically scaling to `std.tasks.Tasks.width()` and honoring `BLOOD_THREADS`.
- **Zero lock contention in hot loops**:
  - Work is partitioned into coarse chunks (configurable chunk size or automatic work-stealing via `par_map_dynamic` for variable-length multi-hand matches).
  - Each chunk/worker operates exclusively on local stack state (`Rng`, `GameState`, local `SimStats` accumulator).
  - Per-worker shared output slots (if any) are padded with `std.sync.CachePadded<T>` / `@align(128)` to eliminate false sharing.
  - Partial accumulators are reduced once after parallel completion.
- **Deterministic Reproducibility**:
  - Given the same `master_seed`, `num_trials`, and chunk/trial seeding scheme (deriving per-chunk or per-trial RNG streams deterministically from `(master_seed, chunk_index)` rather than OS thread scheduling order), the simulation produces **bit-identical** aggregate results regardless of thread count or thread interleaving.
  - Unit tests can run the exact same simulation code under `std.tasks.Tasks.Deterministic` as well as `std.tasks.PoolTasks`.

### 8.2 Supported Monte Carlo Workloads (Inferred)
1. **Batch Full-Hand / Full-Match Simulation**:
   - Run `N` independent hands or matches from random deals (via `U128` deal sampling or fast shuffle), or over a caller-supplied list/range of `U128` Deal IDs (enabling paired/common-random-numbers A/B comparison of two strategies on the **exact same deals**!).
   - Track rich summary statistics without storing every game in RAM:
     - Games/hands completed, per-seat / per-team win counts, mean & variance (Welford's online algorithm) of scores, score histograms, Hearts moon-shoot counts, Spades nil/set/bag-penalty counts, and optional capture of extreme/notable `U128` Deal IDs.
2. **In-Game Rollout / Determinization Engine**:
   - Starting from a mid-game `GameState` (or `PlayerView` + determinized hidden hands), evaluate each legal candidate action by running `K` rollouts (single-threaded or parallel across actions/trials) and returning per-action expected value / score statistics.
   - Supports **Common Random Numbers (CRN)**: evaluating all candidate moves against the same determinized worlds to drastically reduce variance.

### 8.3 Built-In Baseline Policies (Inferred)
- **Random Policy**: picks uniformly at random from `legal_moves(state)` using `CardSet.nth_card(rng.below(legal.len()))` — zero allocations, O(1).
- **Fast Heuristic Policies** (for realistic rollouts and benchmarking):
  - **Hearts Heuristic**: simple, fast rule-based pass & play policy (e.g., pass high Spades/Hearts/Aces, duck tricks when safe, dump `Q♠` or high Hearts when void, avoid taking penalty cards unless attempting moon).
  - **Spades Heuristic**: basic hand-strength bidding (high Spades, Aces, Kings, short-suit trumps) + simple trump/follow-suit play.
- **Custom Policy Hook**: clean callback / strategy interface so callers can plug in custom policies, pit Policy A vs. Policy B across seats, or evaluate seat-symmetric matchups.

---

## 9. Performance & Resource Requirements

### 9.1 Hot-Path Guarantees
- **Zero heap allocations** inside:
  - PRNG stepping & unbiased `U128` sampling
  - `unrank` / `rank` and fast dealing
  - `legal_moves`, `apply_play`, trick resolution, and scoring
  - Full single-hand Hearts & Spades simulation loops
  - Enforced via automated tests wrapped with Blood's `@budget(max_heap_allocs: 0)`!
- **Minimal branching & cache efficiency**:
  - `const` lookup tables (binomial coefficients, suit masks, point values) kept read-only so Blood places them directly in `.rodata` without stack copies.
  - `@overflow(wrap)` applied strictly to PRNG / bit-mixing functions; checked arithmetic preserved elsewhere unless profiling identifies a measurable bottleneck.

### 9.2 Built-In Benchmarking & Profiling
- Provide `blood bench` suites (`bench_*` functions) covering:
  - `unrank(id)` and `rank(deal)` throughput (deals/sec).
  - Unbiased random deal generation (indexed and fast-shuffle) throughput.
  - Full 13-trick Hearts hand simulation (random policy and heuristic policy) throughput (hands/sec, single-thread).
  - Full 13-trick Spades hand simulation throughput.
- Provide a multithreaded scaling benchmark/runner measuring aggregate hands/sec across `1, 2, 4, ..., N` cores (targeting near-linear scaling up to physical core count).
- Compatible with `blood build --opt 3 --lto thin` and `BLOOD_CPU=native` for maximum release throughput.

---

## 10. Correctness, Verification & Quality Bar

### 10.1 Automated Test Suite
- **Combinatorics & Bijection Verification**:
  - Exact verification of `D` against known decimal/hex constants for `4×13`, `3×17+1`, `5×10+2`, `2×26`, `10/10/32`.
  - **Exhaustive bijection test** on small decks (e.g., 8 cards dealt `2/2/2/2` = 2,520 deals, and 12 cards dealt `3/3/3/3` = 369,600 deals): enumerate every `id` in `0..D-1`, verify uniqueness, validity, conservation, and `rank(unrank(id)) == id`.
  - **Property-based tests** (`std.Tape`) on full 52-card deals: random `id` in `0..D-1` round-trips through `rank(unrank(id)) == id`; boundary tests at `0`, `1`, `D-2`, `D-1`, and rejection at `D` and `U128.MAX`.
  - **Statistical uniformity test**: verify marginal card-to-seat frequencies and pair co-occurrence across large random samples stay within expected $\chi^2$ bounds.
- **Game Rules & Edge-Case Tests**:
  - Hearts: `2♣` mandatory lead, Trick 1 no-blood rule + all-penalty-hand exception, breaking Hearts (and `Q♠` breaking toggle), forced Hearts lead when holding only Hearts, Shooting the Moon (both scoring modes), `J♦` variant, 4-hand pass rotation, multi-hand match termination & tie handling, 26-point conservation invariant on every hand.
  - Spades: sequential bidding, Nil / Blind Nil success & failure, making vs. setting contracts, bag accumulation & 10-bag `-100` rollover (including multiple rollovers), trump resolution vs. led-suit resolution, Spades-broken lead restriction, match termination.
- **Zero-Allocation Tests**: `@budget(max_heap_allocs: 0)` wrappers verifying zero heap allocations on dealing, unranking, ranking, and full hand simulations.
- **Concurrency & Determinism Tests**:
  - Same seed produces identical results across `BLOOD_THREADS=1` vs. multi-threaded `PoolTasks`.
  - Deterministic test coverage under `std.tasks.Tasks.Deterministic`.
- **Blood Finish Gate**: clean `blood test`, `blood check`, and `blood lint` with zero warnings/errors.

---

## 11. Proposed Blood Package Layout

```text
cards/
├── package.blood          # Package manifest (depends on first-party `uint`)
├── requirements.md        # This specification
└── src/
    ├── core/              # Suit, Rank, Card, CardSet, CardList, Seat
    ├── rng/               # Xoshiro256++ (256-bit state, jumpable, unbiased U128)
    ├── deal/              # DealShape, Deal, U128 bijection (rank/unrank), random & constrained deals
    ├── trick/             # Reusable Trick state, follow-suit & trump resolution helpers
    ├── hearts/            # HeartsRules, HeartsState, HeartsMatchState, PlayerView, policies
    ├── spades/            # SpadesRules, SpadesState, SpadesMatchState, PlayerView, policies
    └── sim/               # Multithreaded Monte Carlo runner, Welford stats, rollout evaluator, benchmarks
```

---

## 12. Open Questions for Your Review

Please let me know your preferences on these points before we begin implementation:

1. **Bijective Deal Numbering Algorithm (`0..D-1` ↔ Deal)**:
   - **Option A (Recommended for speed)**: **Mixed-radix combinadic** — decomposes `id` with just two `U128 / u64` divisions (`C(26,13)` and `C(39,13)`), then runs all 3 hand unrankings in pure `u64` arithmetic + an L1-cached Pascal's triangle. Simplest to generalize to arbitrary `DealShape`s and fastest per deal.
   - **Option B**: **Pavlicek's standard Bridge Deal Numbering** — card-by-card multinomial recursion; matches external Bridge deal numbering tools, but does 128-bit arithmetic inside the 52-card loop (slower unless heavily optimized).
   - Which do you prefer?

2. **Default Hearts Rule Details**:
   - Does discarding `Q♠` break Hearts by default, or only playing a Heart?
   - For single-hand Monte Carlo runs, should the default be **no passing** (`Hold`) while multi-hand matches default to **Left / Right / Across / Hold**?
   - Do you want **3-player** and **5-player** Hearts supported in v1, or 4-player Hearts first (with `DealShape` already supporting arbitrary partitions)?

3. **`deal_id: U128` Placement**:
   - Should `HeartsState` / `SpadesState` store `deal_id: U128` directly inside the state struct (+16 bytes per state), or keep hot `GameState` as lean as possible and hold `deal_id` in an enclosing `Deal` / `MatchRecord` / `ReplayLog`?

4. **Deliverable Scope**:
   - Library-only (`--lib`) + `blood bench` benchmarks, or should we also include a small CLI benchmark/simulation runner binary (e.g., `blood run -- --game hearts --trials 1000000 --seed 42`)?

5. **Monte Carlo Focus**:
   - Are you primarily running **full-game/full-hand batch simulations** (evaluating strategies/rules over millions of deals), **in-game determinized rollouts / ISMCTS** (deciding the best card to play from a mid-game position), or **both**?
