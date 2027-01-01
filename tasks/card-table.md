# Task: a hand of Hearts on a table

You're writing a small desktop program in Blood, on Blood's own `ui` package. Today `window/` draws one card and plays it when it's clicked. Turn it into a whole table: a hand of 13 cards, three hands face down, and the trick in the middle.

This is a trial of the look. Someone will run it on a Mac and say whether they'd enjoy playing cards on it. So it has to be right, and it also has to look good: like real cards on a real table, tidy, and easy to read at a glance.

You can't run code here, so stay close to what the example and the signatures below show. Don't guess at a function that isn't in them.

## What must be true when you're done

Replace `window/src/main.blood` and `window/src/main_tests.blood`. Nothing else changes. Everything stays in `namespace cardwindow`, in the one file `main.blood`.

**1. These types and values, with these names.** The tests use them.

```
@derive(Copy, Eq) pub enum Suit { Clubs, Diamonds, Spades, Hearts }
@derive(Copy, Eq) pub struct Card { suit: Suit, rank: u8 }             // rank 2 to 14; 11 is the jack, 14 the ace
@derive(Copy, Eq) pub enum Seat { South, West, North, East }           // the person at the window is South
@derive(Copy, Eq) pub enum Msg { Play { card: Card }, Again }
@derive(Copy, Eq) pub struct Table { played: Option<Card> = .None }    // the card South has played

pub const WINDOW_W: f32
pub const WINDOW_H: f32
pub const HAND: [Card; 13]
pub const BACKS: u64 = 12
pub fn can_play(s: Table, card: Card) -> bool
pub fn draw(s: Table, mut v: ui.View<Msg>)
pub fn on(mut s: Table, move msg: Msg, mut _cmds: ui.Cmds<Msg>)
pub fn main() -> u8
```

The window is at most 1200 by 800 points.

**2. The position is fixed.** It's the first trick of a hand. West led the 2 of clubs, North played the 9 and East the king. South plays last. South's hand, in this order:

- clubs 4, 8, queen
- diamonds 3, 10, king, ace
- spades 5, queen, ace
- hearts 2, 7, jack

The other three hold 12 cards each.

**3. The rule.** Clubs were led and South has clubs, so only a club can be played, and only until one has been. `can_play` is the one place that says so.

**4. The hand** is fanned along the bottom: upright cards in one row, each overlapping the one before, with at least 36 points of every card showing. That strip has to show the card's rank and suit, "10" included.

**5. Cards South can't play are dimmed** while it's South's turn. Dim them with darker paper, not with opacity: the cards overlap, and a see-through card shows the one beneath it. Cards South can play light up under the pointer, and dimmed ones don't. Once South has played, nothing is dimmed and nothing lights up.

**6. Every card in the hand takes clicks, dimmed ones too.** All 13 send `.Play { card }`, and `on` ignores it when `can_play` says no. If a dimmed card had no `on_click`, a click on it would go through to the card beneath and play that one.

**7. A played card** leaves the hand and lies in front of South in the trick. The other cards stay where they were. There's then a button that says "Start again", which sends `.Again` and puts the card back. It's there only once a card has been played.

**8. The table.** North's cards are across the top, and West's and East's down the sides, all face down and overlapping. The trick is in the middle, each card on the side of the player who played it, and nothing lies over it. North's and South's cards are on the window's centre line, and West's and East's are the same distance from it. One line of text says whose turn it is, or which card was played.

**9. These keys, in this nesting,** because the tests find things by them. Sizes, gaps, colours and everything else about the look are yours.

```
felt                              v.col, the whole window
  north                           v.stack
    0 .. 11                       v.row_ix, which holds:
      back                        one card, face down
  middle                          v.row
    west                          v.stack, the same inside as north
    trick                         v.stack
      west, north, east, south    v.row, which holds:
        card                      one card, face up; south only once it's been played
    east                          v.stack, the same inside as north
  bar                             v.row: the line of text, and the button
    again                         v.button
  hand                            v.stack
    0 .. 12                       v.row_ix, by place in HAND, which holds:
      card                        one card, face up
```

## How to do it in `ui`

We tried these, and they work:

- **Overlapping cards.** Children of a `v.stack` lie over each other, and later ones are on top. To put one at a place, wrap it in a row that hugs it, with the place as padding: `v.row_ix(i, ui.Box { w: .Hug, pad: ui.Insets { left: x, top: y } }) { mut v => ... }`. The wrapper's empty part lets clicks through. Give the stack itself a fixed width and height.
- **Don't turn anything.** `ui.Style` has a `rotation`, but at most four boxes in a window can be turned at once, and clicks ignore the turn. West's and East's cards are simply wider than they're tall. The rank in a card's bottom corner stays upright.
- **A box fills the width unless told otherwise.** A row inside a centred column has its children at the left unless it has `justify: .Center`.
- **Suits** are text: ♣ ♦ ♠ ♥. They come out in the colour you give them: `0x1A1A1A` for black and `0xC8102E` for red.
- **A table of names is a top-level `const`.** Inside a function, `const` isn't allowed, and returning a `str` from a local array is refused.
- **Blood has no `as`.** `i.to_f32()` turns a `u64` into an `f32`, and `card.rank.to_u64()` makes a rank into an index.
- **Repeated keys** are fine in different parents, and not in the same one.

From `ui`, as `blood show` prints them, shortened. These are from Blood 0.0.26, Copyright (c) 2026 Anomaly, under the MIT licence.

```
pub struct Box {          // @derive(Copy)
    style: ui.StyleId = ui.StyleId.none()
    w: ui.Sizing = ui.Sizing.Fill
    h: ui.Sizing = ui.Sizing.Hug
    gap: f32 = 0.0
    align: ui.Align = ui.Align.Start          // across
    justify: ui.Justify = ui.Justify.Start    // along, when there's room left
    pad: ui.Insets = ui.Insets.unset()        // wins over Style.pad
}
pub enum Sizing { Fixed { pt: f32 }, Fill, Hug }
pub enum Align { Start, Center, End, Baseline }
pub enum Justify { Start, Center, End, SpaceBetween, SpaceAround, SpaceEvenly }
pub struct Insets { left: f32 = 0.0, top: f32 = 0.0, right: f32 = 0.0, bottom: f32 = 0.0 }
pub fn Insets.all(pt: f32) -> ui.Insets
pub fn Insets.xy(x: f32, y: f32) -> ui.Insets

pub struct Style {        // @derive(Eq, Hash, Copy); these are only some of its fields
    pad: ui.Insets
    radius: f32 = 0.0
    border_w: f32 = 0.0
    bg: Option<ui.Color> = Option.None
    hover_bg: Option<ui.Color> = Option.None
    pressed_bg: Option<ui.Color> = Option.None
    border: Option<ui.Color> = Option.None
    hover_border: Option<ui.Color> = Option.None
    color: Option<ui.Color> = Option.None     // of text
    font: ui.Font = ui.Font {}
    shadow_blur: f32 = 0.0
    shadow_dy: f32 = 0.0
    shadow_alpha: f32 = 0.0
}
pub struct Font { size_pt: f32 = 0.0, face: u8 = 0u8 }    // some of its fields; faces: ui.FACE_REGULAR, ui.FACE_SEMIBOLD, ui.FACE_BOLD
pub fn Color.from_rgb(rgb: u32, a: f32) -> ui.Color

pub fn View.style<Msg>(mut v: ui.View<Msg>, s: ui.Style) -> ui.StyleId
pub fn View.col<Msg>(mut v: ui.View<Msg>, key: str, b: ui.Box, body: |mut ui.View<Msg>| -> ())
pub fn View.row<Msg>(mut v: ui.View<Msg>, key: str, b: ui.Box, body: |mut ui.View<Msg>| -> ())
pub fn View.stack<Msg>(mut v: ui.View<Msg>, key: str, b: ui.Box, body: |mut ui.View<Msg>| -> ())
pub fn View.row_ix<Msg>(mut v: ui.View<Msg>, ix: u64, b: ui.Box, body: |mut ui.View<Msg>| -> ())
pub fn View.rect<Msg>(mut v: ui.View<Msg>, key: str, b: ui.Box)
pub fn View.text<Msg>(mut v: ui.View<Msg>, key: str, text: str, style: ui.StyleId)
pub fn View.on_click<Msg>(mut v: ui.View<Msg>, move msg: Msg)
```

A button is `v.button("again", "Start again", .Again)`. A `StyleId` is good for one frame: make it inside `draw`, or in a function `draw` calls.

## What to leave alone

- No real game: no dealing, no other players that think, no score, no net. Don't use the card library in `src/`.
- No animation and no sound.
- Don't change `package.blood`, and don't silence a lint finding. A function that only this file uses is `priv fn`.
- No comments that cite this task or a review, and none that say what the next line does.

## Tests to add

`window/src/main_tests.blood` becomes this file, as it is. The main test suite doesn't reach `window/`: to run these, run `blood test`, `blood check` and `blood lint` inside that folder. All three must be clean.

```
namespace cardwindow

priv fn hand_id(at: u64) -> ui.Id { ui.key("felt").child("hand").index(at).child("card") }
priv fn trick_id(seat: Seat) -> ui.Id {
    let place = match seat { .South => "south", .West => "west", .North => "north", .East => "east" }
    ui.key("felt").child("middle").child("trick").child(place).child("card")
}
priv fn back_id(seat: Seat, at: u64) -> ui.Id {
    let felt = ui.key("felt")
    let pile = match seat {
        .North => felt.child("north")
        .West => felt.child("middle").child("west")
        .East => felt.child("middle").child("east")
        .South => return ui.Id.none()
    }
    pile.index(at).child("back")
}
priv fn again_id() -> ui.Id { ui.key("felt").child("bar").child("again") }

/// `on` in the shape `Scene.input_with` takes.
priv fn on_back(mut s: Table, move msg: Msg, move cmds: ui.Cmds<Msg>) -> ui.Cmds<Msg> {
    on(mut s, move msg, mut cmds)
    move cmds
}

priv fn open(s: Table) -> ui.Scene<Msg> {
    let w = ui.Scene.open<Msg>(1024, WINDOW_W, WINDOW_H)
    w.prefer(.Instant)
    show(mut w, s)
    move w
}

priv fn show(mut w: ui.Scene<Msg>, s: Table) {
    let shell = ui.Window.headless(.Dark)
    let _ = w.step_with(s, mut shell, ui.OutlineText {}, draw)
}

/// Presses and lets go of the left button at a point of the window, and draws again.
priv fn click(mut w: ui.Scene<Msg>, mut s: Table, x: f32, y: f32) {
    w.input_with(mut s, .Down { x, y }, draw, on_back)
    w.input_with(mut s, .Up { x, y }, draw, on_back)
    show(mut w, s)
}

priv fn rect(w: ui.Scene<Msg>, id: ui.Id) -> ui.Rect {
    let .Some(r) = w.rect_of(id) else { assert false; return ui.Rect.new(0.0, 0.0, 0.0, 0.0) }
    r
}

priv fn inside(r: ui.Rect) -> bool {
    r.w > 0.0 && r.h > 0.0 && r.x >= 0.0 && r.y >= 0.0 && r.x + r.w <= WINDOW_W && r.y + r.h <= WINDOW_H
}

priv fn apart(a: ui.Rect, b: ui.Rect) -> bool {
    a.x + a.w <= b.x || b.x + b.w <= a.x || a.y + a.h <= b.y || b.y + b.h <= a.y
}

priv fn middle(r: ui.Rect) -> f32 { r.x + r.w / 2.0 }

priv fn near(a: f32, b: f32) -> bool { a - b < 2.0 && b - a < 2.0 }

test "table: the whole hand is in the window, in order, and every card shows its corner" {
    let w = open(Table {})
    for i in 0u64..13 {
        let r = rect(w, hand_id(i))
        assert inside(r)
        assert r.h > r.w
        if i > 0 { assert r.x - rect(w, hand_id(i - 1)).x >= 36.0 }
    }
}

test "table: each of the other three holds twelve cards, and nothing lies on the trick" {
    let w = open(Table { played: .Some(HAND[1]) })
    let seats: [Seat; 4] = [.South, .West, .North, .East]
    for seat in seats {
        let t = rect(w, trick_id(seat))
        assert inside(t)
        for i in 0u64..13 { if i != 1 { assert apart(t, rect(w, hand_id(i))) } }
        for other in seats {
            if other == .South { continue }
            for i in 0..BACKS {
                let b = rect(w, back_id(other, i))
                assert inside(b)
                assert apart(t, b)
            }
            assert w.rect_of(back_id(other, BACKS)) is .None
        }
    }
    assert BACKS == 12
    for seat in [Seat.South, .North] { assert near(middle(rect(w, trick_id(seat))), WINDOW_W / 2.0) }
    assert near(middle(rect(w, trick_id(.West))) + middle(rect(w, trick_id(.East))), WINDOW_W)
    assert rect(w, trick_id(.West)).x < rect(w, trick_id(.North)).x
    assert rect(w, trick_id(.North)).x < rect(w, trick_id(.East)).x
    assert rect(w, trick_id(.North)).y < rect(w, trick_id(.South)).y
}

test "table: a click on any part of a card that shows plays it if it's legal, and never the card under it" {
    for i in 0u64..13 {
        for at in [0.1f32, 0.5, 0.9] {
            let s = Table {}
            let w = open(s)
            let r = rect(w, hand_id(i))
            let shows = if i < 12 { rect(w, hand_id(i + 1)).x - r.x } else { r.w }
            click(mut w, mut s, r.x + shows * at, r.y + r.h * at)
            if HAND[i].suit == .Clubs {
                assert s.played == .Some(HAND[i])
                assert w.rect_of(hand_id(i)) is .None
                assert w.rect_of(trick_id(.South)) is .Some(_)
            } else {
                assert s.played is .None
                assert w.rect_of(hand_id(i)) is .Some(_)
                assert w.rect_of(trick_id(.South)) is .None
            }
        }
    }
}

test "table: only one card can be played, and Start again puts it back" {
    let s = Table {}
    let w = open(s)
    assert w.rect_of(again_id()) is .None
    let first = rect(w, hand_id(0))
    click(mut w, mut s, first.x + 10.0, first.y + 20.0)
    assert s.played == .Some(HAND[0])
    let next = rect(w, hand_id(1))
    click(mut w, mut s, next.x + 10.0, next.y + 20.0)
    assert s.played == .Some(HAND[0])
    let b = rect(w, again_id())
    assert inside(b)
    click(mut w, mut s, b.x + b.w / 2.0, b.y + b.h / 2.0)
    assert s.played is .None
    assert w.rect_of(hand_id(0)) is .Some(_)
}

test "table: the hand is the one the task names" {
    let clubs: [u8; 3] = [4, 8, 12]
    let diamonds: [u8; 4] = [3, 10, 13, 14]
    let spades: [u8; 3] = [5, 12, 14]
    let hearts: [u8; 3] = [2, 7, 11]
    for i in 0u64..3 { assert HAND[i] == Card { suit: .Clubs, rank: clubs[i] } }
    for i in 0u64..4 { assert HAND[3 + i] == Card { suit: .Diamonds, rank: diamonds[i] } }
    for i in 0u64..3 { assert HAND[7 + i] == Card { suit: .Spades, rank: spades[i] } }
    for i in 0u64..3 { assert HAND[10 + i] == Card { suit: .Hearts, rank: hearts[i] } }
}

test "table: the other cards stay where they were when one is played" {
    let before = open(Table {})
    let after = open(Table { played: .Some(HAND[1]) })
    let rest: [u64; 12] = [0, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
    for i in rest { assert near(rect(before, hand_id(i)).x, rect(after, hand_id(i)).x) }
}

test "table: the piles are even about the centre line" {
    let w = open(Table {})
    assert near(middle(rect(w, back_id(.North, 0))) + middle(rect(w, back_id(.North, BACKS - 1))), WINDOW_W)
    assert near(middle(rect(w, hand_id(0))) + middle(rect(w, hand_id(12))), WINDOW_W)
    assert near(middle(rect(w, back_id(.West, 0))) + middle(rect(w, back_id(.East, 0))), WINDOW_W)
}
```
