**Proposal: the training file when a simulated hand stops early (version 2).** A design for Gwydion to read; nothing is built. When a hand stops at the net's guess, there's no final score to count, so the `counts` table can't hold it. The net's guess is made of chances, and those can be averaged.

**What changes.** In the facts file, `counts` (13 cards x 30 columns, 780 bytes a decision) gives way to `chances`, 13 cards x 5 numbers as `F32`, 260 bytes. Each number is the average over the simulated hands:

| Column | What it says | A hand that reached the end | A hand that stopped |
|---|---|---|---|
| 0 | hearts I take in the whole hand, 0 to 13 | the count | the net's number x 13 |
| 1 | I take the queen of spades | 0 or 1 | the net's chance |
| 2 | I win this trick | 0 or 1 | 0 or 1: the trick is always over by then |
| 3 | I shoot the moon | 0 or 1 | the net's chance |
| 4 | someone else shoots | 0 or 1 | the net's chance |

- **At a stop, all the net's numbers come from one card,** the one it scores best. Taking the best of each number separately would describe a hand nobody plays.
- **What's already settled at a stop replaces the net's guess** (Gwydion): the queen already taken, a moon already ruled out, the hearts I already hold as a floor.
- **One net picks the card at a stop and a second net scores it** (Gwydion), which should take out much of the optimism below. The extra seeds in #22 supply the second net.
- **The card played is the one with the best average edge,** worked out from columns 0, 1, 3 and 4 as the trainer does now.
- The header says `version` 2 and names how the hands were finished and which net did it, by the hash of its file. The input file and the other nine tensors stay as they are.

**Old and new files can train one net.** All five numbers can be worked out exactly from version 1's counts, so the trainer turns either file into the same targets.

**What it costs**
- **The spread of outcomes is lost.** Version 1 keeps the whole tally; this keeps averages. Jim's two-curve idea would still need version 1 files, or a net that predicts the spread.
- **It needs a net with five outputs a card** (`--heads split`). A four-output net gives points without saying which were the queen.
- **The net's optimism goes into the data.** Gwydion measured its value at a stop as about 0.9 points too high. If every card is raised equally the choice of card doesn't change, but I haven't measured whether they are.

**When to build it.** Not yet. The bar is Gwydion's: stopping early must beat `simulating:1000`, not only `simulating:100`. Stopping early at 40 simulations takes about 9 ms a decision, and `simulating:100` takes 0.3 ms. So if 1,000 simulations play as well, version 1 files give equal data for about a third of the time, with nothing to build. Both matches are being played with `split-40k-18k`.

*(Edited after [Gwydion's read](https://github.com/rheged-project/blood-cards/issues/23#issuecomment-8245244745): the two rules marked with Gwydion's name, and the higher bar.)*

🤖 Generated with [Claude Code](https://claude.com/claude-code)
