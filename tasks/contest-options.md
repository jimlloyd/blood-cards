# Task: propose ways to measure which of two Hearts players is stronger

This is a design question. Write no code. Answer in one document.

## The setting

We're building a line of neural nets that play four-player Hearts, each for itself. At any time there is a **baseline**, the best net so far, and a **candidate**, a new one. We want to measure how much stronger or weaker the candidate is, so that we know whether it becomes the new baseline. An Elo-like number for the relative strength was used before, and we'd like something of that kind, but you may argue for another measure.

What we have:

- A simulator that plays full hands very fast for simple rule-based players, about a million hands a second on one core. A net will be far slower, perhaps by a hundred times or more, so the number of net decisions is the main cost.
- Any player can be put in any seat. Deals come from a seed, so the same deal can be played again and again. A player may or may not be deterministic.
- A deal can be played as a single hand (each seat gets 0 to 26 points, low is good; one player taking all 26 gives the other three 26 each instead) or as part of a match, which runs hand after hand until someone reaches 100 points, and the lowest total wins.
- No passing of cards at first. It comes later.

## Two designs we already know

1. **Five games to a deal.** Play the deal once with the baseline in all four seats. Then play it four more times, with the candidate in one seat each time and the baseline in the other three. For each seat, compare the candidate's score with what the baseline scored in that seat.
2. **Six games to a deal.** Play the deal once for each way of giving two of the four seats to the candidate and two to the baseline.

## What we want from you

Propose **four to six other designs**, or real variations on these two, that differ from each other in kind. For each:

- **How it works**, in a few sentences: what is played, who sits where, and what is compared with what.
- **What number comes out**, how its error is worked out, and how to turn it into an Elo-like rating if that makes sense.
- **What it costs**: games to a deal, and net decisions to a deal, counting both players' decisions.
- **How well it cancels luck**: which luck of the deal and of the seat drops out, and which stays.
- **What it gets wrong**: a case where it would name the wrong player, or call two different players equal. Say what question it really answers, for example "is one candidate among three baselines better off?" against "is a table of candidates better?". These can have different answers in a game with four players, and we want to know when.

Then:

- **Say what is wrong with the two designs above**, if anything.
- **Recommend one** for deciding whether a candidate replaces the baseline, and say what would change your mind. If two designs together are better than one, say so.
- **Say when to stop**: a fixed number of deals, or a test that stops early when the answer is clear, and what that does to the error.
- **Say how to notice** that the candidate beats the baseline but loses to an older net.
- Name anything important we haven't asked about.

Be concrete. Where you give a figure, say if you worked it out or guessed it. Where you rely on a known method, name it. Aim for 1,000 to 1,500 words.
