# Brief: a fair contest between two Hearts players

Propose ways to measure how much stronger one Hearts-playing program is than another. This is brainstorming for a design choice. No code is wanted.

## The setting

We are training Hearts-playing neural nets in generations. At any time there is a **baseline**, the best net so far, and a **candidate**, the new one. We run a contest between these two only, and we want to know their relative strength, not just which one won. If the candidate is better, it becomes the baseline.

- Four players, 52 cards, 13 tricks, no passing for now. Each heart costs a point and the queen of spades 13, so a hand has 26 points. Low is good. Taking all 26 ("shooting the moon") gives 0 to the shooter and 26 to each other player.
- A "game" below means one hand played out from one deal. A full match, played to 100 points, is also possible: several hands, lowest total wins.
- We control everything: any deal can be replayed exactly, any player can sit in any seat, and random choices inside a player can be given a fixed seed. Dealing is free. The cost is the players' decisions, and a player that searches (runs simulations before each card) may cost thousands of times more per decision than a bare net.
- Players see only what a real player would see.
- Hearts isn't a two-player game: a player's score depends on who the other three are, and two copies of one player at a table are not a team.

## What has been considered

**A. Five games per deal** (the project owner's own idea). Play a deal once with the baseline in all four seats. Then play the same deal four more times, with the candidate in one seat each time and the baseline in the other three. For each seat, compare the candidate's result with what the baseline got in that seat.

**B. Six games per deal** (what his 2018 program did). Two seats for each player, in all six arrangements of the same deal. Add up each player's points.

He used an **Elo** difference as the measure of relative strength: `400 * log10(p / (1 - p))`, where p is the candidate's expected share of wins.

## What to write

1. **Your own proposals:** two to four kinds of contest that differ in a real way, not just in size. For each: how it works, what it measures exactly, what it costs in games, what it's good at, and how it could mislead us.
2. **An honest reading of A and B:** what each measures, its strong and weak points, and any change that would improve it.
3. **From points to strength:** Hearts gives points, and four players share a table. Say how you would get an Elo-like number out of your contests, or what you would report in its place, and how you would give the uncertainty. Say what counts as one independent sample.
4. **When to stop, and when to promote:** how many deals, fixed or decided as you go, and the rule for calling the candidate the new baseline.
5. **The generation problem:** what could go wrong over many generations if every contest is only "new against last".
6. **Your one recommendation,** and what evidence would change your mind.

Work it out for yourself. If you state a number, say whether you calculated it, simulated it or guessed it. If you cite a paper or a known method, say whether you opened the source or are working from memory. Plain words, at most 1,200 words.
