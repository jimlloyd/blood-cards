# Trainer

Trains a neural net to play Hearts from the decisions that `--mode data` saves. For each legal card the net learns what the simulations found, and the net saved is the one that chose best on deals it wasn't trained on.

## Train a net

From the top of the repo, with [uv](https://docs.astral.sh/uv/):

```
uv run --project trainer python -m trainer.train DATA_DIR OUT.safetensors --net window12x2 --deals 40000 --steps 18600 --width 512 --device mps
```

`--device` is `cpu` unless you say `mps` (a Mac) or `cuda`. `--help` lists the other options and `trainer/train.py` has their defaults.

- **If it's stopped,** run the same command again. It goes on from `OUT.safetensors.part`. If you change any option, it starts over.
- **`--init NET`** starts from a net you already have, of the same `--net` and `--width`. The result is never worse than that net on the validation deals.
- **Weights & Biases** is optional: set `WANDB_PROJECT` and add `--extra wandb` after `uv run`. It gets the scores, the settings (file paths included) and how busy the machine is, but no source code, git remote or console text.

On a machine without a GPU, this gets the smaller CPU build of Torch and installs nothing in the repo:

```
uv run --index https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match --with torch --with safetensors --with numpy --with pytest python -m trainer.train DATA_DIR OUT.safetensors
```

## Watch a labelling run

While `--mode data` fills a folder with parts, this reports each one when it's finished:

```
WANDB_PROJECT=NAME uv run --project trainer --extra wandb python -m trainer.watch_labels FOLDER
```

It prints a line for each part and logs it to Weights & Biases: decisions, deals, seconds since the part before it, and averages that would show bad labels early. `points`, `queen`, `win`, `my_moon` and `other_moon` are over the legal cards. `gap` is how much better the best card's edge is than the next best's, over the decisions.

Without `WANDB_PROJECT` it only prints, and doesn't need `--extra wandb`. It only reads the folder. It looks every 30 seconds (`--every`), and runs until ctrl-C or for `--parts N` parts. If you start it again, it reports every part again, in a new Weights & Biases run. A part that's made again after it was reported isn't reported again.

## What goes in

`DATA_DIR` holds `train0`, `train1` and so on, `val` and `test`. Each is two files, `.input.safetensors` and `.facts.safetensors`. `val` picks the net to keep, and `test` is scored once, at the end. No deal may be in two of the three.

`--deals N` trains only on deals numbered below N, and it's 40,000 unless you say otherwise. If that leaves no deals, the run stops and says so. `val` and `test` are always used whole.

Two kinds of facts file work, and a folder may mix them:

| Version | Tensor | What it holds for each legal card |
|---|---|---|
| 1 | `counts` | how many worlds ended each way |
| 2 | `chances` | averages: the hearts I take, and the chances of the queen of spades, winning the trick, my moon and another's moon |

## What comes out

`OUT.safetensors` holds the weights. The input is the 525 numbers of `net_input`, divided by 255. The output is 5 numbers for each of the 52 cards:

| Output | What it says |
|---|---|
| 0 | the hearts I end the hand with / 13, the ones I've already taken included |
| 1 | I win this trick |
| 2 | I shoot the moon |
| 3 | someone else does |
| 4 | I take the queen of spades |

Outputs 1 to 4 go through a sigmoid to become chances. From them comes the edge, how many points better than the other three's average I end: `(26 - 4 * (13 * hearts + 13 * queen) + 156 * moon - 52 * other) / 3`, where `hearts` is output 0. The best card is the one with the most.

There are two nets. `plain` is two hidden layers over the whole input. `window12x2` reads 12 ranks of a suit at a time with the same weights for all four suits, then a dense layer.

It prints three scores: `rmse`, how far off the edges are; `gives_up`, how many points a decision the net's choice costs, by the simulations' count; and `loss`, what training makes smaller. The net with the lowest `gives_up` is kept.

## Run the tests

```
uv run --project trainer python -m pytest trainer/tests -q
uv run --project trainer bash trainer/tests/mutants.sh
```

The second breaks the trainer one line at a time and checks that a test notices. Without a GPU, put the longer `uv run` from above in place of `uv run --project trainer`.
