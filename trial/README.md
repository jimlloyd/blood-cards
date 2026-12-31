# The first net: a trial, from source

Throwaway code that proves the whole path works: Blood makes training data by
simulation, Torch trains a small net on it, and Blood plays the net in the
contest. The versions we keep will be written and reviewed separately.

Run everything from the top of the repo. Steps 2 to 4 take about ten minutes
on a Mac Mini's CPU, most of it training.

## 1. Build

On a Mac you need macOS 15 or later on Apple Silicon, Xcode's Command Line
Tools (`xcode-select --install`), [uv](https://docs.astral.sh/uv/), and Blood
0.0.26:

```
mkdir -p ~/blood26 && cd ~/blood26
curl -fLO https://github.com/anomalyco/blood/releases/download/v0.0.26/blood-0.0.26-macos-arm64.tar.gz
echo "d057a989731a975d68da322a5cee546b72dff5a0553ae9a7df0bf3cdbe2bf028  blood-0.0.26-macos-arm64.tar.gz" | shasum -a 256 -c
tar -xzf blood-0.0.26-macos-arm64.tar.gz
cd -
```

Then:

```
mkdir -p trial/data
~/blood26/blood build cards.trial.main --release -o trial/data/make-data
~/blood26/blood build cards.trialplay.main --release -o trial/data/play
```

Check the build. The largest difference should be about 0.00001, and the
checksum should start `5b85d334`:

```
trial/data/play probe trial/net8.safetensors trial/net8.probe.safetensors
trial/data/make-data trial/data/check 900000 20 1001 50
shasum -a 256 trial/data/check.facts.safetensors
```

## 2. Play the net that's here

`net8.safetensors` was trained on 40,000 deals.

```
trial/data/play trial/net8.safetensors 1000 5
```

The first line should say it beats the heuristic player by about 3.5 points a
hand. The two numbers are how many deals to play and the seed.

## 3. Make training data

```
trial/data/make-data trial/data/train0 0 10000 1001 100
trial/data/make-data trial/data/test 900000 2000 1001 500
```

The numbers are the first deal, how many deals, the seed, and how many
simulations to run for each card. This makes about 660 MB. For the full 40,000
deals, add `train1` from deal 10000, `train2` from 20000 and `train3` from
30000; that makes about 2.3 GB.

The test deals must not overlap the training deals. `train.py` stops if they
do. Keep the seed at 1001 for both, because a deal's number means a different
deal under another seed.

## 4. Train, then play your own net

```
uv run --python 3.12 --with torch --with safetensors --with numpy python trial/train.py trial/data 2 256 trial/data/mine.safetensors
trial/data/play trial/data/mine.safetensors 1000 5
```

The 2 is how many passes to make over the data, and 256 is the net's width, up to
1024. Add
`mps` at the end of the first line to use the Mac's GPU. Two passes over 10,000
deals gave a net that beats the heuristic player by about 2.2 points a hand;
yours will differ a little. The net in step 2 had eight passes over 40,000.

`check.py` rebuilds the net's input in Python and compares it:

```
uv run --python 3.12 --with safetensors --with numpy python trial/check.py trial/data/test 500
```

It should say `bad 0`.

## What has been run

All of it on Linux, on a Mac Mini's CPU, from a fresh clone. On a Mac, step 1
gives the same checksum and the same difference, to the last digit, so the two
can share data. Training on a Mac, with or without `mps`, has not been tried.
