"""Make version 2 test files from version 1 ones: to_v2.py SRC DST NAME... [--spoil high|nan]

The averages are worked out here in 64 bits, from the format's table and not from train.py's own sums.
"""
import os
import sys

import numpy as np
from safetensors.numpy import load_file, save_file

args = sys.argv[1:]
spoil = args[args.index("--spoil") + 1] if "--spoil" in args else None
if spoil:
    args = args[:args.index("--spoil")]
src, dst, *names = args
os.makedirs(dst, exist_ok=True)
for name in names:
    f = load_file(f"{src}/{name}.facts.safetensors")
    c = f.pop("counts").astype(np.float64)
    n = np.maximum(c[:, 0, :28].sum(1), 1)[:, None]
    queen = c[:, :, 29] / n
    hearts = (c[:, :, :27] @ np.arange(27.)) / n - 13 * queen
    v = np.stack([hearts, queen, c[:, :, 28] / n, c[:, :, 26] / n, c[:, :, 27] / n], 2).clip(min=0).astype(np.float32)
    illegal = f["legal"] == 255
    v[illegal] = np.nan    # what an unused place holds must not matter
    row, card = np.argwhere(~illegal)[5]
    if spoil == "high":
        v[row, card, 3] = 1.5
    if spoil == "nan":
        v[row, card, 0] = np.nan
    f["chances"] = v
    save_file(f, f"{dst}/{name}.facts.safetensors", {"version": "2"})
    link = f"{dst}/{name}.input.safetensors"
    if not os.path.exists(link):
        os.symlink(f"{src}/{name}.input.safetensors", link)
    print(name, v.shape, "unused places", int(illegal.sum()))
