#!/bin/bash
# After version 2 files went in: version 1 trains as before, the same deals as version 2 give the same targets and
# the same scores, one folder can hold both, and a bad number stops the run.
set -u
here=/workspace/taliesin/scratch/blood-net
data=/build/tal-blood/home/net1
tmp=/build/tal-blood/home/v2-test
out=$here/one-test
py() {
    ~/.local/bin/uv run -q --index https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match \
        --with torch --with safetensors --with numpy python "$@"
}
run() {
    local script=$1 dir=$2 name=$3
    shift 3
    py "$here/$script" "$dir" "$out/$name.safetensors" --threads 2 "$@" > "$out/$name.log" 2>&1
}
small="--net window12x2 --heads split --deals 3000 --width 128 --steps 240"
rm -f "$out"/v2-*
py "$here/to_v2.py" "$data" "$tmp/two" train0 val test
run train.py.before-v2 "$data" v2-before $small
run train.py "$data" v2-one $small
run train.py "$tmp/two" v2-two $small
for n in before one two; do echo "$n: $(grep TEST "$out/v2-$n.log")"; done
cmp "$out/v2-before.safetensors" "$out/v2-one.safetensors" && echo "version 1: same bytes"
py - "$here/train.py" "$data" "$tmp/two" <<'P'
import ast, sys
import numpy as np, torch
from safetensors.torch import load_file
tree = ast.parse(open(sys.argv[1]).read())
tree.body = [b for b in tree.body if isinstance(b, ast.FunctionDef) and b.name in ("averages", "targets")]
space = {"np": np, "torch": torch, "PTS": np.arange(27, dtype=np.float32)}
exec(compile(tree, "train.py", "exec"), space)
for name in ("train0", "val", "test"):
    x = load_file(f"{sys.argv[2]}/{name}.input.safetensors")["input"]
    one, two = (load_file(f"{d}/{name}.facts.safetensors") for d in sys.argv[2:4])
    (y1, e1), (y2, e2) = space["targets"](one, x), space["targets"](two, x)
    m = one["legal"] != 255
    print(name, "rows", len(x), "largest gap: targets", float((y1 - y2)[m].abs().max()), "edge", float((e1 - e2)[m].abs().max()))
P
mkdir -p "$tmp/both"
for n in val test train0; do for k in facts input; do ln -sf "$tmp/two/$n.$k.safetensors" "$tmp/both/"; done; done
for k in facts input; do ln -sf "$data/train1.$k.safetensors" "$tmp/both/"; done
run train.py "$tmp/both" v2-both --net window12x2 --heads split --deals 13000 --width 128 --steps 24
echo "both kinds in one folder: $(grep -o '"deals": [0-9]*}*' "$out/v2-both.log" | tail -1) $(grep TEST "$out/v2-both.log")"
for how in high nan; do
    py "$here/to_v2.py" "$data" "$tmp/$how" train0 val test --spoil $how > /dev/null
    run train.py "$tmp/$how" v2-$how $small
    echo "$how: exit $?, $(tail -1 "$out/v2-$how.log")"
done
