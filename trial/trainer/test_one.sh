#!/bin/bash
# The split and points heads must come out byte for byte as before; the one-output head must train.
set -eu
here=/workspace/taliesin/scratch/blood-net
data=/build/tal-blood/home/net1
out=$here/one-test
mkdir -p "$out"
run() {    # script, out, then the trainer's own arguments
    local script=$1 name=$2
    shift 2
    ~/.local/bin/uv run -q --index https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match \
        --with torch --with safetensors --with numpy python "$here/$script" "$data" "$out/$name.safetensors" "$@" > "$out/$name.log" 2>&1
}
cp "$here/train.py.before-one" "$here/train_before_one.py"
short="--deals 3000 --steps 24 --width 128"
for kind in "plain split" "window12 split" "plain points"; do
    set -- $kind
    run train_before_one.py "old-$1-$2" --net "$1" --heads "$2" $short
    run train.py "new-$1-$2" --net "$1" --heads "$2" $short
    cmp "$out/old-$1-$2.safetensors" "$out/new-$1-$2.safetensors" && echo "$kind: same bytes"
done
for net in window12 plain; do
    for heads in one split; do
        run train.py "learn-$net-$heads" --net "$net" --heads "$heads" --deals 10000 --steps 1500 --width 256
        echo "$net $heads: $(grep -E '^weights' "$out/learn-$net-$heads.log") $(grep TEST "$out/learn-$net-$heads.log")"
    done
done
