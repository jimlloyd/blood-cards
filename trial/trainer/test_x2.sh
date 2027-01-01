#!/bin/bash
# After the height-2 layer went in: the older nets are still byte for byte the same, and the new one trains.
set -eu
here=/workspace/taliesin/scratch/blood-net
data=/build/tal-blood/home/net1
out=$here/one-test
run() {
    local script=$1 name=$2
    shift 2
    ~/.local/bin/uv run -q --index https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match \
        --with torch --with safetensors --with numpy python "$here/$script" "$data" "$out/$name.safetensors" "$@" > "$out/$name.log" 2>&1
}
for kind in "plain split" "window12 split" "plain points"; do
    set -- $kind
    run train.py "x2-$1-$2" --net "$1" --heads "$2" --deals 3000 --steps 24 --width 128
    cmp "$out/old-$1-$2.safetensors" "$out/x2-$1-$2.safetensors" && echo "$kind: same bytes"
done
run train.py x2-size --net window12x2 --heads split --deals 3000 --steps 24 --width 512
echo "width 512: $(grep -E '^weights' "$out/x2-size.log")"
run train.py learn-window12x2-split --net window12x2 --heads split --deals 10000 --steps 1500 --width 256
echo "window12x2 split: $(grep -E '^weights' "$out/learn-window12x2-split.log") $(grep TEST "$out/learn-window12x2-split.log")"
