#!/bin/bash
# After --init went in: nets without it are byte for byte the same, one with it starts where the other ended,
# another shape is refused, and a killed run goes on from its part and not from the start.
set -u
here=/workspace/taliesin/scratch/blood-net
data=/build/tal-blood/home/net1
out=$here/one-test
run() {
    local script=$1 name=$2
    shift 2
    ~/.local/bin/uv run -q --index https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match \
        --with torch --with safetensors --with numpy python "$here/$script" "$data" "$out/$name.safetensors" --threads 2 "$@" > "$out/$name.log" 2>&1
}
small="--net window12x2 --heads split --deals 3000 --width 128"
rm -f "$out"/init-*
run train.py.before-init init-old $small --steps 240
run train.py init-none $small --steps 240
cmp "$out/init-old.safetensors" "$out/init-none.safetensors" && echo "without --init: same bytes"
run train.py init-on $small --steps 240 --seed 2 --lr 1e-3 --init "$out/init-none.safetensors"
echo "ended: $(grep TEST "$out/init-none.log")"
grep "start from" "$out/init-on.log"
echo "went on: $(grep TEST "$out/init-on.log")"
run train.py init-wrong $small --width 256 --steps 24 --init "$out/init-none.safetensors"
echo "another width: exit $?, $(grep -c 'size mismatch' "$out/init-wrong.log") mismatches named"
run train.py init-cut $small --steps 240 --seed 2 --lr 1e-3 --init "$out/init-none.safetensors" &
until [ -f "$out/init-cut.safetensors.part" ]; do sleep .2; done
pkill -f "$out/init-cut.safetensors"
wait
run train.py init-cut $small --steps 240 --seed 2 --lr 1e-3 --init "$out/init-none.safetensors"
grep -E "goes on|start from" "$out/init-cut.log"
cmp "$out/init-on.safetensors" "$out/init-cut.safetensors" && echo "killed and gone on: same bytes"
