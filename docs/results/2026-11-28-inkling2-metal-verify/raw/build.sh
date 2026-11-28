#!/bin/bash
# endor --load cpu, lane ink-metal-verify: the Metal bench examples and the Metal CLI (with the verify-pass trace line); own target dir.
set -uo pipefail
W=/opt/code/intarsiaml/.worktrees/ink-metal-verify
cd $W
for v in $(env | grep -oE '^INTARSIA_[A-Z0-9_]+'); do unset $v; done
# shared-target hazard (#12548): this target came from another worktree, so touch our sources before building
find crates kernels -name '*.rs' -o -name '*.metal' -o -name '*.h' | xargs touch
echo "[build] $(date +%T) git $(git rev-parse --short HEAD) dirty $(git status --porcelain crates kernels | wc -l | tr -d ' ')"
CARGO_TARGET_DIR=$W/target cargo build --release -p intarsia-backend-metal --example ink_p12_bench --example inkmoe_bench --example ink_attn_bench --example ink_ctrl_bench 2>&1 | grep -E '^error|Finished' | tail -5
for e in ink_p12_bench inkmoe_bench ink_attn_bench ink_ctrl_bench; do cp $W/target/release/examples/$e $W/.scratch/bin/$e; done
echo "[build] examples rc $? $(date +%T)"
CARGO_TARGET_DIR=$W/target cargo build --release -p intarsia-cli --features metal 2>&1 | grep -E '^error|Finished' | tail -3
cp $W/target/release/intarsia $W/.scratch/bin/intarsia-v && md5 $W/.scratch/bin/intarsia-v
echo "[build] done $(date +%T)"
