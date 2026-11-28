#!/bin/bash
# endor --load cpu, lane ink-metal-verify: the bench examples, the Metal test binaries (inkmoe, inkling2_attn, rows_exact) and the
# CLI with the two scheduling opt-ins (INTARSIA_INK_ATTN_ROWFAST, INTARSIA_INK_MOE_UPF); own target dir.
set -uo pipefail
W=/opt/code/intarsiaml/.worktrees/ink-metal-verify
cd $W
for v in $(env | grep -oE '^INTARSIA_[A-Z0-9_]+'); do unset $v; done
echo "[build] $(date +%T) git $(git rev-parse --short HEAD) dirty $(git status --porcelain crates kernels | wc -l | tr -d ' ')"
CARGO_TARGET_DIR=$W/target cargo build --release -p intarsia-backend-metal --example inkmoe_bench --example ink_attn_bench 2>&1 | grep -E '^error|^warning: unused|Finished' | tail -5
for e in inkmoe_bench ink_attn_bench; do cp $W/target/release/examples/$e $W/.scratch/bin/$e; done
CARGO_TARGET_DIR=$W/target cargo test --release -p intarsia-backend-metal --test inkmoe --test inkling2_attn --test rows_exact --no-run 2>&1 | grep -E '^error|Executable' | tail -6
CARGO_TARGET_DIR=$W/target cargo build --release -p intarsia-cli --features metal 2>&1 | grep -E '^error|^warning: unused|Finished' | tail -3
cp $W/target/release/intarsia $W/.scratch/bin/intarsia-v2 && md5 $W/.scratch/bin/intarsia-v2
for s in INTARSIA_INK_ATTN_ROWFAST INTARSIA_INK_MOE_UPF; do echo "$s in cli: $(strings $W/.scratch/bin/intarsia-v2 | grep -c -F $s)"; done
echo "[build] done $(date +%T)"
