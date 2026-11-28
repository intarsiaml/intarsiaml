#!/bin/bash
# endor --load cpu, lane ink-metal-verify: the MoE bench, the Metal test binaries (inkmoe, rows_exact) and the CLI with the opt-in
# INTARSIA_INK_MOE_XR8 (rowfast / upf reverted: NO-GO in slot C); own target dir.
set -uo pipefail
W=/opt/code/intarsiaml/.worktrees/ink-metal-verify
cd $W
for v in $(env | grep -oE '^INTARSIA_[A-Z0-9_]+'); do unset $v; done
echo "[build] $(date +%T) git $(git rev-parse --short HEAD) dirty $(git status --porcelain crates kernels | wc -l | tr -d ' ')"
CARGO_TARGET_DIR=$W/target cargo build --release -p intarsia-backend-metal --example inkmoe_bench 2>&1 | grep -E '^error|^warning: unused|Finished' -A5 | tail -12
cp $W/target/release/examples/inkmoe_bench $W/.scratch/bin/inkmoe_bench
CARGO_TARGET_DIR=$W/target cargo test --release -p intarsia-backend-metal --test inkmoe --test rows_exact --no-run 2>&1 | grep -E '^error|Executable' -A3 | tail -8
CARGO_TARGET_DIR=$W/target cargo build --release -p intarsia-cli --features metal 2>&1 | grep -E '^error|Finished' -A5 | tail -6
cp $W/target/release/intarsia $W/.scratch/bin/intarsia-v3 && md5 $W/.scratch/bin/intarsia-v3 && git rev-parse --short HEAD > $W/.scratch/bin/intarsia-v3.commit
for s in INTARSIA_INK_MOE_XR8 INTARSIA_INK_ATTN_ROWFAST; do echo "$s in cli: $(strings $W/.scratch/bin/intarsia-v3 | grep -c -F $s)"; done
echo "[build] done $(date +%T)"
