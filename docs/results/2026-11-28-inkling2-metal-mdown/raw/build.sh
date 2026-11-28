#!/bin/bash
# endor --load cpu, lane ink-metal-mdown: the CLI, the Metal test binaries inkmoe + rows_exact; own target dir.
set -uo pipefail
W=/opt/code/intarsiaml/.worktrees/ink-metal-mdown
cd $W
for v in $(env | grep -oE '^INTARSIA_[A-Z0-9_]+'); do unset $v; done
echo "[build] $(date +%T) git $(git rev-parse --short HEAD) dirty $(git status --porcelain crates kernels | wc -l | tr -d ' ')"
CARGO_TARGET_DIR=$W/target cargo test --release -p intarsia-backend-metal --test inkmoe --test rows_exact --no-run 2>&1 | grep -E '^error|Executable' -A3 | tail -8
CARGO_TARGET_DIR=$W/target cargo build --release -p intarsia-cli --features metal 2>&1 | grep -E '^error|Finished' -A5 | tail -6
cp $W/target/release/intarsia $W/.scratch/bin/intarsia-md && md5 $W/.scratch/bin/intarsia-md && git rev-parse --short HEAD > $W/.scratch/bin/intarsia-md.commit
echo "INTARSIA_INK_MOE_DNV in cli: $(strings $W/.scratch/bin/intarsia-md | grep -c -F INTARSIA_INK_MOE_DNV)"
ls $W/target/release/deps/ | grep -E '^(inkmoe|rows_exact)-[0-9a-f]+$' | while read f; do echo "test bin $f $(stat -f %Sm $W/target/release/deps/$f)"; done
echo "[build] done $(date +%T)"
