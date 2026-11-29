#!/bin/bash
# endor fleetq slot Q (--quiet gpu,cpu), lane ink-metal-mdown: build inkmoe_bench, then the down forms interleaved in one
# process: base, g1 (control), xc (no activation traffic), wx (weight + scale loads only, XOR-reduced: the memory ceiling).
set -u
: "${FLEETQ_JOB:?run under fleetq}"
kill_tree() { local c; for c in $(pgrep -P $1 2>/dev/null); do kill_tree $c; done; kill $1 2>/dev/null; }
cleanup() { for c in $(pgrep -P $$ 2>/dev/null); do kill_tree $c; done; }
trap cleanup EXIT; trap 'cleanup; exit 130' INT TERM
for v in $(env | grep -oE '^INTARSIA_[A-Z0-9_]+'); do unset $v; done
W=/opt/code/intarsiaml/.worktrees/ink-metal-mdown; S=$W/.scratch; R=$W/docs/results/2026-11-28-inkling2-metal-mdown/raw; O=$R/Q; mkdir -p $O
cd $W
echo "slot Q start $(date +%T) git $(git rev-parse --short HEAD) dirty $(git status --porcelain crates kernels | wc -l | tr -d ' ')"
CARGO_TARGET_DIR=$W/target cargo build --release -p intarsia-backend-metal --example inkmoe_bench 2>&1 | grep -E '^error|Finished' -A5 | tail -8
cp $W/target/release/examples/inkmoe_bench $S/bin/inkmoe_bench
echo "built $(date +%T)"
macmon pipe -i 250 > $S/macmon-Q.jsonl 2>/dev/null &
RT=/opt/code/intarsiaml/.worktrees/ink-mtp/.scratch/routing_i16.bin:357,296,700
env INKMOE_ROUTES=$RT $S/bin/inkmoe_bench nv 4 8 > $O/warm.out 2>&1
env INKMOE_ROUTES=$RT INKMOE_DNFORMS=base,g1,xc,wx INKMOE_ROUNDS=7 $S/bin/inkmoe_bench nv 2 4 5 6 8 > $O/forms.out 2> $O/forms.err
echo "forms rc $? $(date +%T)"
cat $O/forms.out
echo "slot Q end $(date +%T)"
