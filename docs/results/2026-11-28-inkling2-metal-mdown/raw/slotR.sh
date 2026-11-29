#!/bin/bash
# endor fleetq slot R (--quiet gpu,cpu), lane ink-metal-mdown: is the down kernel's ~400 GB/s (wx) its schedule's ceiling or the
# memory system's? inkmoe_bench prebuilt from archive/ink-metal-mdown 32ac70d0a (.scratch/bin/inkmoe_bench_r): base, g1 (control),
# wx (weight + scale loads only, 1 row per lane), w2x (the same at 2 rows per lane: half the threadgroups, 2 loads in flight).
set -u
: "${FLEETQ_JOB:?run under fleetq}"
kill_tree() { local c; for c in $(pgrep -P $1 2>/dev/null); do kill_tree $c; done; kill $1 2>/dev/null; }
cleanup() { for c in $(pgrep -P $$ 2>/dev/null); do kill_tree $c; done; }
trap cleanup EXIT; trap 'cleanup; exit 130' INT TERM
for v in $(env | grep -oE '^INTARSIA_[A-Z0-9_]+'); do unset $v; done
W=/opt/code/intarsiaml/.worktrees/ink-metal-mdown; S=$W/.scratch; R=$W/docs/results/2026-11-28-inkling2-metal-mdown/raw; O=$R/R; mkdir -p $O
echo "slot R start $(date +%T) bench md5 $(md5 -q $S/bin/inkmoe_bench_r)"
macmon pipe -i 250 > $S/macmon-R.jsonl 2>/dev/null &
RT=/opt/code/intarsiaml/.worktrees/ink-mtp/.scratch/routing_i16.bin:357,296,700
env INKMOE_ROUTES=$RT $S/bin/inkmoe_bench_r nv 4 8 > $O/warm.out 2>&1
env INKMOE_ROUTES=$RT INKMOE_DNFORMS=base,g1,wx,w2x INKMOE_ROUNDS=7 $S/bin/inkmoe_bench_r nv 2 4 5 6 8 > $O/forms.out 2> $O/forms.err
echo "forms rc $? $(date +%T)"
cat $O/forms.out
echo "slot R end $(date +%T)"
