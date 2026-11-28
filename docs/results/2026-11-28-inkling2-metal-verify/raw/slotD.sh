#!/bin/bash
# endor fleetq slot D (--quiet gpu,cpu), lane ink-metal-verify: opt-in INTARSIA_INK_MOE_XR8=1 (MoE union leaders serve up to 8 pairs
# at 5+ rows). (1) Metal bitwise tests with it on, (2) MoE bench split (INKMOE_PROBE: all / gate+up only / down+gather only) at
# 2,4,5,6,7,8 rows, real routing, arms interleaved (base xr8 base xr8 after a warm-up run), (3) real model ABBA x 2 (speed.json,
# 256 tokens, 45 s idle before each, INTARSIA_SPEC_TRACE=1 for the verify ms per row count), macmon for matched power, ids equal,
# (4) g3 goldens on xr8.
set -u
: "${FLEETQ_JOB:?run under fleetq}"
. $(dirname $0)/lib.sh
B=$S/bin/intarsia-v3
O=$R/D; mkdir -p $O/d; T0=$(date +%s)
echo "slot D start $(date +%T) binary md5 $(md5 -q $B) commit $(cat $B.commit)"
macmon pipe -i 250 > $S/macmon-D.jsonl 2>/dev/null &
echo "== (1) Metal tests, xr8 on"
for t in inkmoe-4d64a73e8c7e2141 rows_exact-6758ef4336abf182; do
  env $(envs xr8) $W/target/release/deps/$t --test-threads 1 > $O/test-$t.out 2>&1
  echo "$t rc $? | $(grep -E 'test result' $O/test-$t.out | tail -1)"
done
echo "== (2) MoE bench split, nv rows 2,4,5,6,7,8 + mx 5,8; warm-up then base xr8 base xr8"
RT=/opt/code/intarsiaml/.worktrees/ink-mtp/.scratch/routing_i16.bin:357,296,700
env INKMOE_ROUTES=$RT $S/bin/inkmoe_bench nv 4 8 > $O/moe-warm.out 2>&1
for tok in base@1 xr8@1 base@2 xr8@2; do
  arm=${tok%@*}
  env INKMOE_PROBE=1 INKMOE_ROUTES=$RT $(envs $arm) $S/bin/inkmoe_bench nv 2 4 5 6 7 8 > $O/moe-$tok.out 2>&1; echo "moe nv $tok rc $?"
  env INKMOE_ROUTES=$RT $(envs $arm) $S/bin/inkmoe_bench mx 5 8 > $O/moe-mx-$tok.out 2>&1; echo "moe mx $tok rc $?"
done
grep -h -E " Auto " $O/moe-base@*.out $O/moe-xr8@*.out | head -0
for tok in base@1 xr8@1 base@2 xr8@2; do grep -E " Auto " $O/moe-$tok.out | sed "s/^/  $tok /"; grep -E " Auto " $O/moe-mx-$tok.out | sed "s/^/  $tok /"; done
G() { env INTARSIA_SPEC_TRACE=1 $(envs $1) /usr/bin/time -l $B generate -m $M --backend metal --profile-every 0 --show-ids "${@:2}"; }
echo "== (3) real model ABBA x 2, speed.json (19 prompts, 256 tokens), 45 s idle before each"
for tok in base@r1 xr8@r1 xr8@r2 base@r2 base@r3 xr8@r3 xr8@r4 base@r4; do
  arm=${tok%@*}; f=$O/d/$tok
  sleep 45
  G $arm --max-seq 20480 --max-tokens 256 --prompt-ids $R/speed.json > $f.out 2> $f.err
  echo "$tok rc 0 $(date +%T) t+$(( $(date +%s) - T0 ))s | $(grep -aE '^decode overall' $f.err) | $(grep -aE '^spec: verify passes' $f.err | head -1 | cut -c1-120)"
done
RULE_BAR=1.01 python3 $R/rule.py $O/d xr8 base
python3 $R/vrows.py $O/d/base@r2.err $O/d/xr8@r2.err $O/d/base@r3.err $O/d/xr8@r3.err
echo "== (4) g3.json goldens on xr8 (code c69d1438.., len4k 9e85ba11.., len16k 89994b87..), 256 tokens, --ignore-eos"
env $(envs xr8) $B generate -m $M --backend metal --profile-every 0 --show-ids --max-seq 20480 --max-tokens 256 --ignore-eos --prompt-ids $R/g3.json > $O/g-xr8.out 2> $O/g-xr8.err
echo "g-xr8 rc $? t+$(( $(date +%s) - T0 ))s"
python3 $R/md5.py $O/g-xr8.err
echo "slot D end $(date +%T) t+$(( $(date +%s) - T0 ))s"
