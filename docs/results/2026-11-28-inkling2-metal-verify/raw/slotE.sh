#!/bin/bash
# endor fleetq slot E (--quiet gpu,cpu), lane ink-metal-verify: main's opt-in INTARSIA_INK_MOE_DNU3=1 (union down `ink_moe_dn_u3_*`,
# 3 chunks ahead per lane; lane ink-batch brief 35, gated there only for batched decode) on the solo verify pass. (1) inkmoe test
# with it on, (2) MoE bench split at 2,4,5,6,8 rows (warm-up, then base dn3 base dn3), (3) decode ABBA x 2 without the trace (the
# gate numbers, as flip3's F3), (4) one traced pair for the verify ms per row count, (5) g3 goldens on dn3.
set -u
: "${FLEETQ_JOB:?run under fleetq}"
. $(dirname $0)/lib.sh
B=$S/bin/intarsia-v3   # tree 02591098c; its XR8 opt-in is unset here (main's behaviour); DNU3 is main's code
O=$R/E; mkdir -p $O/d; T0=$(date +%s)
echo "slot E start $(date +%T) binary md5 $(md5 -q $B) commit $(cat $B.commit)"
macmon pipe -i 250 > $S/macmon-E.jsonl 2>/dev/null &
echo "== (1) inkmoe test, dn3 on"
env $(envs dn3) $W/target/release/deps/inkmoe-4d64a73e8c7e2141 --test-threads 1 > $O/test-inkmoe.out 2>&1
echo "inkmoe rc $? | $(grep -E 'test result' $O/test-inkmoe.out | tail -1)"
echo "== (2) MoE bench split, nv rows 2,4,5,6,8; warm-up then base dn3 base dn3"
RT=/opt/code/intarsiaml/.worktrees/ink-mtp/.scratch/routing_i16.bin:357,296,700
env INKMOE_ROUTES=$RT $S/bin/inkmoe_bench nv 4 8 > $O/moe-warm.out 2>&1
for tok in base@1 dn3@1 base@2 dn3@2; do
  arm=${tok%@*}
  env INKMOE_PROBE=1 INKMOE_ROUTES=$RT $(envs $arm) $S/bin/inkmoe_bench nv 2 4 5 6 8 > $O/moe-$tok.out 2>&1; echo "moe nv $tok rc $?"
done
for tok in base@1 dn3@1 base@2 dn3@2; do grep -E " Auto " $O/moe-$tok.out | sed "s/^/  $tok /"; done
G() { env $(envs $1) /usr/bin/time -l $B generate -m $M --backend metal --profile-every 0 --show-ids "${@:2}"; }
echo "== (3) decode ABBA x 2, speed.json (19 prompts, 256 tokens, EOS honoured), 45 s idle before each, no trace"
for tok in base@r1 dn3@r1 dn3@r2 base@r2 base@r3 dn3@r3 dn3@r4 base@r4; do
  arm=${tok%@*}; f=$O/d/$tok
  sleep 45
  G $arm --max-seq 20480 --max-tokens 256 --prompt-ids $R/speed.json > $f.out 2> $f.err
  echo "$tok rc 0 $(date +%T) t+$(( $(date +%s) - T0 ))s | $(grep -aE '^decode overall' $f.err) | $(grep -aE '^spec: verify passes' $f.err | head -1 | cut -c1-120)"
done
RULE_BAR=1.01 python3 $R/rule.py $O/d dn3 base
echo "== (4) traced pair (dn3, base): verify ms per row count"
for arm in dn3 base; do
  sleep 45
  env INTARSIA_SPEC_TRACE=1 $(envs $arm) $B generate -m $M --backend metal --profile-every 0 --show-ids --max-seq 20480 --max-tokens 256 \
    --prompt-ids $R/speed.json > $O/t-$arm.out 2> $O/t-$arm.err
  echo "t-$arm rc $? $(date +%T) | $(grep -aE '^decode overall' $O/t-$arm.err)"
done
python3 $R/vrows.py $O/t-base.err $O/t-dn3.err
echo "== (5) g3.json goldens on dn3 (code c69d1438.., len4k 9e85ba11.., len16k 89994b87..), 256 tokens, --ignore-eos"
env $(envs dn3) $B generate -m $M --backend metal --profile-every 0 --show-ids --max-seq 20480 --max-tokens 256 --ignore-eos --prompt-ids $R/g3.json > $O/g-dn3.out 2> $O/g-dn3.err
echo "g-dn3 rc $? t+$(( $(date +%s) - T0 ))s"
python3 $R/md5.py $O/g-dn3.err
echo "slot E end $(date +%T) t+$(( $(date +%s) - T0 ))s"
