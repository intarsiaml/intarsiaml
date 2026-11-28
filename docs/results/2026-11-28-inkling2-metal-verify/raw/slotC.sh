#!/bin/bash
# endor fleetq slot C (--quiet gpu,cpu), lane ink-metal-verify: the two scheduling opt-ins INTARSIA_INK_ATTN_ROWFAST=1 (attention
# stage 1 on the row-fastest grid) and INTARSIA_INK_MOE_UPF=1 (MoE union leaders on the pair-fastest grid): (1) Metal bitwise tests
# with both on, (2) isolated benches off / on, (3) verify ms per row count on the real model, arms base / rf / upf / both, ids equal,
# g3 goldens on both.
set -u
: "${FLEETQ_JOB:?run under fleetq}"
. $(dirname $0)/lib.sh
B=$S/bin/intarsia-v2
envs() { case $1 in rf) echo "INTARSIA_INK_ATTN_ROWFAST=1" ;; upf) echo "INTARSIA_INK_MOE_UPF=1" ;; both) echo "INTARSIA_INK_ATTN_ROWFAST=1 INTARSIA_INK_MOE_UPF=1" ;; *) echo "" ;; esac; }
O=$R/C; mkdir -p $O; T0=$(date +%s)
echo "slot C start $(date +%T) binary md5 $(md5 -q $B)"
macmon pipe -i 250 > $S/macmon-C.jsonl 2>/dev/null &
echo "== (1) Metal tests, both opt-ins on"
for t in inkmoe-4d64a73e8c7e2141 inkling2_attn-19a41076da145fa4 rows_exact-6758ef4336abf182; do
  env $(envs both) $W/target/release/deps/$t --test-threads 1 > $O/test-$t.out 2>&1
  echo "$t rc $? | $(grep -E 'test result' $O/test-$t.out | tail -1)"
done
echo "== (2) benches: MoE nv rows 2,4,6,8 (real routing), attention; off, on, off, on"
RT=/opt/code/intarsiaml/.worktrees/ink-mtp/.scratch/routing_i16.bin:357,296,700
for rep in 1 2; do
  for arm in base upf; do env INKMOE_ROUTES=$RT $(envs $arm) $S/bin/inkmoe_bench nv 2 4 6 8 > $O/moe-$arm-$rep.out 2>&1; echo "moe $arm r$rep rc $?"; grep -E "Auto|Union " $O/moe-$arm-$rep.out | sed "s/^/  $arm r$rep /"; done
done
for arm in base rf; do env $(envs $arm) $S/bin/ink_attn_bench --reps 40 > $O/attn-$arm.out 2>&1; echo "attn $arm rc $?"; grep -E "rows +(4|16)" $O/attn-$arm.out | sed "s/^/  $arm /"; done
echo "== (3) real model: INTARSIA_SPEC_TRACE=1 speed.json 256 tokens, arms base both rf upf base2, 30 s idle before each"
for arm in base both rf upf base2; do
  sleep 30
  a=${arm%2}
  env INTARSIA_SPEC_TRACE=1 $(envs $a) $B generate -m $M --backend metal --profile-every 0 --show-ids --max-seq 20480 --max-tokens 256 \
    --prompt-ids $R/speed.json > $O/t-$arm.out 2> $O/t-$arm.err
  echo "t-$arm rc $? t+$(( $(date +%s) - T0 ))s | $(grep -aE '^spec: verify passes' $O/t-$arm.err | head -1 | cut -c1-140)"
done
python3 $R/vrows.py $O/t-base.err $O/t-both.err $O/t-rf.err $O/t-upf.err $O/t-base2.err
python3 $R/md5.py $O/t-base.err $O/t-both.err $O/t-rf.err $O/t-upf.err $O/t-base2.err
echo "== g3.json goldens on both (code c69d1438.., len4k 9e85ba11.., len16k 89994b87..), 256 tokens, --ignore-eos"
env $(envs both) $B generate -m $M --backend metal --profile-every 0 --show-ids --max-seq 20480 --max-tokens 256 --ignore-eos --prompt-ids $R/g3.json > $O/g-both.out 2> $O/g-both.err
echo "g-both rc $? t+$(( $(date +%s) - T0 ))s"
python3 $R/md5.py $O/g-both.err
echo "slot C end $(date +%T) t+$(( $(date +%s) - T0 ))s"
