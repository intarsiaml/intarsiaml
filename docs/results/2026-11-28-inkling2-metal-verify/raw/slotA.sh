#!/bin/bash
# endor fleetq slot A (--quiet gpu,cpu), lane ink-metal-verify: isolated benches of the verify-pass kernels at 1..8 rows.
set -u
: "${FLEETQ_JOB:?run under fleetq}"
. $(dirname $0)/lib.sh
O=$R/A; mkdir -p $O; T0=$(date +%s)
echo "slot A start $(date +%T)"
macmon pipe -i 250 > $S/macmon-A.jsonl 2>/dev/null &
echo "== P12 vs bf16: in-proj, wo, head at rows 1,4,5,6,7,8"
$S/bin/ink_p12_bench --rows 1,4,5,6,7,8 proj wo head > $O/p12.out 2> $O/p12.err; echo "p12 rc $? t+$(( $(date +%s) - T0 ))s"; cat $O/p12.out
echo "== MoE experts, real routing (routing_i16.bin), nv rows 1..8, mx rows 1,4,8"
RT=/opt/code/intarsiaml/.worktrees/ink-mtp/.scratch/routing_i16.bin:357,296,700
env INKMOE_ROUTES=$RT $S/bin/inkmoe_bench nv 1 2 3 4 5 6 7 8 > $O/moe-nv.out 2> $O/moe-nv.err; echo "moe nv rc $? t+$(( $(date +%s) - T0 ))s"; cat $O/moe-nv.out
env INKMOE_ROUTES=$RT $S/bin/inkmoe_bench mx 1 4 8 > $O/moe-mx.out 2> $O/moe-mx.err; echo "moe mx rc $? t+$(( $(date +%s) - T0 ))s"; cat $O/moe-mx.out
echo "== attention (rows 1,4,16; ctx 512, 4096, 32768; swa and full)"
$S/bin/ink_attn_bench > $O/attn.out 2> $O/attn.err; echo "attn rc $? t+$(( $(date +%s) - T0 ))s"; cat $O/attn.out
echo "== controller: router, blend, ConvMix at rows 1,4,5,8"
$S/bin/ink_ctrl_bench --rows 1,4,5,8 > $O/ctrl.out 2> $O/ctrl.err; echo "ctrl rc $? t+$(( $(date +%s) - T0 ))s"; cat $O/ctrl.out
echo "slot A end $(date +%T) t+$(( $(date +%s) - T0 ))s"
