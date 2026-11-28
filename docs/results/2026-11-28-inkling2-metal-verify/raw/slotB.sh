#!/bin/bash
# endor fleetq slot B (--quiet gpu,cpu), lane ink-metal-verify: unprofiled verify-pass wall time per row count (INTARSIA_SPEC_TRACE=1
# `spec: verify rows R pos P X ms`), speed.json 256 tokens, arms c4 / c6 / c8; ids equal across arms; g3 goldens on c8.
set -u
: "${FLEETQ_JOB:?run under fleetq}"
. $(dirname $0)/lib.sh
O=$R/B; mkdir -p $O; T0=$(date +%s)
echo "slot B start $(date +%T) binary md5 $(md5 -q $B)"
macmon pipe -i 250 > $S/macmon-B.jsonl 2>/dev/null &
for arm in c4 c8 c6; do
  sleep 30
  env INTARSIA_SPEC_TRACE=1 $(envs $arm) $B generate -m $M --backend metal --profile-every 0 --show-ids --max-seq 20480 --max-tokens 256 \
    --prompt-ids $R/speed.json > $O/t-$arm.out 2> $O/t-$arm.err
  echo "t-$arm rc $? t+$(( $(date +%s) - T0 ))s | $(grep -aE '^spec: verify passes' $O/t-$arm.err | head -1 | cut -c1-140)"
done
python3 $R/vrows.py $O/t-c4.err $O/t-c6.err $O/t-c8.err
python3 $R/md5.py $O/t-c4.err $O/t-c6.err $O/t-c8.err
echo "== g3.json goldens on c8 (code c69d1438.., len4k 9e85ba11.., len16k 89994b87..), 256 tokens, --ignore-eos"
env $(envs c8) $B generate -m $M --backend metal --profile-every 0 --show-ids --max-seq 20480 --max-tokens 256 --ignore-eos --prompt-ids $R/g3.json > $O/g-c8.out 2> $O/g-c8.err
echo "g-c8 rc $? t+$(( $(date +%s) - T0 ))s"
python3 $R/md5.py $O/g-c8.err
echo "slot B end $(date +%T) t+$(( $(date +%s) - T0 ))s"
