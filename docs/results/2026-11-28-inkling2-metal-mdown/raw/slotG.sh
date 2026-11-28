#!/bin/bash
# endor fleetq slot G (--quiet gpu,cpu), lane ink-metal-mdown: the gate of INTARSIA_INK_MOE_DNV=$FORM.
# (1) Metal tests inkmoe + rows_exact with it on (crossed: T-row calls on the form, one-row references on the shipped fused down),
# (2) decode ABBA x 4 (speed.json, 19 prompts, 256 tokens, EOS honoured, 45 s idle before each), ids identical in every process,
# clock-gated rule (gate.py: reps with both arms at the top clock), (3) g3 goldens on new, (4) traced pair for verify ms per row.
set -u
: "${FLEETQ_JOB:?run under fleetq}"
: "${FORM:?FORM}"
. $(dirname $0)/lib.sh
O=$R/G-$FORM; mkdir -p $O/d; T0=$(date +%s)
echo "slot G start $(date +%T) form $FORM binary md5 $(md5 -q $B) commit $(cat $B.commit)"
macmon pipe -i 250 > $S/macmon-G-$FORM.jsonl 2>/dev/null &
echo "== (1) Metal tests, $FORM on"
for t in $(ls $W/target/release/deps/ | grep -E '^(inkmoe|rows_exact)-[0-9a-f]+$'); do
  env $(envs new) $W/target/release/deps/$t --test-threads 1 > $O/test-$t.out 2>&1
  echo "$t rc $? | $(grep -E 'test result' $O/test-$t.out | tail -1)"
done
G() { env $(envs $1) /usr/bin/time -l $B generate -m $M --backend metal --profile-every 0 --show-ids "${@:2}"; }
echo "== (2) decode ABBA x 4, speed.json, 45 s idle before each"
for tok in base@r1 new@r1 new@r2 base@r2 base@r3 new@r3 new@r4 base@r4; do
  arm=${tok%@*}; f=$O/d/$tok
  sleep 45
  G $arm --max-seq 20480 --max-tokens 256 --prompt-ids $R/speed.json > $f.out 2> $f.err
  echo "$tok rc 0 $(date +%T) t+$(( $(date +%s) - T0 ))s | $(grep -aE '^decode overall' $f.err) | $(grep -aE '^spec: verify passes' $f.err | head -1 | cut -c1-120)"
done
echo "(the clock-gated rule runs after the slot on the copied log: gate.py slotG.log macmon d new base)"
echo "== (3) g3.json goldens on new (code c69d1438.., len4k 9e85ba11.., len16k 89994b87..), 256 tokens, --ignore-eos"
env $(envs new) $B generate -m $M --backend metal --profile-every 0 --show-ids --max-seq 20480 --max-tokens 256 --ignore-eos --prompt-ids $R/g3.json > $O/g-new.out 2> $O/g-new.err
echo "g-new rc $? t+$(( $(date +%s) - T0 ))s"
python3 $R/md5.py $O/g-new.err
echo "== (4) traced pair (new, base): verify ms per row count"
for arm in new base; do
  sleep 45
  env INTARSIA_SPEC_TRACE=1 $(envs $arm) $B generate -m $M --backend metal --profile-every 0 --show-ids --max-seq 20480 --max-tokens 256 \
    --prompt-ids $R/speed.json > $O/t-$arm.out 2> $O/t-$arm.err
  echo "t-$arm rc $? $(date +%T) | $(grep -aE '^decode overall' $O/t-$arm.err)"
done
python3 $R/vrows.py $O/t-base.err $O/t-new.err
python3 $R/clock.py $S/macmon-G-$FORM.jsonl $O/t-new.err $O/t-base.err
echo "slot G end $(date +%T) t+$(( $(date +%s) - T0 ))s"
