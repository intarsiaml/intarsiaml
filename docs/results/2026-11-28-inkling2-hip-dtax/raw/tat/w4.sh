#!/usr/bin/env bash
# Lane ink-hip-dtax, HIP window W4, ON tatooine inside window.sh (CAP <= 300 s). Both cards at once, binary intarsia-main (origin/main).
# W1-W3: an off request's plain step is 1-2 % slower than a drafting-mode one (same ids), in the GPU forward (W2), not the decode
# graph (W3: the gap holds eager). W4: which kernel? Every step eager and timed per op (INTARSIA_SOLO_GRAPHS=0, --profile-every 1,
# --op-table), 4 short prompts (short.json: warm, short_a, short_b, short_c) x 384 tokens so decode dominates the op table.
# Arms (seed 13, T 1.0, top-k 0, top-p 1.0, --ignore-eos):
#   S  = --spec off (no drafter loaded)
#   P  = plainonly: INTARSIA_SPEC_SAMPLED_DFLASH=1 INTARSIA_SPEC_SAMPLED_ADAPT=drop=-100,hold=1000000,hold_max=1000000,probe=1
# Card 0: S P; card 1: P S.
set -uo pipefail
L=$HOME/intarsiaml-ink-hip-dtax; T=$L/.scratch/tat; OUT=$L/logs/${W4_OUT:-w4}; mkdir -p $OUT
M=/models/Inkling-2-Mini
B=/work/.scratch/bin/intarsia-${BIN:-main}
now() { date '+%F %T'; }
echo "[w4] $(md5sum $L/.scratch/bin/intarsia-${BIN:-main} | cut -c1-12) $(now)"
G="generate -m $M --backend hip --max-seq 8192 --profile-every 1 --op-table --show-ids --max-tokens 384 --ignore-eos --prompt-ids /work/.scratch/prompts/short.json --top-k 0 --top-p 1.0 --seed 13 --temperature 1.0"
PO="drop=-100,hold=1000000,hold_max=1000000,probe=1"
cont() { [ $1 = 1 ] && echo ink-dtax-run2 || echo ink-dtax-run; }
run() { # card name arm
  local c=$1 n=$2 a=$3
  local f=$OUT/c$c-$n ex=() sp=()
  case $a in S) sp=(--spec off) ;; P) ex=(INTARSIA_SPEC_SAMPLED_DFLASH=1 INTARSIA_SPEC_SAMPLED_ADAPT=$PO) ;; esac
  sleep ${IDLE:-5}
  HIP_VISIBLE_DEVICES=$c INK_CONTAINER=$(cont $c) bash $T/run.sh env INTARSIA_SOLO_GRAPHS=0 ${ex[@]+"${ex[@]}"} $B $G ${sp[@]+"${sp[@]}"} > $f.out 2> $f.err
  echo "[w4 c$c] $n rc $? $(now) | $(grep -aE '^decode overall' $f.err) | $(grep -aE '^spec: verify' $f.err | cut -c1-100)"
}
card() { local c=$1 i=0; shift; for a in "$@"; do i=$((i+1)); run $c $a$i $a; done; }
( card 0 S P ) > $OUT/c0.log 2>&1 &
( card 1 P S ) > $OUT/c1.log 2>&1 &
wait
cat $OUT/c0.log $OUT/c1.log
echo "[w4] done $(now)"
