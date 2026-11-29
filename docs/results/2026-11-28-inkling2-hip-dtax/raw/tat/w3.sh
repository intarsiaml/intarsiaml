#!/usr/bin/env bash
# Lane ink-hip-dtax, HIP window W3, ON tatooine inside window.sh (CAP <= 300 s). Both cards at once, binary intarsia-main (origin/main).
# W1 found the drafting-mode plain step ~1 % FASTER than an off request's (same ids in every arm). W2: where does the off step's
# extra time go? W2 (host profile): not host sampling; the forward (step-setup) is ~0.15 ms longer. W3: does either replay the decode
# graph? S and P with and without INTARSIA_SOLO_GRAPHS=0 (eager solo steps); generate prints no graph counters at --profile-every 0.
# Arms (seed 13, T 1.0, top-k 0, top-p 1.0, speed.json: warm, short_a, short_b, short_c, len1k, len4k; 128 tokens, --ignore-eos):
#   S  = --spec off (no drafter loaded)
#   O  = INTARSIA_SPEC_SAMPLED_DFLASH=0 (the HIP default's drafters loaded, the sampled request does not draft: flip A's revert)
#   P  = plainonly: INTARSIA_SPEC_SAMPLED_DFLASH=1 INTARSIA_SPEC_SAMPLED_ADAPT=drop=-100,hold=1000000,hold_max=1000000,probe=1
#        (one draft call and verify per prompt, then plain steps in the policy mode)
# Card 0: S O P P O S; card 1: P O S S O P (balanced). Then one traced P and one traced default (recipe policy) per card.
set -uo pipefail
L=$HOME/intarsiaml-ink-hip-dtax; T=$L/.scratch/tat; OUT=$L/logs/${W3_OUT:-w3}; mkdir -p $OUT
M=/models/Inkling-2-Mini
B=/work/.scratch/bin/intarsia-${BIN:-main}
now() { date '+%F %T'; }
echo "[w3] $(md5sum $L/.scratch/bin/intarsia-${BIN:-main} | cut -c1-12) $(now)"
G="generate -m $M --backend hip --max-seq 8192 --profile-every 0 --show-ids --max-tokens 128 --ignore-eos --prompt-ids /work/.scratch/prompts/speed.json --top-k 0 --top-p 1.0 --seed 13 --temperature 1.0"
PO="drop=-100,hold=1000000,hold_max=1000000,probe=1"
cont() { [ $1 = 1 ] && echo ink-dtax-run2 || echo ink-dtax-run; }
run() { # card name arm [extra env]
  local c=$1 n=$2 a=$3; shift 3
  local f=$OUT/c$c-$n ex=() sp=()
  case $a in S) sp=(--spec off) ;; O) ex=(INTARSIA_SPEC_SAMPLED_DFLASH=0) ;; P) ex=(INTARSIA_SPEC_SAMPLED_DFLASH=1 INTARSIA_SPEC_SAMPLED_ADAPT=$PO) ;; D) ex=() ;; esac
  sleep ${IDLE:-5}
  HIP_VISIBLE_DEVICES=$c INK_CONTAINER=$(cont $c) bash $T/run.sh env ${ex[@]+"${ex[@]}"} "$@" $B $G ${sp[@]+"${sp[@]}"} > $f.out 2> $f.err
  echo "[w3 c$c] $n rc $? $(now) | $(grep -aE '^decode overall' $f.err) | $(grep -aE '^spec: verify' $f.err | cut -c1-100)"
}
card() { # card (arm|arm-e)...
  local c=$1 i=0; shift
  for a in "$@"; do i=$((i+1)); case $a in *e) run $c $a$i ${a%e} INTARSIA_SOLO_GRAPHS=0 ;; *) run $c $a$i $a ;; esac; done
}
( card 0 S Se P Pe ) > $OUT/c0.log 2>&1 &
( card 1 Pe P Se S ) > $OUT/c1.log 2>&1 &
wait
cat $OUT/c0.log $OUT/c1.log
echo "[w3] done $(now)"
