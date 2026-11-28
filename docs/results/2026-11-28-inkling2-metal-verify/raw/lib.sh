# sourced by the slot scripts of lane ink-metal-verify (from lane ink-metal-flip3's lib.sh)
kill_tree() { local c; for c in $(pgrep -P $1 2>/dev/null); do kill_tree $c; done; kill $1 2>/dev/null; }
cleanup() { for c in $(pgrep -P $$ 2>/dev/null); do kill_tree $c; done; }
trap cleanup EXIT; trap 'cleanup; exit 130' INT TERM
for v in $(env | grep -oE '^INTARSIA_[A-Z0-9_]+'); do unset $v; done
W=/opt/code/intarsiaml/.worktrees/ink-metal-verify; S=$W/.scratch; R=$W/docs/results/2026-11-28-inkling2-metal-verify/raw
M=$HOME/.cache/huggingface/hub/models--thinkingmachines--Inkling-2-Mini/snapshots/b85c3cfa615fc413cc9af3379f491b963f3b586a
B=$S/bin/intarsia-v
others=$(pgrep -fl '^[^ ]*/intarsia[^ /]* (serve|generate)' | head -3)
[ -n "$others" ] && { echo "GUARD: another intarsia run on the box: $others"; exit 1; }
# arms: base = main's Metal default; dn3 = INTARSIA_INK_MOE_DNU3=1 (on main: union down with 3 chunks ahead per lane); xr8 (slot D, code reverted) = INTARSIA_INK_MOE_XR8=1 (union leaders serve up to 8 pairs at 5+ rows); c6 / c8 = INTARSIA_INK_VERIFY_P12_ROWS=6 / 8 (slot B)
flags() { case $1 in off) echo "--spec off" ;; *) echo "" ;; esac; }
envs() { case $1 in dn3) echo "INTARSIA_INK_MOE_DNU3=1" ;; xr8) echo "INTARSIA_INK_MOE_XR8=1" ;; c6) echo "INTARSIA_INK_VERIFY_P12_ROWS=6" ;; c8) echo "INTARSIA_INK_VERIFY_P12_ROWS=8" ;; *) echo "" ;; esac; }
