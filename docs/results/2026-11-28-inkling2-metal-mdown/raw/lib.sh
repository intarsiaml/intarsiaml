# sourced by the slot scripts of lane ink-metal-mdown (from lane ink-metal-verify's lib.sh)
kill_tree() { local c; for c in $(pgrep -P $1 2>/dev/null); do kill_tree $c; done; kill $1 2>/dev/null; }
cleanup() { for c in $(pgrep -P $$ 2>/dev/null); do kill_tree $c; done; }
trap cleanup EXIT; trap 'cleanup; exit 130' INT TERM
for v in $(env | grep -oE '^INTARSIA_[A-Z0-9_]+'); do unset $v; done
W=/opt/code/intarsiaml/.worktrees/ink-metal-mdown; S=$W/.scratch; R=$W/docs/results/2026-11-28-inkling2-metal-mdown/raw
M=$HOME/.cache/huggingface/hub/models--thinkingmachines--Inkling-2-Mini/snapshots/b85c3cfa615fc413cc9af3379f491b963f3b586a
B=$S/bin/intarsia-md
others=$(pgrep -fl '^[^ ]*/intarsia[^ /]* (serve|generate)' | head -3)
[ -n "$others" ] && { echo "GUARD: another intarsia run on the box: $others"; exit 1; }
# arms: base = main's Metal default; new = INTARSIA_INK_MOE_DNV=$FORM (the down form under test)
envs() { case $1 in new) echo "INTARSIA_INK_MOE_DNV=${FORM:?FORM}" ;; *) echo "" ;; esac; }
