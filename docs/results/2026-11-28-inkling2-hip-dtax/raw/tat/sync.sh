#!/usr/bin/env bash
# From endor (lane ink-hip-dtax): copy this worktree to tatooine's lane folder ~/intarsiaml-ink-hip-dtax (keeps logs/ and
# .scratch/bin/ there; no docs/results, no target).
set -uo pipefail
W=/opt/code/intarsiaml/.worktrees/ink-hip-dtax
cd $W
rsync -a --delete --exclude /target --exclude /.git --exclude /.worktrees --exclude /logs --exclude /.scratch/bin \
  --exclude /docs/results ./ tatooine:intarsiaml-ink-hip-dtax/ < /dev/null || exit 1
rsync -a $W/docs/results/2026-11-28-inkling2-hip-dtax/raw/tat/ tatooine:intarsiaml-ink-hip-dtax/.scratch/tat/ < /dev/null || exit 1
echo "synced $(date +%T) git $(git rev-parse --short HEAD) dirty $(git status --porcelain crates kernels recipes | wc -l | tr -d ' ')"
