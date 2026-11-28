#!/usr/bin/env python3
"""Lane ink-metal-mdown: the clock-gated rule (fixes the gap found in lane ink-metal-verify slot E, where a hot box made rule.py
say GO). usage: RULE_BAR=1.01 gate.py SLOT_LOG MACMON DIR ARM REF
1. Per ABBA run, the median busy GPU clock (power.py's windows: end = the `<arm>@<rep> rc 0 HH:MM:SS` line, start = end minus
   the run's `real` seconds).
2. A rep is kept only if both arms ran within 10 MHz of the slot's top clock (the burst clock, 1617 MHz on endor when cool).
3. rule.py on the kept reps (symlinks in DIR/kept). Fewer than 2 kept reps: VERDICT RETRY (clock), no rule verdict."""
import os, subprocess, sys
from pathlib import Path
log, mm, d, arm, ref = sys.argv[1], sys.argv[2], Path(sys.argv[3]), sys.argv[4], sys.argv[5]
here = Path(__file__).parent
out = subprocess.run([sys.executable, str(here / "power.py"), log, mm, str(d)], capture_output=True, text=True).stdout
print(out.strip())
clk = {}
for l in out.splitlines():
    c = [x.strip() for x in l.strip("|").split("|")]
    if len(c) >= 3 and "@" in c[0]:
        try:
            clk[c[0]] = float(c[2])
        except ValueError:
            pass
if not clk:
    sys.exit("gate.py: no runs found")
top = max(clk.values())
reps = sorted({k.split("@")[1] for k in clk})
keep = [r for r in reps if all(abs(clk.get(f"{a}@{r}", 0) - top) <= 10 for a in (arm, ref))]
drop = [r for r in reps if r not in keep]
dropped = ", ".join("%s@%s %.0f" % (a, r, clk.get("%s@%s" % (a, r), float("nan"))) for r in drop for a in (arm, ref))
print(f"\nclock gate: top busy clock {top:.0f} MHz; kept reps {keep}; dropped {drop} ({dropped})")
if len(keep) < 2:
    print("VERDICT: RETRY (clock): fewer than 2 reps with both arms at the top clock")
    sys.exit(0)
k = d / "kept"
k.mkdir(exist_ok=True)
for f in k.iterdir():
    f.unlink()
for r in keep:
    for a in (arm, ref):
        os.symlink((d / f"{a}@{r}.err").resolve(), k / f"{a}@{r}.err")
print(subprocess.run([sys.executable, str(here / "rule.py"), str(k), arm, ref], capture_output=True, text=True, env=os.environ).stdout.strip())
