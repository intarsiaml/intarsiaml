#!/usr/bin/env python3
"""Lane ink-hip-dtax W4: diff the `--op-table` of off (S) and plainonly (P) runs.

usage: optable.py DIR   (DIR holds c0-S1.err, c0-P2.err, c1-P1.err, c1-S2.err)
Prints, per op, the mean estimated ms per arm (over both cards), S - P, and the share of the S - P total.
"""
import re
import sys
from pathlib import Path


def table(path):
    ops, on = {}, False
    for line in Path(path).read_text(errors="replace").splitlines():
        if line.startswith("op table"):
            on = True
            continue
        if not on or line.startswith("op "):
            continue
        m = re.match(r"^(\S+)\s+([\d.]+)\s+([\d.]+)\s+(\d+)\s+(\d+)\s*$", line)
        if not m:
            if ops:
                break
            continue
        ops[m.group(1)] = (float(m.group(2)), int(m.group(4)))
    return ops


def decode_ms(path):
    m = re.search(r"^decode overall: (\d+) tokens after the first, (\d+) ms", Path(path).read_text(errors="replace"), re.M)
    return (int(m.group(1)), int(m.group(2))) if m else (0, 0)


d = Path(sys.argv[1])
arms = {"S": sorted(d.glob("c*-S*.err")), "P": sorted(d.glob("c*-P*.err"))}
mean = {}
for a, files in arms.items():
    tabs = [table(f) for f in files]
    for f in files:
        n, ms = decode_ms(f)
        print(f"{f.name}: decode {n} tokens {ms} ms ({ms / max(n, 1):.3f} ms/token), op total {sum(v[0] for v in table(f).values()):.1f} ms")
    keys = set().union(*tabs)
    mean[a] = {k: (sum(t.get(k, (0, 0))[0] for t in tabs) / len(tabs), sum(t.get(k, (0, 0))[1] for t in tabs) / len(tabs)) for k in keys}
keys = sorted(set(mean["S"]) | set(mean["P"]), key=lambda k: -(mean["S"].get(k, (0, 0))[0] - mean["P"].get(k, (0, 0))[0]))
dt = sum(mean["S"].get(k, (0, 0))[0] - mean["P"].get(k, (0, 0))[0] for k in keys)
tS = sum(v[0] for v in mean["S"].values())
tP = sum(v[0] for v in mean["P"].values())
print(f"\nop total: S {tS:.1f} ms, P {tP:.1f} ms, S - P {dt:.1f} ms")
print(f"{'op':<28} {'S ms':>9} {'P ms':>9} {'S-P':>8} {'share':>6} {'S calls':>8} {'P calls':>8}")
for k in keys:
    s, p = mean["S"].get(k, (0, 0)), mean["P"].get(k, (0, 0))
    if abs(s[0] - p[0]) < 0.5 and s[0] < 50:
        continue
    print(f"{k:<28} {s[0]:>9.1f} {p[0]:>9.1f} {s[0] - p[0]:>8.1f} {100 * (s[0] - p[0]) / dt if dt else 0:>5.0f}% {s[1]:>8.0f} {p[1]:>8.0f}")
