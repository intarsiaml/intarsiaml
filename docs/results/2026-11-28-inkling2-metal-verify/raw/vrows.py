#!/usr/bin/env python3
"""Lane ink-metal-verify: medians of the verify-pass host wall time (`spec: verify rows R pos P X ms`, INTARSIA_SPEC_TRACE=1) per row
count and arm, all positions and by context bucket, plus a least-squares fit ms = a + b * R per arm."""
import re, statistics, sys
pat = re.compile(r"^spec: verify rows (\d+) pos (\d+) ([\d.]+) ms")
arms = {}
for f in sys.argv[1:]:
    arms[f.rsplit("/", 1)[-1]] = [tuple(map(float, m.groups())) for l in open(f, errors="replace") if (m := pat.match(l))]
buckets = [("all", 0, 1e9), ("pos<2k", 0, 2048), ("2k-8k", 2048, 8192), (">=8k", 8192, 1e9)]
for bn, lo, hi in buckets:
    print(f"\n{bn}: median ms (n)\n| R | " + " | ".join(arms) + " |\n|---|" + "---:|" * len(arms))
    for r in range(2, 9):
        cells = []
        for a, rows in arms.items():
            v = [x[2] for x in rows if x[0] == r and lo <= x[1] < hi]
            cells.append(f"{statistics.median(v):.3f} ({len(v)})" if v else "-")
        print(f"| {r} | " + " | ".join(cells) + " |")
for a, rows in arms.items():
    xs = [x[0] for x in rows if x[1] < 2048]; ys = [x[2] for x in rows if x[1] < 2048]
    if len(xs) > 2:
        mx, my = statistics.mean(xs), statistics.mean(ys)
        b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs); print(f"{a} pos<2k fit: {my - b * mx:.3f} + {b:.3f} * R ms")
    print(f"{a}: passes {len(rows)}, mean verify {statistics.mean(x[2] for x in rows):.3f} ms")
