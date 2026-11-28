#!/usr/bin/env python3
"""Lane ink-metal-verify: GPU clock and power over the runs that power.py does not see (slot B's t-* and slot E's traced pair, no
`/usr/bin/time`). Window: end = the .err file's mtime, start = end minus the decode wall (`decode overall ... N ms`) minus 20 s for load and
prefill. Busy samples only (gpu_usage > 0.5)."""
import datetime as dt, json, os, re, statistics, sys
mm = sys.argv[1]; files = sys.argv[2:]
S = []
for l in open(mm):
    try: r = json.loads(l)
    except ValueError: continue
    t = dt.datetime.fromisoformat(r["timestamp"].replace("Z", "+00:00")).astimezone().replace(tzinfo=None)
    S.append((t, r["gpu_usage"][0], r["gpu_usage"][1], r["gpu_power"]))
print("| run | tok/s | GPU MHz (median, busy) | GPU W (mean) | samples |\n|---|---:|---:|---:|---:|")
for f in files:
    txt = open(f, errors="replace").read()
    m = re.search(r"decode overall:.* ([\d.]+) ms \(([\d.]+) tok/s\)", txt)
    end = dt.datetime.fromtimestamp(os.path.getmtime(f)); start = end - dt.timedelta(seconds=float(m.group(1)) / 1e3 + 20)
    w = [s for s in S if start <= s[0] <= end and s[2] > 0.5]
    print(f"| {os.path.basename(f)} | {m.group(2)} | {statistics.median(s[1] for s in w):.0f} | {statistics.mean(s[3] for s in w):.1f} | {len(w)} |")
