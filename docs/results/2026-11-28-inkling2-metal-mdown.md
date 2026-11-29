# Inkling-2-Mini on Metal: the MoE down kernel in variant forms (lane ink-metal-mdown, 2026-11-28)

Status: **done. NO-GO: no bitwise down form is faster than main's union down kernel; the default is unchanged.** Main
`40ce5342a` (the Metal default: DFlash2 k7 + cut 0.3, union MoE with `INK_XR = 4` leaders). endor (M5 Max). Every GPU run took
a fleetq slot (`--quiet gpu,cpu`). The variant kernels and the bench forms are archived on `archive/ink-metal-mdown` (`32ac70d0a`), not
merged; `raw/slotP.sh` and `raw/slotQ.sh` build from that branch, and `raw/slotR.sh` runs a bench prebuilt from it. The PR ships this doc and the clock-gated A/B rule `raw/gate.py`.

## Why this lane

Lane ink-metal-verify (`2026-11-28-inkling2-metal-verify.md`) put about three quarters of the verify pass's per-row cost in the
MoE experts, with the down kernel at 245 to 345 GB/s in the isolated bench. The question here: can a bitwise rewrite of the
down kernel (same chunk order, same fma chain, same shuffle reduction) move more bytes per µs?

## What was tried (slot P, `#13173`)

`inkmoe_bench` with real routing (`INKMOE_ROUTES`, 519552 routing values from a real decode) and 5 rotating layer copies of the
NVFP4 experts (573 MB each, larger than the SLC). All forms run interleaved in one process, 7 rounds, median per form. The
ratio is per-round against `base` (main's `ink_moe_dn_u_nv_*`).

| Form | What it changes | Bitwise |
|---|---|---|
| `g1` | the variant code path at one row per lane (control) | yes |
| `r2` | two output rows per lane: one activation load per chunk serves both, two weight chunks in flight | yes |
| `s16` | the two NVFP4 scales of a chunk read as one `ushort` | yes |
| `r2s` | `r2` + `s16` | yes |
| `dn3` | main's opt-in `INTARSIA_INK_MOE_DNU3` (3 chunks in flight) | yes |
| `xc` | timing probe: no activation traffic (every chunk reuses the first chunk's activations) | no |
| `r2x` | timing probe: `r2` without activation traffic | no |

Down kernel only (`INKMOE_PROBE` 2), µs per call for `base`, ratio vs `base` for the others (>1 = faster):

| Rows T | base µs | base GB/s | g1 | r2 | s16 | r2s | dn3 | xc (probe) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 55.6 | 340 | 1.002 | 0.939 | 1.004 | 0.948 | 1.054 | 1.009 |
| 4 | 83.6 | 338 | 1.003 | 0.947 | 0.991 | 0.948 | 0.966 | 0.989 |
| 5 | 113.6 | 276 | 1.004 | 0.972 | 1.011 | 0.995 | 0.971 | 1.032 |
| 6 | 135.1 | 286 | 1.000 | 0.958 | 0.974 | 1.003 | 0.959 | 1.020 |
| 8 | 160.1 | 250 | 0.998 | 1.015 | 0.977 | 1.020 | 0.934 | 0.993 |

The full MoE call (gate/up + down + gather) for `base`: 141.0 / 274.4 / 312.9 / 367.7 / 430.8 µs at T = 2 / 4 / 5 / 6 / 8, so
down is 30 to 39 % of the call. Full-call ratios move the same way as the down-only ones, within about 2 %.

Reading it:
- **The bench is fair.** `g1` matches `base` within 0.4 % at every T.
- **`r2` / `r2s` lose where most passes are.** About 5 % slower at T = 2 to 4, +1.5 to 2 % only at T = 8. Verify passes are
  R = 2 in 21.8 % and R = 8 in 19.7 % of cases (F3 trace), so the weighted net is negative.
- **`s16` is noise** (−2.6 % to +1.1 %).
- **`dn3` wins only at T = 2** (+5.4 % of a 55.6 µs kernel, about 0.6 % of a verify pass) and loses 3 to 7 % at T ≥ 4. It was
  already a NO-GO end to end at matched clock (lane ink-metal-verify slot E).
- **The T = 4 rows are noisy** (down spans 80 to 94 µs across rounds), so a 1 to 3 % move there means nothing.
- **Activation traffic is not the limit.** `xc` (no activation loads) is within ±3 % of `base`.

## Where the down kernel's time goes (slots Q and R)

Two more timing probes, both NOT bitwise, interleaved with `base` and `g1` in the same bench:
- `wx`: each lane issues the down kernel's own weight and scale loads (once per chunk per leader, as the decode-once path) and
  XOR-reduces them. No weight decode, no dot, no activations (the two NVFP4 scales are still converted). It is the current load
  schedule on its own: 32 output rows per threadgroup, 4 lanes per row, one 16-byte chunk in flight per lane.
- `w2x` (slot R only): `wx` at two output rows per lane, so half the threadgroups and two loads in flight per lane.

Slot Q is `#13181` (a first try, `#13179`, stopped at start because the `wx` pipelines were not in `SHADERS`). Slot R is
`#13188`, with `w2x` added on the archive branch (`32ac70d0a`). Slot R's rounds are tight (spread under 3 % except one `base`
round at T = 2), so its numbers are below. Slot Q agrees within 1 to 2 % on `wx` and on `base` at T ≤ 5, and its T = 6 and 8
`base` rounds were noisy. Down only:

| Rows T | base µs | base GB/s | wx GB/s | w2x GB/s | base / wx | gate+up GB/s (same call) |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 54.8 | 345 | 381 | 377 | 91 % | 449 |
| 4 | 79.5 | 356 | 407 | 398 | 88 % | 447 |
| 5 | 89.1 | 352 | 408 | 406 | 86 % | 445 |
| 6 | 103.4 | 373 | 424 | 418 | 88 % | 450 |
| 8 | 116.2 | 344 | 412 | 412 | 83 % | 420 |

The gate+up column is the full call minus down: bytes = full-call bytes minus down bytes, time = full-call µs minus down µs. It
includes the small gather kernel. Absolute µs differ between slots (T = 5 `base` was 113.6 in P, 89.2 in Q and 89.1 in R for
the same bytes); the interleaved ratios are what count.

Reading it:
- **The down kernel's load schedule tops out at about 380 to 420 GB/s.** That is a property of the schedule, not of the memory
  system: gate+up of the same experts, in the same call, streams at about 445 to 450 GB/s at T ≤ 6. The verify lane's ~520 GB/s
  is the chip peak and no expert kernel here reaches it.
- **More loads in flight per lane do not lift it.** `w2x` (2 rows per lane) is within 2 % of `wx` at every T, so the
  rows-per-lane geometry family is exhausted. One difference with gate+up is left untested: a gate+up row step reads 128
  contiguous bytes per row (8 lanes × 16 B), a down row step only 64 (4 lanes × 16 B). A bitwise down form could read two of a
  lane's chunks per step (the same chunk ownership and chain) to match it. Main's `dn3` (3 chunks ahead) is the closest
  existing form, and it won only at T = 2.
- **Within the schedule, decode plus dot cost 9 to 14 % at T ≤ 6, 17 % at T = 8.** A leader then serves up to 4 pairs and runs
  4 dot chains per decoded chunk, and `wx` also frees the decode's registers. Activation traffic is not it (`xc`).
- **What a perfect down kernel would be worth.** Weighted by the verify row mix (F3 trace) and over 48 layer visits:
  - Streaming at gate+up's 445 GB/s, the saving is about 17.5 µs per visit, 0.84 ms per pass: **at most 3.7 % of the mean
    22.88 ms verify pass**.
  - At the current schedule's `wx` rate, it is about 11 µs per visit, 0.52 ms per pass, 2.3 %.
  - Both bounds assume free decode and dot. The exact forms tried here captured none of it. The decode-once threshold, which
    trades registers for decode work (`INTARSIA_INK_MOE_DEC1`), was already tuned to n = 2 in lane ink-batch
    (`2026-11-21-inkling2-batch.md`, #11506).

Verdict: no bitwise down form found here is faster, and the whole remaining down headroom is bounded at under 4 % of a verify
pass. The lane closes without a rewrite. The one untested idea (two chunks per lane per step, 128-byte row reads) is listed
above with that bound.

## Tooling kept: the clock-gated A/B rule

`raw/gate.py` replaces the verify lane's `rule.py` as the decode A/B rule. In lane ink-metal-verify slot E a hot box ran the
`base` arm at 1246 MHz against 1617 MHz for the `dn3` arm, and `rule.py` reported a false GO. `gate.py` reads macmon's busy GPU
clock per ABBA run (`power.py`), keeps a rep only if both arms ran within 10 MHz of the slot's top clock, and runs `rule.py` on
the kept reps; with fewer than 2 kept reps it says `RETRY (clock)`. Usage:
`RULE_BAR=1.01 gate.py SLOT_LOG MACMON DIR ARM REF`.
Checked on slot E's logs: it drops rep r1 (`base` at 1246 MHz) and rep r4 (`dn3` at 1500 MHz) and keeps r2 and r3, where both
arms ran at 1617 MHz. It has not yet gated a live A/B.

## Speed (unchanged)

Metal decode, tok/s, main `40ce5342a` = `a0695fa6e` for speed: overall 125.89 (PR #561). Nothing in this lane changes it.
