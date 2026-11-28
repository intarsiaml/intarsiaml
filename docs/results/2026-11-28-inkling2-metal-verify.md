# Inkling-2-Mini on Metal: where the DFlash2 verify pass spends its time (lane ink-metal-verify, 2026-11-28)

Status: **done. No verify-pass lever was found that is both bitwise and faster; the default is unchanged.** Main `a0695fa6e`
(DFlash2 k7 + cut 0.3, P12 draft head, device top-k: the Metal default). endor (M5 Max). Every GPU run took a fleetq slot
(`--quiet gpu,cpu`). Scripts and logs are in `raw/`. The PR ships this doc and one diagnostic line: with `INTARSIA_SPEC_TRACE=1`
each verify pass prints `spec: verify rows R pos P X ms` (`engine.rs` `spec_verify`). Every tried lever's code was reverted.

Summary:
- A verify pass costs **~13 ms + ~2.1 ms per row** at short context (1617 MHz). The MoE experts are three quarters of the
  per-row part, and the MoE down kernel is its slowest half (245-345 GB/s against ~520 peak).
- Five levers, all bitwise, none faster: P12 in-proj / wo above 4 rows (slower), attention row-fast grid (noise), MoE
  pair-fast grid (noise), MoE leaders serving 8 pairs (0.976x), main's opt-in DNU3 down kernel (inconclusive, no gain at
  matched clock).
- Next lever: a faster multi-row MoE down kernel. It is a kernel rewrite, not a launch change (see the end).

## Why

After #561 a greedy DFlash2 pass is about 28 ms, of which the draft is 5.4 ms. The target verify pass is the rest. The
per-dispatch profile cannot rank levers (#559: it inflates kernels up to 4x), so this lane measures the pass unprofiled
and benches its kernels in isolation.

## Rows per verify pass (slot F3 trace, speed.json, 1195 passes)

| R (rows) | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---:|---:|---:|---:|---:|---:|---:|
| passes | 261 | 232 | 200 | 127 | 74 | 66 | 235 |
| share | 21.8 % | 19.4 % | 16.7 % | 10.6 % | 6.2 % | 5.5 % | 19.7 % |

Mean R = 4.55. 42 % of passes have 5 rows or more.

## Slot B (fleetq #13092): verify wall time per row count, unprofiled

New trace line (`INTARSIA_SPEC_TRACE=1`, `engine.rs` `spec_verify`): `spec: verify rows R pos P X ms`, host wall from the
first encode to the download of the R ids. speed.json, 256 tokens, the Metal default (arm `c4`). All three arms of slot B ran
at 1617 MHz (`raw/clock.py` over `macmon-B.jsonl`). Median ms:

| R | pos < 2k | 2k-8k | >= 8k |
|---:|---:|---:|---:|
| 2 | 16.75 | 18.76 | 20.18 |
| 3 | 18.78 | 22.03 | 23.68 |
| 4 | 20.69 | 24.47 | 26.86 |
| 5 | 23.35 | 27.51 | 30.48 |
| 6 | 24.91 | 28.97 | 33.45 |
| 7 | 27.01 | 30.86 | 36.17 |
| 8 | 28.30 | 34.94 | 39.10 |

- At pos < 2k the fit is **12.86 + 2.07 x R ms**. Mean verify over all passes is 22.88 ms.
- Slot E's traced base run, also at 1616 MHz, fits 13.75 + 2.15 x R ms. Read the cost model as ~13-14 ms + ~2.1 ms a row:
  two runs at the same clock differ by ~5 %.
- The per-row slope rises with context: about 2.7 ms a row at 2k-8k and 3.2 ms at >= 8k.

## Slot A (fleetq #13091): the verify kernels in isolation, 1..8 rows

The per-row slope at short context is accounted for by the benches (us per call x 48 visits):

| kernel (per visit) | R = 1 | R = 4 | R = 8 | per row x 48 |
|---|---:|---:|---:|---:|
| MoE experts, NVFP4, real routing (Auto) | 74.9 | 200.8 | 333.1 | ~1.57 ms |
| attention, sliding window, ctx 512 | 16.3 | 27.7 | (16: 80.3) | ~0.18 ms |
| in-projection, bf16 | 70.7 | 77.3 | 93.6 | ~0.14 ms |
| wo, bf16 | 25.8 | 27.3 | 29.8 | ~0.03 ms |
| head (P12, once a pass) | 1183 | 1240 | 1415 | ~0.03 ms |
| router + ConvMix + blend | | | | ~0.05 ms |

Sum about 2.0 ms a row, against 2.07 measured.

**MoE experts are three quarters of the per-row cost.**
- The expert union grows from 8 experts at R = 1 to 26.8 at R = 8, which is inherent bytes: about 1.1 ms a row at
  520 GB/s.
- The rest is efficiency. The union kernels reach 415-420 GB/s of union bytes at R = 2-4 and 360-375 GB/s at R = 8,
  against 478 GB/s at R = 1 (MXFP8 experts reach 511 GB/s at R = 8).
- Part of the loss is re-reads: a union leader serves at most `INK_XR` = 4 pairs, so an expert that more than 4 rows
  pick is read twice. On the real routing file (`ink-mtp/.scratch/routing_i16.bin`) that is 5.6 / 8.6 / 10.8 / 12.4 %
  extra expert reads at R = 5 / 6 / 7 / 8. At the R mix above that is ~0.45 ms a pass at 520 GB/s.

**Attention re-reads K/V once per row.** Full attention at ctx 32768: 336 us at R = 1, 960 us at R = 4 (2.85x),
3534 us at R = 16 (10.5x). Sliding window at ctx >= 1024: 20.4 us at R = 1, 43.6 us at R = 4. Stage 1 launches on the grid
(kv head, split, row), so all of row 0 runs before any of row 1, and its keys have left the cache by then. That is the
context-dependent part of the slope.

## P12 in-projection / wo above 4 rows: NO-GO

Opt-in `INTARSIA_INK_VERIFY_P12_ROWS=N` (Metal verify passes take the lossless P12 copies of in-proj and wo at 1..=N
rows; the CUDA verify already takes P12 wo at every row count).

- Bench: P12 wo is faster than bf16 up to 7 rows (1.14x at R = 5, 1.01x at R = 8). The P12 in-projection is slower from
  4 rows up (0.90x at R = 4, 0.87x at R = 8): it is compute-bound.
- Slot B, real model: mean verify c4 22.88 / c6 23.00 / c8 23.42 ms. Ids equal on all 19 prompts and the g3 goldens
  (c8). All three ran at 1617 MHz: decode c8 / c4 = 0.977, c6 / c4 = 0.995. So a higher cap is slower. The knob was reverted
  before the PR, and the default is unchanged.
- Arms ran in the order c4, c8, c6, and R = 2-4 (where the caps do not apply) differs by up to 1.7 % between arms. That
  is the run-to-run drift any gate must clear.

## Slot C (fleetq #13096): two scheduling opt-ins, both NO-GO (code reverted)

Both kept every threadgroup's work and only changed the launch grid, so they were bitwise. With both on, the Metal tests
`inkmoe` 2/2, `inkling2_attn` 1/1 and `rows_exact` 11/11 passed.

- **Attention row-fast** (stage 1 on the grid (row, kv head, split)): the bench moved by -1.4 % to +1.5 %, noise (swa ctx
  4096 at 16 rows 152.0 -> 149.9 us; full ctx 32768 at 16 rows 3779 -> 3838 us). A full-attention KV at 16-32k context is
  134 MB per layer, larger than the system cache, so launch order cannot share reads. Sharing them needs one K/V tile in
  threadgroup memory used by all R queries: a new kernel that pays only on long context. Not started.
- **MoE pair-fast** (union leaders on the pair-fastest grid): bench at 2-8 rows within run-to-run noise (base r2 vs upf
  r1/r2: T = 4 208.2 vs 207.9 / 212.8 us, T = 8 378.1 vs 389.7 / 387.6 us).
- The real-model arms in slot C are not used. They ran base < both < rf ~ upf < base2 with 7 % drift between the two base
  runs (endor's GPU clock follows its power history), and they had 30 s gaps and no power matching. Later slots use flip3's
  ABBA order, 45 s gaps and macmon.
- The first bench run of a slot is 20-40 % slow at 4-8 rows (slot C base r1). Later slots run a warm-up and drop it.

## Where the MoE time goes (slot A, bytes against time)

NVFP4 expert visits run at 360-420 GB/s at 2-8 rows against 478 at one row and ~520 peak; MXFP8 reaches 506-518 at every
row count. The gap to 520 GB/s, weighted by the R mix above, is about 51 us a visit, **~2.4 ms a pass (~8 % of decode)**.
It has two parts:

- **(a) Re-reads at 5+ rows.** A union leader serves at most `INK_XR` = 4 pairs, so an expert picked by more pairs is read
  again (31.4 reads for 27.9 experts at R = 8 on the routing file). About 0.45 ms a pass at the R mix, all at R >= 5.
- **(b) Multi-row efficiency.** At 2-4 rows there are no re-reads, and the calls still run at 415-423 GB/s. Down was
  latency-bound at ~366-390 GB/s in lane ink-d1row, and its geometry retune there changed bits.

## Slot D (fleetq #13110): union leaders serving 8 pairs (`INTARSIA_INK_MOE_XR8`): NO-GO (code reverted)

`gu8` / `dn_u8` instances (`INK_XR` = 8) for union calls of 5+ rows, so an expert picked by 5-8 pairs is read once.

- Bitwise: `inkmoe` 2/2 and `rows_exact` 11/11 with it on. On the real model the ids were identical in all 8 processes
  (19 prompts each), and the g3 goldens matched.
- **Bench: slower.** NVFP4 at T = 5-8 was 15-25 % slower in both reps (T = 5 gate+up 179 / 193 us vs 144 / 157; T = 8
  all 437 / 475 vs 359 / 451). With half the leaders, half the threadgroups do twice the serial chain. The second read under
  XR = 4 runs in parallel and partly hits cache, so it is cheaper than the lost parallelism.
- **Real model, matched power** (`raw/power.py`; base@r1 ran at 1462 MHz and is dropped, the rest at 1617 MHz): base
  115.73 / 116.68 / 119.85, xr8 113.60 / 113.42 / 115.12 / 115.39 tok/s, **xr8 / base = 0.976**. The traced verify pass is
  +0.7-1.7 ms at 5-8 rows (R = 8: 30.68 / 30.42 -> 32.36 / 31.77 ms) and unchanged at 2-4 rows.
- The pre-registered rule (`raw/rule.py`, bar 1.01) also says NO-GO: mean of cells 0.993 [0.946-1.042].
- The split bench (`INKMOE_PROBE`) also shows where the MoE time goes. At 2-8 rows, **down runs at 245-345 GB/s** of its
  bytes, against 300-440 for gate+up. Down is the latency-bound half (lane ink-d1row and brief 35 of lane ink-batch found
  the same at one row).

## Slot E (fleetq #13114): main's opt-in `INTARSIA_INK_MOE_DNU3=1` on the verify pass: inconclusive, no gain at matched clock

DNU3 is on main: the union down kernel loads 3 chunks ahead per lane. Lane ink-batch (brief 35) gated it only for batched
decode and kept it opt-in. This slot asked whether it helps the solo verify pass.

- Bitwise: `inkmoe` 2/2 with it on; ids identical across all 8 ABBA processes; g3 goldens match.
- **The rule's GO is a power artifact.** `raw/rule.py` gave 1.048 [0.947-1.160], all of it from rep r1 (geo 1.152): there base
  ran at 1246 MHz / 24.7 W and dn3 at 1617 MHz / 48.4 W (`raw/power.py`). Endor was hot from the jobs before the slot. Only one
  of the eight runs reached 1617 MHz, so there is no matched pair to keep, as flip3 and slot D did.
- In r2-r4 the raw ratios are 1.012 / 1.002 / 1.031, and dn3 ran 16-28 MHz above its paired base every time. Per MHz they
  are 0.997 / 0.984 / 1.020. Linear scaling overcorrects, so the effect is between 1.00 and ~1.015: at or below the 1.01 bar.
- The traced pair is not usable either: dn3 112.90 tok/s at 1520 MHz, base 116.46 at 1616 MHz (`raw/clock.py`).
- The bench split drifted inside one arm (base T = 5: 248.7 us in rep 1, 331.5 in rep 2), more than the dn3-vs-base gap.
- So DNU3 stays opt-in, matching brief 35. A rerun would only be worth it if a gain of 1.5 % or less would justify asking for
  a flip.

**Tooling gap:** `raw/rule.py` does not read power, which is how a hot box produced a GO. A later gate should drop the runs
that `power.py` puts off the modal busy clock before the rule, or retry them.

## Next lever: the multi-row MoE down kernel

- At 2-8 rows, down runs at 245-345 GB/s of its bytes, against 300-450 for gate+up and ~520 peak (slots D and E,
  `INKMOE_PROBE`). It is latency-bound: a serial chunk chain per leader. Lanes ink-d1row and ink-batch found the same at one
  row.
- Launch-only changes did not move it: pair-fast grid (slot C), XR = 8 (slot D), 3 chunks ahead (slot E).
- What is left is a kernel rewrite that splits one leader's down rows across more simdgroups, with a fixed reduction order
  so the bits stay the same. The upper bound is ~2.4 ms a pass (~8 % of decode) if the whole MoE reached 520 GB/s.
  Realistically, about half the down gap: ~0.5-1 ms a pass, 2-3 %.
- Long context: full-attention K/V is re-read once per row (R = 4 at ctx 32k: 2.85x the one-row time). A shared-tile
  multi-query attention kernel would help 16k+ only (slot C).

