# Inkling-2-Mini on Metal: where the DFlash2 verify pass spends its time (lane ink-metal-verify, 2026-11-28)

Status: **in progress.** Main `a0695fa6e` (DFlash2 k7 + cut 0.3, P12 draft head, device top-k: the Metal default). endor
(M5 Max). Every GPU run took a fleetq slot (`--quiet gpu,cpu`). Scripts and logs are in `raw/`.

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
first encode to the download of the R ids. speed.json, 256 tokens, the Metal default (arm `c4`). Median ms:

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
  (c8). So a higher cap is slower. The knob stays in the branch as a diagnostic only and the default is unchanged.
- Arms ran in the order c4, c8, c6, and R = 2-4 (where the caps do not apply) differs by up to 1.7 % between arms. That
  is the run-to-run drift any gate must clear.
