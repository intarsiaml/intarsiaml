# Inkling-2-Mini on HIP: does a sampled request in drafting mode pay a plain-step tax? (lane ink-hip-dtax, 2026-11-28)

Status: **done. NO-GO for the "giveup" lever on HIP: there is no draft tax there. A plain step in drafting mode is about 1 % faster
than an off request's.** Main `9b549aa15`, binary md5 `d42e9596`. tatooine (2 × R9700), both cards at once. Every window took
radiance down through fleetq (`--takes-down radiance --quiet gpu,cpu`), and the window script restarted it on exit (W1 3.5 min,
W2 1 min, W3 2 min, W4 2 min; radiance answered 15 s after each). Docs-only PR: nothing in the code changes.

## The question

On Metal a sampled request in drafting mode (adaptive DSpark that has stopped drafting: "plainonly") ran 0.970× the speed of an off
request (`2026-11-27-inkling2-metal-sampled-retune.md`). The proposed fix was a "giveup": after failed probes the request leaves
the draft for good, so its plain steps become an off request's. On HIP the sampled adaptive DSpark is the default (#545), so a tax
there would hit every sampled request that stops drafting. Does HIP pay it?

## Method

`intarsia generate` over the retune lane's `speed.json` (warm, short_a, short_b, short_c, len1k, len4k), 128 tokens each,
`--ignore-eos`, seed 13, T 1.0, top-k 0, top-p 1.0. The arms:

| Arm | Setting | What it is |
|---|---|---|
| S | `--spec off` | no drafter loaded |
| O | `INTARSIA_SPEC_SAMPLED_DFLASH=0` | the default's drafters loaded, the sampled request does not draft |
| P | `INTARSIA_SPEC_SAMPLED_DFLASH=1 INTARSIA_SPEC_SAMPLED_ADAPT=drop=-100,hold=1000000,hold_max=1000000,probe=1` | plainonly: one draft call per prompt, then plain steps in drafting mode |
| D | the default | sampled adaptive DSpark |

W1 ran card 0 S O P P O S and card 1 P O S S O P, then a traced P and a traced D per card (`INTARSIA_SPEC_TRACE=1`: one
`adapt: step` line per step). W2 ran S and P with `INTARSIA_HOST_PROFILE=1`. W3 ran S and P with and without
`INTARSIA_SOLO_GRAPHS=0` (eager solo decode). W4 timed every op of every step of S and P.

**Every run of every arm produced the same token ids** (md5 `5ce7471a` over the 6 `ids` lines, 13 runs in W1). The keyed rule
draws each token as the plain sampler would at its position, so the arms decode the same tokens at the same positions, and a
per-step comparison between them is exact.

## W1: the tax

Decode, 762 tokens after the first token of each prompt:

| Arm | Runs (ms) | tok/s | ms per plain step |
|---|---|---:|---:|
| S (off) | 10360, 10259, 10317, 10371 | 73.79 | 13.55 |
| O (drafters loaded, not drafting) | 10379, 10265, 10220, 10272 | 74.10 | 13.49 |
| P (plainonly) | 9989, 9933, 9930, 10034 | 76.42 | 13.42 (see below) |
| D (default, traced) | 8600, 8600 | 88.60 | n/a |

- P's 762 tokens are 728 plain steps plus 6 verify passes (27 proposed, 22 accepted). The traced runs put the 6 pass steps at 205
  ms, so P's untraced plain step is (9972 − 205) / 728 = **13.42 ms**, against S's 10327 / 762 = **13.55 ms**. The traced runs'
  own plain-step mean is 13.43 / 13.38 ms (median 13.34 / 13.30). So **a drafting-mode plain step is about 1.0 % faster than an
  off request's step**, on both cards, with S and P alternating.
- O is S within noise (1.004×), so a loaded drafter costs nothing when the request does not draft.
- The default sampled DSpark adaptive policy runs at **1.20× off** on this set (88.60 vs 73.79 tok/s).

Metal's plainonly / off was 0.970. HIP's is about 1.010 per plain step.

## W2: where the off step's time goes (host profile)

`INTARSIA_HOST_PROFILE=1`, per prompt (127 steps each), prompts 2 to 6 (short_a to len4k), ms per step:

| | S step-setup | P step-setup | S accept | P accept |
|---|---|---|---|---|
| card 0 | 12.54 12.46 12.42 12.91 13.09 | 12.43 12.40 12.44 12.80 13.00 | 0.66 0.67 0.64 0.69 0.63 | 0.71 0.76 0.70 0.81 0.78 |
| card 1 | 12.47 12.54 12.51 12.89 13.13 | 12.30 12.35 12.36 12.71 12.93 | 0.79 0.74 0.77 0.69 0.82 | 0.63 0.71 0.76 0.78 0.72 |

- `accept` (the host sampler and accept, the same draw in both arms) is the same or slightly higher in P. **The sampler is not it.**
- `step-setup` (the forward: upload, graph replay or eager dispatches, the logits download) is **0.1 to 0.2 ms lower in P** at every
  prompt. P's forward also writes 4 draft-tap copies and a stash copy, so the off step does something more expensive, not less.

## W3: the decode graph

S and P, each with the decode graph (the default) and without it (`INTARSIA_SOLO_GRAPHS=0`: eager solo steps). Card 0 S Se P
Pe, card 1 Pe P Se S. Same ids in all 8 runs (`5ce7471a`). Decode ms, 762 tokens:

| Arm | card 0 | card 1 | mean | ms per plain step |
|---|---:|---:|---:|---:|
| S, graph | 10387 | 10324 | 10356 | 13.59 |
| P, graph | 9961 | 9878 | 9920 | 13.34 |
| S, eager | 10973 | 10476 | 10725 | 14.07 |
| P, eager | 10233 | 10182 | 10208 | 13.74 |

(P's plain step takes off the 6 verify passes' 205 ms from W1's traces; they are multi-token forwards, which the decode graph never
runs, so the eager arm pays the same for them.)

- **The gap stays without the graph.** P is faster than S in all 4 card × mode pairs: per plain step 0.982× S with the graph,
  0.976× eager. The eager pair on card 0 is the noisy one (S eager 5.6 % over S with the graph there, 1.5 % on card 1).
- Both arms replay the decode graph: it saves S 0.48 ms per step and P 0.40 ms. Both are `LastLogits` steps here (the device
  sampler `LastGumbel` would never replay, `graph_step.rs:200`), and P's recording writes the 4 tap copies (`decode_taps`).
- So the off step's extra 0.15 to 0.25 ms is in the forward, not the graph, and not the host sampler (W2). What it is was not
  found here: an off and a drafting-mode step run the same kernels plus P's copies, by the code read in
  `2026-11-27-inkling2-graph-taps.md` (the only extra work is P's tap copies, `inkling2.rs:1294-1334`).

## W4: which kernel? None

Every step eager and timed per op (`INTARSIA_SOLO_GRAPHS=0 --profile-every 1 --op-table`), the 4 short prompts of `speed.json`
(`raw/tat/short.json`) × 384 tokens so decode dominates the table. Card 0 S P, card 1 P S. Same ids in all 4 runs (`f0e61e27`).
Timing every op makes a step 21 ms instead of 14, so this window ranks kernels; it does not measure the gap. `raw/optable.py`
diffs the tables.

Per call, mean of both cards (P's calls include its 4 verify passes, which run more rows per call):

| Op | S µs | P µs | S / P |
|---|---:|---:|---:|
| `moe_experts` | 104.29 | 104.47 | 0.998 |
| `ink_in_proj` | 72.63 | 72.20 | 1.006 |
| `matmul_p12` | 63.02 | 62.82 | 1.003 |
| `ink_attn_decode` | 36.62 | 36.74 | 0.997 |
| `conv_mix` | 32.71 | 32.62 | 1.003 |
| `moe_route` | 25.42 | 25.07 | 1.014 |
| `attn_res_mix` | 25.24 | 25.02 | 1.009 |
| `logits` | 22.54 | 22.25 | 1.013 |
| all ops, ms per forward | 19.761 | 19.703 | 1.003 |

- **No kernel holds the gap.** S's kernels range from 0.3 % faster to 1.4 % slower per call. The difference is spread across
  nearly every op, at about the size of the card-to-card spread (S's ms per token is 1.2 % apart between the two cards).
- GPU op time per forward is 0.3 % higher in S. Wall per decode forward is 0.7 % higher (S 21.36 ms, P 21.21 ms), so about half of
  this window's gap is outside the timed kernels.
- What makes the off step slower is still not known. A clock or power-state difference between the arms is the one candidate the
  data leaves, and it was not tested (no clock log in these windows).

## What this means

- **No giveup on HIP.** Leaving the draft would make the plain steps slower, not faster. A giveup lever, if built, belongs to Metal
  only, where the tax is real (0.970) and the likely cause is the lost token feedback plus 5 copy dispatches per step (a code read in
  `2026-11-27-inkling2-graph-taps.md`, not measured).
- **No kernel lever on the off path.** An off request's plain step on HIP is 1 to 2 % slower than a drafting-mode one (W1 1.0 %,
  W3 1.8 % with the graph). It runs the same kernels, and no kernel carries the difference (W4). On HIP the off path is what
  `--spec off` and a follow-up turn whose reuse is over 128 tokens run (`DFLASH_RESYNC_REUSE_MAX`, `engine.rs:1231`). The one
  untested candidate is GPU clock state; a window that logs `rocm-smi` clocks during S and P would settle it.

## Raw

`raw/tat/` (the window scripts: `window.sh` stops radiance and restarts it on any exit; `w1.sh` to `w4.sh` the stages, `short.json`
W4's prompts), `raw/w1/` to `raw/w4/` (each run's stdout and stderr, per-card logs), `raw/optable.py` (W4's op-table diff).
