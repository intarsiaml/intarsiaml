//! Inkling-2-Mini (`inkling2_loop`) in the generic model: one [`InkLayer`] per physical layer (weights), a model-level
//! table of 48 visits (`(layer, pass)`, state slots per visit), and the per-pass workspace (block stack, partial, bank,
//! messages). Formulas: docs/plans/2026-11-21-inkling2-port.md section a; op contracts: `crate::inkling2::ops`.
//!
//! Per visit (launches): `InkInProj` -> `InkKvPrologue` -> `RelSinkAttn` -> `Matmul` (wo) -> `ConvMix` (attn_sconv, the MLP
//! input mix and, on a looped visit, the MLP blend) -> `Matmul` (router, f32) -> `MoeRoute` -> `MoeExperts` (situ, NVFP4) or
//! `MoeExpertsMxfp8` -> `ConvMix` (mlp_sconv, block residual, the NEXT visit's attention mix, blend and norms, or the
//! output mix and final norm after the last visit). A looped visit adds one `AttnResMix` for the next visit's messages.
//! The next visit's mix cannot be fused where its sources are not `(blocks, sum)`: at the loop restart `(core_start, p >= 1)`
//! (the bank is copied out, the prelude restored, and a standalone `AttnResMix` (+ `LoopBlend`) runs), and on visit 0 (a
//! plain `RmsNorm` of the normed embedding).
//!
//! Workspace layout: the block stack `S`, partial `P`, bank `B`, attention inputs `X`, messages `M` and blend destinations are
//! planes of `[T, D]` at stride `T * D` for the pass's `T` (they live within one pass). The partial lives in `S[nb]` when the
//! visit it enters is the first of an attn-res block (so the push is free and the MLP mix reads `S[0..nb+1]`), else in
//! `P[0]` / `P[1]`; [`plan_visits`] fixes every location at load.

use super::*;
use crate::inkling2::config::InkDims;
use crate::inkling2::ops::{nq as nq_width, InkAttrs};
use crate::state::RingKind;
use std::collections::BTreeMap;

/// Rows a ring keeps beyond the history a call reads (conv: `K - 1`, SWA KV: the window): how far a truncate or a speculative
/// rollback may cut (spec section f: at least `max verify rows - 1 + rollback depth` = 6).
pub const INK_RING_MARGIN: usize = 16;

/// Passes of up to this many rows compute the loop messages of a whole pass at its restart: the 4 message rows of every core
/// layer read only the bank (spec a12), which the restart writes and nothing else writes until the next restart, so one
/// `AttnResMix` over `InkModel::msg_q_all` replaces one call per looped visit; each query is computed exactly as in a 4-query
/// call (same per-query-batch code), so the messages are bitwise the same. Longer passes (prefill chunks) and teacher-forced
/// passes (the bank is uploaded per visit) keep the per-visit call.
pub const INK_MSG_PRE_ROWS: usize = 16;

/// `INTARSIA_INK_MSG_PRE`: `1` / `on` = the per-pass message `AttnResMix` ([`INK_MSG_PRE_ROWS`]) instead of one per looped
/// visit, `0` / `off` = per visit, unset / `auto` = per pass on Metal (lane ink-dfuse: -0.19 ms per decode step, job E #11003),
/// per visit elsewhere. The same bits either way.
fn ink_msg_pre_env() -> Option<bool> {
    static V: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    *V.get_or_init(|| match std::env::var("INTARSIA_INK_MSG_PRE").ok().as_deref().map(str::trim) {
        Some("1") | Some("on") => Some(true),
        Some("0") | Some("off") => Some(false),
        _ => None,
    })
}

/// `INTARSIA_INK_ATTN_FUSED`: `1` / `on` = `InkAttnDecode` (op 75) on every visit of up to 16 rows the backend admits it for,
/// `0` / `off` = always the `InkKvPrologue` + `RelSinkAttn` pair, unset / `auto` = [`ink_attn_fused_rule`] on Metal (the pair
/// elsewhere). Both give the same bits (the fused kernel is bitwise the pair), so this only moves time.
fn ink_attn_fused_env() -> Option<bool> {
    static V: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    *V.get_or_init(|| match std::env::var("INTARSIA_INK_ATTN_FUSED").ok().as_deref().map(str::trim) {
        Some("1") | Some("on") => Some(true),
        Some("0") | Some("off") => Some(false),
        _ => None,
    })
}

/// `INTARSIA_INK_DEBUG_DISPATCHES` (debug only, lane ink-dfuse): `k` adds k tiny dependent `Add` dispatches ([1, 32] bf16)
/// per solo one-row decode step, spread over the visits right after each attention, to measure what one more transition costs
/// in the real decode chain. They write only the first 32 elements of `aproj` / `aout`, which wo and the attention-side
/// ConvMix overwrite right after, so the bits do not change. Unset / 0 = nothing (no effect on plans or bits).
fn ink_debug_dispatches() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("INTARSIA_INK_DEBUG_DISPATCHES").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0))
}

/// `INTARSIA_INK_PREFILL_FUSED` (lane ink-cuda-attn, briefs 30a / 30b; default on, `=0` off): prefill chunks (more than 16 rows)
/// take the fused `InkAttnDecode` where the backend admits it (CUDA `ink_attn_decode_prefill_bf16`: the flash kernel forms the rel bias,
/// no `[T,H,E]` table), else the pair. Bitwise the pair either way; warm-serve prefill +2.7-4.1 % at 1k-16k on CUDA (#11632).
/// Metal and cpu admit op 75 at 1..=16 rows only, so the pair runs there. Read once.
fn ink_prefill_fused_env() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| !std::env::var("INTARSIA_INK_PREFILL_FUSED").is_ok_and(|v| v.trim() == "0"))
}

/// The most keys a solo one-row decode visit reads and still takes the fused `InkAttnDecode` on Metal: the measured 16.4k prompt
/// plus its 256 generated tokens, rounded up (lane ink-decroof #11983); above it the pair, as at 32k (lane ink-m-attn).
const INK_ATTN_FUSED_SOLO_KEYS: usize = 16_896;

/// Whether a visit's attention of `rows` rows ending at context `ctx` (positions `0..ctx`) takes the fused `InkAttnDecode`
/// instead of the pair, on Metal. From lane ink-m-attn's per-visit timings (docs/results/2026-11-21-inkling2-metal-attn.md),
/// keyed on the keys a row reads (`ctx`, at most the window on an SWA visit): 1 row fused up to 4096 keys (measured: fused wins at
/// 512 / 1024 / 4096 keys, the pair at 32768), 2..=4 rows fused up to 512 keys (pair at 1024 SWA), more rows the pair (the fused
/// threadgroups each redo the row's q / r and their split's bias). A solo one-row step (`batched` false) is fused up to
/// [`INK_ATTN_FUSED_SOLO_KEYS`] (lane ink-decroof #11983: within one process, fused vs the pair +0.8 % decode at 4.1k context,
/// +0.9 % at 8.2k, +0.6 % at 16.4k); a batched step's one-row calls keep 4096 (not measured above it).
pub(crate) fn ink_attn_fused_rule(rows: usize, local: bool, ctx: usize, window: usize, batched: bool) -> bool {
    let keys = if local && window > 0 { ctx.min(window) } else { ctx };
    match rows {
        1 if !batched => keys <= INK_ATTN_FUSED_SOLO_KEYS,
        1 => keys <= 4096,
        2..=4 => keys <= 512,
        _ => false,
    }
}

/// `INTARSIA_INK_FP8_PROJ`: `0` = the fp8 in-projection always as its three `MatmulFp8` packs (A/B); unset / anything else = the
/// e4m3 `InkInProj` where the backend admits it. Only read under `INTARSIA_INK_ATTN_QUANT=fp8`.
fn ink_fp8_proj_fused() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| !std::env::var("INTARSIA_INK_FP8_PROJ").is_ok_and(|v| v.trim() == "0"))
}

/// `INTARSIA_INK_ROUTE_FUSED`: `1` / `on` = `InkRoute` (op 76: the router GEMV and `MoeRoute` in one launch) on every call of up to
/// 16 rows the backend admits it for, `0` / `off` = the router matmul + `MoeRoute`, unset / `auto` = fused on Metal (lane
/// ink-dfuse: -0.11 ms per decode step, job E #11003), the pair elsewhere. Both give the same bits on a backend (the fused
/// kernel is bitwise its pair), so this only moves time.
fn ink_route_fused_env() -> Option<bool> {
    static V: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    *V.get_or_init(|| match std::env::var("INTARSIA_INK_ROUTE_FUSED").ok().as_deref().map(str::trim) {
        Some("1") | Some("on") => Some(true),
        Some("0") | Some("off") => Some(false),
        _ => None,
    })
}

/// The largest pass [`ink_rows_exact`] runs on the row-exact kernels (2..=16 rows): a packed-prefill segment has more
/// (`Model::pack_min_rows`; lane ink-hip-bpf).
pub(crate) const INK_ROWS_EXACT_MAX: usize = 16;

/// The prefill/decode overlap default for Inkling-2 when `INTARSIA_OVERLAP` is unset (lane ink-hip-overlap,
/// docs/results/2026-11-26-inkling2-hip-overlap.md): `true` turns it on for a batching engine (`serve --max-batch` > 1) on HIP
/// without a prefix store. Off (opt-in with `INTARSIA_OVERLAP=1`): gate 4's paired windows S1-S3 (n = 3) cut real-prompt ITL p99
/// at 16 streams to 0.383 [0.326, 0.440] of main's, but at 8 streams the interval's upper bound is 0.863 (rule: <= 0.70). Every
/// stream's output is bitwise its solo run's either way.
pub(crate) const INK_OVERLAP_DEFAULT: bool = false;
/// The Inkling-2 default of `INTARSIA_OVERLAP_PACE_MS` (lane ink-hip-overlap, window O3): with the twin's stream at high priority,
/// at most one decode step per 150 ms while a chunk is in flight (about 2-4 per 2048-row chunk).
pub(crate) const INK_OVERLAP_PACE_MS_DEFAULT: u64 = 150;

/// The packed prefill default when `INTARSIA_INK_PACK` is unset (lane ink-hip-bpf, docs/results/2026-11-26-inkling2-hip-bpf.md):
/// on since window 9 (coordinator's rule: the pooled 4-stream filler TTFT p50 interval reaches 1 %; every stream bitwise its solo
/// run). It applies only where packing can run: a batching engine (`serve --max-batch` > 1) on HIP or cpu (`Model::ink_pack_capable`).
pub(crate) const INK_PACK_DEFAULT: bool = true;

/// `INTARSIA_INK_PACK` (lane ink-hip-bpf): `1` packs several Inkling-2 prompts' prefill chunks into one pass in a batching engine
/// (`serve --max-batch` > 1) on a backend with the segment-table `ConvMix`; `0` prefills them one by one. Unset:
/// [`INK_PACK_DEFAULT`]. Every stream's output is bitwise its solo run's either way. Read once.
pub(crate) fn ink_pack_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| match std::env::var("INTARSIA_INK_PACK").ok().as_deref().map(str::trim) {
        Some("1") => true,
        Some("0") => false,
        _ => INK_PACK_DEFAULT,
    })
}

/// The packed-prefill workspace rows when `INTARSIA_INK_PACK_ROWS` is unset (lane ink-hip-bpf); 0: the prefill chunk's. Not 4096
/// by default: its +606 MiB comes out of the KV budget, and at the default `--kv-fraction` a B16 server's context is already
/// clamped (2791 tokens with it, `--max-batch 16`, window 9). With `--kv-fraction 0.9` it costs no KV and gives the measured gains.
pub(crate) const INK_PACK_ROWS_DEFAULT: usize = 0;

/// `INTARSIA_INK_PACK_ROWS` (lane ink-hip-bpf): rows of the Inkling-2 workspace of a model loaded to batch with packed prefill on,
/// when above the prefill chunk (more VRAM: ~0.28 MB per row on Inkling-2-Mini); `0`: the chunk's; unset:
/// [`INK_PACK_ROWS_DEFAULT`]. Read at load.
pub(crate) fn ink_pack_rows_env() -> usize {
    std::env::var("INTARSIA_INK_PACK_ROWS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(INK_PACK_ROWS_DEFAULT)
}

/// Whether an Inkling-2 pass of `t` rows runs under `exact_rows` (the row-exact kernels): on Metal, CUDA and HIP for 2..=16 rows (the
/// 1-row kernels are the reference the rows kernels are bitwise to; HIP since lane ink-hip-spec), unless `INTARSIA_INK_ROWS_EXACT=0`.
/// Larger passes (prefill chunks) take the fast kernels and are not bitwise a decode step's rows on Metal.
pub(crate) fn ink_rows_exact(backend: &str, t: usize) -> bool {
    static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let off = *OFF.get_or_init(|| std::env::var("INTARSIA_INK_ROWS_EXACT").is_ok_and(|v| v.trim() == "0"));
    !off && matches!(backend, "metal" | "cuda" | "hip") && (2..=INK_ROWS_EXACT_MAX).contains(&t)
}

/// `INTARSIA_INK_VERIFY_P12` (lane ink-cuda-attn, brief 26): the CUDA verify pass takes the P12 copy of wo at all its rows
/// (1..=`p12::ROWS_MAX`, the rows-exact P12 kernel, bitwise the bf16 rows GEMV each row) instead of the bf16 wo above
/// `DENSE_ROWS_MAX` rows (the verify head takes the P12 rows head through `Model::head_proj` either way). Default on (bitwise: greedy md5 unchanged, +1.1-1.3 % spec-on decode, fleetq #11494);
/// `0` reverts. CUDA only: Metal and every non-verify call keep `DENSE_ROWS_MAX`. Read once.
pub(crate) fn verify_p12(backend: &str) -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let on = *ON.get_or_init(|| !std::env::var("INTARSIA_INK_VERIFY_P12").is_ok_and(|v| v.trim() == "0"));
    backend == "cuda" && on
}

/// `INTARSIA_INK_VERIFY_P12_ROWS=N` (lane ink-metal-verify, opt-in): on Metal a verify pass takes the P12 copies of the
/// in-projection and wo at 1..=N rows (N clamped to `p12::DENSE_ROWS_MAX..=p12::ROWS_MAX`; the rows-exact P12 kernels are
/// bitwise their bf16 twins at 1..=16 rows) instead of 1..=`DENSE_ROWS_MAX`. Unset (or unparsable) = `DENSE_ROWS_MAX`, no
/// change. Other backends and non-verify calls ignore it. Read once.
pub(crate) fn metal_verify_p12_rows() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        let lo = crate::quant::p12::DENSE_ROWS_MAX;
        std::env::var("INTARSIA_INK_VERIFY_P12_ROWS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .map_or(lo, |n| n.clamp(lo, crate::quant::p12::ROWS_MAX))
    })
}

/// Where a partial lives (see the module doc).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Loc {
    Stack(usize),
    P(usize),
}

#[derive(Clone, Debug)]
pub(super) struct InkVisit {
    pub layer: usize,
    pub pass: usize,
    /// Blocks on the stack when the visit starts, and where its input partial is.
    pub nb_in: usize,
    pub partial_in: Loc,
    /// Where its output partial goes (the sum of the MLP-side `ConvMix`), and the blocks after it (`nb_in + first`).
    pub dest: Loc,
    pub nb_out: usize,
    /// `(core_start, p >= 1)`: copy the bank out of `(S[bank_stack], bank_partial)` and restore the prelude first.
    pub restart: bool,
    pub bank_stack: usize,
    pub bank_partial: Loc,
    /// State slots: KV (`Ring` for SWA, `AttnKv` for full), K/V conv windows (`Ring`, 2 planes), attn / mlp conv windows (`Ring`, 2 planes).
    pub kv_slot: usize,
    pub kvconv_slot: usize,
    pub hconv_slot: usize,
}

/// Routed experts of one layer.
pub(super) enum InkExperts {
    /// `MoeExperts` inputs 3..8: gate rows then up rows (de-interleaved at load), `gscales [E,3]` = amax / denominator.
    Nvfp4 { gate_up_w: TensorRef, gate_up_s: TensorRef, down_w: TensorRef, down_s: TensorRef, gscales: TensorRef },
    /// `MoeExpertsMxfp8` inputs 3..7 (w13 de-interleaved at load).
    Mxfp8 { w13: TensorRef, s13: TensorRef, w2: TensorRef, s2: TensorRef },
}

/// The loop controllers of a core layer, streams `(q, k, v, mlp)` stacked: `down [4,G,2D]`, `gain` / `forget [4,D,G]`, and the
/// message queries `[4,D]` f32 (x D^-0.5).
pub(super) struct InkCtrl {
    pub down: TensorRef,
    pub gain: TensorRef,
    pub forget: TensorRef,
    pub msg_q: TensorRef,
}

/// The attention in-projection of one layer.
pub(super) enum InkInW {
    /// The stacked `[q | r | gate | sink | k (| k taps) | v (| v taps)]` rows as stored (bf16), `[nq + 2 nk, D]`: one `InkInProj`.
    Stacked(TensorRef),
    /// `INTARSIA_INK_ATTN_QUANT` (opt-in, lane ink-fp8): the q, k and v packs quantised at load, each with its own scale, run as
    /// three `MatmulFp8` / `MatmulMxfp4` calls (no op contract change).
    Packs(Box<[QTensor; 3]>),
    /// `INTARSIA_INK_ATTN_QUANT=fp8`: the stacked rows in e4m3 `[nq + 2 nk, D]` with one scale per pack `[3]` f32, one
    /// `InkInProj` (e4m3 variant) where the backend has a kernel for it; `packs` are `MatmulFp8` views of the same bytes (the
    /// fallback, bitwise the same values per the op contract).
    Fp8 { w: TensorRef, scales: TensorRef, packs: Box<[QTensor; 3]> },
}

/// `INTARSIA_INK_ATTN_QUANT` (`fp8`, `mxfp4`; the off spellings of `INTARSIA_LMHEAD_QUANT`), else the recipe's
/// `[tuning.<backend>] ink_attn_quant`; unset on both: the bf16 projections as stored.
pub const ATTN_QUANT_ENV: &str = "INTARSIA_INK_ATTN_QUANT";

/// `INTARSIA_INK_ATTN_QUANT_KEEP` (lane ink-q8, with a per-row `INTARSIA_INK_ATTN_QUANT` only): comma-separated in-projection segments
/// kept at their checkpoint precision (bf16) instead of the 8-bit format: `wr` (wr_du), `sink` (attn_sink_proj), `sconv` (the K and V
/// sconv weight projections of the full layers), `gate` (gate_attn), `wq` (wq_du).
pub const ATTN_QUANT_KEEP_ENV: &str = "INTARSIA_INK_ATTN_QUANT_KEEP";

fn attn_quant_keep() -> Result<Vec<&'static str>> {
    let v = std::env::var(ATTN_QUANT_KEEP_ENV).unwrap_or_default();
    let mut keep = Vec::new();
    for t in v.split(',').map(|t| t.trim()).filter(|t| !t.is_empty()) {
        keep.push(match t {
            "wr" => "attn.wr_du.",
            "sink" => "attn.attn_sink_proj.",
            "sconv" => "sconv.weight_proj",
            "gate" => "attn.gate_attn.",
            "wq" => "attn.wq_du.",
            other => return Err(Error::model(format!("{ATTN_QUANT_KEEP_ENV}: '{other}' (wr | sink | sconv | gate | wq)"))),
        });
    }
    Ok(keep)
}

/// `INTARSIA_INK_ACT_QUANT` (`w4a4` / `w4a16`), else the recipe's `[tuning.<backend>] act_quant`; unset on both: `w4a16`
/// (16-bit expert activations). `w4a4` quantises the expert inputs as the checkpoint's `required_activation_quantization`
/// (contract: `crate::inkling2::ops`, `ink.act_quant = 1`).
pub const ACT_QUANT_ENV: &str = "INTARSIA_INK_ACT_QUANT";

/// The expert activation mode from its spelling (`w4a16` -> 0, `w4a4` -> 1).
/// `INTARSIA_INK_MOE_REPACK` (CUDA; default on since brief 45): the NVFP4 expert weights are repacked in place at load for the
/// decode kernels' warp steps (`ink.moe_layout = 1`); the decode kernels and the tensor-core prefill (`ink_moe_mma`) read that
/// layout, the same bits as the checkpoint layout. Unset: on with 16-bit expert activations, off with W4A4 (which the repacked
/// kernels do not run); `0`: off; `1`: on (an error with W4A4).
pub const MOE_REPACK_ENV: &str = "INTARSIA_INK_MOE_REPACK";

/// Whether the repack is on for this backend and expert activation mode (`act_quant`: 1 = W4A4); `Err` for `1` with W4A4.
fn moe_repack_wanted(b: &dyn Backend, act_quant: u8) -> Result<bool> {
    if b.name() != "cuda" {
        return Ok(false);
    }
    match std::env::var(MOE_REPACK_ENV).ok().map(|v| v.trim().to_string()).as_deref() {
        Some("0") => Ok(false),
        Some("1") if act_quant == 1 => Err(Error::model(format!("inkling2: {MOE_REPACK_ENV}=1 does not combine with W4A4 expert activations"))),
        Some("1") => Ok(true),
        _ => Ok(act_quant == 0),
    }
}

pub fn parse_act_quant(v: &str) -> Result<u8> {
    match v.trim().to_ascii_lowercase().as_str() {
        "w4a16" | "a16" | "0" | "off" => Ok(0),
        "w4a4" | "a4" | "1" | "on" => Ok(1),
        other => Err(Error::model(format!("inkling2 act_quant '{other}' (w4a16 or w4a4)"))),
    }
}

pub(super) struct InkLayer {
    pub local: bool,
    /// `layer % n_layers_per_attn_res_block == 0`: pushes its input partial as a block.
    pub first: bool,
    /// `[q | r | gate | sink]`, `[k | k_taps]`, `[v | v_taps]` rows stacked, `[nq + 2 nk, D]` (or its quantised packs).
    pub in_w: InkInW,
    pub nq: usize,
    pub nk: usize,
    /// Lag-major static K / V taps `[K, Hk*Dh]` (SWA: from `[C,1,K]`; full: `static_w`).
    pub ktaps: TensorRef,
    pub vtaps: TensorRef,
    pub qscale: TensorRef,
    pub rscale: TensorRef,
    pub relproj: TensorRef,
    /// `[D, H*Dh]`, bf16 as stored or quantised (`INTARSIA_INK_ATTN_QUANT`).
    pub wo: QTensor,
    /// `INTARSIA_INK_PACK12` (lane ink-pack12; lossless; default on Metal): the bf16 in-projection stack and wo as P12
    /// too (`quant::p12`), for the 1..=`DENSE_ROWS_MAX`-row calls where the backend has the kernels; larger calls keep the
    /// bf16.
    pub in_p12: Option<QTensor>,
    pub wo_p12: Option<QTensor>,
    /// Attention-input norms `[3, D]` (SWA: `attn_norm` three times; full: q / k / v input norms).
    pub norm3: TensorRef,
    pub mlp_norm: TensorRef,
    pub attn_sconv: TensorRef,
    pub mlp_sconv: TensorRef,
    pub router: TensorRef,
    pub router_bias: TensorRef,
    pub experts: InkExperts,
    /// `attn_queries.{i-1}` `[1|3, D]` f32 x D^-0.5 (None for layer 0), `mlp_queries.{i}` `[1, D]`.
    pub attn_q: Option<TensorRef>,
    pub mlp_q: TensorRef,
    pub ctrl: Option<InkCtrl>,
}

pub(super) struct InkWs {
    pub max_tokens: usize,
    pub s: Buffer,
    pub p: Buffer,
    pub bank: Buffer,
    pub x: Buffer,
    pub msg: Buffer,
    pub dst: Buffer,
    pub emb: Buffer,
    pub pq: Buffer,
    pub pk: Buffer,
    pub pv: Buffer,
    pub q: Buffer,
    pub rel: Buffer,
    pub k: Buffer,
    pub v: Buffer,
    pub o: Buffer,
    pub aproj: Buffer,
    pub aout: Buffer,
    pub mlpin: Buffer,
    pub moe: Buffer,
    pub rl: Buffer,
    pub rw: Buffer,
    pub ri: Buffer,
    /// i32 `[4, max_tokens]`: the segment rows of a packed prefill pass (`SegTab::meta`; lane ink-hip-bpf).
    pub pmeta: Buffer,
}

/// A batched decode pass (`Model::forward_batch`, lane ink-batch): `rows` sequences, one row each, at the positions in `pos`
/// (i32 `[rows]`, device); the stateful ops run in their row-table form (`inkling2::ops`, "Row tables") on the row table the
/// step uploaded (`Model::upload_row_table`). `max_pos` is the largest position (the attention selection rule's context).
pub(super) struct InkBatch {
    pub rows: usize,
    pub pos: TensorRef,
    pub max_pos: usize,
}

/// A packed prefill pass (lane ink-hip-bpf, docs/results/2026-11-26-inkling2-hip-bpf.md): several sequences' chunks as row
/// segments of one pass. The row-wise ops run once over all rows; `InkKvPrologue` / `RelSinkAttn` once per segment on its rows
/// and its own state at its own position; `ConvMix` in its segment-table form (`OpCall::segs`); the experts once per `moe` range.
pub(crate) struct InkPacked<'a> {
    /// The segments in row order (`Seg::pos` = the sequence's length before the pass).
    pub segs: &'a [super::Seg<'a>],
    /// i32 `[4, T]`, the segment rows of the pass (`SegTab::meta`), already uploaded.
    pub meta: TensorRef,
    /// Row ranges `(lo, n)` of the expert calls: each takes the one form its segments' solo calls take.
    pub moe: Vec<(usize, usize)>,
}

pub(super) struct InkModel {
    /// Shared with a decode twin ([`InkModel::twin`], lane ink-hip-overlap): the weights are read-only once loaded.
    pub layers: std::sync::Arc<Vec<InkLayer>>,
    pub visits: Vec<InkVisit>,
    /// Planes of the block stack (`max nb_out + 1`).
    pub n_stack: usize,
    pub embed_norm: TensorRef,
    /// `output_query` `[1, D]` f32 x D^-0.5 and the final norm as `[1, D]`.
    pub out_q: TensorRef,
    pub final_norm: TensorRef,
    /// The message queries of all core layers stacked `[4 * n_core, D]` f32 (layer `core_start + j` at rows `4j..4j+4`): one
    /// `AttnResMix` at the loop restart computes the messages of the whole pass ([`INK_MSG_PRE_ROWS`]).
    pub msg_q_all: Option<TensorRef>,
    pub ws: InkWs,
    pub dims: InkDims,
    /// `ink.act_quant` of the expert calls: 0 16-bit activations (default), 1 W4A4 (`ACT_QUANT_ENV`, else the recipe's
    /// `[tuning.<backend>] act_quant`; opt-in, changes outputs).
    pub act_quant: u8,
    /// `ink.moe_layout` of the NVFP4 expert calls (`MOE_REPACK_ENV`, CUDA only, default 0): 1 = the weights were repacked at load
    /// (`inkling2::ops::moe_repack_rows`).
    pub moe_layout: u8,
}

/// Teacher-forced inputs / dumped tensors by the oracle's names (`vNN.partial_in`, `vNN.attn_out`, `final_hidden`, ...):
/// `(shape, f32 values)`.
pub type InkTensors = BTreeMap<String, (Vec<usize>, Vec<f32>)>;

/// The visit table with every partial / block location (module doc). Errors when the layer pattern breaks the rules the
/// locations rely on (a first-of-block visit whose partial is not on the stack).
pub(super) fn plan_visits(ink: &InkDims) -> Result<(Vec<InkVisit>, usize)> {
    let vis = ink.visits();
    let first = |l: usize| l % ink.block == 0;
    let restart = |l: usize, p: usize| ink.looped() && l == ink.core_start && p >= 1;
    let (mut nb, mut partial) = (0usize, Loc::Stack(0));
    let mut prelude = (0usize, Loc::Stack(0));
    let mut out = Vec::new();
    let mut n_stack = 1;
    for (vi, &(l, p)) in vis.iter().enumerate() {
        let (mut bank_stack, mut bank_partial) = (0, Loc::P(0));
        if ink.looped() && l == ink.core_start {
            if p == 0 {
                prelude = (nb, partial);
            } else {
                bank_stack = prelude.0 + 1;
                bank_partial = partial;
                if bank_stack + 1 != nb {
                    return Err(Error::model(format!("inkling2: the bank at visit {vi} is not one block and the partial ({nb} blocks, prelude {})", prelude.0)));
                }
                (nb, partial) = prelude;
            }
        }
        if first(l) && partial != Loc::Stack(nb) {
            return Err(Error::model(format!("inkling2: visit {vi} (layer {l}) starts a block but its partial is not on the stack")));
        }
        if !first(l) && matches!(partial, Loc::Stack(_)) {
            return Err(Error::model(format!("inkling2: visit {vi} (layer {l}) has its partial on the stack")));
        }
        let nb_out = nb + usize::from(first(l));
        let next_on_stack = vis.get(vi + 1).is_some_and(|&(nl, np)| first(nl) && !restart(nl, np));
        let dest = if next_on_stack {
            Loc::Stack(nb_out)
        } else {
            match partial {
                Loc::P(0) => Loc::P(1),
                _ => Loc::P(0),
            }
        };
        if let Loc::Stack(i) = dest {
            n_stack = n_stack.max(i + 1);
        }
        n_stack = n_stack.max(nb_out.max(1));
        out.push(InkVisit {
            layer: l,
            pass: p,
            nb_in: nb,
            partial_in: partial,
            dest,
            nb_out,
            restart: restart(l, p),
            bank_stack,
            bank_partial,
            kv_slot: 0,
            kvconv_slot: 0,
            hconv_slot: 0,
        });
        nb = nb_out;
        partial = dest;
    }
    Ok((out, n_stack))
}

/// The state slots of every visit, appended to `specs` (their indices go into the visits). `act` is the slots' dtype (the
/// slot-dtype rule: K, V and conv inputs are stored as the call computes them).
pub(super) fn push_slots(visits: &mut [InkVisit], ink: &InkDims, dims: &ModelDims, act: DType, specs: &mut Vec<SlotSpec>) {
    let ckv = dims.n_kv_heads * dims.head_dim;
    let m = INK_RING_MARGIN;
    for v in visits.iter_mut() {
        // the row-table form of InkAttnDecode reaches the KV slot's and the K/V conv ring's entries as one run
        // (`2 * kv_slot .. + 4`): the conv ring is the next slot
        v.kv_slot = specs.len();
        specs.push(if ink.local[v.layer] {
            SlotSpec::Ring { rows: ink.window + m, width: ckv, planes: 2, dtype: act, margin: m, kind: RingKind::InkKv }
        } else {
            SlotSpec::AttnKv { n_kv_heads: dims.n_kv_heads, head_dim: dims.head_dim, dtype: act }
        });
        v.kvconv_slot = specs.len();
        debug_assert_eq!(v.kvconv_slot, v.kv_slot + 1);
        specs.push(SlotSpec::Ring { rows: ink.k_conv - 1 + m, width: ckv, planes: 2, dtype: act, margin: m, kind: RingKind::InkConv });
        v.hconv_slot = specs.len();
        specs.push(SlotSpec::Ring { rows: ink.k_conv - 1 + m, width: dims.hidden, planes: 2, dtype: act, margin: m, kind: RingKind::InkConv });
    }
}

/// Host values of a float tensor.
fn host(src: &dyn WeightSource, name: &str) -> Result<(Vec<usize>, Vec<f32>)> {
    let info = src.info(name).ok_or_else(|| Error::model(format!("tensor '{name}' not found in checkpoint")))?;
    Ok((info.shape.clone(), crate::weights::to_f32_vec(info.dtype, src.bytes(name)?)?))
}

fn wdt_of(src: &dyn WeightSource, root: &str) -> DType {
    src.info(&format!("{root}.embed.weight")).map(|i| i.dtype).unwrap_or(DType::Bf16)
}

/// Totals of the P12 packs made at load (`INTARSIA_INK_PACK12`, lane ink-pack12).
#[derive(Default)]
pub(crate) struct P12Stats {
    pub elems: usize,
    pub escapes: usize,
    /// device bytes of the packs (codes + aux)
    pub bytes: usize,
    pub tensors: usize,
    pub secs: f64,
}

impl P12Stats {
    /// Pack a bf16 `[n, k]` weight (little-endian bytes) and upload it as a `p12` [`QTensor`].
    pub(crate) fn pack(&mut self, b: &dyn Backend, w: &[u8], n: usize, k: usize) -> Result<QTensor> {
        let t0 = std::time::Instant::now();
        let p = crate::quant::p12::pack_bytes(w, n, k, 0)?;
        self.secs += t0.elapsed().as_secs_f64();
        self.elems += n * k;
        self.escapes += p.escapes();
        self.bytes += p.bytes();
        self.tensors += 1;
        p.upload(b)
    }
    pub(crate) fn note(&self, what: &str) -> String {
        format!(
            "P12 ({}=0 turns it off): {what} packed lossless to 12 bits ({} tensors, {:.3} GB, was {:.3} GB bf16; escapes {:.2e}; {:.1} s)",
            crate::quant::p12::ENV,
            self.tensors,
            self.bytes as f64 / 1e9,
            (2 * self.elems) as f64 / 1e9,
            self.escapes as f64 / self.elems.max(1) as f64,
            self.secs
        )
    }
}

fn encode(dt: DType, v: &[f32]) -> Result<Vec<u8>> {
    super::gemma::encode_floats(dt, v)
}

/// Rows `2j` then `2j + 1` of every expert of an `[E, 2I, W]` tensor of `esz`-byte elements: gate rows first, then up.
fn deinterleave(bytes: &[u8], e: usize, two_i: usize, row_bytes: usize) -> Vec<u8> {
    let mut out = vec![0u8; bytes.len()];
    let half = two_i / 2;
    for ex in 0..e {
        let base = ex * two_i * row_bytes;
        for r in 0..two_i {
            let src = if r < half { 2 * r } else { 2 * (r - half) + 1 };
            out[base + r * row_bytes..base + (r + 1) * row_bytes].copy_from_slice(&bytes[base + src * row_bytes..base + (src + 1) * row_bytes]);
        }
    }
    out
}

/// What [`load`] needs from the recipe: the layer module template (`...layers.{i}`) and the root of the top-level tensors.
pub(super) struct InkNames {
    pub layer: String,
    pub root: String,
}

/// Load every layer, the visit table, slots and workspace. `bytes` counts the device bytes.
#[allow(clippy::too_many_arguments)]
pub(super) fn load(
    b: &dyn Backend,
    src: &dyn WeightSource,
    dims: &ModelDims,
    names: &InkNames,
    act: DType,
    mt: usize,
    attn_quant: Option<crate::quant::head::HeadQuant>,
    act_quant: u8,
    batched: bool,
    slot_specs: &mut Vec<SlotSpec>,
    bytes: &mut u64,
) -> Result<InkModel> {
    let ink = dims.ink.clone().ok_or_else(|| Error::model("inkling2 recipe on a config that is not inkling2_loop"))?;
    let d = dims.hidden;
    let (h, hk, dh, dr) = (dims.n_heads, dims.n_kv_heads, dims.head_dim, ink.d_rel);
    let ckv = hk * dh;
    let kc = ink.k_conv;
    let s = (d as f32).powf(-0.5);
    // device bytes of the quantised projections (`attn_quant`), added to `bytes` at the end
    let qbytes = std::cell::Cell::new(0u64);
    // lossless 12-bit copies of the bf16 in-projection and wo (lane ink-pack12, default on Metal, CUDA, HIP); not with a quantised
    // projection, nor for a model loaded to batch (`LoadOptions::batched`: its plan would drop them)
    let pack12 = crate::quant::p12::enabled(b, batched) && attn_quant.is_none() && wdt_of(src, &names.root) == DType::Bf16;
    // the decode repack of the NVFP4 experts (MOE_REPACK_ENV, CUDA only)
    let repack = moe_repack_wanted(b, act_quant)? && crate::inkling2::ops::moe_repack_fits(d, ink.inter);
    if repack {
        eprintln!("inkling2: NVFP4 experts repacked for the decode kernels ({MOE_REPACK_ENV}=0 turns it off)");
    }
    let mut p12_stats = P12Stats::default();
    // lane ink-q8: the per-row 8-bit study formats are host emulation (dequantised f32 weights), cpu only; the nominal 8-bit bytes
    // of one layer's in-projection and wo, summed over the visits at the end
    // lane ink-hip-i8: `int8_row` on a backend with the i8 kernels (HIP) loads REAL i8 weights instead: the in-projection and wo as i8 +
    // row scales in the `in_p12` / `wo_p12` slots (decode / verify calls, 1..=16 rows), and the bf16 weight the codes mean as the
    // resident weight for prefill and every call without an i8 kernel
    let i8_real = attn_quant.is_some_and(|k| k.i8_real(b));
    let row_emul = attn_quant.is_some_and(|k| k.is_row_emulated()) && !i8_real;
    if let Some(k) = attn_quant {
        crate::quant::head::emulation_guard(k, b)?;
    }
    let keep = attn_quant_keep()?;
    if !keep.is_empty() && !row_emul {
        return Err(Error::model(format!("{ATTN_QUANT_KEEP_ENV} needs {ATTN_QUANT_ENV} = fp8_row or int8_row")));
    }
    let mut nominal: Vec<(u64, u64)> = vec![(0, 0); dims.n_layers];
    let mut put = |data: &[u8], dt: DType, shape: &[usize]| -> Result<TensorRef> {
        let buf = crate::backend::upload_new(b, data)?;
        *bytes += data.len() as u64;
        Ok(TensorRef::new(buf, dt, shape))
    };
    // zero-copy where the checkpoint layout is already the op layout
    let direct = |name: &str, shape: Option<&[usize]>| -> Result<TensorRef> { load_tensor(b, src, name, shape) };
    let root = |n: &str| format!("{}.{n}", names.root);
    let wdt = src.info(&root("embed.weight")).map(|i| i.dtype).unwrap_or(DType::Bf16);
    let queries = |put: &mut dyn FnMut(&[u8], DType, &[usize]) -> Result<TensorRef>, v: Vec<f32>, q: usize| -> Result<TensorRef> {
        let v: Vec<f32> = v.iter().map(|x| x * s).collect();
        put(&encode(DType::F32, &v)?, DType::F32, &[q, d])
    };
    let n_core = ink.core_end - ink.core_start;
    let (mcq, mckv) = if ink.looped() {
        let (sa, a) = host(src, &root("middle_cycle_cross_pass_queries"))?;
        let (sb, bq) = host(src, &root("middle_cycle_cross_pass_kv_queries"))?;
        if sa != [2 * n_core, d] || sb != [2 * n_core, d] {
            return Err(Error::model(format!("inkling2: cross-pass queries {sa:?} / {sb:?}, expected [{}, {d}]", 2 * n_core)));
        }
        (a, bq)
    } else {
        (Vec::new(), Vec::new())
    };
    let mut layers = Vec::new();
    // the message queries of every core layer, in layer order (`InkModel::msg_q_all`)
    let mut all_q4: Vec<f32> = Vec::new();
    for li in 0..dims.n_layers {
        let p = names.layer.replace("{i}", &li.to_string());
        let t = |n: &str| format!("{p}.{n}");
        let local = ink.local[li];
        // the tensor pattern must agree with local_layer_ids (the oracle asserts the same)
        let has_static = src.info(&t("attn.k_sconv.weight")).is_some();
        let has_dyn = src.info(&t("attn.k_sconv.static_w")).is_some();
        if local != has_static || local == has_dyn {
            return Err(Error::model(format!("inkling2: layer {li} is {} in local_layer_ids but its tensors say otherwise", if local { "SWA" } else { "full" })));
        }
        // stacked in-projection: [q | r | gate | sink] from x_q, [k | k taps] from x_k, [v | v taps] from x_v
        let mut parts: Vec<(String, usize)> = vec![
            (t("attn.wq_du.weight"), h * dh),
            (t("attn.wr_du.weight"), h * dr),
            (t("attn.gate_attn.weight"), h * dh),
            (t("attn.attn_sink_proj.weight"), h),
            (t("attn.wk_dv.weight"), ckv),
        ];
        if !local {
            parts.push((t("attn.k_sconv.weight_proj"), hk * kc));
        }
        parts.push((t("attn.wv_dv.weight"), ckv));
        if !local {
            parts.push((t("attn.v_sconv.weight_proj"), hk * kc));
        }
        let mut stacked = Vec::new();
        for (name, rows) in &parts {
            let info = src.info(name).ok_or_else(|| Error::model(format!("tensor '{name}' not found in checkpoint")))?;
            if info.shape != [*rows, d] || info.dtype != wdt {
                return Err(Error::model(format!("tensor '{name}' is {} {:?}, expected {wdt} [{rows}, {d}]", info.dtype, info.shape)));
            }
            stacked.extend_from_slice(src.bytes(name)?);
        }
        let nq = nq_width(h, dh, dr);
        let nk = ckv + if local { 0 } else { hk * kc };
        // per tensor class: the in-projection only where its P12 kernel is faster (`p12::pack_in_proj`)
        let in_p12 = if pack12 && crate::quant::p12::pack_in_proj(b.name()) { Some(p12_stats.pack(b, &stacked, nq + 2 * nk, d)?) } else { None };
        let mut in_i8: Option<QTensor> = None;
        let in_w = match attn_quant {
            None => InkInW::Stacked(put(&stacked, wdt, &[nq + 2 * nk, d])?),
            // real i8 weights (lane ink-hip-i8): the codes + row scales for decode, `bf16(q * scale)` as the stacked weight
            Some(kind) if kind.i8_real(b) => {
                let r = crate::quant::head::quantize_i8_rows(wdt, &stacked, d, 0, nq + 2 * nk)?;
                qbytes.set(qbytes.get() + (r.q.len() + 4 * r.scales.len()) as u64);
                in_i8 = Some(r.upload(b, nq + 2 * nk, d)?);
                InkInW::Stacked(put(&r.deq_bf16, DType::Bf16, &[nq + 2 * nk, d])?)
            }
            // per-row 8-bit study formats: each segment quantised row by row, dequantised to f32 (the kept segments exactly)
            Some(kind) if kind.is_row_emulated() => {
                let es = wdt.size_bytes();
                let mut deq: Vec<u8> = Vec::with_capacity((nq + 2 * nk) * d * 4);
                let mut r0 = 0;
                let mut nom = 0u64;
                let stats = std::env::var("INTARSIA_INK_ATTN_QUANT_STATS").is_ok_and(|v| v.trim() == "1");
                for (name, rows) in &parts {
                    let seg = &stacked[r0 * d * es..(r0 + rows) * d * es];
                    if keep.iter().any(|t| name.contains(t)) {
                        deq.extend(crate::weights::to_f32_vec(wdt, seg)?.iter().flat_map(|x| x.to_le_bytes()));
                        nom += (rows * d * es) as u64;
                    } else {
                        let q = crate::quant::head::quantize_host(kind, wdt, seg, *rows, d, 0, *rows)?;
                        if stats {
                            // relative rms error of the segment and the share of weights moved by more than 5 % of the row's amax
                            let (w0, w1) = (crate::weights::to_f32_vec(wdt, seg)?, q.parts[0].to_f32());
                            let (mut num, mut den, mut big) = (0f64, 0f64, 0usize);
                            for (r, (a, b)) in w0.chunks(d).zip(w1.chunks(d)).enumerate() {
                                let amax = a.iter().fold(0f32, |m, v| m.max(v.abs()));
                                for (x, y) in a.iter().zip(b) {
                                    num += ((x - y) as f64).powi(2);
                                    den += (*x as f64).powi(2);
                                    big += ((x - y).abs() > 0.05 * amax) as usize;
                                }
                                let _ = r;
                            }
                            eprintln!(
                                "{ATTN_QUANT_ENV} layer {li} {}: rel rms err {:.3e}, {:.2e} of weights moved > 5% of row amax",
                                name.rsplit("attn.").next().unwrap_or(name).trim_end_matches(".weight"),
                                (num / den).sqrt(),
                                big as f64 / w0.len() as f64
                            );
                        }
                        deq.extend_from_slice(&q.parts[0].data);
                        nom += (rows * d + 4 * rows) as u64;
                    }
                    r0 += rows;
                }
                nominal[li].0 = nom;
                InkInW::Stacked(put(&deq, DType::F32, &[nq + 2 * nk, d])?)
            }
            Some(kind) => {
                // each pack its own scale (fp8: one per tensor), from the checkpoint's bf16 rows; the bf16 stack is not uploaded
                let es = wdt.size_bytes();
                let pack = |r0: usize, n: usize| -> Result<QTensor> {
                    let hq = crate::quant::head::quantize_host(kind, wdt, &stacked[r0 * d * es..(r0 + n) * d * es], n, d, 0, n)?;
                    qbytes.set(qbytes.get() + hq.parts.iter().map(|p| p.data.len() as u64).sum::<u64>());
                    hq.upload(b)
                };
                // diagnostic: the smallest amax of a segment against its pack's amax (a tiny one loses e4m3 range to the shared scale)
                if std::env::var("INTARSIA_INK_ATTN_QUANT_STATS").is_ok_and(|v| v.trim() == "1") {
                    let mut r0 = 0;
                    let mut line = format!("{ATTN_QUANT_ENV} layer {li}:");
                    for (name, rows) in &parts {
                        let v = crate::weights::to_f32_vec(wdt, &stacked[r0 * d * es..(r0 + rows) * d * es])?;
                        let amax = v.iter().fold(0f32, |m, x| m.max(x.abs()));
                        let rms = (v.iter().map(|x| (*x as f64) * (*x as f64)).sum::<f64>() / v.len() as f64).sqrt();
                        line.push_str(&format!(" {}={amax:.3e}/{rms:.2e}", name.rsplit("attn.").next().unwrap_or(name).trim_end_matches(".weight")));
                        r0 += rows;
                    }
                    eprintln!("{line}");
                }
                if kind == crate::quant::head::HeadQuant::Fp8 {
                    // one e4m3 buffer for the fused op, the packs as row views of it with their own `(scale, 0)` tensors
                    let ranges = [(0, nq), (nq, nk), (nq + nk, nk)];
                    let mut data = Vec::with_capacity((nq + 2 * nk) * d);
                    let mut sc = [0f32; 3];
                    for (j, &(r0, n)) in ranges.iter().enumerate() {
                        let hq = crate::quant::head::quantize_host(kind, wdt, &stacked[r0 * d * es..(r0 + n) * d * es], n, d, 0, n)?;
                        sc[j] = hq.parts[1].to_f32()[0];
                        data.extend_from_slice(&hq.parts[0].data);
                    }
                    let w = TensorRef::new(crate::backend::upload_new(b, &data)?, DType::Fp8E4m3, &[nq + 2 * nk, d]);
                    let scales = TensorRef::new(crate::backend::upload_new(b, &encode(DType::F32, &sc)?)?, DType::F32, &[3]);
                    qbytes.set(qbytes.get() + data.len() as u64 + 12);
                    let mut packs = Vec::new();
                    for (j, &(r0, n)) in ranges.iter().enumerate() {
                        let s2 = crate::quant::fp8::scales_tensor(sc[j], 0.0);
                        let s2 = TensorRef::new(crate::backend::upload_new(b, &s2.data)?, DType::F32, &[2]);
                        packs.push(QTensor { format: crate::quant::FP8_E4M3, n, k: d, parts: vec![w.rows(r0, n), s2], act_quant: false, act_fp8: false });
                    }
                    let packs: [QTensor; 3] = packs.try_into().map_err(|_| Error::invalid("three packs"))?;
                    InkInW::Fp8 { w, scales, packs: Box::new(packs) }
                } else {
                    InkInW::Packs(Box::new([pack(0, nq)?, pack(nq, nk)?, pack(nq + nk, nk)?]))
                }
            }
        };
        // lag-major taps [K, C]: `[C,1,K]` has tap K-1 on the current token; `static_w [K,C]` already has lag 0 first
        let lag_major = |put: &mut dyn FnMut(&[u8], DType, &[usize]) -> Result<TensorRef>, name: &str, c: usize| -> Result<TensorRef> {
            let (sh, v) = host(src, name)?;
            if sh != [c, 1, kc] {
                return Err(Error::model(format!("tensor '{name}' is {sh:?}, expected [{c}, 1, {kc}]")));
            }
            let mut o = vec![0f32; kc * c];
            for ch in 0..c {
                for l in 0..kc {
                    o[l * c + ch] = v[ch * kc + (kc - 1 - l)];
                }
            }
            put(&encode(wdt, &o)?, wdt, &[kc, c])
        };
        let (ktaps, vtaps) = if local {
            (lag_major(&mut put, &t("attn.k_sconv.weight"), ckv)?, lag_major(&mut put, &t("attn.v_sconv.weight"), ckv)?)
        } else {
            (direct(&t("attn.k_sconv.static_w"), Some(&[kc, ckv]))?, direct(&t("attn.v_sconv.static_w"), Some(&[kc, ckv]))?)
        };
        let relproj = direct(&t("attn.rel_logits_proj.proj"), None)?;
        let ext = if local { ink.window } else { ink.rel_extent };
        if relproj.shape != [dr, ext] {
            return Err(Error::model(format!("layer {li}: rel_logits_proj.proj is {:?}, expected [{dr}, {ext}]", relproj.shape)));
        }
        let norm3 = {
            let mut v = Vec::new();
            for n in if local { ["attn_norm"; 3] } else { ["q_input_norm", "k_input_norm", "v_input_norm"] } {
                let (sh, x) = host(src, &t(&format!("{n}.weight")))?;
                if sh != [d] {
                    return Err(Error::model(format!("layer {li}: {n} is {sh:?}")));
                }
                v.extend(x);
            }
            put(&encode(wdt, &v)?, wdt, &[3, d])?
        };
        let attn_q = if li == 0 {
            None
        } else {
            let (sh, v) = host(src, &root(&format!("attn_res.attn_queries.{}", li - 1)))?;
            let q = if local { 1 } else { 3 };
            if sh.iter().product::<usize>() != q * d {
                return Err(Error::model(format!("attn_queries.{} is {sh:?}, expected {q} x {d}", li - 1)));
            }
            Some(queries(&mut put, v, q)?)
        };
        let (_, mq) = host(src, &root(&format!("attn_res.mlp_queries.{li}")))?;
        let mlp_q = queries(&mut put, mq, 1)?;
        let ctrl = if ink.looped() && (ink.core_start..ink.core_end).contains(&li) {
            let g = ink.gate_rank;
            let (mut dn, mut gn, mut fg) = (Vec::new(), Vec::new(), Vec::new());
            for sname in ["attn", "k", "v", "mlp"] {
                for (vec, n, shape) in [(&mut dn, "down_weight", [g, 2 * d]), (&mut gn, "gain_weight", [d, g]), (&mut fg, "forget_weight", [d, g])] {
                    let name = t(&format!("controllers.{sname}.{n}"));
                    let info = src.info(&name).ok_or_else(|| Error::model(format!("tensor '{name}' not found in checkpoint")))?;
                    if info.shape != shape || info.dtype != wdt {
                        return Err(Error::model(format!("tensor '{name}' is {:?}, expected {shape:?}", info.shape)));
                    }
                    vec.extend_from_slice(src.bytes(&name)?);
                }
            }
            let j = li - ink.core_start;
            // streams (q, k, v, mlp) = (queries[j,0], kv[j,0], kv[j,1], queries[j,1]) (oracle a12)
            let row = |v: &[f32], r: usize| v[r * d..(r + 1) * d].to_vec();
            let mut q4 = row(&mcq, 2 * j);
            q4.extend(row(&mckv, 2 * j));
            q4.extend(row(&mckv, 2 * j + 1));
            q4.extend(row(&mcq, 2 * j + 1));
            all_q4.extend_from_slice(&q4);
            Some(InkCtrl {
                down: put(&dn, wdt, &[4, g, 2 * d])?,
                gain: put(&gn, wdt, &[4, d, g])?,
                forget: put(&fg, wdt, &[4, d, g])?,
                msg_q: queries(&mut put, q4, 4)?,
            })
        } else {
            None
        };
        // experts: NVFP4 (packed u8 codes) or MXFP8 (e4m3 values), by the stored dtype
        let (e, inter) = (ink.experts, ink.inter);
        let w13n = t("mlp.experts.w13_weight");
        let w13i = src.info(&w13n).ok_or_else(|| Error::model(format!("tensor '{w13n}' not found in checkpoint")))?;
        let experts = match w13i.dtype {
            DType::U8 => {
                let sn = t("mlp.experts.w13_weight_scale");
                let gu = deinterleave(src.bytes(&w13n)?, e, 2 * inter, d / 2);
                let si = src.info(&sn).ok_or_else(|| Error::model(format!("tensor '{sn}' not found")))?;
                if w13i.shape != [e, 2 * inter, d / 2] || si.shape != [e, 2 * inter, d / 16] || si.dtype != DType::Fp8E4m3 {
                    return Err(Error::model(format!("layer {li}: NVFP4 w13 {:?} / scales {} {:?}", w13i.shape, si.dtype, si.shape)));
                }
                let gs = deinterleave(src.bytes(&sn)?, e, 2 * inter, d / 16);
                let scale = |w: &str| -> Result<Vec<f32>> {
                    let (sa, amax) = host(src, &t(&format!("mlp.experts.{w}_weight_amax")))?;
                    let (_, den) = host(src, &t(&format!("mlp.experts.{w}_weight_outer_scale_denominator")))?;
                    if sa != [e] || den.len() != 1 || !(den[0] > 0.0) {
                        return Err(Error::model(format!("layer {li}: {w} amax {sa:?} / denominator {den:?}")));
                    }
                    Ok(amax.iter().map(|a| a / den[0]).collect())
                };
                let (a13, a2) = (scale("w13")?, scale("w2")?);
                let g3: Vec<f32> = (0..e).flat_map(|x| [a13[x], a13[x], a2[x]]).collect();
                if repack {
                    use crate::inkling2::ops::moe_repack_rows;
                    let (mut gu, mut gs) = (gu, gs);
                    moe_repack_rows(&mut gu, d / 2, 4, 8, 16);
                    moe_repack_rows(&mut gs, d / 16, 4, 8, 2);
                    let (w2n, s2n) = (t("mlp.experts.w2_weight"), t("mlp.experts.w2_weight_scale"));
                    for (n, want) in [(&w2n, [e, d, inter / 2]), (&s2n, [e, d, inter / 16])] {
                        let i = src.info(n).ok_or_else(|| Error::model(format!("tensor '{n}' not found")))?;
                        if i.shape != want {
                            return Err(Error::model(format!("layer {li}: NVFP4 {n} {:?}, expected {want:?}", i.shape)));
                        }
                    }
                    let mut w2 = src.bytes(&w2n)?.to_vec();
                    let mut s2 = src.bytes(&s2n)?.to_vec();
                    moe_repack_rows(&mut w2, inter / 2, 8, 4, 16);
                    moe_repack_rows(&mut s2, inter / 16, 8, 4, 2);
                    InkExperts::Nvfp4 {
                        gate_up_w: put(&gu, DType::U8, &[e, 2 * inter, d / 2])?,
                        gate_up_s: put(&gs, DType::Fp8E4m3, &[e, 2 * inter, d / 16])?,
                        down_w: put(&w2, DType::U8, &[e, d, inter / 2])?,
                        down_s: put(&s2, DType::Fp8E4m3, &[e, d, inter / 16])?,
                        gscales: put(&encode(DType::F32, &g3)?, DType::F32, &[e, 3])?,
                    }
                } else {
                InkExperts::Nvfp4 {
                    gate_up_w: put(&gu, DType::U8, &[e, 2 * inter, d / 2])?,
                    gate_up_s: put(&gs, DType::Fp8E4m3, &[e, 2 * inter, d / 16])?,
                    down_w: direct(&t("mlp.experts.w2_weight"), Some(&[e, d, inter / 2]))?,
                    down_s: direct(&t("mlp.experts.w2_weight_scale"), Some(&[e, d, inter / 16]))?,
                    gscales: put(&encode(DType::F32, &g3)?, DType::F32, &[e, 3])?,
                }
                }
            }
            DType::Fp8E4m3 => {
                let sn = t("mlp.experts.w13_weight_scale");
                if w13i.shape != [e, 2 * inter, d] {
                    return Err(Error::model(format!("layer {li}: MXFP8 w13 {:?}", w13i.shape)));
                }
                let w13 = deinterleave(src.bytes(&w13n)?, e, 2 * inter, d);
                let s13 = deinterleave(src.bytes(&sn)?, e, 2 * inter, d / 32);
                InkExperts::Mxfp8 {
                    w13: put(&w13, DType::Fp8E4m3, &[e, 2 * inter, d])?,
                    s13: put(&s13, DType::U8, &[e, 2 * inter, d / 32])?,
                    w2: direct(&t("mlp.experts.w2_weight"), Some(&[e, d, inter]))?,
                    s2: direct(&t("mlp.experts.w2_weight_scale"), Some(&[e, d, inter / 32]))?,
                }
            }
            other => return Err(Error::model(format!("layer {li}: experts stored as {other} (NVFP4 u8 or MXFP8 e4m3)"))),
        };
        let sconv = |put: &mut dyn FnMut(&[u8], DType, &[usize]) -> Result<TensorRef>, n: &str| lag_major(put, &t(&format!("{n}.weight")), d);
        let attn_sconv = sconv(&mut put, "attn_sconv")?;
        let mlp_sconv = sconv(&mut put, "mlp_sconv")?;
        let wo_p12 = if pack12 { Some(p12_stats.pack(b, src.bytes(&t("attn.wo_ud.weight"))?, d, h * dh)?) } else { None };
        // real i8 wo (lane ink-hip-i8): codes + scales for decode, the dequantised bf16 weight as `wo`
        let (wo_i8, wo_deq) = match attn_quant {
            Some(kind) if kind.i8_real(b) => {
                let name = t("attn.wo_ud.weight");
                let info = src.info(&name).ok_or_else(|| Error::model(format!("tensor '{name}' not found in checkpoint")))?;
                if info.shape != [d, h * dh] {
                    return Err(Error::model(format!("tensor '{name}' is {:?}, expected [{d}, {}]", info.shape, h * dh)));
                }
                let r = crate::quant::head::quantize_i8_rows(info.dtype, src.bytes(&name)?, h * dh, 0, d)?;
                qbytes.set(qbytes.get() + (r.q.len() + 4 * r.scales.len()) as u64);
                let q = r.upload(b, d, h * dh)?;
                let w = put(&r.deq_bf16, DType::Bf16, &[d, h * dh])?;
                (Some(q), Some(w))
            }
            _ => (None, None),
        };
        layers.push(InkLayer {
            local,
            first: li % ink.block == 0,
            in_w,
            nq,
            nk,
            ktaps,
            vtaps,
            qscale: direct(&t("attn.q_l2_clip.scale"), Some(&[h, dh]))?,
            rscale: direct(&t("attn.rel_l2_clip.scale"), Some(&[h, dr]))?,
            relproj,
            wo: {
                let name = t("attn.wo_ud.weight");
                match attn_quant {
                    Some(_) if wo_deq.is_some() => QTensor { format: crate::quant::BF16, n: d, k: h * dh, parts: vec![wo_deq.clone().unwrap()], act_quant: false, act_fp8: false },
                    None => {
                        let w = direct(&name, Some(&[d, h * dh]))?;
                        QTensor { format: crate::quant::BF16, n: d, k: h * dh, parts: vec![w], act_quant: false, act_fp8: false }
                    }
                    Some(kind) => {
                        let info = src.info(&name).ok_or_else(|| Error::model(format!("tensor '{name}' not found in checkpoint")))?;
                        if info.shape != [d, h * dh] {
                            return Err(Error::model(format!("tensor '{name}' is {:?}, expected [{d}, {}]", info.shape, h * dh)));
                        }
                        let hq = crate::quant::head::quantize_host(kind, info.dtype, src.bytes(&name)?, d, h * dh, 0, d)?;
                        qbytes.set(qbytes.get() + hq.parts.iter().map(|p| p.data.len() as u64).sum::<u64>());
                        if kind.is_row_emulated() {
                            nominal[li].1 = (d * h * dh + 4 * d) as u64;
                        }
                        hq.upload(b)?
                    }
                }
            },
            in_p12: in_p12.or(in_i8),
            wo_p12: wo_p12.or(wo_i8),
            norm3,
            mlp_norm: direct(&t("mlp_norm.weight"), Some(&[d]))?.reshaped(&[1, d]),
            attn_sconv,
            mlp_sconv,
            router: direct(&t("mlp.gate.weight"), Some(&[e, d]))?,
            router_bias: direct(&t("mlp.gate.bias"), Some(&[e]))?,
            experts,
            attn_q,
            mlp_q,
            ctrl,
        });
    }
    let embed_norm = direct(&root("embed_norm.weight"), Some(&[d]))?;
    let (_, oq) = host(src, &root("attn_res.output_query"))?;
    let out_q = queries(&mut put, oq, 1)?;
    let final_norm = direct(&root("norm.weight"), Some(&[d]))?.reshaped(&[1, d]);
    let (mut visits, n_stack) = plan_visits(&ink)?;
    push_slots(&mut visits, &ink, dims, act, slot_specs);
    let ws = InkWs::alloc(b, mt, act, dims, &ink, n_stack)?;
    let msg_q_all = if ink.looped() { Some(queries(&mut put, all_q4, 4 * n_core)?) } else { None };
    *bytes += qbytes.get();
    if i8_real {
        eprintln!(
            "inkling2: in_proj + wo as int8 + one f32 scale per row (INTARSIA_INK_ATTN_QUANT = int8_row; changes outputs): {:.3} GB of i8 copies for 1..={} rows (decode / verify), bf16(q * scale) kept for prefill",
            qbytes.get() as f64 / 1e9,
            crate::quant::i8row::ROWS_MAX
        );
    }
    if row_emul {
        // nominal 8-bit bytes read per token: every visit reads its layer's in-projection and wo
        let (inp, wo) = visits.iter().fold((0u64, 0u64), |(a, w), v| (a + nominal[v.layer].0, w + nominal[v.layer].1));
        let bf16_attn: u64 = visits.iter().map(|v| {
            let l = &layers[v.layer];
            ((l.nq + 2 * l.nk) * d * 2 + d * h * dh * 2) as u64
        }).sum();
        eprintln!(
            "inkling2: row-quant nominal bytes per token ({} visits): in_proj {:.4} GB, wo {:.4} GB (attention {:.4} GB, bf16 {:.4} GB); weights are held as dequantised f32 here (cpu reference)",
            visits.len(),
            inp as f64 / 1e9,
            wo as f64 / 1e9,
            (inp + wo) as f64 / 1e9,
            bf16_attn as f64 / 1e9
        );
    }
    if pack12 {
        *bytes += p12_stats.bytes as u64;
        eprintln!("{}", p12_stats.note("in_proj + wo"));
    }
    Ok(InkModel {
        layers: std::sync::Arc::new(layers),
        visits,
        n_stack,
        embed_norm,
        out_q,
        final_norm,
        msg_q_all,
        ws,
        dims: ink,
        act_quant,
        moe_layout: repack as u8,
    })
}

impl InkModel {
    /// The decode twin's Inkling model (R3d, lane ink-hip-overlap): the same layers, visits and weights (shared, read-only),
    /// with its own workspace of `mt` rows, so a batched decode step on the twin and a prefill pass on the main model touch
    /// disjoint buffers.
    pub(super) fn twin(&self, b: &dyn Backend, mt: usize, act: DType, dims: &ModelDims) -> Result<InkModel> {
        let ws = InkWs::alloc(b, mt, act, dims, &self.dims, self.n_stack)?;
        // the zero fills ran on stream 0; the twin launches on stream 1
        b.synchronize(0)?;
        Ok(InkModel {
            layers: self.layers.clone(),
            visits: self.visits.clone(),
            n_stack: self.n_stack,
            embed_norm: self.embed_norm.clone(),
            out_q: self.out_q.clone(),
            final_norm: self.final_norm.clone(),
            msg_q_all: self.msg_q_all.clone(),
            ws,
            dims: self.dims.clone(),
            act_quant: self.act_quant,
            moe_layout: self.moe_layout,
        })
    }
}

impl InkWs {
    fn alloc(b: &dyn Backend, mt: usize, act: DType, dims: &ModelDims, ink: &InkDims, n_stack: usize) -> Result<InkWs> {
        let (d, esz) = (dims.hidden, act.size_bytes());
        let (h, hk, dh) = (dims.n_heads, dims.n_kv_heads, dims.head_dim);
        let ckv = hk * dh;
        let e_max = ink.window.max(ink.rel_extent);
        let a = |n: usize| -> Result<Buffer> {
            let buf = b.alloc(n.max(16), MemKind::Device)?;
            b.zero(&buf, 0)?;
            Ok(buf)
        };
        Ok(InkWs {
            max_tokens: mt,
            s: a(n_stack * mt * d * esz)?,
            p: a(2 * mt * d * esz)?,
            bank: a(2 * mt * d * esz)?,
            x: a(3 * mt * d * esz)?,
            // 4 planes per pass for any pass, or the 4 * n_core planes of a whole pass for passes of up to INK_MSG_PRE_ROWS rows
            msg: a((4 * mt).max(4 * (ink.core_end - ink.core_start) * mt.min(INK_MSG_PRE_ROWS)) * d * 4)?,
            dst: a(3 * mt * d * 4)?,
            emb: a(mt * d * esz)?,
            pq: a(mt * nq_width(h, dh, ink.d_rel) * esz)?,
            pk: a(mt * (ckv + hk * ink.k_conv) * esz)?,
            pv: a(mt * (ckv + hk * ink.k_conv) * esz)?,
            q: a(mt * h * dh * esz)?,
            rel: a(mt * h * e_max * esz)?,
            k: a(mt * ckv * esz)?,
            v: a(mt * ckv * esz)?,
            o: a(mt * h * dh * esz)?,
            aproj: a(mt * d * esz)?,
            aout: a(mt * d * esz)?,
            mlpin: a(mt * d * esz)?,
            moe: a(mt * d * esz)?,
            rl: a(mt * ink.experts * 4)?,
            rw: a(mt * ink.top_k * 4)?,
            ri: a(mt * ink.top_k * 4)?,
            pmeta: a(4 * mt * 4)?,
        })
    }

    pub(super) fn bytes(&self) -> usize {
        [&self.s, &self.p, &self.bank, &self.x, &self.msg, &self.dst, &self.emb, &self.pq, &self.pk, &self.pv, &self.q, &self.rel, &self.k, &self.v, &self.o, &self.aproj, &self.aout, &self.mlpin, &self.moe, &self.rl, &self.rw, &self.ri, &self.pmeta]
            .iter()
            .map(|b| b.bytes())
            .sum()
    }
}

/// `n` planes `[t, w]` of `buf` from plane `start`, at stride `t * w` (`[n, t, w]`).
fn planes(buf: &Buffer, dt: DType, start: usize, n: usize, t: usize, w: usize) -> TensorRef {
    let mut x = TensorRef::new(buf.clone(), dt, &[n, t, w]);
    x.offset = start * t * w * dt.size_bytes();
    x
}

fn plane(buf: &Buffer, dt: DType, i: usize, t: usize, w: usize) -> TensorRef {
    planes(buf, dt, i, 1, t, w).reshaped(&[t, w])
}

impl Model {
    fn ink_loc(&self, l: Loc, t: usize) -> TensorRef {
        let ink = self.ink.as_ref().expect("inkling2 model");
        let d = self.dims.hidden;
        match l {
            Loc::Stack(i) => plane(&ink.ws.s, self.act, i, t, d),
            Loc::P(i) => plane(&ink.ws.p, self.act, i, t, d),
        }
    }

    /// A copy inside the device (skipped while a plan is being recorded: phantom buffers have no memory).
    fn ink_copy(&self, dst: &TensorRef, src: &TensorRef) -> Result<()> {
        if self.recorder.lock().unwrap().is_some() {
            return Ok(());
        }
        self.backend.copy(&dst.buf, dst.offset, &src.buf, src.offset, src.nbytes(), self.stream)
    }

    fn ink_upload(&self, dst: &TensorRef, v: &[f32]) -> Result<()> {
        if v.len() != dst.numel() {
            return Err(Error::invalid(format!("inkling2 teacher forcing: {} values for {:?}", v.len(), dst.shape)));
        }
        self.backend.upload(&dst.buf, dst.offset, &encode(dst.dtype, v)?, self.stream)
    }

    fn ink_download(&self, x: &TensorRef) -> Result<Vec<f32>> {
        self.backend.synchronize(self.stream)?;
        let mut b = vec![0u8; x.nbytes()];
        self.backend.download(&x.buf, x.offset, &mut b, self.stream)?;
        if x.dtype == DType::I32 {
            return Ok(b.chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f32).collect());
        }
        let mut o = vec![0f32; x.numel()];
        crate::dtype::decode_to_f32(x.dtype, &b, &mut o);
        Ok(o)
    }

    /// One Inkling-2 pass over `t` rows at positions `pos0..` of `st`, the final normed hidden state into `out` (`[t, D]`).
    /// `batch`: a batched decode step instead, row `r` the next token of sequence `r` (`st` is row 0's state, the carrier of
    /// the row-table calls; `pos0` the largest position).
    /// `tf`: teacher forcing (every visit's blocks / partial / bank and the head's from these tensors, every attention mix
    /// standalone); `dump`: collect the oracle-named intermediates (tests). `dpos`: the device position (`i32 [1]`) of a
    /// captured decode step: the positioned ops (`inkling2::ops::POSITIONED`) read it instead of `pos0`. `packed`: a packed
    /// prefill pass ([`InkPacked`]; `st` is its first segment's state, the carrier of the segment-table calls).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn ink_pass(
        &self,
        st: &SequenceState,
        batch: Option<&InkBatch>,
        packed: Option<&InkPacked<'_>>,
        ids: &TensorRef,
        t: usize,
        pos0: usize,
        out: &TensorRef,
        profile: bool,
        tf: Option<&InkTensors>,
        dump: Option<&mut InkTensors>,
        dpos: Option<&TensorRef>,
    ) -> Result<()> {
        // passes of 2..=16 rows take the row-exact kernels on Metal ([`ink_rows_exact`]), so any schedule of such passes
        // (decode, a small chunk, a rolled-back verify-sized pass) leaves the state a token-by-token decode would
        let mark = !self.verifying() && ink_rows_exact(self.backend.name(), t);
        if mark {
            self.exact_rows.store(true, std::sync::atomic::Ordering::Relaxed);
        }
        let r = self.ink_pass_rows(st, batch, packed, ids, t, pos0, out, profile, tf, dump, dpos);
        if mark {
            self.exact_rows.store(false, std::sync::atomic::Ordering::Relaxed);
        }
        r
    }

    #[allow(clippy::too_many_arguments)]
    fn ink_pass_rows(
        &self,
        st: &SequenceState,
        batch: Option<&InkBatch>,
        packed: Option<&InkPacked<'_>>,
        ids: &TensorRef,
        t: usize,
        pos0: usize,
        out: &TensorRef,
        profile: bool,
        tf: Option<&InkTensors>,
        mut dump: Option<&mut InkTensors>,
        dpos: Option<&TensorRef>,
    ) -> Result<()> {
        let im = self.ink.as_ref().ok_or_else(|| Error::invalid("inkling2 pass on another model"))?;
        let (ink, ws) = (&im.dims, &im.ws);
        if t > ws.max_tokens {
            return Err(Error::invalid(format!("inkling2 pass of {t} rows > workspace {}", ws.max_tokens)));
        }
        let d = self.dims.hidden;
        let (h, hk, dh, dr) = (self.dims.n_heads, self.dims.n_kv_heads, self.dims.head_dim, ink.d_rel);
        let act = self.act;
        let eps = self.dims.rms_eps;
        let ex = |op: Op, i: Vec<TensorRef>, o: Vec<TensorRef>, a: OpAttrs| self.exec(op, i, o, a, profile);
        // the stateful ops: in a batched step their row-table form over the state slot `slot` (entries `2 * slot ..`), in a
        // captured decode step (`dpos`) the device position
        let rowtab = |c: &mut OpCall, slot: usize| -> Result<()> {
            if let Some(bt) = batch {
                c.rows = Some(self.row_tab_for(bt.rows, slot, 0, 0).ok_or_else(|| Error::invalid("inkling2 batched step without its row table"))?);
                c.pos = Some(bt.pos.clone());
            } else {
                // a captured decode step: the device position
                c.pos = dpos.cloned();
            }
            Ok(())
        };
        let sx = |op: Op, i: Vec<TensorRef>, o: Vec<TensorRef>, a: OpAttrs, slot: usize| -> Result<()> {
            if let Some(pk) = packed.filter(|_| op == Op::ConvMix) {
                // a packed pass: the segment-table form (only ConvMix has one; the attention pair runs per segment, as solo calls)
                let mut c = OpCall::new(op, i, o, a);
                let rt = self
                    .row_tab_for(pk.segs.len(), slot, 0, 0)
                    .ok_or_else(|| Error::invalid("inkling2 packed prefill without the batched step's row table"))?;
                c.segs = Some(crate::ops::SegTab {
                    segs: pk.segs.iter().map(|g| (g.lo, g.len, g.pos)).collect(),
                    ptrs: rt.ptrs,
                    stride: rt.stride,
                    index: rt.index,
                    meta: pk.meta.clone(),
                });
                return self.exec_call(c, profile);
            }
            if batch.is_none() && dpos.is_none() {
                return ex(op, i, o, a);
            }
            let mut c = OpCall::new(op, i, o, a);
            rowtab(&mut c, slot)?;
            self.exec_call(c, profile)
        };
        let a0 = OpAttrs { eps, ..OpAttrs::default() };
        let none = |dt: DType, shape: &[usize]| TensorRef::new(ws.emb.clone(), dt, shape);
        let stack = |start: usize, n: usize| planes(&ws.s, act, start, n, t, d);
        let xs = |n: usize| planes(&ws.x, act, 0, n, t, d);
        let msgs = |start: usize, n: usize| planes(&ws.msg, DType::F32, start, n, t, d);
        // the messages of a whole pass at its restart (INK_MSG_PRE_ROWS): layer l's 4 rows at planes 4 * (l - core_start)
        let pre = tf.is_none() && t <= INK_MSG_PRE_ROWS && im.msg_q_all.is_some() && ink_msg_pre_env().unwrap_or(self.backend.name() == "metal");
        let mbase = |layer: usize| if pre { 4 * (layer - ink.core_start) } else { 0 };
        let bank = planes(&ws.bank, act, 0, 2, t, d);
        let dumping = dump.is_some();
        // host-computed dump tensors (router_sel = sigmoid(logits) + bias), merged into the dump at the end
        let mut extra: Vec<(String, (Vec<usize>, Vec<f32>))> = Vec::new();
        let mut put = |k: String, x: &TensorRef| -> Result<()> {
            if let Some(dm) = dump.as_deref_mut() {
                let v = self.ink_download(x)?;
                if k.ends_with(".sink") {
                    // the sink logits are the last H columns of pq
                    let w = x.shape[1];
                    let rows = x.shape[0];
                    let sink: Vec<f32> = (0..rows).flat_map(|r| v[r * w + w - h..(r + 1) * w].to_vec()).collect();
                    dm.insert(k, (vec![rows, h], sink));
                } else {
                    dm.insert(k, (x.shape.clone(), v));
                }
            }
            Ok(())
        };
        let get = |k: &str| -> Result<&(Vec<usize>, Vec<f32>)> {
            tf.and_then(|m| m.get(k)).ok_or_else(|| Error::invalid(format!("inkling2 teacher forcing: '{k}' missing")))
        };

        // a1: x0 = rms(embed[id], embed_norm), the partial of visit 0 (on the stack: layer 0 starts a block)
        let emb = plane(&ws.emb, act, 0, t, d);
        ex(Op::Embedding, vec![ids.clone(), self.embed.clone()], vec![emb.clone()], OpAttrs::default())?;
        ex(Op::RmsNorm, vec![emb, im.embed_norm.clone()], vec![stack(0, 1).reshaped(&[t, d])], a0.clone())?;
        put("embed".into(), &stack(0, 1).reshaped(&[t, d]))?;

        // the attention inputs of the next visit are already in X (the previous MLP-side ConvMix computed them)
        let mut x_ready = false;
        // only for a request that drafts (a sampled or plain request leaves its draft state inactive and never ingests)
        let drafting = st.dflash.as_ref().is_some_and(|d| d.active && d.synced);
        // (and a DFlash2 draft's, lane ink-dflash2: the same visits, one staging buffer per tap as `dflash_ingest` reads them)
        // (lane ink-hip-specflip (a): the draft this state's `dflash` belongs to, the first or the second)
        let dhead = self.dflash_of(st.dflash_alt_on);
        let (ds_taps, ds_feat): (&[usize], &[Buffer]) = match dhead.filter(|h| (h.dspark.is_some() || h.v2.is_some()) && drafting) {
            Some(h) if t <= h.feat_rows => (&h.taps, &h.feat),
            Some(_) => return Err(Error::invalid(format!("inkling2: a pass of {t} rows is longer than the draft's tap buffers"))),
            None => (&[], &[]),
        };
        // where tap `ti` of this pass goes: DSpark's one tap-major buffer (`[taps * t, d]`), or the DFlash2 draft's own buffer `ti`
        let per_tap = dhead.is_some_and(|h| h.dspark.is_none());
        let tap_dst = |ti: usize| -> TensorRef {
            if per_tap {
                TensorRef::new(ds_feat[ti].clone(), act, &[t, d])
            } else {
                TensorRef::new(ds_feat[0].clone(), act, &[ds_taps.len() * t, d]).rows(ti * t, t)
            }
        };
        let n_vis = im.visits.len();
        for (vi, v) in im.visits.iter().enumerate() {
            let l = &im.layers[v.layer];
            let tag = format!("v{vi:02}");
            let looped = v.pass > 0;
            let partial = self.ink_loc(v.partial_in, t);
            if let Some(_m) = tf {
                if v.nb_in > 0 {
                    self.ink_upload(&stack(0, v.nb_in), &get(&format!("{tag}.blocks"))?.1)?;
                }
                self.ink_upload(&partial, &get(&format!("{tag}.partial_in"))?.1)?;
                if looped {
                    self.ink_upload(&bank, &get(&format!("{tag}.bank"))?.1)?;
                }
                x_ready = false;
            } else if v.restart {
                // a12: bank = [the block after the prelude's, the partial], then the prelude is back (it never left the stack)
                self.ink_copy(&plane(&ws.bank, act, 0, t, d), &stack(v.bank_stack, 1).reshaped(&[t, d]))?;
                self.ink_copy(&plane(&ws.bank, act, 1, t, d), &self.ink_loc(v.bank_partial, t))?;
            }
            // the DSpark draft's taps (`model/dspark.rs`): the partial entering visits 5, 23, 41 of every pass, tap-major in one buffer
            if let Some(ti) = ds_taps.iter().position(|&x| x == vi) {
                self.ink_copy(&tap_dst(ti), &partial)?;
            }
            let ctrl = l.ctrl.as_ref();
            if looped && ctrl.is_none() {
                return Err(Error::invalid("inkling2: a looped visit of a layer without controllers"));
            }
            // a12 messages: attn_res(bank[:1], bank[1], MQ) -> M (4 f32 rows), unless the previous visit made them
            let mb = if looped { mbase(v.layer) } else { 0 };
            if looped && pre && v.restart {
                let all = im.msg_q_all.clone().expect("looped model");
                let nm = all.shape[0];
                ex(Op::AttnResMix, vec![planes(&ws.bank, act, 0, 1, t, d), plane(&ws.bank, act, 1, t, d), none(act, &[0]), all, none(act, &[0])], vec![msgs(0, nm)], a0.clone())?;
            } else if looped && !x_ready && !pre {
                let c = ctrl.unwrap();
                ex(Op::AttnResMix, vec![planes(&ws.bank, act, 0, 1, t, d), plane(&ws.bank, act, 1, t, d), none(act, &[0]), c.msg_q.clone(), none(act, &[0])], vec![msgs(0, 4)], a0.clone())?;
            }
            let nx = if l.local && !looped { 1 } else { 3 };
            if !x_ready {
                if v.nb_in == 0 {
                    // layer 0: no mix, the norms of the embedding itself
                    for j in 0..nx {
                        ex(Op::RmsNorm, vec![partial.clone(), l.norm3.rows(j, 1).reshaped(&[d])], vec![planes(&ws.x, act, j, 1, t, d).reshaped(&[t, d])], a0.clone())?;
                    }
                } else {
                    let aq = l.attn_q.as_ref().ok_or_else(|| Error::invalid("inkling2: attention queries missing"))?;
                    let nq = aq.shape[0];
                    if looped {
                        let c = ctrl.unwrap();
                        let dst = planes(&ws.dst, DType::F32, 0, nq, t, d);
                        ex(Op::AttnResMix, vec![stack(0, v.nb_in), partial.clone(), none(act, &[0]), aq.clone(), none(act, &[0])], vec![dst.clone()], a0.clone())?;
                        ex(Op::LoopBlend, vec![dst, msgs(mb, 3), c.down.rows(0, 3), c.gain.rows(0, 3), c.forget.rows(0, 3), l.norm3.clone()], vec![xs(3)], a0.clone())?;
                    } else {
                        ex(Op::AttnResMix, vec![stack(0, v.nb_in), partial.clone(), none(act, &[0]), aq.clone(), l.norm3.rows(0, nq)], vec![xs(nq)], a0.clone())?;
                    }
                }
            }
            for (j, n) in ["attn_in_q", "attn_in_k", "attn_in_v"].iter().enumerate() {
                put(format!("{tag}.{n}"), &planes(&ws.x, act, j.min(nx - 1), 1, t, d).reshaped(&[t, d]))?;
            }

            // ---- attention (a4-a11) ----
            let nqw = l.nq;
            let pq = TensorRef::new(ws.pq.clone(), act, &[t, nqw]);
            let pk = TensorRef::new(ws.pk.clone(), act, &[t, l.nk]);
            let pv = TensorRef::new(ws.pv.clone(), act, &[t, l.nk]);
            match &l.in_w {
                // the P12 copy (lossless, INTARSIA_INK_PACK12) on 1..=DENSE_ROWS_MAX rows (1..=ROWS_MAX in the GEMV form,
                // INTARSIA_INK_IN_PROJ_GEMV) where the backend admits it, else the bf16 stack (the same bits)
                InkInW::Stacked(w) => {
                    let mut done = false;
                    // real i8 weights (lane ink-hip-i8) in the slot: 1..=i8row::DENSE_ROWS_MAX rows, so a verify pass (up to 16 rows) reads the
                    // same i8 weights as a one-row decode step (rows-exact: spec on == spec off); P12 keeps its own limit
                    if let Some(p) = l.in_p12.as_ref().filter(|p| t <= if p.format == crate::quant::i8row::I8ROW { crate::quant::i8row::DENSE_ROWS_MAX } else if self.verifying() && self.backend.name() == "metal" { crate::quant::p12::in_proj_rows_max("metal").max(metal_verify_p12_rows()) } else { crate::quant::p12::in_proj_rows_max(self.backend.name()) }) {
                        let mut c = OpCall::new(Op::InkInProj, vec![xs(nx), p.parts[0].clone(), p.parts[1].clone()], vec![pq.clone(), pk.clone(), pv.clone()], OpAttrs::default());
                        c.exact_rows = self.verifying();
                        if self.registry.select(&c).is_ok() {
                            self.exec_call(c, profile)?;
                            done = true;
                        }
                    }
                    if !done {
                        ex(Op::InkInProj, vec![xs(nx), w.clone()], vec![pq.clone(), pk.clone(), pv.clone()], OpAttrs::default())?;
                    }
                }
                InkInW::Fp8 { w, scales, packs } => {
                    // the e4m3 InkInProj where the backend has a kernel for it (INTARSIA_INK_FP8_PROJ=0: always the packs)
                    let mut c = OpCall::new(Op::InkInProj, vec![xs(nx), w.clone(), scales.clone()], vec![pq.clone(), pk.clone(), pv.clone()], OpAttrs::default());
                    c.exact_rows = self.verifying();
                    if ink_fp8_proj_fused() && self.registry.select(&c).is_ok() {
                        self.exec_call(c, profile)?;
                    } else {
                        for (j, (wq, out)) in packs.iter().zip([&pq, &pk, &pv]).enumerate() {
                            let c = wq.call(planes(&ws.x, act, j.min(nx - 1), 1, t, d).reshaped(&[t, d]), out.clone());
                            ex(c.op, c.inputs, c.outputs, c.attrs)?;
                        }
                    }
                }
                InkInW::Packs(p) => {
                    // the InkInProj contract by hand: pack j reads input plane min(j, S-1)
                    for (j, (w, out)) in p.iter().zip([&pq, &pk, &pv]).enumerate() {
                        let c = w.call(planes(&ws.x, act, j.min(nx - 1), 1, t, d).reshaped(&[t, d]), out.clone());
                        ex(c.op, c.inputs, c.outputs, c.attrs)?;
                    }
                }
            }
            let e = l.relproj.shape[1];
            let o = TensorRef::new(ws.o.clone(), act, &[t, h * dh]);
            // the attention of each segment of a packed pass on its rows, state and position; of the pass itself otherwise
            let one = [super::Seg { st, lo: 0, len: t, pos: pos0 }];
            let asegs: &[super::Seg<'_>] = packed.map_or(&one[..], |pk| pk.segs);
            for sg in asegs {
                let (st, lo, t, pos0) = (sg.st, sg.lo, sg.len, sg.pos);
                let pq = pq.rows(lo, t);
                let (pk, pv) = (pk.rows(lo, t), pv.rows(lo, t));
                let o = o.rows(lo, t);
                let kvc = match &st.slots[v.kvconv_slot] {
                    StateSlot::Ring(r) => r,
                    _ => return Err(Error::invalid("inkling2: K/V conv slot is not a ring")),
                };
                let q = TensorRef::new(ws.q.clone(), act, &[lo + t, h, dh]).rows(lo, t);
                let rel = TensorRef::new(ws.rel.clone(), act, &[lo + t, h, e]).rows(lo, t);
                let k = TensorRef::new(ws.k.clone(), act, &[lo + t, hk, dh]).rows(lo, t);
                let vv = TensorRef::new(ws.v.clone(), act, &[lo + t, hk, dh]).rows(lo, t);
                let mut pa = OpAttrs { pos0, n_heads: h, n_kv_heads: hk, head_dim: dh, ..a0.clone() };
                pa.ink = InkAttrs {
                    qk_clip: ink.qk_clip,
                    rel_clip: ink.rel_clip,
                    tau_floor: if l.local { 0 } else { ink.n_floor },
                    tau_alpha: ink.alpha,
                    dyn_conv: !l.local,
                    d_rel: dr,
                    ..InkAttrs::default()
                };
                let (kc, vc) = match &st.slots[v.kv_slot] {
                    StateSlot::Ring(r) => (r.plane(0).reshaped(&[hk, r.rows, dh]), r.plane(1).reshaped(&[hk, r.rows, dh])),
                    StateSlot::AttnKv(s) => (self.view(&s.k, s.dtype, &[hk, s.cap, dh]), self.view(&s.v, s.dtype, &[hk, s.cap, dh])),
                    _ => return Err(Error::invalid("inkling2: KV slot kind")),
                };
                let mut aa = OpAttrs {
                    pos0,
                    scale: (dh as f32).powf(-0.5),
                    n_heads: h,
                    n_kv_heads: hk,
                    head_dim: dh,
                    window: if l.local { ink.window } else { 0 },
                    ..a0.clone()
                };
                aa.ink = InkAttrs { kv_ring: l.local, d_rel: dr, ..InkAttrs::default() };
                // decode rows: the fused InkAttnDecode (75) where the selection rule (or INTARSIA_INK_ATTN_FUSED) asks for it and the
                // backend admits the call, else the pair; a dump needs the pair's q / k / v / rel
                // a batched step runs the pair only where the backend has its row-table kernels (the bits are the same either way)
                let pair_rows = batch.is_none() || {
                    let by_op = self.registry.by_op();
                    [Op::InkKvPrologue, Op::RelSinkAttn].iter().all(|op| by_op.get(op).is_some_and(|ks| ks.iter().any(|k| k.row_table)))
                };
                let rule = match ink_attn_fused_env() {
                    Some(f) => f,
                    // a batched step's rows are 1-row calls each: the 1-row rule over the largest context
                    // CUDA / HIP: fused for every visit of 1..16 rows (HIP's launcher picks its fused or split path itself, both
                    // bitwise the pair: kernels/hip/ink_attn.hip, INTARSIA_INK_DEC_FUSED_KEYS)
                    None => {
                        matches!(self.backend.name(), "cuda" | "hip")
                            || (self.backend.name() == "metal"
                                && match batch {
                                    Some(bt) => ink_attn_fused_rule(1, l.local, bt.max_pos + 1, ink.window, true),
                                    None => ink_attn_fused_rule(t, l.local, pos0 + t, ink.window, false),
                                })
                    }
                };
                // prefill chunks (briefs 30a / 30b; INTARSIA_INK_PREFILL_FUSED=0 turns it off): op 75 where the backend admits it (CUDA), else the pair
                let want_fused = !dumping && if t <= 16 { rule || !pair_rows } else { batch.is_none() && ink_prefill_fused_env() };
                let fused = want_fused.then(|| {
                    let mut fa = aa.clone();
                    fa.ink = InkAttrs { kv_ring: l.local, ..pa.ink };
                    OpCall::new(
                        Op::InkAttnDecode,
                        vec![
                            pq.clone(),
                            pk.clone(),
                            pv.clone(),
                            l.ktaps.clone(),
                            l.vtaps.clone(),
                            l.qscale.clone(),
                            l.rscale.clone(),
                            l.relproj.clone(),
                            kc.clone(),
                            vc.clone(),
                        ],
                        vec![o.clone(), kc.clone(), vc.clone(), kvc.plane(0), kvc.plane(1)],
                        fa,
                    )
                });
                let fused = fused
                    .map(|mut c| -> Result<OpCall> {
                        c.exact_rows = self.verifying();
                        rowtab(&mut c, v.kv_slot)?;
                        Ok(c)
                    })
                    .transpose()?;
                if let Some(call) = fused.filter(|c| self.registry.select(c).is_ok()) {
                    self.exec_call(call, profile)?;
                } else {
                    sx(
                        Op::InkKvPrologue,
                        vec![pq.clone(), pk, pv, l.ktaps.clone(), l.vtaps.clone(), l.qscale.clone(), l.rscale.clone(), l.relproj.clone()],
                        vec![q.clone(), rel.clone(), k.clone(), vv.clone(), kvc.plane(0), kvc.plane(1)],
                        pa,
                        v.kvconv_slot,
                    )?;
                    // a packed pass dumps the whole pass's tensors after the segment loop (one key per tensor)
                    if packed.is_none() {
                        put(format!("{tag}.q"), &q)?;
                        put(format!("{tag}.k"), &k)?;
                        put(format!("{tag}.v"), &vv)?;
                        put(format!("{tag}.rel"), &rel)?;
                        put(format!("{tag}.sink"), &pq)?;
                    }
                    sx(Op::RelSinkAttn, vec![q, k, vv, kc.clone(), vc.clone(), rel, pq], vec![o.clone(), kc, vc], aa, v.kv_slot)?;
                }
            }
            if dumping && packed.is_some() {
                put(format!("{tag}.q"), &TensorRef::new(ws.q.clone(), act, &[t, h, dh]))?;
                put(format!("{tag}.k"), &TensorRef::new(ws.k.clone(), act, &[t, hk, dh]))?;
                put(format!("{tag}.v"), &TensorRef::new(ws.v.clone(), act, &[t, hk, dh]))?;
                put(format!("{tag}.rel"), &TensorRef::new(ws.rel.clone(), act, &[t, h, e]))?;
                put(format!("{tag}.sink"), &pq)?;
            }
            // INTARSIA_INK_DEBUG_DISPATCHES (debug only): this visit's share of k tiny dependent dispatches, a chain that reads
            // the attention output and ping-pongs through the heads of aproj / aout (both fully overwritten below)
            let kdbg = ink_debug_dispatches();
            if kdbg > 0 && t == 1 && batch.is_none() && !dumping && d >= 32 {
                let n = (vi + 1) * kdbg / n_vis - vi * kdbg / n_vis;
                let mut osl = TensorRef::new(o.buf.clone(), act, &[1, 32]);
                osl.offset = o.offset;
                let pp = [plane(&ws.aproj, act, 0, 1, 32), plane(&ws.aout, act, 0, 1, 32)];
                let mut prev = osl.clone();
                for i in 0..n {
                    ex(Op::Add, vec![prev, osl.clone()], vec![pp[i % 2].clone()], OpAttrs::default())?;
                    prev = pp[i % 2].clone();
                }
            }
            let aproj = plane(&ws.aproj, act, 0, t, d);
            {
                // the P12 copy (lossless, INTARSIA_INK_PACK12) on 1..=DENSE_ROWS_MAX rows (a CUDA verify pass: 1..=ROWS_MAX under
                // INTARSIA_INK_VERIFY_P12) where the backend admits it, else wo as loaded (the same bits)
                let mut done = false;
                let wo_max = if self.verifying() && verify_p12(self.backend.name()) {
                    crate::quant::p12::ROWS_MAX
                } else if self.verifying() && self.backend.name() == "metal" {
                    metal_verify_p12_rows()
                } else {
                    crate::quant::p12::DENSE_ROWS_MAX
                };
                if let Some(p) = l.wo_p12.as_ref().filter(|p| t <= if p.format == crate::quant::i8row::I8ROW { crate::quant::i8row::DENSE_ROWS_MAX } else { wo_max }) {
                    let mut c = p.call(o.clone(), aproj.clone());
                    c.exact_rows = self.verifying();
                    if self.registry.select(&c).is_ok() {
                        self.exec_call(c, profile)?;
                        done = true;
                    }
                }
                if !done {
                    let c = l.wo.call(o, aproj.clone());
                    ex(c.op, c.inputs, c.outputs, c.attrs)?;
                }
            }
            put(format!("{tag}.attn_proj"), &aproj)?;

            // ---- attention-side ConvMix: attn_out, the MLP input (a15 / a12) ----
            let hc = match &st.slots[v.hconv_slot] {
                StateSlot::Ring(r) => r,
                _ => return Err(Error::invalid("inkling2: conv slot is not a ring")),
            };
            let aout = plane(&ws.aout, act, 0, t, d);
            let mlpin = planes(&ws.mlpin, act, 0, 1, t, d);
            let res = if l.first { none(act, &[0]) } else { partial.clone() };
            let src = stack(0, v.nb_in + usize::from(l.first));
            let pc = OpAttrs { pos0, ..a0.clone() };
            let mut ins = vec![aproj, l.attn_sconv.clone(), res, none(act, &[0]), src, l.mlp_q.clone()];
            if looped {
                let c = ctrl.unwrap();
                ins.extend([l.mlp_norm.clone(), msgs(mb + 3, 1), c.down.rows(3, 1), c.gain.rows(3, 1), c.forget.rows(3, 1)]);
            } else {
                ins.extend([l.mlp_norm.clone(), none(act, &[0]), none(act, &[0]), none(act, &[0]), none(act, &[0])]);
            }
            sx(Op::ConvMix, ins, vec![aout.clone(), hc.plane(0), none(act, &[0]), mlpin.clone()], pc.clone(), v.hconv_slot)?;
            put(format!("{tag}.attn_out"), &aout)?;
            let mlpin = mlpin.reshaped(&[t, d]);
            put(format!("{tag}.mlp_in"), &mlpin)?;

            // ---- router (a13) and experts (a14) ----
            let rl = TensorRef::new(ws.rl.clone(), DType::F32, &[t, ink.experts]);
            // `Matmul` with an f32 output; a backend without that kernel (Metal) runs the same math as `Logits`
            let mut rc = OpCall::new(Op::Matmul, vec![mlpin.clone(), l.router.clone()], vec![rl.clone()], OpAttrs::default());
            rc.exact_rows = self.verifying();
            if self.registry.select(&rc).is_err() {
                rc.op = Op::Logits;
            }
            let rw = TensorRef::new(ws.rw.clone(), DType::F32, &[t, ink.top_k]);
            let ri = TensorRef::new(ws.ri.clone(), DType::I32, &[t, ink.top_k]);
            let mut ra = OpAttrs { top_k: ink.top_k, scale: ink.route_scale, norm_topk: true, temperature: 1.0, ..OpAttrs::default() };
            ra.dsv.score_func = crate::dsv41::ops::ScoreFunc::Sigmoid;
            // decode rows: the fused InkRoute (76) where the backend admits it (the logits still land in `rl` for the dumps)
            let want_route = t <= 16 && ink_route_fused_env().unwrap_or(self.backend.name() == "metal");
            let mut fc = OpCall::new(Op::InkRoute, vec![mlpin.clone(), l.router.clone(), l.router_bias.clone()], vec![rw.clone(), ri.clone(), rl.clone()], ra.clone());
            fc.exact_rows = self.verifying();
            if want_route && self.registry.select(&fc).is_ok() {
                ex(fc.op, fc.inputs, fc.outputs, fc.attrs)?;
            } else {
                ex(rc.op, rc.inputs, rc.outputs, rc.attrs)?;
                ex(Op::MoeRoute, vec![rl.clone(), l.router_bias.clone()], vec![rw.clone(), ri.clone()], ra)?;
            }
            put(format!("{tag}.router_logits"), &rl)?;
            if dumping {
                let (lg, bias) = (self.ink_download(&rl)?, self.ink_download(&l.router_bias)?);
                let e = ink.experts;
                let sel: Vec<f32> = lg.iter().enumerate().map(|(j, z)| 1.0 / (1.0 + (-z).exp()) + bias[j % e]).collect();
                extra.push((format!("{tag}.router_sel"), (vec![t, e], sel)));
            }
            put(format!("{tag}.expert_ids"), &ri)?;
            put(format!("{tag}.expert_w"), &rw)?;
            let moe = plane(&ws.moe, act, 0, t, d);
            let mut xa = OpAttrs { top_k: ink.top_k, ..OpAttrs::default() };
            xa.ink = InkAttrs { situ: true, gate_cap: ink.gate_cap, up_cap: ink.up_cap, act_quant: im.act_quant, ..InkAttrs::default() };
            // a packed pass: one expert call per range of segments that take the same form solo (`InkPacked::moe`)
            let whole = [(0usize, t)];
            for &(lo, n) in packed.map_or(&whole[..], |pk| &pk.moe[..]) {
                let (mlpin, ri, rw, moe) = (mlpin.rows(lo, n), ri.rows(lo, n), rw.rows(lo, n), moe.rows(lo, n));
                match &l.experts {
                    InkExperts::Nvfp4 { gate_up_w, gate_up_s, down_w, down_s, gscales } => ex(
                        Op::MoeExperts,
                        vec![mlpin, ri, rw, gate_up_w.clone(), gate_up_s.clone(), down_w.clone(), down_s.clone(), gscales.clone()],
                        vec![moe],
                        OpAttrs { ink: InkAttrs { moe_layout: im.moe_layout, ..xa.ink }, ..xa.clone() },
                    )?,
                    InkExperts::Mxfp8 { w13, s13, w2, s2 } => {
                        ex(Op::MoeExpertsMxfp8, vec![mlpin, ri, rw, w13.clone(), s13.clone(), w2.clone(), s2.clone()], vec![moe], xa.clone())?
                    }
                }
            }
            put(format!("{tag}.moe_out"), &moe)?;

            // ---- MLP-side ConvMix: the new partial (a15), then the next visit's attention inputs or the output mix ----
            let next = im.visits.get(vi + 1);
            let last = vi + 1 == n_vis;
            let fuse = tf.is_none() && next.is_some_and(|n| !n.restart);
            let dest = self.ink_loc(v.dest, t);
            let (res, add) = if l.first { (aout.clone(), none(act, &[0])) } else { (partial.clone(), aout.clone()) };
            let mut ins = vec![moe, l.mlp_sconv.clone(), res, add, stack(0, v.nb_out)];
            let mix_out;
            if last && tf.is_none() {
                ins.extend([im.out_q.clone(), im.final_norm.clone(), none(act, &[0]), none(act, &[0]), none(act, &[0]), none(act, &[0])]);
                mix_out = out.reshaped(&[1, t, d]);
            } else if fuse {
                let n = next.unwrap();
                let nl = &im.layers[n.layer];
                let nlooped = n.pass > 0;
                let aq = nl.attn_q.clone().ok_or_else(|| Error::invalid("inkling2: attention queries missing"))?;
                let nq = aq.shape[0];
                if nlooped {
                    let c = nl.ctrl.as_ref().ok_or_else(|| Error::invalid("inkling2: a looped visit of a layer without controllers"))?;
                    // the next visit's messages (this visit's are no longer read)
                    let nb = mbase(n.layer);
                    if !pre {
                        ex(Op::AttnResMix, vec![planes(&ws.bank, act, 0, 1, t, d), plane(&ws.bank, act, 1, t, d), none(act, &[0]), c.msg_q.clone(), none(act, &[0])], vec![msgs(0, 4)], a0.clone())?;
                    }
                    ins.extend([aq, nl.norm3.clone(), msgs(nb, 3), c.down.rows(0, 3), c.gain.rows(0, 3), c.forget.rows(0, 3)]);
                    mix_out = xs(3);
                } else {
                    ins.extend([aq, nl.norm3.rows(0, nq), none(act, &[0]), none(act, &[0]), none(act, &[0]), none(act, &[0])]);
                    mix_out = xs(nq);
                }
            } else {
                ins.extend([TensorRef::new(ws.emb.clone(), DType::F32, &[0, d]), none(act, &[0]), none(act, &[0]), none(act, &[0]), none(act, &[0]), none(act, &[0])]);
                mix_out = none(act, &[0]);
            }
            sx(Op::ConvMix, ins, vec![plane(&ws.aproj, act, 0, t, d), hc.plane(1), dest.clone(), mix_out], pc, v.hconv_slot)?;
            put(format!("{tag}.partial_out"), &dest)?;
            x_ready = fuse;
        }
        if tf.is_some() {
            // a16 on the reference's final blocks and partial
            let fb = get("final.blocks")?;
            let nb = fb.0[0];
            self.ink_upload(&stack(0, nb), &fb.1)?;
            let p = self.ink_loc(Loc::P(0), t);
            self.ink_upload(&p, &get("final.partial")?.1)?;
            ex(Op::AttnResMix, vec![stack(0, nb), p, none(act, &[0]), im.out_q.clone(), im.final_norm.clone()], vec![out.reshaped(&[1, t, d])], a0)?;
        }
        put("final_hidden".into(), out)?;
        // the DSpark draft's last tap: the final-norm output (`target_layer_ids` 48 = one past the last visit)
        if let Some(ti) = ds_taps.iter().position(|&x| x == n_vis) {
            self.ink_copy(&tap_dst(ti), out)?;
        }
        if let Some(dm) = dump {
            dm.extend(extra);
        }
        Ok(())
    }
}
