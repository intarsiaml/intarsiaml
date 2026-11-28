//! Engine API consumed by the server, CLI, accuracy and bench tools, plus the
//! Phase 0 implementation: one worker thread, FIFO queue, a single sequence.
//!
//! `Engine` is object safe: hold it as `Arc<dyn Engine>`.

use crate::error::{Error, Result};
use crate::model::{GumbelHead, HeadMode, Model, Predraft, Staged, StepOut};
use crate::sampler::{Sampler, SamplingParams};
use crate::state::SequenceState;
use crate::telemetry::{Telemetry, TelemetrySnapshot};
use serde::Serialize;
use serde_json::Value;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

// ---------------------------------------------------------------------------
// public data types
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct GenRequest {
    /// Prompt token ids (already tokenized / templated by the caller).
    pub prompt: Vec<u32>,
    pub max_tokens: usize,
    /// EOS (and `stop_ids`) are suppressed until this many tokens exist.
    pub min_tokens: usize,
    /// Keep generating past the model's EOS tokens (forced-length benchmarks).
    pub ignore_eos: bool,
    /// <= 0 means greedy.
    pub temperature: f32,
    pub top_p: f32,
    /// 0 = disabled.
    pub top_k: usize,
    pub seed: Option<u64>,
    /// Extra stop token ids (not emitted).
    pub stop_ids: Vec<u32>,
    /// Stop strings; generation ends before the first match, which is not emitted.
    pub stop: Vec<String>,
    /// Set by the caller to cancel the request: checked while queued, between
    /// prefill chunks and between decode steps.
    pub cancel: Option<Arc<AtomicBool>>,
    /// Accuracy tooling: every sampling step appends its full logits row (before the `min_tokens` mask) here. The
    /// engine then takes the host-logits path for every step instead of the on-device argmax.
    pub trace_logits: Option<Arc<Mutex<Vec<Vec<f32>>>>>,
    /// Structured output (docs/structured-output.md): every sampled token is masked to what this constraint allows.
    /// The constrained steps take the host-logits path; speculative decoding is off for the request. `None` (the
    /// default) leaves the request on the unconstrained path, unchanged.
    pub constraint: Option<Arc<dyn crate::constrain::ConstraintSpec>>,
    /// Prefix store prewarm (`POST /v1/intarsia/prefill`): prefill the prompt into the store and generate nothing. `None`
    /// (the default): a normal request.
    pub prewarm: Option<Prewarm>,
}

/// A prewarm request ([`GenRequest::prewarm`]).
#[derive(Clone, Debug, Default)]
pub struct Prewarm {
    /// Pin the stored prefix under this name (never evicted).
    pub pin: Option<String>,
}

impl Default for GenRequest {
    fn default() -> Self {
        GenRequest {
            prompt: Vec::new(),
            max_tokens: 256,
            min_tokens: 0,
            ignore_eos: false,
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            seed: None,
            stop_ids: Vec::new(),
            stop: Vec::new(),
            cancel: None,
            trace_logits: None,
            constraint: None,
            prewarm: None,
        }
    }
}

/// One step of [`Engine::forward_script`].
#[derive(Clone, Debug)]
pub struct ScriptStep {
    pub ids: Vec<u32>,
    /// Return the logits row of the last token of `ids`.
    pub logits: bool,
    /// Roll the sequence back to this many tokens first (what `generate` does to reuse a prefix).
    pub truncate: Option<usize>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum FinishReason {
    /// EOS, a stop id or a stop string.
    Stop,
    /// `max_tokens` (or the context window) reached.
    Length,
    /// The consumer dropped the receiver.
    Cancelled,
}

impl FinishReason {
    pub fn as_str(self) -> &'static str {
        match self {
            FinishReason::Stop => "stop",
            FinishReason::Length => "length",
            FinishReason::Cancelled => "cancelled",
        }
    }
}

#[derive(Clone, Debug)]
pub enum GenEvent {
    /// One generated token. `text` is the newly released text, which can be
    /// empty (partial UTF-8 sequence or held back as a possible stop-string
    /// prefix). When text is still held at the end, one extra `Token` that
    /// repeats the last id carries the remainder. The EOS token is counted in
    /// `completion_tokens` but not emitted.
    Token { id: u32, text: String },
    Done {
        finish_reason: FinishReason,
        prompt_tokens: usize,
        completion_tokens: usize,
        /// Prompt tokens served from the reused KV prefix.
        cached_tokens: usize,
        /// The stop string that ended the generation (`finish_reason` is `Stop`), if one did.
        stop_sequence: Option<String>,
        /// Time to first token (prompt processing + first sample).
        prefill_ms: f64,
        /// Time spent producing tokens after the first.
        decode_ms: f64,
        /// Prefill chunk size the prompt was processed with. Only the batched engine reports it (it picks 256 or the
        /// model's chunk per request, see `scheduler::SchedulerConfig`); the single-sequence engine sends `None`
        /// (its chunk is the plan's `prefill_chunk`) so CUDA / HIP responses are unchanged.
        prefill_chunk: Option<usize>,
    },
    /// The request failed (bad request, backend error); no `Done` follows.
    Error { message: String },
}

#[derive(Clone, Debug, Default)]
pub struct ChatOpts {
    pub add_generation_prompt: bool,
    /// Qwen3-style `enable_thinking` template variable.
    pub enable_thinking: Option<bool>,
    /// OpenAI-style tools array, passed to the template as `tools`.
    pub tools: Option<Value>,
    /// Further template variables.
    pub extra: serde_json::Map<String, Value>,
}

/// Tokenizer + chat template. Implemented by `intarsia-models`.
pub trait TextCodec: Send + Sync {
    fn encode(&self, text: &str, add_special_tokens: bool) -> Result<Vec<u32>>;
    fn decode(&self, ids: &[u32], skip_special_tokens: bool) -> Result<String>;
    /// `messages` are OpenAI-style JSON objects (`role`, `content`, optional `tool_calls`, ...).
    fn apply_chat_template(&self, messages: &[Value], opts: &ChatOpts) -> Result<String>;
    fn has_chat_template(&self) -> bool;
    /// The chat prompt as token ids, for a model whose prompt is not a template string tokenized afterwards (Inkling-2: framing
    /// tokens, with the text of every block encoded without special tokens). `Ok(None)`: this model's prompt is
    /// [`TextCodec::apply_chat_template`] then [`TextCodec::encode`].
    fn encode_chat(&self, _messages: &[Value], _opts: &ChatOpts) -> Result<Option<Vec<u32>>> {
        Ok(None)
    }
    /// The HF `tokenizer.json` text, from which structured output builds its token table; `None` when the codec has
    /// none (structured output is then unavailable).
    fn tokenizer_json(&self) -> Option<String> {
        None
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct ModelInfo {
    pub id: String,
    pub family: String,
    pub backend: String,
    pub device: String,
    pub arch: String,
    pub n_layers: usize,
    pub hidden: usize,
    pub vocab: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub max_position_embeddings: usize,
    /// Planned context capacity in tokens (from measured free memory).
    pub context_len: usize,
    pub act_dtype: String,
    pub kv_dtype: String,
    pub weights_bytes: u64,
    pub eos_ids: Vec<u32>,
    pub has_chat_template: bool,
    pub reasoning_parser: Option<String>,
    pub tool_parser: Option<String>,
    pub memory_plan: crate::memplan::MemoryPlan,
    /// The model has recurrent state and resumes it only at a cut of the new prompt's own cold prefill schedule
    /// ([`Model::reuse_recurrent_at_cold_cuts_only`]), so a next turn reuses its held prefix down to the last prefill chunk cut.
    pub reuse_cold_cuts_only: bool,
}

pub trait Engine: Send + Sync {
    fn info(&self) -> ModelInfo;

    fn tokenize(&self, text: &str, add_special_tokens: bool) -> Result<Vec<u32>>;
    fn detokenize(&self, ids: &[u32]) -> Result<String>;
    fn apply_chat_template(&self, messages: &[Value], opts: &ChatOpts) -> Result<String>;
    /// [`TextCodec::encode_chat`]: the chat prompt as ids for a model that has its own renderer, else `None`.
    fn chat_ids(&self, _messages: &[Value], _opts: &ChatOpts) -> Result<Option<Vec<u32>>> {
        Ok(None)
    }
    /// The tokenizer's HF `tokenizer.json` text (structured output builds its token table from it); `None` when the
    /// engine has none.
    fn tokenizer_json(&self) -> Option<String> {
        None
    }

    /// Queue a generation. Events arrive on the returned channel, ending with
    /// `Done` or `Error`. Dropping the receiver cancels the request (client disconnect).
    fn submit(&self, req: GenRequest) -> Result<Receiver<GenEvent>>;

    /// Blocking convenience over [`Engine::submit`].
    fn generate(&self, req: GenRequest, sink: &mut dyn FnMut(GenEvent)) -> Result<()> {
        let rx = self.submit(req)?;
        for ev in rx.iter() {
            let end = matches!(ev, GenEvent::Done { .. } | GenEvent::Error { .. });
            sink(ev);
            if end {
                break;
            }
        }
        Ok(())
    }

    /// Full-vocabulary logits for every position of `ids` (accuracy tooling).
    /// Memory is `len * vocab * 4` bytes; prefer [`Engine::forward_logits_each`] for long inputs.
    fn forward_logits(&self, ids: &[u32]) -> Result<Vec<Vec<f32>>> {
        let mut out = Vec::with_capacity(ids.len());
        self.forward_logits_each(ids, &mut |_, row| {
            out.push(row.to_vec());
            Ok(())
        })?;
        Ok(out)
    }

    /// Streaming variant: `(position, logits row)` in order; the row is only valid during the call.
    fn forward_logits_each(&self, ids: &[u32], cb: &mut dyn FnMut(usize, &[f32]) -> Result<()>) -> Result<()>;

    /// Teacher-forced decode (accuracy tooling): prefill `ids[..n - n_decode]`, then feed the
    /// remaining ids one at a time through the single-token decode path (`T = 1`: the decode
    /// attention and GEMV kernels that serving uses) and report the logits row of each. `cb` gets
    /// `(absolute position, logits row)` for the last `n_decode` positions only.
    fn forward_logits_decode(
        &self,
        _ids: &[u32],
        _n_decode: usize,
        _cb: &mut dyn FnMut(usize, &[f32]) -> Result<()>,
    ) -> Result<()> {
        Err(Error::Unsupported("this engine has no teacher-forced decode path".into()))
    }

    /// Scripted forward passes on a fresh sequence (accuracy tooling): each step runs `ids` through the model
    /// as one forward pass (the caller picks the chunk shapes) and yields the logits row of its last token when
    /// `logits` is set (a one-token step then takes the serving decode path). Replays what `generate` does to
    /// the sequence, e.g. prefill chunks, one-token decode steps, prefill chunks at other boundaries.
    fn forward_script(&self, _steps: &[ScriptStep]) -> Result<Vec<Option<Vec<f32>>>> {
        Err(Error::Unsupported("this engine has no scripted forward path".into()))
    }

    /// Dev tooling (`intarsia mtp-dump`): prefill `ids` on a fresh sequence with the MTP head loaded (`--spec mtp`), teacher
    /// forced, and return what the head saw and said at each of the first `ids.len() - 1` positions ([`crate::model::MtpRows`]):
    /// the queued main-model hidden row of position `p` (paired with token `p + 1`), the head's argmax over the full vocabulary
    /// and over its draft vocabulary, optionally its output row. Single rank, single-sequence engine only.
    fn mtp_dump(&self, _ids: &[u32], _head_out: bool) -> Result<crate::model::MtpRows> {
        Err(Error::Unsupported("this engine has no MTP dump path".into()))
    }

    fn telemetry(&self) -> TelemetrySnapshot;

    /// `Some(reason)` once the engine can no longer serve requests (the worker
    /// panicked); `/health` then answers 503 and the supervisor restarts the process.
    fn failed(&self) -> Option<String> {
        None
    }

    /// Scheduler metrics of a batching engine (`None` for the single-sequence engine).
    fn batch_metrics(&self) -> Option<crate::scheduler::BatchMetrics> {
        None
    }

    /// The prefix store's counters and entries (`GET /v1/intarsia/prefix-store`); `Null` when it is off.
    fn prefix_store(&self) -> Value {
        Value::Null
    }

    /// Wait until the prefix store's disk writer has written what is queued (a server calls it when it stops, so the last
    /// entries survive a restart; lane mstore). No-op without a store or a disk tier.
    fn flush_prefix_store(&self) {}

    /// The execution plan (served at `GET /v1/intarsia/plan`); `Null` when the engine has none.
    fn plan(&self) -> Value {
        Value::Null
    }
}

// ---------------------------------------------------------------------------
// incremental detokenisation + stop strings
// ---------------------------------------------------------------------------

/// Turns a growing token list into text deltas without emitting half UTF-8
/// characters (byte-level BPE can split one character across tokens).
pub struct IncrementalDecoder {
    ids: Vec<u32>,
    prefix: usize,
    read: usize,
}

impl Default for IncrementalDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl IncrementalDecoder {
    pub fn new() -> Self {
        IncrementalDecoder { ids: Vec::new(), prefix: 0, read: 0 }
    }

    pub fn push(&mut self, codec: &dyn TextCodec, id: u32) -> Result<String> {
        self.ids.push(id);
        let prefix_text = codec.decode(&self.ids[self.prefix..self.read], true)?;
        let new_text = codec.decode(&self.ids[self.prefix..], true)?;
        if new_text.len() > prefix_text.len() && !new_text.ends_with('\u{FFFD}') {
            if let Some(delta) = new_text.get(prefix_text.len()..) {
                let delta = delta.to_string();
                self.prefix = self.read;
                self.read = self.ids.len();
                return Ok(delta);
            }
        }
        Ok(String::new())
    }

    /// Remaining text (lossy) at the end of the stream.
    pub fn flush(&mut self, codec: &dyn TextCodec) -> Result<String> {
        let prefix_text = codec.decode(&self.ids[self.prefix..self.read], true)?;
        let new_text = codec.decode(&self.ids[self.prefix..], true)?;
        self.prefix = self.ids.len();
        self.read = self.ids.len();
        Ok(new_text.get(prefix_text.len()..).unwrap_or("").to_string())
    }
}

/// Holds back text that could still become a stop string.
pub struct StopMatcher {
    stops: Vec<String>,
    pending: String,
    matched: Option<String>,
}

impl StopMatcher {
    pub fn new(stops: &[String]) -> Self {
        StopMatcher { stops: stops.iter().filter(|s| !s.is_empty()).cloned().collect(), pending: String::new(), matched: None }
    }

    /// The stop string that triggered the last `push` (if it stopped).
    pub fn matched(&self) -> Option<&str> {
        self.matched.as_deref()
    }

    /// Returns (text safe to release, stopped).
    pub fn push(&mut self, text: &str) -> (String, bool) {
        if self.stops.is_empty() {
            return (text.to_string(), false);
        }
        self.pending.push_str(text);
        let hit = self.stops.iter().filter_map(|s| self.pending.find(s.as_str()).map(|i| (i, s))).min_by_key(|h| h.0);
        if let Some((i, s)) = hit {
            self.matched = Some(s.clone());
            let out = self.pending[..i].to_string();
            self.pending.clear();
            return (out, true);
        }
        let mut keep = 0usize;
        for s in &self.stops {
            for k in (1..s.len()).rev() {
                if k <= keep {
                    break;
                }
                if s.is_char_boundary(k) && self.pending.ends_with(&s[..k]) {
                    keep = k;
                    break;
                }
            }
        }
        let rel = self.pending.len() - keep;
        let out: String = self.pending.drain(..rel).collect();
        (out, false)
    }

    pub fn flush(&mut self) -> String {
        std::mem::take(&mut self.pending)
    }
}

mod batch;
mod keyed;
pub use batch::{bool_env_opt, resolve_sampled_verify_fast, sampled_verify_fast_env, batched_mtp_env, batched_mtp_env_opt, BatchedEngine, BatchedOptions, BUSY_PREFILL_CHUNK};

// ---------------------------------------------------------------------------
// LocalEngine
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Default)]
pub struct EngineMeta {
    pub id: String,
    pub eos_ids: Vec<u32>,
    pub reasoning_parser: Option<String>,
    pub tool_parser: Option<String>,
    /// Speculative decoding (`--spec`; default off). On needs `Model::enable_verify` before the plan is configured
    /// (`intarsia_models::load_engine` does both, and only on the Metal backend).
    pub spec: crate::spec::SpecConfig,
    /// Content-addressed prefix store (`crate::prefix_store`); `None` (the default): off. The single-sequence engine, and the
    /// batched one (no packed or macro prefill, no overlap, one rank; `BatchedEngine::new`).
    pub prefix_store: Option<crate::prefix_store::PrefixStoreConfig>,
    /// MTP drafting on prefix-store requests (lane mtp-store): `None` (the default): `INTARSIA_MTP_STORE`, else the backend's
    /// default ([`crate::spec::mtp_store_for`]: on for CUDA); tests set it.
    pub mtp_store: Option<bool>,
    /// Copy drafts beside the MTP head (lane mcopy): `None` (the default): `INTARSIA_SPEC_COPY`, else the Metal / CUDA single-sequence default of an opted-in recipe (lanes copyflipm, copyflipc), else off; tests set it. Single-sequence
    /// engine, `--spec mtp`, greedy requests; the model must have been prepared for `1 + len` verify rows.
    pub spec_copy: Option<crate::spec::CopyCfg>,
}

struct Inner {
    model: Model,
    state: SequenceState,
}

struct Shared {
    inner: Mutex<Inner>,
    telemetry: Arc<Telemetry>,
    codec: Arc<dyn TextCodec>,
    eos: Vec<u32>,
    spec: crate::spec::SpecConfig,
    /// Set when the worker panicked or a remote rank was lost: the engine accepts no more work.
    failed: Arc<Mutex<Option<String>>>,
    /// The prefix store and how requests use it (`EngineMeta::prefix_store`).
    store: Option<StorePolicy>,
    /// A drafting request uses the store, its MTP head's context restarting where the store restored (`EngineMeta::mtp_store`).
    mtp_store: bool,
    /// Copy drafts of `--spec mtp` greedy requests ([`EngineMeta::spec_copy`], resolved).
    copy: Option<crate::spec::CopyCfg>,
}

/// How the single-sequence engine uses its prefix store.
#[derive(Clone)]
pub(crate) struct StorePolicy {
    pub(crate) store: Arc<Mutex<crate::prefix_store::PrefixStore>>,
    /// Token ids that start a message boundary (each position holding one is a chunk end and an entry).
    pub(crate) boundary_ids: Vec<u32>,
    /// Token ids that end a message header: a cut right after the first one following a boundary token.
    pub(crate) header_end_ids: Vec<u32>,
    /// `PrefixStoreConfig::cut_roles`, tokenized (empty: every header is a cut).
    pub(crate) cut_roles: Vec<Vec<u32>>,
    /// Prefill is bitwise the same however the prompt is chunked on this backend (cpu, hip): any prefill-written length
    /// is a valid restore point. Otherwise only points of the prompt's own chunk schedule are.
    pub(crate) chunk_invariant: bool,
    pub(crate) min_tokens: usize,
    pub(crate) grid_tokens: usize,
}

impl StorePolicy {
    fn new(model: &Model, codec: &dyn TextCodec, meta: &EngineMeta, st: &SequenceState) -> Result<Option<StorePolicy>> {
        let Some(cfg) = meta.prefix_store.clone() else { return Ok(None) };
        if model.is_tp() {
            return Err(Error::Unsupported("the prefix store with tensor parallelism".into()));
        }
        let one = |list: &[String]| -> Vec<u32> {
            let mut out = Vec::new();
            for t in list {
                match codec.encode(t, false) {
                    Ok(ids) if ids.len() == 1 => out.push(ids[0]),
                    _ => eprintln!("prefix store: {t:?} is not one token of this tokenizer; ignored"),
                }
            }
            out
        };
        let boundary_ids = one(&cfg.boundary_tokens);
        let header_end_ids = one(&cfg.header_end_tokens);
        let cut_roles: Vec<Vec<u32>> = cfg.cut_roles.iter().filter_map(|r| codec.encode(r, false).ok()).collect();
        // chunk invariance is a property of backend and model (the hybrid's GatedDeltaNet is chunk-sensitive even on
        // cpu): restore only at schedule points unless the operator says otherwise
        let chunk_invariant = cfg.any_cut;
        let desc = crate::prefix_store::describe_build(model, &meta.id, &cfg);
        let (min_tokens, grid_tokens) = (cfg.min_tokens, cfg.grid_tokens);
        let store = crate::prefix_store::PrefixStore::new_with_head(cfg, model.slot_specs(), model.mtp_store_layout(), &desc)?;
        let _ = st;
        Ok(Some(StorePolicy { store: Arc::new(Mutex::new(store)), boundary_ids, header_end_ids, cut_roles, chunk_invariant, min_tokens, grid_tokens }))
    }

    /// `Engine::prefix_store`: the store's counters and entries.
    pub(crate) fn info(&self) -> Value {
        let mut s = self.store.lock().unwrap_or_else(|e| e.into_inner());
        serde_json::json!({
            "stats": s.snapshot(),
            "boundary_ids": self.boundary_ids,
            "chunk_invariant": self.chunk_invariant,
            "entries": s.entries(),
        })
    }

    /// The one startup line (and telemetry) of an engine that opened the store.
    pub(crate) fn announce(&self, telemetry: &Telemetry) {
        let mut g = self.store.lock().unwrap_or_else(|e| e.into_inner());
        telemetry.set_prefix_store(g.snapshot());
        eprintln!(
            "prefix store: on (build {}, {} entries loaded, boundaries {:?}, chunk-invariant backend: {})",
            g.snapshot().build,
            g.snapshot().entries,
            self.boundary_ids,
            self.chunk_invariant
        );
        eprintln!("prefix store: new host buffers: {} (INTARSIA_PREFIX_STORE_PREFAULT)", crate::prefix_store::host_prefault_describe());
    }
}

/// The startup line of an engine with the prefix store and `--spec mtp` (lane mtp-store).
pub(crate) fn announce_mtp_store(on: bool) {
    if on {
        eprintln!("prefix store: --spec mtp drafts on store requests (the MTP head's context restarts where a request resumes; INTARSIA_MTP_STORE=0: drafting requests bypass the store)");
    } else {
        eprintln!("prefix store: a request that drafts (--spec mtp) bypasses the store (INTARSIA_MTP_STORE=1: it uses the store, the MTP head's context restarting where it resumes)");
    }
}

/// A request's view of the prefix store ([`Seq`]): its prompt's boundaries and schedule points.
pub(crate) struct SeqStore {
    pol: StorePolicy,
    /// Positions `i` (`0 < i < plen`) where the prompt holds a boundary token: the state for `prompt[..i]` is stored.
    boundaries: Vec<usize>,
    /// The cuts right after a message header (`<|im_start|>role\n`), and the prompt's end when a header ends it: where
    /// entries are stored. The cut before the header is a chunk end only (an entry there would hold nearly the same
    /// tokens for another 63 MiB of recurrent state).
    headers: Vec<usize>,
    /// Message starts in the prompt (a pinned prewarm of one message ends where the next request cuts: message 2).
    messages: usize,
    /// The prompt's cold chunk schedule (every chunk end; `plen - 1` for a recurrent state): the lengths a restore may
    /// return to when prefill is chunk-sensitive.
    points: std::collections::BTreeSet<usize>,
    /// Length of the last entry this request stored (grid spacing).
    last_insert: usize,
    /// The prefill chunk of the schedule (the model's): the batched engine runs this request's chunks at it too.
    chunk: usize,
}

impl SeqStore {
    fn new(pol: StorePolicy, prompt: &[u32], recurrent: bool, chunk: usize) -> SeqStore {
        let plen = prompt.len();
        // cuts: after the end of every message header (`<|im_start|>role\n`), and before the start of the second
        // message (where a pinned system prompt ends). Not before every message start: on a MoE every chunk reads all
        // experts once, so a 3-token chunk per message costs a decode step each (measured on CUDA, results doc).
        let mut boundaries = Vec::new();
        let mut headers = Vec::new();
        let mut in_header = false;
        let mut starts = 0usize;
        let mut hdr_start = 0usize;
        for (i, t) in prompt.iter().enumerate() {
            if pol.boundary_ids.contains(t) {
                starts += 1;
                hdr_start = i;
                if starts == 2 && i > 0 {
                    boundaries.push(i);
                }
                in_header = true;
            } else if in_header && pol.header_end_ids.contains(t) {
                let role = &prompt[hdr_start + 1..i];
                let wanted = pol.cut_roles.is_empty() || starts == 2 || pol.cut_roles.iter().any(|r| r[..] == *role);
                if wanted && i + 1 < plen {
                    boundaries.push(i + 1);
                }
                if wanted {
                    // a header ending the prompt is no cut (the last pass ends there anyway) but still an entry point
                    headers.push(i + 1);
                }
                in_header = false;
            }
        }
        let mut points = std::collections::BTreeSet::new();
        let mut pos = 0;
        while pos < plen {
            let rem = plen - pos;
            let n = Self::chunk_end(&boundaries, pos, rem.min(chunk), chunk) - pos;
            if n < rem {
                pos += n;
                points.insert(pos);
            } else {
                // no `plen - 1` point: with the store on the last chunk runs whole (a regenerate restores the entry
                // after the last header instead), which saves a pass per request; on a MoE a pass reads every expert
                let _ = recurrent;
                break;
            }
        }
        SeqStore { pol, boundaries, headers, messages: starts, points, last_insert: 0, chunk }
    }

    /// Rows of the next macro step of a request on the store's schedule (`INTARSIA_PREFIX_STORE_MACRO`): the chunks of its own schedule
    /// from `pos` that are plain full chunks (`self.chunk` rows, no message cut inside), none of them the prompt's last (that one
    /// runs whole with the head), at most `max_rows` rows in all, and ending at the first chunk end that is a message cut or an entry
    /// point (where the store captures, so no capture is skipped there). `None` below two chunks. The model runs the rows as ONE pass of
    /// those same chunks (bitwise), so every state byte is the schedule's.
    pub(crate) fn macro_len(&self, pos: usize, plen: usize, max_rows: usize) -> Option<usize> {
        let (chunk, mut p, mut k) = (self.chunk, pos, 0usize);
        while k < max_rows / chunk.max(1) {
            let e = Self::chunk_end(&self.boundaries, p, (plen - p).min(chunk), chunk);
            if e - p != chunk || e >= plen {
                break;
            }
            p = e;
            k += 1;
            if self.boundaries.binary_search(&p).is_ok() || self.headers.binary_search(&p).is_ok() {
                break;
            }
        }
        (k >= 2).then_some(p - pos)
    }

    /// A length `st` can return to bitwise, at most `cap` (already capped at the prefill-clean watermark): on a
    /// chunk-sensitive backend a point of this prompt's schedule only.
    fn local_reuse(&self, st: &SequenceState, cap: usize) -> usize {
        let ok = |l: usize| l == 0 || self.pol.chunk_invariant || self.points.contains(&l);
        if !st.has_recurrent() {
            return if self.pol.chunk_invariant { cap } else { self.points.range(..=cap).next_back().copied().unwrap_or(0) };
        }
        let mut best = 0;
        for l in st.snapshots.iter().map(|s| s.len).chain(std::iter::once(st.len)) {
            if l <= cap && l > best && ok(l) && st.restorable_len(l) == l {
                best = l;
            }
        }
        best
    }

    /// Restore the longest stored prefix of `prompt` (at most `max_len` tokens) when it beats the `local` length the
    /// state already holds: `Some((length, time))`, or `None` (nothing restored, the caller truncates to `local`).
    fn restore(
        &self,
        model: &Model,
        st: &mut SequenceState,
        prompt: &[u32],
        local: usize,
        max_len: usize,
        tel: &Telemetry,
    ) -> Result<Option<(usize, Duration)>> {
        let mut store = self.pol.store.lock().unwrap_or_else(|e| e.into_inner());
        let hit = store.lookup_filtered(prompt, max_len, |l| self.pol.chunk_invariant || self.points.contains(&l) || l == prompt.len());
        let out = match hit {
            Some(h) if h.len > local => {
                let r = store.restore(&*model.backend, st, h);
                tel.set_prefix_store(store.snapshot());
                let r = r?;
                Some((r.len, r.elapsed))
            }
            Some(_) => {
                store.note_local_win();
                None
            }
            None => None,
        };
        tel.set_prefix_store(store.snapshot());
        Ok(out)
    }

    /// End of the next prefill chunk from `pos` (the engine's rule, cut at the next boundary): a function of the prompt
    /// tokens and `pos` only, so a restored run and a cold run cut the same chunks after any schedule point.
    fn chunk_end(boundaries: &[usize], pos: usize, n: usize, chunk: usize) -> usize {
        let i = boundaries.partition_point(|&b| b <= pos);
        match boundaries.get(i) {
            Some(&b) if b < pos + n => pos + (b - pos).min(chunk),
            _ => pos + n,
        }
    }
}


impl Shared {
    fn failure(&self) -> Option<String> {
        self.failed.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    fn env(&self) -> SeqEnv {
        SeqEnv {
            codec: self.codec.clone(),
            telemetry: self.telemetry.clone(),
            eos: self.eos.clone(),
            spec: self.spec,
        }
    }
}

/// What a [`Seq`] needs from its engine besides the model: shared by the single-sequence engine and the batched one.
#[derive(Clone)]
pub(crate) struct SeqEnv {
    pub(crate) codec: Arc<dyn TextCodec>,
    pub(crate) telemetry: Arc<Telemetry>,
    pub(crate) eos: Vec<u32>,
    pub(crate) spec: crate::spec::SpecConfig,
}

/// The device sampler's key for `req` (`on`: `INTARSIA_GUMBEL_SAMPLING=1`, lane ink-hostgap): only a plain-temperature request,
/// temperature > 0 with no top-k, no top-p, no constraint and no logit trace (logprobs / top_logprobs set `trace_logits`), since
/// those need the logits row on the host. The seed is the request's own, else a fresh one ([`crate::gumbel::request_seed`]).
pub(crate) fn gumbel_head_for(req: &GenRequest, on: bool) -> Option<GumbelHead> {
    (on && req.temperature > 0.0
        && req.top_k == 0
        && req.top_p >= 1.0
        && req.trace_logits.is_none()
        && req.constraint.is_none())
    .then(|| GumbelHead::new(crate::gumbel::request_seed(req.seed), req.temperature))
}

/// Debug aid: `INTARSIA_DEBUG_STALL_S=n` makes the worker sleep n seconds at the start of every
/// job (a wedged-GPU stand-in for testing the watchdog and supervisor);
/// `INTARSIA_DEBUG_PANIC=1` makes it panic instead.
fn debug_hooks() {
    if let Some(s) = std::env::var("INTARSIA_DEBUG_STALL_S").ok().and_then(|v| v.parse::<f64>().ok()) {
        std::thread::sleep(Duration::from_secs_f64(s.max(0.0)));
    }
    if std::env::var("INTARSIA_DEBUG_PANIC").map(|v| v == "1").unwrap_or(false) {
        panic!("INTARSIA_DEBUG_PANIC set");
    }
}

fn panic_message(p: &(dyn std::any::Any + Send)) -> String {
    p.downcast_ref::<&str>()
        .map(|s| s.to_string())
        .or_else(|| p.downcast_ref::<String>().cloned())
        .unwrap_or_else(|| "unknown panic".into())
}

struct Job {
    req: GenRequest,
    tx: Sender<GenEvent>,
}

/// The [`ModelInfo`] an engine over `model` reports; `context_len` is the token capacity of one sequence.
pub(crate) fn build_info(
    model: &Model,
    dinfo: &crate::backend::DeviceInfo,
    meta: &EngineMeta,
    codec: &dyn TextCodec,
    context_len: usize,
) -> ModelInfo {
    ModelInfo {
        id: meta.id.clone(),
        family: model.recipe.model.family.clone(),
        backend: dinfo.backend.clone(),
        device: if model.tp_world() > 1 {
            format!("{} x{} (tp={}, {} comm)", dinfo.name, model.tp_world(), model.tp_world(), model.comm_name().unwrap_or_default())
        } else {
            dinfo.name.clone()
        },
        arch: dinfo.arch.clone(),
        n_layers: model.dims.n_layers,
        hidden: model.dims.hidden,
        vocab: model.dims.vocab,
        n_heads: model.dims.n_heads,
        n_kv_heads: model.dims.n_kv_heads,
        head_dim: model.dims.head_dim,
        max_position_embeddings: model.dims.max_positions,
        context_len,
        act_dtype: model.act.name().into(),
        kv_dtype: model.kv.name().into(),
        weights_bytes: model.weights_bytes,
        eos_ids: meta.eos_ids.clone(),
        has_chat_template: codec.has_chat_template(),
        reasoning_parser: meta.reasoning_parser.clone(),
        tool_parser: meta.tool_parser.clone(),
        memory_plan: model.plan.clone(),
        reuse_cold_cuts_only: model.reuse_recurrent_at_cold_cuts_only(),
    }
}

/// Single-sequence engine: a worker thread draining a FIFO queue.
pub struct LocalEngine {
    shared: Arc<Shared>,
    tx: Mutex<Option<Sender<Job>>>,
    info: ModelInfo,
    plan: Value,
    worker: Mutex<Option<std::thread::JoinHandle<()>>>,
}

impl LocalEngine {
    /// Tests: how often the model captured and replayed the speculative step (`Model::spec_step`).
    #[doc(hidden)]
    pub fn spec_graph_counts(&self) -> (u64, u64) {
        let g = self.shared.inner.lock().unwrap().model.graph_stats();
        (g.spec_captures, g.spec_replays)
    }

    pub fn new(
        model: Model,
        codec: Arc<dyn TextCodec>,
        meta: EngineMeta,
        telemetry: Arc<Telemetry>,
    ) -> Result<LocalEngine> {
        let state = model.new_state()?;
        if meta.spec.enabled() {
            if model.verify_rows() < meta.spec.verify_rows() {
                return Err(Error::invalid(format!(
                    "speculative decoding with k = {} needs verify passes of {} rows; the model was prepared for {} \
                     (Model::enable_verify before configure_plan)",
                    meta.spec.k,
                    meta.spec.verify_rows(),
                    model.verify_rows()
                )));
            }
            let auto = meta.spec.mode == crate::spec::SpecMode::Auto;
            let mtp = meta.spec.mode == crate::spec::SpecMode::Mtp || auto;
            if mtp && (!model.has_mtp() || state.mtp.is_none()) {
                return Err(Error::invalid("--spec mtp needs the model loaded with its MTP head (LoadOptions::mtp)"));
            }
            if (meta.spec.mode == crate::spec::SpecMode::Dflash || auto) && (!model.has_dflash() || state.dflash.is_none()) {
                return Err(Error::invalid("--spec dflash needs the model loaded with its draft (LoadOptions::dflash)"));
            }
            // the MTP and DFlash paths keep per-row recurrent states in their verify passes (`SpecRows`); n-gram drafting does not
            if state.has_recurrent() && !mtp && meta.spec.mode != crate::spec::SpecMode::Dflash {
                return Err(Error::Unsupported("speculative decoding on a model with recurrent state".into()));
            }
        }
        let dinfo = model.backend.info();
        let info = build_info(&model, &dinfo, &meta, &*codec, state.cap);
        let plan = crate::plan::plan_json(&model, &meta.id);
        telemetry.set_model(&meta.id, dinfo, model.weights_bytes);
        let backend = model.backend.clone();
        telemetry.set_device_probe(Box::new(move || backend.info()));
        telemetry.set_kv(0, state.total_bytes() as u64, 0, state.cap as u64);

        let store = StorePolicy::new(&model, &*codec, &meta, &state)?;
        if let Some(s) = &store {
            s.announce(&telemetry);
        }
        let mtp_store = meta.mtp_store.unwrap_or_else(|| crate::spec::mtp_store_for(model.backend.name()));
        let copy = meta.spec_copy.or_else(crate::spec::copy_from_env).filter(|_| meta.spec.mode == crate::spec::SpecMode::Mtp);
        if let Some(c) = copy {
            if model.verify_rows() < 1 + c.len {
                return Err(Error::invalid(format!(
                    "copy drafts of {} tokens need verify passes of {} rows; the model was prepared for {}",
                    c.len,
                    1 + c.len,
                    model.verify_rows()
                )));
            }
            let by = if meta.spec_copy.is_none() && crate::spec::copy_is_default() { "default for this recipe on Metal / CUDA at one sequence; INTARSIA_SPEC_COPY=0 turns it off" } else { "INTARSIA_SPEC_COPY" };
            eprintln!("spec: copy drafts on: a chain of up to {} tokens{} when the last {} tokens occurred earlier ({by})", c.len, if c.adapt { " (adaptive: short until a long copy run)" } else { "" }, c.n);
        }
        if store.is_some() && meta.spec.mode == crate::spec::SpecMode::Mtp && model.has_mtp() {
            announce_mtp_store(mtp_store);
        }
        let failed = Arc::new(Mutex::new(None));
        if let Some(peer) = model.remote_peer() {
            // the engine thread may sit in a kernel that never returns once the other rank is gone: the peer's reader thread
            // marks the engine failed (health 503, then the server exits for a restart) without waiting for it
            let f = Arc::clone(&failed);
            peer.on_lost(move |why| {
                eprintln!("tensor parallel: {why}; marking the engine failed");
                f.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert(format!("tensor-parallel group failed: {why}"));
            });
        }
        let shared = Arc::new(Shared {
            inner: Mutex::new(Inner { model, state }),
            telemetry,
            codec,
            eos: meta.eos_ids,
            spec: meta.spec,
            failed,
            store,
            mtp_store,
            copy,
        });
        let (tx, rx) = channel::<Job>();
        let sh = shared.clone();
        let worker = std::thread::Builder::new()
            .name("intarsia-engine".into())
            .spawn(move || {
                for job in rx.iter() {
                    if let Some(why) = sh.failure() {
                        // queued, then the engine died: still an accepted request, counted as an error
                        sh.telemetry.request_dropped_queued("error");
                        let _ = job.tx.send(GenEvent::Error { message: format!("engine failed: {why}") });
                        continue;
                    }
                    let (tx, plen) = (job.tx.clone(), job.req.prompt.len());
                    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| run_job(&sh, job)));
                    if let Err(p) = r {
                        // A panic can leave the device or the KV state inconsistent: fail the
                        // engine for good (the supervisor restarts the process).
                        let why = format!("worker panicked: {}", panic_message(&*p));
                        *sh.failed.lock().unwrap_or_else(|e| e.into_inner()) = Some(why.clone());
                        sh.telemetry.request_finished("error", plen, 0, 0, Duration::ZERO, Duration::ZERO, Duration::ZERO);
                        let _ = tx.send(GenEvent::Error { message: why });
                        continue;
                    }
                    // after the reply: the client has its `Done` (or `Error`), so this copy overlaps whatever it does
                    // next. The engine thread takes the next job only when it is done, so a request already queued
                    // waits for it (its time to first token absorbs the cost); what moves is the cost, out of the decode
                    // window, not the work. Outside `run_job`'s unwind guard: a panic here must not report the finished
                    // request a second time, only fail the engine.
                    if let Err(p) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| settle_after_done(&sh))) {
                        let why = format!("worker panicked in the prefix-store settle: {}", panic_message(&*p));
                        eprintln!("engine failed: {why}");
                        *sh.failed.lock().unwrap_or_else(|e| e.into_inner()) = Some(why);
                    }
                }
            })
            .map_err(|e| Error::Other(format!("spawn engine worker: {e}")))?;
        Ok(LocalEngine { shared, tx: Mutex::new(Some(tx)), info, plan, worker: Mutex::new(Some(worker)) })
    }
}

impl Drop for LocalEngine {
    fn drop(&mut self) {
        // closing the channel ends the worker loop
        self.tx.lock().unwrap().take();
        if let Some(h) = self.worker.lock().unwrap().take() {
            let _ = h.join();
        }
    }
}

impl Engine for LocalEngine {
    fn info(&self) -> ModelInfo {
        self.info.clone()
    }

    fn tokenize(&self, text: &str, add_special_tokens: bool) -> Result<Vec<u32>> {
        self.shared.codec.encode(text, add_special_tokens)
    }

    fn detokenize(&self, ids: &[u32]) -> Result<String> {
        self.shared.codec.decode(ids, false)
    }

    fn apply_chat_template(&self, messages: &[Value], opts: &ChatOpts) -> Result<String> {
        self.shared.codec.apply_chat_template(messages, opts)
    }
    fn chat_ids(&self, messages: &[Value], opts: &ChatOpts) -> Result<Option<Vec<u32>>> {
        self.shared.codec.encode_chat(messages, opts)
    }
    fn tokenizer_json(&self) -> Option<String> {
        self.shared.codec.tokenizer_json()
    }

    fn submit(&self, req: GenRequest) -> Result<Receiver<GenEvent>> {
        if let Some(why) = self.shared.failure() {
            return Err(Error::Other(format!("engine failed: {why}")));
        }
        // the server answers a BadRequest from here with 400; checked before the request queues or touches the cache
        check_prompt_ids(&req.prompt, self.info.vocab)?;
        let (etx, erx) = channel();
        self.shared.telemetry.request_enqueued();
        let guard = self.tx.lock().unwrap();
        let sent = match guard.as_ref() {
            Some(tx) => tx.send(Job { req, tx: etx }).map_err(|_| Error::Other("engine worker has stopped".into())),
            None => Err(Error::Other("engine is shut down".into())),
        };
        if let Err(e) = sent {
            self.shared.telemetry.request_rejected();
            return Err(e);
        }
        Ok(erx)
    }

    fn failed(&self) -> Option<String> {
        self.shared.failure()
    }

    fn forward_logits_each(&self, ids: &[u32], cb: &mut dyn FnMut(usize, &[f32]) -> Result<()>) -> Result<()> {
        if let Some(why) = self.shared.failure() {
            return Err(Error::Other(format!("engine failed: {why}")));
        }
        let mut g = self.shared.inner.lock().unwrap();
        let Inner { model, state } = &mut *g;
        state.reset(&*model.backend)?;
        model.forward(state, ids, HeadMode::AllLogits, Some(cb))?;
        self.shared.telemetry.set_kv(
            state.used_bytes() as u64,
            state.total_bytes() as u64,
            state.len as u64,
            state.cap as u64,
        );
        Ok(())
    }

    fn forward_logits_decode(
        &self,
        ids: &[u32],
        n_decode: usize,
        cb: &mut dyn FnMut(usize, &[f32]) -> Result<()>,
    ) -> Result<()> {
        if n_decode == 0 || n_decode >= ids.len() {
            return Err(Error::invalid(format!("n_decode {n_decode} must be in 1..{}", ids.len())));
        }
        let mut g = self.shared.inner.lock().unwrap();
        let Inner { model, state } = &mut *g;
        state.reset(&*model.backend)?;
        let split = ids.len() - n_decode;
        model.forward_prefill(state, &ids[..split], HeadMode::None, None)?;
        for (j, id) in ids[split..].iter().enumerate() {
            match model.forward(state, std::slice::from_ref(id), HeadMode::LastLogits, None)? {
                StepOut::Logits(row) => cb(split + j, &row)?,
                _ => return Err(Error::Other("backend returned no logits".into())),
            }
        }
        Ok(())
    }

    fn forward_script(&self, steps: &[ScriptStep]) -> Result<Vec<Option<Vec<f32>>>> {
        if let Some(why) = self.shared.failure() {
            return Err(Error::Other(format!("engine failed: {why}")));
        }
        let mut g = self.shared.inner.lock().unwrap();
        let Inner { model, state } = &mut *g;
        state.reset(&*model.backend)?;
        let mut out = Vec::with_capacity(steps.len());
        for s in steps {
            if let Some(n) = s.truncate {
                state.truncate(n, &*model.backend)?;
            }
            let mode = if s.logits { HeadMode::LastLogits } else { HeadMode::None };
            out.push(match model.forward(state, &s.ids, mode, None)? {
                StepOut::Logits(row) => Some(row),
                _ if s.logits => return Err(Error::Other("backend returned no logits".into())),
                _ => None,
            });
        }
        Ok(out)
    }

    fn mtp_dump(&self, ids: &[u32], head_out: bool) -> Result<crate::model::MtpRows> {
        if let Some(why) = self.shared.failure() {
            return Err(Error::Other(format!("engine failed: {why}")));
        }
        check_prompt_ids(ids, self.info.vocab)?;
        if ids.len() < 2 {
            return Err(Error::invalid("an MTP dump needs at least 2 tokens (the head pairs each position with the next token)"));
        }
        let mut g = self.shared.inner.lock().unwrap();
        let Inner { model, state } = &mut *g;
        if !model.has_mtp() || state.mtp.is_none() {
            return Err(Error::invalid("the MTP dump needs the model loaded with its MTP head (--spec mtp)"));
        }
        if ids.len() > state.cap {
            return Err(Error::invalid(format!("{} tokens exceed the context of {} (raise --max-seq)", ids.len(), state.cap)));
        }
        state.reset(&*model.backend)?;
        if let Some(m) = state.mtp.as_mut() {
            m.active = true;
        }
        model.mtp_dump_begin(head_out)?;
        let fwd = model.forward_prefill(state, ids, HeadMode::None, None);
        let rows = model.mtp_dump_take();
        fwd?;
        let rows = rows?;
        // the last position's row stays queued (its next token is not known), so a prompt of n tokens yields n - 1 rows
        if rows.rows != ids.len() - 1 || rows.top1.len() != rows.rows {
            return Err(Error::backend(format!("MTP dump recorded {} rows for {} tokens", rows.rows, ids.len())));
        }
        state.reset(&*model.backend)?;
        Ok(rows)
    }

    fn plan(&self) -> Value {
        self.plan.clone()
    }

    fn prefix_store(&self) -> Value {
        self.shared.store.as_ref().map_or(Value::Null, StorePolicy::info)
    }

    fn flush_prefix_store(&self) {
        if let Some(s) = &self.shared.store {
            s.store.lock().unwrap_or_else(|e| e.into_inner()).flush();
        }
    }

    fn telemetry(&self) -> TelemetrySnapshot {
        self.shared.telemetry.snapshot()
    }
}

pub(crate) struct Outcome {
    reason: FinishReason,
    stop_sequence: Option<String>,
    prompt_tokens: usize,
    completion_tokens: usize,
    cached_tokens: usize,
    prefill: Duration,
    decode: Duration,
}

/// Report a finished request: telemetry, then the `Done` event. Shared by the single-sequence worker and the batched
/// engine so the two cannot drift. `chunk` is the prefill chunk size the request's prompt was processed with, when the
/// engine reports it (batched engine only).
pub(crate) fn report_done(telemetry: &Telemetry, tx: &Sender<GenEvent>, o: Outcome, chunk: Option<usize>) {
    telemetry.request_finished(
        o.reason.as_str(),
        o.prompt_tokens,
        o.completion_tokens,
        o.cached_tokens,
        o.prefill,
        o.decode,
        o.prefill,
    );
    let _ = tx.send(GenEvent::Done {
        finish_reason: o.reason,
        prompt_tokens: o.prompt_tokens,
        completion_tokens: o.completion_tokens,
        cached_tokens: o.cached_tokens,
        stop_sequence: o.stop_sequence,
        prefill_ms: o.prefill.as_secs_f64() * 1e3,
        decode_ms: o.decode.as_secs_f64() * 1e3,
        prefill_chunk: chunk,
    });
}

/// Report a failed request (one that had started): telemetry, then the `Error` event. `generated` is the number of
/// tokens the request had generated before it failed (already streamed to the client), so the generated-token counter
/// covers failed requests too.
pub(crate) fn report_error(
    telemetry: &Telemetry,
    tx: &Sender<GenEvent>,
    plen: usize,
    generated: usize,
    elapsed: Duration,
    e: &Error,
) {
    telemetry.request_finished("error", plen, generated, 0, elapsed, Duration::ZERO, elapsed);
    let _ = tx.send(GenEvent::Error { message: e.to_string() });
}

fn run_job(sh: &Shared, job: Job) {
    sh.telemetry.request_started();
    let t_total = Instant::now();
    debug_hooks();
    let Job { req, tx } = job;
    let plen = req.prompt.len();
    let mut g = sh.inner.lock().unwrap();
    let mut generated = 0;
    let res = generate_one(sh, &mut g, req, tx.clone(), &mut generated);
    let kv = (g.state.used_bytes() as u64, g.state.total_bytes() as u64, g.state.len as u64, g.state.cap as u64);
    let group_aborted = g.model.tp_group_aborted();
    let sticky = res.as_ref().err().is_some_and(|e| g.model.backend.is_sticky_fault(e));
    drop(g);
    sh.telemetry.set_kv(kv.0, kv.1, kv.2, kv.3);
    match res {
        // the chunk size is reported only by the batched engine (its scheduler picks it per request)
        Ok(o) => report_done(&sh.telemetry, &tx, o, None),
        Err(e) => {
            // before the error event, so a client that sees it also sees the engine failed
            if let Some(why) = fatal(&e, sticky, group_aborted) {
                eprintln!("engine failed: {why}");
                sh.failed.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert(why);
            }
            report_error(&sh.telemetry, &tx, plen, generated, t_total.elapsed(), &e)
        }
    }
}

/// Move the entries the finished request captured on the device to their tier ([`crate::prefix_store::PrefixStore::settle`]),
/// once its `Done` or `Error` went out. A no-op with the store off or nothing deferred, and on a failed engine (its
/// device may refuse the copies; they are dropped with the process).
fn settle_after_done(sh: &Shared) {
    let Some(pol) = &sh.store else { return };
    if sh.failed.lock().unwrap_or_else(|e| e.into_inner()).is_some() {
        return;
    }
    let g = sh.inner.lock().unwrap_or_else(|e| e.into_inner());
    let mut store = pol.store.lock().unwrap_or_else(|e| e.into_inner());
    if store.deferring() {
        store.settle(&*g.model.backend, "after done");
        sh.telemetry.set_prefix_store(store.snapshot());
    }
}

/// Why a failed request leaves the engine unable to serve any more, when it does. A sticky device fault (`sticky`, the
/// backend's own call: `Backend::is_sticky_fault`; a wedged CUDA or HIP context stays so, docs/observability.md) would
/// fail every later request the same way while `/health` said ok; the engine fails instead and the supervisor restarts the
/// process, as the batched scheduler does for `BatchModel::is_fatal`. A launcher refusing a call, or a Metal command
/// buffer that failed once, is not one. A tensor-parallel group whose communicator the failed pass aborted (`group_aborted`)
/// fails the engine whatever the error that ended it: the abort is never undone. A `BadRequest` and the like are the
/// request's own and leave a healthy engine alone.
fn fatal(e: &Error, sticky: bool, group_aborted: bool) -> Option<String> {
    if sticky {
        Some(format!("device error: {e}"))
    } else if group_aborted {
        Some(format!("tensor-parallel group aborted: {e}"))
    } else {
        None
    }
}

fn common_prefix(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

/// What one speculative verify pass yields.
struct SpecStep {
    /// Tokens to emit, in order (`d_1..d_j` and the token greedy decode picks after them, or only `d_1..d_j` when
    /// `plain_next`).
    emit: Vec<u32>,
    /// Drafts accepted.
    accepted: usize,
    /// Drafts exact acceptance would have accepted (`accepted` unless mb-MTP kept some): what the adaptive depth sees, so
    /// mb-MTP does not change the depth choices (llamAmpere's MBFIX).
    accepted_exact: usize,
    /// The token after `emit` must come from a plain (masked) step.
    plain_next: bool,
}

/// Most sequences `--max-batch` may ask for on a backend that does not state its own cap (`Backend::batch_row_cap`
/// default; the cpu backend's): the batching scheduler (docs/research/continuous-batching-design.md, M1) decodes up to that many
/// together on backends with row-exact multi-row kernels (Metal, CUDA); `--max-batch 1` keeps the single-sequence
/// `LocalEngine`. The Metal, CUDA and HIP backends state 16.
pub const SERVE_MAX_BATCH: usize = 8;

/// The most reusable prefix rows a drafting request with an out-of-date DFlash-family draft gives up to re-prefill from 0 and draft
/// ([`Seq::new`]); above it the request keeps the prefix and runs without drafting. 128 covers a chat template's preamble, so a new
/// conversation drafts again, and re-prefills at most ~0.1 s on Metal (lane ink-spec-land, Brief L2a).
pub const DFLASH_RESYNC_REUSE_MAX: usize = 128;

/// One verify pass over `[last, drafts...]` at `st.len` (token `generated + 1` is row 0's), greedy acceptance, KV
/// rollback of the rejected rows. Inside the `min_tokens` window the sequential path masks the stop ids before its
/// (host) argmax; a row there whose device argmax is not a stop id has the same argmax under the mask (both take the
/// lowest index of the maximum), one whose argmax is a stop id ends the pass before that row and leaves its token to
/// a plain step.
fn spec_verify(
    model: &Model,
    st: &mut SequenceState,
    last: u32,
    drafts: &[u32],
    generated: usize,
    min_tokens: usize,
    stop_ids: &[u32],
) -> Result<SpecStep> {
    let len0 = st.len;
    let mut ids = Vec::with_capacity(1 + drafts.len());
    ids.push(last);
    ids.extend_from_slice(drafts);
    // lane ink-metal-verify: `INTARSIA_SPEC_TRACE=1` times the verify pass (host wall, encode to the ids' download)
    let t = crate::spec::trace_enabled().then(std::time::Instant::now);
    let out = model.forward_verify(st, &ids)?;
    if let Some(t) = t {
        eprintln!("spec: verify rows {} pos {len0} {:.3} ms", ids.len(), t.elapsed().as_secs_f64() * 1e3);
    }
    spec_accept(model, st, len0, drafts, out, generated, min_tokens, stop_ids)
}

/// The acceptance and rollback half of [`spec_verify`]: `out` is the greedy token of each row of the verify pass over
/// `[last, drafts...]` that started at `len0` tokens and has been committed to `st`.
#[allow(clippy::too_many_arguments)]
fn spec_accept(
    model: &Model,
    st: &mut SequenceState,
    len0: usize,
    drafts: &[u32],
    out: Vec<u32>,
    generated: usize,
    min_tokens: usize,
    stop_ids: &[u32],
) -> Result<SpecStep> {
    let j = crate::spec::accept(drafts, &out);
    let masked_stop =
        (0..=j).find(|&i| generated + 1 + i <= min_tokens && !stop_ids.is_empty() && stop_ids.contains(&out[i]));
    // A masked stop on row 0 keeps nothing of the pass (`keep == len0`). A recurrent or MTP state cannot roll back to
    // before the pass (`SequenceState::spec_rollback` keeps at least one row), so `Seq::plan_step` never drafts with
    // `--spec mtp` inside a min_tokens window that masks stop ids. Relaxing that guard needs a pre-pass state copy.
    debug_assert!(
        masked_stop != Some(0) || !(st.has_recurrent() || st.mtp.is_some()),
        "masked stop on verify row 0 of a recurrent/MTP state: plan_step's min_tokens guard was bypassed"
    );
    let step = match masked_stop {
        // rows 0..i emitted d_1..d_i; row i (fed d_i) is recomputed by the plain step, so its KV row goes too
        Some(i) => SpecStep { emit: out[..i].to_vec(), accepted: i, accepted_exact: i, plain_next: true },
        None => SpecStep { emit: out[..=j].to_vec(), accepted: j, accepted_exact: j, plain_next: false },
    };
    let keep = len0 + if step.plain_next { step.accepted } else { step.accepted + 1 };
    spec_cut(model, st, keep)?;
    Ok(step)
}

/// `INTARSIA_MTP_VERIFY_CHECK=1`: before every `--spec mtp` verify pass, run its rows as single decode steps too and print
/// the max |logit difference| and whether the argmax agrees, per row ([`Model::verify_check`]). Diagnostic, slow.
fn mtp_verify_check() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("INTARSIA_MTP_VERIFY_CHECK").is_ok_and(|v| !v.is_empty() && v != "0"))
}

/// Cut the state back to `keep` tokens after (or inside) the last verify pass: a recurrent or MTP state through the
/// verify pass's per-row record ([`SequenceState::spec_rollback`]), an attention-only one by truncation.
fn spec_cut(model: &Model, st: &mut SequenceState, keep: usize) -> Result<()> {
    if st.has_recurrent() || st.mtp.is_some() {
        st.spec_rollback(keep, &*model.backend)
    } else {
        st.truncate(keep, &*model.backend)
    }
}

/// Result of one [`Seq::prefill_step`].
pub(crate) enum PrefillStep {
    /// A prompt chunk went through the model; call again.
    Chunk,
    /// The prompt is in and the first token is sampled (`Seq::tok`): start the decode loop.
    Started,
    /// The request ended without generating (cancelled during prefill, or no room for a token).
    Finished(Outcome),
}

/// What [`Seq::prepare_with`] leaves for the caller to run.
pub(crate) enum Prep {
    /// `self.tok` is the next token already (a verified run): no forward pass.
    Ready,
    /// One plain decode step of this token, head in this mode ([`Seq::accept_plain`]).
    Plain(u32, HeadMode),
    /// Lane bm: a verify pass over these ids `[tok, drafts...]`, run batched with other sequences' ([`Seq::accept_verify`]).
    Verify(Vec<u32>),
    /// Lane mdraft ([`Seq::prepare_hold`] only): the sequence drafts `k` tokens after `self.tok` and has not drafted yet; the caller
    /// drafts (alone, or batched with other sequences, [`Model::mtp_draft_batch`]) and hands the drafts to [`Seq::finish_draft`].
    Draft(usize),
}

/// What the interval the measured-cost gate times ran ([`Seq::cost_mark`]): an MTP speculative pass, a plain step, or a copy chain
/// pass (not sampled).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CostKind {
    Spec,
    Plain,
    Copy,
}

/// What [`Seq::plan_step`] wants next for a decoding sequence.
pub(crate) enum Next {
    /// A token already known (a verified speculative run): no forward pass.
    Emit(u32),
    /// A verify pass over `[tok, drafts...]` ([`Seq::verify`]).
    Verify(Vec<u32>),
    /// One plain decode step of `[tok]` ([`Seq::head_mode`], [`Seq::token_from`]).
    Plain,
    /// Draft up to this many tokens with the MTP head after `tok`, then verify them ([`Seq::prepare`]).
    Draft(usize),
}

/// One request's generation state machine: sampling, `min_tokens` masking, stop ids / strings, streaming, `max_tokens`,
/// cancellation and speculative drafting, independent of how the forward passes are scheduled.
/// `generate_one` drives one `Seq` to completion; a batching scheduler can interleave several, each against its own
/// [`SequenceState`].
///
/// Lifecycle: [`Seq::new`] (validates, reuses the cached KV prefix) -> [`Seq::prefill_step`] until `Started` ->
/// loop { [`Seq::on_token`] (true = done) ; [`Seq::advance`] } -> [`Seq::finish`].
pub(crate) struct Seq {
    req: GenRequest,
    tx: Sender<GenEvent>,
    codec: Arc<dyn TextCodec>,
    telemetry: Arc<Telemetry>,
    plen: usize,
    cached: usize,
    max_new: usize,
    greedy: bool,
    sampler: Sampler,
    /// `req.stop_ids` plus the model's EOS ids (unless `ignore_eos`).
    stop_ids: Vec<u32>,
    t0: Instant,
    /// Prompt tokens in the KV cache.
    pos: usize,
    prefill: Duration,
    t_dec: Instant,
    /// The token just sampled, not yet through [`Seq::on_token`].
    tok: u32,
    /// The last token that was emitted (carries the final held-back text).
    last_id: u32,
    generated: usize,
    reason: Option<FinishReason>,
    string_stop: bool,
    dec: IncrementalDecoder,
    stops: StopMatcher,
    // Speculative decoding (greedy only: sampled requests, logit tracing and recurrent state take plain steps). A
    // verify pass yields several tokens; they wait in `pending` and go through the same per-token checks as sequential
    // tokens, so EOS / stop ids, stop strings, min_tokens and max_tokens act on them exactly the same way.
    spec_on: bool,
    /// Drafts from a model-based drafter (`--spec mtp` or `--spec dflash`) instead of prompt lookup.
    spec_mtp: bool,
    /// The model-based drafter is the DFlash block draft (`--spec dflash`), not the MTP head.
    spec_dflash: bool,
    spec_k: usize,
    /// Copy drafts ([`crate::spec::CopyCfg`]; single-sequence engine, greedy `--spec mtp` requests): set by [`Seq::new`] only.
    copy: Option<crate::spec::CopyCfg>,
    /// The verify pass running is a copy chain, not the MTP head's drafts: the adaptive depth and the back-off gate do not see it.
    copy_pass: bool,
    /// Back-off for missed copy chains (lane mcopy2), per request.
    copy_backoff: crate::spec::CopyBackoff,
    /// Adaptive chain length (lane mcopylen, `CopyCfg::adapt`), per request; `copy_cap` is the cap the chain running was proposed with.
    copy_run: crate::spec::CopyRun,
    copy_cap: usize,
    /// A copy chain left its accepted rows queued for the head: catch the head up before the next MTP draft (lane mcopy2).
    copy_behind: bool,
    /// Lane mcdiag: `INTARSIA_SPEC_COPY_PROBE` not yet spent (one bogus chain per request at this many generated tokens).
    copy_probe: Option<(usize, crate::spec::ProbeKind)>,
    /// Lane mcdiag: the next captured-graph-eligible MTP step runs eagerly (probe kind `e`).
    probe_eager: bool,
    /// Lane postchain: before the next MTP step, one head pass of this many rows (probe kind `k<m>`, `Model::mtp_probe_head_rows`); 0: none.
    probe_head_rows: usize,
    /// Adaptive draft depth in `[INTARSIA_SPEC_K_MIN, spec_k]` (MTP drafts only); `None`: every pass drafts `spec_k`.
    depth: Option<crate::spec::Depth>,
    /// Speculation for this sampled request ([`crate::spec::SampledSpec`]; `Off` for greedy requests, which keep the greedy
    /// acceptance). Set by [`Seq::new`] (single-sequence engine only), never by the batching scheduler.
    spec_sampled: crate::spec::SampledSpec,
    /// The device sampler's key for this request (`INTARSIA_GUMBEL_SAMPLING=1`, lane ink-hostgap): `Some` for a plain-temperature
    /// request (temperature > 0, no top-k, no top-p, no constraint, no logit trace) on a model that runs it ([`Seq::gate_gumbel`]);
    /// [`Seq::head_mode`] then draws its tokens on the device wherever nothing else needs the logits row on the host.
    gumbel: Option<GumbelHead>,
    /// Lane mtp-sampled: this sampled request drafts in the batching engine with seed-exact acceptance (`engine/keyed.rs`).
    /// Set by [`Seq::enable_keyed`]; lane ink-sampled: also by [`Seq::new`] for a sampled request with a DFlash-family draft
    /// (`INTARSIA_SPEC_SAMPLED_DFLASH`, single-sequence engine).
    spec_keyed: bool,
    /// Lane ink-sampled: this keyed request draws its verify rows with the device sampler ([`Model::forward_verify_gumbel`]), so its
    /// plain steps keep [`HeadMode::LastGumbel`] while it speculates (every token is the device sampler's draw at its position, as
    /// with drafting off). Set by [`Seq::new`] only.
    keyed_gumbel: bool,
    /// Lane samp64: the draft length a keyed request is allowed by its context ([`crate::spec::ctx_k_cap`]); empty: no schedule. Set from
    /// `BatchedOptions::sampled_ctx_k` where the batching engine enables keyed drafting.
    pub(crate) keyed_ctx_k: Vec<(usize, usize)>,
    /// Lane ink-sampled-adapt: the draft length policy of a keyed request with a DFlash-family draft ([`crate::spec::AdaptRun`]; `None`:
    /// fixed k, `INTARSIA_SPEC_SAMPLED_ADAPT=0`, and every other request). Set by [`Seq::new`] only.
    adapt: Option<crate::spec::AdaptRun>,
    /// `--spec auto` (lane asp): picks the drafter of every pass; `None` for every other mode.
    auto: Option<crate::spec::AutoPolicy>,
    /// The drafter of the pass [`Seq::plan_step`] planned last (`--spec auto`; the fixed one otherwise).
    drafter: crate::spec::Drafter,
    /// The batching scheduler withholds drafting (batch too large); set per step by [`Seq::set_spec_allowed`].
    spec_paused: bool,
    /// Other sequences decode in the same scheduler step; set per step by [`Seq::set_spec_allowed`] (solo: false).
    spec_busy: bool,
    pending: std::collections::VecDeque<u32>,
    /// The next token must come from a plain step (a verify row inside the min_tokens mask chose a stop id).
    plain_next: bool,
    /// Prompt + tokens so far: the drafter's lookup context.
    ctx: Vec<u32>,
    /// Stops drafting where it does not pay (open-ended text), see `spec::GateParams`.
    gate: crate::spec::SpecGate,
    /// Start of the last step the measured-cost gate times (`spec::CostParams`): when it began, whether it was a
    /// speculative pass, and the tokens generated before it.
    cost_mark: Option<(Instant, CostKind, usize)>,
    /// The request's constraint state (`GenRequest::constraint`), or why it could not start (reported by `admit`).
    cons: Option<std::result::Result<crate::constrain::ConstraintRun, String>>,
    /// The prefix store's view of this request (single-sequence engine with the store on); `None`: the store is off and
    /// prefill runs exactly as without it.
    ps: Option<SeqStore>,
    /// Time spent restoring a stored prefix (part of the time to first token).
    restore_time: Duration,
    /// The single-sequence loop drives this sequence (`run_seq`): the workspace is its own between steps, so the MTP step
    /// may run pipelined (`Model::spec_pipe_step`, lane mmtp) and leave the next draft running behind it.
    pipe_solo: bool,
    /// The next pass's draft, already submitted (`Model::spec_pipe_predraft`).
    predraft: Option<Predraft>,
    /// The next pass's ids, already in `ws.ids` (`Model::spec_pipe_step`).
    staged: Option<Staged>,
    /// Lane bm: the drafts of a verify pass handed to the batching engine ([`Prep::Verify`]), and the length it starts at.
    deferred: Option<(usize, Vec<u32>)>,
    /// Lane mdraft: [`Seq::prepare_hold`] is running, so the MTP draft step of a deferred-verify sequence stops before drafting.
    hold_draft: bool,
    /// Lane mdraft: the `(token, k)` of the draft [`Seq::prepare_hold`] stopped before ([`Seq::held_draft`]).
    held: Option<(u32, usize)>,
}

/// The outcome of a request of `plen` prompt tokens that ended before it held any state.
fn queued_outcome(plen: usize, reason: FinishReason) -> Outcome {
    Outcome {
        reason,
        stop_sequence: None,
        prompt_tokens: plen,
        completion_tokens: 0,
        cached_tokens: 0,
        prefill: Duration::ZERO,
        decode: Duration::ZERO,
    }
}

/// Reject a prompt id the model has no embedding row for. A forward over one fails (on a tensor-parallel group it aborts
/// the communicator for good), so it is refused before anything runs: `LocalEngine::submit` checks it, which is the one
/// place every single-sequence request passes; the batched engine does the same in `SeqAdapter::admit`.
fn check_prompt_ids(prompt: &[u32], vocab: usize) -> Result<()> {
    match prompt.iter().find(|&&t| t as usize >= vocab) {
        Some(bad) => Err(Error::BadRequest(format!("token id {bad} >= vocab {vocab}"))),
        None => Ok(()),
    }
}

/// Reject prompts a sequence of capacity `cap` cannot take.
fn check_prompt(plen: usize, cap: usize) -> Result<()> {
    if plen == 0 {
        return Err(Error::BadRequest("empty prompt".into()));
    }
    if plen >= cap {
        return Err(Error::BadRequest(format!(
            "prompt of {plen} tokens does not fit the context window of {cap} tokens"
        )));
    }
    Ok(())
}

impl Seq {
    /// Validate the request and reuse the KV prefix `st` holds (truncating it to what is reused).
    fn new(sh: &Shared, model: &Model, st: &mut SequenceState, req: GenRequest, tx: Sender<GenEvent>) -> Result<Seq> {
        let t_start = Instant::now();
        let plen = req.prompt.len();
        check_prompt(plen, st.cap)?;
        let recurrent = st.has_recurrent();
        // a prewarm computes the whole prompt (no token to sample), a request keeps >= 1 token to compute
        let max_reuse = if req.prewarm.is_some() { plen } else { plen - 1 };
        let mut seq = Seq::build(&sh.env(), req, tx, model.verify_rows(), recurrent);
        seq.gate_gumbel(model.gumbel_ok());
        // sampled speculation (opt-in, `INTARSIA_SPEC_SAMPLED`): `--spec mtp` on one rank, the same exclusions as greedy
        // speculation (logit tracing, constraints)
        let sampled = model.spec_sampled();
        if !seq.greedy
            && sampled != crate::spec::SampledSpec::Off
            && sh.env().spec.mode == crate::spec::SpecMode::Mtp
            && seq.req.trace_logits.is_none()
            && seq.cons.is_none()
            && model.verify_rows() >= 2
            && st.peers.is_empty()
            && st.remote.is_none()
        {
            seq.spec_on = true;
            seq.spec_sampled = sampled;
            seq.ctx = seq.req.prompt.clone();
        }
        // lane ink-sampled (opt-in, `INTARSIA_SPEC_SAMPLED_DFLASH`): a sampled request drafts with the DFlash-family draft (`--spec
        // dflash`, Inkling-2's DSpark) on one rank, the same exclusions, by the seed-exact rule of `engine/keyed.rs` (Match's acceptance
        // with every row drawn as the plain step at its position draws it). A device-sampled request draws its verify rows with the
        // device sampler too, and keeps it for its plain steps.
        if !seq.greedy
            && sh.env().spec.mode == crate::spec::SpecMode::Dflash
            && model.spec_sampled_dflash()
            && seq.req.trace_logits.is_none()
            && seq.cons.is_none()
            && model.verify_rows() >= 2
            && st.peers.is_empty()
            && st.remote.is_none()
            && st.dflash.is_some()
        {
            seq.spec_on = true;
            seq.spec_keyed = true;
            seq.keyed_gumbel = seq.gumbel.is_some() && model.verify_gumbel_ok();
            seq.ctx = seq.req.prompt.clone();
            // lane ink-sampled-adapt: the request picks its draft length from its own acceptance, plain steps included (k = 0)
            let mode = model.spec_sampled_adapt();
            static SAID: std::sync::Once = std::sync::Once::new();
            SAID.call_once(|| eprintln!("sampled DFlash-family drafting: draft length per request {}", mode.describe()));
            seq.adapt = crate::spec::AdaptRun::new(mode, seq.spec_k);
        }
        // lane ink-hip-specflip (a): with two DFlash-family drafts loaded (Inkling-2 on HIP: DFlash2 beside the DSpark draft), a
        // greedy request drafts with the second at its own k, a sampled one with the first; the state swaps in the draft state the
        // request wants, which starts over (the resync rule below applies, as after a request that did not draft)
        if seq.spec_on && sh.env().spec.mode == crate::spec::SpecMode::Dflash && model.has_dflash_alt() {
            model.select_dflash(st, seq.greedy)?;
            if seq.greedy {
                seq.spec_k = model.dflash_alt_k().min(model.verify_rows().saturating_sub(1));
            }
        }
        if seq.spec_mtp {
            // the single-sequence loop times its own steps; the batched scheduler shares one step among sequences
            seq.gate.set_cost(model.spec_cost_params());
        }
        // lane mcopy: copy drafts for a greedy `--spec mtp` request, this engine only (the batched scheduler never sets it)
        seq.copy = sh.copy.filter(|_| seq.spec_on && seq.greedy && st.peers.is_empty() && st.remote.is_none());
        seq.copy_probe = seq.copy.and(crate::spec::copy_probe_from_env());
        if seq.spec_on && sh.env().spec.mode == crate::spec::SpecMode::Auto {
            seq.auto = Some(crate::spec::AutoPolicy::new(model.spec_auto_params()));
        }
        // `--spec mtp`: only a drafting request runs the head. After a request that did not, the head's cache no
        // longer covers the sequence, so a drafting request then starts from an empty sequence (no prefix reuse).
        let drafting = seq.spec_on && seq.spec_mtp;
        // the prefix store restores the main model's state and, for an entry a drafting request stored, the MTP head's cache and
        // queue (lane mhkv), never a DFlash drafter's cache. With an MTP head and an entry without the head's part (lane
        // mtp-store) the head's context restarts where this request resumes (below), so the request drafts and uses the store. With
        // `INTARSIA_MTP_STORE=0`, and with a DFlash draft, a drafting request bypasses the store (the store stays off for it,
        // prefill runs exactly as without it)
        let ps = sh
            .store
            .as_ref()
            .filter(|_| !(drafting && ((st.mtp.is_some() && !sh.mtp_store) || st.dflash.is_some())))
            .map(|pol| SeqStore::new(pol.clone(), &seq.req.prompt, recurrent, model.prefill_chunk().max(1)));

        // KV prefix reuse (contiguous cache of the previous request; always keep >= 1 token to compute)
        let mut p = common_prefix(&st.tokens, &seq.req.prompt).min(plen - 1);
        if let Some(ps) = &ps {
            // bitwise reuse only: what prefill wrote, at a point of this prompt's own chunk schedule
            p = ps.local_reuse(st, p.min(st.clean));
        } else {
            // Recurrent state (GatedDeltaNet / Mamba) cannot be shortened: reuse only what the state can return
            // to exactly: the whole held sequence, a snapshot taken during an earlier prefill, or nothing; on a
            // chunk-sensitive backend only a snapshot at a cut of this prompt's own cold recurrent schedule. Attention
            // only: on a chunk-sensitive backend (CUDA) only a prefix the cold schedule of this prompt also cuts at.
            p = model.reuse_len(st, plen, p);
        }
        // (a store request keeps its reuse: the head's context restarts there instead)
        if st.mtp.as_ref().is_some_and(|m| drafting && !m.synced && ps.is_none()) {
            p = 0;
        }
        // A DFlash-family draft (DFlash, DFlash2, DSpine, DSpark) that no longer covers the sequence (a request that did not draft
        // ran on it, e.g. a sampled turn) has no context for the reused rows. Drafting would re-prefill the whole prompt; with more
        // than `DFLASH_RESYNC_REUSE_MAX` rows to reuse this request keeps the prefix and runs without drafting instead (greedy
        // speculation is token-for-token the plain decode, so only the schedule changes), and the draft stays out until a request
        // starts from (nearly) nothing, e.g. a new conversation (lane ink-spec-land, Brief L2a: at 4k a re-prefill costs ~2.1 s
        // where DSpark saves ~0.85 s over a 256-token reply).
        let mut drafting = drafting;
        if st.dflash.as_ref().is_some_and(|d| drafting && !d.synced) {
            if p > DFLASH_RESYNC_REUSE_MAX {
                drafting = false;
                seq.spec_on = false;
                seq.spec_keyed = false;
                seq.keyed_gumbel = false;
                seq.adapt = None;
                seq.auto = None;
            } else {
                p = 0;
            }
        }
        let mut restored = Duration::ZERO;
        if let Some(ps) = &ps {
            // inserts during this prefill copy device-to-device and leave the host copy for later
            let mut store = ps.pol.store.lock().unwrap_or_else(|e| e.into_inner());
            // a backstop: the previous request's captures were settled after its `Done` (`settle_after_done`), so this
            // is a no-op unless that was skipped (a failed engine, a panic)
            store.settle(&*model.backend, "prefill start");
            store.set_defer(true);
        }
        if let Some(ps) = &ps {
            match ps.restore(model, st, &seq.req.prompt, p, max_reuse, &sh.telemetry) {
                Ok(Some((len, took))) => {
                    p = len;
                    restored = took;
                }
                Ok(None) => st.truncate(p, &*model.backend)?,
                Err(e) => {
                    // a rejected entry (corrupt file, layout mismatch): run cold
                    eprintln!("prefix store: restore failed ({e}); prefilling from scratch");
                    st.truncate(0, &*model.backend)?;
                    p = 0;
                }
            }
        } else {
            st.truncate(p, &*model.backend)?;
        }
        if ps.is_some() && drafting && st.mtp.as_ref().is_some_and(|m| !m.synced) {
            // lane mtp-store: the store wrote the state without the head's part (or a request that did not draft left it): no
            // pass of the head covers these rows. Its context starts over at the resume point; drafts only propose, so this moves the
            // acceptance rate of the first passes, never a token (TensorFold's `cuda_mtp_absorb.zig` restart after a gap)
            st.mtp_restart(&*model.backend)?;
        }
        if let Some(m) = st.mtp.as_mut() {
            m.active = drafting;
        }
        // tensor-parallel peers run the MTP head in lockstep with rank 0 (lane dfh): the same switch on every rank
        for p in st.peers.iter_mut() {
            if let Some(m) = p.st.mtp.as_mut() {
                m.active = drafting;
            }
        }
        if let Some(d) = st.dflash.as_mut() {
            d.active = drafting;
            d.lazy = drafting && seq.auto.is_some();
        }
        // a split DFlash2 draft (lane dh): the same switch on every rank
        for p in st.peers.iter_mut() {
            if let Some(d) = p.st.dflash.as_mut() {
                d.active = drafting;
                d.lazy = drafting && seq.auto.is_some();
            }
        }
        if seq.req.prewarm.is_some() {
            // a prewarm is admitted for its prefill only
            seq.req.max_tokens = 1;
        }
        seq.admit(p, st.cap)?;
        seq.ps = ps;
        if let Some(ps) = &mut seq.ps {
            ps.last_insert = p;
        }
        seq.restore_time = restored;
        if seq.ps.is_some() {
            // the time to first token includes the lookup and the restore
            seq.t0 = t_start;
        }
        Ok(seq)
    }

    /// Construct the per-request machinery (sampler, stop ids, stop matcher, speculation switches) without touching
    /// any KV state. `verify_rows` and `recurrent` describe the model and state the sequence will run on. Pair with
    /// [`Seq::admit`] once the slot and its reusable prefix are known.
    pub(crate) fn build(env: &SeqEnv, req: GenRequest, tx: Sender<GenEvent>, verify_rows: usize, recurrent: bool) -> Seq {
        let plen = req.prompt.len();
        let params = SamplingParams { temperature: req.temperature, top_k: req.top_k, top_p: req.top_p };
        let greedy = req.temperature <= 0.0;
        // every caller gates it on the model right after (`Seq::gate_gumbel(model.gumbel_ok())`), which reads the switch and the
        // recipe ([`Model::gumbel_wanted`])
        let gumbel = gumbel_head_for(&req, true);
        let sampler = Sampler::new(params, req.seed);
        let mut stop_ids: Vec<u32> = req.stop_ids.clone();
        if !req.ignore_eos {
            stop_ids.extend_from_slice(&env.eos);
        }
        // Like vLLM, stop strings are not checked until `min_tokens` tokens exist.
        let stops = StopMatcher::new(if req.min_tokens > 0 { &[] } else { &req.stop });
        let cons = req
            .constraint
            .as_ref()
            .map(|c| c.start().map(crate::constrain::ConstraintRun::new).map_err(|e| e.to_string()));
        // constrained requests take plain steps only (drafts would bypass the mask)
        let spec_auto = env.spec.mode == crate::spec::SpecMode::Auto;
        let spec_dflash = env.spec.mode == crate::spec::SpecMode::Dflash;
        let spec_mtp = env.spec.mode == crate::spec::SpecMode::Mtp || spec_dflash || spec_auto;
        let spec_on = env.spec.enabled()
            && greedy
            && req.trace_logits.is_none()
            && cons.is_none()
            && (!recurrent || spec_mtp)
            && verify_rows >= 2;
        let spec_k = env.spec.k.min(verify_rows.saturating_sub(1));
        let ctx: Vec<u32> = if spec_on { req.prompt.clone() } else { Vec::new() };
        let now = Instant::now();
        Seq {
            plen,
            cached: 0,
            max_new: 0,
            greedy,
            sampler,
            stop_ids,
            t0: now,
            pos: 0,
            prefill: Duration::ZERO,
            t_dec: now,
            tok: 0,
            last_id: 0,
            generated: 0,
            reason: None,
            string_stop: false,
            dec: IncrementalDecoder::new(),
            stops,
            spec_on,
            spec_mtp,
            spec_dflash,
            spec_k,
            copy: None,
            copy_pass: false,
            copy_backoff: Default::default(),
            copy_run: Default::default(),
            copy_cap: 0,
            copy_behind: false,
            copy_probe: None,
            probe_eager: false,
            probe_head_rows: 0,
            depth: if spec_mtp && !spec_dflash { crate::spec::k_min_for(&env.spec).and_then(|m| crate::spec::Depth::new(m, spec_k)) } else { None },
            spec_sampled: crate::spec::SampledSpec::Off,
            gumbel,
            spec_keyed: false,
            keyed_gumbel: false,
            keyed_ctx_k: Vec::new(),
            adapt: None,
            auto: None,
            drafter: if spec_dflash { crate::spec::Drafter::Dflash } else { crate::spec::Drafter::Mtp },
            spec_paused: false,
            spec_busy: false,
            pending: std::collections::VecDeque::new(),
            plain_next: false,
            ctx,
            gate: crate::spec::SpecGate::new(crate::spec::GateParams::from_env()),
            cost_mark: None,
            cons,
            codec: env.codec.clone(),
            telemetry: env.telemetry.clone(),
            req,
            tx,
            ps: None,
            restore_time: Duration::ZERO,
            pipe_solo: false,
            predraft: None,
            staged: None,
            deferred: None,
            hold_draft: false,
            held: None,
        }
    }

    /// Take a slot of capacity `cap` whose KV holds `cached` reusable prompt tokens (`< prompt.len()`): validate the
    /// prompt against `cap`, set what `max_tokens` leaves room for. `Ok(false)`: nothing to generate (`max_tokens = 0`
    /// or no room), the finish reason is set to `Length` and no prefill is needed. Errors reject the request.
    pub(crate) fn admit(&mut self, cached: usize, cap: usize) -> Result<bool> {
        check_prompt(self.plen, cap)?;
        self.check_constraint()?;
        debug_assert!(cached < self.plen || (self.req.prewarm.is_some() && cached == self.plen));
        self.max_new = self.req.max_tokens.min(cap - self.plen);
        self.cached = cached;
        self.pos = cached;
        let now = Instant::now();
        self.t0 = now;
        self.t_dec = now;
        if self.max_new == 0 {
            self.reason = Some(FinishReason::Length);
            return Ok(false);
        }
        // the first token's mask is computed while the prompt is prefilled
        self.prefetch_mask();
        Ok(true)
    }

    /// The structured-output constraint did not compile: the request is rejected (a 400).
    pub(crate) fn check_constraint(&self) -> Result<()> {
        match &self.cons {
            Some(Err(e)) => Err(Error::BadRequest(format!("structured output: {e}"))),
            _ => Ok(()),
        }
    }

    /// End the sequence as cancelled (the scheduler's cancellation check). [`Seq::finish`] then reports it.
    pub(crate) fn cancel(&mut self) {
        self.reason = Some(FinishReason::Cancelled);
    }

    /// Whether speculation may draft on the next step (the batching scheduler turns it off at larger batch sizes), and
    /// whether other sequences decode in that step (`busy`: the drafter gate then also stops a request whose drafts
    /// rarely pay, see [`crate::spec::SpecGate::allow`]).
    pub(crate) fn set_spec_allowed(&mut self, allowed: bool, busy: bool) {
        self.spec_paused = !allowed;
        self.spec_busy = busy;
    }

    /// The outcome of a request that ended before it held any state (cancelled while queued).
    pub(crate) fn queued_outcome(&self, reason: FinishReason) -> Outcome {
        queued_outcome(self.plen, reason)
    }

    /// Whether the next token to take is the first (it comes out of the final prefill chunk).
    pub(crate) fn awaiting_first(&self) -> bool {
        self.generated == 0
    }

    /// The final prefill chunk's output: generated token 1. Starts the decode clock.
    pub(crate) fn accept_first(&mut self, out: StepOut) -> Result<()> {
        self.tok = self.token_from(out, 1)?;
        self.prefill = self.t0.elapsed();
        self.t_dec = Instant::now();
        Ok(())
    }

    /// The next token is masked by an active constraint.
    fn constrained(&self) -> bool {
        matches!(&self.cons, Some(Ok(c)) if c.active())
    }

    /// Start the next step's constraint mask on a helper thread, overlapping the forward pass about to run.
    fn prefetch_mask(&mut self) {
        if let Some(Ok(c)) = &mut self.cons {
            c.prefetch();
        }
    }

    fn cancelled(&self) -> bool {
        self.req.cancel.as_ref().is_some_and(|c| c.load(Ordering::Relaxed))
    }

    fn cancel_outcome(&self) -> Outcome {
        Outcome {
            reason: FinishReason::Cancelled,
            stop_sequence: None,
            prompt_tokens: self.plen,
            completion_tokens: 0,
            cached_tokens: self.cached,
            prefill: self.t0.elapsed(),
            decode: Duration::ZERO,
        }
    }

    /// How the head of a step that samples the `k`-th generated token (1-based) must run: the logits only travel to
    /// the host when something uses them (sampling, the `min_tokens` mask on stop ids, logit tracing); otherwise the
    /// argmax stays on device. With `ignore_eos` (no stop ids) a forced-length greedy run keeps the on-device argmax,
    /// so forced-length speed benchmarks measure the real decode path.
    ///
    /// A plain-temperature request with the device sampler ([`Seq::gumbel`]) draws on the device ([`HeadMode::LastGumbel`])
    /// under the same conditions, and not while it speculates (sampled or keyed speculation reads the rows on the host), except a
    /// keyed request whose verify rows the device sampler draws too ([`Seq::keyed_gumbel`], lane ink-sampled).
    /// The engine applies no min_p, penalty or logit_bias today (the server drops them on both paths); any future feature
    /// that changes the logits before sampling (min_p, penalties, logit_bias, ...) must exclude `LastGumbel` here.
    pub(crate) fn head_mode(&self, k: usize) -> HeadMode {
        let masks_stop_ids = k <= self.req.min_tokens && !self.stop_ids.is_empty();
        if masks_stop_ids || self.req.trace_logits.is_some() || self.constrained() {
            HeadMode::LastLogits
        } else if self.greedy {
            HeadMode::LastArgmax
        } else if let (Some(h), false) = (self.gumbel, self.spec_on && !self.keyed_gumbel) {
            HeadMode::LastGumbel(h)
        } else {
            HeadMode::LastLogits
        }
    }

    /// Keep the device sampler for this request only when the model runs it ([`Model::gumbel_ok`]).
    pub(crate) fn gate_gumbel(&mut self, model_ok: bool) {
        if !model_ok {
            self.gumbel = None;
        }
    }

    /// Device-side sampling (R3b, batched decode only): the candidate count when the step that samples the `k`-th token may ask
    /// the device for the top-`n` logits instead of the whole row, i.e. [`Seq::head_mode`] would return the logits for plain
    /// sampling alone with `1 <= top_k <= 64` (no stop-id mask, trace or constraint reads the row). Exact: see
    /// `Sampler::sample_topk`.
    pub(crate) fn topk_for(&self, k: usize) -> Option<usize> {
        let tk = self.sampler.params.top_k;
        let plain = !self.greedy
            && self.head_mode(k) == HeadMode::LastLogits
            && self.req.trace_logits.is_none()
            && !self.constrained()
            && !(k <= self.req.min_tokens && !self.stop_ids.is_empty());
        (plain && (1..=Model::TOPK_MAX).contains(&tk)).then_some(tk)
    }

    /// The `k`-th generated token from the output of a step run with [`Seq::head_mode`]`(k)`.
    pub(crate) fn token_from(&mut self, out: StepOut, k: usize) -> Result<u32> {
        let logits = self.head_mode(k) == HeadMode::LastLogits;
        match out {
            StepOut::Token(t) if !logits => Ok(t),
            StepOut::Logits(mut l) if logits => {
                if let Some(t) = &self.req.trace_logits {
                    t.lock().unwrap().push(l.clone());
                }
                if k <= self.req.min_tokens {
                    for &s in &self.stop_ids {
                        if let Some(x) = l.get_mut(s as usize) {
                            *x = f32::NEG_INFINITY;
                        }
                    }
                }
                if let Some(Ok(c)) = &mut self.cons {
                    if c.active() {
                        let m = c.mask()?;
                        let t = crate::constrain::prof::t0();
                        let ok = m.apply(&mut l);
                        crate::constrain::prof::add(&crate::constrain::prof::APPLY, t);
                        if !ok {
                            return Err(Error::Other("structured output: the constraint allows no token here".into()));
                        }
                        let t = crate::constrain::prof::t0();
                        let tok = self.sampler.sample(&l) as u32;
                        crate::constrain::prof::add(&crate::constrain::prof::SAMPLE, t);
                        crate::constrain::prof::step();
                        crate::model::recycle_logits(l);
                        return Ok(tok);
                    }
                }
                let tok = self.sampler.sample(&l) as u32;
                crate::model::recycle_logits(l);
                Ok(tok)
            }
            StepOut::TopK { ids, vals } if logits && self.topk_for(k) == Some(vals.len()) => Ok(self.sampler.sample_topk(&ids, &vals) as u32),
            _ => Err(Error::Other(if logits { "backend returned no logits" } else { "backend returned no token" }.into())),
        }
    }

    /// Run the next prompt chunk (all but the last chunk first, so a cancel is noticed between chunks), then the final
    /// one with the first token sampled from it.
    pub(crate) fn prefill_step(&mut self, model: &Model, st: &mut SequenceState) -> Result<PrefillStep> {
        let prewarm = self.req.prewarm.is_some();
        if prewarm && self.ps.is_none() {
            return Err(Error::BadRequest("prewarm needs the prefix store (--prefix-store)".into()));
        }
        if self.max_new == 0 && !prewarm {
            return Ok(PrefillStep::Finished(Outcome {
                reason: FinishReason::Length,
                stop_sequence: None,
                prompt_tokens: self.plen,
                completion_tokens: 0,
                cached_tokens: self.cached,
                prefill: Duration::ZERO,
                decode: Duration::ZERO,
            }));
        }
        // the opt-in long-prompt chunk (from the whole prompt's length); the prefix store keeps its own schedule (`ps.chunk`)
        let chunk = if self.ps.is_some() { model.prefill_chunk() } else { model.prefill_chunk_for(self.plen) }.max(1);
        if self.cancelled() {
            return Ok(PrefillStep::Finished(self.cancel_outcome()));
        }
        if prewarm && self.pos == self.plen {
            // the whole prompt was already stored (restored): only pin it
            self.store_at(model, st, true)?;
            return Ok(PrefillStep::Finished(self.prewarm_outcome()));
        }
        let remaining = self.plen - self.pos;
        let n = if let Some(ps) = &self.ps {
            // prefix store on: the plain chunk cut at the next message boundary, a function of the prompt and the
            // position only (no tail merge, no 1-row avoidance: both depend on the prompt's length), so the state at
            // any chunk end is the state any other prompt with the same prefix computes there
            SeqStore::chunk_end(&ps.boundaries, self.pos, remaining.min(chunk), chunk) - self.pos
        } else if st.has_recurrent() {
            // recurrent states keep the plain chunking (their last token runs alone below, for the snapshot rule)
            // (a tail merge folds a short remainder into the last chunk: `remaining` runs in one pass)
            if crate::scheduler::next_prefill_chunk_tm(remaining, chunk, false, model.tail_merge()) == remaining {
                remaining
            } else {
                chunk
            }
        } else {
            crate::scheduler::next_prefill_chunk_tm(
                remaining,
                chunk,
                model.backend.avoid_single_row_prefill(),
                model.tail_merge(),
            )
        };
        // opt-in macro prefill (`INTARSIA_PREFILL_MACRO`, recurrent states, no prefix store): the headless body of the prompt (all
        // but the last token, which runs alone below) goes to `forward` in steps of several chunks, which it runs as ONE
        // layer-by-layer pass (`Model::macro_rows`); the chunks, and so every state byte, are the plain schedule's
        let n = match remaining.checked_sub(1).filter(|_| self.ps.is_none() && !prewarm && st.has_recurrent()) {
            Some(body) => crate::scheduler::macro_step_rows(body, chunk, model.macro_rows()).unwrap_or(n),
            None => n,
        };
        if n < remaining || prewarm {
            let start = self.pos;
            // a macro step holds several chunks: keep the snapshots of the chunk ends inside it too (lane a4k-restore)
            st.prefill_snapshots = crate::state::RECURRENT_SNAPSHOTS;
            st.prefill_chunk_rows = chunk;
            let ran = model.forward_prefill(st, &self.req.prompt[self.pos..self.pos + n], HeadMode::None, None);
            st.prefill_snapshots = 0;
            match ran? {
                StepOut::None => {}
                _ => return Err(Error::Other("backend returned output for a prefill chunk".into())),
            }
            self.pos += n;
            st.snapshot(&*model.backend, crate::state::RECURRENT_SNAPSHOTS)?;
            if st.clean == start {
                st.clean = st.len;
            }
            let last = self.pos == self.plen;
            self.store_at(model, st, last)?;
            if last {
                return Ok(PrefillStep::Finished(self.prewarm_outcome()));
            }
            return Ok(PrefillStep::Chunk);
        }
        if st.has_recurrent() && self.plen - self.pos > 1 && self.ps.is_none() {
            // snapshot one token before the end of the prompt: a repeated or regenerated request reuses everything
            // but its last token, as with an attention-only cache
            let start = self.pos;
            st.prefill_chunk_rows = chunk;
            model.forward_prefill(st, &self.req.prompt[self.pos..self.plen - 1], HeadMode::None, None)?;
            self.pos = self.plen - 1;
            st.snapshot(&*model.backend, crate::state::RECURRENT_SNAPSHOTS)?;
            if st.clean == start {
                st.clean = st.len;
            }
        }
        let start = self.pos;
        let mode = self.head_mode(1);
        st.prefill_chunk_rows = chunk;
        let out = model.forward_prefill(st, &self.req.prompt[self.pos..], mode, None)?;
        if st.clean == start {
            st.clean = st.len;
        }
        if self.ps.as_ref().is_some_and(|ps| ps.headers.last() == Some(&self.plen)) {
            // the prompt ends at its last message header (Qwen3's generation prompt `<|im_start|>assistant\n`, no
            // `<think>` after it): this final pass is that cut's chunk, so store its state (the next turn restores it).
            // The head adds ops after the last layer and writes no state, so the state is the one a plain chunk
            // ending here writes.
            let at = std::mem::replace(&mut self.pos, self.plen);
            let stored = self.store_at(model, st, false);
            self.pos = at;
            stored?;
        }
        self.tok = self.token_from(out, 1)?;
        self.prefill = self.t0.elapsed();
        self.t_dec = Instant::now();
        if let Some(ps) = &self.ps {
            let mut store = ps.pol.store.lock().unwrap_or_else(|e| e.into_inner());
            store.note_prefill(self.plen - self.cached, self.prefill.saturating_sub(self.restore_time));
            self.telemetry.set_prefix_store(store.snapshot());
        }
        Ok(PrefillStep::Started)
    }

    /// After a prefill chunk ended at `self.pos` (prefix store on): store the state there when it is a message boundary,
    /// a grid point (`grid_tokens` past the last entry) or the end of a prewarm, and only if it is prefill-clean and
    /// newly computed. `last`: the end of a prewarm (pinned when asked).
    fn store_at(&mut self, model: &Model, st: &mut SequenceState, last: bool) -> Result<()> {
        let Some(ps) = &mut self.ps else { return Ok(()) };
        let pos = self.pos;
        let pin = if last { self.req.prewarm.as_ref().and_then(|p| p.pin.clone()) } else { None };
        let fresh = pos > self.cached || pin.is_some();
        if pos < ps.pol.min_tokens || st.clean < pos || st.len != pos || !fresh {
            return Ok(());
        }
        // after a message header: the last one of the prompt always (the next turn of a chat restores it), the others
        // when at least `min_tokens` past the previous entry (an agent loop's short tool messages)
        let header = ps.headers.binary_search(&pos).is_ok();
        let last_header = ps.headers.last() == Some(&pos);
        let spaced = pos - ps.last_insert >= ps.pol.min_tokens;
        if !(last || last_header || (header && spaced) || pos - ps.last_insert >= ps.pol.grid_tokens) {
            return Ok(());
        }
        let mut store = ps.pol.store.lock().unwrap_or_else(|e| e.into_inner());
        // the chunk ends that wrote rows 0..pos: this prompt's schedule points (they are the same for every prompt that
        // shares the prefix up to a point, which is what makes a stored page reusable)
        let ends: Vec<usize> = ps.points.range(..pos).copied().chain(std::iter::once(pos)).collect();
        // a failed copy (out of memory) costs the entry, never the request
        if let Err(e) = store.insert(&*model.backend, st, pos, pin.as_deref(), &ends) {
            eprintln!("prefix store: insert at {pos} tokens failed: {e}");
        }
        if let (Some(name), true) = (&pin, ps.messages >= 2 && ps.last_insert > 0 && ps.last_insert < pos) {
            // a pinned prewarm also pins its last header entry: a later request restores that one when the prewarm's
            // end is not a cut of its own schedule (a prefix of several messages)
            store.pin(&st.tokens[..ps.last_insert], name);
        }
        ps.last_insert = pos;
        self.telemetry.set_prefix_store(store.snapshot());
        Ok(())
    }

    /// The end of a prewarm request: no token generated, the prompt counted as processed.
    fn prewarm_outcome(&mut self) -> Outcome {
        self.prefill = self.t0.elapsed();
        Outcome {
            reason: FinishReason::Length,
            stop_sequence: None,
            prompt_tokens: self.plen,
            completion_tokens: 0,
            cached_tokens: self.cached,
            prefill: self.prefill,
            decode: Duration::ZERO,
        }
    }

    /// Account for `self.tok`: EOS / stop ids, incremental detokenisation, stop strings, streaming, `max_tokens`,
    /// cancellation. Returns true when the sequence is finished (call [`Seq::finish`]).
    pub(crate) fn on_token(&mut self) -> Result<bool> {
        let tok = self.tok;
        self.generated += 1;
        if self.spec_on {
            self.ctx.push(tok);
        }
        if self.stop_ids.contains(&tok) {
            self.reason = Some(FinishReason::Stop);
            return Ok(true);
        }
        self.last_id = tok;
        if let Some(Ok(c)) = &mut self.cons {
            c.commit(tok).map_err(|e| Error::Other(format!("structured output: {e}")))?;
        }
        let prof_detok = crate::hostprof::span(crate::hostprof::Cat::Detok);
        let delta = self.dec.push(&*self.codec, tok)?;
        drop(prof_detok);
        if self.req.min_tokens > 0 && self.generated == self.req.min_tokens + 1 {
            self.stops = StopMatcher::new(&self.req.stop);
        }
        let (text, stopped) = self.stops.push(&delta);
        let prof_send = crate::hostprof::span(crate::hostprof::Cat::Send);
        let sent = self.tx.send(GenEvent::Token { id: tok, text });
        drop(prof_send);
        if sent.is_err() {
            self.reason = Some(FinishReason::Cancelled);
            return Ok(true);
        }
        if stopped {
            self.string_stop = true;
            self.reason = Some(FinishReason::Stop);
            return Ok(true);
        }
        if self.generated >= self.max_new {
            self.reason = Some(FinishReason::Length);
            return Ok(true);
        }
        if self.cancelled() {
            self.reason = Some(FinishReason::Cancelled);
            return Ok(true);
        }
        Ok(false)
    }

    /// Telemetry of the measured-cost gate since the last call.
    fn drain_cost_events(&mut self) {
        let e = self.gate.take_cost_events();
        if e != crate::spec::CostEvents::default() {
            self.telemetry.spec_cost(e);
        }
    }

    /// A speculative pass (`spec`) or a plain step is about to run: hand the measured-cost gate the wall time of the step
    /// before it, from its start to now, token emission included, over the tokens it yielded. Beside other sequences
    /// (`spec_busy`) the time is shared, so nothing is timed.
    fn cost_begin(&mut self, spec: bool) {
        self.cost_mark_begin(if spec { CostKind::Spec } else { CostKind::Plain });
    }

    /// A copy chain pass is about to run (lane mcopy2): it is not one of the MTP drafter's passes, so the cost gate gets no sample of
    /// it. The step before it is still closed and sampled; the chain's own interval (the pass and the emission of its tokens, up to
    /// the next step that calls [`Seq::cost_begin`]) is dropped.
    fn cost_begin_copy(&mut self) {
        self.cost_mark_begin(CostKind::Copy);
    }

    fn cost_mark_begin(&mut self, kind: CostKind) {
        if !self.spec_mtp || !self.spec_on || !self.gate.cost_enabled() {
            return;
        }
        let now = Instant::now();
        let prev = self.cost_mark.replace((now, kind, self.generated));
        if let Some((t0, was, g0)) = prev {
            let tokens = self.generated.saturating_sub(g0);
            let was_spec = was == CostKind::Spec;
            if tokens > 0 && !self.spec_busy && was != CostKind::Copy {
                let ms = now.duration_since(t0).as_secs_f64() * 1e3;
                if crate::spec::trace_enabled() {
                    eprintln!("spec: cost sample {} {tokens} tokens {ms:.2} ms", if was_spec { "pass" } else { "plain" });
                }
                self.gate.cost_sample(was_spec, tokens, ms);
            }
        }
        if crate::spec::trace_enabled() && self.gate.cost_off() {
            eprintln!("spec: cost gate holds speculation off at token {}", self.generated);
        }
    }

    /// What the sequence needs to produce its next token.
    pub(crate) fn plan_step(&mut self, st: &SequenceState) -> Next {
        if let Some(t) = self.pending.pop_front() {
            return Next::Emit(t);
        }
        if let Some(a) = self.adapt.as_mut() {
            // lane ink-sampled-adapt: `INTARSIA_SPEC_TRACE=1` times every step (the `adapt: step` lines)
            a.tick(self.generated);
        }
        let may = self.spec_on && !self.spec_paused && !std::mem::take(&mut self.plain_next) && self.gate.allow(self.spec_busy);
        self.drain_cost_events();
        if may {
            // verify feeds 1 + d tokens: keep them inside the context window
            let room = st.cap.saturating_sub(st.len + 1);
            if self.spec_mtp {
                // MTP drafts are always available. Not inside a min_tokens window that masks stop ids (a masked stop on
                // row 0 would have to roll the recurrent state back to before the pass; with no stop ids, e.g.
                // ignore_eos, nothing is masked), and no drafts past max_tokens (a pass emits up to k + 1 tokens).
                let mut k = self.draft_k();
                if let Some(a) = self.auto.as_mut() {
                    self.drafter = a.pick();
                    if self.drafter == crate::spec::Drafter::Mtp {
                        k = k.min(crate::spec::AUTO_MTP_K);
                    }
                }
                let mut k = k.min(room).min(self.max_new.saturating_sub(self.generated + 1));
                // lane samp64 (`INTARSIA_SPEC_SAMPLED_CTX_K`, opt-in): a sampled request drafts fewer tokens, or none, at long context
                if let Some(cap) = self.spec_keyed.then(|| crate::spec::ctx_k_cap(&self.keyed_ctx_k, st.len)).flatten() {
                    k = k.min(cap);
                }
                // lane ink-sampled-adapt: a sampled DFlash-family request drafts with the cap its own acceptance pays for, or not at all
                // (0: a plain step without a draft call; the draft's context stays in sync through the stash of plain steps)
                if let Some(a) = self.adapt.as_mut().filter(|_| self.spec_keyed && self.spec_dflash) {
                    k = a.next(k, self.generated);
                }
                if k > 0 && (self.generated >= self.req.min_tokens || self.stop_ids.is_empty()) {
                    // lane mcopy: the last `n` tokens occurred earlier: verify the text that followed as one chain (a pass of up to
                    // 1 + len rows, eager) instead of the head's `k` drafts. Same room and min_tokens rules as the head's drafts.
                    // A chain that missed (accepted fewer than `COPY_MIN_ACCEPT` drafts) backs the request off ([`CopyBackoff`]).
                    if let Some(c) = self.copy {
                        let cap = self.copy_run.cap(c);
                        let len = cap.min(room).min(self.max_new.saturating_sub(self.generated + 1));
                        if let Some((g, kind)) = self.copy_probe.filter(|&(g, _)| self.generated >= g) {
                            // lane mcdiag: the measurement hook (see `copy_probe_from_env`), once per request
                            let _ = g;
                            self.copy_probe = None;
                            // once per process, in the nth request that reaches it (the server's other requests then run chain-free:
                            // whether the cost carries over is the question)
                            static REACHED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
                            let nth = crate::spec::copy_probe_once();
                            if nth > 0 && REACHED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1 != nth {
                                return Next::Draft(k);
                            }
                            match kind {
                                crate::spec::ProbeKind::Chain(l) => {
                                    let l = l.unwrap_or(len).min(room).min(self.max_new.saturating_sub(self.generated + 1));
                                    if l >= 2 {
                                        return Next::Verify(vec![1; l]);
                                    }
                                }
                                crate::spec::ProbeKind::Accept(l) => {
                                    // lane postchain: a chain every draft of which greedy decoding accepts (the previous request's text)
                                    let l = l.unwrap_or(len).min(room).min(self.max_new.saturating_sub(self.generated + 1));
                                    if let Some(d) = crate::spec::probe_ref_drafts(&self.ctx, l).filter(|_| l >= 2) {
                                        if crate::spec::trace_enabled() {
                                            eprintln!("spec: probe accept chain of {l} at token {}", self.generated);
                                        }
                                        return Next::Verify(d);
                                    }
                                    if crate::spec::trace_enabled() {
                                        eprintln!("spec: probe accept chain: no reference at token {}", self.generated);
                                    }
                                }
                                crate::spec::ProbeKind::HeadRows(m) => self.probe_head_rows = m,
                                crate::spec::ProbeKind::CatchUp => self.copy_behind = true,
                                crate::spec::ProbeKind::Eager => self.probe_eager = true,
                            }
                        }
                        if len >= crate::spec::COPY_MIN_CHAIN && self.copy_backoff.ready() {
                            let drafts = crate::spec::propose_copy(&self.ctx, crate::spec::CopyCfg { len, ..c });
                            if !drafts.is_empty() {
                                self.copy_cap = cap;
                                return Next::Verify(drafts);
                            }
                        }
                        // no chain this step: the copy (if any) ended, so the adaptive length starts short again
                        self.copy_run.reset();
                    }
                    return Next::Draft(k);
                }
                return Next::Plain;
            }
            let drafts = crate::spec::propose_min(&self.ctx, self.spec_k.min(room), self.gate.min_n());
            if !drafts.is_empty() {
                return Next::Verify(drafts);
            }
        }
        Next::Plain
    }

    /// The `k` [`Seq::plan_step`] will draft with once the verified tokens in `pending` are out, if it will draft then
    /// (lane mmtp: the pipelined step submits that draft before the tokens go out). [`Seq::plan_step`]'s rules at the
    /// token count the pending tokens reach; a stop id among them, the gate's next answer and the end of the request are
    /// taken into account, a stop string or a cancel is not (the draft is then unused, which changes nothing).
    fn next_draft_k(&self, st: &SequenceState) -> Option<usize> {
        if !self.pipe_solo || !self.spec_on || !self.spec_mtp || self.spec_dflash || self.auto.is_some() || self.spec_sampled != crate::spec::SampledSpec::Off {
            return None;
        }
        if self.spec_paused || self.plain_next || self.pending.is_empty() || self.pending.iter().any(|t| self.stop_ids.contains(t)) {
            return None;
        }
        if !self.gate.would_allow(self.spec_busy) {
            return None;
        }
        let generated = self.generated + self.pending.len();
        let room = st.cap.saturating_sub(st.len + 1);
        let k = self.draft_k().min(room).min(self.max_new.saturating_sub(generated + 1));
        (k > 0 && (generated >= self.req.min_tokens || self.stop_ids.is_empty())).then_some(k)
    }

    /// The depth the next MTP draft asks for before the room and max_tokens limits: the adaptive [`crate::spec::Depth`] or
    /// `spec_k`.
    fn draft_k(&self) -> usize {
        self.depth.map_or(self.spec_k, |d| d.cur())
    }

    /// Run the verify pass for `drafts` ([`Next::Verify`]); the verified tokens queue up for [`Seq::plan_step`].
    pub(crate) fn verify(&mut self, model: &Model, st: &mut SequenceState, drafts: &[u32]) -> Result<()> {
        let pos = st.len;
        let step = spec_verify(model, st, self.tok, drafts, self.generated, self.req.min_tokens, &self.stop_ids)?;
        self.account_verify(pos, drafts, step);
        Ok(())
    }

    /// [`Seq::verify`] for a pass that already ran (a captured speculative step): `out` are the rows' tokens, the pass
    /// started at `len0` tokens.
    fn verify_pass(
        &mut self,
        model: &Model,
        st: &mut SequenceState,
        len0: usize,
        drafts: &[u32],
        out: Vec<u32>,
    ) -> Result<()> {
        let step = spec_accept(model, st, len0, drafts, out, self.generated, self.req.min_tokens, &self.stop_ids)?;
        self.account_verify(len0, drafts, step);
        Ok(())
    }

    /// One sampled speculative pass ([`crate::spec::SampledSpec`], eager): draft `k` tokens after `tok` (sampled from the head's
    /// processed distribution for `Reject`, its argmax for `Match`), run the verify pass with its logits, accept by
    /// [`crate::spec::accept_sampled`] with every distribution through the request's own sampling pipeline
    /// ([`crate::sampler::dist`]: temperature, top-k, top-p) and its RNG, roll back the rejected rows. `false`: no draft (the
    /// caller takes a plain step).
    fn sampled_pass(&mut self, model: &Model, st: &mut SequenceState, k: usize) -> Result<bool> {
        let t0 = Instant::now();
        let len0 = st.len;
        let params = self.sampler.params.clone();
        let reject = self.spec_sampled == crate::spec::SampledSpec::Reject;
        let mut q: Vec<crate::sampler::Dist> = Vec::new();
        let drafts = if reject {
            let sampler = &mut self.sampler;
            model.mtp_draft_sampled(st, self.tok, k, &mut |row| {
                let d = crate::sampler::dist(row, &params);
                let x = sampler.sample_dist(&d);
                q.push(d);
                x
            })?
        } else {
            model.mtp_draft(st, self.tok, k)?
        };
        if drafts.is_empty() {
            return Ok(false);
        }
        let t1 = Instant::now();
        let mut ids = Vec::with_capacity(1 + drafts.len());
        ids.push(self.tok);
        ids.extend_from_slice(&drafts);
        let (_, rows) = model.forward_verify_logits(st, &ids)?;
        let t2 = Instant::now();
        let sampler = &mut self.sampler;
        let stop_ids = &self.stop_ids;
        let stop = |t: u32| stop_ids.contains(&t);
        let mb = crate::spec::mb_from_env().then_some(crate::spec::Mb { stop: &stop, ratio: crate::spec::mb_ratio_from_env() });
        let mut rescues = Vec::new();
        let (emit, accepted) = crate::spec::accept_sampled(
            &drafts,
            reject.then_some(&q[..]),
            &mut |i| crate::sampler::dist(&rows[i], &params),
            &mut || sampler.uniform(),
            mb,
            &mut rescues,
        );
        let rescued = rescues.len();
        if crate::spec::mb_audit_enabled() {
            // the draft rows that decided a token (the bonus row, if any, samples the target exactly)
            let (mut kl, mut tv) = (0.0, 0.0);
            let n = (accepted + 1).min(drafts.len());
            for i in 0..n {
                let p = crate::sampler::dist(&rows[i], &params);
                let law = crate::spec::mb_row_law(&p, reject.then(|| &q[i]), drafts[i], mb);
                let (k, t) = crate::spec::law_divergence(&law, &p);
                kl += k;
                tv += t;
            }
            eprintln!("spec: mb-audit rows {n} emitted {} kl {kl:.6} tv {tv:.6} rescued {rescued}", emit.len());
        }
        spec_cut(model, st, len0 + accepted + 1)?;
        if crate::spec::trace_enabled() {
            eprintln!(
                "spec: sampled {:?} draft {:.3} ms, verify {:.3} ms, accept + rollback {:.3} ms, mb rescued {rescued}",
                self.spec_sampled,
                (t1 - t0).as_secs_f64() * 1e3,
                (t2 - t1).as_secs_f64() * 1e3,
                t2.elapsed().as_secs_f64() * 1e3
            );
        }
        let accepted_exact = rescues.first().copied().unwrap_or(accepted);
        self.account_verify(len0, &drafts, SpecStep { emit, accepted, accepted_exact, plain_next: false });
        Ok(true)
    }

    /// Telemetry, gate and the queue of tokens a verify pass yields.
    fn account_verify(&mut self, pos: usize, drafts: &[u32], step: SpecStep) {
        // a copy chain says nothing about the MTP head's acceptance: neither the MTP telemetry (it has its own counters), the back-off
        // gate nor the adaptive depth see it; the chain's own back-off does
        if self.copy_pass {
            self.telemetry.copy_step(drafts.len(), step.accepted);
            self.copy_backoff.record(step.accepted);
            self.copy_run.record(drafts.len(), step.accepted);
        } else {
            self.telemetry.spec_step(drafts.len(), step.accepted);
            self.gate.record(step.accepted);
            if let Some(d) = self.depth.as_mut().filter(|_| self.spec_mtp) {
                d.update(drafts.len(), step.accepted_exact);
            }
        }
        if crate::spec::trace_enabled() {
            eprintln!(
                "spec: {}token {} pos {} drafted {} accepted {} emits {}{} drafts {drafts:?}{}",
                if self.copy_pass { "copy " } else { "" },
                self.generated + 1,
                pos,
                drafts.len(),
                step.accepted,
                step.emit.len(),
                if self.copy_pass && self.copy.is_some_and(|c| c.adapt) { format!(" cap {}", self.copy_cap) } else { String::new() },
                if step.plain_next { " (min_tokens cut: next token by a plain step)" } else { "" }
            );
        }
        self.pending.extend(step.emit);
        self.plain_next = step.plain_next;
    }

    /// The input of a plain decode step: the token to feed and how the head of that step must run
    /// ([`Seq::head_mode`] for the token the step samples). Marks the sequence as taking a plain step now, so a pending
    /// "plain next" (a min_tokens cut that emitted nothing) is served by this one. Pair with [`Seq::accept_plain`]; a
    /// solo step ([`Seq::advance`]) and a batched step run exactly this pair around their forward pass.
    pub(crate) fn plain_input(&mut self) -> (u32, HeadMode) {
        self.plain_next = false;
        self.prefetch_mask();
        (self.tok, self.head_mode(self.generated + 1))
    }

    /// Take the output of the plain step started with [`Seq::plain_input`] as the next `self.tok`.
    pub(crate) fn accept_plain(&mut self, out: StepOut) -> Result<()> {
        self.tok = self.token_from(out, self.generated + 1)?;
        Ok(())
    }

    /// Everything of [`Seq::advance`] up to the forward pass of a plain step: a token that is already known (a verified
    /// speculative run) becomes `self.tok`, a verify pass runs; `Some((token, mode))` when a plain step is still needed
    /// ([`Seq::plain_input`]), which the caller runs alone or inside a batch and hands to [`Seq::accept_plain`].
    pub(crate) fn prepare(&mut self, model: &Model, st: &mut SequenceState) -> Result<Option<(u32, HeadMode)>> {
        match self.prepare_with(model, st, false)? {
            Prep::Ready => Ok(None),
            Prep::Plain(t, m) => Ok(Some((t, m))),
            Prep::Verify(_) => Err(Error::Other("a deferred verify pass outside the batching engine".into())),
            Prep::Draft(_) => Err(Error::Other("a held draft outside the batching engine".into())),
        }
    }

    /// The end of a deferred-verify MTP draft step: no drafts (no room for a draft block near the end of the context window) is a
    /// plain step, else the verify pass's ids `[tok, drafts...]` go to the batching engine ([`Prep::Verify`]).
    fn deferred_verify(&mut self, st: &SequenceState, drafts: Vec<u32>) -> Result<Prep> {
        if drafts.is_empty() {
            self.cost_begin(false);
            let (t, m) = self.plain_input();
            return Ok(Prep::Plain(t, m));
        }
        let mut ids = Vec::with_capacity(drafts.len() + 1);
        ids.push(self.tok);
        ids.extend_from_slice(&drafts);
        self.deferred = Some((st.len, drafts));
        Ok(Prep::Verify(ids))
    }

    /// Lane mdraft: [`Seq::prepare_with`] with `defer_verify` that stops where the sequence is about to draft with the MTP head
    /// ([`Prep::Draft`], nothing drafted, nothing else changed after the planning every `prepare_with` does first). The caller drafts
    /// and calls [`Seq::finish_draft`]. Any other outcome is `prepare_with`'s.
    pub(crate) fn prepare_hold(&mut self, model: &Model, st: &mut SequenceState) -> Result<Prep> {
        self.hold_draft = true;
        let r = self.prepare_with(model, st, true);
        self.hold_draft = false;
        r
    }

    /// The `(token, k)` of the held draft ([`Prep::Draft`]): what [`Model::mtp_draft`] is asked for.
    pub(crate) fn held_draft(&self) -> Option<(u32, usize)> {
        self.held
    }

    /// Lane mdraft: the rest of the draft step [`Seq::prepare_hold`] stopped before, given the drafts of [`Model::mtp_draft`] (or
    /// [`Model::mtp_draft_batch`], which are the same): what `prepare_with` does after drafting.
    pub(crate) fn finish_draft(&mut self, model: &Model, st: &mut SequenceState, drafts: Vec<u32>) -> Result<Prep> {
        if self.spec_keyed {
            return self.keyed_finish(model, st, drafts, true);
        }
        self.deferred_verify(st, drafts)
    }

    /// [`Seq::prepare`]; with `defer_verify` (lane bm, the batching engine's batched verify pass) an MTP draft is not verified
    /// here: the pass's ids `[tok, drafts...]` come back as [`Prep::Verify`], and its rows' greedy tokens go to
    /// [`Seq::accept_verify`].
    pub(crate) fn prepare_with(&mut self, model: &Model, st: &mut SequenceState, defer_verify: bool) -> Result<Prep> {
        let plan = self.plan_step(st);
        if !matches!(plan, Next::Emit(_) | Next::Draft(_)) {
            // anything else runs on the workspace: what the last pipelined pass left there is gone
            self.predraft = None;
            self.staged = None;
        }
        if self.copy_behind && matches!(plan, Next::Draft(_)) {
            // (lane mcopy2) the next step drafts with the head after a copy chain: catch the head up over the chain's accepted rows first,
            // so the step finds one queued row and replays its captured graph (`Model::spec_step_ok` wants `1..=k + 1`) instead of running
            // eagerly. It is the catch-up the eager step would do first, run only when an MTP step follows (back-to-back chains leave the
            // rows queued, as before); drafts only propose, so ids do not change.
            self.copy_behind = false;
            match crate::spec::copy_catchup_rows() {
                // lane postchain: in passes of at most this many rows
                Some(r) => model.mtp_catch_up_capped(st, r)?,
                None => model.mtp_catch_up(st)?,
            }
        }
        if self.probe_head_rows > 0 && matches!(plan, Next::Draft(_)) {
            // lane postchain: the measurement hook's head pass (probe kind `k<m>`); it runs on the workspace
            let m = std::mem::take(&mut self.probe_head_rows);
            self.predraft = None;
            self.staged = None;
            let ran = model.mtp_probe_head_rows(st, m)?;
            if crate::spec::trace_enabled() {
                eprintln!("spec: probe head pass of {m} rows at token {} ran {ran}", self.generated);
            }
        }
        match plan {
            Next::Emit(t) => {
                self.tok = t;
                return Ok(Prep::Ready);
            }
            Next::Verify(drafts) => {
                // lane mcopy: a copy chain is a speculative pass of the MTP request; the cost gate does not time it (lane mcopy2)
                self.copy_pass = self.copy.is_some();
                if self.copy_pass {
                    self.predraft = None;
                    self.staged = None;
                    self.cost_begin_copy();
                    // the chain's rows only queue for the head (a verify pass never catches up): catch it up before the queue could overflow
                    if model.mtp_queue_room(st) < 2 * (drafts.len() + 1) {
                        match crate::spec::copy_catchup_rows() {
                            Some(r) => model.mtp_catch_up_capped(st, r)?,
                            None => model.mtp_catch_up(st)?,
                        }
                    }
                }
                let was_copy = self.copy_pass;
                let t_copy = (was_copy && crate::spec::trace_enabled()).then(Instant::now);
                let r = self.verify(model, st, &drafts);
                self.copy_pass = false;
                r?;
                if let Some(t) = t_copy {
                    // lane mcdiag: the chain pass ends in a token download, so host time is device time (accepting and rolling back included)
                    eprintln!(
                        "spec: copy pass {} rows {:.3} ms at {:.3}",
                        drafts.len() + 1,
                        t.elapsed().as_secs_f64() * 1e3,
                        std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0.0, |d| d.as_secs_f64())
                    );
                }
                // the accepted rows of the chain sit in the head's queue (up to `len + 1`); see `copy_behind` below
                self.copy_behind |= was_copy;
                if let Some(t) = self.pending.pop_front() {
                    self.tok = t;
                    return Ok(Prep::Ready);
                }
            }
            Next::Draft(k) if self.spec_sampled != crate::spec::SampledSpec::Off => {
                self.predraft = None;
                self.staged = None;
                self.cost_begin(true);
                if self.sampled_pass(model, st, k)? {
                    if let Some(t) = self.pending.pop_front() {
                        self.tok = t;
                        return Ok(Prep::Ready);
                    }
                }
            }
            Next::Draft(k) if self.spec_keyed => {
                // lane mtp-sampled: a sampled request in the batching engine (`engine/keyed.rs`)
                self.predraft = None;
                self.staged = None;
                return self.keyed_draft(model, st, k, defer_verify);
            }
            Next::Draft(k) if defer_verify && self.auto.is_none() && !self.spec_dflash && !mtp_verify_check() => {
                self.predraft = None;
                self.staged = None;
                self.cost_begin(true);
                if std::mem::take(&mut self.hold_draft) {
                    self.held = Some((self.tok, k));
                    return Ok(Prep::Draft(k));
                }
                let t_draft = crate::spec::trace_enabled().then(Instant::now);
                let drafts = model.mtp_draft(st, self.tok, k)?;
                if let Some(t) = t_draft {
                    // lane mtp2s: the draft ends in a token download, so host time is device time
                    eprintln!("spec: mtp draft (deferred verify) {:.3} ms, {} drafts", t.elapsed().as_secs_f64() * 1e3, drafts.len());
                }
                return self.deferred_verify(st, drafts);
            }
            Next::Draft(k)
                if self.pipe_solo
                    && self.auto.is_none()
                    && !self.spec_dflash
                    && !self.spec_busy
                    && !mtp_verify_check()
                    && model.spec_pipe_ok(st, self.tok, k) =>
            {
                // draft and verify with one wait (`Model::spec_pipe_step`), the same acceptance, then the next pass's draft is
                // submitted before this pass's tokens go out
                self.cost_begin(true);
                let t0 = Instant::now();
                let len0 = st.len;
                let pre = self.predraft.take();
                let ahead = pre.is_some();
                let staged = self.staged.take();
                let pass = model.spec_pipe_step(st, self.tok, k, pre, staged.as_ref())?;
                self.verify_pass(model, st, len0, &pass.drafts, pass.out)?;
                let t1 = Instant::now();
                if let (Some(k2), Some(&next)) = (self.next_draft_k(st), self.pending.back()) {
                    self.predraft = model.spec_pipe_predraft(st, next, k2, pass.staged.as_ref())?;
                }
                if self.predraft.is_none() {
                    self.staged = pass.staged;
                }
                if crate::spec::trace_enabled() {
                    eprintln!(
                        "spec: mtp pipe step {:.3} ms (drafted ahead {ahead}), next draft submitted in {:.3} ms ({})",
                        (t1 - t0).as_secs_f64() * 1e3,
                        t1.elapsed().as_secs_f64() * 1e3,
                        self.predraft.is_some()
                    );
                }
                if let Some(t) = self.pending.pop_front() {
                    self.tok = t;
                    return Ok(Prep::Ready);
                }
            }
            // `--spec auto` takes the captured step for the passes the MTP head drafts (lane ag1): the DFlash draft runs eagerly
            // (`Model::spec_step` stashes the verify rows' taps for it as the eager pass does), and a pass that follows DFlash
            // passes with more queued head rows than the step takes (`spec_step_ok`) drafts eagerly, which empties the queue
            Next::Draft(k)
                if (self.auto.is_none() || self.drafter == crate::spec::Drafter::Mtp)
                    && !mtp_verify_check()
                    && model.spec_step_ok(st, self.tok, k)
                    && !std::mem::take(&mut self.probe_eager) =>
            {
                self.predraft = None;
                self.staged = None;
                // draft and verify as one replay of a captured graph (`Model::spec_step`), then the same acceptance
                self.cost_begin(true);
                let t0 = Instant::now();
                let len0 = st.len;
                let n_rows = st.mtp.as_ref().map_or(0, |m| m.pending_rows);
                match model.spec_step(st, self.tok, k)? {
                    Some(pass) => {
                        let split = pass.split;
                        let t_acc = Instant::now();
                        self.verify_pass(model, st, len0, &pass.drafts, pass.out)?;
                        let acc_ms = t_acc.elapsed().as_secs_f64() * 1e3;
                        if let Some(a) = self.auto.as_mut() {
                            let ms = t0.elapsed().as_secs_f64() * 1e3;
                            a.record(crate::spec::Drafter::Mtp, self.pending.len(), ms);
                            if crate::spec::trace_enabled() {
                                eprintln!("spec: auto Mtp k {} emits {} {ms:.2} ms (graph step; mtp, dflash tok/ms {:?})", pass.drafts.len(), self.pending.len(), a.rates());
                            }
                        }
                        if crate::spec::trace_enabled() {
                            // step = the graph replay and its download; gap = host time since the previous step ended (acceptance,
                            // rollback, token emission, stop checks)
                            static LAST: std::sync::Mutex<Option<Instant>> = std::sync::Mutex::new(None);
                            let mut last = LAST.lock().unwrap();
                            let gap = last.map_or(0.0, |l| t0.duration_since(l).as_secs_f64() * 1e3);
                            // split (lane postchain): host before the launch / launch to download done / host after it / acceptance and rollback; launch call alone
                            eprintln!(
                                "spec: mtp graph step {:.3} ms gap {:.3} ms n {n_rows} len {len0} captures {} at {:.3} split {:.3} {:.3} {:.3} {:.3} launch {:.3}",
                                t0.elapsed().as_secs_f64() * 1e3,
                                gap,
                                model.graph_stats().spec_captures,
                                std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0.0, |d| d.as_secs_f64()),
                                split[0],
                                split[1],
                                split[2],
                                acc_ms,
                                split[3]
                            );
                            *last = Some(Instant::now());
                        }
                        if let Some(t) = self.pending.pop_front() {
                            self.tok = t;
                            return Ok(Prep::Ready);
                        }
                    }
                    // capture failed (graph steps are off now): the eager path below
                    None => return self.prepare_with(model, st, defer_verify),
                }
            }
            Next::Draft(k) => {
                self.predraft = None;
                self.staged = None;
                self.cost_begin(true);
                let t0 = Instant::now();
                let drafter = self.drafter;
                if self.auto.is_some() && drafter == crate::spec::Drafter::Dflash {
                    // the head only queued the rows of the passes the DFlash draft proposed: catch it up before the queue could overflow
                    if model.mtp_queue_room(st) < 2 * (self.spec_k + 1) {
                        model.mtp_catch_up(st)?;
                    }
                }
                let drafts = {
                    let _d = crate::hostprof::span(crate::hostprof::Cat::Draft);
                    crate::hostprof::mark_launch_begin();
                    if drafter == crate::spec::Drafter::Dflash { model.dflash_draft(st, self.tok, k)? } else { model.mtp_draft(st, self.tok, k)? }
                };
                if drafts.is_empty() {
                    // no room for a draft block near the end of the context window: a plain step
                    self.cost_begin(false);
                    let (t, m) = self.plain_input();
                    return Ok(Prep::Plain(t, m));
                }
                if mtp_verify_check() {
                    let mut ids = vec![self.tok];
                    ids.extend_from_slice(&drafts);
                    let rows = model.verify_check(st, &ids)?;
                    // a row decides an emitted token when every draft before it was accepted
                    let decides = |r: usize| (0..r).all(|i| drafts[i] == rows[i].2);
                    let line: Vec<String> = rows
                        .iter()
                        .enumerate()
                        .map(|(r, (d, a, b, m))| format!("{d:.3e}:{}:{m:.3e}:{}", u8::from(a == b), u8::from(decides(r))))
                        .collect();
                    eprintln!("spec-check: rows {} {}", rows.len(), line.join(" "));
                }
                let t1 = Instant::now();
                {
                    let _v = crate::hostprof::span(crate::hostprof::Cat::Verify);
                    self.verify(model, st, &drafts)?;
                }
                crate::hostprof::mark_sync_end();
                crate::hostprof::spec_cycle(self.pending.len());
                if let Some(a) = self.auto.as_mut() {
                    let ms = t0.elapsed().as_secs_f64() * 1e3;
                    a.record(drafter, self.pending.len(), ms);
                    if crate::spec::trace_enabled() {
                        eprintln!("spec: auto {drafter:?} k {} emits {} {ms:.2} ms (mtp, dflash tok/ms {:?})", drafts.len(), self.pending.len(), a.rates());
                    }
                }
                if crate::spec::trace_enabled() && self.auto.is_none() {
                    // both phases end in a token download, so host time is device time here
                    eprintln!(
                        "spec: mtp draft {:.3} ms, verify + rollback {:.3} ms",
                        (t1 - t0).as_secs_f64() * 1e3,
                        t1.elapsed().as_secs_f64() * 1e3
                    );
                }
                if let Some(t) = self.pending.pop_front() {
                    self.tok = t;
                    return Ok(Prep::Ready);
                }
            }
            Next::Plain => {}
        }
        self.cost_begin(false);
        let (t, m) = self.plain_input();
        Ok(Prep::Plain(t, m))
    }

    /// Lane bm: make the next verified token (queued by a verify pass) `self.tok`, as [`Seq::plan_step`]'s `Emit` would; `false`
    /// when none is queued or the request already ended.
    pub(crate) fn next_pending(&mut self) -> bool {
        if self.reason.is_some() {
            return false;
        }
        match self.pending.pop_front() {
            Some(t) => {
                self.tok = t;
                true
            }
            None => false,
        }
    }

    /// Lane bm: the greedy tokens of the rows of this sequence's verify pass ([`Prep::Verify`]), run batched by the caller and
    /// committed to `st`: the same acceptance and rollback as a solo pass ([`Seq::verify_pass`]), then the first verified token
    /// becomes `self.tok`.
    pub(crate) fn accept_verify(&mut self, model: &Model, st: &mut SequenceState, out: Vec<u32>) -> Result<()> {
        let (len0, drafts) = self.deferred.take().ok_or_else(|| Error::Other("verify rows without a deferred pass".into()))?;
        self.verify_pass(model, st, len0, &drafts, out)?;
        match self.pending.pop_front() {
            Some(t) => {
                self.tok = t;
                Ok(())
            }
            // MTP never drafts inside a min_tokens window that masks stop ids (`plan_step`), so a pass always emits
            None => Err(Error::Other("a batched verify pass emitted no token".into())),
        }
    }

    /// Produce the next `self.tok` on this sequence alone (plan, run the forward pass, sample).
    pub(crate) fn advance(&mut self, model: &Model, st: &mut SequenceState) -> Result<()> {
        let prep = {
            let _p = crate::hostprof::span(crate::hostprof::Cat::Prepare);
            self.prepare(model, st)?
        };
        if let Some((tok, mode)) = prep {
            let pos = st.len;
            // a sampled step's soft-cap and draw run on the host pool once the logits land: have its workers hot by then
            // (`INTARSIA_HOST_PREWAKE=1`, lane ink-hostgap item 7; the same tokens either way)
            if mode == HeadMode::LastLogits && !self.greedy && crate::par::prewake_enabled() {
                crate::par::prewake();
            }
            let out = {
                let _s = crate::hostprof::span(crate::hostprof::Cat::StepSetup);
                crate::hostprof::mark_launch_begin();
                model.forward(st, &[tok], mode, None)?
            };
            crate::hostprof::decoded(1);
            st.tag_passes(pos, crate::state::PassKind::Decode);
            let _a = crate::hostprof::span(crate::hostprof::Cat::Accept);
            self.accept_plain(out)?;
        }
        Ok(())
    }

    /// Whether the rest of this request can decode with device-side token feedback (`model/feedback.rs`): every
    /// remaining token is an on-device argmax ([`Seq::head_mode`] is `LastArgmax` from here on: it only changes
    /// across the `min_tokens` boundary, which lies behind), no speculative decoding (drafting needs the tokens on the
    /// host), no structured-output constraint (a lazy one activates on a token the loop would only see after it
    /// speculated the next step unmasked), and the model allows it for `st`.
    pub(crate) fn feedback_ok(&self, model: &Model, st: &SequenceState) -> bool {
        !self.spec_on
            && self.cons.is_none()
            && self.pending.is_empty()
            && matches!(self.head_mode(self.generated + 1), HeadMode::LastArgmax | HeadMode::LastGumbel(_))
            && model.feedback_ok(st)
    }

    /// Decode the rest of the request with token feedback: step N+1 is submitted before step N's token is read. Call
    /// after [`Seq::on_token`] returned false and [`Seq::feedback_ok`]; returns once `on_token` returned true (then
    /// [`Seq::finish`]). A stop is seen one step late, so the step submitted after the last token is discarded: the
    /// state is cut back to what the plain loop holds, every emitted token but the last fed (also after an error).
    pub(crate) fn run_feedback(&mut self, model: &Model, st: &mut SequenceState) -> Result<()> {
        let r = self.feedback_loop(model, st);
        if r.is_err() {
            // a held step must not stay open in the stream
            let _ = model.feedback_discard();
        }
        let want = self.plen + self.generated - 1;
        if st.len > want {
            let t = st.truncate(want, &*model.backend);
            if r.is_ok() {
                t?;
            }
        }
        r
    }

    fn feedback_loop(&mut self, model: &Model, st: &mut SequenceState) -> Result<()> {
        use crate::model::feedback::{Feed, RING, UNREAD};
        let (tok, _) = self.plain_input();
        // the head of every remaining step ([`Seq::feedback_ok`]: it no longer changes); a device-sampled request writes the
        // keys of every token it may still sample now, before any step is in flight (positions st.len + 1 ..)
        let head = self.head_mode(self.generated + 1);
        if let HeadMode::LastGumbel(h) = head {
            model.gumbel_prepare(h, st.len + 1, self.max_new.saturating_sub(self.generated) + 1)?;
        }
        let mut cur = model.feedback_step(st, Feed::Host(tok), RING[0], false, head)?;
        loop {
            crate::hostprof::iter_begin();
            let t_iter = std::time::Instant::now();
            // `cur` samples token generated + 1; unless max_tokens ends the request there, feed it on to the next step
            // before reading it (its start queued behind `cur`, the rest held until the token says it is needed)
            let next = if self.generated + 1 < self.max_new {
                let out = if cur.slot == RING[0] { RING[1] } else { RING[0] };
                // the encode of the next step (held after its first dispatches); `sync` below is not inside it
                let _s = crate::hostprof::span(crate::hostprof::Cat::Launch);
                Some(model.feedback_step(st, Feed::Slot(cur.slot), out, true, head)?)
            } else {
                None
            };
            let tok = model.feedback_read(cur)?;
            crate::hostprof::decoded(1);
            if next.is_some() {
                // the next step was committed with the token unread: it sits at position plen + generated
                let i = self.plen + self.generated;
                debug_assert_eq!(st.tokens.get(i), Some(&UNREAD));
                st.tokens[i] = tok;
            }
            self.tok = tok;
            let done = {
                let _t = crate::hostprof::span(crate::hostprof::Cat::OnToken);
                self.on_token()?
            };
            if done {
                if next.is_some() {
                    // the stop came one step late: drop the held rest of the step (the caller rolls its position back)
                    model.feedback_discard()?;
                }
                crate::hostprof::iter_end(t_iter.elapsed().as_nanos());
                return Ok(());
            }
            cur = match next {
                Some(p) => {
                    crate::hostprof::mark_launch_begin();
                    model.feedback_release(p)?
                }
                // not reached (on_token ends the request at max_new); stay correct anyway
                None => model.feedback_step(st, Feed::Host(self.tok), RING[0], false, head)?,
            };
            crate::hostprof::iter_end(t_iter.elapsed().as_nanos());
        }
    }

    /// Roll the KV back, release held-back text and report. Call once [`Seq::on_token`] returned true.
    pub(crate) fn finish(mut self, model: &Model, st: &mut SequenceState) -> Result<Outcome> {
        let mut reason = self.reason.expect("finish before the sequence ended");
        if self.copy.is_some() && matches!(crate::spec::copy_probe_from_env(), Some((_, crate::spec::ProbeKind::Accept(_)))) {
            // lane postchain: the reference text of probe kind `a`
            crate::spec::probe_ref_set(&self.ctx);
        }
        if let Some(a) = self.auto.as_ref().filter(|a| a.params().log) {
            eprintln!("spec auto: {} tokens, {}", self.generated, a.summary());
        }
        if self.spec_on {
            // A stop inside an accepted run leaves KV rows of tokens that were never emitted: roll back to what sequential
            // decode holds at this point (every emitted token but the last fed), so a following request reuses the same
            // prefix and prefills the same chunks.
            let want = self.plen + self.generated - 1;
            if crate::spec::trace_enabled() && (!self.pending.is_empty() || st.len > want) {
                eprintln!(
                    "spec: finished at token {} with {} verified tokens unemitted; KV {} -> {want}",
                    self.generated,
                    self.pending.len(),
                    st.len
                );
            }
            if st.len > want {
                spec_cut(model, st, want)?;
            }
        }
        if reason != FinishReason::Cancelled && !self.string_stop {
            // release anything still held back: partial UTF-8 and possible stop-string prefixes
            let mut tail = String::new();
            if let Ok(t) = self.dec.flush(&*self.codec) {
                let (rel, hit) = self.stops.push(&t);
                tail.push_str(&rel);
                if hit {
                    self.string_stop = true;
                    reason = FinishReason::Stop;
                }
            }
            if !self.string_stop {
                tail.push_str(&self.stops.flush());
            }
            if !tail.is_empty() {
                let _ = self.tx.send(GenEvent::Token { id: self.last_id, text: tail });
            }
        }
        Ok(Outcome {
            reason,
            stop_sequence: if self.string_stop { self.stops.matched().map(String::from) } else { None },
            prompt_tokens: self.plen,
            completion_tokens: self.generated,
            cached_tokens: self.cached,
            prefill: self.prefill,
            decode: self.t_dec.elapsed(),
        })
    }
}

/// Single-sequence driver: prefill, then one token at a time until the sequence ends.
/// `generated` receives the number of tokens generated before a failure (left at 0 on success).
fn generate_one(
    sh: &Shared,
    g: &mut Inner,
    req: GenRequest,
    tx: Sender<GenEvent>,
    generated: &mut usize,
) -> Result<Outcome> {
    let Inner { model, state: st } = g;
    if req.cancel.as_ref().is_some_and(|c| c.load(Ordering::Relaxed)) {
        // cancelled while queued: answered before `Seq::new` cuts the cache back to this prompt's prefix, which would
        // throw away what the conversation before it left (its next turn would prefill from scratch)
        return Ok(queued_outcome(req.prompt.len(), FinishReason::Cancelled));
    }
    let mut seq = Seq::new(sh, model, st, req, tx)?;
    let r = run_seq(&mut seq, model, st);
    // the entries this request captured on the device stay there until `run_job` has sent the client its `Done` (or
    // `Error`): `settle_after_done` moves them to their tier then, so their device-to-host copies stall neither decode
    // nor the reply
    match r {
        Ok(Some(o)) => Ok(o),
        Ok(None) => {
            let n = seq.generated;
            let res = seq.finish(model, st);
            if res.is_err() {
                *generated = n;
            }
            res
        }
        Err(e) => {
            *generated = seq.generated;
            Err(e)
        }
    }
}

/// Prefill and decode until the request stops: `Some` when it finished during prefill, `None` when it is ready for
/// [`Seq::finish`].
fn run_seq(seq: &mut Seq, model: &mut Model, st: &mut SequenceState) -> Result<Option<Outcome>> {
    loop {
        match seq.prefill_step(model, st)? {
            PrefillStep::Chunk => {}
            PrefillStep::Started => break,
            PrefillStep::Finished(o) => return Ok(Some(o)),
        }
    }
    // this loop alone runs on the model between the sequence's steps
    seq.pipe_solo = true;
    let r = run_decode(seq, model, st);
    crate::hostprof::flush();
    r.map(|_| None)
}

/// The decode loop of [`run_seq`]; with `INTARSIA_HOST_PROFILE=1` one host-profile iteration per step (`hostprof`).
fn run_decode(seq: &mut Seq, model: &mut Model, st: &mut SequenceState) -> Result<()> {
    // one iteration per plain step or spec cycle: the passes that only emit a verified token stay in the open one
    let mut open: Option<std::time::Instant> = None;
    loop {
        let t_iter = *open.get_or_insert_with(|| {
            crate::hostprof::iter_begin();
            std::time::Instant::now()
        });
        let done = {
            let _t = crate::hostprof::span(crate::hostprof::Cat::OnToken);
            seq.on_token()?
        };
        if done {
            break;
        }
        if seq.feedback_ok(model, st) {
            seq.run_feedback(model, st)?;
            break;
        }
        seq.advance(model, st)?;
        if crate::hostprof::pending() {
            crate::hostprof::iter_end(t_iter.elapsed().as_nanos());
            open = None;
        }
    }
    Ok(())
}

#[cfg(test)]
mod store_macro_tests {
    use super::*;

    /// A store request's schedule over `prompt` with `<|im_start|>` = 1 and `\n` = 2 as the boundary and header-end ids.
    fn seq_store(prompt: &[u32], chunk: usize) -> SeqStore {
        let store = crate::prefix_store::PrefixStore::new(crate::prefix_store::PrefixStoreConfig::default(), &[], "store-macro-test").unwrap();
        let pol = StorePolicy {
            store: Arc::new(Mutex::new(store)),
            boundary_ids: vec![1],
            header_end_ids: vec![2],
            cut_roles: Vec::new(),
            chunk_invariant: false,
            min_tokens: 32,
            grid_tokens: 2048,
        };
        SeqStore::new(pol, prompt, true, chunk)
    }

    /// The chunk ends of the store's schedule over the whole prompt (what a one-chunk-at-a-time run cuts).
    fn plain_ends(ps: &SeqStore, plen: usize) -> Vec<usize> {
        let (mut pos, mut out) = (0, Vec::new());
        while pos < plen {
            pos = SeqStore::chunk_end(&ps.boundaries, pos, (plen - pos).min(ps.chunk), ps.chunk);
            out.push(pos);
        }
        out
    }

    /// `macro_len` steps cover whole chunks of the store schedule, stop at a message cut so that the store still captures there,
    /// and never take the prompt's last chunk: following macro steps (then single chunks) reproduces the schedule's chunk ends.
    #[test]
    fn macro_len_follows_the_store_schedule() {
        // a single message: 0 start, body, then `<|im_start|> assistant \n` + a short tail (the cuts of a thinking-off prompt)
        let mut prompt = vec![1u32, 5, 2];
        prompt.extend(std::iter::repeat(7).take(20_000));
        prompt.extend([1, 9, 2, 3, 3, 3]);
        let ps = seq_store(&prompt, 2048);
        let plen = prompt.len();
        let ends = plain_ends(&ps, plen);
        // walk it the way the scheduler does: a macro step when there is one, else the schedule's next chunk
        let (mut pos, mut walked, mut steps) = (0, Vec::new(), Vec::new());
        while pos < plen {
            let n = ps.macro_len(pos, plen, 8192).unwrap_or_else(|| SeqStore::chunk_end(&ps.boundaries, pos, (plen - pos).min(2048), 2048) - pos);
            assert!(pos + n <= plen);
            steps.push(n);
            // the chunk ends inside the step are the schedule's
            let mut p = pos;
            while p < pos + n {
                p = SeqStore::chunk_end(&ps.boundaries, p, (pos + n - p).min(2048), 2048);
                walked.push(p);
            }
            pos += n;
        }
        assert_eq!(walked, ends, "the steps cover exactly the schedule's chunks");
        assert!(steps.iter().any(|&n| n == 8192), "a long single-message body takes full 4-chunk steps: {steps:?}");
        assert!(steps.iter().all(|&n| n <= 8192), "{steps:?}");
        // never the last chunk: no step reaches the end of the prompt unless it is a single schedule chunk
        let big: Vec<usize> = steps.iter().copied().filter(|&n| n > 2048).collect();
        let mut at = 0;
        for &n in &steps {
            if n > 2048 {
                assert!(at + n < plen, "a macro step took the prompt's last chunk");
            }
            at += n;
        }
        assert!(!big.is_empty());
    }

    #[test]
    fn macro_len_is_none_without_two_whole_chunks() {
        // a 5000-token prompt with no cut: chunk ends 2048, 4096, then the 904-row last chunk (whole, with the head)
        let ps = seq_store(&vec![7u32; 5000], 2048);
        assert_eq!(ps.macro_len(0, 5000, 8192), Some(4096));
        assert_eq!(ps.macro_len(0, 5000, 2048), None, "a one-chunk cap is the plain schedule");
        assert_eq!(ps.macro_len(4096, 5000, 8192), None, "the last chunk is never a macro step");
        assert_eq!(ps.macro_len(0, 4096, 8192), None, "the second of two chunks is the last: one chunk is left");
    }

    /// A message cut inside the span ends the step before it; a cut exactly at a chunk end ends the step there (the store captures at
    /// cuts, so none is skipped).
    #[test]
    fn macro_len_stops_at_message_cuts() {
        let mut prompt = vec![7u32; 12_000];
        prompt[3000] = 1; // a message start (only the second start is a cut)
        prompt[3001] = 2; // its header end: a cut at 3002
        let ps = seq_store(&prompt, 2048);
        assert_eq!(ps.boundaries, vec![3002]);
        // 0..2048 is a plain chunk, 2048..3002 is cut short: one whole chunk before the cut, so no step
        assert_eq!(ps.macro_len(0, 12_000, 8192), None);
        // after the cut the schedule is plain again: a full 4-chunk step
        assert_eq!(ps.macro_len(3002, 12_000, 8192), Some(8192));
        // a cut exactly at a chunk end (4096): the step takes the two chunks and stops there
        let mut prompt = vec![7u32; 12_000];
        prompt[100] = 1;
        prompt[4096] = 1; // the second message start: a cut at 4096
        let ps = seq_store(&prompt, 2048);
        assert_eq!(ps.boundaries, vec![4096]);
        assert_eq!(ps.macro_len(0, 12_000, 8192), Some(4096));
        // 4096..12000 holds three whole chunks and the 1760-row last chunk, which stays out
        assert_eq!(ps.macro_len(4096, 12_000, 8192), Some(3 * 2048));
    }
}

/// Lane ink-hostgap: which requests the device sampler takes (`HeadMode::LastGumbel`), and that every other one keeps the host
/// path. No environment change: the switch is passed in (`gumbel_head_for`) or forced on the `Seq`.
#[cfg(test)]
mod gumbel_tests {
    use super::*;
    use crate::model::HeadMode;

    struct NoCodec;
    impl TextCodec for NoCodec {
        fn encode(&self, _: &str, _: bool) -> Result<Vec<u32>> {
            Ok(vec![])
        }
        fn decode(&self, _: &[u32], _: bool) -> Result<String> {
            Ok(String::new())
        }
        fn apply_chat_template(&self, _: &[Value], _: &ChatOpts) -> Result<String> {
            Ok(String::new())
        }
        fn has_chat_template(&self) -> bool {
            false
        }
    }

    fn seq(req: GenRequest, on: bool) -> Seq {
        let tel = Arc::new(Telemetry::new());
        let env = SeqEnv { codec: Arc::new(NoCodec), telemetry: tel, eos: vec![7], spec: Default::default() };
        let (tx, _rx) = std::sync::mpsc::channel();
        let mut s = Seq::build(&env, req.clone(), tx, 0, false);
        s.gumbel = gumbel_head_for(&req, on);
        s
    }

    fn plain() -> GenRequest {
        GenRequest { prompt: vec![1, 2, 3], max_tokens: 8, temperature: 1.0, top_p: 1.0, top_k: 0, seed: Some(5), ..Default::default() }
    }

    #[test]
    fn a_plain_temperature_request_draws_on_the_device() {
        for t in [0.7f32, 1.0, 1.3] {
            let s = seq(GenRequest { temperature: t, ..plain() }, true);
            assert_eq!(s.head_mode(1), HeadMode::LastGumbel(GumbelHead::new(5, t)), "T {t}");
        }
        // the switch off (the default) keeps the host sampler
        assert_eq!(seq(plain(), false).head_mode(1), HeadMode::LastLogits);
        // a model without the sampler (CUDA, HIP, tensor parallel) too
        let mut s = seq(plain(), true);
        s.gate_gumbel(false);
        assert_eq!(s.head_mode(1), HeadMode::LastLogits);
        // greedy stays the argmax
        assert_eq!(seq(GenRequest { temperature: 0.0, ..plain() }, true).head_mode(1), HeadMode::LastArgmax);
    }

    #[test]
    fn rows_that_need_the_logits_keep_the_host_path() {
        // top-k, top-p
        assert_eq!(seq(GenRequest { top_k: 20, ..plain() }, true).head_mode(1), HeadMode::LastLogits);
        assert_eq!(seq(GenRequest { top_p: 0.95, ..plain() }, true).head_mode(1), HeadMode::LastLogits);
        // logprobs / top_logprobs: the server sets `trace_logits`
        let trace = Some(Arc::new(Mutex::new(Vec::new())));
        assert_eq!(seq(GenRequest { trace_logits: trace, ..plain() }, true).head_mode(1), HeadMode::LastLogits);
        // the min_tokens mask on stop ids: host rows up to min_tokens, device draws after
        let s = seq(GenRequest { min_tokens: 2, ..plain() }, true);
        assert_eq!((s.head_mode(1), s.head_mode(2)), (HeadMode::LastLogits, HeadMode::LastLogits));
        assert!(matches!(s.head_mode(3), HeadMode::LastGumbel(_)));
        // sampled speculation reads the rows on the host
        let mut s = seq(plain(), true);
        s.spec_on = true;
        assert_eq!(s.head_mode(1), HeadMode::LastLogits);
    }

    #[test]
    fn a_request_without_a_seed_gets_its_own() {
        let a = gumbel_head_for(&GenRequest { seed: None, ..plain() }, true).unwrap();
        let b = gumbel_head_for(&GenRequest { seed: None, ..plain() }, true).unwrap();
        assert_ne!(a.seed, b.seed);
        assert_eq!(gumbel_head_for(&plain(), true).unwrap().seed, 5);
    }
}
