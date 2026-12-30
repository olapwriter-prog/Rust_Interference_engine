//! High-level engine API: load a model, run prompts with streaming output, chat with
//! automatic KV-cache reuse across turns, benchmark.

use crate::chat::{ChatTemplate, Message};
use crate::cpu::CpuTopology;
use crate::error::{bail, Error, Result};
use crate::gguf::GgufFile;
use crate::lora::{active_adapter_path, LayerLoraTrace, LoraAdapter, LoraBundle, LoraCandidateScore, LoraEngagementTrace, LoraSelection};
use crate::model::cpu::{CpuBackend, KvType};
use crate::model::{Backend, Model};
use crate::rl::{AdapterConfig, CorrectionExperts, Step};
use crate::sampler::{Sampler, SamplerParams};
use crate::threadpool::{PoolConfig, ThreadPool};
use crate::tokenizer::{Tokenizer, Utf8Stream};
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

/// When to repack low-bit weights in RAM (see [`Model::repack_low_bit`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Repack {
    /// If the copy takes at most half of the available RAM.
    #[default]
    Auto,
    On,
    Off,
}

impl Repack {
    pub fn parse(s: &str) -> Option<Self> {
        Some(match s {
            "auto" => Repack::Auto,
            "on" => Repack::On,
            "off" => Repack::Off,
            _ => return None,
        })
    }
}

#[derive(Debug, Clone)]
pub struct EngineConfig {
    /// Worker threads for everything. Default: every core for prompts, and for generation
    /// the count found fastest during the first tokens (see [`ThreadPool::decode`]).
    pub n_threads: Option<usize>,
    /// Threads for prompt processing only (default: `n_threads`, or every useful core).
    pub n_threads_batch: Option<usize>,
    /// Context window (KV cache size). Default 4096; capped at the model's training context.
    pub n_ctx: usize,
    /// Max tokens per forward pass during prompt processing.
    pub n_batch: usize,
    /// Pin worker threads to performance cores (Linux/Android).
    pub pin_threads: bool,
    /// Idle spin time of workers before sleeping.
    pub spin: Duration,
    /// mlock() the weights (avoids page-out on memory pressure; may need permissions).
    pub mlock: bool,
    /// KV-cache storage format (Q8_0 roughly halves KV memory).
    pub kv_type: KvType,
    /// Stream layers from flash (for models larger than free RAM), see
    /// [`CpuBackend::set_streaming`].
    pub stream_layers: bool,
    /// Stream the routed experts of MoE models from storage into a RAM expert cache
    /// (TokenWing-style), see [`CpuBackend::set_expert_streaming`].
    pub stream_experts: Option<crate::stream::StreamConfig>,
    /// Prompt batch while streaming experts: each layer's experts are read about once per
    /// batch, so long prompts run layer by layer over large batches.
    pub stream_batch: usize,
    /// Run layers `first..=last` this many times in a row instead of once (see
    /// [`CpuBackend::set_layer_order`]). Helps few models: measure with `rie layers`.
    pub repeat_layers: Option<(usize, usize, usize)>,
    /// Trade RAM for speed on IQ1/IQ2/IQ3/Q3_K models, without changing any result.
    pub repack: Repack,
}

impl EngineConfig {
    /// Whether the model file should be opened for streaming (no read-ahead of the whole file).
    pub fn streaming(&self) -> bool {
        self.stream_layers || self.stream_experts.is_some()
    }

    /// Max tokens per forward pass for these settings.
    pub fn batch(&self) -> usize {
        if self.stream_experts.is_some() {
            self.n_batch.max(self.stream_batch)
        } else {
            self.n_batch
        }
    }

    /// Prepare a freshly loaded model for the CPU backend: lock or repack its weights.
    pub fn prepare_model(&self, model: &mut Arc<Model>) {
        if self.mlock {
            model.gguf.lock_in_memory();
        }
        // streamed weights must stay file-backed
        let Some(m) = Arc::get_mut(model).filter(|_| !self.streaming() && self.repack != Repack::Off) else { return };
        let need = m.repack_bytes() as u64;
        let room = crate::sysio::mem_info().map_or(0, |i| i.available / 2);
        if need > 0 && (self.repack == Repack::On || need <= room) {
            let t0 = Instant::now();
            m.repack_low_bit();
            eprintln!("rie: repacked low-bit weights for speed: {:.2} GB RAM, {:.2}s", need as f64 / 1e9, t0.elapsed().as_secs_f64());
        }
    }

    /// Layer order for `n` layers with [`EngineConfig::repeat_layers`] applied.
    pub fn layer_order(&self, n: usize) -> Vec<usize> {
        let Some((a, b, times)) = self.repeat_layers else { return (0..n).collect() };
        let block = (0..times.max(1)).flat_map(|_| a..=b);
        (0..a).chain(block).chain(b + 1..n).collect()
    }

    /// Apply the streaming settings to a CPU backend (expert streaming falls back to layer
    /// streaming, with one line on stderr, for models without MoE layers).
    pub fn apply_streaming(&self, backend: &mut CpuBackend) {
        backend.set_streaming(self.stream_layers);
        if let Some(sc) = &self.stream_experts {
            match backend.set_expert_streaming(sc.clone()) {
                Ok(()) => {
                    if let Some(s) = backend.stream_stats() {
                        eprintln!(
                            "rie: streaming experts from storage: {} slots, {} reads, {} I/O threads, lookahead {}",
                            s.slots,
                            if s.direct { "direct" } else { "cached (the file system refused direct reads)" },
                            sc.io_threads,
                            sc.lookahead
                        );
                    }
                }
                Err(e) => {
                    eprintln!("rie: expert streaming unavailable ({e}); streaming layers instead");
                    backend.set_streaming(true);
                }
            }
        }
    }
}

impl Default for EngineConfig {
    fn default() -> Self {
        EngineConfig {
            n_threads: None,
            n_threads_batch: None,
            n_ctx: 4096,
            n_batch: 64,
            pin_threads: true,
            spin: Duration::from_micros(300),
            mlock: false,
            kv_type: KvType::F16,
            stream_layers: false,
            stream_experts: None,
            stream_batch: 256,
            repeat_layers: None,
            repack: Repack::Auto,
        }
    }
}

#[derive(Debug, Clone)]
pub struct GenerateParams {
    pub max_tokens: usize,
    pub sampler: SamplerParams,
    pub stop_strings: Vec<String>,
    /// Map literal special-token text in the prompt (e.g. `<|im_start|>`) to token ids.
    pub parse_special: bool,
    /// Emit control tokens in the output text.
    pub show_special: bool,
    /// When the context window fills up during generation, drop the oldest half of the
    /// tokens after the first `n_keep` and continue (instead of stopping).
    pub context_shift: bool,
    /// Tokens at the start of the context that are never discarded (BOS is always kept).
    pub n_keep: usize,
    /// Keep generating through end-of-sequence tokens (benchmarks, tests).
    pub ignore_eos: bool,
}

impl Default for GenerateParams {
    fn default() -> Self {
        GenerateParams {
            max_tokens: 512,
            sampler: SamplerParams::default(),
            stop_strings: Vec::new(),
            parse_special: true,
            show_special: false,
            context_shift: true,
            n_keep: 0,
            ignore_eos: false,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StopReason {
    EndOfSequence,
    MaxTokens,
    StopString,
    ContextFull,
    Cancelled,
    /// The [`TokenFilter`] ended generation (e.g. a complete tool call was produced).
    Filter,
}

#[derive(Debug, Clone)]
pub struct GenerationStats {
    pub prompt_tokens: usize,
    /// Prompt tokens served from the KV cache (prefix shared with the previous request).
    pub reused_tokens: usize,
    pub generated_tokens: usize,
    pub prompt_time: Duration,
    pub gen_time: Duration,
    pub stop: StopReason,
}

impl GenerationStats {
    pub fn prompt_tps(&self) -> f64 {
        let n = self.prompt_tokens - self.reused_tokens;
        if self.prompt_time.is_zero() {
            0.0
        } else {
            n as f64 / self.prompt_time.as_secs_f64()
        }
    }
    pub fn gen_tps(&self) -> f64 {
        if self.gen_time.is_zero() {
            0.0
        } else {
            self.generated_tokens as f64 / self.gen_time.as_secs_f64()
        }
    }
}

#[derive(Debug, Clone)]
pub struct BenchResult {
    pub n_prompt: usize,
    pub n_gen: usize,
    pub prompt_tps: f64,
    pub gen_tps: f64,
}

/// Per-token control over generation (grammar-constrained decoding, tool-call detection).
pub trait TokenFilter {
    /// Is the next token constrained?
    fn active(&self) -> bool;
    /// May token `id` (whose output bytes are `bytes`) come next? Only called when active.
    fn allows(&self, id: u32, bytes: &[u8]) -> bool;
    /// Observe the chosen token. Return `true` to stop generating now.
    fn accept(&mut self, id: u32, bytes: &[u8]) -> bool;
}

/// No constraint.
pub struct Unconstrained;
impl TokenFilter for Unconstrained {
    fn active(&self) -> bool {
        false
    }
    fn allows(&self, _: u32, _: &[u8]) -> bool {
        true
    }
    fn accept(&mut self, _: u32, _: &[u8]) -> bool {
        false
    }
}

pub struct Engine {
    pub model: Arc<Model>,
    pub tokenizer: Arc<Tokenizer>,
    backend: Box<dyn Backend>,
    /// Online-learning correction experts (see [`crate::rl`]).
    pub adapter: Option<CorrectionExperts>,
    /// Steps of the most recent generation (recorded when an adapter is enabled).
    trajectory: Vec<Step>,
    /// Tokens whose K/V are currently in the cache, in order.
    cached: Vec<u32>,
    logits: Vec<f32>,
    /// Routed LoRA-MoE bundle (`router.json` + `experts/*/adapter.gguf`).
    lora_bundle: Option<Arc<LoraBundle>>,
    /// Currently attached single LoRA adapter (or chosen bundle expert) for introspection.
    active_lora: Option<Arc<LoraAdapter>>,
    /// Expert name currently active when routing through `lora_bundle` (`Some("")` = base fallback).
    active_expert: Option<String>,
    last_route_group: Option<String>,
    last_route_similarity: f32,
    last_route_scores: Vec<LoraCandidateScore>,
    pub template: ChatTemplate,
}

/// Load the GGUF file, model weights and tokenizer.
pub fn load_model(path: impl AsRef<Path>) -> Result<(Arc<Model>, Arc<Tokenizer>)> {
    let gguf = Arc::new(GgufFile::open(path)?);
    load_model_from(gguf)
}

/// Like [`load_model`] without reading the whole file ahead (for streaming).
pub fn load_model_streaming(path: impl AsRef<Path>) -> Result<(Arc<Model>, Arc<Tokenizer>)> {
    let gguf = Arc::new(GgufFile::open_streaming(path)?);
    load_model_from(gguf)
}

pub fn load_model_from(gguf: Arc<GgufFile>) -> Result<(Arc<Model>, Arc<Tokenizer>)> {
    let tokenizer = Arc::new(Tokenizer::from_gguf(&gguf)?);
    let model = Arc::new(Model::load(gguf)?);
    Ok((model, tokenizer))
}

/// Create the shared worker pool according to `cfg` and the detected SoC topology.
pub fn make_pool(cfg: &EngineConfig) -> Arc<ThreadPool> {
    let topo = CpuTopology::detect();
    let decode = cfg.n_threads.unwrap_or_else(|| topo.recommended_threads()).max(1);
    let batch = cfg.n_threads_batch.or(cfg.n_threads).unwrap_or_else(|| topo.batch_threads()).max(1);
    // Workers beyond both counts only run if tuning finds that generation gains from them:
    // on x86 the second hardware thread of a core can help.
    let spare = if cfg!(target_arch = "x86_64") && cfg.n_threads.is_none() { topo.n_logical } else { 1 };
    let n_threads = decode.max(batch).max(spare);
    let mut cores = Vec::new();
    if cfg.pin_threads && topo.can_pin() {
        let perf = topo.performance_cores();
        cores = if n_threads <= perf.len() { perf } else { (0..topo.n_logical).collect() };
        crate::cpu::pin_current_thread(&cores);
    }
    crate::cpu::boost_current_thread();
    let pool = ThreadPool::new(PoolConfig { n_threads, cores, spin: cfg.spin });
    pool.set_batch_threads(batch);
    // time spent waiting for storage says nothing about threads
    pool.set_decode_threads(decode, cfg.n_threads.is_none() && !cfg.streaming());
    Arc::new(pool)
}

impl Engine {
    /// Load a GGUF model on the CPU backend.
    pub fn load(path: impl AsRef<Path>, cfg: EngineConfig) -> Result<Self> {
        let path = path.as_ref();
        let (mut model, tokenizer) = if cfg.streaming() { load_model_streaming(path)? } else { load_model(path)? };
        cfg.prepare_model(&mut model);
        let n_ctx = cfg.n_ctx.min(model.cfg.ctx_train).max(16);
        let pool = make_pool(&cfg);
        let mut backend = CpuBackend::with_kv_type(model.clone(), pool, n_ctx, cfg.batch(), cfg.kv_type);
        cfg.apply_streaming(&mut backend);
        if cfg.repeat_layers.is_some() {
            backend.set_layer_order(&cfg.layer_order(model.layers.len()))?;
        }
        let mut eng = Self::with_backend(model, tokenizer, Box::new(backend));
        if let Some(lora_path) = active_adapter_path(path) {
            let sel = LoraSelection::load(&lora_path, eng.model.cfg.n_layer)?;
            eng.set_lora_selection(Some(sel))?;
        }
        Ok(eng)
    }

    pub fn with_backend(model: Arc<Model>, tokenizer: Arc<Tokenizer>, backend: Box<dyn Backend>) -> Self {
        let template = ChatTemplate::detect(&tokenizer);
        let n_vocab = model.cfg.n_vocab;
        Engine {
            model,
            tokenizer,
            backend,
            adapter: None,
            trajectory: Vec::new(),
            cached: Vec::new(),
            logits: vec![0.0; n_vocab],
            lora_bundle: None,
            active_lora: None,
            active_expert: None,
            last_route_group: None,
            last_route_similarity: 0.0,
            last_route_scores: Vec::new(),
            template,
        }
    }

    pub fn backend_name(&self) -> String {
        self.backend.name()
    }
    pub fn n_ctx(&self) -> usize {
        self.backend.n_ctx()
    }
    /// Counters of the expert cache when the backend streams experts from storage.
    pub fn stream_stats(&self) -> Option<crate::stream::StreamStats> {
        self.backend.stream_stats()
    }

    pub fn n_cached(&self) -> usize {
        self.cached.len()
    }

    /// Change the order the model's layers run in and forget the conversation.
    pub fn set_layer_order(&mut self, order: &[usize]) -> Result<()> {
        self.reset();
        self.backend.set_layer_order(order)
    }

    /// Forget the conversation (the KV cache is simply overwritten later).
    pub fn reset(&mut self) {
        self.cached.clear();
    }

    /// Attach or clear a LoRA adapter (`adapter.gguf`) and clear cached state.
    pub fn set_lora(&mut self, lora: Option<Arc<LoraAdapter>>) -> Result<()> {
        self.lora_bundle = None;
        self.active_lora = lora.clone();
        self.active_expert = None;
        self.last_route_group = None;
        self.last_route_similarity = 0.0;
        self.last_route_scores.clear();
        self.backend.set_lora(lora)?;
        self.reset();
        Ok(())
    }

    /// Attach either a single LoRA adapter or a `router.json`-routed LoRA-MoE bundle.
    pub fn set_lora_selection(&mut self, sel: Option<LoraSelection>) -> Result<()> {
        match sel {
            None => self.set_lora(None),
            Some(LoraSelection::Single(a)) => self.set_lora(Some(a)),
            Some(LoraSelection::Bundle(b)) => {
                self.lora_bundle = Some(b);
                self.active_lora = None;
                self.active_expert = None;
                self.last_route_group = None;
                self.last_route_similarity = 0.0;
                self.last_route_scores.clear();
                self.backend.set_lora(None)?;
                self.reset();
                Ok(())
            }
        }
    }

    /// Expert name currently selected by the attached LoRA-MoE bundle (if any).
    pub fn active_lora_expert(&self) -> Option<&str> {
        self.active_expert.as_deref().filter(|s| !s.is_empty())
    }

    /// Detailed trace of which expert, layers, and projections were engaged on the active prompt.
    pub fn engagement_trace(&self) -> LoraEngagementTrace {
        let mode = if self.lora_bundle.is_some() {
            "bundle"
        } else if self.active_lora.is_some() {
            "single"
        } else {
            "base"
        };
        let (rank, alpha, scale, adapted_layers) = match &self.active_lora {
            Some(a) => (a.rank, a.alpha, a.scale, a.layer_traces()),
            None => (0, 0.0, 0.0, Vec::new()),
        };
        let selected_expert = self.active_lora_expert().map(str::to_string);
        let used_fallback = if let Some(b) = &self.lora_bundle {
            self.last_route_group.is_none() || selected_expert.as_deref() == b.router.fallback.as_deref()
        } else {
            false
        };
        LoraEngagementTrace {
            mode,
            selected_expert,
            selected_group: self.last_route_group.clone(),
            similarity: self.last_route_similarity,
            used_fallback,
            rank,
            alpha,
            scale,
            adapted_layers,
            candidate_scores: self.last_route_scores.clone(),
        }
    }

    /// Static ledger of every loaded LoRA expert and which layers/projections each was trained on.
    pub fn lora_ledger(&self) -> std::collections::BTreeMap<String, Vec<LayerLoraTrace>> {
        if let Some(b) = &self.lora_bundle {
            return b.summary_ledger();
        }
        let mut out = std::collections::BTreeMap::new();
        if let Some(a) = &self.active_lora {
            out.insert("single".into(), a.layer_traces());
        }
        out
    }

    pub fn tokenize(&self, text: &str, add_special: bool, parse_special: bool) -> Vec<u32> {
        self.tokenizer.encode(text, add_special, parse_special)
    }

    /// Make the KV cache hold exactly `tokens`, reusing the longest common prefix with the
    /// current cache, and leave the logits of the last token in `self.logits`.
    /// Returns the number of reused tokens.
    pub fn eval_tokens(&mut self, tokens: &[u32]) -> Result<usize> {
        if tokens.is_empty() {
            bail!(Runtime, "empty prompt");
        }
        if tokens.len() > self.backend.n_ctx() {
            bail!(Runtime, "prompt of {} tokens exceeds context window of {}", tokens.len(), self.backend.n_ctx());
        }
        let mut common = self.cached.iter().zip(tokens).take_while(|(a, b)| a == b).count();
        // Route fresh prompts when using a LoRA-MoE bundle (skip re-routing mid-generation decode).
        if let Some(bundle) = &self.lora_bundle {
            if self.active_expert.is_none() || common < self.cached.len() {
                let (route, scores, adapter) = bundle.route_adapter_scored(tokens);
                let tag = route.expert.unwrap_or_default();
                self.last_route_group = route.group.and_then(|g| bundle.router.names.get(g).cloned());
                self.last_route_similarity = route.similarity;
                self.last_route_scores = scores;
                if self.active_expert.as_deref() != Some(tag.as_str()) {
                    self.active_lora = adapter.clone();
                    self.backend.set_lora(adapter)?;
                    self.active_expert = Some(tag);
                    common = 0;
                }
            }
        }
        // Recurrent state (DeltaNet, Inkling 2 convolutions) cannot roll back: on any prefix mismatch start over.
        let recurrent = self.model.is_recurrent();
        if recurrent && common < self.cached.len() {
            common = 0;
        }
        // We need logits for the last token, so always re-evaluate at least one token. A
        // recurrent state already contains that token, so it is rebuilt from the start.
        if common == tokens.len() {
            common = if recurrent { 0 } else { common - 1 };
        }
        self.cached.truncate(common);
        let nb = self.backend.max_batch();
        let mut pos = common;
        while pos < tokens.len() {
            let end = (pos + nb).min(tokens.len());
            self.backend.forward(&tokens[pos..end], pos, false, &mut self.logits)?;
            self.cached.extend_from_slice(&tokens[pos..end]);
            pos = end;
        }
        Ok(common)
    }

    /// Logits of the last evaluated token.
    pub fn logits(&self) -> &[f32] {
        &self.logits
    }

    // ---- online learning ----

    /// Enable the correction-expert adapter (no effect on outputs until feedback arrives).
    /// Requires a backend that exposes hidden states (the CPU backend).
    pub fn enable_adapter(&mut self, cfg: AdapterConfig) -> Result<()> {
        self.check_hidden()?;
        self.adapter = Some(CorrectionExperts::new(self.model.cfg.n_embd, self.model.cfg.n_vocab, cfg));
        Ok(())
    }

    /// Load a saved adapter (or create a fresh one if the file does not exist).
    pub fn load_adapter(&mut self, path: &std::path::Path, cfg: AdapterConfig) -> Result<()> {
        self.check_hidden()?;
        let a = if path.exists() {
            CorrectionExperts::load(path, cfg)?
        } else {
            CorrectionExperts::new(self.model.cfg.n_embd, self.model.cfg.n_vocab, cfg)
        };
        if a.n_embd() != self.model.cfg.n_embd {
            bail!(Runtime, "adapter was trained for a different model (n_embd {} vs {})", a.n_embd(), self.model.cfg.n_embd);
        }
        self.adapter = Some(a);
        Ok(())
    }

    fn check_hidden(&mut self) -> Result<()> {
        if self.backend.hidden().is_none() {
            // run one token to populate hidden states and verify support
            let bos = self.tokenizer.bos.unwrap_or(0);
            self.cached.clear();
            self.eval_tokens(&[bos])?;
            self.cached.clear();
            if self.backend.hidden().is_none() {
                bail!(
                    Unsupported,
                    "the {} backend does not expose hidden states; online learning needs the CPU backend",
                    self.backend.name()
                );
            }
        }
        Ok(())
    }

    /// Steps recorded during the last generation (empty without an adapter).
    pub fn take_trajectory(&mut self) -> Vec<Step> {
        std::mem::take(&mut self.trajectory)
    }

    /// Teacher-force `continuation` after `prompt` and return one learning step per
    /// continuation token (the policy's view when it should have produced that token).
    pub fn teacher_force(&mut self, prompt: &[u32], continuation: &[u32]) -> Result<Vec<Step>> {
        let top_m = self.adapter.as_ref().map(|a| a.cfg.top_m).unwrap_or(32);
        let e = self.model.cfg.n_embd;
        let nv = self.model.cfg.n_vocab;
        if continuation.is_empty() {
            return Ok(Vec::new());
        }
        if prompt.len() + continuation.len() > self.backend.n_ctx() {
            bail!(Runtime, "correction does not fit in the context window");
        }
        self.eval_tokens(prompt)?;
        let mut steps = Vec::with_capacity(continuation.len());
        let h = self.backend.hidden().ok_or_else(|| Error::Unsupported("backend has no hidden states".into()))?;
        steps.push(Step::new(&h[h.len() - e..], &self.logits, continuation[0], top_m));
        let nb = self.backend.max_batch();
        let feed = &continuation[..continuation.len() - 1];
        let mut logits = vec![0.0f32; nb * nv];
        let mut i = 0;
        while i < feed.len() {
            let end = (i + nb).min(feed.len());
            let pos = self.cached.len();
            self.backend.forward(&feed[i..end], pos, true, &mut logits)?;
            self.cached.extend_from_slice(&feed[i..end]);
            let h = self.backend.hidden().ok_or_else(|| Error::Unsupported("backend has no hidden states".into()))?.to_vec();
            for r in 0..end - i {
                steps.push(Step::new(&h[r * e..(r + 1) * e], &logits[r * nv..(r + 1) * nv], continuation[i + r + 1], top_m));
            }
            i = end;
        }
        // the logits buffer no longer matches the last token: force re-evaluation next time
        self.cached.pop();
        Ok(steps)
    }

    /// Free space in a full context: keep the first `n_keep` tokens (at least the BOS),
    /// drop the oldest half of the rest and re-evaluate the remainder so the KV cache is
    /// consistent with the new positions. Returns `false` if nothing can be dropped.
    pub fn shift_context(&mut self, n_keep: usize) -> Result<bool> {
        let n = self.cached.len();
        let bos = matches!((self.cached.first(), self.tokenizer.bos), (Some(a), Some(b)) if *a == b) as usize;
        let keep = n_keep.max(bos).min(n);
        let discard = (n - keep) / 2;
        if discard == 0 {
            return Ok(false);
        }
        let mut toks = self.cached[..keep].to_vec();
        toks.extend_from_slice(&self.cached[keep + discard..]);
        // Positions after `keep` change, so their K/V (with RoPE baked in) must be recomputed;
        // the shared prefix up to `keep` is reused. A recurrent state has seen the discarded
        // tokens, so there eval_tokens finds the mismatch and starts over.
        if !self.model.is_recurrent() {
            self.cached.truncate(keep);
        }
        self.eval_tokens(&toks)?;
        Ok(true)
    }

    /// Append one token and evaluate it.
    pub fn eval_next(&mut self, token: u32) -> Result<()> {
        let pos = self.cached.len();
        if pos >= self.backend.n_ctx() {
            bail!(Runtime, "context window full");
        }
        self.backend.forward(&[token], pos, false, &mut self.logits)?;
        self.cached.push(token);
        Ok(())
    }

    /// Generate a continuation of `prompt` (raw text, BOS added automatically), streaming
    /// text pieces to `on_text`; return `false` from the callback to stop.
    pub fn generate(&mut self, prompt: &str, params: &GenerateParams, on_text: impl FnMut(&str) -> bool) -> Result<GenerationStats> {
        let tokens = self.tokenizer.encode(prompt, true, params.parse_special);
        self.generate_from_tokens(&tokens, params, on_text)
    }

    /// Chat completion: renders the conversation with the model's template. Shared prefixes
    /// with the previous turn are served from the KV cache, so follow-up turns only process
    /// the new message.
    pub fn chat(&mut self, messages: &[Message], params: &GenerateParams, on_text: impl FnMut(&str) -> bool) -> Result<GenerationStats> {
        let prompt = self.template.render(messages, true);
        let tokens = self.tokenizer.encode(&prompt, true, true);
        self.generate_from_tokens(&tokens, params, on_text)
    }

    pub fn generate_from_tokens(
        &mut self,
        tokens: &[u32],
        params: &GenerateParams,
        on_text: impl FnMut(&str) -> bool,
    ) -> Result<GenerationStats> {
        self.generate_hooked(tokens, params, &mut Unconstrained, on_text)
    }

    /// Generation with a [`TokenFilter`] (constrained decoding / tool calls).
    pub fn generate_hooked(
        &mut self,
        tokens: &[u32],
        params: &GenerateParams,
        filter: &mut dyn TokenFilter,
        mut on_text: impl FnMut(&str) -> bool,
    ) -> Result<GenerationStats> {
        self.trajectory.clear();
        let t0 = Instant::now();
        let reused = self.eval_tokens(tokens)?;
        let prompt_time = t0.elapsed();
        let mut sampler = Sampler::new(params.sampler.clone());
        let mut utf8 = Utf8Stream::default();
        let mut pending = String::new(); // text held back while it may start a stop string
        let mut full = String::new();
        let max_stop = params.stop_strings.iter().map(|s| s.len()).max().unwrap_or(0);
        let t1 = Instant::now();
        let mut n_gen = 0;
        let mut stop = StopReason::MaxTokens;
        let mut logits = self.logits.clone();
        'gen: while n_gen < params.max_tokens {
            logits.copy_from_slice(&self.logits);
            let hidden: Option<Vec<f32>> = match (&self.adapter, self.backend.hidden()) {
                (Some(_), Some(h)) => Some(h[h.len() - self.model.cfg.n_embd..].to_vec()),
                _ => None,
            };
            if let (Some(a), Some(h)) = (&self.adapter, &hidden) {
                a.apply(h, &mut logits);
            }
            let history_start = self.cached.len().saturating_sub(params.sampler.repeat_last_n);
            let tok = if filter.active() {
                let tk = self.tokenizer.clone();
                let f = &*filter;
                match sampler.sample_masked(&mut logits, &self.cached[history_start..], &mut |id| f.allows(id, tk.token_bytes(id))) {
                    Some(t) => t,
                    None => {
                        stop = StopReason::EndOfSequence;
                        break;
                    }
                }
            } else {
                sampler.sample(&mut logits, &self.cached[history_start..])
            };
            if let (Some(a), Some(h)) = (&self.adapter, &hidden) {
                self.trajectory.push(Step::new(h, &self.logits, tok, a.cfg.top_m));
            }
            n_gen += 1;
            let filter_stop = filter.accept(tok, self.tokenizer.token_bytes(tok));
            if !params.ignore_eos && self.tokenizer.is_stop(tok) {
                // The stop token is not evaluated; the next chat turn re-renders it as part
                // of the template and the prefix match resumes from there.
                stop = StopReason::EndOfSequence;
                break;
            }
            let piece = utf8.push(&self.tokenizer.decode_token(tok, params.show_special));
            pending.push_str(&piece);
            full.push_str(&piece);
            if max_stop > 0 {
                if let Some((i, _)) =
                    params.stop_strings.iter().filter_map(|s| full.rfind(s.as_str()).map(|i| (i, s))).min_by_key(|(i, _)| *i)
                {
                    // emit text before the stop string
                    let emitted = full.len() - pending.len();
                    if i > emitted {
                        on_text(&full[emitted..i]);
                    }
                    stop = StopReason::StopString;
                    let _ = self.eval_next(tok);
                    break 'gen;
                }
                // flush all but the tail that could still begin a stop string
                let mut safe = pending.len().saturating_sub(max_stop - 1);
                while !pending.is_char_boundary(safe) {
                    safe -= 1;
                }
                if safe > 0 {
                    let out: String = pending.drain(..safe).collect();
                    if !on_text(&out) {
                        stop = StopReason::Cancelled;
                        break;
                    }
                }
            } else if !pending.is_empty() {
                let out = std::mem::take(&mut pending);
                if !on_text(&out) {
                    stop = StopReason::Cancelled;
                    break;
                }
            }
            if filter_stop {
                stop = StopReason::Filter;
                // keep the cache consistent with the emitted text
                if self.cached.len() < self.backend.n_ctx() {
                    self.eval_next(tok)?;
                }
                break;
            }
            if self.cached.len() >= self.backend.n_ctx() && (!params.context_shift || !self.shift_context(params.n_keep)?) {
                stop = StopReason::ContextFull;
                break;
            }
            self.eval_next(tok)?;
        }
        if stop != StopReason::StopString {
            pending.push_str(&utf8.flush());
            if !pending.is_empty() {
                on_text(&pending);
            }
        }
        Ok(GenerationStats {
            prompt_tokens: tokens.len(),
            reused_tokens: reused,
            generated_tokens: n_gen,
            prompt_time,
            gen_time: t1.elapsed(),
            stop,
        })
    }

    /// llama-bench style throughput measurement (pp = prompt processing, tg = generation).
    pub fn bench(&mut self, n_prompt: usize, n_gen: usize) -> Result<BenchResult> {
        let n_vocab = self.model.cfg.n_vocab as u32;
        let toks: Vec<u32> = (0..n_prompt.max(1)).map(|i| (i as u32 * 7919 + 13) % n_vocab).collect();
        // warm-up (page in weights, spin up cores)
        self.reset();
        self.eval_tokens(&toks[..toks.len().min(8)])?;
        self.reset();
        let t0 = Instant::now();
        self.eval_tokens(&toks)?;
        let pp = t0.elapsed();
        let t1 = Instant::now();
        let mut tok = crate::sampler::argmax(&self.logits);
        for _ in 0..n_gen {
            self.eval_next(tok)?;
            tok = crate::sampler::argmax(&self.logits);
        }
        let tg = t1.elapsed();
        self.reset();
        Ok(BenchResult {
            n_prompt: toks.len(),
            n_gen,
            prompt_tps: toks.len() as f64 / pp.as_secs_f64(),
            gen_tps: if n_gen > 0 { n_gen as f64 / tg.as_secs_f64() } else { 0.0 },
        })
    }

    /// Perplexity of `text` over windows of `n_ctx` tokens (model quality check).
    pub fn perplexity(&mut self, text: &str, max_windows: usize) -> Result<f64> {
        let toks = self.tokenizer.encode(text, true, false);
        let n_ctx = self.backend.n_ctx().min(512);
        let nb = self.backend.max_batch();
        let nv = self.model.cfg.n_vocab;
        let mut nll = 0.0f64;
        let mut count = 0usize;
        let mut logits = vec![0.0f32; nb * nv];
        for w in toks.chunks(n_ctx).take(max_windows) {
            if w.len() < 2 {
                break;
            }
            self.reset();
            let mut pos = 0;
            while pos < w.len() {
                let end = (pos + nb).min(w.len());
                self.backend.forward(&w[pos..end], pos, true, &mut logits)?;
                for t in pos..end {
                    // score the second half of each window, like llama.cpp
                    if t + 1 < w.len() && t >= w.len() / 2 {
                        let l = &logits[(t - pos) * nv..(t - pos + 1) * nv];
                        let max = l.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                        let lse = l.iter().map(|v| ((v - max) as f64).exp()).sum::<f64>().ln() + max as f64;
                        nll += lse - l[w[t + 1] as usize] as f64;
                        count += 1;
                    }
                }
                pos = end;
            }
        }
        self.reset();
        if count == 0 {
            bail!(Runtime, "text too short for perplexity");
        }
        Ok((nll / count as f64).exp())
    }
}
