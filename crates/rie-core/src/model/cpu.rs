//! CPU backend: batched transformer forward pass with an f16, Q8_0 or TurboQuant-4 KV cache.

use super::{Activation, Backend, DeltaLayerWeights, DenseFfn, Ffn, FfnBias, HcWeights, Model, MoeFfn, MoeGating, PleWeights, QsaWeights};
use crate::error::{bail, Result};
use crate::kernels::matmul::{formats_for, matmul, matmul_multi, MatmulJob, QuantActs, SyncPtr};
use crate::kernels::{axpy_f16, dot_f16_f32, dot_f32, f32_to_f16_slice, fp16_to_f32, vec_dot, ActRow};
use crate::lora::{ExpertLora, LayerLora, LoraAdapter, LoraPair};
use crate::model::config::{DeltaConfig, DeltaVariant};
use crate::ops::{gelu_tanh, rmsnorm, rmsnorm_inplace, silu, Rope};
use crate::quant::{quantize_row_q8_0, BlockQ8_0, GgmlType, QK};
use crate::stream::{ExpertStreamer, StreamConfig, StreamStats};
use crate::threadpool::ThreadPool;
use std::sync::Arc;

/// Storage format of the KV cache.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum KvType {
    /// 16-bit floats (2 bytes / value).
    #[default]
    F16,
    /// ggml Q8_0 blocks (1.06 bytes / value): ~47% less memory, slightly lower precision.
    /// Attention scores then use the int8 dot-product kernels.
    Q8_0,
    /// Keys in Q8_0, values in TurboQuant 4-bit (random rotation + Lloyd–Max codes,
    /// centered): ≈6.3 bits / value, 2.5× smaller than f16. Keys stay 8-bit because they
    /// carry RoPE-rotated outlier channels (e.g. Qwen2's key bias) that 4-bit codes cannot
    /// hold; values quantize well. Perplexity on Qwen2.5-0.5B: see docs/turboquant.md.
    Turbo4,
    /// Experimental: keys and values both TurboQuant 4-bit (≈4.1 bits / value, 3.9×
    /// smaller than f16). Loses quality on models with key outliers (Qwen2.5-0.5B
    /// perplexity 23.7 → 46.7 even with centering); measure before use.
    Turbo4Kv,
}

impl KvType {
    pub fn parse(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "f16" => Some(KvType::F16),
            "q8" | "q8_0" => Some(KvType::Q8_0),
            "turbo4" | "tq4" | "turbo" => Some(KvType::Turbo4),
            "turbo4-kv" | "turbo4kv" | "tq4-kv" => Some(KvType::Turbo4Kv),
            _ => None,
        }
    }
}

/// Per-layer KV storage, layout `[kv_head][slot][head_dim]`, as f16 bits (`k`/`v`) or as
/// Q8_0 blocks (`kq`/`vq`, `head_dim / 32 * 34` bytes per row).
/// Sliding-window layers use a ring buffer of `window + max_batch` slots.
#[derive(Clone)]
struct LayerCache {
    k: Vec<u16>,
    v: Vec<u16>,
    kq: Vec<u8>,
    vq: Vec<u8>,
    slots: usize,
    ty: KvType,
    /// rotation of the TurboQuant cache
    rot: Option<crate::turbo::Rotation>,
    /// TurboQuant centering: per KV head, a fixed mean key (`[0..n_kv*hd]`) and mean
    /// value (`[n_kv*hd..]`) subtracted before quantizing. Models like Qwen2 add a large
    /// constant bias to every key; without centering it dominates each vector's scale and
    /// the 4-bit noise swamps the part that differs between tokens (perplexity 23.7 → 577
    /// on Qwen2.5-0.5B). Exact: q·μ is added back to every score, and since attention
    /// weights sum to one, μ_v is added back to every output.
    mu: Vec<f32>,
    mu_set: bool,
}

/// Recurrent state for Qwen3.5 Gated DeltaNet layers.
#[derive(Clone)]
struct DeltaState {
    /// Rolling buffer of `(conv_kernel - 1) * conv_dim` inputs before conv1d.
    conv_buf: Vec<f32>,
    /// `[n_v_heads × v_head_dim × k_head_dim]` state matrix S.
    ssm_state: Vec<f32>,
}

/// QSA indexer cache of one layer (Qwen4): raw indexer keys by position, and the pooled,
/// normalized and rotated key of every completed block.
struct QsaCache {
    k_raw: Vec<f32>,
    pooled: Vec<f32>,
}

/// Scratch buffers for hyper-connection mixers (Qwen4).
#[derive(Default)]
struct HcScratch {
    /// normalized streams `[n × n_hc × n_embd]`
    xn: Vec<f32>,
    lo: Vec<f32>,
    gate: Vec<f32>,
    /// per-stream weights of the block output `[n × n_hc]`
    inj: Vec<f32>,
}

pub struct CpuBackend {
    model: Arc<Model>,
    pool: Arc<ThreadPool>,
    n_ctx: usize,
    max_batch: usize,
    cache: Vec<LayerCache>,
    delta_cache: Vec<Option<DeltaState>>,
    rope_global: Rope,
    rope_swa: Option<Rope>,
    // scratch
    x: Vec<f32>,
    xn: Vec<f32>,
    q: Vec<f32>,
    q_gate: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    att: Vec<f32>,
    o: Vec<f32>,
    gate: Vec<f32>,
    up: Vec<f32>,
    scores: Vec<f32>,
    cos: Vec<f32>,
    sin: Vec<f32>,
    cos_swa: Vec<f32>,
    sin_swa: Vec<f32>,
    acts: QuantActs,
    moe: MoeScratch,
    /// rows of `xn` holding the final hidden states of the last forward
    hidden_rows: usize,
    /// layer streaming (see [`CpuBackend::set_streaming`])
    stream: bool,
    /// Layers in the order they run, with the KV cache each run uses. Normally every layer
    /// once (see [`CpuBackend::set_layer_order`]).
    order: Vec<(usize, usize)>,
    /// Optional LoRA adapter (`adapter.gguf`) applied on top of frozen projections.
    lora: Option<Arc<LoraAdapter>>,
    /// per-layer feed-forward inputs, recorded for calibration (see [`CpuBackend::capture_ffn_inputs`])
    ffn_capture: Option<Vec<Vec<f32>>>,
    /// RAM expert cache fed from the SSD (see [`CpuBackend::set_expert_streaming`])
    expert_stream: Option<Arc<ExpertStreamer>>,
    /// MoE layers ahead whose experts are predicted while streaming
    lookahead: usize,
    /// Qwen4: token ids by position (the PLE hash reads each token's predecessors)
    tok_hist: Vec<u32>,
    /// Qwen4: PLE conv history, `(kernel - 1) * ngram` rows of `n_hc * n_embd` values
    ple_conv: Vec<f32>,
    /// Qwen4: QSA indexer caches, per layer
    qsa_cache: Vec<Option<QsaCache>>,
    hc: HcScratch,
    /// Inkling 2: its own caches (see `model::inkling`)
    ink: Option<super::inkling::InkState>,
}

/// Scratch buffers for mixture-of-experts layers.
struct MoeScratch {
    logits: Vec<f32>,
    xg: Vec<f32>,
    ys: Vec<f32>,
    /// every routed expert's output rows, summed in expert order at the end
    yall: Vec<f32>,
}

impl CpuBackend {
    pub fn new(model: Arc<Model>, pool: Arc<ThreadPool>, n_ctx: usize, max_batch: usize) -> Self {
        Self::with_kv_type(model, pool, n_ctx, max_batch, KvType::F16)
    }

    /// Like [`CpuBackend::new`] with a chosen KV-cache format. Q8_0 requires a head
    /// dimension divisible by 32 and falls back to F16 otherwise.
    pub fn with_kv_type(model: Arc<Model>, pool: Arc<ThreadPool>, n_ctx: usize, max_batch: usize, kv: KvType) -> Self {
        let c = &model.cfg;
        let max_batch = max_batch.clamp(1, n_ctx.max(1));
        let kv = match kv {
            KvType::Q8_0 if c.head_dim % QK != 0 => KvType::F16,
            // the rotation needs power-of-two blocks of at least 16 values
            KvType::Turbo4 | KvType::Turbo4Kv if c.head_dim % QK != 0 || c.head_dim > 512 => KvType::F16,
            k => k,
        };
        // Inkling 2 keeps its own caches
        let n_cache_layers = if model.inkling.is_some() { 0 } else { c.n_layer };
        let ink = model.inkling.as_ref().map(|m| super::inkling::InkState::new(m, n_ctx, max_batch));
        let cache = (0..n_cache_layers)
            .map(|il| {
                let linear = c.layer_is_linear.get(il).copied().unwrap_or(false);
                let slots = if linear {
                    1
                } else if c.is_swa(il) {
                    (c.swa_window + max_batch).min(n_ctx)
                } else {
                    n_ctx
                };
                let rows = if linear { 0 } else { c.n_head_kv * slots };
                match kv {
                    KvType::F16 => {
                        let n = rows * c.head_dim;
                        LayerCache {
                            k: vec![0; n],
                            v: vec![0; n],
                            kq: Vec::new(),
                            vq: Vec::new(),
                            slots,
                            ty: kv,
                            rot: None,
                            mu: Vec::new(),
                            mu_set: false,
                        }
                    }
                    KvType::Q8_0 => {
                        let n = rows * GgmlType::Q8_0.row_bytes(c.head_dim);
                        LayerCache {
                            k: Vec::new(),
                            v: Vec::new(),
                            kq: vec![0; n],
                            vq: vec![0; n],
                            slots,
                            ty: kv,
                            rot: None,
                            mu: Vec::new(),
                            mu_set: false,
                        }
                    }
                    KvType::Turbo4 | KvType::Turbo4Kv => {
                        let nv = rows * crate::turbo::row_bytes_4(c.head_dim);
                        let nk = if kv == KvType::Turbo4 { rows * GgmlType::Q8_0.row_bytes(c.head_dim) } else { nv };
                        let rot = if linear { None } else { Some(crate::turbo::Rotation::new(c.head_dim, crate::turbo::KV_SEED)) };
                        let mu = vec![0.0; 2 * c.n_head_kv * c.head_dim];
                        LayerCache { k: Vec::new(), v: Vec::new(), kq: vec![0; nk], vq: vec![0; nv], slots, ty: kv, rot, mu, mu_set: false }
                    }
                }
            })
            .collect();
        let delta_cache = (0..n_cache_layers)
            .map(|il| {
                if c.layer_is_linear.get(il).copied().unwrap_or(false) {
                    c.delta.as_ref().map(|dc| DeltaState {
                        conv_buf: vec![0.0; dc.conv_kernel.saturating_sub(1) * dc.conv_dim()],
                        ssm_state: vec![0.0; dc.n_v_heads * dc.v_head_dim * dc.k_head_dim],
                    })
                } else {
                    None
                }
            })
            .collect();
        let q_alloc = max_batch * c.q_dim() * if c.attn_output_gate { 2 } else { 1 };
        // hyper-connections keep n_hc residual streams per token
        let n_hc = c.hc.as_ref().map_or(1, |h| h.n);
        let hc = match &c.hc {
            Some(h) => HcScratch {
                xn: vec![0.0; max_batch * h.n * c.n_embd],
                lo: vec![0.0; max_batch * h.low_rank],
                gate: vec![0.0; max_batch * h.n * c.n_embd],
                inj: vec![0.0; max_batch * h.n],
            },
            None => HcScratch::default(),
        };
        let qsa_cache = (0..n_cache_layers)
            .map(|il| match &c.qsa {
                Some(q) if q.layers[il] => {
                    Some(QsaCache { k_raw: vec![0.0; n_ctx * q.head_dim], pooled: vec![0.0; (n_ctx / q.kpool + 1) * q.head_dim] })
                }
                _ => None,
            })
            .collect();
        let ple_conv = match &c.ple {
            Some(p) => vec![0.0; (p.conv_kernel - 1) * p.ngram * n_hc * c.n_embd],
            None => Vec::new(),
        };
        let mut rope_global = Rope::new(c.rope_dim, c.rope_neox, c.rope_base, c.rope_freq_scale, model.rope_factors.as_deref());
        if let Some(sec) = c.rope_sections {
            rope_global.set_imrope_sections(sec);
        }
        if let Some(y) = &c.yarn {
            rope_global.set_yarn(c.rope_base, y);
        }
        let rope_swa = c.rope_base_swa.map(|b| {
            let mut r = Rope::new(c.rope_dim, c.rope_neox, b, 1.0, None);
            if let (Some(y), crate::model::Arch::GptOss) = (&c.yarn, c.arch) {
                r.set_yarn(b, y);
            }
            r
        });
        let half = c.rope_dim / 2;
        let nt = pool.n_threads();
        // largest feed-forward hidden size across dense, expert and shared-expert blocks
        let ff_max = model
            .layers
            .iter()
            .flat_map(|l| match &l.ffn {
                Ffn::Dense(d) => vec![d.gate.rows],
                Ffn::Moe(m) => m.experts.iter().chain(m.shared.iter()).map(|d| d.gate.rows).collect(),
            })
            .max()
            .unwrap_or(c.n_ff);
        CpuBackend {
            x: vec![0.0; max_batch * c.n_embd * n_hc],
            xn: vec![0.0; max_batch * c.n_embd],
            q: vec![0.0; q_alloc],
            q_gate: vec![0.0; if c.attn_output_gate || model.layers.iter().any(|l| l.wgate.is_some()) { max_batch * c.q_dim() } else { 0 }],
            k: vec![0.0; max_batch * c.kv_dim()],
            v: vec![0.0; max_batch * c.kv_dim()],
            att: vec![0.0; max_batch * c.q_dim()],
            o: vec![0.0; max_batch * c.n_embd],
            gate: vec![0.0; max_batch * ff_max],
            up: vec![0.0; max_batch * ff_max],
            moe: MoeScratch {
                logits: vec![0.0; max_batch * c.n_expert.max(1)],
                xg: vec![0.0; max_batch * c.n_embd],
                ys: vec![0.0; max_batch * c.n_embd],
                yall: Vec::new(),
            },
            scores: vec![0.0; nt * n_ctx],
            cos: vec![0.0; max_batch * half],
            sin: vec![0.0; max_batch * half],
            cos_swa: vec![0.0; max_batch * half],
            sin_swa: vec![0.0; max_batch * half],
            acts: QuantActs::new(),
            hidden_rows: 0,
            stream: false,
            order: (0..model.layers.len()).map(|i| (i, i)).collect(),
            lora: None,
            ffn_capture: None,
            expert_stream: None,
            lookahead: 2,
            tok_hist: if c.ple.is_some() { vec![0; n_ctx] } else { Vec::new() },
            ple_conv,
            qsa_cache,
            hc,
            ink,
            model,
            pool,
            n_ctx,
            max_batch,
            cache,
            delta_cache,
            rope_global,
            rope_swa,
        }
    }

    pub fn set_lora(&mut self, lora: Option<Arc<LoraAdapter>>) {
        self.lora = lora;
        self.reset_recurrent();
    }

    /// Clear the recurrent DeltaNet states and the PLE conv history (a new sequence).
    fn reset_recurrent(&mut self) {
        for d in self.delta_cache.iter_mut().flatten() {
            d.conv_buf.fill(0.0);
            d.ssm_state.fill(0.0);
        }
        self.ple_conv.fill(0.0);
    }

    /// Bytes used by the KV cache.
    pub fn kv_bytes(&self) -> usize {
        self.cache.iter().map(|c| (c.k.len() + c.v.len()) * 2 + c.kq.len() + c.vq.len()).sum()
    }

    /// Layer streaming for models larger than RAM: while layer `l` computes, layer `l+1`
    /// is prefetched from flash and layer `l-1`'s pages are released. Peak weight memory
    /// becomes about two layers plus embeddings/output head, at the cost of re-reading
    /// weights every token (flash bandwidth bound).
    pub fn set_streaming(&mut self, on: bool) {
        self.stream = on;
    }

    /// TokenWing-style expert streaming for MoE models larger than RAM: the routed experts
    /// are read from the model file into a RAM cache of expert slots, with the next
    /// layers' experts predicted and prefetched (see [`crate::stream`]). The rest of the
    /// model stays memory-mapped. The model must have been opened from a file.
    pub fn set_expert_streaming(&mut self, cfg: StreamConfig) -> Result<()> {
        let path = self
            .model
            .gguf
            .path()
            .map(|p| p.to_path_buf())
            .ok_or_else(|| crate::Error::Unsupported("expert streaming needs a model file".into()))?;
        let c = &self.model.cfg;
        // memory outside the expert cache: weights touched every token, KV cache, scratch
        let other = crate::stream::non_expert_bytes(&self.model) + self.kv_bytes() as u64 + (self.max_batch * c.n_embd * 64) as u64;
        self.lookahead = cfg.lookahead;
        self.expert_stream = Some(Arc::new(ExpertStreamer::new(self.model.clone(), path, cfg, other)?));
        Ok(())
    }

    /// Counters of the expert cache, if streaming.
    pub fn stream_stats(&self) -> Option<StreamStats> {
        self.expert_stream.as_ref().map(|s| s.stats())
    }

    /// Experts of the first MoE layers predicted from the token embeddings at the start of
    /// a forward pass (later layers are predicted by the MoE blocks themselves).
    fn predict_first_layers(&mut self, emb: &[f32], n: usize) {
        if n > PREDICT_MAX_TOKENS || (!self.stream && self.expert_stream.is_none()) {
            return;
        }
        let model = self.model.clone();
        let pool = self.pool.clone();
        for (d, l) in model.layers.iter().enumerate().take(self.lookahead) {
            if let Ffn::Moe(m) = &l.ffn {
                let mut lg = vec![0.0f32; n * m.router.rows];
                let preds = predict_moe_experts(&pool, &mut self.acts, m, &emb[..n * m.router.cols], n, &mut lg);
                match &self.expert_stream {
                    Some(s) => s.prefetch(d, &preds, d + 1),
                    None => model.advise_moe_experts(d, &preds, false),
                }
            }
        }
    }

    /// Memory hints at the start of layer `il` when streaming layers through the memory
    /// map: read the next layer ahead and drop the previous one. MoE experts are handled
    /// by the predictions instead.
    fn advise_around(&self, il: usize) {
        if !self.stream {
            return;
        }
        let model = &self.model;
        let moe = |l: usize| matches!(model.layers.get(l).map(|x| &x.ffn), Some(Ffn::Moe(_)));
        if moe(il + 1) {
            model.advise_moe_experts(il + 1, &[], false);
        } else {
            model.advise_layer(il + 1, false);
        }
        if il > 0 {
            if self.expert_stream.is_some() {
                model.advise_moe_experts(il - 1, &[], true);
            } else {
                model.advise_layer(il - 1, true);
            }
        }
    }

    /// Start recording the normalized input of every feed-forward block (calibration for
    /// `rie moefy`); [`CpuBackend::take_ffn_inputs`] returns `[layer][token * n_embd]`.
    pub fn capture_ffn_inputs(&mut self) {
        self.ffn_capture = Some(vec![Vec::new(); self.model.layers.len()]);
    }

    pub fn take_ffn_inputs(&mut self) -> Vec<Vec<f32>> {
        self.ffn_capture.take().unwrap_or_default()
    }

    /// Run the model's layers in this order; layers may be used again or left out. Every
    /// further run of a layer gets a KV cache of its own. Clears nothing: evaluate prompts
    /// from position 0 afterwards.
    pub fn set_layer_order(&mut self, order: &[usize]) -> Result<()> {
        let c = &self.model.cfg;
        let n = self.model.layers.len();
        if c.hc.is_some() || c.delta.is_some() {
            bail!(Unsupported, "layers with recurrent state or hyper-connections cannot be reordered");
        }
        if self.stream || self.expert_stream.is_some() {
            bail!(Unsupported, "layers cannot be reordered while streaming weights");
        }
        if order.is_empty() || order.iter().any(|&l| l >= n) {
            bail!(Runtime, "layer order must name layers 0 to {}", n - 1);
        }
        self.cache.truncate(n);
        let mut used = vec![false; n];
        self.order.clear();
        for &l in order {
            let slot = if std::mem::replace(&mut used[l], true) {
                self.cache.push(self.cache[l].clone());
                self.cache.len() - 1
            } else {
                l
            };
            self.order.push((l, slot));
        }
        Ok(())
    }

    pub fn kv_type(&self) -> KvType {
        self.cache.first().map(|c| c.ty).unwrap_or_default()
    }

    pub fn pool(&self) -> &Arc<ThreadPool> {
        &self.pool
    }

    fn forward_impl(&mut self, tokens: &[u32], pos0: usize, all_logits: bool, logits: &mut [f32]) -> Result<()> {
        if self.model.cfg.hc.is_some() {
            return self.forward_hc(tokens, pos0, all_logits, logits);
        }
        let model = self.model.clone();
        let c = &model.cfg;
        let pool = &*self.pool.clone();
        let n = tokens.len();
        if n == 0 {
            bail!(Runtime, "empty batch");
        }
        if n > self.max_batch {
            bail!(Runtime, "batch of {n} tokens exceeds max batch {}", self.max_batch);
        }
        if pos0 + n > self.n_ctx {
            bail!(Runtime, "context window full ({} tokens)", self.n_ctx);
        }
        let e = c.n_embd;
        let half = c.rope_dim / 2;

        // Token embeddings.
        for (t, &tok) in tokens.iter().enumerate() {
            if tok as usize >= model.token_embd.rows {
                bail!(Runtime, "token id {tok} out of range");
            }
            let row = &mut self.x[t * e..(t + 1) * e];
            model.token_embd.dequant_row(tok as usize, row);
            if c.embd_scale != 1.0 {
                row.iter_mut().for_each(|v| *v *= c.embd_scale);
            }
            if c.embd_norm {
                rmsnorm_noweight(row, c.rms_eps);
            }
        }
        // RoPE tables for this batch.
        for t in 0..n {
            let p = pos0 + t;
            self.rope_global.table(p, &mut self.cos[t * half..(t + 1) * half], &mut self.sin[t * half..(t + 1) * half]);
            if let Some(r) = &self.rope_swa {
                r.table(p, &mut self.cos_swa[t * half..(t + 1) * half], &mut self.sin_swa[t * half..(t + 1) * half]);
            }
        }

        if pos0 == 0 {
            self.reset_recurrent();
        }
        if let Some(st) = &self.expert_stream {
            st.advance(n);
        }
        if self.stream || self.expert_stream.is_some() {
            let emb = self.x[..n * e].to_vec();
            self.predict_first_layers(&emb, n);
        }
        for (il, slot) in self.order.clone() {
            let lw = &model.layers[il];
            self.advise_around(il);
            let lora_arc = self.lora.clone();
            let lora_ref = lora_arc.as_deref();
            let layer_lora = lora_ref.and_then(|la| la.layers.get(il));
            // ---- attention / DeltaNet block ----
            par_rmsnorm(pool, &mut self.xn, &self.x, &lw.attn_norm, n, e, c.rms_eps);
            if let Some(dl) = &lw.delta {
                let dc = c.delta.as_ref().expect("delta config");
                let ds = self.delta_cache[il].as_mut().expect("delta state");
                delta_forward(
                    pool,
                    &mut self.acts,
                    dl,
                    dc,
                    ds,
                    &self.xn[..n * e],
                    n,
                    c.rms_eps,
                    &mut self.o[..n * e],
                    lora_ref,
                    layer_lora,
                );
            } else {
                self.full_attention(il, slot, n, pos0, None);
            }
            if let Some(w) = &lw.post_attn_norm {
                for t in 0..n {
                    rmsnorm_inplace(&mut self.o[t * e..(t + 1) * e], w, c.post_norm_eps);
                }
            }
            residual_add(&mut self.x[..n * e], &self.o[..n * e], c.residual_scale);

            // ---- feed-forward block ----
            par_rmsnorm(pool, &mut self.xn, &self.x, &lw.ffn_norm, n, e, c.rms_eps);
            if let Some(cap) = &mut self.ffn_capture {
                cap[il].extend_from_slice(&self.xn[..n * e]);
            }
            match &lw.ffn {
                Ffn::Dense(d) => dense_ffn_triples(
                    pool,
                    &mut self.acts,
                    d,
                    &self.xn[..n * e],
                    n,
                    c.act,
                    &mut self.gate,
                    &mut self.up,
                    &mut self.o[..n * e],
                    lora_ref,
                    layer_lora.and_then(|ll| ll.ffn_gate.as_ref()),
                    layer_lora.and_then(|ll| ll.ffn_up.as_ref()),
                    layer_lora.and_then(|ll| ll.ffn_down.as_ref()),
                    FfnBias::default(),
                ),
                Ffn::Moe(m) => {
                    let es = self.expert_stream.clone();
                    let look = moe_lookahead(&model, il, if self.stream || es.is_some() { self.lookahead } else { 0 });
                    let (mdl, layer_stream) = (model.clone(), self.stream);
                    let mut cb = |layer: usize, ex: &[usize], dist: usize| match &es {
                        Some(s) => s.prefetch(layer, ex, dist),
                        None if layer_stream => mdl.advise_moe_experts(layer, ex, false),
                        None => {}
                    };
                    let io = MoeIo { stream: es.as_deref().filter(|s| s.streams(il)).map(|s| (s, il)), look, on_predict: Some(&mut cb) };
                    moe_ffn(
                        pool,
                        &mut self.acts,
                        m,
                        &self.xn[..n * e],
                        n,
                        c.act,
                        &mut self.moe,
                        &mut self.gate,
                        &mut self.up,
                        &mut self.o[..n * e],
                        lora_ref,
                        layer_lora,
                        io,
                    )
                }
            }
            if let Some(w) = &lw.post_ffn_norm {
                for t in 0..n {
                    rmsnorm_inplace(&mut self.o[t * e..(t + 1) * e], w, c.post_norm_eps);
                }
            }
            residual_add(&mut self.x[..n * e], &self.o[..n * e], c.residual_scale);
        }

        if self.stream {
            model.advise_layer(model.layers.len() - 1, true);
            model.advise_layer(0, false);
        }
        // ---- output head ----
        let first = if all_logits { 0 } else { n - 1 };
        let m = n - first;
        for t in 0..m {
            rmsnorm(&mut self.xn[t * e..(t + 1) * e], &self.x[(first + t) * e..(first + t + 1) * e], &model.output_norm, c.rms_eps);
        }
        let nv = c.n_vocab;
        if logits.len() < m * nv {
            bail!(Runtime, "logits buffer too small");
        }
        self.hidden_rows = m;
        self.acts.prepare(pool, &self.xn, m, e, &formats_for(&[&model.output]));
        let out_w = if model.output.rows > nv { model.output.slice_rows(0, nv) } else { model.output.clone() };
        matmul(pool, &self.acts, &out_w, &mut logits[..m * nv]);
        if c.logit_scale != 1.0 {
            logits[..m * nv].iter_mut().for_each(|v| *v /= c.logit_scale);
        }
        if c.logit_mult != 1.0 {
            logits[..m * nv].iter_mut().for_each(|v| *v *= c.logit_mult);
        }
        if let Some(cap) = c.final_softcap {
            logits[..m * nv].iter_mut().for_each(|v| *v = cap * (*v / cap).tanh());
        }
        Ok(())
    }
    /// Forward pass of a hyper-connection model (Qwen4, llama.cpp `qwen4exp`): `x` holds
    /// `n_hc` residual streams per token; a mixer before every block replaces the layer
    /// norm, and the final mixer replaces the output norm.
    fn forward_hc(&mut self, tokens: &[u32], pos0: usize, all_logits: bool, logits: &mut [f32]) -> Result<()> {
        let model = self.model.clone();
        let c = &model.cfg;
        let pool = &*self.pool.clone();
        let n = tokens.len();
        if n == 0 {
            bail!(Runtime, "empty batch");
        }
        if n > self.max_batch {
            bail!(Runtime, "batch of {n} tokens exceeds max batch {}", self.max_batch);
        }
        if pos0 + n > self.n_ctx {
            bail!(Runtime, "context window full ({} tokens)", self.n_ctx);
        }
        let hcfg = c.hc.as_ref().expect("hyper-connection config");
        let (e, nh) = (c.n_embd, hcfg.n);
        let hd_all = nh * e;
        let half = c.rope_dim / 2;

        // Every stream starts as a copy of the token embedding.
        for (t, &tok) in tokens.iter().enumerate() {
            if tok as usize >= model.token_embd.rows {
                bail!(Runtime, "token id {tok} out of range");
            }
            let row = &mut self.xn[t * e..(t + 1) * e];
            model.token_embd.dequant_row(tok as usize, row);
            for st in 0..nh {
                let dst = t * hd_all + st * e;
                self.x[dst..dst + e].copy_from_slice(&self.xn[t * e..(t + 1) * e]);
            }
        }
        for t in 0..n {
            self.rope_global.table(pos0 + t, &mut self.cos[t * half..(t + 1) * half], &mut self.sin[t * half..(t + 1) * half]);
        }
        if pos0 == 0 {
            self.reset_recurrent();
        }
        if !self.tok_hist.is_empty() {
            self.tok_hist[pos0..pos0 + n].copy_from_slice(tokens);
        }

        if let Some(st) = &self.expert_stream {
            st.advance(n);
        }
        if self.stream || self.expert_stream.is_some() {
            let emb = self.xn[..n * e].to_vec();
            self.predict_first_layers(&emb, n);
        }
        for (il, lw) in model.layers.iter().enumerate() {
            self.advise_around(il);
            let lora_ref = self.lora.clone();
            let layer_lora = lora_ref.as_deref().and_then(|la| la.layers.get(il));
            if let Some(pw) = &lw.ple {
                self.ple_block(pw, n, pos0);
            }

            // ---- token mixer: DeltaNet or (QSA) gated attention ----
            let hm = lw.hc_attn.as_ref().expect("hc_attn");
            hc_mix(pool, &mut self.acts, hm, &self.x[..n * hd_all], n, nh, e, c.rms_eps, &mut self.hc, &mut self.xn[..n * e]);
            if let Some(dl) = &lw.delta {
                let dc = c.delta.as_ref().expect("delta config");
                let ds = self.delta_cache[il].as_mut().expect("delta state");
                delta_forward(
                    pool,
                    &mut self.acts,
                    dl,
                    dc,
                    ds,
                    &self.xn[..n * e],
                    n,
                    c.rms_eps,
                    &mut self.o[..n * e],
                    lora_ref.as_deref(),
                    layer_lora,
                );
            } else {
                let sel = match &lw.qsa {
                    Some(qw) => self.qsa_select(il, qw, n, pos0),
                    None => None,
                };
                self.full_attention(il, il, n, pos0, sel.as_deref());
            }
            hc_combine(&mut self.x[..n * hd_all], &self.o[..n * e], &self.hc.inj[..n * nh], n, nh, e);

            // ---- feed-forward ----
            let hm = lw.hc_ffn.as_ref().expect("hc_ffn");
            hc_mix(pool, &mut self.acts, hm, &self.x[..n * hd_all], n, nh, e, c.rms_eps, &mut self.hc, &mut self.xn[..n * e]);
            if let Some(cap) = &mut self.ffn_capture {
                cap[il].extend_from_slice(&self.xn[..n * e]);
            }
            match &lw.ffn {
                Ffn::Dense(d) => dense_ffn_triples(
                    pool,
                    &mut self.acts,
                    d,
                    &self.xn[..n * e],
                    n,
                    c.act,
                    &mut self.gate,
                    &mut self.up,
                    &mut self.o[..n * e],
                    lora_ref.as_deref(),
                    layer_lora.and_then(|ll| ll.ffn_gate.as_ref()),
                    layer_lora.and_then(|ll| ll.ffn_up.as_ref()),
                    layer_lora.and_then(|ll| ll.ffn_down.as_ref()),
                    FfnBias::default(),
                ),
                Ffn::Moe(m) => {
                    let es = self.expert_stream.clone();
                    let look = moe_lookahead(&model, il, if self.stream || es.is_some() { self.lookahead } else { 0 });
                    let (mdl, layer_stream) = (model.clone(), self.stream);
                    let mut cb = |layer: usize, ex: &[usize], dist: usize| match &es {
                        Some(s) => s.prefetch(layer, ex, dist),
                        None if layer_stream => mdl.advise_moe_experts(layer, ex, false),
                        None => {}
                    };
                    let io = MoeIo { stream: es.as_deref().filter(|s| s.streams(il)).map(|s| (s, il)), look, on_predict: Some(&mut cb) };
                    moe_ffn(
                        pool,
                        &mut self.acts,
                        m,
                        &self.xn[..n * e],
                        n,
                        c.act,
                        &mut self.moe,
                        &mut self.gate,
                        &mut self.up,
                        &mut self.o[..n * e],
                        lora_ref.as_deref(),
                        layer_lora,
                        io,
                    )
                }
            }
            hc_combine(&mut self.x[..n * hd_all], &self.o[..n * e], &self.hc.inj[..n * nh], n, nh, e);
        }
        if self.stream {
            model.advise_layer(model.layers.len() - 1, true);
            model.advise_layer(0, false);
        }

        // ---- output head: the final mixer is the output norm ----
        let first = if all_logits { 0 } else { n - 1 };
        let m = n - first;
        let head = model.hc_head.as_ref().expect("output_hc");
        hc_mix(pool, &mut self.acts, head, &self.x[first * hd_all..n * hd_all], m, nh, e, c.rms_eps, &mut self.hc, &mut self.xn[..m * e]);
        let nv = c.n_vocab;
        if logits.len() < m * nv {
            bail!(Runtime, "logits buffer too small");
        }
        self.hidden_rows = m;
        self.acts.prepare(pool, &self.xn, m, e, &formats_for(&[&model.output]));
        let out_w = if model.output.rows > nv { model.output.slice_rows(0, nv) } else { model.output.clone() };
        matmul(pool, &self.acts, &out_w, &mut logits[..m * nv]);
        Ok(())
    }

    /// PLE n-gram hash embedding (Qwen4), added to every residual stream before the
    /// layer's token mixer:
    /// `x += g ⊙ v + silu(conv(norm(g ⊙ v)))` with `g = sigmoid(signed_sqrt(norm(key)·norm(x)))`.
    fn ple_block(&mut self, pw: &PleWeights, n: usize, pos0: usize) {
        let model = self.model.clone();
        let c = &model.cfg;
        let pool = &*self.pool.clone();
        let pc = c.ple.as_ref().expect("ple config");
        let table = model.ple_table.as_ref().expect("ple table");
        let (e, nh) = (c.n_embd, c.hc.as_ref().map_or(1, |h| h.n));
        let hd_all = nh * e;
        let eps = c.rms_eps;

        // gather the hashed rows, head after head
        let mut emb = vec![0.0f32; n * e];
        let mut rows = Vec::with_capacity(pc.n_heads);
        for t in 0..n {
            let p = pos0 + t;
            let start = (p + 1).saturating_sub(pc.ngram);
            pc.rows(&self.tok_hist[start..=p], &mut rows);
            for (h, &r) in rows.iter().enumerate() {
                let dst = &mut emb[t * e + h * pc.head_dim..t * e + (h + 1) * pc.head_dim];
                table.dequant_row(r as usize, dst);
                if model.ple_scale != 1.0 {
                    dst.iter_mut().for_each(|v| *v *= model.ple_scale);
                }
            }
        }
        let mut key = vec![0.0f32; n * hd_all];
        let mut value = vec![0.0f32; n * e];
        self.acts.prepare(pool, &emb, n, e, &formats_for(&[&pw.key, &pw.value]));
        matmul_multi(
            pool,
            &self.acts,
            &mut [MatmulJob { w: &pw.key, out: &mut key, ld: hd_all }, MatmulJob { w: &pw.value, out: &mut value, ld: e }],
        );

        let rms_scale = |x: &[f32]| 1.0 / (dot_f32(x, x) / x.len() as f32 + eps).sqrt();
        let inv_sqrt_e = 1.0 / (e as f32).sqrt();
        // gated value per stream and its normalized copy (the conv input)
        let mut gated = vec![0.0f32; n * hd_all];
        let mut normed = vec![0.0f32; n * hd_all];
        for t in 0..n {
            let v = &value[t * e..(t + 1) * e];
            for st in 0..nh {
                let o = t * hd_all + st * e;
                let (k, x) = (&key[o..o + e], &self.x[o..o + e]);
                let (wk, wq) = (&pw.norm_key[st * e..(st + 1) * e], &pw.norm_query[st * e..(st + 1) * e]);
                let (sk, sx) = (rms_scale(k), rms_scale(x));
                let mut dot = 0.0f32;
                for i in 0..e {
                    dot += (k[i] * sk * wk[i]) * (x[i] * sx * wq[i]);
                }
                let s = dot * inv_sqrt_e;
                let mag = s.abs().max(1e-6).sqrt();
                let signed = if s > 0.0 {
                    mag
                } else if s < 0.0 {
                    -mag
                } else {
                    0.0
                };
                let g = 1.0 / (1.0 + (-signed).exp());
                let gs = &mut gated[o..o + e];
                for i in 0..e {
                    gs[i] = v[i] * g;
                }
                let sg = rms_scale(gs);
                let wc = &pw.norm_conv[st * e..(st + 1) * e];
                for i in 0..e {
                    normed[o + i] = gs[i] * sg * wc[i];
                }
            }
        }

        // depthwise causal conv over time, dilated by the n-gram size, after the history
        let (kern, dil) = (pc.conv_kernel, pc.ngram);
        let hist = (kern - 1) * dil;
        let mut padded = Vec::with_capacity((hist + n) * hd_all);
        padded.extend_from_slice(&self.ple_conv);
        padded.extend_from_slice(&normed);
        for t in 0..n {
            for ch in 0..hd_all {
                let w = &pw.conv[ch * kern..(ch + 1) * kern];
                let mut acc = 0.0f32;
                for (k, wk) in w.iter().enumerate() {
                    acc += wk * padded[(t + k * dil) * hd_all + ch];
                }
                let o = t * hd_all + ch;
                self.x[o] += gated[o] + silu(acc);
            }
        }
        if hist > 0 {
            let total = hist + n;
            self.ple_conv.copy_from_slice(&padded[(total - hist) * hd_all..total * hd_all]);
        }
    }

    /// QSA selection for full-attention layer `il` (Qwen4). Stores this batch's indexer keys,
    /// pools every block the batch completes, and returns for each token the positions it
    /// attends to: the best-scoring `top_k / kpool` complete blocks plus its own unfinished
    /// block. `None` when every token can see all its blocks (exactly dense attention).
    fn qsa_select(&mut self, il: usize, qw: &QsaWeights, n: usize, pos0: usize) -> Option<Vec<Vec<u32>>> {
        let model = self.model.clone();
        let c = &model.cfg;
        let pool = &*self.pool.clone();
        let qc = c.qsa.as_ref().expect("qsa config");
        let (e, dim, kp, nqh) = (c.n_embd, qc.head_dim, qc.kpool, qc.n_head);
        let half = c.rope_dim / 2;
        let eps = c.rms_eps;

        let mut k_raw = vec![0.0f32; n * dim];
        let mut q = vec![0.0f32; n * nqh * dim];
        self.acts.prepare(pool, &self.xn, n, e, &formats_for(&[&qw.k_proj, &qw.q_proj]));
        matmul_multi(
            pool,
            &self.acts,
            &mut [MatmulJob { w: &qw.k_proj, out: &mut k_raw, ld: dim }, MatmulJob { w: &qw.q_proj, out: &mut q, ld: nqh * dim }],
        );
        let cache = self.qsa_cache[il].as_mut().expect("qsa cache");
        cache.k_raw[pos0 * dim..(pos0 + n) * dim].copy_from_slice(&k_raw);
        // pool the blocks completed in this batch: mean of the raw keys, RMS norm, then RoPE
        // at the position of the block's first token
        let (mut cos, mut sin) = (vec![0.0f32; half], vec![0.0f32; half]);
        for p in pos0..pos0 + n {
            if (p + 1) % kp != 0 {
                continue;
            }
            let b = p / kp;
            let mut mean = vec![0.0f32; dim];
            for j in b * kp..(b + 1) * kp {
                mean.iter_mut().zip(&cache.k_raw[j * dim..(j + 1) * dim]).for_each(|(m, v)| *m += v);
            }
            mean.iter_mut().for_each(|m| *m /= kp as f32);
            rmsnorm_inplace(&mut mean, &qw.k_norm, eps);
            self.rope_global.table(b * kp, &mut cos, &mut sin);
            self.rope_global.apply(&mut mean, &cos, &sin);
            cache.pooled[b * dim..(b + 1) * dim].copy_from_slice(&mean);
        }
        let budget = qc.max_blocks();
        if (pos0 + n) / kp <= budget {
            return None;
        }
        // indexer queries: per-head RMS norm and RoPE at the token's position
        for t in 0..n {
            let (ct, st) = (&self.cos[t * half..(t + 1) * half], &self.sin[t * half..(t + 1) * half]);
            for h in 0..nqh {
                let qh = &mut q[(t * nqh + h) * dim..(t * nqh + h + 1) * dim];
                rmsnorm_inplace(qh, &qw.q_norm, eps);
                self.rope_global.apply(qh, ct, st);
            }
        }
        let pooled = &cache.pooled;
        let scale = 1.0 / (dim as f32).sqrt();
        let mut out: Vec<Vec<u32>> = vec![Vec::new(); n];
        let op = SyncPtr(out.as_mut_ptr());
        let op = &op;
        let q = &q;
        pool.for_each(n, 1, |t, _| {
            let p = pos0 + t;
            let n_vis = (p + 1) / kp;
            // SAFETY: each task writes only its own token's list
            let list = unsafe { &mut *op.0.add(t) };
            if n_vis <= budget {
                *list = (0..=p as u32).collect();
                return;
            }
            // score = sum over heads of relu(q_h · pooled_b), scaled by 1/sqrt(dim)
            let mut scored: Vec<(f32, usize)> = (0..n_vis)
                .map(|b| {
                    let kb = &pooled[b * dim..(b + 1) * dim];
                    let s: f32 = (0..nqh).map(|h| dot_f32(&q[(t * nqh + h) * dim..(t * nqh + h + 1) * dim], kb).max(0.0)).sum();
                    (s * scale, b)
                })
                .collect();
            // best first; ties go to the earlier block
            scored.sort_unstable_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal).then(a.1.cmp(&b.1)));
            let mut blocks: Vec<usize> = scored[..budget].iter().map(|&(_, b)| b).collect();
            blocks.sort_unstable();
            let mut l = Vec::with_capacity(budget * kp + kp);
            for b in blocks {
                l.extend((b * kp) as u32..((b + 1) * kp) as u32);
            }
            l.extend((n_vis * kp) as u32..=p as u32);
            *list = l;
        });
        Some(out)
    }

    /// Full (optionally sliding-window or QSA-selected) attention block of layer `il`: reads
    /// the block input from `self.xn`, appends K/V to the cache and writes the output
    /// projection into `self.o`. `sel` lists, per token, the positions it attends to (QSA);
    /// `None` is causal attention over every earlier position.
    fn full_attention(&mut self, il: usize, slot: usize, n: usize, pos0: usize, sel: Option<&[Vec<u32>]>) {
        let model = self.model.clone();
        let c = &model.cfg;
        let lw = &model.layers[il];
        let pool = &*self.pool.clone();
        let lora = self.lora.clone();
        let lora_ref = lora.as_deref();
        let layer_lora = lora_ref.and_then(|la| la.layers.get(il));
        let swa = c.is_swa(il);
        let (e, qd, kvd, hd) = (c.n_embd, c.q_dim(), c.kv_dim(), c.head_dim);
        let half = c.rope_dim / 2;
        let q_proj_rows = if c.attn_output_gate { 2 * qd } else { qd };
        self.acts.prepare(pool, &self.xn, n, e, &formats_for(&[&lw.wq, &lw.wk, &lw.wv]));
        matmul_multi(
            pool,
            &self.acts,
            &mut [
                MatmulJob { w: &lw.wq, out: &mut self.q[..n * q_proj_rows], ld: q_proj_rows },
                MatmulJob { w: &lw.wk, out: &mut self.k[..n * kvd], ld: kvd },
                MatmulJob { w: &lw.wv, out: &mut self.v[..n * kvd], ld: kvd },
            ],
        );
        for t in 0..n {
            if let Some(b) = &lw.bq {
                add_inplace(&mut self.q[t * q_proj_rows..(t + 1) * q_proj_rows], b);
            }
            if let Some(b) = &lw.bk {
                add_inplace(&mut self.k[t * kvd..(t + 1) * kvd], b);
            }
            if let Some(b) = &lw.bv {
                add_inplace(&mut self.v[t * kvd..(t + 1) * kvd], b);
            }
        }
        if let (Some(la), Some(ll)) = (lora_ref, layer_lora) {
            la.apply(ll.attn_q.as_ref(), &self.xn[..n * e], n, &mut self.q[..n * q_proj_rows]);
            la.apply(ll.attn_k.as_ref(), &self.xn[..n * e], n, &mut self.k[..n * kvd]);
            la.apply(ll.attn_v.as_ref(), &self.xn[..n * e], n, &mut self.v[..n * kvd]);
        }
        if c.attn_output_gate {
            // Unpack interleaved [q_head | gate_head] per head in place.
            for t in 0..n {
                for h in 0..c.n_head {
                    let src = t * q_proj_rows + h * 2 * hd;
                    let dst = t * qd + h * hd;
                    self.q_gate[dst..dst + hd].copy_from_slice(&self.q[src + hd..src + 2 * hd]);
                    self.q.copy_within(src..src + hd, dst);
                }
            }
        }
        let (rope, cos, sin) = match (&self.rope_swa, swa) {
            (Some(r), true) => (r, &self.cos_swa, &self.sin_swa),
            _ => (&self.rope_global, &self.cos, &self.sin),
        };
        // Muse Glimmer: global layers have no positions
        let use_rope = !(c.rope_swa_only && !swa);
        for t in 0..n {
            let (ct, st) = (&cos[t * half..(t + 1) * half], &sin[t * half..(t + 1) * half]);
            for h in 0..c.n_head {
                let qh = &mut self.q[t * qd + h * hd..t * qd + (h + 1) * hd];
                if let Some(w) = &lw.q_norm {
                    rmsnorm_inplace(qh, w, c.rms_eps);
                }
                if use_rope {
                    rope.apply(qh, ct, st);
                }
                qh.iter_mut().for_each(|v| *v *= c.attn_scale);
            }
            for h in 0..c.n_head_kv {
                let kh = &mut self.k[t * kvd + h * hd..t * kvd + (h + 1) * hd];
                if let Some(w) = &lw.k_norm {
                    rmsnorm_inplace(kh, w, c.rms_eps);
                }
                if use_rope {
                    rope.apply(kh, ct, st);
                }
            }
        }
        // Append K/V to the cache.
        let lc = &mut self.cache[slot];
        let turbo = matches!(lc.ty, KvType::Turbo4 | KvType::Turbo4Kv);
        let mut scratch = vec![0.0f32; if turbo { hd } else { 0 }];
        let mut centered = scratch.clone();
        if turbo && !lc.mu_set {
            // fix the centering vectors once, from the first batch this cache sees
            let nkv = c.n_head_kv;
            for h in 0..nkv {
                for d in 0..hd {
                    let (mut sk, mut sv) = (0.0f32, 0.0f32);
                    for t in 0..n {
                        sk += self.k[t * kvd + h * hd + d];
                        sv += self.v[t * kvd + h * hd + d];
                    }
                    lc.mu[h * hd + d] = sk / n as f32;
                    lc.mu[(nkv + h) * hd + d] = sv / n as f32;
                }
            }
            lc.mu_set = true;
        }
        for t in 0..n {
            let slot = (pos0 + t) % lc.slots;
            for h in 0..c.n_head_kv {
                let ks = &self.k[t * kvd + h * hd..t * kvd + (h + 1) * hd];
                let vs = &self.v[t * kvd + h * hd..t * kvd + (h + 1) * hd];
                let row = h * lc.slots + slot;
                match lc.ty {
                    KvType::F16 => {
                        let dst = row * hd;
                        f32_to_f16_slice(ks, &mut lc.k[dst..dst + hd]);
                        f32_to_f16_slice(vs, &mut lc.v[dst..dst + hd]);
                    }
                    KvType::Q8_0 => {
                        let rb = GgmlType::Q8_0.row_bytes(hd);
                        store_q8_0(ks, &mut lc.kq[row * rb..(row + 1) * rb]);
                        store_q8_0(vs, &mut lc.vq[row * rb..(row + 1) * rb]);
                    }
                    KvType::Turbo4 | KvType::Turbo4Kv => {
                        let rb = crate::turbo::row_bytes_4(hd);
                        let rot = lc.rot.as_ref().expect("turbo rotation");
                        let nkv = c.n_head_kv;
                        if lc.ty == KvType::Turbo4 {
                            let rbk = GgmlType::Q8_0.row_bytes(hd);
                            store_q8_0(ks, &mut lc.kq[row * rbk..(row + 1) * rbk]);
                        } else {
                            for ((o, x), m) in centered.iter_mut().zip(ks).zip(&lc.mu[h * hd..(h + 1) * hd]) {
                                *o = x - m;
                            }
                            crate::turbo::quantize_4(rot, &centered, &mut scratch, &mut lc.kq[row * rb..(row + 1) * rb]);
                        }
                        for ((o, x), m) in centered.iter_mut().zip(vs).zip(&lc.mu[(nkv + h) * hd..(nkv + h + 1) * hd]) {
                            *o = x - m;
                        }
                        crate::turbo::quantize_4(rot, &centered, &mut scratch, &mut lc.vq[row * rb..(row + 1) * rb]);
                    }
                }
            }
        }
        let window = if swa { c.swa_window } else { 0 };
        attention(
            pool,
            c.n_head,
            c.n_head_kv,
            hd,
            n,
            pos0,
            window,
            c.attn_softcap,
            lw.sinks.as_deref(),
            &self.q,
            &self.cache[slot],
            &mut self.att,
            &mut self.scores,
            self.n_ctx,
            sel,
        );
        if let Some(wg) = &lw.wgate {
            // separate output gate from the block input (Muse Glimmer)
            self.acts.prepare(pool, &self.xn, n, e, &formats_for(&[wg]));
            matmul(pool, &self.acts, wg, &mut self.q_gate[..n * qd]);
            if let (Some(la), Some(ll)) = (lora_ref, layer_lora) {
                la.apply(ll.in_proj_z.as_ref(), &self.xn[..n * e], n, &mut self.q_gate[..n * qd]);
            }
        }
        if c.attn_output_gate || lw.wgate.is_some() {
            for (a, &g) in self.att[..n * qd].iter_mut().zip(&self.q_gate[..n * qd]) {
                *a *= 1.0 / (1.0 + (-g).exp());
            }
        }
        self.acts.prepare(pool, &self.att, n, qd, &formats_for(&[&lw.wo]));
        matmul(pool, &self.acts, &lw.wo, &mut self.o[..n * e]);
        if let (Some(la), Some(ll)) = (lora_ref, layer_lora) {
            la.apply(ll.attn_output.as_ref(), &self.att[..n * qd], n, &mut self.o[..n * e]);
        }
        if let Some(b) = &lw.bo {
            self.o[..n * e].chunks_exact_mut(e).for_each(|r| add_inplace(r, b));
        }
    }
}

impl Backend for CpuBackend {
    fn name(&self) -> String {
        let (batch, decode) = self.pool.thread_split();
        let threads = if batch == decode { format!("{batch}") } else { format!("{batch}/{decode}") };
        format!("CPU ({threads} threads, {})", crate::kernels::CpuFeatures::get().kernel_name())
    }
    fn max_batch(&self) -> usize {
        self.max_batch
    }
    fn n_ctx(&self) -> usize {
        self.n_ctx
    }
    fn forward(&mut self, tokens: &[u32], pos: usize, all_logits: bool, logits: &mut [f32]) -> Result<()> {
        self.hidden_rows = 0;
        if let (Some(m), Some(st)) = (self.model.inkling.as_ref(), self.ink.as_mut()) {
            if tokens.is_empty() || tokens.len() > self.max_batch || pos + tokens.len() > self.n_ctx {
                bail!(Runtime, "batch of {} at {pos} exceeds the batch size {} or context {}", tokens.len(), self.max_batch, self.n_ctx);
            }
            if self.lora.is_some() {
                bail!(Unsupported, "LoRA adapters on Inkling 2 models");
            }
            let pool = self.pool.clone();
            if tokens.len() == 1 {
                return pool.decode(|| m.forward(&self.model, &pool, st, tokens, pos, all_logits, logits));
            }
            return m.forward(&self.model, &pool, st, tokens, pos, all_logits, logits);
        }
        if tokens.len() == 1 {
            let pool = self.pool.clone();
            return pool.decode(|| self.forward_impl(tokens, pos, all_logits, logits));
        }
        self.forward_impl(tokens, pos, all_logits, logits)
    }
    fn hidden(&self) -> Option<&[f32]> {
        if let Some(st) = &self.ink {
            return (!st.hidden.is_empty()).then_some(&st.hidden[..]);
        }
        (self.hidden_rows > 0).then(|| &self.xn[..self.hidden_rows * self.model.cfg.n_embd])
    }
    fn set_layer_order(&mut self, order: &[usize]) -> Result<()> {
        CpuBackend::set_layer_order(self, order)
    }
    fn set_lora(&mut self, lora: Option<Arc<LoraAdapter>>) -> Result<()> {
        CpuBackend::set_lora(self, lora);
        Ok(())
    }
    fn stream_stats(&self) -> Option<StreamStats> {
        CpuBackend::stream_stats(self)
    }
}

/// `out = down(act(gate·x) * up·x)` for `n` rows of `x`, with optional LoRA adapters.
#[allow(clippy::too_many_arguments)]
fn dense_ffn_triples(
    pool: &ThreadPool,
    acts: &mut QuantActs,
    d: &DenseFfn,
    x: &[f32],
    n: usize,
    act: Activation,
    gate: &mut [f32],
    up: &mut [f32],
    out: &mut [f32],
    lora: Option<&LoraAdapter>,
    g_lora: Option<&LoraPair>,
    u_lora: Option<&LoraPair>,
    d_lora: Option<&LoraPair>,
    bias: FfnBias<'_>,
) {
    let (e, ff) = (d.gate.cols, d.gate.rows);
    acts.prepare(pool, x, n, e, &formats_for(&[&d.gate, &d.up]));
    matmul_multi(
        pool,
        acts,
        &mut [MatmulJob { w: &d.gate, out: &mut gate[..n * ff], ld: ff }, MatmulJob { w: &d.up, out: &mut up[..n * ff], ld: ff }],
    );
    if let Some(la) = lora {
        la.apply(g_lora, x, n, &mut gate[..n * ff]);
        la.apply(u_lora, x, n, &mut up[..n * ff]);
    }
    for (b, y) in [(bias.gate, &mut gate[..n * ff]), (bias.up, &mut up[..n * ff])] {
        if let Some(b) = b {
            y.chunks_exact_mut(ff).for_each(|r| add_inplace(r, b));
        }
    }
    {
        let gp = SyncPtr(gate.as_mut_ptr());
        let up = &*up;
        let chunk = 1024;
        pool.for_each((n * ff).div_ceil(chunk), 4, |ci, _| {
            let s = ci * chunk;
            let end = (s + chunk).min(n * ff);
            let g = unsafe { std::slice::from_raw_parts_mut(gp.get().add(s), end - s) };
            match act {
                Activation::Silu => g.iter_mut().zip(&up[s..end]).for_each(|(a, b)| *a = silu(*a) * b),
                Activation::GeluTanh => g.iter_mut().zip(&up[s..end]).for_each(|(a, b)| *a = gelu_tanh(*a) * b),
                Activation::SwigluOai => g.iter_mut().zip(&up[s..end]).for_each(|(a, b)| *a = swiglu_oai(*a, *b)),
            }
        });
    }
    acts.prepare(pool, gate, n, ff, &formats_for(&[&d.down]));
    matmul(pool, acts, &d.down, &mut out[..n * e]);
    if let Some(la) = lora {
        la.apply(d_lora, &gate[..n * ff], n, &mut out[..n * e]);
    }
    if let Some(b) = bias.down {
        out[..n * e].chunks_exact_mut(e).for_each(|r| add_inplace(r, b));
    }
}

/// gpt-oss clamped SwiGLU of one gate/up pair (ggml `swiglu_oai`).
#[inline]
pub fn swiglu_oai(g: f32, u: f32) -> f32 {
    use crate::model::config::{SWIGLU_OAI_ALPHA, SWIGLU_OAI_LIMIT};
    let x = g.min(SWIGLU_OAI_LIMIT);
    let y = u.clamp(-SWIGLU_OAI_LIMIT, SWIGLU_OAI_LIMIT);
    x / (1.0 + (SWIGLU_OAI_ALPHA * -x).exp()) * (y + 1.0)
}

/// The MoE layers `il + 1 ..= il + depth`, with their distance from `il`.
fn moe_lookahead(model: &Model, il: usize, depth: usize) -> Vec<(usize, &MoeFfn, usize)> {
    (1..=depth)
        .filter_map(|d| match model.layers.get(il + d).map(|l| &l.ffn) {
            Some(Ffn::Moe(m)) => Some((il + d, m, d)),
            _ => None,
        })
        .collect()
}

/// TokenWing-style 2-layer lookahead: predict top-k experts for a future MoE layer
/// from the current residual stream so streaming only prefetches likely experts.
fn predict_moe_experts(pool: &ThreadPool, acts: &mut QuantActs, m: &MoeFfn, x: &[f32], n: usize, logits: &mut [f32]) -> Vec<usize> {
    let e = m.router.cols;
    let ne = m.router.rows;
    acts.prepare(pool, x, n, e, &formats_for(&[&m.router]));
    matmul(pool, acts, &m.router, &mut logits[..n * ne]);
    let mut picked = Vec::with_capacity(n * m.n_used);
    let mut idx: Vec<usize> = (0..ne).collect();
    for t in 0..n {
        let l = &logits[t * ne..(t + 1) * ne];
        idx.sort_unstable_by(|&a, &b| l[b].partial_cmp(&l[a]).unwrap_or(std::cmp::Ordering::Equal).then(a.cmp(&b)));
        picked.extend_from_slice(&idx[..m.n_used.min(ne)]);
    }
    picked.sort_unstable();
    picked.dedup();
    picked
}

/// Hyper-connection mixer (Qwen4, llama.cpp `build_hc_mix`): RMS-normalize every stream
/// with its own gammas, compute the gate `up(silu(down(xn) / n))`, and write the mean over
/// the streams of `xn ⊙ sigmoid(gate)` into `out` (`[rows × n_embd]`). If the mixer has
/// inject weights, `sc.inj` receives `inject(xn) / n` (`[rows × n]`).
#[allow(clippy::too_many_arguments)]
fn hc_mix(
    pool: &ThreadPool,
    acts: &mut QuantActs,
    h: &HcWeights,
    x: &[f32],
    rows: usize,
    nh: usize,
    e: usize,
    eps: f32,
    sc: &mut HcScratch,
    out: &mut [f32],
) {
    let hd = nh * e;
    let lr = h.down.rows;
    for t in 0..rows {
        for st in 0..nh {
            let o = t * hd + st * e;
            rmsnorm(&mut sc.xn[o..o + e], &x[o..o + e], &h.norm[st * e..(st + 1) * e], eps);
        }
    }
    let inv = 1.0 / nh as f32;
    match &h.inject {
        Some(inj) => {
            acts.prepare(pool, &sc.xn, rows, hd, &formats_for(&[&h.down, inj]));
            matmul_multi(
                pool,
                acts,
                &mut [
                    MatmulJob { w: &h.down, out: &mut sc.lo[..rows * lr], ld: lr },
                    MatmulJob { w: inj, out: &mut sc.inj[..rows * nh], ld: nh },
                ],
            );
            sc.inj[..rows * nh].iter_mut().for_each(|v| *v *= inv);
        }
        None => {
            acts.prepare(pool, &sc.xn, rows, hd, &formats_for(&[&h.down]));
            matmul(pool, acts, &h.down, &mut sc.lo[..rows * lr]);
        }
    }
    sc.lo[..rows * lr].iter_mut().for_each(|v| *v = silu(*v * inv));
    acts.prepare(pool, &sc.lo, rows, lr, &formats_for(&[&h.up]));
    matmul(pool, acts, &h.up, &mut sc.gate[..rows * hd]);
    for t in 0..rows {
        let o = &mut out[t * e..(t + 1) * e];
        o.fill(0.0);
        for st in 0..nh {
            let base = t * hd + st * e;
            for i in 0..e {
                let g = sc.gate[base + i];
                o[i] += sc.xn[base + i] / (1.0 + (-g).exp());
            }
        }
        o.iter_mut().for_each(|v| *v *= inv);
    }
}

/// Add a block output back to every residual stream, stream `s` scaled by `2·sigmoid(inj_s)`
/// (llama.cpp `build_hc_combine`).
fn hc_combine(x: &mut [f32], block: &[f32], inj: &[f32], rows: usize, nh: usize, e: usize) {
    for t in 0..rows {
        let b = &block[t * e..(t + 1) * e];
        for st in 0..nh {
            let w = 2.0 / (1.0 + (-inj[t * nh + st]).exp());
            let xs = &mut x[(t * nh + st) * e..(t * nh + st + 1) * e];
            xs.iter_mut().zip(b).for_each(|(a, v)| *a += w * v);
        }
    }
}

/// Qwen3.5 Gated DeltaNet forward pass updating rolling `conv_buf` and recurrent `ssm_state`.
#[allow(clippy::too_many_arguments)]
fn delta_forward(
    pool: &ThreadPool,
    acts: &mut QuantActs,
    dl: &DeltaLayerWeights,
    dc: &DeltaConfig,
    ds: &mut DeltaState,
    x: &[f32],
    n: usize,
    eps: f32,
    out: &mut [f32],
    lora: Option<&LoraAdapter>,
    layer_lora: Option<&LayerLora>,
) {
    let e = dl.in_proj_qkv.cols;
    let (nk, nv, dk, dv) = (dc.n_k_heads, dc.n_v_heads, dc.k_head_dim, dc.v_head_dim);
    let (kd, vd, cd) = (dc.key_dim(), dc.value_dim(), dc.conv_dim());
    let k_size = dc.conv_kernel;
    let mut mixed = vec![0.0f32; n * cd];
    let mut z = vec![0.0f32; n * vd];
    let mut b_raw = vec![0.0f32; n * nv];
    let mut a_raw = vec![0.0f32; n * nv];

    acts.prepare(pool, x, n, e, &formats_for(&[&dl.in_proj_qkv, &dl.in_proj_z, &dl.in_proj_b, &dl.in_proj_a]));
    matmul_multi(
        pool,
        acts,
        &mut [
            MatmulJob { w: &dl.in_proj_qkv, out: &mut mixed, ld: cd },
            MatmulJob { w: &dl.in_proj_z, out: &mut z, ld: vd },
            MatmulJob { w: &dl.in_proj_b, out: &mut b_raw, ld: nv },
            MatmulJob { w: &dl.in_proj_a, out: &mut a_raw, ld: nv },
        ],
    );
    if let (Some(la), Some(ll)) = (lora, layer_lora) {
        la.apply(ll.in_proj_qkv.as_ref(), x, n, &mut mixed);
        la.apply(ll.in_proj_z.as_ref(), x, n, &mut z);
    }

    // Causal conv1d across [conv_buf | mixed], then update rolling conv_buf.
    let hist = k_size.saturating_sub(1);
    let mut conv_in = Vec::with_capacity((hist + n) * cd);
    conv_in.extend_from_slice(&ds.conv_buf);
    conv_in.extend_from_slice(&mixed);
    let mut act = vec![0.0f32; n * cd];
    for t in 0..n {
        for c in 0..cd {
            let mut sum = 0.0f32;
            for j in 0..k_size {
                sum += conv_in[(t + j) * cd + c] * dl.conv_w[c * k_size + j];
            }
            act[t * cd + c] = silu(sum);
        }
    }
    if hist > 0 {
        let total = hist + n;
        ds.conv_buf.copy_from_slice(&conv_in[(total - hist) * cd..total * cd]);
    }

    let qs = 1.0 / (dk as f32).sqrt();
    let ratio = nv / nk.max(1);
    let llama_layout = dc.variant == DeltaVariant::Qwen4;
    let mut o_all = vec![0.0f32; n * vd];
    let mut u = vec![0.0f32; dv];
    for t in 0..n {
        let row = &act[t * cd..(t + 1) * cd];
        // L2-normalize q and k per k-head
        let mut qn = vec![0.0f32; kd];
        let mut kn = vec![0.0f32; kd];
        for kh in 0..nk {
            let qsrc = &row[kh * dk..(kh + 1) * dk];
            let ksrc = &row[kd + kh * dk..kd + (kh + 1) * dk];
            let l2_eps = if llama_layout { eps } else { 1e-6 };
            let qinv = 1.0 / (dot_f32(qsrc, qsrc) + l2_eps).sqrt();
            let kinv = 1.0 / (dot_f32(ksrc, ksrc) + l2_eps).sqrt();
            for j in 0..dk {
                qn[kh * dk + j] = qsrc[j] * qinv * qs;
                kn[kh * dk + j] = ksrc[j] * kinv;
            }
        }
        let vt_all = &row[2 * kd..];
        for h in 0..nv {
            // llama.cpp GGUFs tile the value heads over the key heads
            let kh = if llama_layout { h % nk } else { h / ratio };
            let qt = &qn[kh * dk..(kh + 1) * dk];
            let kt = &kn[kh * dk..(kh + 1) * dk];
            let vt = &vt_all[h * dv..(h + 1) * dv];
            let be = 1.0 / (1.0 + (-b_raw[t * nv + h]).exp());
            let ax = a_raw[t * nv + h] + dl.dt_bias[h];
            let sp = if ax > 20.0 { ax } else { ax.exp().ln_1p() };
            // the qwen4exp converter stores ssm_a = -exp(A_log)
            let al = if llama_layout { (dl.a_log[h] * sp).exp() } else { (-dl.a_log[h].exp() * sp).exp() };
            let s = &mut ds.ssm_state[h * dv * dk..(h + 1) * dv * dk];
            for i in 0..dv {
                let srow = &mut s[i * dk..(i + 1) * dk];
                let mut sk = 0.0f32;
                for j in 0..dk {
                    srow[j] *= al;
                    sk += srow[j] * kt[j];
                }
                u[i] = vt[i] - sk;
                let c = be * u[i];
                for j in 0..dk {
                    srow[j] += c * kt[j];
                }
            }
            let oh = &mut o_all[(t * nv + h) * dv..(t * nv + h + 1) * dv];
            for i in 0..dv {
                oh[i] = dot_f32(&s[i * dk..(i + 1) * dk], qt);
            }
        }
    }

    // Gated RMSNorm per value head + silu(z) (Qwen3.5) or sigmoid(z) (Qwen4) -> out_proj.
    for t in 0..n {
        for h in 0..nv {
            let off = (t * nv + h) * dv;
            rmsnorm_inplace(&mut o_all[off..off + dv], &dl.norm_w, eps);
            for i in 0..dv {
                let zv = z[t * vd + h * dv + i];
                o_all[off + i] *= if llama_layout { 1.0 / (1.0 + (-zv).exp()) } else { silu(zv) };
            }
        }
    }
    acts.prepare(pool, &o_all, n, vd, &formats_for(&[&dl.out_proj]));
    matmul(pool, acts, &dl.out_proj, out);
    if let (Some(la), Some(ll)) = (lora, layer_lora) {
        la.apply(ll.ssm_out.as_ref(), &o_all, n, out);
    }
}

/// Where a MoE block gets its routed experts, and whom it tells what the next layers will
/// probably need.
pub(crate) struct MoeIo<'a> {
    /// RAM expert cache and this block's layer (`None`: experts are read through the
    /// memory map).
    pub stream: Option<(&'a ExpertStreamer, usize)>,
    /// Later MoE layers to predict, with their distance from this one.
    pub look: Vec<(usize, &'a MoeFfn, usize)>,
    /// Receives `(layer, predicted experts, distance)`.
    pub on_predict: Option<&'a mut PredictSink<'a>>,
}

/// Callback receiving `(layer, predicted experts, distance)`.
pub(crate) type PredictSink<'a> = dyn FnMut(usize, &[usize], usize) + 'a;

/// Batches up to this size predict the next layers' experts (larger ones are prompt
/// chunks, which read each expert once per layer anyway).
const PREDICT_MAX_TOKENS: usize = 4;

/// Mixture of experts: softmax router → top-k → (optionally renormalized) weighted sum of
/// expert FFNs, plus an optional gated shared expert. Tokens are grouped per expert so
/// each selected expert's weights are streamed once per batch. The weighted sum always
/// runs in expert order, so streaming does not change the result.
#[allow(clippy::too_many_arguments)]
fn moe_ffn(
    pool: &ThreadPool,
    acts: &mut QuantActs,
    m: &MoeFfn,
    x: &[f32],
    n: usize,
    act: Activation,
    sc: &mut MoeScratch,
    gate: &mut [f32],
    up: &mut [f32],
    out: &mut [f32],
    lora: Option<&LoraAdapter>,
    layer_lora: Option<&LayerLora>,
    io: MoeIo<'_>,
) {
    let e = m.router.cols;
    let ne = m.router.rows;
    acts.prepare(pool, x, n, e, &formats_for(&[&m.router]));
    matmul(pool, acts, &m.router, &mut sc.logits[..n * ne]);
    if let Some(b) = &m.router_bias {
        sc.logits[..n * ne].chunks_exact_mut(ne).for_each(|r| add_inplace(r, b));
    }
    // routing
    let mut assign: Vec<Vec<(usize, f32)>> = vec![Vec::new(); ne];
    let mut idx: Vec<usize> = (0..ne).collect();
    for t in 0..n {
        let l = &mut sc.logits[t * ne..(t + 1) * ne];
        for (i, w) in route(m, l, &mut idx) {
            assign[i].push((t, w));
        }
    }
    let mut needed: Vec<usize> = (0..ne).filter(|&x| !assign[x].is_empty()).collect();
    // Streaming: experts already in RAM first, then the rest, in windows that fit the
    // layer's slots. The first window is pinned now, so its reads overlap the shared
    // expert; each next window is pinned (its reads start) while the current one computes.
    let mut windows: Vec<Vec<usize>> = Vec::new();
    let mut acquired = None;
    if let Some((st, layer)) = io.stream {
        let res = st.resident(layer, &needed);
        let mut order: Vec<usize> = needed.iter().zip(&res).filter(|(_, &r)| r).map(|(&x, _)| x).collect();
        order.extend(needed.iter().zip(&res).filter(|(_, &r)| !r).map(|(&x, _)| x));
        needed = order;
        let w = st.window(layer);
        let chunk = if needed.len() <= w { w } else { (w / 2).max(1) };
        windows = needed.chunks(chunk).map(|c| c.to_vec()).collect();
        windows.reverse();
        acquired = windows.pop().map(|c| (st.acquire(layer, &c), c));
    }

    // shared expert first: its output helps predict the next layers (TokenWing)
    if let Some(sh) = &m.shared {
        dense_ffn_triples(
            pool,
            acts,
            sh,
            x,
            n,
            act,
            gate,
            up,
            &mut sc.ys[..n * e],
            lora,
            layer_lora.and_then(|ll| ll.ffn_gate_shexp.as_ref()),
            layer_lora.and_then(|ll| ll.ffn_up_shexp.as_ref()),
            layer_lora.and_then(|ll| ll.ffn_down_shexp.as_ref()),
            FfnBias::default(),
        );
        for t in 0..n {
            let xt = &x[t * e..(t + 1) * e];
            let scale = m.shared_gate.as_ref().map(|g| 1.0 / (1.0 + (-crate::kernels::dot_f32(g, xt)).exp())).unwrap_or(1.0);
            sc.ys[t * e..(t + 1) * e].iter_mut().for_each(|y| *y *= scale);
        }
    }
    if let Some(cb) = io.on_predict {
        if !io.look.is_empty() && n <= PREDICT_MAX_TOKENS {
            // prediction input: this layer's input plus its shared-expert output
            let mut pin = x[..n * e].to_vec();
            if m.shared.is_some() {
                pin.iter_mut().zip(&sc.ys[..n * e]).for_each(|(a, b)| *a += b);
            }
            for &(layer, next, dist) in &io.look {
                let mut lg = vec![0.0f32; n * next.router.rows];
                let preds = predict_moe_experts(pool, acts, next, &pin, n, &mut lg);
                cb(layer, &preds, dist);
            }
        }
    }

    // routed experts, each output kept until the weighted sum
    let rows_before: Vec<usize> = assign
        .iter()
        .scan(0, |acc, l| {
            let r = *acc;
            *acc += l.len();
            Some(r)
        })
        .collect();
    let total_rows: usize = assign.iter().map(|l| l.len()).sum();
    if sc.yall.len() < total_rows * e {
        sc.yall.resize(total_rows * e, 0.0);
    }
    let compute = |ex: usize, ffn: &DenseFfn, sc: &mut MoeScratch, acts: &mut QuantActs, gate: &mut [f32], up: &mut [f32]| {
        let list = &assign[ex];
        let k = list.len();
        for (j, &(t, _)) in list.iter().enumerate() {
            sc.xg[j * e..(j + 1) * e].copy_from_slice(&x[t * e..(t + 1) * e]);
        }
        let ex_lora: Option<&ExpertLora> = layer_lora.and_then(|ll| ll.experts.get(ex));
        let r0 = rows_before[ex];
        dense_ffn_triples(
            pool,
            acts,
            ffn,
            &sc.xg[..k * e],
            k,
            act,
            gate,
            up,
            &mut sc.yall[r0 * e..(r0 + k) * e],
            lora,
            ex_lora.and_then(|el| el.gate.as_ref()),
            ex_lora.and_then(|el| el.up.as_ref()),
            ex_lora.and_then(|el| el.down.as_ref()),
            m.exp_bias.as_ref().map(|b| b.of(ex)).unwrap_or_default(),
        );
    };
    match io.stream {
        Some((st, layer)) => {
            let mut cur = acquired;
            while let Some((a, list)) = cur.take() {
                let next = windows.pop().map(|c| (st.acquire(layer, &c), c));
                for &ex in &list {
                    let [g, u, d] = st.weights(&a, ex);
                    compute(ex, &DenseFfn { gate: g, up: u, down: d }, sc, acts, gate, up);
                }
                st.release(a);
                cur = next;
            }
        }
        None => {
            for &ex in &needed {
                compute(ex, &m.experts[ex], sc, acts, gate, up);
            }
        }
    }
    out[..n * e].fill(0.0);
    for (ex, list) in assign.iter().enumerate() {
        let r0 = rows_before[ex];
        for (j, &(t, w)) in list.iter().enumerate() {
            out[t * e..(t + 1) * e].iter_mut().zip(&sc.yall[(r0 + j) * e..(r0 + j + 1) * e]).for_each(|(o, y)| *o += w * y);
        }
    }
    if m.shared.is_some() {
        for t in 0..n {
            out[t * e..(t + 1) * e].iter_mut().zip(&sc.ys[t * e..(t + 1) * e]).for_each(|(o, y)| *o += y);
        }
    }
}

/// The experts one token uses and their weights, from its router logits `l` (overwritten).
pub fn route(m: &MoeFfn, l: &mut [f32], idx: &mut [usize]) -> Vec<(usize, f32)> {
    let by_desc = |l: &[f32], idx: &mut [usize]| {
        idx.sort_unstable_by(|&a, &b| l[b].partial_cmp(&l[a]).unwrap_or(std::cmp::Ordering::Equal).then(a.cmp(&b)))
    };
    match m.gating {
        MoeGating::Softmax => {
            crate::ops::softmax(l);
            by_desc(l, idx);
            let top = &idx[..m.n_used];
            let norm = if m.norm_topk { top.iter().map(|&i| l[i]).sum::<f32>() } else { 1.0 };
            top.iter().map(|&i| (i, if m.unit_weights { 1.0 } else { l[i] / norm })).collect()
        }
        MoeGating::SoftmaxWeight => {
            by_desc(l, idx);
            let top = &idx[..m.n_used];
            let mut w: Vec<f32> = top.iter().map(|&i| l[i]).collect();
            crate::ops::softmax(&mut w);
            top.iter().zip(w).map(|(&i, w)| (i, if m.unit_weights { 1.0 } else { w })).collect()
        }
    }
}

/// `x / rms(x)` (an RMS norm without a weight).
pub fn rmsnorm_noweight(x: &mut [f32], eps: f32) {
    let ms = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let s = 1.0 / (ms + eps).sqrt();
    x.iter_mut().for_each(|v| *v *= s);
}

fn add_inplace(x: &mut [f32], b: &[f32]) {
    x.iter_mut().zip(b).for_each(|(a, b)| *a += b);
}

fn residual_add(x: &mut [f32], y: &[f32], scale: f32) {
    if scale == 1.0 {
        x.iter_mut().zip(y).for_each(|(a, b)| *a += b);
    } else {
        x.iter_mut().zip(y).for_each(|(a, b)| *a += b * scale);
    }
}

fn par_rmsnorm(pool: &ThreadPool, out: &mut [f32], x: &[f32], w: &[f32], n: usize, e: usize, eps: f32) {
    if n == 1 {
        rmsnorm(&mut out[..e], &x[..e], w, eps);
        return;
    }
    let op = SyncPtr(out.as_mut_ptr());
    pool.for_each(n, 1, |t, _| {
        let o = unsafe { std::slice::from_raw_parts_mut(op.get().add(t * e), e) };
        rmsnorm(o, &x[t * e..(t + 1) * e], w, eps);
    });
}

/// Causal (optionally sliding-window) multi-head attention with grouped-query KV heads.
#[allow(clippy::too_many_arguments)]
fn attention(
    pool: &ThreadPool,
    n_head: usize,
    n_head_kv: usize,
    hd: usize,
    n_tok: usize,
    pos0: usize,
    window: usize,
    softcap: Option<f32>,
    sinks: Option<&[f32]>,
    q: &[f32],
    cache: &LayerCache,
    out: &mut [f32],
    scores: &mut [f32],
    n_ctx: usize,
    sel: Option<&[Vec<u32>]>,
) {
    let qd = n_head * hd;
    let group = n_head / n_head_kv;
    let out_p = SyncPtr(out.as_mut_ptr());
    let sc_p = SyncPtr(scores.as_mut_ptr());
    let slots = cache.slots;
    pool.for_each(n_tok * n_head, 1, |task, tid| {
        let t = task / n_head;
        let h = task % n_head;
        let g = h / group;
        let p = pos0 + t;
        let start = if window > 0 { (p + 1).saturating_sub(window) } else { 0 };
        // QSA: attend only to the listed positions
        let list = sel.map(|l| l[t].as_slice());
        let len = list.map_or(p + 1 - start, |l| l.len());
        let pos_at = |i: usize| list.map_or(start + i, |l| l[i] as usize);
        let qh = &q[t * qd + h * hd..t * qd + (h + 1) * hd];
        let sc = unsafe { std::slice::from_raw_parts_mut(sc_p.get().add(tid * n_ctx), len) };
        // row bytes of keys and of values (they differ for Turbo4: Q8_0 keys)
        let (rbk, rb) = match cache.ty {
            KvType::Turbo4Kv => (crate::turbo::row_bytes_4(hd), crate::turbo::row_bytes_4(hd)),
            KvType::Turbo4 => (GgmlType::Q8_0.row_bytes(hd), crate::turbo::row_bytes_4(hd)),
            _ => (GgmlType::Q8_0.row_bytes(hd), GgmlType::Q8_0.row_bytes(hd)),
        };
        // TurboQuant keys: work in the rotated domain (rotation is orthogonal, so q·k = Rq·Rk)
        let mut qrot = [0.0f32; 512];
        if let (Some(rot), KvType::Turbo4Kv) = (&cache.rot, cache.ty) {
            qrot[..hd].copy_from_slice(qh);
            rot.apply(&mut qrot[..hd]);
        }
        // For the Q8_0 cache the query is quantized once so scores use int8 dot kernels.
        let mut qq = [BlockQ8_0::default(); 16];
        let nqb = hd / QK;
        match cache.ty {
            KvType::Q8_0 | KvType::Turbo4 => quantize_row_q8_0(qh, &mut qq[..nqb]),
            KvType::Turbo4Kv => quantize_row_q8_0(&qrot[..hd], &mut qq[..nqb]),
            KvType::F16 => {}
        }
        // TurboQuant keys are stored centered: add back q·μ_k (the same for every key)
        let q_mu = if cache.ty == KvType::Turbo4Kv { crate::kernels::dot_f32(qh, &cache.mu[g * hd..(g + 1) * hd]) } else { 0.0 };
        let mut max = f32::NEG_INFINITY;
        for (i, s) in sc.iter_mut().enumerate() {
            let slot = pos_at(i) % slots;
            let row = g * slots + slot;
            let mut v = match cache.ty {
                KvType::F16 => dot_f16_f32(&cache.k[row * hd..(row + 1) * hd], qh),
                KvType::Q8_0 | KvType::Turbo4 => {
                    vec_dot(GgmlType::Q8_0, &cache.kq[row * rbk..(row + 1) * rbk], ActRow::Q8_0(&qq[..nqb]), hd)
                }
                KvType::Turbo4Kv => q_mu + crate::turbo::dot_rotated_4(&qq[..nqb], &cache.kq[row * rbk..(row + 1) * rbk]),
            };
            if let Some(cap) = softcap {
                v = cap * (v / cap).tanh();
            }
            *s = v;
            max = max.max(v);
        }
        // a sink is one more softmax entry, with no value
        let sink = sinks.map(|s| s[h]);
        if let Some(s) = sink {
            max = max.max(s);
        }
        let mut sum = 0.0f32;
        for s in sc.iter_mut() {
            *s = (*s - max).exp();
            sum += *s;
        }
        if let Some(s) = sink {
            sum += (s - max).exp();
        }
        let inv = 1.0 / sum;
        let o = unsafe { std::slice::from_raw_parts_mut(out_p.get().add(t * qd + h * hd), hd) };
        o.fill(0.0);
        for (i, &s) in sc.iter().enumerate() {
            let row = g * slots + pos_at(i) % slots;
            match cache.ty {
                KvType::F16 => axpy_f16(o, s * inv, &cache.v[row * hd..(row + 1) * hd]),
                KvType::Q8_0 => axpy_q8_0(o, s * inv, &cache.vq[row * rb..(row + 1) * rb]),
                KvType::Turbo4 | KvType::Turbo4Kv => crate::turbo::axpy_rotated_4(o, s * inv, &cache.vq[row * rb..(row + 1) * rb]),
            }
        }
        if let Some(rot) = &cache.rot {
            rot.apply_inverse(o);
            // values are stored centered; the attention weights sum to one
            let mv = &cache.mu[(n_head_kv + g) * hd..(n_head_kv + g + 1) * hd];
            o.iter_mut().zip(mv).for_each(|(a, m)| *a += m);
        }
    });
}

/// Quantize one head vector into Q8_0 blocks (ggml layout).
fn store_q8_0(x: &[f32], dst: &mut [u8]) {
    for (xb, ob) in x.chunks_exact(QK).zip(dst.chunks_exact_mut(34)) {
        let amax = xb.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let d = amax / 127.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        ob[..2].copy_from_slice(&half::f16::from_f32(d).to_bits().to_le_bytes());
        for (q, &v) in ob[2..].iter_mut().zip(xb) {
            *q = ((v * id).round() as i32).clamp(-127, 127) as i8 as u8;
        }
    }
}

/// `y += a * dequant(row)` for a Q8_0 row.
#[inline]
fn axpy_q8_0(y: &mut [f32], a: f32, row: &[u8]) {
    for (yb, b) in y.chunks_exact_mut(QK).zip(row.chunks_exact(34)) {
        let s = a * fp16_to_f32(u16::from_le_bytes([b[0], b[1]]));
        for (o, &q) in yb.iter_mut().zip(&b[2..]) {
            *o += s * (q as i8) as f32;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::threadpool::PoolConfig;

    /// Rotated-domain attention over a TurboQuant cache must equal ordinary attention over
    /// an f16 cache holding the reconstructed (dequantized) keys and values.
    #[test]
    fn turbo_attention_equals_attention_over_reconstruction() {
        let (n_head, n_kv, hd, slots) = (4, 2, 64, 24);
        let rot = crate::turbo::Rotation::new(hd, crate::turbo::KV_SEED);
        let rb = crate::turbo::row_bytes_4(hd);
        let mut s = 0x1234_5678u64;
        let mut rnd = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 40) as f32 / (1u64 << 24) as f32 - 0.5
        };
        let mut tq = LayerCache {
            k: vec![],
            v: vec![],
            kq: vec![0; n_kv * slots * rb],
            vq: vec![0; n_kv * slots * rb],
            slots,
            ty: KvType::Turbo4Kv,
            rot: Some(rot.clone()),
            // large centering vectors (a key bias like Qwen2's): must be exactly undone
            mu: (0..2 * n_kv * hd).map(|_| 4.0 * rnd()).collect(),
            mu_set: true,
        };
        let mut f = LayerCache {
            k: vec![0; n_kv * slots * hd],
            v: vec![0; n_kv * slots * hd],
            kq: vec![],
            vq: vec![],
            slots,
            ty: KvType::F16,
            rot: None,
            mu: Vec::new(),
            mu_set: false,
        };
        let (mut scratch, mut rec) = (vec![0.0; hd], vec![0.0; hd]);
        for row in 0..n_kv * slots {
            let head = row / slots;
            for (which, (dst_q, dst_f)) in [(&mut tq.kq, &mut f.k), (&mut tq.vq, &mut f.v)].into_iter().enumerate() {
                let x: Vec<f32> = (0..hd).map(|_| 3.0 * rnd()).collect();
                let r = &mut dst_q[row * rb..(row + 1) * rb];
                crate::turbo::quantize_4(&rot, &x, &mut scratch, r);
                crate::turbo::dequantize_4(&rot, r, &mut rec);
                // the f16 reference holds what the turbo cache represents: code + μ
                let mu = &tq.mu[(which * n_kv + head) * hd..(which * n_kv + head + 1) * hd];
                rec.iter_mut().zip(mu).for_each(|(a, m)| *a += m);
                f32_to_f16_slice(&rec, &mut dst_f[row * hd..(row + 1) * hd]);
            }
        }
        let pool = ThreadPool::new(PoolConfig { n_threads: 2, cores: vec![], spin: std::time::Duration::from_micros(10) });
        let n_tok = 3;
        // moderate scores: the query is int8-quantized for the dot products (as for Q8_0 KV)
        let q: Vec<f32> = (0..n_tok * n_head * hd).map(|_| 0.2 * rnd()).collect();
        let (mut oa, mut ob) = (vec![0.0; q.len()], vec![0.0; q.len()]);
        let mut sc = vec![0.0; 2 * slots];
        // without and with soft-capping (where adding q·μ back is what keeps it exact)
        for softcap in [None, Some(5.0)] {
            attention(&pool, n_head, n_kv, hd, n_tok, 20, 0, softcap, None, &q, &tq, &mut oa, &mut sc, slots, None);
            attention(&pool, n_head, n_kv, hd, n_tok, 20, 0, softcap, None, &q, &f, &mut ob, &mut sc, slots, None);
            for (a, b) in oa.iter().zip(&ob) {
                assert!((a - b).abs() < 1e-2 * (1.0 + b.abs()), "softcap {softcap:?}: {a} vs {b}");
            }
        }
    }
}
