//! Architecture hyper-parameters read from GGUF metadata.

use crate::error::{bail, Error, Result};
use crate::gguf::GgufFile;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Arch {
    /// Llama 2/3.x, Mistral, SmolLM, TinyLlama, DeepSeek-R1-Distill-Llama, …
    Llama,
    /// Qwen2 / Qwen2.5 / DeepSeek-R1-Distill-Qwen (QKV bias).
    Qwen2,
    /// Qwen3 dense (per-head Q/K RMSNorm).
    Qwen3,
    /// Phi-3 / Phi-3.5 / Phi-4-mini (fused QKV & gate-up).
    Phi3,
    Gemma,
    Gemma2,
    Gemma3,
    /// IBM Granite 3.x (Llama with residual/logit multipliers).
    Granite,
    /// Qwen3 mixture-of-experts (Qwen3-30B-A3B, …).
    Qwen3Moe,
    /// Qwen1.5/Qwen2 mixture-of-experts with a shared expert.
    Qwen2Moe,
    /// Qwen3.5 dense hybrid (Gated DeltaNet + gated full attention).
    Qwen35,
    /// Qwen3.5 mixture-of-experts hybrid.
    Qwen35Moe,
    /// Qwen4 (llama.cpp `qwen4exp`: Qwen4-35B-A3B, Qwen3.8-Flash-Next): Gated DeltaNet +
    /// gated full attention with QSA sparse selection, hyper-connections in place of the
    /// layer norms, and PLE n-gram hash embeddings.
    Qwen4Exp,
    /// OpenAI gpt-oss (llama.cpp `gpt-oss`): alternating 128-token sliding-window and full
    /// attention with per-head attention sinks, YaRN RoPE, biases on the attention and
    /// expert projections, and a clamped SwiGLU in MXFP4 experts.
    GptOss,
    /// Meta Muse Glimmer 1.5 text model (llama.cpp `muse-glimmer`): three sliding-window
    /// layers with RoPE for every global layer without (NoPE), a sigmoid output gate on
    /// the attention, a weightless norm on the embeddings, tight post-norms, and a logit
    /// multiplier before the final softcap.
    MuseGlimmer,
    /// Thinking Machines Inkling 2 (llama.cpp `inkling2`): relative-position bias instead of
    /// RoPE, short convolutions, attention over depth, sigmoid MoE (see `model::inkling`).
    Inkling2,
    /// Inkling 2 Loop (`inkling2_loop`): Inkling 2 whose core layers run several passes.
    Inkling2Loop,
}

impl Arch {
    pub fn from_name(s: &str) -> Option<Self> {
        Some(match s {
            "llama" | "mistral" => Arch::Llama,
            "qwen2" => Arch::Qwen2,
            "qwen3" => Arch::Qwen3,
            "phi3" => Arch::Phi3,
            "gemma" => Arch::Gemma,
            "gemma2" => Arch::Gemma2,
            "gemma3" => Arch::Gemma3,
            "granite" | "granitemoe" => Arch::Granite,
            "qwen3moe" => Arch::Qwen3Moe,
            "qwen2moe" => Arch::Qwen2Moe,
            "qwen35" => Arch::Qwen35,
            "qwen35moe" => Arch::Qwen35Moe,
            "qwen4exp" => Arch::Qwen4Exp,
            "gpt-oss" => Arch::GptOss,
            "muse-glimmer" => Arch::MuseGlimmer,
            "inkling2" => Arch::Inkling2,
            "inkling2_loop" => Arch::Inkling2Loop,
            _ => return None,
        })
    }
    pub fn supported() -> &'static [&'static str] {
        &[
            "llama",
            "mistral",
            "qwen2",
            "qwen3",
            "phi3",
            "gemma",
            "gemma2",
            "gemma3",
            "granite",
            "granitemoe",
            "qwen3moe",
            "qwen2moe",
            "qwen35",
            "qwen35moe",
            "qwen4exp",
            "gpt-oss",
            "muse-glimmer",
            "inkling2",
            "inkling2_loop",
        ]
    }
}

/// Tensor conventions of a Gated DeltaNet GGUF.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeltaVariant {
    /// Qwen3.5: the output gate is `silu(z)`.
    Qwen35,
    /// Qwen4: the output gate is `sigmoid(z)`, and q/k are L2-normalized with the model's
    /// RMS epsilon.
    Qwen4,
}

/// Hyper-parameters for Gated DeltaNet linear-attention layers (Qwen3.5, Qwen4).
#[derive(Debug, Clone)]
pub struct DeltaConfig {
    pub conv_kernel: usize,
    pub n_k_heads: usize,
    pub n_v_heads: usize,
    pub k_head_dim: usize,
    pub v_head_dim: usize,
    pub variant: DeltaVariant,
    /// llama.cpp's file layout: value heads are tiled over the key heads (head `h` reads key
    /// head `h % n_k`) and `ssm_a` holds `-exp(A_log)`. Otherwise (files made by older RIE
    /// tools) value head `h` reads key head `h / (n_v / n_k)` and `ssm_a` holds `A_log`.
    pub tiled: bool,
}

impl DeltaConfig {
    pub fn key_dim(&self) -> usize {
        self.n_k_heads * self.k_head_dim
    }
    pub fn value_dim(&self) -> usize {
        self.n_v_heads * self.v_head_dim
    }
    pub fn conv_dim(&self) -> usize {
        2 * self.key_dim() + self.value_dim()
    }
}

/// Hyper-connections (Qwen4): every token carries `n` residual streams of `n_embd` values.
/// Before each block a low-rank gate mixes them into one input, and the block output is
/// added back to every stream with its own learned weight. The final mixer replaces the
/// output norm.
#[derive(Debug, Clone)]
pub struct HcConfig {
    pub n: usize,
    pub low_rank: usize,
}

/// QSA sparse attention (Qwen4) on the full-attention layers: a small indexer scores
/// blocks of `kpool` consecutive tokens by their mean-pooled key, and each query attends
/// to the best `top_k / kpool` blocks plus its own unfinished block. With no more visible
/// blocks than that budget it is exactly dense causal attention.
#[derive(Debug, Clone)]
pub struct QsaConfig {
    pub n_head: usize,
    pub head_dim: usize,
    /// Token budget (`attention.indexer.top_k`).
    pub top_k: usize,
    /// Tokens per pooled block (`attention.compress_ratios`).
    pub kpool: usize,
    /// Per layer: `true` where the layer uses QSA.
    pub layers: Vec<bool>,
}

impl QsaConfig {
    /// Most blocks a query attends to.
    pub fn max_blocks(&self) -> usize {
        self.top_k / self.kpool
    }
}

/// PLE n-gram hash embeddings (Qwen4) on one linear-attention layer: each token hashes
/// itself and its predecessors into `n_heads` rows of a large shared table.
#[derive(Debug, Clone)]
pub struct PleConfig {
    pub layer: usize,
    pub ngram: usize,
    pub heads_per_ngram: usize,
    pub n_heads: usize,
    /// Values per table row (`embedding_length_per_layer_input`).
    pub head_dim: usize,
    pub conv_kernel: usize,
    /// An EOS resets the n-gram window.
    pub eos: u32,
    pub multipliers: Vec<u64>,
    pub offsets: Vec<u64>,
    pub vocab_sizes: Vec<u64>,
}

impl PleConfig {
    /// Table rows that the tokens at the end of `hist` (`hist[last]` is the current token)
    /// read, head after head. Predecessors before an EOS, and before the start, read as EOS.
    pub fn rows(&self, hist: &[u32], out: &mut Vec<u64>) {
        out.clear();
        let Some((&cur, prev)) = hist.split_last() else { return };
        let mut ctx = Vec::with_capacity(self.ngram);
        ctx.push(cur as u64);
        let mut cut = false;
        for s in 1..self.ngram {
            let t = if cut || s > prev.len() { None } else { Some(prev[prev.len() - s]) };
            cut = cut || t.is_none() || t == Some(self.eos);
            ctx.push(if cut { self.eos as u64 } else { t.unwrap() as u64 });
        }
        for n in 2..=self.ngram {
            let mut mixed = ctx[0].wrapping_mul(self.multipliers[0]);
            for j in 1..n {
                mixed ^= ctx[j].wrapping_mul(self.multipliers[j]);
            }
            for g in 0..self.heads_per_ngram {
                let h = (n - 2) * self.heads_per_ngram + g;
                out.push(mixed % self.vocab_sizes[h] + self.offsets[h]);
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Activation {
    Silu,
    GeluTanh,
    /// gpt-oss: `x = min(gate, 7)`, `y = clamp(up, -7, 7)`, `x·σ(1.702·x)·(y + 1)`.
    SwigluOai,
}

/// gpt-oss clamped SwiGLU constants (llama.cpp hardcodes them too).
pub const SWIGLU_OAI_ALPHA: f32 = 1.702;
pub const SWIGLU_OAI_LIMIT: f32 = 7.0;

/// How router logits become expert weights.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MoeGating {
    /// Softmax over all experts, top-k by probability (Mixtral, Qwen).
    Softmax,
    /// Top-k by logit, then a softmax over the selected logits (gpt-oss).
    SoftmaxWeight,
}

/// YaRN RoPE scaling (llama.cpp `rope_yarn`, Hugging Face `_compute_yarn_parameters`):
/// high-frequency pairs keep their frequency, low-frequency pairs are interpolated by
/// `factor`, with a linear ramp between, and cos/sin are scaled by `mscale`. This changes
/// the rotation at every position, not only beyond the original context.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct YarnConfig {
    pub factor: f32,
    pub orig_ctx: usize,
    pub beta_fast: f32,
    pub beta_slow: f32,
    /// Round the correction range outwards (`rope.scaling.yarn_truncate`, default true).
    pub truncate: bool,
    pub ext_factor: f32,
    /// Magnitude scale of cos/sin.
    pub mscale: f32,
}

#[derive(Debug, Clone)]
pub struct ModelConfig {
    pub arch: Arch,
    pub arch_name: String,
    pub name: Option<String>,
    pub n_vocab: usize,
    pub n_embd: usize,
    pub n_layer: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub n_ff: usize,
    pub rms_eps: f32,
    pub ctx_train: usize,
    pub rope_dim: usize,
    pub rope_neox: bool,
    pub rope_base: f32,
    pub rope_freq_scale: f32,
    /// RoPE base for sliding-window layers (Gemma 3).
    pub rope_base_swa: Option<f32>,
    /// Interleaved M-RoPE sections (Qwen4), applied to text positions.
    pub rope_sections: Option<[usize; 4]>,
    pub act: Activation,
    /// YaRN RoPE scaling, when the file asks for it.
    pub yarn: Option<YarnConfig>,
    pub moe_gating: MoeGating,
    pub embd_scale: f32,
    pub attn_scale: f32,
    pub residual_scale: f32,
    pub logit_scale: f32,
    pub attn_softcap: Option<f32>,
    pub final_softcap: Option<f32>,
    /// Sliding window size (0 = full attention on every layer).
    pub swa_window: usize,
    /// Every `swa_pattern`-th layer is global, the rest use the sliding window.
    pub swa_pattern: usize,
    /// Per-layer sliding-window mask (`attention.sliding_window_pattern`), overriding
    /// `swa_pattern` when the file has it.
    pub swa_layers: Option<Vec<bool>>,
    /// RoPE only on sliding-window layers; global layers have no positions (Muse Glimmer).
    pub rope_swa_only: bool,
    /// RMS-normalize the token embeddings without a weight (Muse Glimmer).
    pub embd_norm: bool,
    /// Epsilon of the post-attention / post-FFN norms (Muse Glimmer: 1e-8).
    pub post_norm_eps: f32,
    /// Logits are multiplied by this before the softcap (Muse Glimmer `output_multiplier`).
    pub logit_mult: f32,
    /// Mixture of experts: number of experts (0 = dense model).
    pub n_expert: usize,
    /// Experts evaluated per token.
    pub n_expert_used: usize,
    /// Hidden size of each expert.
    pub n_ff_exp: usize,
    /// Renormalize the selected experts' router probabilities.
    pub expert_norm_topk: bool,
    /// Full-attention query projection outputs `[q | gate]` per head (Qwen3.5).
    pub attn_output_gate: bool,
    /// Gated DeltaNet configuration (Qwen3.5).
    pub delta: Option<DeltaConfig>,
    /// Per-layer mask: `true` for DeltaNet linear attention, `false` for full attention.
    pub layer_is_linear: Vec<bool>,
    /// Multi-token-prediction blocks stored after the trunk (`nextn_predict_layers`); they
    /// are not part of the forward pass.
    pub n_layer_nextn: usize,
    /// Hyper-connections (Qwen4).
    pub hc: Option<HcConfig>,
    /// QSA sparse attention (Qwen4).
    pub qsa: Option<QsaConfig>,
    /// PLE n-gram hash embeddings (Qwen4).
    pub ple: Option<PleConfig>,
}

impl ModelConfig {
    pub fn q_dim(&self) -> usize {
        self.n_head * self.head_dim
    }
    pub fn kv_dim(&self) -> usize {
        self.n_head_kv * self.head_dim
    }
    pub fn is_swa(&self, layer: usize) -> bool {
        if let Some(v) = &self.swa_layers {
            return self.swa_window > 0 && v.get(layer).copied().unwrap_or(false);
        }
        self.swa_window > 0 && self.swa_pattern > 0 && (layer % self.swa_pattern) < self.swa_pattern - 1
    }

    pub fn from_gguf(g: &GgufFile) -> Result<Self> {
        let arch_name = g.get_str("general.architecture").ok_or_else(|| Error::Missing("general.architecture".into()))?.to_string();
        let arch = Arch::from_name(&arch_name)
            .ok_or_else(|| Error::Unsupported(format!("architecture '{arch_name}' (supported: {})", Arch::supported().join(", "))))?;
        let key = |k: &str| format!("{arch_name}.{k}");
        let req = |k: &str| -> Result<usize> {
            g.get_u64(&key(k)).map(|v| v as usize).ok_or_else(|| Error::Missing(format!("metadata {}", key(k))))
        };
        if g.get("prism.hadamard.version").is_some() {
            bail!(Unsupported, "Hadamard-folded weights (prism.hadamard.*)");
        }
        let n_embd = req("embedding_length")?;
        let n_layer_all = req("block_count")?;
        let n_layer_nextn = g.get_u64(&key("nextn_predict_layers")).unwrap_or(0) as usize;
        if n_layer_nextn >= n_layer_all {
            bail!(Format, "nextn_predict_layers {n_layer_nextn} >= block_count {n_layer_all}");
        }
        let n_layer = n_layer_all - n_layer_nextn;
        // per-layer head counts (Inkling 2) are summarized by their largest value here
        let max_arr = |k: &str| -> Option<usize> {
            g.get_u64(&key(k)).or_else(|| g.get_arr(&key(k)).and_then(|a| a.iter().filter_map(|v| v.as_u64()).max())).map(|v| v as usize)
        };
        let n_head = max_arr("attention.head_count").ok_or_else(|| Error::Missing(format!("metadata {}", key("attention.head_count"))))?;
        let n_head_kv = max_arr("attention.head_count_kv").unwrap_or(n_head);
        let head_dim = g.get_u64(&key("attention.key_length")).map(|v| v as usize).unwrap_or(n_embd / n_head);
        if let Some(vl) = g.get_u64(&key("attention.value_length")) {
            if vl as usize != head_dim {
                bail!(Unsupported, "value head dim {vl} != key head dim {head_dim}");
            }
        }
        let n_ff = g
            .get_u64(&key("feed_forward_length"))
            .or_else(|| g.get_u64(&key("expert_feed_forward_length")))
            .map(|v| v as usize)
            .ok_or_else(|| Error::Missing(format!("metadata {}", key("feed_forward_length"))))?;
        let n_vocab = g
            .get_arr("tokenizer.ggml.tokens")
            .map(|a| a.len())
            .or_else(|| g.get_u64(&key("vocab_size")).map(|v| v as usize))
            .ok_or_else(|| Error::Missing("vocabulary".into()))?;
        let rms_eps = g.get_f32(&key("attention.layer_norm_rms_epsilon")).unwrap_or(1e-5);
        let ctx_train = g.get_u64(&key("context_length")).map(|v| v as usize).unwrap_or(4096);
        let rope_dim = g.get_u64(&key("rope.dimension_count")).map(|v| v as usize).unwrap_or(head_dim);
        let rope_base = g.get_f32(&key("rope.freq_base")).unwrap_or(10000.0);
        let mut rope_freq_scale = 1.0;
        let mut yarn = None;
        match g.get_str(&key("rope.scaling.type")) {
            Some("linear") => {
                if let Some(f) = g.get_f32(&key("rope.scaling.factor")) {
                    if f > 0.0 {
                        rope_freq_scale = 1.0 / f;
                    }
                }
            }
            Some("yarn") => {
                let factor = g.get_f32(&key("rope.scaling.factor")).unwrap_or(1.0);
                let ext_factor = g.get_f32(&key("rope.scaling.yarn_ext_factor")).filter(|&v| v >= 0.0).unwrap_or(1.0);
                if factor > 1.0 && ext_factor != 0.0 {
                    let get_mscale = |s: f32, m: f32| if s <= 1.0 { 1.0 } else { 0.1 * m * s.ln() + 1.0 };
                    // llama.cpp: the attention factor (with the DeepSeek log multiplier) times
                    // the rope kernel's own 1 + 0.1·ln(factor), which the context setup divides out
                    let log_mul = g.get_f32(&key("rope.scaling.yarn_log_multiplier")).unwrap_or(0.0);
                    let attn = if log_mul != 0.0 { get_mscale(factor, 1.0) / get_mscale(factor, log_mul) } else { get_mscale(factor, 1.0) };
                    let mscale = attn * g.get_f32(&key("rope.scaling.attn_factor")).unwrap_or(1.0);
                    yarn = Some(YarnConfig {
                        factor,
                        orig_ctx: g.get_u64(&key("rope.scaling.original_context_length")).map(|v| v as usize).unwrap_or(ctx_train),
                        beta_fast: g.get_f32(&key("rope.scaling.yarn_beta_fast")).unwrap_or(32.0),
                        beta_slow: g.get_f32(&key("rope.scaling.yarn_beta_slow")).unwrap_or(1.0),
                        truncate: g.get_bool(&key("rope.scaling.yarn_truncate")).unwrap_or(true),
                        ext_factor,
                        mscale,
                    });
                }
            }
            _ => {}
        }
        if let Some(s) = g.get_f32(&key("rope.scale_linear")) {
            if s > 0.0 {
                rope_freq_scale = 1.0 / s;
            }
        }

        let rope_neox = matches!(
            arch,
            Arch::Qwen2
                | Arch::Qwen3
                | Arch::Phi3
                | Arch::Gemma
                | Arch::Gemma2
                | Arch::Gemma3
                | Arch::Qwen3Moe
                | Arch::Qwen2Moe
                | Arch::Qwen35
                | Arch::Qwen35Moe
                | Arch::Qwen4Exp
                | Arch::GptOss
        );
        let qwen4 = arch == Arch::Qwen4Exp;
        let hybrid = matches!(arch, Arch::Qwen35 | Arch::Qwen35Moe | Arch::Qwen4Exp);
        let (delta, layer_is_linear, attn_output_gate) = if hybrid {
            let conv_kernel = g.get_u64(&key("ssm.conv_kernel")).unwrap_or(4) as usize;
            let k_head_dim = g.get_u64(&key("ssm.state_size")).unwrap_or(128) as usize;
            let n_k_heads = g.get_u64(&key("ssm.group_count")).unwrap_or(16) as usize;
            let n_v_heads = g.get_u64(&key("ssm.time_step_rank")).unwrap_or(32) as usize;
            let inner = g.get_u64(&key("ssm.inner_size")).map(|v| v as usize).unwrap_or(n_v_heads * k_head_dim);
            let v_head_dim = inner / n_v_heads.max(1);
            let mut lin = vec![false; n_layer];
            if let Some(arr) = g.get_arr(&key("attention.recurrent_layers")) {
                for (i, v) in arr.iter().take(n_layer).enumerate() {
                    lin[i] = v.as_bool().unwrap_or(false);
                }
            } else {
                let interval = g.get_u64(&key("full_attention_interval")).unwrap_or(4) as usize;
                for i in 0..n_layer {
                    lin[i] = (i + 1) % interval.max(1) != 0;
                }
            }
            if n_v_heads % n_k_heads.max(1) != 0 {
                bail!(Format, "{n_v_heads} value heads not divisible by {n_k_heads} key heads");
            }
            let variant = if qwen4 { DeltaVariant::Qwen4 } else { DeltaVariant::Qwen35 };
            let tiled = qwen4 || delta_is_tiled(g);
            (Some(DeltaConfig { conv_kernel, n_k_heads, n_v_heads, k_head_dim, v_head_dim, variant, tiled }), lin, true)
        } else {
            (None, vec![false; n_layer], false)
        };
        let n_expert = g.get_u64(&key("expert_count")).unwrap_or(0) as usize;
        let n_expert_used = g.get_u64(&key("expert_used_count")).unwrap_or(2) as usize;
        let n_ff_exp = g.get_u64(&key("expert_feed_forward_length")).map(|v| v as usize).unwrap_or(n_ff);
        // Qwen3-MoE and Mixtral renormalize the top-k weights; Qwen2-MoE does not. Qwen4
        // always does (llama.cpp hardcodes it).
        let expert_norm_topk = arch != Arch::GptOss && (qwen4 || g.get_bool(&key("expert_weights_norm")).unwrap_or(arch != Arch::Qwen2Moe));
        let (hc, qsa, ple) = if qwen4 { qwen4_parts(g, &key, n_embd, n_layer, &layer_is_linear)? } else { (None, None, None) };
        let rope_sections = match g.get_arr(&key("rope.dimension_sections")) {
            Some(a) if qwen4 => {
                let mut sec = [0usize; 4];
                for (d, v) in sec.iter_mut().zip(a) {
                    *d = v.as_u64().ok_or_else(|| Error::Format("rope.dimension_sections must hold integers".into()))? as usize;
                }
                Some(sec)
            }
            _ => None,
        };
        let gemma = matches!(arch, Arch::Gemma | Arch::Gemma2 | Arch::Gemma3);
        let gpt_oss = arch == Arch::GptOss;
        let act = if gemma {
            Activation::GeluTanh
        } else if gpt_oss {
            Activation::SwigluOai
        } else {
            Activation::Silu
        };
        let moe_gating = if gpt_oss { MoeGating::SoftmaxWeight } else { MoeGating::Softmax };
        let mut embd_scale = if gemma { (n_embd as f32).sqrt() } else { 1.0 };
        let mut attn_scale = 1.0 / (head_dim as f32).sqrt();
        let mut residual_scale = 1.0;
        let mut logit_scale = 1.0;
        let mut attn_softcap = None;
        let mut final_softcap = None;
        let mut swa_window = 0;
        let mut swa_pattern = 0;
        let mut rope_base_swa = None;
        let mut rope_swa_only = false;
        let mut embd_norm = false;
        let mut post_norm_eps = rms_eps;
        let mut logit_mult = 1.0;
        match arch {
            Arch::Gemma2 => {
                attn_softcap = Some(g.get_f32(&key("attn_logit_softcapping")).unwrap_or(50.0));
                final_softcap = Some(g.get_f32(&key("final_logit_softcapping")).unwrap_or(30.0));
                swa_window = g.get_u64(&key("attention.sliding_window")).unwrap_or(4096) as usize;
                swa_pattern = 2;
                if n_layer == 46 {
                    attn_scale = 1.0 / ((n_embd / n_head) as f32).sqrt(); // 27B
                }
            }
            Arch::Gemma3 => {
                swa_window = g.get_u64(&key("attention.sliding_window")).unwrap_or(1024) as usize;
                swa_pattern = 6;
                rope_base_swa = Some(10000.0);
                if n_layer == 62 {
                    attn_scale = 1.0 / ((n_embd / n_head) as f32).sqrt(); // 27B
                }
                final_softcap = g.get_f32(&key("final_logit_softcapping"));
                attn_softcap = g.get_f32(&key("attn_logit_softcapping"));
            }
            Arch::GptOss => {
                swa_window = g.get_u64(&key("attention.sliding_window")).unwrap_or(128) as usize;
                swa_pattern = 2;
                rope_base_swa = g.get_f32(&key("rope.freq_base_swa"));
            }
            Arch::MuseGlimmer => {
                swa_window = g.get_u64(&key("attention.sliding_window")).unwrap_or(2048) as usize;
                swa_pattern = 4;
                rope_base_swa = g.get_f32(&key("rope.freq_base_swa"));
                rope_swa_only = true;
                embd_norm = true;
                post_norm_eps = 1e-8;
                logit_mult = g.get_f32(&key("logit_scale")).unwrap_or(1.0);
                final_softcap = g.get_f32(&key("final_logit_softcapping"));
            }
            Arch::Granite => {
                embd_scale = g.get_f32(&key("embedding_scale")).unwrap_or(1.0);
                residual_scale = g.get_f32(&key("residual_scale")).unwrap_or(1.0);
                logit_scale = g.get_f32(&key("logit_scale")).unwrap_or(1.0);
                if let Some(s) = g.get_f32(&key("attention.scale")) {
                    attn_scale = s;
                }
            }
            _ => {}
        }
        let swa_layers = match g.get_arr(&key("attention.sliding_window_pattern")) {
            Some(a) if a.len() >= n_layer => Some(
                a.iter()
                    .take(n_layer)
                    .map(|v| v.as_bool().or_else(|| v.as_u64().map(|x| x != 0)))
                    .collect::<Option<Vec<bool>>>()
                    .ok_or_else(|| Error::Format("attention.sliding_window_pattern must hold booleans".into()))?,
            ),
            _ => None,
        };
        if n_head % n_head_kv != 0 {
            bail!(Format, "n_head {n_head} not divisible by n_head_kv {n_head_kv}");
        }
        if rope_dim > head_dim || rope_dim % 2 != 0 {
            bail!(Format, "invalid rope dimension {rope_dim}");
        }
        Ok(ModelConfig {
            arch,
            arch_name,
            name: g.get_str("general.name").map(str::to_string),
            n_vocab,
            n_embd,
            n_layer,
            n_head,
            n_head_kv,
            head_dim,
            n_ff,
            rms_eps,
            ctx_train,
            rope_dim,
            rope_neox,
            rope_base,
            rope_freq_scale,
            rope_base_swa,
            rope_sections,
            act,
            yarn,
            moe_gating,
            embd_scale,
            attn_scale,
            residual_scale,
            logit_scale,
            attn_softcap,
            final_softcap,
            swa_window,
            swa_pattern,
            swa_layers,
            rope_swa_only,
            embd_norm,
            post_norm_eps,
            logit_mult,
            n_expert,
            n_expert_used,
            n_ff_exp,
            expert_norm_topk,
            attn_output_gate,
            delta,
            layer_is_linear,
            n_layer_nextn,
            hc,
            qsa,
            ple,
        })
    }
}

/// Was this Qwen3.5 file written by llama.cpp's converter? It stores `ssm_a = -exp(A_log)`,
/// which is negative everywhere; `A_log` itself starts out as `ln(1..16)`.
fn delta_is_tiled(g: &GgufFile) -> bool {
    let mut any = false;
    for t in g.tensors.iter().filter(|t| t.name.ends_with(".ssm_a")) {
        let mut v = vec![0.0f32; t.n_elements() as usize];
        if t.ty.block_size() != 1 {
            return false;
        }
        crate::quant::dequantize_row(t.ty, g.tensor_data(t), &mut v);
        if v.iter().any(|&x| x >= 0.0) {
            return false;
        }
        any = true;
    }
    any
}

type Qwen4Parts = (Option<HcConfig>, Option<QsaConfig>, Option<PleConfig>);

/// Hyper-connection, QSA and PLE parameters of a `qwen4exp` GGUF (see llama.cpp
/// `src/models/qwen4exp.cpp`, `load_arch_hparams`).
fn qwen4_parts(g: &GgufFile, key: &dyn Fn(&str) -> String, n_embd: usize, n_layer: usize, linear: &[bool]) -> Result<Qwen4Parts> {
    let u = |k: &str| g.get_u64(&key(k)).map(|v| v as usize);
    let req = |k: &str| u(k).ok_or_else(|| Error::Missing(format!("metadata {}", key(k))));
    let nonzero = |k: &str| -> Result<usize> {
        let v = req(k)?;
        if v == 0 {
            bail!(Format, "{} must be greater than zero", key(k));
        }
        Ok(v)
    };
    let u64_arr = |k: &str| -> Result<Vec<u64>> {
        let a = g.get_arr(&key(k)).ok_or_else(|| Error::Missing(format!("metadata {}", key(k))))?;
        a.iter()
            .map(|v| v.as_u64().or_else(|| v.as_i64().map(|i| i as u64)))
            .collect::<Option<Vec<u64>>>()
            .ok_or_else(|| Error::Format(format!("{} must hold integers", key(k))))
    };

    let n = req("hyper_connection.count")?;
    if n <= 1 {
        bail!(Format, "{} must be greater than one, got {n}", key("hyper_connection.count"));
    }
    let hc = HcConfig { n, low_rank: nonzero("hyper_connection.low_rank")? };

    let qsa = match u("attention.indexer.head_count") {
        None => None,
        Some(_) => {
            let n_head = nonzero("attention.indexer.head_count")?;
            let head_dim = nonzero("attention.indexer.key_length")?;
            let top_k = nonzero("attention.indexer.top_k")?;
            let ratios: Vec<u64> = match g.get_arr(&key("attention.compress_ratios")) {
                Some(_) => u64_arr("attention.compress_ratios")?,
                None => vec![u("attention.compress_ratios").unwrap_or(0) as u64; n_layer],
            };
            let mut kpool = 0usize;
            let mut layers = vec![false; n_layer];
            for il in 0..n_layer {
                let r = ratios.get(il).copied().unwrap_or(0) as usize;
                if r == 0 || linear[il] {
                    continue;
                }
                if kpool != 0 && r != kpool {
                    bail!(Format, "QSA layers must share one compress ratio, got {kpool} and {r}");
                }
                kpool = r;
                layers[il] = true;
            }
            if kpool == 1 || (kpool > 0 && top_k % kpool != 0) {
                bail!(Format, "QSA needs a compress ratio above 1 that divides the budget, got {kpool} and {top_k}");
            }
            (kpool > 0).then_some(QsaConfig { n_head, head_dim, top_k, kpool, layers })
        }
    };

    let ple = match g.get_arr(&key("ple.layers")) {
        None => None,
        Some([]) => None,
        Some(a) => {
            if a.len() != 1 {
                bail!(Unsupported, "{} PLE layers (only one is supported)", a.len());
            }
            let layer = a[0].as_u64().ok_or_else(|| Error::Format("ple.layers must hold integers".into()))? as usize;
            if layer >= n_layer || !linear[layer] {
                bail!(Format, "PLE layer {layer} is not a linear-attention layer of the trunk");
            }
            let ngram = req("ple.ngram_size")?;
            if !(2..=8).contains(&ngram) {
                bail!(Format, "PLE n-gram size {ngram} is out of range");
            }
            let heads_per_ngram = req("ple.heads_per_ngram")?;
            let n_heads = (ngram - 1) * heads_per_ngram;
            let head_dim = nonzero("embedding_length_per_layer_input")?;
            if n_heads == 0 || n_heads * head_dim != n_embd {
                bail!(Format, "PLE {n_heads} heads x {head_dim} values do not make the {n_embd}-wide embedding");
            }
            let multipliers = u64_arr("ple.layer_multipliers")?;
            let offsets = u64_arr("ple.head_offsets")?;
            let vocab_sizes = u64_arr("ple.head_vocab_sizes")?;
            if multipliers.len() < ngram || offsets.len() < n_heads || vocab_sizes.len() < n_heads {
                bail!(Format, "PLE hash tables are shorter than the n-gram size / head count");
            }
            if vocab_sizes[..n_heads].contains(&0) {
                bail!(Format, "PLE head with an empty row range");
            }
            Some(PleConfig {
                layer,
                ngram,
                heads_per_ngram,
                n_heads,
                head_dim,
                conv_kernel: nonzero("ple.conv_kernel")?,
                eos: req("ple.eos_token_id")? as u32,
                multipliers,
                offsets,
                vocab_sizes,
            })
        }
    };
    Ok((Some(hc), qsa, ple))
}
