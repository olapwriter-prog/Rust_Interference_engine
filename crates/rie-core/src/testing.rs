//! Synthetic model generation for tests, benchmarks and bring-up on new devices
//! (`rie bench --synthetic` runs without downloading any model).

use crate::gguf::writer::GgufWriter;
use crate::gguf::Value;
use crate::quant::GgmlType;
use half::f16;

/// Small deterministic PRNG.
pub struct Rng(u64);
impl Rng {
    pub fn new(seed: u64) -> Self {
        Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }
    pub fn next_u64(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    pub fn f32(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }
    pub fn sym(&mut self) -> f32 {
        self.f32() * 2.0 - 1.0
    }
    pub fn vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|_| self.sym() * scale).collect()
    }
}

/// Byte offsets of the f16 scale fields in one block.
pub fn scale_offsets(ty: GgmlType) -> &'static [usize] {
    match ty {
        GgmlType::Q4_0 | GgmlType::Q5_0 | GgmlType::Q8_0 => &[0],
        GgmlType::Q4_1 | GgmlType::Q5_1 | GgmlType::Q4_K | GgmlType::Q5_K => &[0, 2],
        GgmlType::Q2_K => &[80, 82],
        GgmlType::Q3_K => &[108],
        GgmlType::Q6_K => &[208],
        GgmlType::IQ1_S | GgmlType::IQ2_XXS | GgmlType::IQ2_XS | GgmlType::IQ2_S => &[0],
        GgmlType::IQ3_XXS | GgmlType::IQ3_S | GgmlType::IQ4_NL | GgmlType::IQ4_XS => &[0],
        _ => &[],
    }
}

/// Random but valid weight data for `rows × cols` of `ty`. `gain` scales the magnitude
/// (1.0 ≈ values within ±0.1, typical for trained checkpoints).
pub fn random_weight(rng: &mut Rng, ty: GgmlType, rows: usize, cols: usize, gain: f32) -> Vec<u8> {
    match ty {
        GgmlType::F32 => rng.vec(rows * cols, 0.1 * gain).iter().flat_map(|v| v.to_le_bytes()).collect(),
        GgmlType::F16 => rng.vec(rows * cols, 0.1 * gain).iter().flat_map(|v| f16::from_f32(*v).to_bits().to_le_bytes()).collect(),
        GgmlType::BF16 => rng.vec(rows * cols, 0.1 * gain).iter().flat_map(|v| half::bf16::from_f32(*v).to_bits().to_le_bytes()).collect(),
        _ => {
            let n_blocks = rows * cols / ty.block_size();
            let bb = ty.block_bytes();
            let mut data: Vec<u8> = Vec::with_capacity(n_blocks * bb);
            while data.len() < n_blocks * bb {
                data.extend_from_slice(&rng.next_u64().to_le_bytes());
            }
            data.truncate(n_blocks * bb);
            let scale = gain
                * match ty {
                    GgmlType::Q4_0 | GgmlType::Q4_1 => 0.01,
                    GgmlType::Q5_0 | GgmlType::Q5_1 => 0.005,
                    GgmlType::Q8_0 => 0.001,
                    GgmlType::Q2_K => 0.004,
                    GgmlType::Q3_K => 0.003,
                    GgmlType::Q4_K => 0.001,
                    GgmlType::Q5_K => 0.0007,
                    GgmlType::Q6_K => 0.0001,
                    GgmlType::IQ2_XXS | GgmlType::IQ2_XS | GgmlType::IQ2_S | GgmlType::IQ3_XXS | GgmlType::IQ3_S => 0.0005,
                    GgmlType::IQ4_NL => 0.001,
                    GgmlType::IQ4_XS => 0.00005,
                    _ => 0.01,
                };
            if ty == GgmlType::IQ1_M {
                // the f16 scale is spread over the top nibbles of the scale words
                for b in 0..n_blocks {
                    data[b * bb + 55] = data[b * bb + 55] & 0x0F | 0x10;
                }
            }
            for b in 0..n_blocks {
                for (i, &off) in scale_offsets(ty).iter().enumerate() {
                    let mut v = (rng.f32() * 0.5 + 0.5) * scale;
                    if i == 0
                        && matches!(ty, GgmlType::Q4_0 | GgmlType::Q5_0 | GgmlType::Q8_0 | GgmlType::Q3_K | GgmlType::Q6_K)
                        && rng.f32() < 0.3
                    {
                        v = -v;
                    }
                    if i == 1 && matches!(ty, GgmlType::Q4_1 | GgmlType::Q5_1) {
                        v = -v * 8.0;
                    }
                    let bits = f16::from_f32(v).to_bits().to_le_bytes();
                    data[b * bb + off] = bits[0];
                    data[b * bb + off + 1] = bits[1];
                }
                // FP4 formats: byte scales, kept in a range of magnitudes like the others
                let g = (gain.max(1e-6).log2().round() as i32).clamp(-20, 20);
                match ty {
                    GgmlType::MXFP4 => data[b * bb] = (120 + g + (rng.next_u64() % 3) as i32) as u8,
                    GgmlType::NVFP4 => {
                        for s in 0..4 {
                            // UE4M3 with exponent 1..4: about 2^-6..2^-3, never NaN
                            data[b * bb + s] = (((1 + rng.next_u64() % 4) << 3) | (rng.next_u64() & 7)) as u8;
                        }
                    }
                    _ => {}
                }
            }
            data
        }
    }
}

/// Shape and feature description of a synthetic transformer.
#[derive(Debug, Clone)]
pub struct SyntheticSpec {
    pub arch: String,
    pub n_vocab: usize,
    pub n_embd: usize,
    pub n_layer: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub n_ff: usize,
    pub rope_dim: usize,
    pub ctx: usize,
    pub wtype: GgmlType,
    /// Type of token embedding / output matrices.
    pub embd_type: GgmlType,
    pub tied_output: bool,
    pub qkv_bias: bool,
    pub qk_norm: bool,
    pub post_norms: bool,
    pub fused: bool,
    pub swa_window: usize,
    /// Mixture of experts (0 = dense).
    pub n_expert: usize,
    pub n_expert_used: usize,
    pub n_ff_exp: usize,
    /// Hidden size of the always-on shared expert (0 = none).
    pub n_ff_shexp: usize,
    /// "chatml" or "llama3": embed that chat format's template and special tokens.
    pub chat_template: Option<String>,
    pub seed: u64,
}

impl SyntheticSpec {
    pub fn tiny(arch: &str, wtype: GgmlType) -> Self {
        SyntheticSpec {
            arch: arch.into(),
            n_vocab: 384,
            n_embd: 256,
            n_layer: 2,
            n_head: 4,
            n_head_kv: 2,
            head_dim: 64,
            n_ff: 512,
            rope_dim: 64,
            ctx: 256,
            wtype,
            embd_type: if wtype.block_size() > 1 { GgmlType::Q8_0 } else { wtype },
            tied_output: false,
            qkv_bias: matches!(arch, "qwen2" | "gpt-oss"),
            qk_norm: matches!(arch, "qwen3" | "gemma3" | "muse-glimmer"),
            post_norms: matches!(arch, "gemma2" | "gemma3" | "muse-glimmer"),
            fused: arch == "phi3",
            swa_window: match arch {
                "gemma2" | "gemma3" | "muse-glimmer" => 5,
                "gpt-oss" => 8,
                _ => 0,
            },
            n_expert: if matches!(arch, "qwen3moe" | "qwen2moe" | "gpt-oss") { 8 } else { 0 },
            n_expert_used: 2,
            n_ff_exp: 256,
            n_ff_shexp: if arch == "qwen2moe" { 256 } else { 0 },
            chat_template: None,
            seed: 1,
        }
        .with_layers(if arch == "muse-glimmer" { 4 } else { 2 })
    }

    fn with_layers(mut self, n: usize) -> Self {
        self.n_layer = n;
        self
    }

    /// Shapes of popular on-device models (weights are random).
    pub fn preset(name: &str, wtype: GgmlType) -> Option<Self> {
        let (arch, v, e, l, h, kv, hd, ff) = match name {
            "llama-3.2-1b" => ("llama", 128256, 2048, 16, 32, 8, 64, 8192),
            "llama-3.2-3b" => ("llama", 128256, 3072, 28, 24, 8, 128, 8192),
            "qwen2.5-0.5b" => ("qwen2", 151936, 896, 24, 14, 2, 64, 4864),
            "qwen2.5-1.5b" => ("qwen2", 151936, 1536, 28, 12, 2, 128, 8960),
            "qwen3-0.6b" => ("qwen3", 151936, 1024, 28, 16, 8, 128, 3072),
            "qwen3-1.7b" => ("qwen3", 151936, 2048, 28, 16, 8, 128, 6144),
            "qwen3-4b" => ("qwen3", 151936, 2560, 36, 32, 8, 128, 9728),
            "gemma-3-1b" => ("gemma3", 262144, 1152, 26, 4, 1, 256, 6912),
            "phi-4-mini" => ("phi3", 200064, 3072, 32, 24, 8, 128, 8192),
            "smollm2-360m" => ("llama", 49152, 960, 32, 15, 5, 64, 2560),
            "qwen3-30b-a3b" => ("qwen3moe", 151936, 2048, 48, 32, 4, 128, 6144),
            _ => return None,
        };
        let mut s = Self::tiny(arch, wtype);
        s.n_vocab = v;
        s.n_embd = e;
        s.n_layer = l;
        s.n_head = h;
        s.n_head_kv = kv;
        s.head_dim = hd;
        s.n_ff = ff;
        s.rope_dim = if arch == "phi3" { 96 } else { hd };
        s.ctx = 4096;
        s.swa_window = if arch == "gemma3" { 512 } else { 0 };
        if arch == "qwen3moe" {
            s.n_expert = 128;
            s.n_expert_used = 8;
            s.n_ff_exp = 768;
        }
        s.tied_output = matches!(
            name,
            "llama-3.2-1b"
                | "llama-3.2-3b"
                | "qwen2.5-0.5b"
                | "qwen2.5-1.5b"
                | "qwen3-0.6b"
                | "qwen3-1.7b"
                | "qwen3-4b"
                | "gemma-3-1b"
                | "phi-4-mini"
                | "smollm2-360m"
        );
        s.embd_type = if wtype.block_size() > 1 { GgmlType::Q6_K } else { wtype };
        if e % 256 != 0 || ff % 256 != 0 {
            // k-quants need multiples of 256: fall back like llama-quantize does
            if matches!(wtype, GgmlType::Q4_K | GgmlType::Q5_K | GgmlType::Q6_K | GgmlType::Q2_K | GgmlType::Q3_K) {
                s.wtype = GgmlType::Q8_0;
            }
            if matches!(s.embd_type, GgmlType::Q6_K) {
                s.embd_type = GgmlType::Q8_0;
            }
        }
        Some(s)
    }

    pub const PRESETS: &'static [&'static str] = &[
        "smollm2-360m",
        "qwen2.5-0.5b",
        "qwen3-0.6b",
        "gemma-3-1b",
        "llama-3.2-1b",
        "qwen2.5-1.5b",
        "qwen3-1.7b",
        "llama-3.2-3b",
        "qwen3-4b",
        "phi-4-mini",
        "qwen3-30b-a3b",
    ];

    /// Build an in-memory GGUF image (SentencePiece byte vocabulary).
    pub fn build(&self) -> Vec<u8> {
        let mut rng = Rng::new(self.seed);
        let mut w = GgufWriter::new();
        let a = &self.arch;
        let s = |v: &str| Value::String(v.to_string());
        w.kv("general.architecture", s(a));
        w.kv("general.name", s(&format!("synthetic-{a}")));
        w.kv(&format!("{a}.embedding_length"), Value::U32(self.n_embd as u32));
        w.kv(&format!("{a}.block_count"), Value::U32(self.n_layer as u32));
        w.kv(&format!("{a}.attention.head_count"), Value::U32(self.n_head as u32));
        w.kv(&format!("{a}.attention.head_count_kv"), Value::U32(self.n_head_kv as u32));
        w.kv(&format!("{a}.attention.key_length"), Value::U32(self.head_dim as u32));
        w.kv(&format!("{a}.attention.value_length"), Value::U32(self.head_dim as u32));
        w.kv(&format!("{a}.feed_forward_length"), Value::U32(self.n_ff as u32));
        w.kv(&format!("{a}.context_length"), Value::U32(self.ctx as u32));
        w.kv(&format!("{a}.rope.dimension_count"), Value::U32(self.rope_dim as u32));
        w.kv(&format!("{a}.rope.freq_base"), Value::F32(10000.0));
        w.kv(&format!("{a}.attention.layer_norm_rms_epsilon"), Value::F32(1e-6));
        if self.n_expert > 0 {
            w.kv(&format!("{a}.expert_count"), Value::U32(self.n_expert as u32));
            w.kv(&format!("{a}.expert_used_count"), Value::U32(self.n_expert_used as u32));
            w.kv(&format!("{a}.expert_feed_forward_length"), Value::U32(self.n_ff_exp as u32));
        }
        if self.swa_window > 0 {
            w.kv(&format!("{a}.attention.sliding_window"), Value::U32(self.swa_window as u32));
        }
        if a == "granite" {
            w.kv("granite.embedding_scale", Value::F32(12.0));
            w.kv("granite.residual_scale", Value::F32(0.22));
            w.kv("granite.logit_scale", Value::F32(8.0));
            w.kv("granite.attention.scale", Value::F32(0.0078125 * 8.0));
        }
        if a == "gemma3" {
            w.kv("gemma3.rope.freq_base", Value::F32(1_000_000.0));
        }
        if a == "gpt-oss" {
            // YaRN as gpt-oss writes it (HF `truncate: false`), scaled down to the tiny context
            w.kv("gpt-oss.rope.scaling.type", s("yarn"));
            w.kv("gpt-oss.rope.scaling.factor", Value::F32(4.0));
            w.kv("gpt-oss.rope.scaling.original_context_length", Value::U32(32));
            w.kv("gpt-oss.rope.scaling.yarn_truncate", Value::Bool(false));
        }
        if a == "muse-glimmer" {
            // three sliding-window layers per global one
            let pat = (0..self.n_layer).map(|i| Value::Bool(i % 4 < 3)).collect();
            w.kv("muse-glimmer.attention.sliding_window_pattern", Value::Array(pat));
            w.kv("muse-glimmer.logit_scale", Value::F32(0.5));
            w.kv("muse-glimmer.final_logit_softcapping", Value::F32(20.0));
        }
        // vocabulary: <unk> <s> </s> + 256 byte tokens + filler pieces
        let mut tokens = vec!["<unk>".to_string(), "<s>".to_string(), "</s>".to_string()];
        let mut types = vec![Value::I32(2), Value::I32(3), Value::I32(3)];
        for b in 0..256 {
            tokens.push(format!("<0x{b:02X}>"));
            types.push(Value::I32(6));
        }
        let specials: &[&str] = match self.chat_template.as_deref() {
            Some("chatml") => &["<|im_start|>", "<|im_end|>"],
            Some("llama3") => &["<|start_header_id|>", "<|end_header_id|>", "<|eot_id|>"],
            _ => &[],
        };
        for sp in specials {
            tokens.push(sp.to_string());
            types.push(Value::I32(3));
        }
        let pieces = ["\u{2581}the", "\u{2581}a", "\u{2581}phone", "\u{2581}fast", "in", "er", "\u{2581}", "e", "t", "h", "o", "n"];
        for p in pieces {
            if tokens.len() < self.n_vocab {
                tokens.push(p.to_string());
                types.push(Value::I32(1));
            }
        }
        while tokens.len() < self.n_vocab {
            tokens.push(format!("[tok{}]", tokens.len()));
            types.push(Value::I32(1));
        }
        tokens.truncate(self.n_vocab);
        types.truncate(self.n_vocab);
        let scores: Vec<Value> = (0..self.n_vocab).map(|i| Value::F32(-(i as f32))).collect();
        w.kv("tokenizer.ggml.model", s("llama"));
        w.kv("tokenizer.ggml.tokens", Value::Array(tokens.into_iter().map(Value::String).collect()));
        w.kv("tokenizer.ggml.scores", Value::Array(scores));
        w.kv("tokenizer.ggml.token_type", Value::Array(types));
        w.kv("tokenizer.ggml.bos_token_id", Value::U32(1));
        w.kv("tokenizer.ggml.eos_token_id", Value::U32(2));
        w.kv("tokenizer.ggml.unknown_token_id", Value::U32(0));
        match self.chat_template.as_deref() {
            Some("chatml") => {
                w.kv(
                    "tokenizer.chat_template",
                    s("{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}"),
                );
            }
            Some("llama3") => {
                w.kv("tokenizer.chat_template", s("<|start_header_id|>{{ role }}<|end_header_id|>\n\n{{ content }}<|eot_id|>"));
            }
            _ => {}
        }

        let (e, ff, qd, kvd, hd) = (
            self.n_embd as u64,
            self.n_ff as u64,
            (self.n_head * self.head_dim) as u64,
            (self.n_head_kv * self.head_dim) as u64,
            self.head_dim as u64,
        );
        let norm = |rng: &mut Rng, n: usize| -> Vec<u8> { (0..n).flat_map(|_| (1.0 + 0.1 * rng.sym()).to_le_bytes()).collect() };
        let vec_f32 = |rng: &mut Rng, n: usize, sc: f32| -> Vec<u8> { rng.vec(n, sc).iter().flat_map(|v| v.to_le_bytes()).collect() };
        let wt = self.wtype;
        let mat = |rng: &mut Rng, rows: u64, cols: u64, ty: GgmlType| random_weight(rng, ty, rows as usize, cols as usize, 1.0);

        let embd = mat(&mut rng, self.n_vocab as u64, e, self.embd_type);
        w.tensor("token_embd.weight", &[e, self.n_vocab as u64], self.embd_type, embd);
        w.tensor("output_norm.weight", &[e], GgmlType::F32, norm(&mut rng, self.n_embd));
        if !self.tied_output {
            let out = mat(&mut rng, self.n_vocab as u64, e, self.embd_type);
            w.tensor("output.weight", &[e, self.n_vocab as u64], self.embd_type, out);
        }
        for il in 0..self.n_layer {
            let p = |n: &str| format!("blk.{il}.{n}");
            w.tensor(&p("attn_norm.weight"), &[e], GgmlType::F32, norm(&mut rng, self.n_embd));
            if self.fused {
                w.tensor(&p("attn_qkv.weight"), &[e, qd + 2 * kvd], wt, mat(&mut rng, qd + 2 * kvd, e, wt));
            } else {
                w.tensor(&p("attn_q.weight"), &[e, qd], wt, mat(&mut rng, qd, e, wt));
                w.tensor(&p("attn_k.weight"), &[e, kvd], wt, mat(&mut rng, kvd, e, wt));
                w.tensor(&p("attn_v.weight"), &[e, kvd], wt, mat(&mut rng, kvd, e, wt));
            }
            if self.qkv_bias {
                w.tensor(&p("attn_q.bias"), &[qd], GgmlType::F32, vec_f32(&mut rng, qd as usize, 0.1));
                w.tensor(&p("attn_k.bias"), &[kvd], GgmlType::F32, vec_f32(&mut rng, kvd as usize, 0.1));
                w.tensor(&p("attn_v.bias"), &[kvd], GgmlType::F32, vec_f32(&mut rng, kvd as usize, 0.1));
            }
            if self.qk_norm {
                w.tensor(&p("attn_q_norm.weight"), &[hd], GgmlType::F32, norm(&mut rng, self.head_dim));
                w.tensor(&p("attn_k_norm.weight"), &[hd], GgmlType::F32, norm(&mut rng, self.head_dim));
            }
            w.tensor(&p("attn_output.weight"), &[qd, e], wt, mat(&mut rng, e, qd, wt));
            if a == "gpt-oss" {
                w.tensor(&p("attn_output.bias"), &[e], GgmlType::F32, vec_f32(&mut rng, self.n_embd, 0.1));
                w.tensor(&p("attn_sinks.weight"), &[self.n_head as u64], GgmlType::F32, vec_f32(&mut rng, self.n_head, 1.0));
            }
            if a == "muse-glimmer" {
                w.tensor(&p("attn_gate.weight"), &[e, qd], wt, mat(&mut rng, qd, e, wt));
            }
            if self.post_norms {
                w.tensor(&p("post_attention_norm.weight"), &[e], GgmlType::F32, norm(&mut rng, self.n_embd));
                w.tensor(&p("post_ffw_norm.weight"), &[e], GgmlType::F32, norm(&mut rng, self.n_embd));
            }
            // gpt-oss names its pre-FFN norm `post_attention_norm`
            let ffn_norm = if a == "gpt-oss" { "post_attention_norm.weight" } else { "ffn_norm.weight" };
            w.tensor(&p(ffn_norm), &[e], GgmlType::F32, norm(&mut rng, self.n_embd));
            if self.n_expert > 0 {
                let (ne, fx) = (self.n_expert as u64, self.n_ff_exp as u64);
                // routers are stored as F32 in real MoE GGUFs; larger gain gives a peaked routing
                let router: Vec<u8> = rng.vec((ne * e) as usize, 0.5).iter().flat_map(|v| v.to_le_bytes()).collect();
                w.tensor(&p("ffn_gate_inp.weight"), &[e, ne], GgmlType::F32, router);
                w.tensor(&p("ffn_gate_exps.weight"), &[e, fx, ne], wt, mat(&mut rng, fx * ne, e, wt));
                w.tensor(&p("ffn_up_exps.weight"), &[e, fx, ne], wt, mat(&mut rng, fx * ne, e, wt));
                w.tensor(&p("ffn_down_exps.weight"), &[fx, e, ne], wt, mat(&mut rng, e * ne, fx, wt));
                if a == "gpt-oss" {
                    w.tensor(&p("ffn_gate_inp.bias"), &[ne], GgmlType::F32, vec_f32(&mut rng, ne as usize, 0.3));
                    w.tensor(&p("ffn_gate_exps.bias"), &[fx, ne], GgmlType::F32, vec_f32(&mut rng, (fx * ne) as usize, 0.1));
                    w.tensor(&p("ffn_up_exps.bias"), &[fx, ne], GgmlType::F32, vec_f32(&mut rng, (fx * ne) as usize, 0.1));
                    w.tensor(&p("ffn_down_exps.bias"), &[e, ne], GgmlType::F32, vec_f32(&mut rng, (e * ne) as usize, 0.1));
                }
                if self.n_ff_shexp > 0 {
                    let fs = self.n_ff_shexp as u64;
                    w.tensor(&p("ffn_gate_shexp.weight"), &[e, fs], wt, mat(&mut rng, fs, e, wt));
                    w.tensor(&p("ffn_up_shexp.weight"), &[e, fs], wt, mat(&mut rng, fs, e, wt));
                    w.tensor(&p("ffn_down_shexp.weight"), &[fs, e], wt, mat(&mut rng, e, fs, wt));
                    w.tensor(&p("ffn_gate_inp_shexp.weight"), &[e], GgmlType::F32, vec_f32(&mut rng, self.n_embd, 0.3));
                }
            } else if self.fused {
                w.tensor(&p("ffn_up.weight"), &[e, 2 * ff], wt, mat(&mut rng, 2 * ff, e, wt));
                w.tensor(&p("ffn_down.weight"), &[ff, e], wt, mat(&mut rng, e, ff, wt));
            } else {
                w.tensor(&p("ffn_gate.weight"), &[e, ff], wt, mat(&mut rng, ff, e, wt));
                w.tensor(&p("ffn_up.weight"), &[e, ff], wt, mat(&mut rng, ff, e, wt));
                w.tensor(&p("ffn_down.weight"), &[ff, e], wt, mat(&mut rng, e, ff, wt));
            }
        }
        w.to_bytes()
    }
}

/// The type llama.cpp writes when a row of `cols` values is not a whole number of `ty`'s
/// blocks (e.g. 896-wide Qwen2.5 rows in a 256-value IQ or K-quant file).
pub fn fallback_type(ty: GgmlType, cols: usize) -> GgmlType {
    if cols % ty.block_size() == 0 {
        return ty;
    }
    let f = match ty {
        GgmlType::Q2_K
        | GgmlType::Q3_K
        | GgmlType::IQ1_S
        | GgmlType::IQ1_M
        | GgmlType::IQ2_XXS
        | GgmlType::IQ2_XS
        | GgmlType::IQ2_S
        | GgmlType::IQ3_XXS
        | GgmlType::IQ3_S
        | GgmlType::IQ4_XS => GgmlType::IQ4_NL,
        GgmlType::Q4_K => GgmlType::Q5_0,
        GgmlType::Q5_K => GgmlType::Q5_1,
        GgmlType::Q6_K => GgmlType::Q8_0,
        _ => GgmlType::F16,
    };
    if cols % f.block_size() == 0 {
        f
    } else {
        GgmlType::F16
    }
}

/// Give random blocks of the formats that store an offset the offset a quantizer would:
/// mid-range, so that a block's values are centred on zero. [`random_weight`] draws scale
/// and offset independently, which makes whole blocks positive or negative; a model of such
/// weights maps every input to nearly the same direction, and its gradients are meaningless.
fn centre_blocks(ty: GgmlType, data: &mut [u8]) {
    let half = |b: &[u8], o: usize| f16::from_bits(u16::from_le_bytes([b[o], b[o + 1]])).to_f32();
    for b in data.chunks_exact_mut(ty.block_bytes()) {
        // (scale offset, offset offset, middle code; the offset is subtracted in K-quants)
        let (d, m, mid) = match ty {
            GgmlType::Q4_1 => (0, 2, -7.5),
            GgmlType::Q5_1 => (0, 2, -15.5),
            GgmlType::Q2_K => (80, 82, 1.5),
            GgmlType::Q4_K => (0, 2, 7.5),
            GgmlType::Q5_K => (0, 2, 15.5),
            GgmlType::NVFP4 => {
                // sub-block scales within a factor of two, like neighbouring trained weights
                b[..4].iter_mut().for_each(|s| *s = *s & 7 | 1 << 3);
                continue;
            }
            _ => return,
        };
        let min = f16::from_f32(half(b, d) * mid).to_bits().to_le_bytes();
        b[m..m + 2].copy_from_slice(&min);
        match ty {
            GgmlType::Q2_K => b[..16].iter_mut().for_each(|s| *s = *s & 15 | *s << 4),
            GgmlType::Q4_K | GgmlType::Q5_K => {
                // packed 6-bit mins := packed 6-bit scales
                b.copy_within(4..8, 8);
                b[12..16].iter_mut().for_each(|s| *s = *s & 15 | *s << 4);
            }
            _ => {}
        }
    }
}

/// The [`random_weight`] gain at which centred blocks of `ty` have the spread of its F32 and
/// F16 data (uniform in ±0.1).
fn calibrated_gain(ty: GgmlType) -> f32 {
    let (rows, cols) = (16, 1024);
    let mut data = random_weight(&mut Rng::new(5), ty, rows, cols, 1.0);
    centre_blocks(ty, &mut data);
    let mut v = vec![0.0f32; cols];
    let mut sum = 0.0f32;
    for r in data.chunks_exact(ty.row_bytes(cols)) {
        crate::quant::dequantize_row(ty, r, &mut v);
        sum += v.iter().map(|x| x * x).sum::<f32>();
    }
    0.1 / 3f32.sqrt() / (sum / (rows * cols) as f32).sqrt()
}

/// Rewrite a GGUF with other tensor types, as a mixed quantization (llama.cpp's Q4_K_M,
/// Unsloth's dynamic UD-* files) would store them. Every weight matrix that is not F32
/// (norms, routers and SSM tensors stay F32) gets `rule(name)` if it returns a type, with
/// [`fallback_type`] for rows that do not fit its blocks, and fresh random values of that type
/// (centred on zero and of one spread whatever the type, like trained weights).
pub fn retype_gguf(file: &crate::gguf::GgufFile, seed: u64, rule: impl Fn(&str) -> Option<GgmlType>) -> Vec<u8> {
    let mut rng = Rng::new(seed);
    let mut w = GgufWriter::new();
    let mut keys: Vec<&String> = file.metadata.keys().collect();
    keys.sort();
    for k in keys {
        w.kv(k, file.metadata[k].clone());
    }
    for t in &file.tensors {
        let data = file.tensor_data(t).to_vec();
        let new_ty = (t.dims.len() >= 2 && t.ty != GgmlType::F32).then(|| rule(&t.name)).flatten();
        match new_ty {
            Some(ty) => {
                let cols = t.dims[0] as usize;
                let rows = t.dims[1..].iter().product::<u64>() as usize;
                let ty = fallback_type(ty, cols);
                let mut data = random_weight(&mut rng, ty, rows, cols, calibrated_gain(ty));
                centre_blocks(ty, &mut data);
                w.tensor(&t.name, &t.dims, ty, data);
            }
            None => {
                w.tensor(&t.name, &t.dims, t.ty, data);
            }
        }
    }
    w.to_bytes()
}
