//! Model definition: hyper-parameters, weights and the backend interface.

pub mod config;
pub mod cpu;
pub mod inkling;

pub use config::{Activation, Arch, DeltaVariant, HcConfig, ModelConfig, MoeGating, PleConfig, QsaConfig, YarnConfig};

/// True if any layer uses a mixture-of-experts feed-forward block.
pub fn is_moe(m: &Model) -> bool {
    m.layers.iter().any(|l| matches!(l.ffn, Ffn::Moe(_)))
}

use crate::error::{bail, Error, Result};
use crate::gguf::{GgufFile, TensorInfo};
use crate::quant::GgmlType;
use crate::sysio::Advice;
use crate::tensor::Weight;
use std::sync::Arc;

pub struct DeltaLayerWeights {
    pub in_proj_qkv: Weight,
    pub in_proj_z: Weight,
    pub in_proj_b: Weight,
    pub in_proj_a: Weight,
    /// `[conv_dim × kernel]`
    pub conv_w: Vec<f32>,
    pub dt_bias: Vec<f32>,
    pub a_log: Vec<f32>,
    pub norm_w: Vec<f32>,
    pub out_proj: Weight,
}

/// One hyper-connection mixer (Qwen4): `norm` (`[n × n_embd]` gammas, one row per
/// stream), the low-rank gate `up(silu(down(x)/n))`, and the per-stream `inject` weights
/// that scale the block output added back to each stream (absent on the final mixer).
pub struct HcWeights {
    pub norm: Vec<f32>,
    /// `[low_rank, n × n_embd]`
    pub down: Weight,
    /// `[n × n_embd, low_rank]`
    pub up: Weight,
    /// `[n, n × n_embd]`
    pub inject: Option<Weight>,
}

/// QSA indexer of one full-attention layer (Qwen4).
pub struct QsaWeights {
    /// `[n_head × head_dim, n_embd]`
    pub q_proj: Weight,
    /// `[head_dim, n_embd]`
    pub k_proj: Weight,
    pub q_norm: Vec<f32>,
    pub k_norm: Vec<f32>,
}

/// PLE block of one layer (Qwen4).
pub struct PleWeights {
    /// `[n_hc × n_embd, n_embd]`
    pub key: Weight,
    /// `[n_embd, n_embd]`
    pub value: Weight,
    pub norm_key: Vec<f32>,
    pub norm_query: Vec<f32>,
    pub norm_conv: Vec<f32>,
    /// Depthwise causal conv, `[n_hc × n_embd][kernel]` (tap 0 is the oldest).
    pub conv: Vec<f32>,
}

pub struct LayerWeights {
    pub attn_norm: Vec<f32>,
    pub wq: Weight,
    pub wk: Weight,
    pub wv: Weight,
    pub wo: Weight,
    pub bq: Option<Vec<f32>>,
    pub bk: Option<Vec<f32>>,
    pub bv: Option<Vec<f32>>,
    /// Output projection bias (gpt-oss).
    pub bo: Option<Vec<f32>>,
    /// Per-head attention sink logits (gpt-oss): an extra softmax entry with no value.
    pub sinks: Option<Vec<f32>>,
    /// Separate attention output gate `[q_dim, n_embd]`: `att *= sigmoid(gate·x)` (Muse Glimmer).
    pub wgate: Option<Weight>,
    pub q_norm: Option<Vec<f32>>,
    pub k_norm: Option<Vec<f32>>,
    pub post_attn_norm: Option<Vec<f32>>,
    pub delta: Option<DeltaLayerWeights>,
    pub ffn_norm: Vec<f32>,
    pub ffn: Ffn,
    pub post_ffn_norm: Option<Vec<f32>>,
    /// Hyper-connection mixers before the attention and feed-forward blocks (Qwen4; they
    /// replace `attn_norm` / `ffn_norm`, which are then empty).
    pub hc_attn: Option<HcWeights>,
    pub hc_ffn: Option<HcWeights>,
    pub qsa: Option<QsaWeights>,
    pub ple: Option<PleWeights>,
}

/// Gated feed-forward block `down(act(gate·x) * up·x)`.
pub struct DenseFfn {
    pub gate: Weight,
    pub up: Weight,
    pub down: Weight,
}

/// Mixture-of-experts feed-forward block (Mixtral, Qwen2-MoE, Qwen3-MoE).
pub struct MoeFfn {
    /// `[n_expert, n_embd]` router.
    pub router: Weight,
    pub experts: Vec<DenseFfn>,
    /// Experts evaluated per token (top-k).
    pub n_used: usize,
    /// Renormalize the top-k router probabilities to sum to one.
    pub norm_topk: bool,
    /// Always-on shared expert (Qwen2-MoE), optionally scaled by `sigmoid(shared_gate · x)`.
    pub shared: Option<DenseFfn>,
    pub shared_gate: Option<Vec<f32>>,
    /// Selected experts are summed with weight 1 (models converted from dense ones by
    /// `rie moefy`, GGUF key `rie.expert_gating = "unit"`): with all experts selected the
    /// result equals the original dense feed-forward block exactly.
    pub unit_weights: bool,
    /// Router bias added to the logits (gpt-oss).
    pub router_bias: Option<Vec<f32>>,
    pub gating: MoeGating,
    /// Per-expert projection biases (gpt-oss).
    pub exp_bias: Option<Box<ExpertBias>>,
}

/// Biases of every expert's projections, expert after expert.
pub struct ExpertBias {
    pub n_ff: usize,
    pub n_embd: usize,
    /// `[n_expert × n_ff]`
    pub gate: Vec<f32>,
    /// `[n_expert × n_ff]`
    pub up: Vec<f32>,
    /// `[n_expert × n_embd]`
    pub down: Vec<f32>,
}

impl ExpertBias {
    pub fn of(&self, ex: usize) -> FfnBias<'_> {
        let (ff, e) = (self.n_ff, self.n_embd);
        FfnBias {
            gate: Some(&self.gate[ex * ff..(ex + 1) * ff]),
            up: Some(&self.up[ex * ff..(ex + 1) * ff]),
            down: Some(&self.down[ex * e..(ex + 1) * e]),
        }
    }
}

/// Biases of one gated feed-forward block (each slice is added after its matmul).
#[derive(Clone, Copy, Default)]
pub struct FfnBias<'a> {
    pub gate: Option<&'a [f32]>,
    pub up: Option<&'a [f32]>,
    pub down: Option<&'a [f32]>,
}

pub enum Ffn {
    Dense(DenseFfn),
    Moe(MoeFfn),
}

impl Ffn {
    /// Every weight matrix in the block.
    pub fn weights(&self) -> Vec<&Weight> {
        match self {
            Ffn::Dense(d) => vec![&d.gate, &d.up, &d.down],
            Ffn::Moe(m) => {
                let mut v = vec![&m.router];
                for d in m.experts.iter().chain(m.shared.iter()) {
                    v.extend([&d.gate, &d.up, &d.down]);
                }
                v
            }
        }
    }
}

impl LayerWeights {
    /// Small per-layer weights besides the attention/DeltaNet and feed-forward matrices.
    fn extra_weights(&self) -> Vec<&Weight> {
        let mut v = Vec::new();
        for h in self.hc_attn.iter().chain(self.hc_ffn.iter()) {
            v.extend([&h.down, &h.up]);
            v.extend(h.inject.iter());
        }
        if let Some(q) = &self.qsa {
            v.extend([&q.q_proj, &q.k_proj]);
        }
        v.extend(self.wgate.iter());
        if let Some(p) = &self.ple {
            v.extend([&p.key, &p.value]);
        }
        v
    }

    pub fn all_weights(&self) -> Vec<&Weight> {
        let mut v = if let Some(d) = &self.delta {
            vec![&d.in_proj_qkv, &d.in_proj_z, &d.in_proj_b, &d.in_proj_a, &d.out_proj]
        } else {
            vec![&self.wq, &self.wk, &self.wv, &self.wo]
        };
        v.extend(self.ffn.weights());
        v.extend(self.extra_weights());
        v
    }

    pub fn non_routed_weights(&self) -> Vec<&Weight> {
        let mut v = if let Some(d) = &self.delta {
            vec![&d.in_proj_qkv, &d.in_proj_z, &d.in_proj_b, &d.in_proj_a, &d.out_proj]
        } else {
            vec![&self.wq, &self.wk, &self.wv, &self.wo]
        };
        match &self.ffn {
            Ffn::Dense(d) => v.extend([&d.gate, &d.up, &d.down]),
            Ffn::Moe(m) => {
                v.push(&m.router);
                if let Some(sh) = &m.shared {
                    v.extend([&sh.gate, &sh.up, &sh.down]);
                }
            }
        }
        v.extend(self.extra_weights());
        v
    }
}

/// Loaded model: configuration + weights (zero-copy views into the GGUF mmap).
pub struct Model {
    pub cfg: ModelConfig,
    pub token_embd: Weight,
    /// Empty for Qwen4, whose final hyper-connection mixer (`hc_head`) is the output norm.
    pub output_norm: Vec<f32>,
    /// Final hyper-connection mixer (Qwen4).
    pub hc_head: Option<HcWeights>,
    /// PLE n-gram table `[rows, head_dim]` (Qwen4), read a few rows per token.
    pub ple_table: Option<Weight>,
    /// Per-tensor scale of an FP8 PLE table (1 otherwise).
    pub ple_scale: f32,
    pub output: Weight,
    pub rope_factors: Option<Vec<f32>>,
    pub layers: Vec<LayerWeights>,
    /// Inkling 2 / Inkling 2 Loop, which run their own forward pass (`layers` is empty).
    pub inkling: Option<Box<inkling::InklingModel>>,
    pub gguf: Arc<GgufFile>,
}

fn weight(g: &GgufFile, t: &TensorInfo) -> Result<Weight> {
    // 3-D tensors are only valid for stacked experts (`*_exps`): [cols, rows, n_expert]
    // is stored expert after expert, i.e. as one `rows * n_expert` row-major matrix.
    let stacked_ok = t.name.contains("_exps") && t.dims.len() == 3;
    if t.dims.len() > 2 && !stacked_ok && t.dims[2..].iter().any(|&d| d != 1) {
        bail!(Unsupported, "tensor {} has shape {:?}", t.name, t.dims);
    }
    // SAFETY: the returned view is stored next to an Arc<GgufFile> that owns the mapping.
    Ok(unsafe { Weight::from_raw(t.ty, t.n_rows(), t.row_len(), g.tensor_data(t)) })
}

impl Model {
    /// True if the model keeps recurrent state that cannot roll back to an earlier position
    /// (Gated DeltaNet layers, Inkling 2's convolutions): a changed prefix is evaluated again.
    pub fn is_recurrent(&self) -> bool {
        self.cfg.delta.is_some() || self.inkling.is_some()
    }

    pub fn load(gguf: Arc<GgufFile>) -> Result<Self> {
        let cfg = ModelConfig::from_gguf(&gguf)?;
        let g = &*gguf;
        let get = |name: &str| -> Result<Weight> {
            let t = g.tensor(name).ok_or_else(|| Error::Missing(format!("tensor {name}")))?;
            weight(g, t)
        };
        let opt = |name: &str| -> Result<Option<Weight>> { g.tensor(name).map(|t| weight(g, t)).transpose() };
        let vec = |name: &str| -> Result<Vec<f32>> { Ok(get(name)?.to_f32()) };
        let opt_vec = |name: &str| -> Result<Option<Vec<f32>>> { Ok(opt(name)?.map(|w| w.to_f32())) };
        // a vector of `len` values whatever its stored shape (gammas, conv kernels)
        let flat = |name: &str, len: usize| -> Result<Vec<f32>> {
            let t = g.tensor(name).ok_or_else(|| Error::Missing(format!("tensor {name}")))?;
            if t.n_elements() as usize != len {
                bail!(Format, "{name}: {} values, expected {len}", t.n_elements());
            }
            let mut out = vec![0.0; len];
            crate::quant::dequantize_row(t.ty, g.tensor_data(t), &mut out);
            Ok(out)
        };
        let shape = |name: &str, w: &Weight, rows: usize, cols: usize| -> Result<()> {
            if w.rows != rows || w.cols != cols {
                bail!(Format, "{name}: shape {}x{}, expected {rows}x{cols}", w.rows, w.cols);
            }
            Ok(())
        };
        // a weight stored either merged as `[a | b]` rows or as two tensors
        let split2 = |merged: &str, a: &str, b: &str, rows_a: usize, rows_b: usize| -> Result<(Weight, Weight)> {
            match opt(merged)? {
                Some(m) => {
                    if m.rows != rows_a + rows_b {
                        bail!(Format, "{merged}: {} rows, expected {}", m.rows, rows_a + rows_b);
                    }
                    Ok((m.slice_rows(0, rows_a), m.slice_rows(rows_a, rows_b)))
                }
                None => Ok((get(a)?, get(b)?)),
            }
        };
        let qwen4 = cfg.arch == Arch::Qwen4Exp;
        let hc_dim = cfg.hc.as_ref().map_or(0, |h| h.n * cfg.n_embd);
        let load_hc = |prefix: &str, with_inject: bool| -> Result<HcWeights> {
            let hc = cfg.hc.as_ref().ok_or_else(|| Error::Missing("hyper-connection config".into()))?;
            let (n, lr) = (hc.n, hc.low_rank);
            let norm = flat(&format!("{prefix}_norm.weight"), hc_dim)?;
            let up = get(&format!("{prefix}_up.weight"))?;
            shape(&format!("{prefix}_up"), &up, hc_dim, lr)?;
            let (down, inject) = if with_inject {
                let (d, i) = split2(
                    &format!("{prefix}_down_inject.weight"),
                    &format!("{prefix}_down.weight"),
                    &format!("{prefix}_inject.weight"),
                    lr,
                    n,
                )?;
                shape(&format!("{prefix}_inject"), &i, n, hc_dim)?;
                (d, Some(i))
            } else {
                (get(&format!("{prefix}_down.weight"))?, None)
            };
            shape(&format!("{prefix}_down"), &down, lr, hc_dim)?;
            Ok(HcWeights { norm, down, up, inject })
        };

        let token_embd = get("token_embd.weight")?;
        if token_embd.cols != cfg.n_embd {
            bail!(Format, "token_embd has {} columns, expected {}", token_embd.cols, cfg.n_embd);
        }
        if matches!(cfg.arch, Arch::Inkling2 | Arch::Inkling2Loop) {
            let ink = inkling::InklingModel::load(g, &cfg.arch_name, cfg.n_embd, cfg.n_layer, cfg.rms_eps)?;
            let output = get("output.weight")?;
            if output.cols != cfg.n_embd || output.rows < cfg.n_vocab || token_embd.rows < cfg.n_vocab {
                bail!(Format, "inkling2: output or embedding tables smaller than the vocabulary");
            }
            return Ok(Model {
                output_norm: vec("output_norm.weight")?,
                cfg,
                token_embd,
                hc_head: None,
                ple_table: None,
                ple_scale: 1.0,
                output,
                rope_factors: None,
                layers: Vec::new(),
                inkling: Some(Box::new(ink)),
                gguf: gguf.clone(),
            });
        }
        let output = opt("output.weight")?.unwrap_or_else(|| token_embd.clone());
        let (output_norm, hc_head) =
            if qwen4 { (Vec::new(), Some(load_hc("output_hc", false)?)) } else { (vec("output_norm.weight")?, None) };
        let (ple_table, ple_scale) = match &cfg.ple {
            None => (None, 1.0),
            Some(pc) => {
                let t = get("per_layer_token_embd.weight")?;
                let need = (0..pc.n_heads).map(|h| pc.offsets[h] + pc.vocab_sizes[h]).max().unwrap_or(0);
                if t.cols != pc.head_dim || (t.rows as u64) < need {
                    bail!(Format, "per_layer_token_embd: shape {}x{}, the PLE heads need {need}x{}", t.rows, t.cols, pc.head_dim);
                }
                let scale = match g.tensor("per_layer_token_embd.scale") {
                    Some(_) => flat("per_layer_token_embd.scale", 1)?[0],
                    None => 1.0,
                };
                (Some(t), scale)
            }
        };
        let rope_factors = match opt_vec("rope_freqs.weight")? {
            Some(v) => Some(v),
            None => opt_vec("rope_factors_short.weight")?,
        };

        let (q_dim, kv_dim) = (cfg.q_dim(), cfg.kv_dim());
        let q_proj_rows = if cfg.attn_output_gate { 2 * q_dim } else { q_dim };
        let empty_w = || unsafe { Weight::from_raw(GgmlType::F32, 0, cfg.n_embd, &[]) };
        let mut layers = Vec::with_capacity(cfg.n_layer);
        for il in 0..cfg.n_layer {
            let p = |s: &str| format!("blk.{il}.{s}");
            let is_linear = cfg.layer_is_linear.get(il).copied().unwrap_or(false);
            let (wq, wk, wv, wo, delta) = if is_linear {
                let dc = cfg.delta.as_ref().ok_or_else(|| Error::Missing("delta config".into()))?;
                let (cd, vd, nv) = (dc.conv_dim(), dc.value_dim(), dc.n_v_heads);
                // converters write the shared-input pairs merged ([qkv | z], [beta | alpha])
                let (in_proj_qkv, in_proj_z) = split2(&p("attn_qkv_gate.weight"), &p("attn_qkv.weight"), &p("attn_gate.weight"), cd, vd)?;
                let (in_proj_b, in_proj_a) = split2(&p("ssm_beta_alpha.weight"), &p("ssm_beta.weight"), &p("ssm_alpha.weight"), nv, nv)?;
                let out_proj = get(&p("ssm_out.weight"))?;
                for (name, w, rows, cols) in [
                    ("attn_qkv", &in_proj_qkv, cd, cfg.n_embd),
                    ("attn_gate", &in_proj_z, vd, cfg.n_embd),
                    ("ssm_beta", &in_proj_b, nv, cfg.n_embd),
                    ("ssm_alpha", &in_proj_a, nv, cfg.n_embd),
                    ("ssm_out", &out_proj, cfg.n_embd, vd),
                ] {
                    if w.rows != rows || w.cols != cols {
                        bail!(Format, "blk.{il}.{name}: shape {}x{}, expected {rows}x{cols}", w.rows, w.cols);
                    }
                }
                let conv_w = flat(&p("ssm_conv1d.weight"), cd * dc.conv_kernel)?;
                let dt_bias = flat(&p("ssm_dt.bias"), nv)?;
                let a_log = flat(&p("ssm_a"), nv)?;
                let norm_w = flat(&p("ssm_norm.weight"), dc.v_head_dim)?;
                (
                    empty_w(),
                    empty_w(),
                    empty_w(),
                    empty_w(),
                    Some(DeltaLayerWeights { in_proj_qkv, in_proj_z, in_proj_b, in_proj_a, conv_w, dt_bias, a_log, norm_w, out_proj }),
                )
            } else {
                let (wq, wk, wv) = if let Some(qkv) = opt(&p("attn_qkv.weight"))? {
                    if qkv.rows != q_proj_rows + 2 * kv_dim {
                        bail!(Format, "fused qkv has {} rows, expected {}", qkv.rows, q_proj_rows + 2 * kv_dim);
                    }
                    (qkv.slice_rows(0, q_proj_rows), qkv.slice_rows(q_proj_rows, kv_dim), qkv.slice_rows(q_proj_rows + kv_dim, kv_dim))
                } else {
                    (get(&p("attn_q.weight"))?, get(&p("attn_k.weight"))?, get(&p("attn_v.weight"))?)
                };
                let wo = get(&p("attn_output.weight"))?;
                (wq, wk, wv, wo, None)
            };
            let ffn = if let Some(router) = opt(&p("ffn_gate_inp.weight"))? {
                let (ne, ff) = (cfg.n_expert, cfg.n_ff_exp);
                if ne == 0 || router.rows != ne || router.cols != cfg.n_embd {
                    bail!(Format, "blk.{il}.ffn_gate_inp: shape {}x{} (expert_count {ne})", router.rows, router.cols);
                }
                let stacked = |name: &str, rows: usize, cols: usize| -> Result<Weight> {
                    let w = get(&p(name))?;
                    if w.rows != rows * ne || w.cols != cols {
                        bail!(Format, "blk.{il}.{name}: shape {}x{}, expected {}x{cols}", w.rows, w.cols, rows * ne);
                    }
                    Ok(w)
                };
                let d_all = stacked("ffn_down_exps.weight", cfg.n_embd, ff)?;
                let experts = if g.tensor(&p("ffn_gate_up_exps.weight")).is_some() {
                    // fused per expert: ff gate rows, then ff up rows
                    let gu = stacked("ffn_gate_up_exps.weight", 2 * ff, cfg.n_embd)?;
                    (0..ne)
                        .map(|x| DenseFfn {
                            gate: gu.slice_rows(2 * x * ff, ff),
                            up: gu.slice_rows((2 * x + 1) * ff, ff),
                            down: d_all.slice_rows(x * cfg.n_embd, cfg.n_embd),
                        })
                        .collect()
                } else {
                    let g_all = stacked("ffn_gate_exps.weight", ff, cfg.n_embd)?;
                    let u_all = stacked("ffn_up_exps.weight", ff, cfg.n_embd)?;
                    (0..ne)
                        .map(|x| DenseFfn {
                            gate: g_all.slice_rows(x * ff, ff),
                            up: u_all.slice_rows(x * ff, ff),
                            down: d_all.slice_rows(x * cfg.n_embd, cfg.n_embd),
                        })
                        .collect()
                };
                let shared = match opt(&p("ffn_gate_shexp.weight"))? {
                    Some(gate) => Some(DenseFfn { gate, up: get(&p("ffn_up_shexp.weight"))?, down: get(&p("ffn_down_shexp.weight"))? }),
                    None => None,
                };
                let flat_opt = |name: &str, len: usize| -> Result<Option<Vec<f32>>> {
                    match g.tensor(&p(name)) {
                        Some(_) => Ok(Some(flat(&p(name), len)?)),
                        None => Ok(None),
                    }
                };
                let exp_bias = match flat_opt("ffn_gate_exps.bias", ne * ff)? {
                    Some(gate) => Some(Box::new(ExpertBias {
                        n_ff: ff,
                        n_embd: cfg.n_embd,
                        gate,
                        up: flat(&p("ffn_up_exps.bias"), ne * ff)?,
                        down: flat(&p("ffn_down_exps.bias"), ne * cfg.n_embd)?,
                    })),
                    None => None,
                };
                Ffn::Moe(MoeFfn {
                    router_bias: flat_opt("ffn_gate_inp.bias", ne)?,
                    gating: cfg.moe_gating,
                    exp_bias,
                    router,
                    experts,
                    n_used: cfg.n_expert_used.clamp(1, ne),
                    norm_topk: cfg.expert_norm_topk,
                    shared,
                    shared_gate: opt_vec(&p("ffn_gate_inp_shexp.weight"))?,
                    unit_weights: gguf.get_str("rie.expert_gating") == Some("unit"),
                })
            } else {
                let (gate, up) = match opt(&p("ffn_gate.weight"))? {
                    Some(gw) => (gw, get(&p("ffn_up.weight"))?),
                    None => {
                        let up = get(&p("ffn_up.weight"))?;
                        if up.rows != 2 * cfg.n_ff {
                            bail!(Unsupported, "layer {il}: missing ffn_gate and ffn_up is not fused");
                        }
                        (up.slice_rows(0, cfg.n_ff), up.slice_rows(cfg.n_ff, cfg.n_ff))
                    }
                };
                let down = get(&p("ffn_down.weight"))?;
                for (name, w, rows, cols) in [
                    ("ffn_gate", &gate, cfg.n_ff, cfg.n_embd),
                    ("ffn_up", &up, cfg.n_ff, cfg.n_embd),
                    ("ffn_down", &down, cfg.n_embd, cfg.n_ff),
                ] {
                    if w.rows != rows || w.cols != cols {
                        bail!(Format, "blk.{il}.{name}: shape {}x{}, expected {rows}x{cols}", w.rows, w.cols);
                    }
                }
                Ffn::Dense(DenseFfn { gate, up, down })
            };
            let qsa = match &cfg.qsa {
                Some(qc) if qc.layers[il] => {
                    let q_proj = get(&p("indexer.q_proj.weight"))?;
                    let k_proj = get(&p("indexer.k_proj.weight"))?;
                    shape(&p("indexer.q_proj"), &q_proj, qc.n_head * qc.head_dim, cfg.n_embd)?;
                    shape(&p("indexer.k_proj"), &k_proj, qc.head_dim, cfg.n_embd)?;
                    if qc.head_dim < cfg.rope_dim {
                        bail!(Format, "indexer head size {} is smaller than the rotary dimension {}", qc.head_dim, cfg.rope_dim);
                    }
                    Some(QsaWeights {
                        q_proj,
                        k_proj,
                        q_norm: flat(&p("indexer.q_norm.weight"), qc.head_dim)?,
                        k_norm: flat(&p("indexer.k_norm.weight"), qc.head_dim)?,
                    })
                }
                _ => None,
            };
            let ple = match &cfg.ple {
                Some(pc) if pc.layer == il => {
                    let key = get(&p("ple_key.weight"))?;
                    let value = get(&p("ple_value.weight"))?;
                    shape(&p("ple_key"), &key, hc_dim, cfg.n_embd)?;
                    shape(&p("ple_value"), &value, cfg.n_embd, cfg.n_embd)?;
                    Some(PleWeights {
                        key,
                        value,
                        norm_key: flat(&p("ple_norm_key.weight"), hc_dim)?,
                        norm_query: flat(&p("ple_norm_query.weight"), hc_dim)?,
                        norm_conv: flat(&p("ple_norm_conv.weight"), hc_dim)?,
                        conv: flat(&p("ple_conv1d.weight"), hc_dim * pc.conv_kernel)?,
                    })
                }
                _ => None,
            };
            let (hc_attn, hc_ffn) =
                if qwen4 { (Some(load_hc(&p("hc_attn"), true)?), Some(load_hc(&p("hc_ffn"), true)?)) } else { (None, None) };
            let lw = LayerWeights {
                hc_attn,
                hc_ffn,
                qsa,
                ple,
                attn_norm: if qwen4 { Vec::new() } else { vec(&p("attn_norm.weight"))? },
                wo,
                bq: opt_vec(&p("attn_q.bias"))?,
                bk: opt_vec(&p("attn_k.bias"))?,
                bv: opt_vec(&p("attn_v.bias"))?,
                bo: opt_vec(&p("attn_output.bias"))?,
                sinks: opt_vec(&p("attn_sinks.weight"))?,
                wgate: if is_linear { None } else { opt(&p("attn_gate.weight"))? },
                q_norm: opt_vec(&p("attn_q_norm.weight"))?,
                k_norm: opt_vec(&p("attn_k_norm.weight"))?,
                // gpt-oss names its pre-FFN norm `post_attention_norm`
                // without an `ffn_norm`, llama.cpp's `post_attention_norm` is the norm before the
                // feed-forward (gpt-oss, Qwen3.5), not one after the attention (Gemma, Muse)
                post_attn_norm: if g.tensor(&p("ffn_norm.weight")).is_none() { None } else { opt_vec(&p("post_attention_norm.weight"))? },
                delta,
                ffn_norm: match opt_vec(&p("ffn_norm.weight"))? {
                    Some(v) => v,
                    None if qwen4 => Vec::new(),
                    None => vec(&p("post_attention_norm.weight"))?,
                },
                ffn,
                post_ffn_norm: opt_vec(&p("post_ffw_norm.weight"))?,
                wq,
                wk,
                wv,
            };
            if lw.delta.is_none() {
                let checks = [
                    ("attn_q", &lw.wq, q_proj_rows, cfg.n_embd),
                    ("attn_k", &lw.wk, kv_dim, cfg.n_embd),
                    ("attn_v", &lw.wv, kv_dim, cfg.n_embd),
                    ("attn_output", &lw.wo, cfg.n_embd, q_dim),
                ];
                for (name, w, rows, cols) in checks {
                    if w.rows != rows || w.cols != cols {
                        bail!(Format, "blk.{il}.{name}: shape {}x{}, expected {rows}x{cols}", w.rows, w.cols);
                    }
                }
            }
            if let Some(qn) = &lw.q_norm {
                if qn.len() != cfg.head_dim {
                    bail!(Unsupported, "q_norm over {} elements (expected per-head {})", qn.len(), cfg.head_dim);
                }
            }
            layers.push(lw);
        }
        if output.cols != cfg.n_embd || output.rows < cfg.n_vocab {
            bail!(Format, "output matrix {}x{} does not cover vocabulary {} x {}", output.rows, output.cols, cfg.n_vocab, cfg.n_embd);
        }
        Ok(Model { cfg, token_embd, output_norm, hc_head, ple_table, ple_scale, output, rope_factors, layers, inkling: None, gguf })
    }

    /// Layer streaming: ask the OS to start reading layer `il` from storage
    /// (`release == false`), or to drop its pages from RAM (`release == true`). Dropped
    /// pages of a read-only mapping are transparently re-read on next use, so models
    /// larger than free RAM keep running instead of being killed by the low-memory killer.
    /// No-op for models held in memory.
    pub fn advise_layer(&self, il: usize, release: bool) {
        if self.gguf.is_mapped() {
            if let Some(l) = self.layers.get(il) {
                let adv = if release { Advice::DontNeed } else { Advice::WillNeed };
                l.all_weights().iter().for_each(|w| w.advise(adv));
            }
        }
    }

    /// TokenWing-style selective MoE streaming: prefetch/release only non-routed weights
    /// plus the predicted/selected expert indices instead of all `N` experts.
    pub fn advise_moe_experts(&self, il: usize, experts: &[usize], release: bool) {
        if self.gguf.is_mapped() {
            if let Some(l) = self.layers.get(il) {
                let adv = if release { Advice::DontNeed } else { Advice::WillNeed };
                for w in l.non_routed_weights() {
                    w.advise(adv);
                }
                if let Ffn::Moe(m) = &l.ffn {
                    for &ex in experts {
                        if let Some(e) = m.experts.get(ex) {
                            e.gate.advise(adv);
                            e.up.advise(adv);
                            e.down.advise(adv);
                        }
                    }
                }
            }
        }
    }

    /// Matrices worth repacking to [`GgmlType::Lut4`]: the low-bit ones every token uses.
    fn repackable(&mut self) -> Vec<&mut Weight> {
        let mut v = vec![&mut self.output];
        if let Some(m) = &mut self.inkling {
            v.extend(m.repackable());
        }
        for l in &mut self.layers {
            v.extend([&mut l.wq, &mut l.wk, &mut l.wv, &mut l.wo]);
            let blocks: Vec<&mut DenseFfn> = match &mut l.ffn {
                Ffn::Dense(d) => vec![d],
                Ffn::Moe(m) => m.experts.iter_mut().chain(m.shared.iter_mut()).collect(),
            };
            v.extend(blocks.into_iter().flat_map(|d| [&mut d.gate, &mut d.up, &mut d.down]));
        }
        v.retain(|w| w.rows > 0 && crate::quant::iq::can_repack(w.ty));
        v
    }

    /// RAM that [`Model::repack_low_bit`] would allocate.
    pub fn repack_bytes(&mut self) -> usize {
        self.repackable().iter().map(|w| w.rows * GgmlType::Lut4.row_bytes(w.cols)).sum()
    }

    /// Copy IQ1/IQ2/IQ3/Q3_K matrices to a 4-bit table format that decodes several times
    /// faster. Lossless, but takes [`Model::repack_bytes`] of RAM instead of file-backed
    /// pages. Returns that size.
    pub fn repack_low_bit(&mut self) -> usize {
        let bytes = self.repack_bytes();
        let todo = std::sync::Mutex::new(self.repackable());
        let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
        std::thread::scope(|s| {
            for _ in 0..threads {
                s.spawn(|| loop {
                    let Some(w) = todo.lock().unwrap().pop() else { break };
                    *w = w.repacked();
                });
            }
        });
        bytes
    }

    /// Total bytes of weights (as stored).
    pub fn weight_bytes(&self) -> usize {
        let mut n = self.token_embd.size_bytes();
        if !std::ptr::eq(self.output.data().as_ptr(), self.token_embd.data().as_ptr()) {
            n += self.output.size_bytes();
        }
        n += self.ple_table.as_ref().map_or(0, |t| t.size_bytes());
        for l in &self.layers {
            for w in l.all_weights() {
                n += w.size_bytes();
            }
        }
        n
    }

    pub fn n_params(&self) -> usize {
        let c = &self.cfg;
        let ffn = if c.n_expert > 0 { c.n_expert * 3 * c.n_embd * c.n_ff_exp + c.n_expert * c.n_embd } else { 3 * c.n_embd * c.n_ff };
        let per_layer = c.n_embd * (c.q_dim() + 2 * c.kv_dim()) + c.q_dim() * c.n_embd + ffn;
        c.n_vocab * c.n_embd * if std::ptr::eq(self.output.data().as_ptr(), self.token_embd.data().as_ptr()) { 1 } else { 2 }
            + c.n_layer * per_layer
    }

    /// Dominant weight quantization type (by bytes), for display.
    pub fn main_type(&self) -> GgmlType {
        let mut counts: Vec<(GgmlType, usize)> = Vec::new();
        for l in &self.layers {
            for w in l.all_weights() {
                match counts.iter_mut().find(|(t, _)| *t == w.ty) {
                    Some((_, n)) => *n += w.size_bytes(),
                    None => counts.push((w.ty, w.size_bytes())),
                }
            }
        }
        counts.into_iter().max_by_key(|(_, n)| *n).map(|(t, _)| t).unwrap_or(GgmlType::F32)
    }
}

/// A compute backend able to run the transformer forward pass.
pub trait Backend: Send {
    fn name(&self) -> String;
    /// Maximum number of tokens per `forward` call.
    fn max_batch(&self) -> usize;
    /// Context window size (KV cache capacity in positions).
    fn n_ctx(&self) -> usize;
    /// Evaluate `tokens` at positions `pos..pos+n` (the KV cache must already hold
    /// positions `< pos`). Writes the logits of the last token into `logits`
    /// (length `n_vocab`), or of every token (`n * n_vocab`) when `all_logits`.
    fn forward(&mut self, tokens: &[u32], pos: usize, all_logits: bool, logits: &mut [f32]) -> Result<()>;
    /// Final normalized hidden states (the output-head input) of the rows whose logits the
    /// last `forward` produced, `rows × n_embd`. Used by the online-learning adapters.
    /// Backends that cannot provide them return `None` (adapters are then disabled).
    fn hidden(&self) -> Option<&[f32]> {
        None
    }
    /// Counters of the expert cache when streaming experts from storage.
    fn stream_stats(&self) -> Option<crate::stream::StreamStats> {
        None
    }
    /// Attach or clear an adapter (`adapter.gguf`) for LoRA inference.
    /// Change the order layers run in (CPU backend only).
    fn set_layer_order(&mut self, _order: &[usize]) -> Result<()> {
        bail!(Unsupported, "this backend cannot reorder layers")
    }
    fn set_lora(&mut self, lora: Option<Arc<crate::lora::LoraAdapter>>) -> Result<()> {
        if lora.is_some() {
            bail!(Unsupported, "LoRA adapters are only supported on the CPU backend");
        }
        Ok(())
    }
}
