//! Thinking Machines Inkling 2 and Inkling 2 Loop (llama.cpp `inkling2`, `inkling2_loop`).
//!
//! The layers differ enough from the rest of the engine to get their own forward pass:
//!
//! * no RoPE: a hidden-state conditioned **relative-position bias** (`R = attn_rel·x`, clipped,
//!   times a bank of bias-vs-distance profiles) and a per-query **sink** logit;
//! * Q and K are L2-clipped, V gets a weightless RMS norm; full-attention layers scale Q and
//!   R by `tau = 1 + alpha·ln(max(1, (pos + 1)/floor))`;
//! * short causal **convolutions** (with a residual) on K, V, the attention output and the
//!   FFN output; full-attention layers add per-head taps computed from the input;
//! * **attention over depth**: every block of `block` layers starts a fresh residual stream,
//!   and each layer reads its attention and FFN inputs as a learned-query mix of the earlier
//!   block outputs and the current stream (all RMS-normalized);
//! * a sigmoid-routed MoE with a selection bias and a softcapped SwiGLU (`situ`);
//! * the Loop variant runs the core layers `[start, end)` several times; each later pass
//!   restarts from the prelude output and mixes messages from the previous pass into its
//!   inputs through gated controllers.
//!
//! The KV cache is f32 (sliding-window layers keep a ring of `window + max_batch` slots),
//! and the convolutions keep their last `n_conv - 1` inputs per layer visit.

use super::Model;
use crate::error::{bail, Error, Result};
use crate::gguf::GgufFile;
use crate::kernels::matmul::{formats_for, matmul, QuantActs};
use crate::lora::{ExpertLora, LayerLora, LoraAdapter, LoraPair};
use crate::tensor::Weight;
use crate::threadpool::ThreadPool;

/// A weight with an optional per-tensor (1 value), per-output-row, or per-expert output scale
/// (`<name>.scale`, written by NVFP4 converters).
#[derive(Clone)]
pub struct Scaled {
    pub w: Weight,
    pub scale: Option<Vec<f32>>,
}

pub struct InkLayer {
    pub swa: bool,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    /// distances with a relative bias: the window on sliding layers, `rel_extent` otherwise
    pub extent: usize,
    pub attn_norm: Option<Vec<f32>>,
    /// full-attention layers: separate Q, K and V input norms
    pub qkv_norm: Option<[Vec<f32>; 3]>,
    pub wq: Scaled,
    pub wk: Scaled,
    pub wv: Scaled,
    pub wo: Scaled,
    pub wgate: Scaled,
    pub q_clip: Vec<f32>,
    pub sink: Scaled,
    pub rel: Scaled,
    /// `[extent][n_rel]`
    pub rel_bias: Vec<f32>,
    pub rel_clip: Vec<f32>,
    /// convolution kernels `[channels][n_conv]`, oldest tap first
    pub k_conv: Vec<f32>,
    pub v_conv: Vec<f32>,
    pub attn_post_conv: Vec<f32>,
    pub ffn_post_conv: Vec<f32>,
    pub k_conv_proj: Option<Scaled>,
    pub v_conv_proj: Option<Scaled>,
    /// `[1 or 3][n_embd]`, absent on layer 0
    pub attn_res_query: Option<Vec<f32>>,
    pub ffn_res_query: Vec<f32>,
    pub ffn_norm: Vec<f32>,
    pub router: Weight,
    pub probs_b: Option<Vec<f32>>,
    /// `[n_expert][2·n_ff]` rows: gate rows then up rows of each expert
    pub gate_up: Scaled,
    /// `[n_expert][n_embd]` rows
    pub down: Scaled,
}

/// Gated controller of a looped layer: `(1 - tanh(forget·g))·x + tanh(gain·g)·m`, `g = down·[norm x; norm m]`.
pub struct Ctrl {
    pub down: Weight,
    pub gain: Weight,
    pub forget: Weight,
}

pub struct LoopLayer {
    /// `[4][n_embd]`: queries of the Q, K, V and FFN messages
    pub msg_query: Vec<f32>,
    pub ctrl: [Ctrl; 4],
}

pub struct LoopCfg {
    pub start: usize,
    pub end: usize,
    pub passes: usize,
    pub layers: Vec<LoopLayer>,
}

pub struct InklingModel {
    pub n_vocab: usize,
    pub eps: f32,
    pub block: usize,
    pub n_conv: usize,
    pub n_rel: usize,
    pub n_swa: usize,
    pub qk_clip: f32,
    pub rel_clip: f32,
    pub log_floor: f32,
    pub log_alpha: f32,
    pub situ_beta: f32,
    pub situ_lb: f32,
    pub route_scale: f32,
    pub n_expert: usize,
    pub n_used: usize,
    pub n_ff: usize,
    pub softcap: Option<f32>,
    pub tok_norm: Vec<f32>,
    pub output_res_query: Vec<f32>,
    pub layers: Vec<InkLayer>,
    pub looped: Option<LoopCfg>,
}

/// Per-layer value of a key that is either one number or an array with one entry per layer.
fn per_layer(g: &GgufFile, key: &str, n: usize) -> Option<Vec<usize>> {
    if let Some(a) = g.get_arr(key) {
        let v: Option<Vec<usize>> = a.iter().map(|x| x.as_u64().map(|v| v as usize)).collect();
        return v.filter(|v| v.len() >= n);
    }
    g.get_u64(key).map(|v| vec![v as usize; n])
}

impl InklingModel {
    pub fn load(g: &GgufFile, arch: &str, n_embd: usize, n_layer: usize, eps: f32) -> Result<Self> {
        let key = |k: &str| format!("{arch}.{k}");
        let req = |k: &str| -> Result<usize> {
            g.get_u64(&key(k)).map(|v| v as usize).ok_or_else(|| Error::Missing(format!("metadata {}", key(k))))
        };
        let reqf = |k: &str| -> Result<f32> { g.get_f32(&key(k)).ok_or_else(|| Error::Missing(format!("metadata {}", key(k)))) };
        let tensor = |name: &str| -> Result<Weight> {
            let t = g.tensor(name).ok_or_else(|| Error::Missing(format!("tensor {name}")))?;
            // stacked experts are [cols, rows, n_expert], stored expert after expert
            Ok(unsafe { Weight::from_raw(t.ty, t.n_rows(), t.row_len(), g.tensor_data(t)) })
        };
        let flat = |name: &str, len: usize| -> Result<Vec<f32>> {
            let t = g.tensor(name).ok_or_else(|| Error::Missing(format!("tensor {name}")))?;
            if t.n_elements() as usize != len {
                bail!(Format, "{name}: {} values, expected {len}", t.n_elements());
            }
            let mut out = vec![0.0; len];
            crate::quant::dequantize_row(t.ty, g.tensor_data(t), &mut out);
            Ok(out)
        };
        let opt_flat = |name: &str, len: usize| -> Result<Option<Vec<f32>>> {
            if g.tensor(name).is_some() {
                flat(name, len).map(Some)
            } else {
                Ok(None)
            }
        };
        let scaled = |name: &str, rows: usize, cols: usize, n_scale: &[usize]| -> Result<Scaled> {
            let w = tensor(&format!("{name}.weight"))?;
            if w.rows != rows || w.cols != cols {
                bail!(Format, "{name}: shape {}x{}, expected {rows}x{cols}", w.rows, w.cols);
            }
            let sname = format!("{name}.scale");
            let scale = match g.tensor(&sname) {
                None => None,
                Some(t) => {
                    let n = t.n_elements() as usize;
                    if n != 1 && !n_scale.contains(&n) {
                        bail!(Format, "{sname}: {n} values do not match {name}");
                    }
                    Some(flat(&sname, n)?)
                }
            };
            Ok(Scaled { w, scale })
        };

        let n_vocab = g
            .get_arr("tokenizer.ggml.tokens")
            .map(|a| a.len())
            .or_else(|| g.get_u64(&key("vocab_size_unpadded")).map(|v| v as usize))
            .ok_or_else(|| Error::Missing("vocabulary".into()))?;
        let block = req("attn_res.block_size")?;
        let n_conv = req("shortconv.l_cache")?;
        let n_rel = req("attention.relative_length")?;
        let rel_extent = req("attention.relative_extent")?;
        let n_swa = req("attention.sliding_window")?;
        let n_expert = req("expert_count")?;
        let n_ff = req("expert_feed_forward_length")?;
        let heads = per_layer(g, &key("attention.head_count"), n_layer).ok_or_else(|| Error::Missing(key("attention.head_count")))?;
        let heads_kv = per_layer(g, &key("attention.head_count_kv"), n_layer).unwrap_or_else(|| heads.clone());
        let used = per_layer(g, &key("expert_used_count"), n_layer).ok_or_else(|| Error::Missing(key("expert_used_count")))?;
        let hd_full = req("attention.key_length")?;
        let hd_swa = g.get_u64(&key("attention.key_length_swa")).map(|v| v as usize).unwrap_or(hd_full);
        let swa: Vec<bool> = g
            .get_arr(&key("attention.sliding_window_pattern"))
            .filter(|a| a.len() == n_layer)
            .and_then(|a| a.iter().map(|v| v.as_bool().or_else(|| v.as_u64().map(|x| x != 0))).collect())
            .ok_or_else(|| Error::Format(format!("{} must list every layer", key("attention.sliding_window_pattern"))))?;
        if !(2..=64).contains(&n_conv) || block == 0 || n_rel == 0 || n_swa == 0 {
            bail!(Format, "inkling2: invalid convolution, block, relative or window size");
        }
        if used.iter().any(|&u| u != used[0]) {
            bail!(Unsupported, "inkling2: a different expert count per layer");
        }

        let mut layers = Vec::with_capacity(n_layer);
        for il in 0..n_layer {
            let p = |s: &str| format!("blk.{il}.{s}");
            let (nh, nkv) = (heads[il], heads_kv[il]);
            let hd = if swa[il] { hd_swa } else { hd_full };
            if nkv == 0 || nh % nkv != 0 {
                bail!(Format, "inkling2 layer {il}: {nh} heads over {nkv} KV heads");
            }
            let (qd, kvd) = (nh * hd, nkv * hd);
            let extent = if swa[il] { n_swa } else { rel_extent };
            let e = n_embd;
            let (attn_norm, qkv_norm, k_conv_proj, v_conv_proj) = if swa[il] {
                (Some(flat(&p("attn_norm.weight"), e)?), None, None, None)
            } else {
                (
                    None,
                    Some([
                        flat(&p("attn_q_inp_norm.weight"), e)?,
                        flat(&p("attn_k_inp_norm.weight"), e)?,
                        flat(&p("attn_v_inp_norm.weight"), e)?,
                    ]),
                    Some(scaled(&p("attn_k_conv_proj"), n_conv * nkv, e, &[])?),
                    Some(scaled(&p("attn_v_conv_proj"), n_conv * nkv, e, &[])?),
                )
            };
            let nq = if swa[il] { 1 } else { 3 };
            layers.push(InkLayer {
                swa: swa[il],
                n_head: nh,
                n_head_kv: nkv,
                head_dim: hd,
                extent,
                attn_norm,
                qkv_norm,
                wq: scaled(&p("attn_q"), qd, e, &[qd])?,
                wk: scaled(&p("attn_k"), kvd, e, &[kvd])?,
                wv: scaled(&p("attn_v"), kvd, e, &[kvd])?,
                wo: scaled(&p("attn_output"), e, qd, &[e])?,
                wgate: scaled(&p("attn_gate"), qd, e, &[qd])?,
                q_clip: flat(&p("attn_q_clip.weight"), qd)?,
                sink: scaled(&p("attn_sink_proj"), nh, e, &[nh])?,
                rel: scaled(&p("attn_rel"), nh * n_rel, e, &[nh * n_rel])?,
                rel_bias: flat(&p("attn_rel_bias.weight"), extent * n_rel)?,
                rel_clip: flat(&p("attn_rel_clip.weight"), nh * n_rel)?,
                k_conv: flat(&p("attn_k_conv.weight"), kvd * n_conv)?,
                v_conv: flat(&p("attn_v_conv.weight"), kvd * n_conv)?,
                attn_post_conv: flat(&p("attn_post_conv.weight"), e * n_conv)?,
                ffn_post_conv: flat(&p("ffn_post_conv.weight"), e * n_conv)?,
                k_conv_proj,
                v_conv_proj,
                attn_res_query: if il > 0 { Some(flat(&p("attn_res_query.weight"), nq * e)?) } else { None },
                ffn_res_query: flat(&p("ffn_res_query.weight"), e)?,
                ffn_norm: flat(&p("ffn_norm.weight"), e)?,
                router: {
                    let w = tensor(&p("ffn_gate_inp.weight"))?;
                    if w.rows != n_expert || w.cols != e {
                        bail!(Format, "{}: shape {}x{}", p("ffn_gate_inp"), w.rows, w.cols);
                    }
                    w
                },
                probs_b: opt_flat(&p("exp_probs_b.bias"), n_expert)?,
                gate_up: scaled(&p("ffn_gate_up_exps"), n_expert * 2 * n_ff, e, &[n_expert])?,
                down: scaled(&p("ffn_down_exps"), n_expert * e, n_ff, &[n_expert])?,
            });
        }

        let looped = if arch == "inkling2_loop" {
            let (start, end, passes) = (req("loop.start")?, req("loop.end")?, req("loop.count")?);
            let rank = req("loop.gate_rank")?;
            if start == 0 || start >= end || end > n_layer || start % block != 0 || end % block != 0 || passes < 1 {
                bail!(Format, "inkling2_loop: invalid loop core [{start}, {end}) x {passes}");
            }
            let mut ll = Vec::new();
            for il in start..end {
                let w = |s: &str, rows: usize, cols: usize| -> Result<Weight> {
                    let name = format!("blk.{il}.loop_{s}.weight");
                    let w = tensor(&name)?;
                    if w.rows != rows || w.cols != cols {
                        bail!(Format, "{name}: shape {}x{}, expected {rows}x{cols}", w.rows, w.cols);
                    }
                    Ok(w)
                };
                let ctrl = |c: &str| -> Result<Ctrl> {
                    Ok(Ctrl {
                        down: w(&format!("{c}_ctrl_down"), rank, 2 * n_embd)?,
                        gain: w(&format!("{c}_ctrl_gain"), n_embd, rank)?,
                        forget: w(&format!("{c}_ctrl_forget"), n_embd, rank)?,
                    })
                };
                ll.push(LoopLayer {
                    msg_query: flat(&format!("blk.{il}.loop_msg_query.weight"), 4 * n_embd)?,
                    ctrl: [ctrl("q")?, ctrl("k")?, ctrl("v")?, ctrl("ffn")?],
                });
            }
            Some(LoopCfg { start, end, passes, layers: ll })
        } else {
            None
        };

        Ok(InklingModel {
            n_vocab,
            eps,
            block,
            n_conv,
            n_rel,
            n_swa,
            qk_clip: reqf("attention.qk_clip")?,
            rel_clip: reqf("attention.relative_clip")?,
            log_floor: req("attention.log_scale_floor")? as f32,
            log_alpha: reqf("attention.log_scale_alpha")?,
            situ_beta: reqf("activation.situ_beta")?,
            situ_lb: g.get_f32(&key("activation.situ_linear_beta")).unwrap_or(0.0),
            route_scale: g.get_f32(&key("expert_weights_scale")).unwrap_or(1.0),
            n_expert,
            n_used: used[0],
            n_ff,
            softcap: g.get_f32(&key("final_logit_softcapping")).filter(|&c| c > 0.0),
            tok_norm: flat("token_embd_norm.weight", n_embd)?,
            output_res_query: flat("output_res_query.weight", n_embd)?,
            layers,
            looped,
        })
    }

    /// Layer visits in order: (physical layer, position in the stack for the block
    /// boundaries, cache slot, loop pass).
    fn schedule(&self) -> Vec<(usize, usize, usize, usize)> {
        let n = self.layers.len();
        match &self.looped {
            None => (0..n).map(|il| (il, il, il, 0)).collect(),
            Some(l) => {
                let mut v: Vec<_> = (0..l.end).map(|il| (il, il, il, 0)).collect();
                for pass in 1..l.passes {
                    for ip in l.start..l.end {
                        v.push((ip, ip, n + (pass - 1) * (l.end - l.start) + (ip - l.start), pass));
                    }
                }
                v.extend((l.end..n).map(|il| (il, il, il, 0)));
                v
            }
        }
    }

    /// The projections large enough to be worth repacking (see `Model::repack_low_bit`).
    pub(super) fn repackable(&mut self) -> Vec<&mut Weight> {
        self.layers
            .iter_mut()
            .flat_map(|l| [&mut l.wq, &mut l.wk, &mut l.wv, &mut l.wo, &mut l.wgate, &mut l.gate_up, &mut l.down])
            .map(|s| &mut s.w)
            .collect()
    }

    fn n_slots(&self) -> usize {
        self.layers.len() + self.looped.as_ref().map_or(0, |l| (l.passes - 1) * (l.end - l.start))
    }
}

/// KV cache and convolution histories of one layer visit.
struct Slot {
    k: Vec<f32>,
    v: Vec<f32>,
    n_slots: usize,
    /// last `n_conv - 1` inputs of the K, V, attention-output and FFN-output convolutions
    conv: [Vec<f32>; 4],
}

pub struct InkState {
    slots: Vec<Slot>,
    acts: QuantActs,
    /// position the next forward must start at
    next_pos: usize,
    /// final normalized hidden states of the rows whose logits the last forward produced
    pub hidden: Vec<f32>,
}

impl InkState {
    pub fn new(m: &InklingModel, n_ctx: usize, max_batch: usize) -> Self {
        let mut slots = Vec::new();
        for s in 0..m.n_slots() {
            let il = if s < m.layers.len() {
                s
            } else {
                let l = m.looped.as_ref().unwrap();
                l.start + (s - m.layers.len()) % (l.end - l.start)
            };
            let l = &m.layers[il];
            let n_slots = if l.swa { (m.n_swa + max_batch).min(n_ctx) } else { n_ctx };
            let kvd = l.n_head_kv * l.head_dim;
            let e = m.tok_norm.len();
            let h = m.n_conv - 1;
            slots.push(Slot {
                k: vec![0.0; n_slots * kvd],
                v: vec![0.0; n_slots * kvd],
                n_slots,
                conv: [vec![0.0; h * kvd], vec![0.0; h * kvd], vec![0.0; h * e], vec![0.0; h * e]],
            });
        }
        InkState { slots, acts: QuantActs::new(), next_pos: 0, hidden: Vec::new() }
    }
}

fn rms_w(x: &mut [f32], w: &[f32], eps: f32) {
    let ms = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let s = 1.0 / (ms + eps).sqrt();
    x.iter_mut().zip(w).for_each(|(v, g)| *v = *v * s * g);
}

fn rms(x: &mut [f32], eps: f32) {
    let ms = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let s = 1.0 / (ms + eps).sqrt();
    x.iter_mut().for_each(|v| *v *= s);
}

/// Scale `x` down to an L2 norm of at most `t` (after an optional per-channel scale).
fn l2_clip(x: &mut [f32], scale: Option<&[f32]>, t: f32) {
    if let Some(s) = scale {
        x.iter_mut().zip(s).for_each(|(v, s)| *v *= s);
    }
    let norm = x.iter().map(|v| v * v).sum::<f32>().sqrt();
    let f = (t / (norm + 1e-6)).min(1.0);
    x.iter_mut().for_each(|v| *v *= f);
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// `out = x·Wᵀ` (n rows), with the weight's output scale.
fn mm(pool: &ThreadPool, acts: &mut QuantActs, x: &[f32], n: usize, w: &Scaled, out: &mut [f32]) {
    mm_raw(pool, acts, x, n, &w.w, &mut out[..n * w.w.rows]);
    if let Some(s) = &w.scale {
        let rows = w.w.rows;
        for t in 0..n {
            let o = &mut out[t * rows..(t + 1) * rows];
            if s.len() == 1 {
                o.iter_mut().for_each(|v| *v *= s[0]);
            } else {
                o.iter_mut().zip(s).for_each(|(v, s)| *v *= s);
            }
        }
    }
}

fn mm_raw(pool: &ThreadPool, acts: &mut QuantActs, x: &[f32], n: usize, w: &Weight, out: &mut [f32]) {
    acts.prepare(pool, &x[..n * w.cols], n, w.cols, &formats_for(&[w]));
    matmul(pool, acts, w, &mut out[..n * w.rows]);
}

/// `out += s·B·(A·x)` for the projection `pick` selects, if the adapter has it.
fn add_lora(lora: Option<(&LoraAdapter, &LayerLora)>, pick: fn(&LayerLora) -> Option<&LoraPair>, x: &[f32], n: usize, out: &mut [f32]) {
    if let Some((la, ll)) = lora {
        la.apply(pick(ll), x, n, out);
    }
}

/// Causal short convolution over `n` rows of `c` channels with a residual, continuing from
/// the history `hist` (last `k - 1` inputs, updated). `taps` adds per-head input-dependent
/// weights `[n][heads][k]` (lag-major: tap 0 is the current token).
fn convolve(x: &[f32], n: usize, c: usize, w: &[f32], k: usize, hist: &mut [f32], taps: Option<(&[f32], usize)>) -> Vec<f32> {
    let h = k - 1;
    let mut ext = Vec::with_capacity((h + n) * c);
    ext.extend_from_slice(hist);
    ext.extend_from_slice(&x[..n * c]);
    let mut out = vec![0.0; n * c];
    let div = ((if taps.is_some() { 2 } else { 1 } * k + 1) as f32).sqrt();
    for t in 0..n {
        for ch in 0..c {
            let wc = &w[ch * k..(ch + 1) * k];
            let mut s = 0.0f32;
            for (j, &wj) in wc.iter().enumerate() {
                s += wj * ext[(t + j) * c + ch];
            }
            if let Some((tp, nh)) = taps {
                let head = ch / (c / nh);
                let tr = &tp[(t * nh + head) * k..(t * nh + head + 1) * k];
                for (lag, &tv) in tr.iter().enumerate() {
                    s += tv * ext[(t + h - lag) * c + ch];
                }
            }
            out[t * c + ch] = (x[t * c + ch] + s) / div;
        }
    }
    hist.copy_from_slice(&ext[n * c..(n + h) * c]);
    out
}

/// Attention over depth for `n` tokens: each of the `nq` queries mixes the normalized
/// `blocks` (already normalized) and the normalized `cur`. Returns `[n][nq][e]`.
fn mix(blocks: &[Vec<f32>], cur: &[f32], query: &[f32], n: usize, e: usize) -> Vec<f32> {
    let nq = query.len() / e;
    let mut out = vec![0.0; n * nq * e];
    let scale = 1.0 / (e as f32).sqrt();
    let mut cn = vec![0.0; e];
    let mut p = vec![0.0; blocks.len() + 1];
    for t in 0..n {
        cn.copy_from_slice(&cur[t * e..(t + 1) * e]);
        rms(&mut cn, 1e-6);
        let state = |i: usize| -> &[f32] {
            if i < blocks.len() {
                &blocks[i][t * e..(t + 1) * e]
            } else {
                &cn
            }
        };
        for q in 0..nq {
            let qv = &query[q * e..(q + 1) * e];
            let mut mx = f32::NEG_INFINITY;
            for (i, pi) in p.iter_mut().enumerate() {
                *pi = state(i).iter().zip(qv).map(|(a, b)| a * b).sum::<f32>() * scale;
                mx = mx.max(*pi);
            }
            let mut sum = 0.0;
            p.iter_mut().for_each(|v| {
                *v = (*v - mx).exp();
                sum += *v;
            });
            let o = &mut out[(t * nq + q) * e..(t * nq + q + 1) * e];
            for (i, &pi) in p.iter().enumerate() {
                let w = pi / sum;
                o.iter_mut().zip(state(i)).for_each(|(a, b)| *a += w * b);
            }
        }
    }
    out
}

fn normed(x: &[f32], n: usize, e: usize) -> Vec<f32> {
    let mut v = x[..n * e].to_vec();
    v.chunks_exact_mut(e).for_each(|r| rms(r, 1e-6));
    v
}

fn take_query(mixed: &[f32], n: usize, nq: usize, q: usize, e: usize) -> Vec<f32> {
    (0..n).flat_map(|t| mixed[(t * nq + q) * e..(t * nq + q + 1) * e].iter().copied()).collect()
}

/// Loop controller: `(1 - tanh(forget·g))·x + tanh(gain·g)·m`, `g = down·[norm x; norm m]`.
fn control(pool: &ThreadPool, acts: &mut QuantActs, x: &[f32], msg: &[f32], c: &Ctrl, n: usize, e: usize) -> Vec<f32> {
    let mut cat = vec![0.0; n * 2 * e];
    for t in 0..n {
        let r = &mut cat[t * 2 * e..(t + 1) * 2 * e];
        r[..e].copy_from_slice(&x[t * e..(t + 1) * e]);
        r[e..].copy_from_slice(&msg[t * e..(t + 1) * e]);
        rms(&mut r[..e], 1e-6);
        rms(&mut r[e..], 1e-6);
    }
    let rank = c.down.rows;
    let mut g = vec![0.0; n * rank];
    mm_raw(pool, acts, &cat, n, &c.down, &mut g);
    let mut gain = vec![0.0; n * e];
    let mut forget = vec![0.0; n * e];
    mm_raw(pool, acts, &g, n, &c.gain, &mut gain);
    mm_raw(pool, acts, &g, n, &c.forget, &mut forget);
    (0..n * e).map(|i| (1.0 - forget[i].tanh()) * x[i] + gain[i].tanh() * msg[i]).collect()
}

impl InklingModel {
    /// One layer visit over `n` tokens at positions `pos..pos+n`.
    #[allow(clippy::too_many_arguments)]
    fn layer(
        &self,
        pool: &ThreadPool,
        st: &mut InkState,
        il: usize,
        ip: usize,
        slot: usize,
        cur: Vec<f32>,
        blocks: &mut Vec<Vec<f32>>,
        messages: Option<(&[f32], &LoopLayer)>,
        lora: Option<&LoraAdapter>,
        pos: usize,
        n: usize,
        e: usize,
    ) -> Vec<f32> {
        let l = &self.layers[il];
        let lora = lora.and_then(|la| la.layers.get(il).map(|ll| (la, ll)));
        let (nh, nkv, hd) = (l.n_head, l.n_head_kv, l.head_dim);
        let (qd, kvd) = (nh * hd, nkv * hd);
        let k = self.n_conv;
        let acts = &mut st.acts;

        // attention inputs: one mix on sliding layers, one each for Q, K and V otherwise
        let mut inputs: [Vec<f32>; 3] = match &l.attn_res_query {
            None => [cur.clone(), cur.clone(), cur.clone()],
            Some(q) => {
                let nq = q.len() / e;
                let m = mix(blocks, &cur, q, n, e);
                let a = take_query(&m, n, nq, 0, e);
                if nq == 1 {
                    [a.clone(), a.clone(), a]
                } else {
                    [a, take_query(&m, n, nq, 1, e), take_query(&m, n, nq, 2, e)]
                }
            }
        };
        if let Some((msgs, ll)) = messages {
            for (j, inp) in inputs.iter_mut().enumerate() {
                let msg = take_query(msgs, n, 4, j, e);
                *inp = control(pool, acts, inp, &msg, &ll.ctrl[j], n, e);
            }
        }
        for (j, inp) in inputs.iter_mut().enumerate() {
            let w = match (&l.attn_norm, &l.qkv_norm) {
                (Some(w), _) => w,
                (None, Some(ws)) => &ws[j],
                _ => unreachable!(),
            };
            inp.chunks_exact_mut(e).for_each(|r| rms_w(r, w, self.eps));
        }

        let mut q = vec![0.0; n * qd];
        mm(pool, acts, &inputs[0], n, &l.wq, &mut q);
        add_lora(lora, |l| l.attn_q.as_ref(), &inputs[0], n, &mut q);
        let mut kr = vec![0.0; n * kvd];
        mm(pool, acts, &inputs[1], n, &l.wk, &mut kr);
        add_lora(lora, |l| l.attn_k.as_ref(), &inputs[1], n, &mut kr);
        let mut vr = vec![0.0; n * kvd];
        mm(pool, acts, &inputs[2], n, &l.wv, &mut vr);
        add_lora(lora, |l| l.attn_v.as_ref(), &inputs[2], n, &mut vr);
        let mut r = vec![0.0; n * nh * self.n_rel];
        mm(pool, acts, &inputs[0], n, &l.rel, &mut r);
        let mut sinks = vec![0.0; n * nh];
        mm(pool, acts, &inputs[0], n, &l.sink, &mut sinks);
        let mut gate = vec![0.0; n * qd];
        mm(pool, acts, &inputs[0], n, &l.wgate, &mut gate);
        // the adapter's `attn_gate` slot
        add_lora(lora, |l| l.in_proj_z.as_ref(), &inputs[0], n, &mut gate);
        let taps = |inp: &[f32], w: &Option<Scaled>, acts: &mut QuantActs| -> Option<Vec<f32>> {
            w.as_ref().map(|w| {
                let mut o = vec![0.0; n * w.w.rows];
                mm(pool, acts, inp, n, w, &mut o);
                o
            })
        };
        let k_taps = taps(&inputs[1], &l.k_conv_proj, acts);
        let v_taps = taps(&inputs[2], &l.v_conv_proj, acts);
        let s = &mut st.slots[slot];
        let mut kc = {
            let [hk, ..] = &mut s.conv;
            convolve(&kr, n, kvd, &l.k_conv, k, hk, k_taps.as_deref().map(|t| (t, nkv)))
        };
        let mut vc = convolve(&vr, n, kvd, &l.v_conv, k, &mut s.conv[1], v_taps.as_deref().map(|t| (t, nkv)));

        for t in 0..n {
            let p = pos + t;
            let tau = 1.0 + self.log_alpha * ((p as f32 + 1.0) / self.log_floor).max(1.0).ln();
            for h in 0..nh {
                let qh = &mut q[t * qd + h * hd..t * qd + (h + 1) * hd];
                l2_clip(qh, Some(&l.q_clip[h * hd..(h + 1) * hd]), self.qk_clip);
                let nr = self.n_rel;
                let rh = &mut r[(t * nh + h) * nr..(t * nh + h + 1) * nr];
                l2_clip(rh, Some(&l.rel_clip[h * nr..(h + 1) * nr]), self.rel_clip);
                if !l.swa {
                    qh.iter_mut().for_each(|v| *v *= tau);
                    rh.iter_mut().for_each(|v| *v *= tau);
                }
            }
            for h in 0..nkv {
                l2_clip(&mut kc[t * kvd + h * hd..t * kvd + (h + 1) * hd], None, self.qk_clip);
                rms(&mut vc[t * kvd + h * hd..t * kvd + (h + 1) * hd], self.eps);
            }
            let row = (p % s.n_slots) * kvd;
            s.k[row..row + kvd].copy_from_slice(&kc[t * kvd..(t + 1) * kvd]);
            s.v[row..row + kvd].copy_from_slice(&vc[t * kvd..(t + 1) * kvd]);
        }

        // attention with the relative bias and a sink logit per query and head
        let mut att = vec![0.0; n * qd];
        let scale = 1.0 / (hd as f32).sqrt();
        let group = nh / nkv;
        let mut sc = Vec::new();
        for t in 0..n {
            let p = pos + t;
            let lo = if l.swa { (p + 1).saturating_sub(self.n_swa) } else { 0 };
            for h in 0..nh {
                let kh = h / group;
                let qh = &q[t * qd + h * hd..t * qd + (h + 1) * hd];
                let nr = self.n_rel;
                let rh = &r[(t * nh + h) * nr..(t * nh + h + 1) * nr];
                sc.clear();
                let mut mx = sinks[t * nh + h];
                for j in lo..=p {
                    let row = (j % s.n_slots) * kvd + kh * hd;
                    let mut v = qh.iter().zip(&s.k[row..row + hd]).map(|(a, b)| a * b).sum::<f32>() * scale;
                    let d = p - j;
                    if d < l.extent {
                        v += rh.iter().zip(&l.rel_bias[d * nr..(d + 1) * nr]).map(|(a, b)| a * b).sum::<f32>();
                    }
                    mx = mx.max(v);
                    sc.push(v);
                }
                let mut sum = (sinks[t * nh + h] - mx).exp();
                sc.iter_mut().for_each(|v| {
                    *v = (*v - mx).exp();
                    sum += *v;
                });
                let o = &mut att[t * qd + h * hd..t * qd + (h + 1) * hd];
                for (i, j) in (lo..=p).enumerate() {
                    let w = sc[i] / sum;
                    let row = (j % s.n_slots) * kvd + kh * hd;
                    o.iter_mut().zip(&s.v[row..row + hd]).for_each(|(a, b)| *a += w * b);
                }
            }
        }
        att.iter_mut().zip(&gate).for_each(|(a, g)| *a *= sigmoid(*g));
        let mut o = vec![0.0; n * e];
        mm(pool, acts, &att, n, &l.wo, &mut o);
        add_lora(lora, |l| l.attn_output.as_ref(), &att, n, &mut o);
        let attn_out = convolve(&o, n, e, &l.attn_post_conv, k, &mut s.conv[2], None);

        // the first layer of a block starts a new residual stream
        let ffn_inp = if ip % self.block == 0 {
            blocks.push(normed(&cur, n, e));
            attn_out
        } else {
            cur.iter().zip(&attn_out).map(|(a, b)| a + b).collect()
        };

        let mut x = mix(blocks, &ffn_inp, &l.ffn_res_query, n, e);
        if let Some((msgs, ll)) = messages {
            let msg = take_query(msgs, n, 4, 3, e);
            x = control(pool, acts, &x, &msg, &ll.ctrl[3], n, e);
        }
        x.chunks_exact_mut(e).for_each(|r| rms_w(r, &l.ffn_norm, self.eps));
        let y = self.moe(pool, &mut st.acts, l, lora, &x, n, e);
        let y = convolve(&y, n, e, &l.ffn_post_conv, k, &mut st.slots[slot].conv[3], None);
        ffn_inp.iter().zip(&y).map(|(a, b)| a + b).collect()
    }

    #[allow(clippy::too_many_arguments)]
    fn moe(
        &self,
        pool: &ThreadPool,
        acts: &mut QuantActs,
        l: &InkLayer,
        lora: Option<(&LoraAdapter, &LayerLora)>,
        x: &[f32],
        n: usize,
        e: usize,
    ) -> Vec<f32> {
        let ne = self.n_expert;
        let ff = self.n_ff;
        let mut logits = vec![0.0; n * ne];
        mm_raw(pool, acts, x, n, &l.router, &mut logits);
        // per expert: (token, weight)
        let mut by_exp: Vec<Vec<(usize, f32)>> = vec![Vec::new(); ne];
        let mut idx: Vec<usize> = (0..ne).collect();
        for t in 0..n {
            let s: Vec<f32> = logits[t * ne..(t + 1) * ne].iter().map(|&v| sigmoid(v)).collect();
            let sel: Vec<f32> = match &l.probs_b {
                Some(b) => s.iter().zip(b).map(|(a, b)| a + b).collect(),
                None => s.clone(),
            };
            idx.sort_unstable_by(|&a, &b| sel[b].partial_cmp(&sel[a]).unwrap_or(std::cmp::Ordering::Equal).then(a.cmp(&b)));
            let top = &idx[..self.n_used];
            let sum: f32 = top.iter().map(|&i| s[i]).sum();
            for &i in top {
                by_exp[i].push((t, s[i] / (sum + 1e-20) * self.route_scale));
            }
        }
        let mut out = vec![0.0; n * e];
        for (ex, toks) in by_exp.iter().enumerate() {
            if toks.is_empty() {
                continue;
            }
            let m = toks.len();
            let xs: Vec<f32> = toks.iter().flat_map(|&(t, _)| x[t * e..(t + 1) * e].iter().copied()).collect();
            let gu_w = l.gate_up.w.slice_rows(ex * 2 * ff, 2 * ff);
            let mut gu = vec![0.0; m * 2 * ff];
            mm_raw(pool, acts, &xs, m, &gu_w, &mut gu);
            let gs = l.gate_up.scale.as_ref().map_or(1.0, |s| if s.len() == 1 { s[0] } else { s[ex] });
            gu.iter_mut().for_each(|v| *v *= gs);
            // an adapter has separate gate and up parts, as for other MoE models
            let ex_lora: Option<(&LoraAdapter, &ExpertLora)> = lora.and_then(|(la, ll)| ll.experts.get(ex).map(|el| (la, el)));
            if let Some((la, el)) = ex_lora {
                for (off, pair) in [(0, &el.gate), (ff, &el.up)] {
                    if pair.is_some() {
                        let mut d = vec![0.0; m * ff];
                        la.apply(pair.as_ref(), &xs, m, &mut d);
                        for (row, dr) in gu.chunks_exact_mut(2 * ff).zip(d.chunks_exact(ff)) {
                            row[off..off + ff].iter_mut().zip(dr).for_each(|(a, b)| *a += b);
                        }
                    }
                }
            }
            let mut h = vec![0.0; m * ff];
            for i in 0..m {
                for j in 0..ff {
                    let g = gu[i * 2 * ff + j];
                    let u = gu[i * 2 * ff + ff + j];
                    let a = self.situ_beta * (g / self.situ_beta).tanh() * sigmoid(g);
                    let u = if self.situ_lb > 0.0 { self.situ_lb * (u / self.situ_lb).tanh() } else { u };
                    h[i * ff + j] = a * u;
                }
            }
            let d_w = l.down.w.slice_rows(ex * e, e);
            let mut y = vec![0.0; m * e];
            mm_raw(pool, acts, &h, m, &d_w, &mut y);
            let ds = l.down.scale.as_ref().map_or(1.0, |s| if s.len() == 1 { s[0] } else { s[ex] });
            y.iter_mut().for_each(|v| *v *= ds);
            if let Some((la, el)) = ex_lora {
                la.apply(el.down.as_ref(), &h, m, &mut y);
            }
            for (i, &(t, w)) in toks.iter().enumerate() {
                let o = &mut out[t * e..(t + 1) * e];
                o.iter_mut().zip(&y[i * e..(i + 1) * e]).for_each(|(a, b)| *a += w * b);
            }
        }
        out
    }

    /// Forward `tokens` at positions `pos..`; writes the last row's logits, or every row's.
    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &self,
        model: &Model,
        pool: &ThreadPool,
        st: &mut InkState,
        lora: Option<&LoraAdapter>,
        tokens: &[u32],
        pos: usize,
        all: bool,
        logits: &mut [f32],
    ) -> Result<()> {
        if pos != st.next_pos {
            if pos == 0 {
                // a new sequence: clear the convolution histories (the KV cache is overwritten)
                st.slots.iter_mut().for_each(|s| s.conv.iter_mut().for_each(|c| c.fill(0.0)));
            } else {
                bail!(Unsupported, "inkling2 keeps convolution states: positions must continue from {} (got {pos})", st.next_pos);
            }
        } else if pos == 0 {
            st.slots.iter_mut().for_each(|s| s.conv.iter_mut().for_each(|c| c.fill(0.0)));
        }
        let n = tokens.len();
        let e = self.tok_norm.len();
        let mut cur = vec![0.0; n * e];
        for (t, &tok) in tokens.iter().enumerate() {
            let row = &mut cur[t * e..(t + 1) * e];
            model.token_embd.dequant_row(tok as usize, row);
            rms_w(row, &self.tok_norm, self.eps);
        }
        let mut blocks: Vec<Vec<f32>> = Vec::new();
        let sched = self.schedule();
        let mut prelude: Option<(Vec<f32>, Vec<Vec<f32>>)> = None;
        let mut bank: Option<(Vec<Vec<f32>>, Vec<f32>)> = None;
        let mut last_pass = 0;
        for &(il, ip, slot, pass) in &sched {
            let lp = self.looped.as_ref();
            if let Some(l) = lp {
                if pass == 0 && il == l.start && prelude.is_none() {
                    prelude = Some((cur.clone(), blocks.clone()));
                }
                if pass > last_pass {
                    // a new pass: the bank is the previous pass's blocks after its first, and its output
                    let (pc, pb) = prelude.as_ref().unwrap();
                    let prev_blocks = blocks[pb.len() + 1..].to_vec();
                    bank = Some((prev_blocks, std::mem::replace(&mut cur, pc.clone())));
                    blocks = pb.clone();
                    last_pass = pass;
                }
            }
            let msgs = if pass > 0 {
                let l = lp.unwrap();
                let (bb, bo) = bank.as_ref().unwrap();
                Some((mix(bb, bo, &l.layers[il - l.start].msg_query, n, e), &l.layers[il - l.start]))
            } else {
                None
            };
            cur = self.layer(pool, st, il, ip, slot, cur, &mut blocks, msgs.as_ref().map(|(m, ll)| (m.as_slice(), *ll)), lora, pos, n, e);
        }
        let mut x = mix(&blocks, &cur, &self.output_res_query, n, e);
        x.chunks_exact_mut(e).for_each(|r| rms_w(r, &model.output_norm, self.eps));
        let nv = self.n_vocab;
        let out_w = if model.output.rows > nv { model.output.slice_rows(0, nv) } else { model.output.clone() };
        let (rows, src) = if all { (n, &x[..]) } else { (1, &x[(n - 1) * e..]) };
        mm_raw(pool, &mut st.acts, src, rows, &out_w, &mut logits[..rows * nv]);
        if let Some(c) = self.softcap {
            logits[..rows * nv].iter_mut().for_each(|v| *v = (*v / c).tanh() * c);
        }
        st.hidden = src[..rows * e].to_vec();
        st.next_pos = pos + n;
        Ok(())
    }
}
