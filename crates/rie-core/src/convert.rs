//! Model conversion tools.
//!
//! * [`quantize_model`] — re-quantize a GGUF (typically F32/F16/BF16, 32 or 16 bits per
//!   weight) to Q4_0 or Q8_0 (4.5 / 8.5 bits per weight). A 4-bit model needs ~7× less
//!   RAM and memory bandwidth than F32, which is what bounds token speed on phones.
//! * [`moefy`] — convert a dense model into a mixture of experts ("MoEfication",
//!   Zhang et al. 2022): each feed-forward block's neurons are partitioned into `E`
//!   experts by clustering neurons that fire together on calibration text, and a router
//!   is fitted (ridge regression, no back-propagation) to predict which experts matter
//!   for a token. At run time only the top-`k` experts are evaluated, so feed-forward
//!   compute and weight reads drop to `k/E`. With `k = E` the converted model is exactly
//!   the original. Quality at `k < E` depends on how sparse the model's activations are;
//!   measure it (e.g. `rie perplexity`) before deploying, and prefer a short fine-tune
//!   of the converted model when the loss is too high.

use crate::engine::load_model_from;
use crate::error::{bail, Result};
use crate::gguf::{writer::GgufWriter, GgufFile, Value};
use crate::lora::{LoraAdapter, LoraBundle, LoraPair};
use crate::model::cpu::CpuBackend;
use crate::model::{Activation, Backend, Ffn, Model};
use crate::ops::{gelu_tanh, silu};
use crate::quant::{dequantize_row, quantize, GgmlType};
use crate::tensor::Weight;
use crate::threadpool::{PoolConfig, ThreadPool};
use std::path::PathBuf;
use std::sync::Arc;

/// Calibration activations of one expert's domain: per-layer FFN inputs
/// (`[layer][token * n_embd]`), the number of tokens, and the expert index.
type DomainActs = (Vec<Vec<f32>>, usize, usize);

fn file_type(t: GgmlType) -> u32 {
    match t {
        GgmlType::F32 => 0,
        GgmlType::F16 => 1,
        GgmlType::Q4_0 => 2,
        GgmlType::Q8_0 => 7,
        _ => 0,
    }
}

fn encode(t: GgmlType, x: &[f32]) -> Vec<u8> {
    match t {
        GgmlType::Q4_0 => quantize::q4_0(x),
        GgmlType::Q8_0 => quantize::q8_0(x),
        GgmlType::F16 => quantize::f16(x),
        _ => quantize::f32(x),
    }
}

/// All values of a tensor as f32.
fn tensor_f32(g: &GgufFile, name: &str) -> Result<(Vec<u64>, Vec<f32>)> {
    let Some(t) = g.tensor(name) else { bail!(Missing, "tensor {name}") };
    let (n, rows) = (t.row_len(), t.n_rows());
    let data = g.tensor_data(t);
    let rb = t.ty.row_bytes(n);
    let mut out = vec![0.0; n * rows];
    for r in 0..rows {
        dequantize_row(t.ty, &data[r * rb..(r + 1) * rb], &mut out[r * n..(r + 1) * n]);
    }
    Ok((t.dims.clone(), out))
}

fn copy_metadata(src: &GgufFile, w: &mut GgufWriter, skip: &[&str]) {
    let mut keys: Vec<&String> = src.metadata.keys().collect();
    keys.sort();
    for k in keys {
        if k == "general.alignment" || skip.contains(&k.as_str()) {
            continue;
        }
        w.kv(k, src.metadata[k].clone());
    }
}

/// Re-quantize every weight matrix to `target` (Q4_0, Q8_0 or F16). Norms, biases and
/// other vectors stay as they are; the output head (or the tied embedding) gets Q8_0
/// when the target is Q4_0, as it is the most sensitive matrix.
pub fn quantize_model(src: &GgufFile, target: GgmlType) -> Result<Vec<u8>> {
    if !matches!(target, GgmlType::Q4_0 | GgmlType::Q8_0 | GgmlType::F16) {
        bail!(Unsupported, "quantize target must be Q4_0, Q8_0 or F16");
    }
    let mut w = GgufWriter::new();
    copy_metadata(src, &mut w, &["general.file_type"]);
    w.kv("general.file_type", Value::U32(file_type(target)));
    let tied = src.tensor("output.weight").is_none();
    for t in &src.tensors {
        // Inkling 2 keeps its small tables in F32 (as its converter does); FP4 stays as it is
        let f32_table = ["_conv.weight", "_clip.weight", "_res_query.weight", "attn_rel_bias.weight", "loop_msg_query.weight"]
            .iter()
            .any(|s| t.name.ends_with(s))
            || t.name.contains("_ctrl_");
        let matrix = t.dims.len() >= 2
            && t.name.ends_with(".weight")
            && !t.name.contains("norm")
            && !t.name.contains("ffn_gate_inp")
            && !f32_table
            && !matches!(t.ty, GgmlType::MXFP4 | GgmlType::NVFP4);
        let mut ty = target;
        if target == GgmlType::Q4_0 && (t.name == "output.weight" || (tied && t.name == "token_embd.weight")) {
            ty = GgmlType::Q8_0;
        }
        if !matrix || t.row_len() % ty.block_size() != 0 || t.ty == ty {
            w.tensor(&t.name, &t.dims, t.ty, src.tensor_data(t).to_vec());
            continue;
        }
        let (dims, x) = tensor_f32(src, &t.name)?;
        w.tensor(&t.name, &dims, ty, encode(ty, &x));
    }
    Ok(w.to_bytes())
}

#[derive(Debug, Clone)]
pub struct MoefyOptions {
    /// experts per layer
    pub n_expert: usize,
    /// experts evaluated per token
    pub n_used: usize,
    /// calibration tokens (text from the target domain); `None` = data-free heuristics
    pub calib: Option<Vec<u32>>,
    pub threads: usize,
    pub kmeans_iters: usize,
    /// Most important neurons kept in an always-on shared expert (needs calibration); the rest are split into experts.
    pub shared: usize,
    /// Most calibration tokens used for clustering and the router.
    pub calib_cap: usize,
}

impl Default for MoefyOptions {
    fn default() -> Self {
        MoefyOptions { n_expert: 8, n_used: 2, calib: None, threads: 4, kmeans_iters: 8, shared: 0, calib_cap: 1024 }
    }
}

/// What happened to one layer.
#[derive(Debug, Clone)]
pub struct LayerReport {
    pub layer: usize,
    pub expert_size: usize,
    /// on the calibration tokens: share of feed-forward activation mass inside the
    /// experts the router picks (1.0 = routing loses nothing)
    pub routed_mass: Option<f32>,
}

fn normalize(v: &mut [f32]) {
    let n = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if n > 0.0 {
        v.iter_mut().for_each(|x| *x /= n);
    }
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    crate::kernels::dot_f32(a, b)
}

/// Balanced clustering of `n` unit feature vectors (`dim` each) into `k` groups of `n/k`.
fn balanced_kmeans(feat: &[f32], n: usize, dim: usize, k: usize, iters: usize) -> Vec<usize> {
    let size = n / k;
    let mut cent: Vec<f32> = (0..k).flat_map(|c| feat[(c * size) * dim..(c * size + 1) * dim].to_vec()).collect();
    // spread the initial centroids: farthest-point picks
    for c in 1..k {
        let mut best = (f32::INFINITY, 0);
        for i in 0..n {
            let f = &feat[i * dim..(i + 1) * dim];
            let m = (0..c).map(|j| dot(f, &cent[j * dim..(j + 1) * dim])).fold(f32::NEG_INFINITY, f32::max);
            if m < best.0 {
                best = (m, i);
            }
        }
        cent[c * dim..(c + 1) * dim].copy_from_slice(&feat[best.1 * dim..(best.1 + 1) * dim]);
    }
    let mut assign = vec![0usize; n];
    for _ in 0..iters.max(1) {
        let mut pairs: Vec<(f32, u32, u32)> = Vec::with_capacity(n * k);
        for i in 0..n {
            let f = &feat[i * dim..(i + 1) * dim];
            for c in 0..k {
                pairs.push((dot(f, &cent[c * dim..(c + 1) * dim]), i as u32, c as u32));
            }
        }
        pairs.sort_unstable_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
        let mut done = vec![false; n];
        let mut fill = vec![0usize; k];
        for (_, i, c) in pairs {
            let (i, c) = (i as usize, c as usize);
            if !done[i] && fill[c] < size {
                done[i] = true;
                fill[c] += 1;
                assign[i] = c;
            }
        }
        cent.iter_mut().for_each(|v| *v = 0.0);
        for i in 0..n {
            let c = assign[i];
            for d in 0..dim {
                cent[c * dim + d] += feat[i * dim + d];
            }
        }
        for c in 0..k {
            normalize(&mut cent[c * dim..(c + 1) * dim]);
        }
    }
    assign
}

/// Solve `(K + λI) α = S` for symmetric positive-definite `K` (n×n), `S` n×m (Cholesky).
fn solve_spd(mut kmat: Vec<f64>, n: usize, s: &[f64], m: usize) -> Vec<f64> {
    for j in 0..n {
        let mut d = kmat[j * n + j];
        for p in 0..j {
            d -= kmat[j * n + p] * kmat[j * n + p];
        }
        let d = d.max(1e-12).sqrt();
        kmat[j * n + j] = d;
        for i in j + 1..n {
            let mut v = kmat[i * n + j];
            for p in 0..j {
                v -= kmat[i * n + p] * kmat[j * n + p];
            }
            kmat[i * n + j] = v / d;
        }
    }
    let mut x = s.to_vec();
    for c in 0..m {
        for i in 0..n {
            let mut v = x[i * m + c];
            for p in 0..i {
                v -= kmat[i * n + p] * x[p * m + c];
            }
            x[i * m + c] = v / kmat[i * n + i];
        }
        for i in (0..n).rev() {
            let mut v = x[i * m + c];
            for p in i + 1..n {
                v -= kmat[p * n + i] * x[p * m + c];
            }
            x[i * m + c] = v / kmat[i * n + i];
        }
    }
    x
}

/// Convert a dense model into a mixture of experts. Returns the new GGUF image and a
/// per-layer report.
pub fn moefy(gguf: Arc<GgufFile>, opts: &MoefyOptions) -> Result<(Vec<u8>, Vec<LayerReport>)> {
    let (model, _) = load_model_from(gguf.clone())?;
    if model.inkling.is_some() {
        bail!(Unsupported, "Inkling 2 models already use mixture-of-experts layers");
    }
    let c = &model.cfg;
    let (ne, k) = (opts.n_expert, opts.n_used);
    if ne < 2 || k == 0 || k > ne {
        bail!(Unsupported, "need 2 ≤ experts and 1 ≤ used ≤ experts");
    }
    if model.layers.iter().any(|l| !matches!(l.ffn, Ffn::Dense(_))) {
        bail!(Unsupported, "model already uses mixture-of-experts layers");
    }
    let ff = c.n_ff;
    let sh = opts.shared;
    if sh >= ff || (ff - sh) % ne != 0 {
        bail!(Unsupported, "feed-forward size {ff} minus {sh} shared neurons is not divisible by {ne} experts");
    }
    if sh > 0 && opts.calib.is_none() {
        bail!(Unsupported, "shared neurons are chosen from calibration activations: pass calibration text");
    }
    let m = (ff - sh) / ne;
    let e = c.n_embd;
    if !matches!(c.act, Activation::Silu | Activation::GeluTanh) {
        bail!(Unsupported, "moefy needs a SiLU or GELU feed-forward block");
    }
    let act = |x: f32| match c.act {
        Activation::GeluTanh => gelu_tanh(x),
        _ => silu(x),
    };

    // calibration: feed-forward inputs of every layer
    let calib: Option<(Vec<Vec<f32>>, usize)> = match &opts.calib {
        Some(toks) if toks.len() >= 8 => {
            let toks = &toks[..toks.len().min(c.ctx_train).min(opts.calib_cap)];
            let pool = Arc::new(ThreadPool::new(PoolConfig {
                n_threads: opts.threads.max(1),
                cores: vec![],
                spin: std::time::Duration::from_micros(50),
            }));
            let mut be = CpuBackend::new(model.clone(), pool, toks.len(), 64);
            be.capture_ffn_inputs();
            let mut logits = vec![0.0; c.n_vocab];
            for (i, ch) in toks.chunks(64).enumerate() {
                be.forward(ch, i * 64, false, &mut logits)?;
            }
            Some((be.take_ffn_inputs(), toks.len()))
        }
        _ => None,
    };

    let mut w = GgufWriter::new();
    let arch = gguf.get_str("general.architecture").unwrap_or("llama").to_string();
    let key = |s: &str| format!("{arch}.{s}");
    let (k_count, k_used, k_ff) = (key("expert_count"), key("expert_used_count"), key("expert_feed_forward_length"));
    copy_metadata(&gguf, &mut w, &[&k_count, &k_used, &k_ff, "rie.expert_gating"]);
    w.kv(&k_count, Value::U32(ne as u32));
    w.kv(&k_used, Value::U32(k as u32));
    w.kv(&k_ff, Value::U32(m as u32));
    w.kv("rie.expert_gating", Value::String("unit".into()));

    let ffn_tensor = |n: &str| {
        n.starts_with("blk.") && (n.ends_with(".ffn_gate.weight") || n.ends_with(".ffn_up.weight") || n.ends_with(".ffn_down.weight"))
    };
    for t in &gguf.tensors {
        if !ffn_tensor(&t.name) {
            w.tensor(&t.name, &t.dims, t.ty, gguf.tensor_data(t).to_vec());
        }
    }

    let mut reports = Vec::new();
    for (il, lw) in model.layers.iter().enumerate() {
        let Ffn::Dense(d) = &lw.ffn else { unreachable!() };
        let (g, u, dn) = (d.gate.to_f32(), d.up.to_f32(), d.down.to_f32());
        let x = calib.as_ref().map(|(xs, n)| (&xs[il], *n));
        // neuron activations on the calibration tokens: h[t][i] = act(g_i·x_t)·(u_i·x_t)
        let h: Option<Vec<f32>> = x.map(|(xs, n)| {
            let mut h = vec![0.0f32; n * ff];
            std::thread::scope(|sc| {
                let per = n.div_ceil(opts.threads.max(1));
                for (ci, hc) in h.chunks_mut(per * ff).enumerate() {
                    let (g, u) = (&g, &u);
                    sc.spawn(move || {
                        for (tt, row) in hc.chunks_mut(ff).enumerate() {
                            let xt = &xs[(ci * per + tt) * e..(ci * per + tt + 1) * e];
                            for i in 0..ff {
                                row[i] = act(dot(&g[i * e..(i + 1) * e], xt)) * dot(&u[i * e..(i + 1) * e], xt);
                            }
                        }
                    });
                }
            });
            h
        });
        // column norms of down: how much each neuron can move the output
        let dnorm: Vec<f32> = (0..ff).map(|i| (0..e).map(|r| dn[r * ff + i] * dn[r * ff + i]).sum::<f32>().sqrt()).collect();
        // always-on shared neurons: the ones that move the output most on the calibration text
        let shared_idx: Vec<usize> = if sh > 0 {
            let n = x.map(|(_, n)| n).unwrap_or(1);
            let imp: Vec<f32> = match &h {
                Some(h) => (0..ff).map(|i| ((0..n).map(|t| (h[t * ff + i] * dnorm[i]).powi(2)).sum::<f32>() / n as f32).sqrt()).collect(),
                None => dnorm.clone(),
            };
            let mut order: Vec<usize> = (0..ff).collect();
            order.sort_by(|a, b| imp[*b].partial_cmp(&imp[*a]).unwrap_or(std::cmp::Ordering::Equal));
            let mut v = order[..sh].to_vec();
            v.sort_unstable();
            v
        } else {
            Vec::new()
        };
        let rest: Vec<usize> = {
            let mut is_shared = vec![false; ff];
            shared_idx.iter().for_each(|&i| is_shared[i] = true);
            (0..ff).filter(|&i| !is_shared[i]).collect()
        };
        let nr = rest.len();
        // neuron features for clustering (routed neurons only)
        let (feat, dim) = match (&h, x) {
            (Some(h), Some((_, n))) => {
                let mut f = vec![0.0f32; nr * n];
                for (li, &i) in rest.iter().enumerate() {
                    for t in 0..n {
                        f[li * n + t] = h[t * ff + i].abs() * dnorm[i];
                    }
                    normalize(&mut f[li * n..(li + 1) * n]);
                }
                (f, n)
            }
            _ => {
                let mut f = Vec::with_capacity(nr * e);
                for &i in &rest {
                    f.extend_from_slice(&g[i * e..(i + 1) * e]);
                }
                for li in 0..nr {
                    normalize(&mut f[li * e..(li + 1) * e]);
                }
                (f, e)
            }
        };
        let assign = balanced_kmeans(&feat, nr, dim, ne, opts.kmeans_iters);
        let members: Vec<Vec<usize>> = (0..ne).map(|cl| (0..nr).filter(|&li| assign[li] == cl).map(|li| rest[li]).collect()).collect();

        // router
        let mut router = vec![0.0f32; ne * e];
        let mut routed_mass = None;
        match (&h, x) {
            (Some(h), Some((xs, n))) => {
                // target: activation mass of each expert per token; ridge regression in
                // dual form (n×n system) so it is cheap even for large n_embd
                let mut s = vec![0.0f64; n * ne];
                for t in 0..n {
                    for (cl, mem) in members.iter().enumerate() {
                        s[t * ne + cl] = mem.iter().map(|&i| (h[t * ff + i].abs() * dnorm[i]) as f64).sum();
                    }
                }
                let mut kmat = vec![0.0f64; n * n];
                for a in 0..n {
                    for b in 0..=a {
                        let v = dot(&xs[a * e..(a + 1) * e], &xs[b * e..(b + 1) * e]) as f64;
                        kmat[a * n + b] = v;
                        kmat[b * n + a] = v;
                    }
                }
                let tr: f64 = (0..n).map(|i| kmat[i * n + i]).sum::<f64>() / n as f64;
                for i in 0..n {
                    kmat[i * n + i] += 1e-2 * tr.max(1e-9);
                }
                let alpha = solve_spd(kmat, n, &s, ne);
                for cl in 0..ne {
                    for t in 0..n {
                        let a = alpha[t * ne + cl] as f32;
                        if a != 0.0 {
                            router[cl * e..(cl + 1) * e].iter_mut().zip(&xs[t * e..(t + 1) * e]).for_each(|(r, xv)| *r += a * xv);
                        }
                    }
                }
                // how much activation mass the fitted router keeps on the calibration set
                let (mut kept, mut total) = (0.0f64, 0.0f64);
                for t in 0..n {
                    let xt = &xs[t * e..(t + 1) * e];
                    let mut sc: Vec<(f32, usize)> = (0..ne).map(|cl| (dot(&router[cl * e..(cl + 1) * e], xt), cl)).collect();
                    sc.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
                    kept += sc[..k].iter().map(|&(_, cl)| s[t * ne + cl]).sum::<f64>();
                    total += s[t * ne..(t + 1) * ne].iter().sum::<f64>();
                }
                routed_mass = Some(if total > 0.0 { (kept / total) as f32 } else { 1.0 });
            }
            _ => {
                // data-free: an expert fires when x aligns with its gate rows
                for (cl, mem) in members.iter().enumerate() {
                    let r = &mut router[cl * e..(cl + 1) * e];
                    for &i in mem {
                        r.iter_mut().zip(&g[i * e..(i + 1) * e]).for_each(|(a, b)| *a += b * dnorm[i]);
                    }
                    normalize(r);
                }
            }
        }

        // expert tensors (rows regrouped by expert; down's columns likewise)
        let wty = match d.gate.ty {
            t @ (GgmlType::Q4_0 | GgmlType::Q8_0) if m % 32 == 0 => t,
            GgmlType::F32 => GgmlType::F32,
            _ if m % 32 == 0 => GgmlType::Q8_0,
            _ => GgmlType::F16,
        };
        let (mut ge, mut ue, mut de) = (Vec::with_capacity(ff * e), Vec::with_capacity(ff * e), Vec::with_capacity(ff * e));
        for mem in &members {
            for &i in mem {
                ge.extend_from_slice(&g[i * e..(i + 1) * e]);
                ue.extend_from_slice(&u[i * e..(i + 1) * e]);
            }
            for r in 0..e {
                de.extend(mem.iter().map(|&i| dn[r * ff + i]));
            }
        }
        let p = |s: &str| format!("blk.{il}.{s}");
        w.tensor(&p("ffn_gate_inp.weight"), &[e as u64, ne as u64], GgmlType::F32, quantize::f32(&router));
        let gty = if e % 32 == 0 { wty } else { GgmlType::F16 };
        w.tensor(&p("ffn_gate_exps.weight"), &[e as u64, m as u64, ne as u64], gty, encode(gty, &ge));
        w.tensor(&p("ffn_up_exps.weight"), &[e as u64, m as u64, ne as u64], gty, encode(gty, &ue));
        w.tensor(&p("ffn_down_exps.weight"), &[m as u64, e as u64, ne as u64], wty, encode(wty, &de));
        if sh > 0 {
            let (mut sg, mut su, mut sd) = (Vec::with_capacity(sh * e), Vec::with_capacity(sh * e), Vec::with_capacity(sh * e));
            for &i in &shared_idx {
                sg.extend_from_slice(&g[i * e..(i + 1) * e]);
                su.extend_from_slice(&u[i * e..(i + 1) * e]);
            }
            for r in 0..e {
                sd.extend(shared_idx.iter().map(|&i| dn[r * ff + i]));
            }
            w.tensor(&p("ffn_gate_shexp.weight"), &[e as u64, sh as u64], gty, encode(gty, &sg));
            w.tensor(&p("ffn_up_shexp.weight"), &[e as u64, sh as u64], gty, encode(gty, &su));
            w.tensor(&p("ffn_down_shexp.weight"), &[sh as u64, e as u64], wty, encode(wty, &sd));
        }
        reports.push(LayerReport { layer: il, expert_size: m, routed_mass });
    }
    Ok((w.to_bytes(), reports))
}

/// One LoRA adapter expert (and optional domain calibration tokens) for [`moefy_lora`].
#[derive(Clone)]
pub struct MoefyLoraSpec {
    pub name: String,
    pub adapter: Arc<LoraAdapter>,
    pub calib: Option<Vec<u32>>,
}

#[derive(Clone, Default)]
pub struct MoefyLoraOptions {
    pub specs: Vec<MoefyLoraSpec>,
    /// Target experts per layer when converting a single LoRA (`None` -> `specs.len()` for multi-LoRA, `8` for single-LoRA).
    pub n_expert: Option<usize>,
    pub n_used: usize,
    pub calib: Option<Vec<u32>>,
    pub threads: usize,
    pub kmeans_iters: usize,
}

/// Load one or more LoRA specs from file paths (`adapter.gguf`) or `router.json` LoRA-MoE bundle directories.
pub fn load_lora_specs(paths: &[PathBuf], n_layer: usize) -> Result<Vec<MoefyLoraSpec>> {
    let mut specs = Vec::new();
    for p in paths {
        if p.is_dir() && p.join("router.json").exists() {
            let bundle = LoraBundle::load(p, n_layer)?;
            for (name, adapter) in bundle.adapters {
                specs.push(MoefyLoraSpec { name, adapter, calib: None });
            }
        } else {
            let name = p.file_stem().and_then(|s| s.to_str()).unwrap_or("expert").to_string();
            specs.push(MoefyLoraSpec { name, adapter: Arc::new(LoraAdapter::load(p, n_layer)?), calib: None });
        }
    }
    Ok(specs)
}

fn weight_plus_lora(base: &Weight, pair: Option<&LoraPair>, scale: f32) -> Result<Vec<f32>> {
    let mut out = base.to_f32();
    if let Some(p) = pair {
        if p.b.rows != base.rows || p.a.cols != base.cols {
            bail!(Format, "LoRA delta {}x{} does not match base matrix {}x{}", p.b.rows, p.a.cols, base.rows, base.cols);
        }
        let d = p.matmul_delta(scale);
        out.iter_mut().zip(&d).for_each(|(w, dv)| *w += dv);
    }
    Ok(out)
}

fn average_lora_delta<'a, F>(specs: &'a [MoefyLoraSpec], il: usize, pick: F) -> Option<Vec<f32>>
where
    F: Fn(&'a crate::lora::LayerLora) -> Option<&'a LoraPair>,
{
    let mut acc: Option<Vec<f32>> = None;
    let mut count = 0usize;
    for sp in specs {
        if let Some(ll) = sp.adapter.layers.get(il) {
            if let Some(pair) = pick(ll) {
                let d = pair.matmul_delta(sp.adapter.scale);
                match &mut acc {
                    Some(v) if v.len() == d.len() => v.iter_mut().zip(&d).for_each(|(a, b)| *a += b),
                    None => acc = Some(d),
                    _ => continue,
                }
                count += 1;
            }
        }
    }
    if count > 1 {
        if let Some(v) = &mut acc {
            let inv = 1.0 / count as f32;
            v.iter_mut().for_each(|x| *x *= inv);
        }
    }
    acc
}

fn encode_like(ty: GgmlType, cols: usize, x: &[f32]) -> (GgmlType, Vec<u8>) {
    let out_ty = match ty {
        t @ (GgmlType::Q4_0 | GgmlType::Q8_0) if cols % 32 == 0 => t,
        GgmlType::F32 => GgmlType::F32,
        _ if cols % 32 == 0 => GgmlType::Q8_0,
        _ => GgmlType::F16,
    };
    (out_ty, encode(out_ty, x))
}

fn capture_ffn_xs(model: &Arc<Model>, toks: &[u32], threads: usize) -> Result<Vec<Vec<f32>>> {
    let toks = &toks[..toks.len().min(model.cfg.ctx_train).min(1024)];
    let pool =
        Arc::new(ThreadPool::new(PoolConfig { n_threads: threads.max(1), cores: vec![], spin: std::time::Duration::from_micros(50) }));
    let mut be = CpuBackend::new(model.clone(), pool, toks.len().max(1), 64);
    be.capture_ffn_inputs();
    let mut logits = vec![0.0; model.cfg.n_vocab];
    for (i, ch) in toks.chunks(64).enumerate() {
        be.forward(ch, i * 64, false, &mut logits)?;
    }
    Ok(be.take_ffn_inputs())
}

/// Merge a single LoRA adapter into a dense GGUF image in memory.
fn merge_single_lora_dense(gguf: &GgufFile, lora: &LoraAdapter) -> Result<Vec<u8>> {
    let mut w = GgufWriter::new();
    copy_metadata(gguf, &mut w, &[]);
    for t in &gguf.tensors {
        let handled = if let Some(rest) = t.name.strip_prefix("blk.") {
            if let Some((il_s, suf)) = rest.split_once('.') {
                if let Ok(il) = il_s.parse::<usize>() {
                    if let Some(ll) = lora.layers.get(il) {
                        let pair = match suf {
                            "attn_q.weight" => ll.attn_q.as_ref(),
                            "attn_k.weight" => ll.attn_k.as_ref(),
                            "attn_v.weight" => ll.attn_v.as_ref(),
                            "attn_output.weight" => ll.attn_output.as_ref(),
                            "attn_qkv.weight" => ll.in_proj_qkv.as_ref(),
                            "attn_gate.weight" => ll.in_proj_z.as_ref(),
                            "ssm_out.weight" => ll.ssm_out.as_ref(),
                            "ffn_gate.weight" => ll.ffn_gate.as_ref(),
                            "ffn_up.weight" => ll.ffn_up.as_ref(),
                            "ffn_down.weight" => ll.ffn_down.as_ref(),
                            _ => None,
                        };
                        if let Some(p) = pair {
                            let (_, mut vals) = tensor_f32(gguf, &t.name)?;
                            let d = p.matmul_delta(lora.scale);
                            if vals.len() != d.len() {
                                bail!(Format, "{}: base len {} != LoRA delta {}", t.name, vals.len(), d.len());
                            }
                            vals.iter_mut().zip(&d).for_each(|(a, b)| *a += b);
                            let (ty, enc) = encode_like(t.ty, t.row_len(), &vals);
                            w.tensor(&t.name, &t.dims, ty, enc);
                            true
                        } else {
                            false
                        }
                    } else {
                        false
                    }
                } else {
                    false
                }
            } else {
                false
            }
        } else {
            false
        };
        if !handled {
            w.tensor(&t.name, &t.dims, t.ty, gguf.tensor_data(t).to_vec());
        }
    }
    Ok(w.to_bytes())
}

/// Natively convert or merge LoRA adapter(s) / LoRA-MoE bundles into an MoE GGUF:
/// - Single LoRA on a dense model: merges LoRA weights into base before running structural `moefy`.
/// - Multiple LoRA experts (`specs.len() >= 2`) on a dense model: builds a native `E`-expert MoE
///   GGUF (`ffn_{gate,up,down}_exps.weight` + per-layer `ffn_gate_inp.weight`), fusing attention LoRAs.
/// - Existing MoE model + LoRA(s): fuses per-expert (`ffn_*_exps.{e}`) / shared / attention LoRAs cleanly.
pub fn moefy_lora(gguf: Arc<GgufFile>, opts: &MoefyLoraOptions) -> Result<(Vec<u8>, Vec<LayerReport>)> {
    if opts.specs.is_empty() {
        return moefy(
            gguf,
            &MoefyOptions {
                n_expert: opts.n_expert.unwrap_or(8),
                n_used: opts.n_used.max(1),
                calib: opts.calib.clone(),
                threads: opts.threads,
                kmeans_iters: opts.kmeans_iters,
                shared: 0,
                calib_cap: 1024,
            },
        );
    }
    let (model, _) = load_model_from(gguf.clone())?;
    if model.inkling.is_some() {
        bail!(Unsupported, "moefy-lora on Inkling 2 models");
    }
    let c = &model.cfg;
    let is_dense = model.layers.iter().all(|l| matches!(l.ffn, Ffn::Dense(_)));

    // Single LoRA on a dense model -> merge cleanly first, then run structural moefy.
    if is_dense && opts.specs.len() == 1 {
        let merged = merge_single_lora_dense(&gguf, &opts.specs[0].adapter)?;
        let merged_gguf = Arc::new(GgufFile::from_bytes(merged)?);
        let n_expert = opts.n_expert.unwrap_or(8);
        return moefy(
            merged_gguf,
            &MoefyOptions {
                n_expert,
                n_used: opts.n_used.clamp(1, n_expert),
                calib: opts.calib.clone().or_else(|| opts.specs[0].calib.clone()),
                threads: opts.threads,
                kmeans_iters: opts.kmeans_iters,
                shared: 0,
                calib_cap: 1024,
            },
        );
    }

    // Existing MoE model + LoRA(s) -> fuse expert/shared/attention LoRAs directly into MoE GGUF.
    if !is_dense {
        let lora = &opts.specs[0].adapter;
        let mut w = GgufWriter::new();
        copy_metadata(&gguf, &mut w, &[]);
        let handled_names = |n: &str| {
            n.starts_with("blk.")
                && (n.ends_with(".ffn_gate_exps.weight")
                    || n.ends_with(".ffn_up_exps.weight")
                    || n.ends_with(".ffn_down_exps.weight")
                    || n.ends_with(".ffn_gate_shexp.weight")
                    || n.ends_with(".ffn_up_shexp.weight")
                    || n.ends_with(".ffn_down_shexp.weight")
                    || n.ends_with(".attn_q.weight")
                    || n.ends_with(".attn_k.weight")
                    || n.ends_with(".attn_v.weight")
                    || n.ends_with(".attn_output.weight")
                    || n.ends_with(".attn_qkv.weight")
                    || n.ends_with(".attn_gate.weight")
                    || n.ends_with(".ssm_out.weight"))
        };
        for t in &gguf.tensors {
            if !handled_names(&t.name) {
                w.tensor(&t.name, &t.dims, t.ty, gguf.tensor_data(t).to_vec());
            }
        }
        let mut reports = Vec::with_capacity(model.layers.len());
        for (il, lw) in model.layers.iter().enumerate() {
            let p = |s: &str| format!("blk.{il}.{s}");
            let ll = lora.layers.get(il);
            if lw.delta.is_some() {
                if let Some(dl) = &lw.delta {
                    for (name, mat, lp) in [
                        ("attn_qkv.weight", &dl.in_proj_qkv, ll.and_then(|x| x.in_proj_qkv.as_ref())),
                        ("attn_gate.weight", &dl.in_proj_z, ll.and_then(|x| x.in_proj_z.as_ref())),
                        ("ssm_out.weight", &dl.out_proj, ll.and_then(|x| x.ssm_out.as_ref())),
                    ] {
                        let vals = weight_plus_lora(mat, lp, lora.scale)?;
                        let (ty, enc) = encode_like(mat.ty, mat.cols, &vals);
                        w.tensor(&p(name), &[mat.cols as u64, mat.rows as u64], ty, enc);
                    }
                }
            } else {
                for (name, mat, lp) in [
                    ("attn_q.weight", &lw.wq, ll.and_then(|x| x.attn_q.as_ref())),
                    ("attn_k.weight", &lw.wk, ll.and_then(|x| x.attn_k.as_ref())),
                    ("attn_v.weight", &lw.wv, ll.and_then(|x| x.attn_v.as_ref())),
                    ("attn_output.weight", &lw.wo, ll.and_then(|x| x.attn_output.as_ref())),
                ] {
                    let vals = weight_plus_lora(mat, lp, lora.scale)?;
                    let (ty, enc) = encode_like(mat.ty, mat.cols, &vals);
                    w.tensor(&p(name), &[mat.cols as u64, mat.rows as u64], ty, enc);
                }
            }
            if let Ffn::Moe(m) = &lw.ffn {
                let ne = m.experts.len();
                let fx = m.experts[0].gate.rows;
                let e = c.n_embd;
                let mut ge = Vec::with_capacity(ne * fx * e);
                let mut ue = Vec::with_capacity(ne * fx * e);
                let mut de = Vec::with_capacity(ne * e * fx);
                for (ex, exp) in m.experts.iter().enumerate() {
                    let el = ll.and_then(|x| x.experts.get(ex));
                    ge.extend(weight_plus_lora(
                        &exp.gate,
                        el.and_then(|x| x.gate.as_ref()).or_else(|| ll.and_then(|x| x.ffn_gate.as_ref())),
                        lora.scale,
                    )?);
                    ue.extend(weight_plus_lora(
                        &exp.up,
                        el.and_then(|x| x.up.as_ref()).or_else(|| ll.and_then(|x| x.ffn_up.as_ref())),
                        lora.scale,
                    )?);
                    de.extend(weight_plus_lora(
                        &exp.down,
                        el.and_then(|x| x.down.as_ref()).or_else(|| ll.and_then(|x| x.ffn_down.as_ref())),
                        lora.scale,
                    )?);
                }
                let (gty, genc) = encode_like(m.experts[0].gate.ty, e, &ge);
                let (dty, denc) = encode_like(m.experts[0].down.ty, fx, &de);
                w.tensor(&p("ffn_gate_exps.weight"), &[e as u64, fx as u64, ne as u64], gty, genc);
                w.tensor(&p("ffn_up_exps.weight"), &[e as u64, fx as u64, ne as u64], gty, encode(gty, &ue));
                w.tensor(&p("ffn_down_exps.weight"), &[fx as u64, e as u64, ne as u64], dty, denc);
                if let Some(sh) = &m.shared {
                    let sg = weight_plus_lora(&sh.gate, ll.and_then(|x| x.ffn_gate_shexp.as_ref()), lora.scale)?;
                    let su = weight_plus_lora(&sh.up, ll.and_then(|x| x.ffn_up_shexp.as_ref()), lora.scale)?;
                    let sd = weight_plus_lora(&sh.down, ll.and_then(|x| x.ffn_down_shexp.as_ref()), lora.scale)?;
                    let (sty, senc) = encode_like(sh.gate.ty, e, &sg);
                    let (sdty, sdenc) = encode_like(sh.down.ty, fx, &sd);
                    w.tensor(&p("ffn_gate_shexp.weight"), &[e as u64, fx as u64], sty, senc);
                    w.tensor(&p("ffn_up_shexp.weight"), &[e as u64, fx as u64], sty, encode(sty, &su));
                    w.tensor(&p("ffn_down_shexp.weight"), &[fx as u64, e as u64], sdty, sdenc);
                }
                reports.push(LayerReport { layer: il, expert_size: fx, routed_mass: None });
            }
        }
        return Ok((w.to_bytes(), reports));
    }

    // Multi-LoRA (`specs.len() >= 2`) on a dense model -> build native E-expert MoE GGUF!
    let ne = opts.specs.len();
    let k = opts.n_used.clamp(1, ne);
    let e = c.n_embd;
    let ff = c.n_ff;

    // Collect domain-labeled calibration FFN inputs if per-expert calibration tokens are provided.
    let mut domain_xs: Option<Vec<DomainActs>> = None;
    let total_dom_toks: usize = opts.specs.iter().filter_map(|s| s.calib.as_ref().map(|t| t.len())).sum();
    if total_dom_toks >= ne * 2 {
        let mut per_exp = Vec::new();
        for (ei, sp) in opts.specs.iter().enumerate() {
            if let Some(toks) = &sp.calib {
                if !toks.is_empty() {
                    let xs = capture_ffn_xs(&model, toks, opts.threads)?;
                    let n = xs[0].len() / e;
                    per_exp.push((xs, n, ei));
                }
            }
        }
        if per_exp.len() >= 2 {
            domain_xs = Some(per_exp);
        }
    }

    let mut w = GgufWriter::new();
    let arch = gguf.get_str("general.architecture").unwrap_or("llama").to_string();
    let key = |s: &str| format!("{arch}.{s}");
    let (k_count, k_used, k_ff) = (key("expert_count"), key("expert_used_count"), key("expert_feed_forward_length"));
    copy_metadata(&gguf, &mut w, &[&k_count, &k_used, &k_ff, "rie.expert_gating"]);
    w.kv(&k_count, Value::U32(ne as u32));
    w.kv(&k_used, Value::U32(k as u32));
    w.kv(&k_ff, Value::U32(ff as u32));
    if k == 1 {
        w.kv("rie.expert_gating", Value::String("unit".into()));
    }

    let skip_tensor = |n: &str| {
        n.starts_with("blk.")
            && (n.ends_with(".ffn_gate.weight")
                || n.ends_with(".ffn_up.weight")
                || n.ends_with(".ffn_down.weight")
                || n.ends_with(".attn_q.weight")
                || n.ends_with(".attn_k.weight")
                || n.ends_with(".attn_v.weight")
                || n.ends_with(".attn_output.weight")
                || n.ends_with(".attn_qkv.weight")
                || n.ends_with(".attn_gate.weight")
                || n.ends_with(".ssm_out.weight"))
    };
    for t in &gguf.tensors {
        if !skip_tensor(&t.name) {
            w.tensor(&t.name, &t.dims, t.ty, gguf.tensor_data(t).to_vec());
        }
    }

    let mut reports = Vec::with_capacity(model.layers.len());
    for (il, lw) in model.layers.iter().enumerate() {
        let p = |s: &str| format!("blk.{il}.{s}");
        // Fuse shared/averaged attention LoRA deltas.
        if lw.delta.is_some() {
            if let Some(dl) = &lw.delta {
                let pairs = [
                    ("attn_qkv.weight", &dl.in_proj_qkv, average_lora_delta(&opts.specs, il, |ll| ll.in_proj_qkv.as_ref())),
                    ("attn_gate.weight", &dl.in_proj_z, average_lora_delta(&opts.specs, il, |ll| ll.in_proj_z.as_ref())),
                    ("ssm_out.weight", &dl.out_proj, average_lora_delta(&opts.specs, il, |ll| ll.ssm_out.as_ref())),
                ];
                for (name, mat, avg) in pairs {
                    let mut vals = mat.to_f32();
                    if let Some(d) = avg {
                        vals.iter_mut().zip(&d).for_each(|(a, b)| *a += b);
                    }
                    let (ty, enc) = encode_like(mat.ty, mat.cols, &vals);
                    w.tensor(&p(name), &[mat.cols as u64, mat.rows as u64], ty, enc);
                }
            }
        } else {
            let pairs = [
                ("attn_q.weight", &lw.wq, average_lora_delta(&opts.specs, il, |ll| ll.attn_q.as_ref())),
                ("attn_k.weight", &lw.wk, average_lora_delta(&opts.specs, il, |ll| ll.attn_k.as_ref())),
                ("attn_v.weight", &lw.wv, average_lora_delta(&opts.specs, il, |ll| ll.attn_v.as_ref())),
                ("attn_output.weight", &lw.wo, average_lora_delta(&opts.specs, il, |ll| ll.attn_output.as_ref())),
            ];
            for (name, mat, avg) in pairs {
                let mut vals = mat.to_f32();
                if let Some(d) = avg {
                    vals.iter_mut().zip(&d).for_each(|(a, b)| *a += b);
                }
                let (ty, enc) = encode_like(mat.ty, mat.cols, &vals);
                w.tensor(&p(name), &[mat.cols as u64, mat.rows as u64], ty, enc);
            }
        }

        let Ffn::Dense(d) = &lw.ffn else { unreachable!() };
        let (base_g, base_u, base_dn) = (d.gate.to_f32(), d.up.to_f32(), d.down.to_f32());
        let mut ge = Vec::with_capacity(ne * ff * e);
        let mut ue = Vec::with_capacity(ne * ff * e);
        let mut de = Vec::with_capacity(ne * e * ff);
        let mut delta_dirs = vec![0.0f32; ne * e];
        for (ei, sp) in opts.specs.iter().enumerate() {
            let ll = sp.adapter.layers.get(il);
            let mut g_e = base_g.clone();
            let mut u_e = base_u.clone();
            let mut dn_e = base_dn.clone();
            if let Some(pair) = ll.and_then(|x| x.ffn_gate.as_ref()) {
                let dl = pair.matmul_delta(sp.adapter.scale);
                g_e.iter_mut().zip(&dl).for_each(|(a, b)| *a += b);
                for row in dl.chunks_exact(e) {
                    let row_norm: f32 = row.iter().map(|v| v * v).sum::<f32>().sqrt();
                    delta_dirs[ei * e..(ei + 1) * e].iter_mut().zip(row).for_each(|(acc, &v)| *acc += v * row_norm);
                }
            }
            if let Some(pair) = ll.and_then(|x| x.ffn_up.as_ref()) {
                let dl = pair.matmul_delta(sp.adapter.scale);
                u_e.iter_mut().zip(&dl).for_each(|(a, b)| *a += b);
                for row in dl.chunks_exact(e) {
                    let row_norm: f32 = row.iter().map(|v| v * v).sum::<f32>().sqrt();
                    delta_dirs[ei * e..(ei + 1) * e].iter_mut().zip(row).for_each(|(acc, &v)| *acc += v * row_norm);
                }
            }
            if let Some(pair) = ll.and_then(|x| x.ffn_down.as_ref()) {
                let dl = pair.matmul_delta(sp.adapter.scale);
                dn_e.iter_mut().zip(&dl).for_each(|(a, b)| *a += b);
            }
            ge.extend_from_slice(&g_e);
            ue.extend_from_slice(&u_e);
            de.extend_from_slice(&dn_e);
        }

        // Fit per-layer router weights: ridge regression over domain calibration tokens if available, else weight-delta alignment.
        let mut router = vec![0.0f32; ne * e];
        let mut routed_mass = None;
        if let Some(doms) = &domain_xs {
            let mut xs_all = Vec::new();
            let mut targets = Vec::new();
            for (xs_layers, n, ei) in doms {
                xs_all.extend_from_slice(&xs_layers[il][..n * e]);
                targets.extend(std::iter::repeat_n(*ei, *n));
            }
            let n = targets.len();
            let mut s = vec![0.0f64; n * ne];
            for (t, &ei) in targets.iter().enumerate() {
                s[t * ne + ei] = 1.0;
            }
            let mut kmat = vec![0.0f64; n * n];
            for a in 0..n {
                for b in 0..=a {
                    let v = dot(&xs_all[a * e..(a + 1) * e], &xs_all[b * e..(b + 1) * e]) as f64;
                    kmat[a * n + b] = v;
                    kmat[b * n + a] = v;
                }
            }
            let tr: f64 = (0..n).map(|i| kmat[i * n + i]).sum::<f64>() / n as f64;
            for i in 0..n {
                kmat[i * n + i] += 1e-2 * tr.max(1e-9);
            }
            let alpha = solve_spd(kmat, n, &s, ne);
            for ei in 0..ne {
                for t in 0..n {
                    let a = alpha[t * ne + ei] as f32;
                    if a != 0.0 {
                        router[ei * e..(ei + 1) * e].iter_mut().zip(&xs_all[t * e..(t + 1) * e]).for_each(|(r, xv)| *r += a * xv);
                    }
                }
            }
            let mut hits = 0usize;
            for (t, &target) in targets.iter().enumerate() {
                let xt = &xs_all[t * e..(t + 1) * e];
                let mut sc: Vec<(f32, usize)> = (0..ne).map(|ei| (dot(&router[ei * e..(ei + 1) * e], xt), ei)).collect();
                sc.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
                if sc[..k].iter().any(|&(_, ei)| ei == target) {
                    hits += 1;
                }
            }
            routed_mass = Some(hits as f32 / n as f32);
        } else {
            for ei in 0..ne {
                let r = &mut router[ei * e..(ei + 1) * e];
                r.copy_from_slice(&delta_dirs[ei * e..(ei + 1) * e]);
                if r.iter().all(|&v| v == 0.0) {
                    // Fallback expert with no FFN delta aligns gently to the mean base gate direction.
                    for row in base_g.chunks_exact(e) {
                        r.iter_mut().zip(row).for_each(|(a, b)| *a += b);
                    }
                }
                normalize(r);
            }
        }

        let (gty, genc) = encode_like(d.gate.ty, e, &ge);
        let (dty, denc) = encode_like(d.down.ty, ff, &de);
        w.tensor(&p("ffn_gate_inp.weight"), &[e as u64, ne as u64], GgmlType::F32, quantize::f32(&router));
        w.tensor(&p("ffn_gate_exps.weight"), &[e as u64, ff as u64, ne as u64], gty, genc);
        w.tensor(&p("ffn_up_exps.weight"), &[e as u64, ff as u64, ne as u64], gty, encode(gty, &ue));
        w.tensor(&p("ffn_down_exps.weight"), &[ff as u64, e as u64, ne as u64], dty, denc);
        reports.push(LayerReport { layer: il, expert_size: ff, routed_mass });
    }
    Ok((w.to_bytes(), reports))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::SyntheticSpec;

    fn logits(g: Arc<GgufFile>, toks: &[u32]) -> Vec<f32> {
        let (model, _) = load_model_from(g).unwrap();
        let pool = Arc::new(ThreadPool::new(PoolConfig { n_threads: 2, cores: vec![], spin: std::time::Duration::from_micros(20) }));
        let mut be = CpuBackend::new(model.clone(), pool, 64, 16);
        let mut l = vec![0.0; model.cfg.n_vocab];
        be.forward(toks, 0, false, &mut l).unwrap();
        l
    }

    fn rel(a: &[f32], b: &[f32]) -> f32 {
        let n = b.iter().map(|x| x * x).sum::<f32>().sqrt();
        a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum::<f32>().sqrt() / n
    }

    #[test]
    fn quantize_f32_to_4_bit() {
        let spec = SyntheticSpec::tiny("llama", GgmlType::F32);
        let src = GgufFile::from_bytes(spec.build()).unwrap();
        let q = quantize_model(&src, GgmlType::Q4_0).unwrap();
        assert!(q.len() * 4 < spec.build().len(), "{} vs {}", q.len(), spec.build().len());
        let dst = Arc::new(GgufFile::from_bytes(q).unwrap());
        assert_eq!(dst.tensor("blk.0.attn_q.weight").unwrap().ty, GgmlType::Q4_0);
        assert_eq!(dst.tensor("output.weight").map(|t| t.ty).unwrap_or(GgmlType::Q8_0), GgmlType::Q8_0);
        let toks = [1u32, 7, 3, 9, 2];
        let src = Arc::new(src);
        let e4 = rel(&logits(dst, &toks), &logits(src.clone(), &toks));
        let q8 = Arc::new(GgufFile::from_bytes(quantize_model(&src, GgmlType::Q8_0).unwrap()).unwrap());
        let e8 = rel(&logits(q8, &toks), &logits(src, &toks));
        eprintln!("logit error vs f32: Q4_0 {e4}, Q8_0 {e8}");
        // random weights are the worst case for 4-bit (no structure); real models lose far less
        assert!(e4 < 0.35 && e8 < 0.03 && e8 < e4 / 4.0, "{e4} {e8}");
    }

    #[test]
    fn moefy_is_exact_with_all_experts_and_routes_with_fewer() {
        let mut spec = SyntheticSpec::tiny("llama", GgmlType::F32);
        spec.ctx = 256;
        let src = Arc::new(GgufFile::from_bytes(spec.build()).unwrap());
        let toks = [1u32, 7, 3, 9, 2, 5];
        let base = logits(src.clone(), &toks);
        let calib: Vec<u32> = (0..96u32).map(|i| (i * 37 + 11) % spec.n_vocab as u32).collect();
        // all experts used: identical to the dense model
        let (img, rep) = moefy(
            src.clone(),
            &MoefyOptions { n_expert: 4, n_used: 4, calib: Some(calib.clone()), threads: 2, kmeans_iters: 4, ..Default::default() },
        )
        .unwrap();
        let g = Arc::new(GgufFile::from_bytes(img).unwrap());
        assert!(crate::model::is_moe(&load_model_from(g.clone()).unwrap().0));
        let e = rel(&logits(g, &toks), &base);
        assert!(e < 1e-4, "k = E must reproduce the dense model: {e}");
        assert!(rep.iter().all(|r| (r.routed_mass.unwrap() - 1.0).abs() < 1e-5));
        // half of the experts: runs, routes, and keeps most of the activation mass
        for calib in [Some(calib), None] {
            let has_calib = calib.is_some();
            let (img, rep) =
                moefy(src.clone(), &MoefyOptions { n_expert: 4, n_used: 2, calib, threads: 2, kmeans_iters: 4, ..Default::default() })
                    .unwrap();
            let e = rel(&logits(Arc::new(GgufFile::from_bytes(img).unwrap()), &toks), &base);
            eprintln!(
                "k=2/4 calibrated={has_calib}: rel logit error {e}, routed mass {:?}",
                rep.iter().map(|r| r.routed_mass).collect::<Vec<_>>()
            );
            assert!(e.is_finite() && e < 1.0);
            if has_calib {
                assert!(rep.iter().all(|r| r.routed_mass.unwrap() > 0.5));
            }
        }
    }

    #[test]
    fn moefy_shared_expert_is_exact_with_all_experts_and_needs_calibration() {
        let mut spec = SyntheticSpec::tiny("llama", GgmlType::F32);
        spec.ctx = 256;
        let src = Arc::new(GgufFile::from_bytes(spec.build()).unwrap());
        let toks = [1u32, 7, 3, 9, 2, 5];
        let base = logits(src.clone(), &toks);
        let calib: Vec<u32> = (0..96u32).map(|i| (i * 37 + 11) % spec.n_vocab as u32).collect();
        let sh = 4 * (spec.n_ff / 16);
        let opts = |n_used, calib| MoefyOptions { n_expert: 4, n_used, calib, threads: 2, kmeans_iters: 4, shared: sh, calib_cap: 64 };
        // shared expert plus every routed expert: the dense model, exactly
        let (img, rep) = moefy(src.clone(), &opts(4, Some(calib.clone()))).unwrap();
        assert!(rep.iter().all(|r| r.expert_size == (spec.n_ff - sh) / 4));
        let g = Arc::new(GgufFile::from_bytes(img).unwrap());
        assert!(g.tensors.iter().any(|t| t.name == "blk.0.ffn_down_shexp.weight"));
        let e = rel(&logits(g, &toks), &base);
        assert!(e < 1e-4, "shared + all experts must reproduce the dense model: {e}");
        // fewer experts still runs; the shared expert keeps it closer to the dense model
        let (img, _) = moefy(src.clone(), &opts(1, Some(calib))).unwrap();
        let e = rel(&logits(Arc::new(GgufFile::from_bytes(img).unwrap()), &toks), &base);
        assert!(e.is_finite() && e < 1.0, "{e}");
        // shared neurons are picked from calibration, and must leave a divisible remainder
        assert!(moefy(src.clone(), &opts(2, None)).is_err());
        assert!(moefy(src, &MoefyOptions { shared: sh + 1, ..opts(2, Some(vec![1; 16])) }).is_err());
    }

    #[test]
    fn moefy_lora_merges_single_and_combines_multi_lora_into_native_moe() {
        let mut spec = SyntheticSpec::tiny("llama", GgmlType::F32);
        spec.ctx = 128;
        let src = Arc::new(GgufFile::from_bytes(spec.build()).unwrap());
        let (e, ff, qd, r) = (spec.n_embd, spec.n_ff, spec.n_head * spec.head_dim, 2usize);
        let mk_lora = |val: f32| {
            let mut aw = GgufWriter::new();
            aw.kv("adapter.lora.alpha", Value::F32(2.0));
            let f = |n: usize, x: f32| (0..n).flat_map(|i| (x * ((i % 7) as f32 - 3.0) * 0.05).to_le_bytes()).collect::<Vec<u8>>();
            for il in 0..spec.n_layer {
                aw.tensor(&format!("blk.{il}.attn_q.weight.lora_a"), &[e as u64, r as u64], GgmlType::F32, f(r * e, val));
                aw.tensor(&format!("blk.{il}.attn_q.weight.lora_b"), &[r as u64, qd as u64], GgmlType::F32, f(qd * r, val));
                aw.tensor(&format!("blk.{il}.ffn_gate.weight.lora_a"), &[e as u64, r as u64], GgmlType::F32, f(r * e, val));
                aw.tensor(&format!("blk.{il}.ffn_gate.weight.lora_b"), &[r as u64, ff as u64], GgmlType::F32, f(ff * r, val));
                aw.tensor(&format!("blk.{il}.ffn_down.weight.lora_a"), &[ff as u64, r as u64], GgmlType::F32, f(r * ff, val));
                aw.tensor(&format!("blk.{il}.ffn_down.weight.lora_b"), &[r as u64, e as u64], GgmlType::F32, f(e * r, val));
            }
            let p = std::env::temp_dir().join(format!("rie-moefy-lora-{}-{val}.gguf", std::process::id()));
            std::fs::write(&p, aw.to_bytes()).unwrap();
            let ad = Arc::new(LoraAdapter::load(&p, spec.n_layer).unwrap());
            let _ = std::fs::remove_file(&p);
            ad
        };

        let a1 = mk_lora(1.0);
        let a2 = mk_lora(-1.5);
        // 1. Single LoRA + structural moefy with k=E reproduces dense+LoRA logits
        let toks = [1u32, 7, 3, 9, 2];
        let (dense_m, _) = load_model_from(src.clone()).unwrap();
        let pool = Arc::new(ThreadPool::new(PoolConfig { n_threads: 2, cores: vec![], spin: std::time::Duration::from_micros(20) }));
        let mut ref_be = CpuBackend::new(dense_m.clone(), pool, 64, 16);
        ref_be.set_lora(Some(a1.clone()));
        let mut dense_lora_logits = vec![0.0; spec.n_vocab];
        ref_be.forward(&toks, 0, false, &mut dense_lora_logits).unwrap();

        let (img1, _) = moefy_lora(
            src.clone(),
            &MoefyLoraOptions {
                specs: vec![MoefyLoraSpec { name: "a1".into(), adapter: a1.clone(), calib: None }],
                n_expert: Some(4),
                n_used: 4,
                calib: None,
                threads: 2,
                kmeans_iters: 4,
            },
        )
        .unwrap();
        let g1 = Arc::new(GgufFile::from_bytes(img1).unwrap());
        assert!(crate::model::is_moe(&load_model_from(g1.clone()).unwrap().0));
        assert!(rel(&logits(g1, &toks), &dense_lora_logits) < 1e-4);

        // 2. Multi-LoRA -> native 2-expert MoE GGUF with domain-calibrated routing
        let c1: Vec<u32> = vec![1, 2, 3, 4, 5, 6];
        let c2: Vec<u32> = vec![10, 11, 12, 13, 14, 15];
        let (img2, rep2) = moefy_lora(
            src,
            &MoefyLoraOptions {
                specs: vec![
                    MoefyLoraSpec { name: "e1".into(), adapter: a1, calib: Some(c1) },
                    MoefyLoraSpec { name: "e2".into(), adapter: a2, calib: Some(c2) },
                ],
                n_expert: None,
                n_used: 1,
                calib: None,
                threads: 2,
                kmeans_iters: 4,
            },
        )
        .unwrap();
        let g2 = Arc::new(GgufFile::from_bytes(img2).unwrap());
        let (m2, _) = load_model_from(g2.clone()).unwrap();
        assert_eq!(m2.cfg.n_expert, 2);
        assert_eq!(m2.cfg.n_expert_used, 1);
        assert_eq!(m2.cfg.n_ff_exp, ff);
        assert!(rep2.iter().all(|r| r.routed_mass.unwrap() >= 0.5));
        let out = logits(g2, &toks);
        assert!(out.iter().all(|v| v.is_finite()));
    }
}
