//! End-to-end forward-pass validation against an independent, naive f32 implementation.

mod common;
use common::*;
use rie_core::engine::{load_model_from, Engine, GenerateParams};
use rie_core::gguf::GgufFile;
use rie_core::model::cpu::CpuBackend;
use rie_core::model::Backend;
use rie_core::sampler::SamplerParams;
use rie_core::testing::SyntheticSpec;
use rie_core::threadpool::{PoolConfig, ThreadPool};
use std::sync::Arc;
use std::time::Duration;

/// Naive reference transformer: everything in f32, no KV cache tricks, recomputes the
/// whole sequence. Written independently of the engine (straight from the model math).
struct Reference {
    g: GgufFile,
    arch: String,
    /// Quantize matmul inputs to 8 bits exactly like the engine (isolates kernel bugs
    /// from the inherent activation-quantization error).
    emulate_act_quant: bool,
    wtype: GgmlType,
}

fn quantize_like_engine(ty: GgmlType, x: &[f32]) -> Vec<f32> {
    use rie_core::quant::*;
    match ty.act_format() {
        ActFormat::F32 => x.to_vec(),
        ActFormat::Q8_0 => {
            let mut b = vec![BlockQ8_0::default(); x.len() / QK];
            quantize_row_q8_0(x, &mut b);
            dequantize_q8_0(&b)
        }
        ActFormat::Q8K => {
            let mut b = vec![BlockQ8K::default(); x.len() / QK_K];
            quantize_row_q8_k(x, &mut b);
            dequantize_q8_k(&b)
        }
    }
}

impl Reference {
    fn t(&self, name: &str) -> Option<(Vec<f32>, GgmlType)> {
        let ti = self.g.tensor(name)?;
        let n = ti.n_elements() as usize;
        let mut out = vec![0.0; n];
        rie_core::quant::dequantize_row(ti.ty, self.g.tensor_data(ti), &mut out);
        Some((out, ti.ty))
    }
    fn u(&self, k: &str) -> usize {
        self.g.get_u64(&format!("{}.{k}", self.arch)).unwrap() as usize
    }

    fn logits(&self, tokens: &[u32]) -> Vec<Vec<f32>> {
        let a = self.arch.as_str();
        let e = self.u("embedding_length");
        let nl = self.u("block_count");
        let nh = self.u("attention.head_count");
        let nkv = self.u("attention.head_count_kv");
        let hd = self.u("attention.key_length");
        let ff = self.u("feed_forward_length");
        let rd = self.u("rope.dimension_count");
        let eps = 1e-6f32;
        let gemma = a.starts_with("gemma");
        let neox = a != "llama" && a != "granite";
        let _ = ff;
        let swa_win = self.g.get_u64(&format!("{a}.attention.sliding_window")).unwrap_or(0) as usize;
        let pattern = match a {
            "gemma2" => 2,
            "gemma3" => 6,
            _ => 0,
        };
        let granite = a == "granite";
        let gf = |k: &str, d: f32| self.g.get_f32(&format!("{a}.{k}")).unwrap_or(d);
        let embd_scale = if gemma {
            (e as f32).sqrt()
        } else if granite {
            gf("embedding_scale", 1.0)
        } else {
            1.0
        };
        let res_scale = if granite { gf("residual_scale", 1.0) } else { 1.0 };
        let attn_scale = if granite { gf("attention.scale", 1.0) } else { 1.0 / (hd as f32).sqrt() };
        let softcap_attn = if a == "gemma2" { Some(50.0f32) } else { None };
        let softcap_final = if a == "gemma2" { Some(30.0f32) } else { None };
        let logit_scale = if granite { gf("logit_scale", 1.0) } else { 1.0 };
        let base_global = gf("rope.freq_base", 10000.0);

        let rms = |x: &[f32], w: &[f32]| -> Vec<f32> {
            let ss: f32 = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
            let s = 1.0 / (ss + eps).sqrt();
            x.iter().zip(w).map(|(v, w)| v * s * w).collect()
        };
        let emulate = self.emulate_act_quant;
        let wtype = self.wtype;
        let matvec = |w: &[f32], cols: usize, x: &[f32]| -> Vec<f32> {
            let xq = if emulate { quantize_like_engine(wtype, x) } else { x.to_vec() };
            w.chunks(cols).map(|r| r.iter().zip(&xq).map(|(a, b)| (*a as f64) * (*b as f64)).sum::<f64>() as f32).collect()
        };
        let rope = |x: &mut [f32], pos: usize, base: f32| {
            for i in 0..rd / 2 {
                let theta = pos as f32 * base.powf(-2.0 * i as f32 / rd as f32);
                let (s, c) = theta.sin_cos();
                let (i0, i1) = if neox { (i, i + rd / 2) } else { (2 * i, 2 * i + 1) };
                let (x0, x1) = (x[i0], x[i1]);
                x[i0] = x0 * c - x1 * s;
                x[i1] = x0 * s + x1 * c;
            }
        };
        let (embd, embd_ty) = self.t("token_embd.weight").unwrap();
        let (onorm, _) = self.t("output_norm.weight").unwrap();
        let (out_w, out_ty) = self.t("output.weight").unwrap_or_else(|| (embd.clone(), embd_ty));
        let n = tokens.len();
        let mut xs: Vec<Vec<f32>> =
            tokens.iter().map(|&t| embd[t as usize * e..(t as usize + 1) * e].iter().map(|v| v * embd_scale).collect()).collect();
        let qd = nh * hd;
        let kvd = nkv * hd;
        for il in 0..nl {
            let p = |s: &str| format!("blk.{il}.{s}");
            let get = |s: &str| self.t(&p(s)).map(|t| t.0);
            let (wq, wk, wv) = match get("attn_qkv.weight") {
                Some(f) => (f[..qd * e].to_vec(), f[qd * e..(qd + kvd) * e].to_vec(), f[(qd + kvd) * e..].to_vec()),
                None => (get("attn_q.weight").unwrap(), get("attn_k.weight").unwrap(), get("attn_v.weight").unwrap()),
            };
            let router = get("ffn_gate_inp.weight");
            let (wg, wu, wd) = if router.is_some() {
                (Vec::new(), Vec::new(), Vec::new())
            } else {
                let (wg, wu) = match get("ffn_gate.weight") {
                    Some(g) => (g, get("ffn_up.weight").unwrap()),
                    None => {
                        let f = get("ffn_up.weight").unwrap();
                        (f[..ff * e].to_vec(), f[ff * e..].to_vec())
                    }
                };
                (wg, wu, get("ffn_down.weight").unwrap())
            };
            let wo = get("attn_output.weight").unwrap();
            let glu = |wg: &[f32], wu: &[f32], wd: &[f32], hid: usize, h: &[f32]| -> Vec<f32> {
                let gt = matvec(wg, e, h);
                let up = matvec(wu, e, h);
                let act: Vec<f32> = gt
                    .iter()
                    .zip(&up)
                    .map(|(g, u)| {
                        let a = if gemma {
                            0.5 * g * (1.0 + (0.797_884_6_f32 * (g + 0.044715 * g * g * g)).tanh())
                        } else {
                            g / (1.0 + (-g).exp())
                        };
                        a * u
                    })
                    .collect();
                matvec(wd, hid, &act)
            };
            let is_swa = pattern > 0 && swa_win > 0 && il % pattern < pattern - 1;
            let base = if a == "gemma3" && is_swa { 10000.0 } else { base_global };
            let mut qs = Vec::new();
            let mut ks = Vec::new();
            let mut vs = Vec::new();
            for (pos, x) in xs.iter().enumerate() {
                let h = rms(x, &get("attn_norm.weight").unwrap());
                let mut q = matvec(&wq, e, &h);
                let mut k = matvec(&wk, e, &h);
                let mut v = matvec(&wv, e, &h);
                if let Some(b) = get("attn_q.bias") {
                    q.iter_mut().zip(&b).for_each(|(a, b)| *a += b);
                    k.iter_mut().zip(&get("attn_k.bias").unwrap()).for_each(|(a, b)| *a += b);
                    v.iter_mut().zip(&get("attn_v.bias").unwrap()).for_each(|(a, b)| *a += b);
                }
                for hh in 0..nh {
                    let s = &mut q[hh * hd..(hh + 1) * hd];
                    if let Some(w) = get("attn_q_norm.weight") {
                        let r = rms(s, &w);
                        s.copy_from_slice(&r);
                    }
                    rope(s, pos, base);
                }
                for hh in 0..nkv {
                    let s = &mut k[hh * hd..(hh + 1) * hd];
                    if let Some(w) = get("attn_k_norm.weight") {
                        let r = rms(s, &w);
                        s.copy_from_slice(&r);
                    }
                    rope(s, pos, base);
                }
                if emulate {
                    // the engine stores K/V as f16
                    for x in k.iter_mut().chain(v.iter_mut()) {
                        *x = half::f16::from_f32(*x).to_f32();
                    }
                }
                qs.push(q);
                ks.push(k);
                vs.push(v);
            }
            for i in 0..n {
                let mut att = vec![0.0f32; qd];
                for hh in 0..nh {
                    let g = hh / (nh / nkv);
                    let lo = if is_swa { (i + 1).saturating_sub(swa_win) } else { 0 };
                    let mut sc: Vec<f32> = (lo..=i)
                        .map(|j| {
                            let mut s: f32 = (0..hd).map(|d| qs[i][hh * hd + d] * ks[j][g * hd + d]).sum::<f32>() * attn_scale;
                            if let Some(c) = softcap_attn {
                                s = c * (s / c).tanh();
                            }
                            s
                        })
                        .collect();
                    let m = sc.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                    let sum: f32 = sc
                        .iter_mut()
                        .map(|s| {
                            *s = (*s - m).exp();
                            *s
                        })
                        .sum();
                    for (jj, j) in (lo..=i).enumerate() {
                        for d in 0..hd {
                            att[hh * hd + d] += sc[jj] / sum * vs[j][g * hd + d];
                        }
                    }
                }
                let mut o = matvec(&wo, qd, &att);
                if let Some(w) = get("post_attention_norm.weight") {
                    o = rms(&o, &w);
                }
                xs[i].iter_mut().zip(&o).for_each(|(a, b)| *a += b * res_scale);
                let h = rms(&xs[i], &get("ffn_norm.weight").unwrap());
                let mut d = match &router {
                    None => glu(&wg, &wu, &wd, ff, &h),
                    Some(r) => {
                        let ne = self.u("expert_count");
                        let k = self.u("expert_used_count");
                        let fx = self.u("expert_feed_forward_length");
                        let (ga, ua, da) = (
                            get("ffn_gate_exps.weight").unwrap(),
                            get("ffn_up_exps.weight").unwrap(),
                            get("ffn_down_exps.weight").unwrap(),
                        );
                        // router in exact f32 (it is an F32 tensor, so the engine does not quantize its input)
                        let mut p: Vec<f32> = r.chunks(e).map(|row| row.iter().zip(&h).map(|(a, b)| a * b).sum()).collect();
                        let mx = p.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                        let s: f32 = p
                            .iter_mut()
                            .map(|v| {
                                *v = (*v - mx).exp();
                                *v
                            })
                            .sum();
                        p.iter_mut().for_each(|v| *v /= s);
                        let mut order: Vec<usize> = (0..ne).collect();
                        order.sort_by(|&a, &b| p[b].partial_cmp(&p[a]).unwrap());
                        let top = &order[..k];
                        let norm = if a == "qwen2moe" { 1.0 } else { top.iter().map(|&j| p[j]).sum() };
                        let mut acc = vec![0.0f32; e];
                        for &x in top {
                            let y = glu(
                                &ga[x * fx * e..(x + 1) * fx * e],
                                &ua[x * fx * e..(x + 1) * fx * e],
                                &da[x * e * fx..(x + 1) * e * fx],
                                fx,
                                &h,
                            );
                            acc.iter_mut().zip(&y).for_each(|(o, v)| *o += p[x] / norm * v);
                        }
                        if let Some(sg) = get("ffn_gate_shexp.weight") {
                            let fs = sg.len() / e;
                            let y = glu(&sg, &get("ffn_up_shexp.weight").unwrap(), &get("ffn_down_shexp.weight").unwrap(), fs, &h);
                            let gw = get("ffn_gate_inp_shexp.weight").unwrap();
                            let sc = 1.0 / (1.0 + (-gw.iter().zip(&h).map(|(a, b)| a * b).sum::<f32>()).exp());
                            acc.iter_mut().zip(&y).for_each(|(o, v)| *o += sc * v);
                        }
                        acc
                    }
                };
                if let Some(w) = get("post_ffw_norm.weight") {
                    d = rms(&d, &w);
                }
                xs[i].iter_mut().zip(&d).for_each(|(a, b)| *a += b * res_scale);
            }
        }
        xs.iter()
            .map(|x| {
                let h = rms(x, &onorm);
                let hq = if emulate { quantize_like_engine(out_ty, &h) } else { h };
                let mut l: Vec<f32> =
                    out_w.chunks(e).map(|r| r.iter().zip(&hq).map(|(a, b)| (*a as f64) * (*b as f64)).sum::<f64>() as f32).collect();
                for v in l.iter_mut() {
                    *v /= logit_scale;
                    if let Some(c) = softcap_final {
                        *v = c * (*v / c).tanh();
                    }
                }
                l
            })
            .collect()
    }
}

fn check_arch(spec: SyntheticSpec, tol: f32, threads: usize) {
    let bytes = spec.build();
    let reference =
        Reference { g: GgufFile::from_bytes(bytes.clone()).unwrap(), arch: spec.arch.clone(), emulate_act_quant: true, wtype: spec.wtype };
    let (model, _tok) = load_model_from(Arc::new(GgufFile::from_bytes(bytes).unwrap())).unwrap();
    assert_eq!(rie_core::model::is_moe(&model), spec.n_expert > 0, "MoE layout not detected");
    let pool = Arc::new(ThreadPool::new(PoolConfig { n_threads: threads, cores: vec![], spin: Duration::from_micros(50) }));
    let tokens: Vec<u32> = (0..13u32).map(|i| (i * 37 + 5) % spec.n_vocab as u32).collect();
    let expect = reference.logits(&tokens);
    let nv = spec.n_vocab;

    // (a) batched prefill with batch 4 (exercises multi-batch + SWA ring buffer wrap)
    let mut be = CpuBackend::new(model.clone(), pool.clone(), 64, 4);
    let mut logits = vec![0.0; 4 * nv];
    let mut pos = 0;
    while pos < tokens.len() {
        let end = (pos + 4).min(tokens.len());
        be.forward(&tokens[pos..end], pos, true, &mut logits).unwrap();
        for t in pos..end {
            let err = max_rel_err(&logits[(t - pos) * nv..(t - pos + 1) * nv], &expect[t]);
            if std::env::var("RIE_PRINT_ERR").is_ok() {
                eprintln!("{} {:?} batched t{t} err {err}", spec.arch, spec.wtype);
            }
            assert!(err < tol, "{} {:?}: batched token {t}: rel err {err}", spec.arch, spec.wtype);
        }
        pos = end;
    }
    // (b) token-by-token decoding
    let mut be = CpuBackend::new(model, pool, 64, 1);
    let mut l1 = vec![0.0; nv];
    for (t, &tok) in tokens.iter().enumerate() {
        be.forward(&[tok], t, false, &mut l1).unwrap();
        let err = max_rel_err(&l1, &expect[t]);
        assert!(err < tol, "{} {:?}: decode token {t}: rel err {err}", spec.arch, spec.wtype);
    }
}

#[test]
fn llama_f32_exact() {
    check_arch(SyntheticSpec::tiny("llama", GgmlType::F32), 2e-3, 3);
}

#[test]
fn all_architectures_f16() {
    for arch in ["llama", "qwen2", "qwen3", "phi3", "gemma", "gemma2", "gemma3", "granite"] {
        let mut s = SyntheticSpec::tiny(arch, GgmlType::F16);
        if arch == "phi3" {
            s.rope_dim = 32; // partial rotary like Phi-4-mini
        }
        check_arch(s, 3e-3, 4);
    }
}

#[test]
fn quantized_weights() {
    for ty in [
        GgmlType::Q4_0,
        GgmlType::Q8_0,
        GgmlType::Q4_K,
        GgmlType::Q5_K,
        GgmlType::Q6_K,
        GgmlType::Q5_0,
        GgmlType::Q4_1,
        GgmlType::Q3_K,
        GgmlType::Q2_K,
        GgmlType::IQ2_S,
        GgmlType::IQ3_S,
        GgmlType::IQ4_XS,
    ] {
        // the reference emulates 8-bit activations and the f16 KV cache, so remaining
        // differences are float summation order and rare rounding-tie flips
        check_arch(SyntheticSpec::tiny("llama", ty), 0.03, 2);
    }
    check_arch(SyntheticSpec::tiny("qwen3", GgmlType::Q4_K), 0.03, 4);
    check_arch(SyntheticSpec::tiny("gemma3", GgmlType::Q4_0), 0.03, 3);
}

#[test]
fn tied_embeddings_and_single_thread() {
    let mut s = SyntheticSpec::tiny("qwen2", GgmlType::F16);
    s.tied_output = true;
    check_arch(s, 3e-3, 1);
}

#[test]
fn engine_generation_prefix_reuse_and_determinism() {
    let spec = SyntheticSpec::tiny("llama", GgmlType::Q4_0);
    let (model, tok) = load_model_from(Arc::new(GgufFile::from_bytes(spec.build()).unwrap())).unwrap();
    let pool = Arc::new(ThreadPool::new(PoolConfig { n_threads: 2, cores: vec![], spin: Duration::from_micros(50) }));
    let mk = || Engine::with_backend(model.clone(), tok.clone(), Box::new(CpuBackend::new(model.clone(), pool.clone(), 128, 8)));
    let params = GenerateParams { max_tokens: 20, sampler: SamplerParams::greedy(), ..Default::default() };
    let mut e1 = mk();
    let mut out1 = String::new();
    let st = e1
        .generate("the phone is fast", &params, |s| {
            out1.push_str(s);
            true
        })
        .unwrap();
    assert_eq!(st.reused_tokens, 0);
    assert!(st.generated_tokens > 0);
    // same prompt again: prefix reused, identical greedy output
    let mut out2 = String::new();
    let st2 = e1
        .generate("the phone is fast", &params, |s| {
            out2.push_str(s);
            true
        })
        .unwrap();
    assert!(st2.reused_tokens > 0, "expected KV reuse");
    assert_eq!(out1, out2);
    // fresh engine gives the same result
    let mut e2 = mk();
    let mut out3 = String::new();
    e2.generate("the phone is fast", &params, |s| {
        out3.push_str(s);
        true
    })
    .unwrap();
    assert_eq!(out1, out3);
    // tokenizer round trip on the SPM byte vocabulary
    let ids = tok.encode("héllo phone", true, false);
    assert_eq!(ids[0], 1);
    assert_eq!(tok.decode(&ids[1..], false).trim_start(), "héllo phone");
}

#[test]
fn q8_0_kv_cache_matches_f16_kv_cache() {
    use rie_core::KvType;
    for (arch, ty) in
        [("llama", GgmlType::F16), ("qwen3", GgmlType::F16), ("gemma3", GgmlType::F16), ("phi3", GgmlType::Q4_0), ("llama", GgmlType::Q4_K)]
    {
        let spec = SyntheticSpec::tiny(arch, ty);
        let (model, _) = load_model_from(Arc::new(GgufFile::from_bytes(spec.build()).unwrap())).unwrap();
        let pool = Arc::new(ThreadPool::new(PoolConfig { n_threads: 3, cores: vec![], spin: Duration::from_micros(50) }));
        let mut a = CpuBackend::with_kv_type(model.clone(), pool.clone(), 64, 4, KvType::F16);
        let mut b = CpuBackend::with_kv_type(model.clone(), pool, 64, 4, KvType::Q8_0);
        assert_eq!(b.kv_type(), KvType::Q8_0);
        assert!(b.kv_bytes() * 100 < a.kv_bytes() * 54, "Q8_0 KV should be ~53% of F16");
        let nv = spec.n_vocab;
        let tokens: Vec<u32> = (0..14u32).map(|i| (i * 29 + 3) % nv as u32).collect();
        let (mut la, mut lb) = (vec![0.0; nv], vec![0.0; nv]);
        let mut pos = 0;
        let mut worst = 0.0f32;
        while pos < tokens.len() {
            let end = (pos + 4).min(tokens.len());
            a.forward(&tokens[pos..end], pos, false, &mut la).unwrap();
            b.forward(&tokens[pos..end], pos, false, &mut lb).unwrap();
            worst = worst.max(max_rel_err(&lb, &la));
            pos = end;
        }
        eprintln!("{arch} {ty:?}: Q8_0-KV vs F16-KV max rel err {worst}");
        assert!(worst < 0.05, "{arch} {ty:?}: {worst}");
    }
}

#[test]
fn turbo4_kv_cache_tracks_f16_kv_cache() {
    use rie_core::KvType;
    for (arch, ty) in [("llama", GgmlType::F16), ("qwen3", GgmlType::F16), ("gemma3", GgmlType::F16), ("phi3", GgmlType::Q4_0)] {
        let spec = SyntheticSpec::tiny(arch, ty);
        let (model, _) = load_model_from(Arc::new(GgufFile::from_bytes(spec.build()).unwrap())).unwrap();
        let pool = Arc::new(ThreadPool::new(PoolConfig { n_threads: 3, cores: vec![], spin: Duration::from_micros(50) }));
        let mut a = CpuBackend::with_kv_type(model.clone(), pool.clone(), 64, 4, KvType::F16);
        let mut b = CpuBackend::with_kv_type(model.clone(), pool.clone(), 64, 4, KvType::Turbo4);
        let mut c = CpuBackend::with_kv_type(model.clone(), pool.clone(), 64, 4, KvType::Q8_0);
        assert_eq!(b.kv_type(), KvType::Turbo4, "{arch}: head_dim {}", model.cfg.head_dim);
        // Turbo4: Q8_0 keys + 4-bit values; Turbo4Kv: both 4-bit
        assert!(b.kv_bytes() * 100 < a.kv_bytes() * 45, "Turbo4 KV should be < 45% of F16");
        let full = CpuBackend::with_kv_type(model.clone(), pool, 64, 4, KvType::Turbo4Kv);
        assert!(full.kv_bytes() * 100 < a.kv_bytes() * 36, "Turbo4Kv KV should be ≤ ~1/3 of F16");
        let nv = spec.n_vocab;
        let tokens: Vec<u32> = (0..20u32).map(|i| (i * 29 + 3) % nv as u32).collect();
        let (mut la, mut lb, mut lc) = (vec![0.0; nv], vec![0.0; nv], vec![0.0; nv]);
        let (mut pos, mut worst, mut worst_q8) = (0, 0.0f32, 0.0f32);
        while pos < tokens.len() {
            let end = (pos + 4).min(tokens.len());
            a.forward(&tokens[pos..end], pos, false, &mut la).unwrap();
            b.forward(&tokens[pos..end], pos, false, &mut lb).unwrap();
            c.forward(&tokens[pos..end], pos, false, &mut lc).unwrap();
            worst = worst.max(max_rel_err(&lb, &la));
            worst_q8 = worst_q8.max(max_rel_err(&lc, &la));
            pos = end;
        }
        eprintln!(
            "{arch} {ty:?}: Turbo4-KV vs F16-KV max rel err {worst} (Q8_0: {worst_q8}), KV bytes {} vs {}",
            b.kv_bytes(),
            a.kv_bytes()
        );
        // random synthetic weights amplify the 4-bit noise; exactness of the attention math
        // itself is checked in the cpu module unit tests
        assert!(worst < 0.4, "{arch} {ty:?}: {worst}");
    }
}

#[test]
fn context_shift_keeps_generating_and_is_consistent() {
    let spec = SyntheticSpec::tiny("llama", GgmlType::F16);
    let (model, tok) = load_model_from(Arc::new(GgufFile::from_bytes(spec.build()).unwrap())).unwrap();
    let pool = Arc::new(ThreadPool::new(PoolConfig { n_threads: 2, cores: vec![], spin: Duration::from_micros(50) }));
    let mk = || Engine::with_backend(model.clone(), tok.clone(), Box::new(CpuBackend::new(model.clone(), pool.clone(), 32, 8)));
    // generation runs past the 32-token window
    let mut e = mk();
    let params = GenerateParams { max_tokens: 100, sampler: SamplerParams::greedy(), ignore_eos: true, ..Default::default() };
    let st = e.generate("the phone", &params, |_| true).unwrap();
    assert_eq!(st.generated_tokens, 100);
    assert_eq!(st.stop, rie_core::StopReason::MaxTokens);
    assert!(e.n_cached() <= 32);
    // without shifting it stops at the window
    let mut e = mk();
    let st = e.generate("the phone", &GenerateParams { context_shift: false, ..params.clone() }, |_| true).unwrap();
    assert_eq!(st.stop, rie_core::StopReason::ContextFull);
    // after a shift the cache state equals a fresh evaluation of the kept tokens
    let mut e = mk();
    let toks: Vec<u32> = std::iter::once(1).chain((0..31u32).map(|i| 3 + (i * 7) % 300)).collect();
    e.eval_tokens(&toks).unwrap();
    assert!(e.shift_context(4).unwrap());
    let kept: Vec<u32> = toks[..4].iter().chain(&toks[4 + 14..]).copied().collect();
    assert_eq!(e.n_cached(), kept.len());
    let shifted = e.logits().to_vec();
    let mut fresh = mk();
    fresh.eval_tokens(&kept).unwrap();
    let err = max_rel_err(&shifted, fresh.logits());
    assert!(err < 1e-4, "shifted vs fresh: {err}");
}

#[test]
fn mixture_of_experts() {
    check_arch(SyntheticSpec::tiny("qwen3moe", GgmlType::F16), 3e-3, 3);
    check_arch(SyntheticSpec::tiny("qwen2moe", GgmlType::F16), 3e-3, 2);
    // Mixtral layout: llama architecture with stacked expert tensors
    let mut s = SyntheticSpec::tiny("llama", GgmlType::F16);
    s.n_expert = 4;
    s.n_expert_used = 2;
    s.n_ff_exp = 512;
    check_arch(s, 3e-3, 4);
    check_arch(SyntheticSpec::tiny("qwen3moe", GgmlType::Q4_K), 0.03, 4);
}

#[test]
fn layer_streaming_gives_identical_results() {
    // a real file mapping, so pages are actually released and re-read
    let spec = SyntheticSpec::tiny("qwen3", GgmlType::Q4_0);
    let path = std::env::temp_dir().join(format!("rie-stream-{}.gguf", std::process::id()));
    std::fs::write(&path, spec.build()).unwrap();
    let (model, _) = rie_core::engine::load_model(&path).unwrap();
    assert!(model.gguf.is_mapped());
    let pool = Arc::new(ThreadPool::new(PoolConfig { n_threads: 2, cores: vec![], spin: Duration::from_micros(50) }));
    let mut a = CpuBackend::new(model.clone(), pool.clone(), 32, 4);
    let mut b = CpuBackend::new(model.clone(), pool, 32, 4);
    b.set_streaming(true);
    let nv = spec.n_vocab;
    let (mut la, mut lb) = (vec![0.0; nv], vec![0.0; nv]);
    for (pos, chunk) in [[1u32, 5, 9, 2], [7, 3, 8, 4]].iter().enumerate() {
        a.forward(chunk, pos * 4, false, &mut la).unwrap();
        b.forward(chunk, pos * 4, false, &mut lb).unwrap();
        assert_eq!(la, lb);
    }
    let _ = std::fs::remove_file(&path);
}

#[test]
fn lora_adapter_matches_merged_f32_weights() {
    use rie_core::gguf::writer::GgufWriter;
    use rie_core::gguf::Value;
    use rie_core::lora::LoraAdapter;
    use rie_core::testing::Rng;

    let (nv, e, nl, nh, nkv, hd, ff, r, alpha) = (64usize, 64, 2, 2, 2, 32, 128, 2, 4.0f32);
    let qd = nh * hd;
    let kvd = nkv * hd;
    let mut rng = Rng::new(42);

    // Base and LoRA matrices for layer 0 attn_q, attn_output, ffn_gate, ffn_down
    let aq_a = rng.vec(r * e, 0.2);
    let aq_b = rng.vec(qd * r, 0.2);
    let ao_a = rng.vec(r * qd, 0.2);
    let ao_b = rng.vec(e * r, 0.2);
    let fg_a = rng.vec(r * e, 0.2);
    let fg_b = rng.vec(ff * r, 0.2);
    let fd_a = rng.vec(r * ff, 0.2);
    let fd_b = rng.vec(e * r, 0.2);

    let merge = |w: &[f32], a: &[f32], b: &[f32], n_out: usize, n_in: usize| -> Vec<f32> {
        let s = alpha / r as f32;
        let mut out = w.to_vec();
        for o in 0..n_out {
            for i in 0..n_in {
                let mut d = 0.0f32;
                for k in 0..r {
                    d += b[o * r + k] * a[k * n_in + i];
                }
                out[o * n_in + i] += s * d;
            }
        }
        out
    };

    let mk_model = |merged: bool| -> Vec<u8> {
        let mut mr = Rng::new(99);
        let mut w = GgufWriter::new();
        let s = |v: &str| Value::String(v.to_string());
        let fbytes = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
        w.kv("general.architecture", s("llama"));
        w.kv("llama.embedding_length", Value::U32(e as u32));
        w.kv("llama.block_count", Value::U32(nl as u32));
        w.kv("llama.attention.head_count", Value::U32(nh as u32));
        w.kv("llama.attention.head_count_kv", Value::U32(nkv as u32));
        w.kv("llama.attention.key_length", Value::U32(hd as u32));
        w.kv("llama.attention.value_length", Value::U32(hd as u32));
        w.kv("llama.feed_forward_length", Value::U32(ff as u32));
        w.kv("llama.context_length", Value::U32(64));
        w.kv("llama.rope.dimension_count", Value::U32(hd as u32));
        w.kv("llama.rope.freq_base", Value::F32(10000.0));
        w.kv("llama.attention.layer_norm_rms_epsilon", Value::F32(1e-6));
        let tokens: Vec<Value> = (0..nv).map(|i| Value::String(format!("t{i}"))).collect();
        let scores: Vec<Value> = (0..nv).map(|i| Value::F32(-(i as f32))).collect();
        let types: Vec<Value> = vec![Value::I32(1); nv];
        w.kv("tokenizer.ggml.model", s("llama"));
        w.kv("tokenizer.ggml.tokens", Value::Array(tokens));
        w.kv("tokenizer.ggml.scores", Value::Array(scores));
        w.kv("tokenizer.ggml.token_type", Value::Array(types));

        let te = mr.vec(nv * e, 0.1);
        let on: Vec<f32> = (0..e).map(|_| 1.0).collect();
        let outm = mr.vec(nv * e, 0.1);
        w.tensor("token_embd.weight", &[e as u64, nv as u64], GgmlType::F32, fbytes(&te));
        w.tensor("output_norm.weight", &[e as u64], GgmlType::F32, fbytes(&on));
        w.tensor("output.weight", &[e as u64, nv as u64], GgmlType::F32, fbytes(&outm));
        for il in 0..nl {
            let p = |k: &str| format!("blk.{il}.{k}");
            w.tensor(&p("attn_norm.weight"), &[e as u64], GgmlType::F32, fbytes(&on));
            let wq0 = mr.vec(qd * e, 0.1);
            let wq = if merged && il == 0 { merge(&wq0, &aq_a, &aq_b, qd, e) } else { wq0 };
            w.tensor(&p("attn_q.weight"), &[e as u64, qd as u64], GgmlType::F32, fbytes(&wq));
            w.tensor(&p("attn_k.weight"), &[e as u64, kvd as u64], GgmlType::F32, fbytes(&mr.vec(kvd * e, 0.1)));
            w.tensor(&p("attn_v.weight"), &[e as u64, kvd as u64], GgmlType::F32, fbytes(&mr.vec(kvd * e, 0.1)));
            let wo0 = mr.vec(e * qd, 0.1);
            let wo = if merged && il == 0 { merge(&wo0, &ao_a, &ao_b, e, qd) } else { wo0 };
            w.tensor(&p("attn_output.weight"), &[qd as u64, e as u64], GgmlType::F32, fbytes(&wo));
            w.tensor(&p("ffn_norm.weight"), &[e as u64], GgmlType::F32, fbytes(&on));
            let fg0 = mr.vec(ff * e, 0.1);
            let fg = if merged && il == 0 { merge(&fg0, &fg_a, &fg_b, ff, e) } else { fg0 };
            w.tensor(&p("ffn_gate.weight"), &[e as u64, ff as u64], GgmlType::F32, fbytes(&fg));
            w.tensor(&p("ffn_up.weight"), &[e as u64, ff as u64], GgmlType::F32, fbytes(&mr.vec(ff * e, 0.1)));
            let fd0 = mr.vec(e * ff, 0.1);
            let fd = if merged && il == 0 { merge(&fd0, &fd_a, &fd_b, e, ff) } else { fd0 };
            w.tensor(&p("ffn_down.weight"), &[ff as u64, e as u64], GgmlType::F32, fbytes(&fd));
        }
        w.to_bytes()
    };

    let mut aw = GgufWriter::new();
    let fbytes = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
    aw.kv("adapter.lora.alpha", Value::F32(alpha));
    aw.tensor("blk.0.attn_q.weight.lora_a", &[e as u64, r as u64], GgmlType::F32, fbytes(&aq_a));
    aw.tensor("blk.0.attn_q.weight.lora_b", &[r as u64, qd as u64], GgmlType::F32, fbytes(&aq_b));
    aw.tensor("blk.0.attn_output.weight.lora_a", &[qd as u64, r as u64], GgmlType::F32, fbytes(&ao_a));
    aw.tensor("blk.0.attn_output.weight.lora_b", &[r as u64, e as u64], GgmlType::F32, fbytes(&ao_b));
    aw.tensor("blk.0.ffn_gate.weight.lora_a", &[e as u64, r as u64], GgmlType::F32, fbytes(&fg_a));
    aw.tensor("blk.0.ffn_gate.weight.lora_b", &[r as u64, ff as u64], GgmlType::F32, fbytes(&fg_b));
    aw.tensor("blk.0.ffn_down.weight.lora_a", &[ff as u64, r as u64], GgmlType::F32, fbytes(&fd_a));
    aw.tensor("blk.0.ffn_down.weight.lora_b", &[r as u64, e as u64], GgmlType::F32, fbytes(&fd_b));
    let apath = std::env::temp_dir().join(format!("rie-lora-merge-{}.gguf", std::process::id()));
    std::fs::write(&apath, aw.to_bytes()).unwrap();
    let lora = Arc::new(LoraAdapter::load(&apath, nl).unwrap());
    let _ = std::fs::remove_file(&apath);

    let (m_base, _) = load_model_from(Arc::new(GgufFile::from_bytes(mk_model(false)).unwrap())).unwrap();
    let (m_merged, _) = load_model_from(Arc::new(GgufFile::from_bytes(mk_model(true)).unwrap())).unwrap();
    let pool = Arc::new(ThreadPool::new(PoolConfig { n_threads: 2, cores: vec![], spin: Duration::from_micros(20) }));
    let mut b_lora = CpuBackend::new(m_base, pool.clone(), 32, 8);
    let mut b_merged = CpuBackend::new(m_merged, pool, 32, 8);
    b_lora.set_lora(Some(lora));

    let (mut l_lora, mut l_merged) = (vec![0.0; nv], vec![0.0; nv]);
    b_lora.forward(&[1, 5, 9, 2], 0, false, &mut l_lora).unwrap();
    b_merged.forward(&[1, 5, 9, 2], 0, false, &mut l_merged).unwrap();
    let err = max_rel_err(&l_lora, &l_merged);
    assert!(err < 1e-4, "LoRA forward vs merged weights max_rel_err = {err}");

    b_lora.forward(&[7, 3], 4, false, &mut l_lora).unwrap();
    b_merged.forward(&[7, 3], 4, false, &mut l_merged).unwrap();
    let err2 = max_rel_err(&l_lora, &l_merged);
    assert!(err2 < 1e-4, "LoRA decode step vs merged weights max_rel_err = {err2}");
}

#[test]
fn qwen35_and_qwen35moe_forward_and_lora() {
    use rie_core::gguf::writer::GgufWriter;
    use rie_core::gguf::Value;
    use rie_core::lora::LoraAdapter;
    use rie_core::testing::Rng;

    let build_qwen35 = |moe: bool| -> Vec<u8> {
        let arch = if moe { "qwen35moe" } else { "qwen35" };
        let (nv, e, nl, nh, nkv, hd, ff, n_exp, n_used, fx) = (64usize, 64, 4, 2, 2, 32, 128, 4, 2, 64);
        let (nk_h, nv_h, dk, dv, k_sz) = (2usize, 4usize, 16usize, 16usize, 4usize);
        let (_kd, vd, cd) = (nk_h * dk, nv_h * dv, 2 * nk_h * dk + nv_h * dv);
        let (qd, kvd) = (nh * hd, nkv * hd);
        let mut rng = Rng::new(if moe { 77 } else { 55 });
        let fbytes = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
        let norm = |rng: &mut Rng, n: usize| -> Vec<u8> { fbytes(&(0..n).map(|_| 1.0 + 0.05 * rng.sym()).collect::<Vec<_>>()) };

        let mut w = GgufWriter::new();
        let s = |v: &str| Value::String(v.to_string());
        w.kv("general.architecture", s(arch));
        w.kv(&format!("{arch}.embedding_length"), Value::U32(e as u32));
        w.kv(&format!("{arch}.block_count"), Value::U32(nl as u32));
        w.kv(&format!("{arch}.attention.head_count"), Value::U32(nh as u32));
        w.kv(&format!("{arch}.attention.head_count_kv"), Value::U32(nkv as u32));
        w.kv(&format!("{arch}.attention.key_length"), Value::U32(hd as u32));
        w.kv(&format!("{arch}.attention.value_length"), Value::U32(hd as u32));
        w.kv(&format!("{arch}.feed_forward_length"), Value::U32(ff as u32));
        w.kv(&format!("{arch}.context_length"), Value::U32(64));
        w.kv(&format!("{arch}.rope.dimension_count"), Value::U32(hd as u32));
        w.kv(&format!("{arch}.rope.freq_base"), Value::F32(10000.0));
        w.kv(&format!("{arch}.attention.layer_norm_rms_epsilon"), Value::F32(1e-6));
        w.kv(&format!("{arch}.ssm.conv_kernel"), Value::U32(k_sz as u32));
        w.kv(&format!("{arch}.ssm.state_size"), Value::U32(dk as u32));
        w.kv(&format!("{arch}.ssm.group_count"), Value::U32(nk_h as u32));
        w.kv(&format!("{arch}.ssm.time_step_rank"), Value::U32(nv_h as u32));
        w.kv(&format!("{arch}.ssm.inner_size"), Value::U32(vd as u32));
        w.kv(&format!("{arch}.full_attention_interval"), Value::U32(2));
        if moe {
            w.kv(&format!("{arch}.expert_count"), Value::U32(n_exp as u32));
            w.kv(&format!("{arch}.expert_used_count"), Value::U32(n_used as u32));
            w.kv(&format!("{arch}.expert_feed_forward_length"), Value::U32(fx as u32));
        }

        let tokens: Vec<Value> = (0..nv).map(|i| Value::String(format!("q{i}"))).collect();
        let scores: Vec<Value> = (0..nv).map(|i| Value::F32(-(i as f32))).collect();
        let types: Vec<Value> = vec![Value::I32(1); nv];
        w.kv("tokenizer.ggml.model", s("llama"));
        w.kv("tokenizer.ggml.tokens", Value::Array(tokens));
        w.kv("tokenizer.ggml.scores", Value::Array(scores));
        w.kv("tokenizer.ggml.token_type", Value::Array(types));

        w.tensor("token_embd.weight", &[e as u64, nv as u64], GgmlType::F32, fbytes(&rng.vec(nv * e, 0.1)));
        w.tensor("output_norm.weight", &[e as u64], GgmlType::F32, norm(&mut rng, e));
        w.tensor("output.weight", &[e as u64, nv as u64], GgmlType::F32, fbytes(&rng.vec(nv * e, 0.1)));

        for il in 0..nl {
            let p = |k: &str| format!("blk.{il}.{k}");
            w.tensor(&p("attn_norm.weight"), &[e as u64], GgmlType::F32, norm(&mut rng, e));
            if (il + 1) % 2 != 0 {
                w.tensor(&p("attn_qkv.weight"), &[e as u64, cd as u64], GgmlType::F32, fbytes(&rng.vec(cd * e, 0.1)));
                w.tensor(&p("attn_gate.weight"), &[e as u64, vd as u64], GgmlType::F32, fbytes(&rng.vec(vd * e, 0.1)));
                w.tensor(&p("ssm_beta.weight"), &[e as u64, nv_h as u64], GgmlType::F32, fbytes(&rng.vec(nv_h * e, 0.1)));
                w.tensor(&p("ssm_alpha.weight"), &[e as u64, nv_h as u64], GgmlType::F32, fbytes(&rng.vec(nv_h * e, 0.1)));
                w.tensor(&p("ssm_conv1d.weight"), &[k_sz as u64, cd as u64], GgmlType::F32, fbytes(&rng.vec(cd * k_sz, 0.1)));
                w.tensor(&p("ssm_dt.bias"), &[nv_h as u64], GgmlType::F32, fbytes(&rng.vec(nv_h, 0.1)));
                w.tensor(&p("ssm_a"), &[nv_h as u64], GgmlType::F32, fbytes(&rng.vec(nv_h, 0.1)));
                w.tensor(&p("ssm_norm.weight"), &[dv as u64], GgmlType::F32, norm(&mut rng, dv));
                w.tensor(&p("ssm_out.weight"), &[vd as u64, e as u64], GgmlType::F32, fbytes(&rng.vec(e * vd, 0.1)));
            } else {
                w.tensor(&p("attn_q.weight"), &[e as u64, (2 * qd) as u64], GgmlType::F32, fbytes(&rng.vec(2 * qd * e, 0.1)));
                w.tensor(&p("attn_k.weight"), &[e as u64, kvd as u64], GgmlType::F32, fbytes(&rng.vec(kvd * e, 0.1)));
                w.tensor(&p("attn_v.weight"), &[e as u64, kvd as u64], GgmlType::F32, fbytes(&rng.vec(kvd * e, 0.1)));
                w.tensor(&p("attn_q_norm.weight"), &[hd as u64], GgmlType::F32, norm(&mut rng, hd));
                w.tensor(&p("attn_k_norm.weight"), &[hd as u64], GgmlType::F32, norm(&mut rng, hd));
                w.tensor(&p("attn_output.weight"), &[qd as u64, e as u64], GgmlType::F32, fbytes(&rng.vec(e * qd, 0.1)));
            }
            w.tensor(&p("ffn_norm.weight"), &[e as u64], GgmlType::F32, norm(&mut rng, e));
            if moe {
                w.tensor(&p("ffn_gate_inp.weight"), &[e as u64, n_exp as u64], GgmlType::F32, fbytes(&rng.vec(n_exp * e, 0.3)));
                w.tensor(
                    &p("ffn_gate_exps.weight"),
                    &[e as u64, fx as u64, n_exp as u64],
                    GgmlType::F32,
                    fbytes(&rng.vec(n_exp * fx * e, 0.1)),
                );
                w.tensor(
                    &p("ffn_up_exps.weight"),
                    &[e as u64, fx as u64, n_exp as u64],
                    GgmlType::F32,
                    fbytes(&rng.vec(n_exp * fx * e, 0.1)),
                );
                w.tensor(
                    &p("ffn_down_exps.weight"),
                    &[fx as u64, e as u64, n_exp as u64],
                    GgmlType::F32,
                    fbytes(&rng.vec(n_exp * e * fx, 0.1)),
                );
            } else {
                w.tensor(&p("ffn_gate.weight"), &[e as u64, ff as u64], GgmlType::F32, fbytes(&rng.vec(ff * e, 0.1)));
                w.tensor(&p("ffn_up.weight"), &[e as u64, ff as u64], GgmlType::F32, fbytes(&rng.vec(ff * e, 0.1)));
                w.tensor(&p("ffn_down.weight"), &[ff as u64, e as u64], GgmlType::F32, fbytes(&rng.vec(e * ff, 0.1)));
            }
        }
        w.to_bytes()
    };

    for moe in [false, true] {
        let (model, tok) = load_model_from(Arc::new(GgufFile::from_bytes(build_qwen35(moe)).unwrap())).unwrap();
        assert!(model.cfg.delta.is_some());
        assert_eq!(model.cfg.layer_is_linear, vec![true, false, true, false]);
        let pool = Arc::new(ThreadPool::new(PoolConfig { n_threads: 2, cores: vec![], spin: Duration::from_micros(20) }));
        let tokens = [1u32, 7, 13, 21, 5, 9];
        let nv = model.cfg.n_vocab;

        let mut b_batch = CpuBackend::new(model.clone(), pool.clone(), 32, 8);
        let mut l_batch = vec![0.0; nv];
        b_batch.forward(&tokens[..4], 0, false, &mut l_batch).unwrap();
        b_batch.forward(&tokens[4..], 4, false, &mut l_batch).unwrap();

        let mut b_step = CpuBackend::new(model.clone(), pool, 32, 8);
        let mut l_step = vec![0.0; nv];
        for (p, &t) in tokens.iter().enumerate() {
            b_step.forward(&[t], p, false, &mut l_step).unwrap();
        }
        assert!(l_batch.iter().all(|v| v.is_finite()));
        let err = max_rel_err(&l_batch, &l_step);
        assert!(err < 1e-4, "qwen35 (moe={moe}) batched vs single-step err = {err}");

        // Engine prefix mismatch resets recurrent DeltaNet state properly
        let mut eng = Engine::with_backend(model, tok, Box::new(b_step));
        eng.eval_tokens(&tokens).unwrap();
        let diverged = [1u32, 7, 13, 42, 5, 9];
        eng.eval_tokens(&diverged).unwrap();
        let after_diverge = eng.logits().to_vec();
        eng.reset();
        eng.eval_tokens(&diverged).unwrap();
        assert!(max_rel_err(&after_diverge, eng.logits()) < 1e-5);
    }

    // Apply LoRA targeting DeltaNet + gated full-attention projections on qwen35
    let (model, _) = load_model_from(Arc::new(GgufFile::from_bytes(build_qwen35(false)).unwrap())).unwrap();
    let pool = Arc::new(ThreadPool::new(PoolConfig { n_threads: 2, cores: vec![], spin: Duration::from_micros(20) }));
    let mut b = CpuBackend::new(model.clone(), pool, 32, 8);
    let mut base_out = vec![0.0; 64];
    b.forward(&[1, 2, 3], 0, false, &mut base_out).unwrap();

    let (e, cd, vd, qd) = (64usize, 128usize, 64usize, 64usize);
    let mut aw = GgufWriter::new();
    let ones = |n: usize| -> Vec<u8> { (0..n).flat_map(|_| 0.1f32.to_le_bytes()).collect() };
    aw.kv("adapter.lora.alpha", Value::F32(8.0));
    aw.tensor("blk.0.attn_qkv.weight.lora_a", &[e as u64, 2], GgmlType::F32, ones(2 * e));
    aw.tensor("blk.0.attn_qkv.weight.lora_b", &[2, cd as u64], GgmlType::F32, ones(cd * 2));
    aw.tensor("blk.0.ssm_out.weight.lora_a", &[vd as u64, 2], GgmlType::F32, ones(2 * vd));
    aw.tensor("blk.0.ssm_out.weight.lora_b", &[2, e as u64], GgmlType::F32, ones(e * 2));
    aw.tensor("blk.1.attn_q.weight.lora_a", &[e as u64, 2], GgmlType::F32, ones(2 * e));
    aw.tensor("blk.1.attn_q.weight.lora_b", &[2, (2 * qd) as u64], GgmlType::F32, ones(2 * qd * 2));
    let apath = std::env::temp_dir().join(format!("rie-qwen35-lora-{}.gguf", std::process::id()));
    std::fs::write(&apath, aw.to_bytes()).unwrap();
    let lora = Arc::new(LoraAdapter::load(&apath, 4).unwrap());
    let _ = std::fs::remove_file(&apath);

    b.set_lora(Some(lora));
    let mut adapted_out = vec![0.0; 64];
    b.forward(&[1, 2, 3], 0, false, &mut adapted_out).unwrap();
    assert!(adapted_out.iter().all(|v| v.is_finite()));
    assert!(max_rel_err(&adapted_out, &base_out) > 1e-3, "LoRA should visibly alter qwen35 output");
}

#[test]
fn moe_streaming_lookahead_gives_identical_results() {
    let mut spec = SyntheticSpec::tiny("qwen3moe", GgmlType::Q4_0);
    spec.n_layer = 4;
    let path = std::env::temp_dir().join(format!("rie-moe-stream-{}.gguf", std::process::id()));
    std::fs::write(&path, spec.build()).unwrap();
    let (model, _) = rie_core::engine::load_model(&path).unwrap();
    let pool = Arc::new(ThreadPool::new(PoolConfig { n_threads: 2, cores: vec![], spin: Duration::from_micros(50) }));
    let mut a = CpuBackend::new(model.clone(), pool.clone(), 32, 4);
    let mut b = CpuBackend::new(model.clone(), pool, 32, 4);
    b.set_streaming(true);
    let nv = spec.n_vocab;
    let (mut la, mut lb) = (vec![0.0; nv], vec![0.0; nv]);
    for (pos, chunk) in [[1u32, 5, 9, 2], [7, 3, 8, 4]].iter().enumerate() {
        a.forward(chunk, pos * 4, false, &mut la).unwrap();
        b.forward(chunk, pos * 4, false, &mut lb).unwrap();
        assert_eq!(la, lb);
    }
    let _ = std::fs::remove_file(&path);
}

#[test]
fn lora_bundle_routes_and_moefy_lora_fuses_existing_moe_experts() {
    use rie_core::convert::{load_lora_specs, moefy_lora, MoefyLoraOptions};
    use rie_core::gguf::writer::GgufWriter;
    use rie_core::gguf::Value;
    use rie_core::lora::{LoraAdapter, LoraRouter, LoraSelection};

    // 1. Existing MoE model + per-expert LoRA (`ffn_gate_exps.{ex}`) matches merged MoE via moefy_lora
    let mut spec = SyntheticSpec::tiny("qwen3moe", GgmlType::F32);
    spec.n_expert = 4;
    spec.n_expert_used = 2;
    spec.n_ff_exp = 64;
    let base_gguf = Arc::new(GgufFile::from_bytes(spec.build()).unwrap());
    let (e, fx, nl) = (spec.n_embd, spec.n_ff_exp, spec.n_layer);

    let mut aw = GgufWriter::new();
    aw.kv("adapter.lora.alpha", Value::F32(4.0));
    let f = |n: usize, k: f32| (0..n).flat_map(|i| (k * ((i % 5) as f32 - 2.0) * 0.05).to_le_bytes()).collect::<Vec<u8>>();
    for il in 0..nl {
        for ex in 0..2 {
            aw.tensor(&format!("blk.{il}.ffn_gate_exps.{ex}.weight.lora_a"), &[e as u64, 2], GgmlType::F32, f(2 * e, (ex + 1) as f32));
            aw.tensor(&format!("blk.{il}.ffn_gate_exps.{ex}.weight.lora_b"), &[2, fx as u64], GgmlType::F32, f(fx * 2, 1.0));
            aw.tensor(&format!("blk.{il}.ffn_down_exps.{ex}.weight.lora_a"), &[fx as u64, 2], GgmlType::F32, f(2 * fx, 1.0));
            aw.tensor(&format!("blk.{il}.ffn_down_exps.{ex}.weight.lora_b"), &[2, e as u64], GgmlType::F32, f(e * 2, 1.0));
        }
    }
    let dir = std::env::temp_dir().join(format!("rie-moe-lora-int-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("experts/g0")).unwrap();
    std::fs::create_dir_all(dir.join("experts/g1")).unwrap();
    let apath = dir.join("experts/g0/adapter.gguf");
    std::fs::write(&apath, aw.to_bytes()).unwrap();

    let (base_m, base_tok) = load_model_from(base_gguf.clone()).unwrap();
    let pool = Arc::new(ThreadPool::new(PoolConfig { n_threads: 2, cores: vec![], spin: Duration::from_micros(20) }));
    let mut unmerged = CpuBackend::new(base_m.clone(), pool.clone(), 32, 8);
    let ad0 = Arc::new(LoraAdapter::load(&apath, nl).unwrap());
    unmerged.set_lora(Some(ad0));
    let mut l_unmerged = vec![0.0; spec.n_vocab];
    unmerged.forward(&[1, 3, 5, 7], 0, false, &mut l_unmerged).unwrap();

    let specs = load_lora_specs(std::slice::from_ref(&apath), nl).unwrap();
    let (fused_bytes, _) =
        moefy_lora(base_gguf, &MoefyLoraOptions { specs, n_expert: None, n_used: 2, calib: None, threads: 2, kmeans_iters: 4 }).unwrap();
    let (fused_m, _) = load_model_from(Arc::new(GgufFile::from_bytes(fused_bytes).unwrap())).unwrap();
    let mut fused_be = CpuBackend::new(fused_m, pool.clone(), 32, 8);
    let mut l_fused = vec![0.0; spec.n_vocab];
    fused_be.forward(&[1, 3, 5, 7], 0, false, &mut l_fused).unwrap();
    assert!(max_rel_err(&l_fused, &l_unmerged) < 1e-4, "fused MoE+LoRA vs runtime MoE+LoRA mismatch");

    // 2. Engine with LoraBundle automatically switches expert per prompt
    let apath1 = dir.join("experts/g1/adapter.gguf");
    let mut aw1 = GgufWriter::new();
    aw1.kv("adapter.lora.alpha", Value::F32(8.0));
    aw1.tensor("blk.0.ffn_gate_exps.2.weight.lora_a", &[e as u64, 2], GgmlType::F32, f(2 * e, 2.0));
    aw1.tensor("blk.0.ffn_gate_exps.2.weight.lora_b", &[2, fx as u64], GgmlType::F32, f(fx * 2, 2.0));
    std::fs::write(&apath1, aw1.to_bytes()).unwrap();

    let p0 = [1u32, 11, 12, 13];
    let p1 = [1u32, 21, 22, 23];
    let dim = 32usize;
    let r = LoraRouter {
        feature: "tfidf_hash_v1".into(),
        dim,
        idf: vec![1.0; dim],
        centroids: vec![],
        names: vec![],
        experts: vec![],
        fallback: None,
        min_similarity: 0.2,
    };
    let c0 = r.features(&p0).iter().map(|v| format!("{v:.6}")).collect::<Vec<_>>().join(",");
    let c1 = r.features(&p1).iter().map(|v| format!("{v:.6}")).collect::<Vec<_>>().join(",");
    let rjson = format!(
        "{{\"feature\":\"tfidf_hash_v1\",\"dim\":{dim},\"min_similarity\":0.2,\"fallback\":\"g0\",\"names\":[\"g0\",\"g1\"],\"experts\":[\"g0\",\"g1\"],\"idf\":[{idf}],\"centroids\":[[{c0}],[{c1}]]}}",
        idf = vec!["1.0"; dim].join(",")
    );
    std::fs::write(dir.join("router.json"), rjson).unwrap();

    let sel = LoraSelection::load(&dir, nl).unwrap();
    let mut eng = Engine::with_backend(
        base_m,
        base_tok,
        Box::new(CpuBackend::new(load_model_from(Arc::new(GgufFile::from_bytes(spec.build()).unwrap())).unwrap().0, pool, 32, 8)),
    );
    eng.set_lora_selection(Some(sel)).unwrap();
    eng.eval_tokens(&p0).unwrap();
    assert_eq!(eng.active_lora_expert(), Some("g0"));
    eng.eval_tokens(&p1).unwrap();
    assert_eq!(eng.active_lora_expert(), Some("g1"));
    let _ = std::fs::remove_dir_all(&dir);
}

/// Real-model quality guard for the KV cache formats (random-weight tests cannot see
/// quality loss: the first TurboQuant KV cache passed them and broke Qwen2.5-0.5B,
/// perplexity 23.7 → 577). Set `RIE_TEST_MODEL` to a GGUF (e.g. Qwen2.5-0.5B-Instruct
/// Q4_0) to run it; `RIE_TEST_TEXT` optionally names the text file.
#[test]
fn kv_formats_keep_real_model_perplexity() {
    use rie_core::engine::{Engine, EngineConfig};
    use rie_core::KvType;
    let Ok(path) = std::env::var("RIE_TEST_MODEL") else {
        return eprintln!("RIE_TEST_MODEL not set: skipping");
    };
    let text = match std::env::var("RIE_TEST_TEXT") {
        Ok(p) => std::fs::read_to_string(p).unwrap(),
        Err(_) => include_str!("../../../examples/text/english.txt").repeat(40),
    };
    let ppl = |kv: KvType| {
        let mut e = Engine::load(&path, EngineConfig { n_ctx: 512, kv_type: kv, pin_threads: false, ..Default::default() }).unwrap();
        e.perplexity(&text, 4).unwrap()
    };
    let base = ppl(KvType::F16);
    for (kv, max_rise) in [(KvType::Q8_0, 0.03), (KvType::Turbo4, 0.06)] {
        let p = ppl(kv);
        eprintln!("{kv:?}: perplexity {p:.3} vs f16 {base:.3} ({:+.2}%)", 100.0 * (p / base - 1.0));
        assert!(p < base * (1.0 + max_rise), "{kv:?} perplexity {p} vs f16 {base}");
    }
}

/// Repacked low-bit weights give bit-identical logits.
#[test]
fn repacked_model_is_bit_identical() {
    for ty in [GgmlType::IQ2_S, GgmlType::IQ3_XXS, GgmlType::Q3_K] {
        let g = Arc::new(GgufFile::from_bytes(SyntheticSpec::tiny("qwen3", ty).build()).unwrap());
        let logits = |repack: bool| {
            let (mut m, _) = load_model_from(g.clone()).unwrap();
            if repack {
                assert!(Arc::get_mut(&mut m).unwrap().repack_low_bit() > 0);
                assert_eq!(m.main_type(), GgmlType::Lut4);
            }
            let pool = Arc::new(ThreadPool::new(PoolConfig { n_threads: 2, cores: vec![], spin: Duration::from_micros(20) }));
            let mut b = CpuBackend::new(m.clone(), pool, 64, 8);
            let mut l = vec![0.0f32; m.cfg.n_vocab];
            b.forward(&[3, 1, 4, 1, 5], 0, false, &mut l).unwrap();
            l
        };
        assert_eq!(logits(false), logits(true), "{ty:?}");
    }
}
/// A layer that runs twice equals a model file holding that layer twice.
#[test]
fn repeated_layer_equals_duplicated_layer() {
    let spec = SyntheticSpec { n_layer: 3, ..SyntheticSpec::tiny("llama", GgmlType::F16) };
    let model = |order: &[usize]| {
        let g = Arc::new(GgufFile::from_bytes(spec.build()).unwrap());
        let (m, _) = load_model_from(g).unwrap();
        let pool = Arc::new(ThreadPool::new(PoolConfig { n_threads: 2, cores: vec![], spin: Duration::from_micros(20) }));
        let mut b = CpuBackend::new(m.clone(), pool, 64, 8);
        b.set_layer_order(order).unwrap();
        (b, m.cfg.n_vocab)
    };
    let toks = [1u32, 5, 9, 2, 7];
    let run = |order: &[usize], split: usize| {
        let (mut b, nv) = model(order);
        let mut l = vec![0.0f32; nv];
        b.forward(&toks[..split], 0, false, &mut l).unwrap();
        for (i, t) in toks[split..].iter().enumerate() {
            b.forward(&[*t], split + i, false, &mut l).unwrap();
        }
        l
    };
    // each run has its own KV cache: prompt batches and single steps agree
    assert_close(&run(&[0, 1, 1, 2], 5), &run(&[0, 1, 1, 2], 1), 2e-3, "batch vs steps");
    assert_ne!(run(&[0, 1, 1, 2], 5), run(&[0, 1, 2], 5));
    // going back to the normal order restores the normal result
    let (mut b, nv) = model(&[0, 1, 1, 2]);
    b.set_layer_order(&[0, 1, 2]).unwrap();
    let mut l = vec![0.0f32; nv];
    b.forward(&toks, 0, false, &mut l).unwrap();
    assert_eq!(l, run(&[0, 1, 2], 5));
}
