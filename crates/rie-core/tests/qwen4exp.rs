//! Qwen4 (`qwen4exp`) forward pass against an independent, naive f32 reference written
//! straight from llama.cpp's `src/models/qwen4exp.cpp` (hyper-connections, QSA sparse
//! attention, PLE n-gram embeddings, Gated DeltaNet with tiled value heads, gated MoE).

mod common;
use common::*;
use rie_core::engine::{load_model_from, Engine};
use rie_core::gguf::writer::GgufWriter;
use rie_core::gguf::{GgufFile, Value};
use rie_core::model::cpu::CpuBackend;
use rie_core::model::Backend;
use rie_core::threadpool::{PoolConfig, ThreadPool};
use std::sync::Arc;
use std::time::Duration;

const ARCH: &str = "qwen4exp";
// trunk: linear, full, linear, full; one MTP block after it (block 4)
const NL: usize = 4;
const NV: usize = 64;
const E: usize = 64;
const NHC: usize = 4;
const LR: usize = 8;
const NH: usize = 2;
const NKV: usize = 1;
const HD: usize = 32;
const ROPE: usize = 16;
const NK_H: usize = 2;
const NV_H: usize = 4;
const DK: usize = 16;
const DV: usize = 16;
const KCONV: usize = 4;
const NEXP: usize = 4;
const NUSED: usize = 2;
const FX: usize = 32;
const FS: usize = 64;
const IDX_H: usize = 2;
const IDX_D: usize = 32;
const TOPK: usize = 8;
const KPOOL: usize = 4;
const NGRAM: usize = 3;
const HPG: usize = 2;
const PLE_D: usize = 16;
const PLE_K: usize = 3;
const EOS: u32 = 2;
const PLE_OFF: [u64; 4] = [0, 37, 81, 120];
const PLE_VS: [u64; 4] = [37, 44, 39, 50];
const PLE_ROWS: usize = 176;
const PLE_MULT: [u64; 3] = [0x1F3D_5B79_A3C1, 0x2B71_9E3D_04F7, 0x0D6E_8FEB_86C5];
const SECTIONS: [usize; 4] = [1, 1, 1, 1];

#[derive(Clone, Copy)]
struct Opts {
    /// write the shared-input pairs merged, as current converters do
    merged: bool,
    wtype: GgmlType,
    /// FP8 PLE table with a per-tensor scale
    ple_fp8: bool,
    seed: u64,
}

fn build(o: Opts) -> Vec<u8> {
    let mut rng = Rng::new(o.seed);
    let hd_all = NHC * E;
    let (qd, kvd) = (NH * HD, NKV * HD);
    let (kd, vd) = (NK_H * DK, NV_H * DV);
    let cd = 2 * kd + vd;
    let f = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
    let norm = |rng: &mut Rng, n: usize| f(&(0..n).map(|_| 1.0 + 0.1 * rng.sym()).collect::<Vec<_>>());
    let mut w = GgufWriter::new();
    let s = |v: &str| Value::String(v.to_string());
    let u = |v: usize| Value::U32(v as u32);
    let k = |n: &str| format!("{ARCH}.{n}");
    w.kv("general.architecture", s(ARCH));
    w.kv(&k("embedding_length"), u(E));
    w.kv(&k("block_count"), u(NL + 1));
    w.kv(&k("nextn_predict_layers"), u(1));
    w.kv(&k("attention.head_count"), u(NH));
    w.kv(&k("attention.head_count_kv"), u(NKV));
    w.kv(&k("attention.key_length"), u(HD));
    w.kv(&k("attention.value_length"), u(HD));
    w.kv(&k("expert_feed_forward_length"), u(FX));
    w.kv(&k("expert_shared_feed_forward_length"), u(FS));
    w.kv(&k("context_length"), u(128));
    w.kv(&k("rope.dimension_count"), u(ROPE));
    w.kv(&k("rope.freq_base"), Value::F32(10000.0));
    // sections that leave some pairs to the 4th position component (0 for text)
    w.kv(&k("rope.dimension_sections"), Value::Array(SECTIONS.iter().map(|&v| Value::I32(v as i32)).collect()));
    w.kv(&k("attention.layer_norm_rms_epsilon"), Value::F32(1e-6));
    w.kv(&k("ssm.conv_kernel"), u(KCONV));
    w.kv(&k("ssm.state_size"), u(DK));
    w.kv(&k("ssm.group_count"), u(NK_H));
    w.kv(&k("ssm.time_step_rank"), u(NV_H));
    w.kv(&k("ssm.inner_size"), u(vd));
    w.kv(&k("full_attention_interval"), u(2));
    w.kv(&k("expert_count"), u(NEXP));
    w.kv(&k("expert_used_count"), u(NUSED));
    w.kv(&k("hyper_connection.count"), u(NHC));
    w.kv(&k("hyper_connection.low_rank"), u(LR));
    w.kv(&k("attention.indexer.head_count"), u(IDX_H));
    w.kv(&k("attention.indexer.key_length"), u(IDX_D));
    w.kv(&k("attention.indexer.top_k"), u(TOPK));
    w.kv(&k("attention.compress_ratios"), Value::Array([0, 4, 0, 4, 4].iter().map(|&v| Value::I32(v)).collect()));
    w.kv(&k("ple.layers"), Value::Array(vec![Value::I32(0)]));
    w.kv(&k("ple.ngram_size"), u(NGRAM));
    w.kv(&k("ple.heads_per_ngram"), u(HPG));
    w.kv(&k("ple.conv_kernel"), u(PLE_K));
    w.kv(&k("ple.eos_token_id"), u(EOS as usize));
    w.kv(&k("embedding_length_per_layer_input"), u(PLE_D));
    w.kv(&k("ple.layer_multipliers"), Value::Array(PLE_MULT.iter().map(|&v| Value::U64(v)).collect()));
    w.kv(&k("ple.head_offsets"), Value::Array(PLE_OFF.iter().map(|&v| Value::U64(v)).collect()));
    w.kv(&k("ple.head_vocab_sizes"), Value::Array(PLE_VS.iter().map(|&v| Value::U64(v)).collect()));

    let tokens: Vec<Value> = (0..NV).map(|i| Value::String(format!("q{i}"))).collect();
    w.kv("tokenizer.ggml.model", s("llama"));
    w.kv("tokenizer.ggml.tokens", Value::Array(tokens));
    w.kv("tokenizer.ggml.scores", Value::Array((0..NV).map(|i| Value::F32(-(i as f32))).collect()));
    w.kv("tokenizer.ggml.token_type", Value::Array(vec![Value::I32(1); NV]));
    w.kv("tokenizer.ggml.bos_token_id", u(1));
    w.kv("tokenizer.ggml.eos_token_id", u(EOS as usize));

    let wt = o.wtype;
    // the low-rank `up` matrices have LR = 8 columns, too few for a quantized block
    let wt_up = if wt.block_size() > LR { GgmlType::F32 } else { wt };
    // [cols, rows] in GGUF order
    let mat = |w: &mut GgufWriter, name: &str, rows: usize, cols: usize, ty: GgmlType, rng: &mut Rng| {
        w.tensor(name, &[cols as u64, rows as u64], ty, random_weight(rng, ty, rows, cols));
    };
    let fvec = |w: &mut GgufWriter, name: &str, dims: &[u64], data: Vec<u8>| {
        w.tensor(name, dims, GgmlType::F32, data);
    };
    mat(&mut w, "token_embd.weight", NV, E, GgmlType::F32, &mut rng);
    mat(&mut w, "output.weight", NV, E, wt, &mut rng);
    fvec(&mut w, "output_hc_norm.weight", &[E as u64, NHC as u64], norm(&mut rng, hd_all));
    mat(&mut w, "output_hc_down.weight", LR, hd_all, wt, &mut rng);
    mat(&mut w, "output_hc_up.weight", hd_all, LR, wt_up, &mut rng);
    if o.ple_fp8 {
        // E4M3 codes with exponents near 7 (values around ±1), scaled down by the tensor scale
        let codes: Vec<u8> = (0..PLE_ROWS * PLE_D).map(|_| ((rng.next_u64() >> 32) as u8 & 0x87) | 0x30).collect();
        w.tensor("per_layer_token_embd.weight", &[PLE_D as u64, PLE_ROWS as u64], GgmlType::F8_E4M3, codes);
        fvec(&mut w, "per_layer_token_embd.scale", &[1], f(&[0.0625]));
    } else {
        mat(&mut w, "per_layer_token_embd.weight", PLE_ROWS, PLE_D, GgmlType::F16, &mut rng);
    }

    for il in 0..NL {
        let p = |n: &str| format!("blk.{il}.{n}");
        for hc in ["hc_attn", "hc_ffn"] {
            fvec(&mut w, &p(&format!("{hc}_norm.weight")), &[E as u64, NHC as u64], norm(&mut rng, hd_all));
            mat(&mut w, &p(&format!("{hc}_up.weight")), hd_all, LR, wt_up, &mut rng);
            if o.merged {
                mat(&mut w, &p(&format!("{hc}_down_inject.weight")), LR + NHC, hd_all, GgmlType::F32, &mut rng);
            } else {
                mat(&mut w, &p(&format!("{hc}_down.weight")), LR, hd_all, GgmlType::F32, &mut rng);
                mat(&mut w, &p(&format!("{hc}_inject.weight")), NHC, hd_all, GgmlType::F32, &mut rng);
            }
        }
        if il % 2 == 0 {
            if o.merged {
                mat(&mut w, &p("attn_qkv_gate.weight"), cd + vd, E, wt, &mut rng);
                mat(&mut w, &p("ssm_beta_alpha.weight"), 2 * NV_H, E, GgmlType::F32, &mut rng);
            } else {
                mat(&mut w, &p("attn_qkv.weight"), cd, E, wt, &mut rng);
                mat(&mut w, &p("attn_gate.weight"), vd, E, wt, &mut rng);
                mat(&mut w, &p("ssm_beta.weight"), NV_H, E, GgmlType::F32, &mut rng);
                mat(&mut w, &p("ssm_alpha.weight"), NV_H, E, GgmlType::F32, &mut rng);
            }
            fvec(&mut w, &p("ssm_conv1d.weight"), &[KCONV as u64, cd as u64], f(&rng.vec(cd * KCONV, 0.4)));
            fvec(&mut w, &p("ssm_dt.bias"), &[NV_H as u64], f(&rng.vec(NV_H, 0.5)));
            let a: Vec<f32> = (0..NV_H).map(|_| -(0.5 * rng.sym()).exp()).collect();
            fvec(&mut w, &p("ssm_a"), &[NV_H as u64], f(&a));
            fvec(&mut w, &p("ssm_norm.weight"), &[DV as u64], norm(&mut rng, DV));
            mat(&mut w, &p("ssm_out.weight"), E, vd, wt, &mut rng);
        } else {
            mat(&mut w, &p("attn_q.weight"), 2 * qd, E, wt, &mut rng);
            mat(&mut w, &p("attn_k.weight"), kvd, E, wt, &mut rng);
            mat(&mut w, &p("attn_v.weight"), kvd, E, wt, &mut rng);
            fvec(&mut w, &p("attn_q_norm.weight"), &[HD as u64], norm(&mut rng, HD));
            fvec(&mut w, &p("attn_k_norm.weight"), &[HD as u64], norm(&mut rng, HD));
            mat(&mut w, &p("attn_output.weight"), E, qd, wt, &mut rng);
            // larger indexer weights spread the block scores
            w.tensor(&p("indexer.q_proj.weight"), &[E as u64, (IDX_H * IDX_D) as u64], GgmlType::F32, f(&rng.vec(IDX_H * IDX_D * E, 0.5)));
            w.tensor(&p("indexer.k_proj.weight"), &[E as u64, IDX_D as u64], GgmlType::F32, f(&rng.vec(IDX_D * E, 0.5)));
            fvec(&mut w, &p("indexer.q_norm.weight"), &[IDX_D as u64], norm(&mut rng, IDX_D));
            fvec(&mut w, &p("indexer.k_norm.weight"), &[IDX_D as u64], norm(&mut rng, IDX_D));
        }
        if il == 0 {
            mat(&mut w, &p("ple_key.weight"), hd_all, E, wt, &mut rng);
            mat(&mut w, &p("ple_value.weight"), E, E, wt, &mut rng);
            for nm in ["ple_norm_key", "ple_norm_query", "ple_norm_conv"] {
                fvec(&mut w, &p(&format!("{nm}.weight")), &[E as u64, NHC as u64], norm(&mut rng, hd_all));
            }
            fvec(&mut w, &p("ple_conv1d.weight"), &[PLE_K as u64, hd_all as u64], f(&rng.vec(PLE_K * hd_all, 0.5)));
        }
        w.tensor(&p("ffn_gate_inp.weight"), &[E as u64, NEXP as u64], GgmlType::F32, f(&rng.vec(NEXP * E, 0.5)));
        if o.merged {
            w.tensor(
                &p("ffn_gate_up_exps.weight"),
                &[E as u64, (2 * FX) as u64, NEXP as u64],
                wt,
                random_weight(&mut rng, wt, 2 * FX * NEXP, E),
            );
        } else {
            w.tensor(&p("ffn_gate_exps.weight"), &[E as u64, FX as u64, NEXP as u64], wt, random_weight(&mut rng, wt, FX * NEXP, E));
            w.tensor(&p("ffn_up_exps.weight"), &[E as u64, FX as u64, NEXP as u64], wt, random_weight(&mut rng, wt, FX * NEXP, E));
        }
        w.tensor(&p("ffn_down_exps.weight"), &[FX as u64, E as u64, NEXP as u64], wt, random_weight(&mut rng, wt, E * NEXP, FX));
        mat(&mut w, &p("ffn_gate_shexp.weight"), FS, E, wt, &mut rng);
        mat(&mut w, &p("ffn_up_shexp.weight"), FS, E, wt, &mut rng);
        mat(&mut w, &p("ffn_down_shexp.weight"), E, FS, wt, &mut rng);
        fvec(&mut w, &p("ffn_gate_inp_shexp.weight"), &[E as u64], f(&rng.vec(E, 0.3)));
    }
    // a few MTP-block tensors: not part of the trunk, must be ignored
    fvec(&mut w, "blk.4.hc_attn_norm.weight", &[E as u64, NHC as u64], norm(&mut rng, hd_all));
    mat(&mut w, "blk.4.nextn.eh_proj.weight", E, 2 * E, GgmlType::F32, &mut rng);
    w.to_bytes()
}

// ---------------------------------------------------------------------------------------
// Independent reference
// ---------------------------------------------------------------------------------------

struct Reference {
    g: GgufFile,
    /// attend densely instead of QSA (to show that the test exercises the selection)
    dense: bool,
}

fn mv(w: &[f32], cols: usize, x: &[f32]) -> Vec<f32> {
    assert_eq!(x.len(), cols);
    w.chunks(cols).map(|r| r.iter().zip(x).map(|(a, b)| *a as f64 * *b as f64).sum::<f64>() as f32).collect()
}
fn rms(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let ms = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let s = 1.0 / (ms + eps).sqrt();
    x.iter().zip(w).map(|(a, b)| a * s * b).collect()
}
fn sigm(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}
fn silu(x: f32) -> f32 {
    x * sigm(x)
}
fn rope(x: &mut [f32], pos: usize) {
    // ggml interleaved M-RoPE over the first ROPE dims (NEOX pairs) with text positions
    // [p, p, p, 0]: the sector of a pair picks which position component rotates it
    let total: usize = SECTIONS.iter().sum();
    for i in 0..ROPE / 2 {
        let sector = i % total;
        let p = if sector % 3 == 1 && sector < 3 * SECTIONS[1] {
            pos
        } else if sector % 3 == 2 && sector < 3 * SECTIONS[2] {
            pos
        } else if sector % 3 == 0 && sector < 3 * SECTIONS[0] {
            pos
        } else {
            0
        };
        let th = p as f32 * 10000f32.powf(-2.0 * i as f32 / ROPE as f32);
        let (s, c) = th.sin_cos();
        let (a, b) = (x[i], x[i + ROPE / 2]);
        x[i] = a * c - b * s;
        x[i + ROPE / 2] = a * s + b * c;
    }
}

impl Reference {
    fn t(&self, name: &str) -> Vec<f32> {
        let ti = self.g.tensor(name).unwrap_or_else(|| panic!("missing {name}"));
        let mut out = vec![0.0; ti.n_elements() as usize];
        rie_core::quant::dequantize_row(ti.ty, self.g.tensor_data(ti), &mut out);
        if name == "per_layer_token_embd.weight" {
            if self.g.tensor("per_layer_token_embd.scale").is_some() {
                let sc = self.t("per_layer_token_embd.scale")[0];
                out.iter_mut().for_each(|v| *v *= sc);
            }
        }
        out
    }
    fn has(&self, name: &str) -> bool {
        self.g.tensor(name).is_some()
    }
    /// rows `[a, a+n)` of a row-major matrix with `cols` columns
    fn rows(m: &[f32], cols: usize, a: usize, n: usize) -> Vec<f32> {
        m[a * cols..(a + n) * cols].to_vec()
    }

    /// returns (mixed input, per-stream inject weights)
    fn hc_mix(&self, x: &[Vec<f32>], prefix: &str, inject: bool) -> (Vec<f32>, Vec<f32>) {
        let hd = NHC * E;
        let gam = self.t(&format!("{prefix}_norm.weight"));
        let xn: Vec<f32> = (0..NHC).flat_map(|s| rms(&x[s], &gam[s * E..(s + 1) * E], 1e-6)).collect();
        let (down, inj_w) = if self.has(&format!("{prefix}_down_inject.weight")) {
            let m = self.t(&format!("{prefix}_down_inject.weight"));
            (Self::rows(&m, hd, 0, LR), Some(Self::rows(&m, hd, LR, NHC)))
        } else {
            (self.t(&format!("{prefix}_down.weight")), inject.then(|| self.t(&format!("{prefix}_inject.weight"))))
        };
        let lo: Vec<f32> = mv(&down, hd, &xn).iter().map(|v| silu(v / NHC as f32)).collect();
        let gate = mv(&self.t(&format!("{prefix}_up.weight")), LR, &lo);
        let mut mixed = vec![0.0f32; E];
        for s in 0..NHC {
            for i in 0..E {
                mixed[i] += xn[s * E + i] * sigm(gate[s * E + i]) / NHC as f32;
            }
        }
        let inj = if inject { mv(inj_w.as_ref().unwrap(), hd, &xn).iter().map(|v| v / NHC as f32).collect() } else { vec![] };
        (mixed, inj)
    }

    fn combine(x: &mut [Vec<f32>], out: &[f32], inj: &[f32]) {
        for s in 0..NHC {
            let w = 2.0 * sigm(inj[s]);
            x[s].iter_mut().zip(out).for_each(|(a, b)| *a += w * b);
        }
    }

    fn ple_rows(tokens: &[u32], t: usize) -> Vec<usize> {
        let mut ctx = vec![tokens[t] as u64];
        let mut cut = false;
        for s in 1..NGRAM {
            let prev = if cut || s > t { None } else { Some(tokens[t - s]) };
            if prev.is_none() || prev == Some(EOS) {
                cut = true;
            }
            ctx.push(if cut { EOS as u64 } else { prev.unwrap() as u64 });
        }
        let mut rows = Vec::new();
        for n in 2..=NGRAM {
            let mut h = 0u64;
            for (j, &c) in ctx.iter().enumerate().take(n) {
                h ^= c.wrapping_mul(PLE_MULT[j]);
            }
            for gi in 0..HPG {
                let head = (n - 2) * HPG + gi;
                rows.push((h % PLE_VS[head] + PLE_OFF[head]) as usize);
            }
        }
        rows
    }

    fn ple(&self, xs: &mut [Vec<Vec<f32>>], tokens: &[u32]) {
        let hd = NHC * E;
        let table = self.t("per_layer_token_embd.weight");
        let (wk, wv) = (self.t("blk.0.ple_key.weight"), self.t("blk.0.ple_value.weight"));
        let (nk, nq, nc) =
            (self.t("blk.0.ple_norm_key.weight"), self.t("blk.0.ple_norm_query.weight"), self.t("blk.0.ple_norm_conv.weight"));
        let conv = self.t("blk.0.ple_conv1d.weight");
        let n = tokens.len();
        let mut gated = vec![vec![0.0f32; hd]; n];
        let mut normed = vec![vec![0.0f32; hd]; n];
        for t in 0..n {
            let emb: Vec<f32> = Self::ple_rows(tokens, t).iter().flat_map(|&r| table[r * PLE_D..(r + 1) * PLE_D].to_vec()).collect();
            let key = mv(&wk, E, &emb);
            let val = mv(&wv, E, &emb);
            for s in 0..NHC {
                let kn = rms(&key[s * E..(s + 1) * E], &nk[s * E..(s + 1) * E], 1e-6);
                let qn = rms(&xs[t][s], &nq[s * E..(s + 1) * E], 1e-6);
                let sc = kn.iter().zip(&qn).map(|(a, b)| a * b).sum::<f32>() / (E as f32).sqrt();
                let g = sigm(sc.signum() * sc.abs().max(1e-6).sqrt());
                let gv: Vec<f32> = val.iter().map(|v| v * g).collect();
                let gn = rms(&gv, &nc[s * E..(s + 1) * E], 1e-6);
                gated[t][s * E..(s + 1) * E].copy_from_slice(&gv);
                normed[t][s * E..(s + 1) * E].copy_from_slice(&gn);
            }
        }
        // out[c, t] = sum_k w[k, c] * x[c, t - (K-1-k)*ngram], zeros before the start
        for t in 0..n {
            for c in 0..hd {
                let mut acc = 0.0f32;
                for kk in 0..PLE_K {
                    let back = (PLE_K - 1 - kk) * NGRAM;
                    if t >= back {
                        acc += conv[c * PLE_K + kk] * normed[t - back][c];
                    }
                }
                let (s, i) = (c / E, c % E);
                xs[t][s][i] += gated[t][c] + silu(acc);
            }
        }
    }

    fn gdn(&self, il: usize, inp: &[Vec<f32>]) -> Vec<Vec<f32>> {
        let p = |s: &str| format!("blk.{il}.{s}");
        let (kd, vd) = (NK_H * DK, NV_H * DV);
        let cd = 2 * kd + vd;
        let (wqkv, wz) = if self.has(&p("attn_qkv_gate.weight")) {
            let m = self.t(&p("attn_qkv_gate.weight"));
            (Self::rows(&m, E, 0, cd), Self::rows(&m, E, cd, vd))
        } else {
            (self.t(&p("attn_qkv.weight")), self.t(&p("attn_gate.weight")))
        };
        let (wb, wa) = if self.has(&p("ssm_beta_alpha.weight")) {
            let m = self.t(&p("ssm_beta_alpha.weight"));
            (Self::rows(&m, E, 0, NV_H), Self::rows(&m, E, NV_H, NV_H))
        } else {
            (self.t(&p("ssm_beta.weight")), self.t(&p("ssm_alpha.weight")))
        };
        let conv = self.t(&p("ssm_conv1d.weight"));
        let (dt, a, nw, wo) = (self.t(&p("ssm_dt.bias")), self.t(&p("ssm_a")), self.t(&p("ssm_norm.weight")), self.t(&p("ssm_out.weight")));
        let n = inp.len();
        let mixed: Vec<Vec<f32>> = inp.iter().map(|x| mv(&wqkv, E, x)).collect();
        let mut state = vec![vec![0.0f32; DV * DK]; NV_H];
        let mut outs = Vec::new();
        for t in 0..n {
            let z = mv(&wz, E, &inp[t]);
            let beta: Vec<f32> = mv(&wb, E, &inp[t]).iter().map(|v| sigm(*v)).collect();
            let alpha = mv(&wa, E, &inp[t]);
            // causal conv with K-1 zeros of history, then silu
            let act: Vec<f32> = (0..cd)
                .map(|c| {
                    let mut acc = 0.0f32;
                    for kk in 0..KCONV {
                        let back = KCONV - 1 - kk;
                        if t >= back {
                            acc += conv[c * KCONV + kk] * mixed[t - back][c];
                        }
                    }
                    silu(acc)
                })
                .collect();
            let l2 = |v: &[f32]| -> Vec<f32> {
                let s = 1.0 / (v.iter().map(|x| x * x).sum::<f32>() + 1e-6).sqrt();
                v.iter().map(|x| x * s).collect()
            };
            let mut core = vec![0.0f32; vd];
            for h in 0..NV_H {
                let kh = h % NK_H; // value heads tiled over the key heads
                let q = l2(&act[kh * DK..(kh + 1) * DK]);
                let k = l2(&act[kd + kh * DK..kd + (kh + 1) * DK]);
                let v = &act[2 * kd + h * DV..2 * kd + (h + 1) * DV];
                let sp = (alpha[h] + dt[h]).exp().ln_1p();
                let decay = (sp * a[h]).exp();
                let st = &mut state[h];
                st.iter_mut().for_each(|x| *x *= decay);
                for j in 0..DV {
                    let sk: f32 = (0..DK).map(|i| st[j * DK + i] * k[i]).sum();
                    let d = (v[j] - sk) * beta[h];
                    for i in 0..DK {
                        st[j * DK + i] += k[i] * d;
                    }
                }
                let o: Vec<f32> = (0..DV).map(|j| (0..DK).map(|i| st[j * DK + i] * q[i]).sum::<f32>() / (DK as f32).sqrt()).collect();
                let on = rms(&o, &nw, 1e-6);
                for j in 0..DV {
                    core[h * DV + j] = on[j] * sigm(z[h * DV + j]);
                }
            }
            outs.push(mv(&wo, vd, &core));
        }
        outs
    }

    fn attn(&self, il: usize, inp: &[Vec<f32>]) -> Vec<Vec<f32>> {
        let p = |s: &str| format!("blk.{il}.{s}");
        let (wq, wk, wv, wo) =
            (self.t(&p("attn_q.weight")), self.t(&p("attn_k.weight")), self.t(&p("attn_v.weight")), self.t(&p("attn_output.weight")));
        let (qn, kn) = (self.t(&p("attn_q_norm.weight")), self.t(&p("attn_k_norm.weight")));
        let n = inp.len();
        let mut qs = Vec::new();
        let mut gates = Vec::new();
        let mut ks = Vec::new();
        let mut vs = Vec::new();
        for (t, x) in inp.iter().enumerate() {
            let qf = mv(&wq, E, x);
            let mut q = Vec::new();
            let mut g = Vec::new();
            for h in 0..NH {
                let mut qh = rms(&qf[h * 2 * HD..h * 2 * HD + HD], &qn, 1e-6);
                rope(&mut qh, t);
                q.extend(qh);
                g.extend_from_slice(&qf[h * 2 * HD + HD..(h + 1) * 2 * HD]);
            }
            let mut k = rms(&mv(&wk, E, x), &kn, 1e-6);
            rope(&mut k, t);
            qs.push(q);
            gates.push(g);
            ks.push(k);
            vs.push(mv(&wv, E, x));
        }
        // QSA: per token, the visible positions it attends to
        let sel: Vec<Vec<usize>> = if self.dense {
            (0..n).map(|t| (0..=t).collect()).collect()
        } else {
            let (wiq, wik) = (self.t(&p("indexer.q_proj.weight")), self.t(&p("indexer.k_proj.weight")));
            let (iqn, ikn) = (self.t(&p("indexer.q_norm.weight")), self.t(&p("indexer.k_norm.weight")));
            let kraw: Vec<Vec<f32>> = inp.iter().map(|x| mv(&wik, E, x)).collect();
            let pooled: Vec<Vec<f32>> = (0..n / KPOOL)
                .map(|b| {
                    let mean: Vec<f32> =
                        (0..IDX_D).map(|d| (0..KPOOL).map(|j| kraw[b * KPOOL + j][d]).sum::<f32>() / KPOOL as f32).collect();
                    let mut m = rms(&mean, &ikn, 1e-6);
                    rope(&mut m, b * KPOOL);
                    m
                })
                .collect();
            (0..n)
                .map(|t| {
                    let n_vis = (t + 1) / KPOOL;
                    let budget = TOPK / KPOOL;
                    if n_vis <= budget {
                        return (0..=t).collect();
                    }
                    let qf = mv(&wiq, E, &inp[t]);
                    let qh: Vec<Vec<f32>> = (0..IDX_H)
                        .map(|h| {
                            let mut v = rms(&qf[h * IDX_D..(h + 1) * IDX_D], &iqn, 1e-6);
                            rope(&mut v, t);
                            v
                        })
                        .collect();
                    let mut sc: Vec<(f32, usize)> = (0..n_vis)
                        .map(|b| {
                            let s: f32 = qh.iter().map(|q| q.iter().zip(&pooled[b]).map(|(a, c)| a * c).sum::<f32>().max(0.0)).sum();
                            (s / (IDX_D as f32).sqrt(), b)
                        })
                        .collect();
                    sc.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap().then(a.1.cmp(&b.1)));
                    let mut l: Vec<usize> = sc[..budget].iter().flat_map(|&(_, b)| b * KPOOL..(b + 1) * KPOOL).collect();
                    l.extend(n_vis * KPOOL..=t);
                    l
                })
                .collect()
        };
        (0..n)
            .map(|t| {
                let mut o = vec![0.0f32; NH * HD];
                for h in 0..NH {
                    let g = h / (NH / NKV);
                    let q = &qs[t][h * HD..(h + 1) * HD];
                    let sc: Vec<f32> = sel[t]
                        .iter()
                        .map(|&j| q.iter().zip(&ks[j][g * HD..(g + 1) * HD]).map(|(a, b)| a * b).sum::<f32>() / (HD as f32).sqrt())
                        .collect();
                    let mx = sc.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                    let ex: Vec<f32> = sc.iter().map(|s| (s - mx).exp()).collect();
                    let sum: f32 = ex.iter().sum();
                    for (w, &j) in ex.iter().zip(&sel[t]) {
                        for d in 0..HD {
                            o[h * HD + d] += w / sum * vs[j][g * HD + d];
                        }
                    }
                    for d in 0..HD {
                        o[h * HD + d] *= sigm(gates[t][h * HD + d]);
                    }
                }
                mv(&wo, NH * HD, &o)
            })
            .collect()
    }

    fn moe(&self, il: usize, x: &[f32]) -> Vec<f32> {
        let p = |s: &str| format!("blk.{il}.{s}");
        let glu = |g: &[f32], u: &[f32], d: &[f32], ff: usize| -> Vec<f32> {
            let a: Vec<f32> = mv(g, E, x).iter().zip(mv(u, E, x)).map(|(g, u)| silu(*g) * u).collect();
            mv(d, ff, &a)
        };
        let mut pr = mv(&self.t(&p("ffn_gate_inp.weight")), E, x);
        let mx = pr.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        pr.iter_mut().for_each(|v| *v = (*v - mx).exp());
        let s: f32 = pr.iter().sum();
        pr.iter_mut().for_each(|v| *v /= s);
        let mut order: Vec<usize> = (0..NEXP).collect();
        order.sort_by(|&a, &b| pr[b].partial_cmp(&pr[a]).unwrap().then(a.cmp(&b)));
        let top = &order[..NUSED];
        let norm: f32 = top.iter().map(|&j| pr[j]).sum();
        let down = self.t(&p("ffn_down_exps.weight"));
        let (gate, up): (Vec<f32>, Vec<f32>) = if self.has(&p("ffn_gate_up_exps.weight")) {
            let gu = self.t(&p("ffn_gate_up_exps.weight"));
            let mut g = Vec::new();
            let mut u = Vec::new();
            for x in 0..NEXP {
                g.extend_from_slice(&gu[(2 * x) * FX * E..(2 * x + 1) * FX * E]);
                u.extend_from_slice(&gu[(2 * x + 1) * FX * E..(2 * x + 2) * FX * E]);
            }
            (g, u)
        } else {
            (self.t(&p("ffn_gate_exps.weight")), self.t(&p("ffn_up_exps.weight")))
        };
        let mut acc = vec![0.0f32; E];
        for &j in top {
            let y = glu(&gate[j * FX * E..(j + 1) * FX * E], &up[j * FX * E..(j + 1) * FX * E], &down[j * E * FX..(j + 1) * E * FX], FX);
            acc.iter_mut().zip(&y).for_each(|(a, v)| *a += pr[j] / norm * v);
        }
        let y = glu(&self.t(&p("ffn_gate_shexp.weight")), &self.t(&p("ffn_up_shexp.weight")), &self.t(&p("ffn_down_shexp.weight")), FS);
        let sg = sigm(self.t(&p("ffn_gate_inp_shexp.weight")).iter().zip(x).map(|(a, b)| a * b).sum());
        acc.iter_mut().zip(&y).for_each(|(a, v)| *a += sg * v);
        acc
    }

    fn logits(&self, tokens: &[u32]) -> Vec<Vec<f32>> {
        let embd = self.t("token_embd.weight");
        let mut xs: Vec<Vec<Vec<f32>>> = tokens.iter().map(|&t| vec![embd[t as usize * E..(t as usize + 1) * E].to_vec(); NHC]).collect();
        for il in 0..NL {
            if il == 0 {
                self.ple(&mut xs, tokens);
            }
            let mixes: Vec<(Vec<f32>, Vec<f32>)> = xs.iter().map(|x| self.hc_mix(x, &format!("blk.{il}.hc_attn"), true)).collect();
            let inp: Vec<Vec<f32>> = mixes.iter().map(|m| m.0.clone()).collect();
            let outs = if il % 2 == 0 { self.gdn(il, &inp) } else { self.attn(il, &inp) };
            for (t, x) in xs.iter_mut().enumerate() {
                Self::combine(x, &outs[t], &mixes[t].1);
            }
            for x in xs.iter_mut() {
                let (m, inj) = self.hc_mix(x, &format!("blk.{il}.hc_ffn"), true);
                let y = self.moe(il, &m);
                Self::combine(x, &y, &inj);
            }
        }
        let out = self.t("output.weight");
        xs.iter().map(|x| mv(&out, E, &self.hc_mix(x, "output_hc", false).0)).collect()
    }
}

// ---------------------------------------------------------------------------------------

/// A sequence long enough for QSA to select (from position 11 on more than
/// `top_k / kpool = 2` blocks are visible), with EOS tokens to reset the PLE n-grams.
fn sequence() -> Vec<u32> {
    let mut t: Vec<u32> = (0..30u32).map(|i| (i * 37 + 5) % NV as u32).collect();
    t[9] = EOS;
    t[21] = EOS;
    t
}

fn pool(n: usize) -> Arc<ThreadPool> {
    Arc::new(ThreadPool::new(PoolConfig { n_threads: n, cores: vec![], spin: Duration::from_micros(20) }))
}

fn check(o: Opts, tol: f32) {
    let bytes = build(o);
    let reference = Reference { g: GgufFile::from_bytes(bytes.clone()).unwrap(), dense: false };
    let (model, _) = load_model_from(Arc::new(GgufFile::from_bytes(bytes).unwrap())).unwrap();
    let c = &model.cfg;
    assert_eq!(c.n_layer, NL, "the MTP block is not part of the trunk");
    assert_eq!(c.layer_is_linear, vec![true, false, true, false]);
    assert!(c.hc.is_some() && c.qsa.is_some() && c.ple.is_some());
    assert_eq!(c.qsa.as_ref().unwrap().layers, vec![false, true, false, true]);
    let tokens = sequence();
    let expect = reference.logits(&tokens);

    // QSA really selects here: dense attention gives different logits late in the sequence
    let dense = Reference { g: GgufFile::from_bytes(build(o)).unwrap(), dense: true }.logits(&tokens);
    let late = tokens.len() - 1;
    assert!(max_rel_err(&dense[late], &expect[late]) > 1e-3, "test sequence does not exercise the QSA selection");

    // (a) batched prefill, batch 5 (blocks of 4 straddle the batches)
    let mut be = CpuBackend::new(model.clone(), pool(3), 64, 5);
    let mut logits = vec![0.0; 5 * NV];
    let mut pos = 0;
    while pos < tokens.len() {
        let end = (pos + 5).min(tokens.len());
        be.forward(&tokens[pos..end], pos, true, &mut logits).unwrap();
        for t in pos..end {
            let err = max_rel_err(&logits[(t - pos) * NV..(t - pos + 1) * NV], &expect[t]);
            assert!(err < tol, "batched token {t}: rel err {err}");
        }
        pos = end;
    }
    // (b) token by token
    let mut be = CpuBackend::new(model.clone(), pool(2), 64, 1);
    let mut l1 = vec![0.0; NV];
    for (t, &tok) in tokens.iter().enumerate() {
        be.forward(&[tok], t, false, &mut l1).unwrap();
        let err = max_rel_err(&l1, &expect[t]);
        assert!(err < tol, "decode token {t}: rel err {err}");
    }
    // (c) the whole sequence at once
    let mut be = CpuBackend::new(model, pool(4), 64, 32);
    let mut la = vec![0.0; tokens.len() * NV];
    be.forward(&tokens, 0, true, &mut la).unwrap();
    for t in 0..tokens.len() {
        let err = max_rel_err(&la[t * NV..(t + 1) * NV], &expect[t]);
        assert!(err < tol, "single batch token {t}: rel err {err}");
    }
}

#[test]
fn qwen4exp_matches_reference_merged_f32() {
    check(Opts { merged: true, wtype: GgmlType::F32, ple_fp8: false, seed: 11 }, 2e-4);
}

#[test]
fn qwen4exp_matches_reference_separate_f16_fp8_table() {
    check(Opts { merged: false, wtype: GgmlType::F16, ple_fp8: true, seed: 23 }, 2e-4);
}

#[test]
fn qwen4exp_quantized_weights_track_reference() {
    // Q8_0 weights: activations are int8-quantized for the dot products
    let o = Opts { merged: true, wtype: GgmlType::Q8_0, ple_fp8: false, seed: 31 };
    let bytes = build(o);
    let reference = Reference { g: GgufFile::from_bytes(bytes.clone()).unwrap(), dense: false };
    let (model, _) = load_model_from(Arc::new(GgufFile::from_bytes(bytes).unwrap())).unwrap();
    let tokens = &sequence()[..12];
    let expect = reference.logits(tokens);
    let mut be = CpuBackend::new(model, pool(2), 64, 8);
    let mut la = vec![0.0; 8 * NV];
    let mut pos = 0;
    while pos < tokens.len() {
        let end = (pos + 8).min(tokens.len());
        be.forward(&tokens[pos..end], pos, true, &mut la).unwrap();
        for t in pos..end {
            let err = max_rel_err(&la[(t - pos) * NV..(t - pos + 1) * NV], &expect[t]);
            assert!(err < 0.05, "Q8_0 token {t}: rel err {err}");
        }
        pos = end;
    }
}

#[test]
fn qwen4exp_engine_reuse_and_context_shift() {
    let bytes = build(Opts { merged: true, wtype: GgmlType::F32, ple_fp8: false, seed: 5 });
    let g = Arc::new(GgufFile::from_bytes(bytes).unwrap());
    let (model, tok) = load_model_from(g).unwrap();
    let fresh = |toks: &[u32]| -> Vec<f32> {
        let mut eng = Engine::with_backend(model.clone(), tok.clone(), Box::new(CpuBackend::new(model.clone(), pool(2), 64, 8)));
        eng.eval_tokens(toks).unwrap();
        eng.logits().to_vec()
    };
    let toks = sequence();
    let mut eng = Engine::with_backend(model.clone(), tok.clone(), Box::new(CpuBackend::new(model.clone(), pool(2), 64, 8)));

    // evaluating the same prompt twice must not feed its last token into the state twice
    eng.eval_tokens(&toks[..20]).unwrap();
    let first = eng.logits().to_vec();
    eng.eval_tokens(&toks[..20]).unwrap();
    assert!(max_rel_err(eng.logits(), &first) < 1e-5, "re-evaluating an identical prompt changed the logits");

    // a diverging prompt restarts the recurrent state
    let mut diverged = toks[..20].to_vec();
    diverged[15] = 42;
    eng.eval_tokens(&diverged).unwrap();
    assert!(max_rel_err(eng.logits(), &fresh(&diverged)) < 1e-5);

    // context shift keeps the first 4 tokens and drops half of the rest
    eng.eval_tokens(&toks[..20]).unwrap();
    assert!(eng.shift_context(4).unwrap());
    let mut kept = toks[..4].to_vec();
    kept.extend_from_slice(&toks[12..20]);
    assert_eq!(eng.n_cached(), kept.len());
    assert!(max_rel_err(eng.logits(), &fresh(&kept)) < 1e-5, "context shift left a stale recurrent state");
}

#[test]
fn fp8_e4m3_decodes_like_the_spec() {
    use rie_core::quant::fp8_e4m3_to_f32 as f;
    assert_eq!(f(0x00), 0.0);
    assert_eq!(f(0x38), 1.0); // exponent 7, mantissa 0
    assert_eq!(f(0xB8), -1.0);
    assert_eq!(f(0x3C), 1.5);
    assert_eq!(f(0x7E), 448.0); // largest finite
    assert_eq!(f(0x01), 2f32.powi(-9)); // smallest subnormal
    assert!(f(0x7F).is_nan());
}

#[test]
fn qwen4exp_expert_streaming_is_exact() {
    use rie_core::stream::StreamConfig;
    let path = std::env::temp_dir().join(format!("rie-qwen4-stream-{}.gguf", std::process::id()));
    std::fs::write(&path, build(Opts { merged: true, wtype: GgmlType::Q8_0, ple_fp8: true, seed: 41 })).unwrap();
    let (model, _) = load_model_from(Arc::new(GgufFile::open_streaming(&path).unwrap())).unwrap();
    let tokens = sequence();
    let run = |be: &mut CpuBackend| -> Vec<f32> {
        let mut out = Vec::new();
        let mut l = vec![0.0; 16 * NV];
        be.forward(&tokens[..16], 0, true, &mut l).unwrap();
        out.extend_from_slice(&l);
        let mut l1 = vec![0.0; NV];
        for (p, &t) in tokens.iter().enumerate().skip(16) {
            be.forward(&[t], p, false, &mut l1).unwrap();
            out.extend_from_slice(&l1);
        }
        out
    };
    let want = run(&mut CpuBackend::new(model.clone(), pool(2), 64, 16));
    let mut be = CpuBackend::new(model, pool(2), 64, 16);
    be.set_streaming(true);
    be.set_expert_streaming(StreamConfig { cache_bytes: Some(0), io_threads: 1, lookahead: 2, elastic: false, ..Default::default() })
        .unwrap();
    let got = run(&mut be);
    let s = be.stream_stats().unwrap();
    let _ = std::fs::remove_file(&path);
    assert!(s.demand_reads + s.prefetch_reads > 0, "{}", s.summary());
    assert!(got.iter().zip(&want).all(|(a, b)| a.to_bits() == b.to_bits()), "streamed Qwen4 logits differ ({})", s.summary());
}
