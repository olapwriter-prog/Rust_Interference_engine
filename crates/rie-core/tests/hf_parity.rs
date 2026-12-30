//! Forward pass against Hugging Face `transformers` on tiny random models.
//!
//! `tests/data/*.gguf` and their `.tokens` / `.logits` were written by
//! `scripts/hf_parity/{gpt_oss,muse,inkling}.py`: a small random model built with the official
//! modeling code, its logits for 24 tokens, and the same weights under llama.cpp's tensor
//! names and conversion rules. The engine's f16 KV cache and int8 activations (for the
//! FP4 experts) leave a small error; a wrong formula shows up orders of magnitude above it.
//! Inkling 2 keeps an f32 cache, so its F32 file matches to float rounding.

use rie_core::gguf::GgufFile;
use rie_core::model::{cpu::CpuBackend, Backend, Model};
use rie_core::threadpool::{PoolConfig, ThreadPool};
use std::sync::Arc;
use std::time::Duration;

fn data(name: &str) -> String {
    format!("{}/tests/data/{name}", env!("CARGO_MANIFEST_DIR"))
}

fn words(path: &str) -> Vec<[u8; 4]> {
    std::fs::read(path).unwrap().chunks_exact(4).map(|c| c.try_into().unwrap()).collect()
}

/// Worst relative error (vs the row's largest reference logit) over all tokens, for several
/// batch splits; also checks that the top-1 token agrees everywhere.
fn check(name: &str, tol: f32) {
    check_path(&data(name), tol);
}

fn check_path(path: &str, tol: f32) {
    let name = path.rsplit('/').next().unwrap();
    let tokens: Vec<u32> = words(&format!("{path}.tokens")).into_iter().map(|b| i32::from_le_bytes(b) as u32).collect();
    let want: Vec<f32> = words(&format!("{path}.logits")).into_iter().map(f32::from_le_bytes).collect();
    let model = Arc::new(Model::load(Arc::new(GgufFile::open(path).unwrap())).unwrap());
    let (n, nv) = (tokens.len(), model.cfg.n_vocab);
    // the embedding may have more rows than the tokenizer has tokens
    let cols = want.len() / n;
    assert!(cols >= nv && want.len() % n == 0);
    let pool = Arc::new(ThreadPool::new(PoolConfig { n_threads: 2, cores: vec![], spin: Duration::from_micros(20) }));
    let argmax = |v: &[f32]| v.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
    for batch in [n, 1, 5] {
        let mut be = CpuBackend::new(model.clone(), pool.clone(), n + 8, batch);
        let mut got = vec![0.0; n * nv];
        for s in (0..n).step_by(batch) {
            let e = (s + batch).min(n);
            be.forward(&tokens[s..e], s, true, &mut got[s * nv..e * nv]).unwrap();
        }
        for t in 0..n {
            let (g, w) = (&got[t * nv..(t + 1) * nv], &want[t * cols..t * cols + nv]);
            let scale = w.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            let err = g.iter().zip(w).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max) / scale;
            assert!(err < tol, "{name} batch {batch} token {t}: rel err {err:.2e}");
            assert_eq!(argmax(g), argmax(w), "{name} batch {batch} token {t}: top-1");
        }
    }
}

/// gpt-oss: MXFP4 experts with biases, clamped SwiGLU, softmax-after-top-k routing,
/// attention sinks, q/k/v/o biases, alternating 8-token sliding window, YaRN RoPE.
#[test]
fn gpt_oss_matches_transformers() {
    check("goss_mx.gguf", 3e-2);
}

/// Muse Glimmer: 3 sliding RoPE layers per global NoPE layer, sigmoid attention gate,
/// normalized embeddings, 1e-8 post-norms, logit multiplier and softcap.
#[test]
fn muse_glimmer_matches_transformers() {
    check("muse.gguf", 1.5e-2);
}

/// Inkling 2 Loop (F32): relative-position bias, sinks, Q/K clips, log-scaled positions,
/// static and dynamic short convolutions, attention over depth across blocks of 2 layers,
/// sigmoid MoE with a selection bias, and 3 passes over a 4-layer core with gated messages.
#[test]
fn inkling2_loop_matches_transformers() {
    check("inkloop.gguf", 2e-4);
}

/// Inkling 2 with NVFP4 experts and per-expert output scales (`*.scale`).
#[test]
fn inkling2_nvfp4_matches_transformers() {
    check("ink_nv.gguf", 8e-2);
}

/// The engine re-evaluates a recurrent model from the start when the prompt changes, so
/// a reused, then edited, conversation gives the logits of a fresh evaluation.
#[test]
fn inkling2_engine_restarts_on_a_changed_prefix() {
    use rie_core::engine::{load_model_from, Engine};
    let (model, tok) = load_model_from(Arc::new(GgufFile::open(data("inkloop.gguf")).unwrap())).unwrap();
    let pool = Arc::new(ThreadPool::new(PoolConfig { n_threads: 2, cores: vec![], spin: Duration::from_micros(20) }));
    let mk = || Engine::with_backend(model.clone(), tok.clone(), Box::new(CpuBackend::new(model.clone(), pool.clone(), 64, 4)));
    let a: Vec<u32> = (0..12).map(|i| (i * 7 + 3) % 96).collect();
    let mut b = a.clone();
    b[6] = 50;
    b.push(9);
    let mut reused = mk();
    reused.eval_tokens(&a).unwrap();
    reused.eval_tokens(&b).unwrap();
    let mut fresh = mk();
    fresh.eval_tokens(&b).unwrap();
    assert_eq!(reused.logits(), fresh.logits());
    // a pure extension continues the recurrent state
    let mut c = b.clone();
    c.extend([1, 2, 3]);
    reused.eval_tokens(&c).unwrap();
    let mut fresh = mk();
    fresh.eval_tokens(&c).unwrap();
    let err = reused.logits().iter().zip(fresh.logits()).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max);
    assert!(err < 1e-4, "{err}");
}

/// The synthetic builder's gpt-oss and Muse Glimmer files (used by downstream trainers)
/// load, use their features, and give the same logits (to int8 rounding) however the prompt is split.
#[test]
fn synthetic_gpt_oss_and_muse_glimmer() {
    use rie_core::quant::GgmlType;
    use rie_core::testing::SyntheticSpec;
    for (arch, wt) in [("gpt-oss", GgmlType::MXFP4), ("gpt-oss", GgmlType::Q8_0), ("muse-glimmer", GgmlType::Q4_0)] {
        let file = Arc::new(GgufFile::from_bytes(SyntheticSpec::tiny(arch, wt).build()).unwrap());
        let model = Arc::new(Model::load(file).unwrap());
        let c = &model.cfg;
        match arch {
            "gpt-oss" => {
                assert!(c.yarn.is_some_and(|y| !y.truncate));
                assert!(model.layers.iter().all(|l| l.sinks.is_some() && l.bo.is_some()));
                assert!(c.is_swa(0) && !c.is_swa(1));
            }
            _ => {
                assert!(c.rope_swa_only && c.embd_norm && c.logit_mult == 0.5);
                assert_eq!((0..4).map(|i| c.is_swa(i)).collect::<Vec<_>>(), [true, true, true, false]);
                assert!(model.layers.iter().all(|l| l.wgate.is_some()));
            }
        }
        let tokens: Vec<u32> = (0..20).map(|i| 3 + (i * 31 % 300) as u32).collect();
        let nv = c.n_vocab;
        let pool = Arc::new(ThreadPool::new(PoolConfig { n_threads: 2, cores: vec![], spin: Duration::from_micros(20) }));
        let run = |batch: usize| {
            let mut be = CpuBackend::new(model.clone(), pool.clone(), 64, batch);
            let mut out = vec![0.0; tokens.len() * nv];
            for s in (0..tokens.len()).step_by(batch) {
                let e = (s + batch).min(tokens.len());
                be.forward(&tokens[s..e], s, true, &mut out[s * nv..e * nv]).unwrap();
            }
            out
        };
        let (a, b) = (run(20), run(3));
        assert!(a.iter().all(|v| v.is_finite()));
        // The 1-, 4- and 8-token kernels add in different orders, and the int8 activations
        // of the next layer can round the other way: rare ~1% steps that the KV cache carries
        // into later tokens. The scalar kernels are as far from either result.
        let mx = a.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let err = a.iter().zip(&b).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max);
        let mean = a.iter().zip(&b).map(|(x, y)| (x - y).abs()).sum::<f32>() / a.len() as f32;
        assert!(err < 0.03 * mx && mean < 5e-3 * mx, "{arch} {wt:?}: max {err}, mean {mean} (max logit {mx})");
    }
}

/// A LoRA adapter on Inkling 2 Loop gives the logits of a file with the same change merged into
/// its weights, for every projection that can have one, in one batch and token by token.
#[test]
fn inkling2_adapter_equals_merged_weights() {
    use rie_core::gguf::{writer::GgufWriter, Value};
    use rie_core::lora::LoraAdapter;
    use rie_core::quant::GgmlType::F32;
    let base = GgufFile::open(data("inkloop.gguf")).unwrap();
    let floats = |b: &[u8]| -> Vec<f32> { b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect() };
    let bytes = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
    let (rank, alpha) = (2usize, 4.0f32);
    // adapter name, tensor it changes, first row and number of rows (layer 3 is in the loop)
    let (e, ff) = (64usize, 32usize);
    let expert = |x: usize, up: usize| ((2 * x + up) * ff, ff);
    let mut parts = vec![];
    for n in ["attn_q", "attn_k", "attn_v", "attn_output", "attn_gate"] {
        let rows = base.tensor(&format!("blk.3.{n}.weight")).unwrap().n_rows();
        parts.push((n.to_string(), format!("{n}.weight"), (0, rows)));
    }
    for x in [0usize, 5] {
        parts.push((format!("ffn_gate_exps.{x}"), "ffn_gate_up_exps.weight".into(), expert(x, 0)));
        parts.push((format!("ffn_up_exps.{x}"), "ffn_gate_up_exps.weight".into(), expert(x, 1)));
        parts.push((format!("ffn_down_exps.{x}"), "ffn_down_exps.weight".into(), (x * e, e)));
    }
    let mut merged: Vec<(String, Vec<u64>, Vec<u8>)> =
        base.tensors.iter().map(|t| (t.name.clone(), t.dims.clone(), base.tensor_data(t).to_vec())).collect();
    let mut lora = GgufWriter::new();
    lora.kv("adapter.type", Value::String("lora".into()));
    lora.kv("adapter.lora.alpha", Value::F32(alpha));
    let mut seed = 1u32;
    let mut rnd = |n: usize| -> Vec<f32> {
        (0..n)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                (seed >> 16) as f32 / 65536.0 * 0.4 - 0.2
            })
            .collect()
    };
    for (name, tensor, (r0, rows)) in &parts {
        let t = merged.iter_mut().find(|t| t.0 == format!("blk.3.{tensor}")).unwrap();
        let cols = t.1[0] as usize;
        let (a, b) = (rnd(rank * cols), rnd(rows * rank));
        let mut w = floats(&t.2);
        for r in 0..*rows {
            for c in 0..cols {
                w[(r0 + r) * cols + c] += alpha / rank as f32 * (0..rank).map(|k| b[r * rank + k] * a[k * cols + c]).sum::<f32>();
            }
        }
        t.2 = bytes(&w);
        lora.tensor(&format!("blk.3.{name}.weight.lora_a"), &[cols as u64, rank as u64], F32, bytes(&a));
        lora.tensor(&format!("blk.3.{name}.weight.lora_b"), &[rank as u64, *rows as u64], F32, bytes(&b));
    }
    let path = std::env::temp_dir().join(format!("rie-ink-lora-{}.gguf", std::process::id()));
    std::fs::write(&path, lora.to_bytes()).unwrap();
    let adapter = Arc::new(LoraAdapter::load(&path, 8).unwrap());
    std::fs::remove_file(&path).unwrap();
    let mut w = GgufWriter::new();
    base.metadata.iter().for_each(|(k, v)| {
        w.kv(k, v.clone());
    });
    for (n, dims, d) in merged {
        w.tensor(&n, &dims, F32, d);
    }
    let merged = GgufFile::from_bytes(w.to_bytes()).unwrap();

    let pool = Arc::new(ThreadPool::new(PoolConfig { n_threads: 2, cores: vec![], spin: Duration::from_micros(20) }));
    let tokens: Vec<u32> = (0..24).map(|i| (i * 37 + 5) % 96).collect();
    let run = |g: GgufFile, lora: Option<Arc<LoraAdapter>>, batch: usize| -> Vec<f32> {
        let model = Arc::new(Model::load(Arc::new(g)).unwrap());
        let nv = model.cfg.n_vocab;
        let mut be = CpuBackend::new(model, pool.clone(), 32, batch);
        be.set_lora(lora);
        let mut out = vec![0.0; tokens.len() * nv];
        for (i, t) in tokens.chunks(batch).enumerate() {
            be.forward(t, i * batch, true, &mut out[i * batch * nv..(i * batch + t.len()) * nv]).unwrap();
        }
        out
    };
    let open = || GgufFile::open(data("inkloop.gguf")).unwrap();
    let diff = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    let want = run(merged, None, 24);
    assert!(diff(&want, &run(open(), None, 24)) > 0.1, "the adapter has no effect");
    for batch in [24, 1] {
        let d = diff(&want, &run(open(), Some(adapter.clone()), batch));
        assert!(d < 2e-3, "batch {batch}: {d}");
    }
}

/// Qwen3.5 files as llama.cpp's converter writes them: `ssm_a = -exp(A_log)`, value heads
/// tiled over the key heads, `[qkv | z]` and `[beta | alpha]` fused.
#[test]
fn qwen35_matches_transformers() {
    for f in ["qwen35_dense2.gguf", "qwen35_dense4.gguf", "qwen35_moe4.gguf"] {
        check(f, 2e-3);
    }
}

/// Every model in the directory `RIE_PARITY` (made by `scripts/hf_parity/all_archs.py`
/// with llama.cpp's converter) against its transformers logits.
#[test]
#[ignore = "needs RIE_PARITY"]
fn converted_models_match_transformers() {
    let dir = std::env::var("RIE_PARITY").expect("RIE_PARITY");
    let mut files: Vec<String> = std::fs::read_dir(dir).unwrap().map(|e| e.unwrap().path().display().to_string()).collect();
    files.retain(|f| f.ends_with(".gguf"));
    files.sort();
    let bad: Vec<&String> = files.iter().filter(|f| std::panic::catch_unwind(|| check_path(f, 2e-3)).is_err()).collect();
    println!("{} models, failing: {bad:?}", files.len());
    assert!(!files.is_empty() && bad.is_empty());
}
