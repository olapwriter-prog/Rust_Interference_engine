//! Expert streaming (TokenWing-style RAM expert cache fed by direct reads) must give
//! exactly the same logits as reading the experts through the memory map, whatever the
//! cache size: it only decides where the bytes come from.

mod common;
use common::*;
use rie_core::engine::{load_model_from, Engine};
use rie_core::gguf::GgufFile;
use rie_core::model::cpu::CpuBackend;
use rie_core::model::Backend;
use rie_core::stream::StreamConfig;
use rie_core::testing::SyntheticSpec;
use rie_core::threadpool::{PoolConfig, ThreadPool};
use std::sync::Arc;
use std::time::Duration;

fn pool() -> Arc<ThreadPool> {
    Arc::new(ThreadPool::new(PoolConfig { n_threads: 2, cores: vec![], spin: Duration::from_micros(20) }))
}

fn write_model(spec: &SyntheticSpec, tag: &str) -> std::path::PathBuf {
    let path = std::env::temp_dir().join(format!("rie-stream-{tag}-{}.gguf", std::process::id()));
    std::fs::write(&path, spec.build()).unwrap();
    path
}

/// Logits of every token: prompt chunks of `batch`, then token-by-token decoding.
fn run(be: &mut CpuBackend, tokens: &[u32], prompt: usize, batch: usize, nv: usize) -> Vec<f32> {
    let mut all = Vec::new();
    let mut l = vec![0.0; batch * nv];
    let mut pos = 0;
    while pos < prompt {
        let end = (pos + batch).min(prompt);
        be.forward(&tokens[pos..end], pos, true, &mut l).unwrap();
        all.extend_from_slice(&l[..(end - pos) * nv]);
        pos = end;
    }
    for (p, &t) in tokens.iter().enumerate().skip(prompt) {
        be.forward(&[t], p, false, &mut l).unwrap();
        all.extend_from_slice(&l[..nv]);
    }
    all
}

fn check(spec: SyntheticSpec, tag: &str, cfg: StreamConfig, also_layer_stream: bool) -> rie_core::stream::StreamStats {
    let path = write_model(&spec, tag);
    let g = Arc::new(GgufFile::open_streaming(&path).unwrap());
    let (model, _) = load_model_from(g).unwrap();
    let nv = spec.n_vocab;
    let tokens: Vec<u32> = (0..40u32).map(|i| (i * 53 + 7) % nv as u32).collect();

    let mut plain = CpuBackend::new(model.clone(), pool(), 64, 16);
    let want = run(&mut plain, &tokens, 24, 16, nv);

    let mut st = CpuBackend::new(model, pool(), 64, 16);
    st.set_streaming(also_layer_stream);
    st.set_expert_streaming(cfg).unwrap();
    let got = run(&mut st, &tokens, 24, 16, nv);
    let stats = st.stream_stats().unwrap();
    drop(st);
    let _ = std::fs::remove_file(&path);
    assert_eq!(got.len(), want.len());
    for (i, (a, b)) in got.iter().zip(&want).enumerate() {
        assert!(a.to_bits() == b.to_bits(), "{tag}: logit {i} differs: {a} vs {b} ({})", stats.summary());
    }
    stats
}

fn moe_spec(n_expert: usize, wtype: GgmlType) -> SyntheticSpec {
    let mut s = SyntheticSpec::tiny("qwen3moe", wtype);
    s.n_layer = 4;
    s.n_expert = n_expert;
    s.n_expert_used = 2;
    s
}

#[test]
fn tiny_cache_with_constant_eviction_is_exact() {
    // the smallest cache: n_used + io_threads + 2 slots for 32 experts per layer, so
    // nearly every token reads and evicts, and prompts run in windows of experts
    let cfg = StreamConfig { cache_bytes: Some(0), io_threads: 2, lookahead: 2, elastic: false, ..Default::default() };
    let s = check(moe_spec(32, GgmlType::Q4_0), "tiny", cfg.clone(), false);
    assert!(s.demand_reads > 0 && s.prefetch_reads > 0, "{}", s.summary());
    assert_eq!(s.slots, 4 * 6, "{}", s.summary());
    // 4 experts per token: the weighted sum must keep its order (expert id) when the cache
    // computes resident experts first
    let mut spec = moe_spec(32, GgmlType::Q4_0);
    spec.n_expert_used = 4;
    let s = check(spec, "tiny4", cfg, false);
    assert_eq!(s.slots, 4 * 8, "{}", s.summary());
}

#[test]
fn cache_holding_everything_reads_each_expert_once() {
    let cfg = StreamConfig { cache_bytes: Some(1 << 30), io_threads: 3, lookahead: 2, elastic: false, ..Default::default() };
    let s = check(moe_spec(16, GgmlType::Q8_0), "full", cfg, false);
    // every expert has its own slot: nothing is read twice
    assert!(s.demand_reads + s.prefetch_reads <= 4 * 16, "{}", s.summary());
    assert_eq!(s.prefetch_wasted, 0, "{}", s.summary());
}

#[test]
fn no_prefetch_and_layer_streaming_together() {
    let cfg = StreamConfig { cache_bytes: Some(0), io_threads: 1, lookahead: 0, elastic: false, ..Default::default() };
    let s = check(moe_spec(8, GgmlType::F16), "nolook", cfg, true);
    assert_eq!(s.prefetch_reads, 0, "{}", s.summary());
}

#[test]
fn shared_expert_models_stream_exactly() {
    let mut spec = SyntheticSpec::tiny("qwen2moe", GgmlType::Q4_K);
    spec.n_layer = 3;
    spec.n_expert = 12;
    let cfg = StreamConfig { cache_bytes: Some(0), io_threads: 2, lookahead: 2, elastic: true, ..Default::default() };
    check(spec, "shexp", cfg, false);
}

#[test]
fn engine_generation_with_streaming_matches() {
    let spec = moe_spec(16, GgmlType::Q4_0);
    let path = write_model(&spec, "engine");
    let g = Arc::new(GgufFile::open_streaming(&path).unwrap());
    let (model, tok) = load_model_from(g).unwrap();
    let toks: Vec<u32> = (0..20u32).map(|i| (i * 11 + 3) % spec.n_vocab as u32).collect();
    let mut a = Engine::with_backend(model.clone(), tok.clone(), Box::new(CpuBackend::new(model.clone(), pool(), 64, 8)));
    a.eval_tokens(&toks).unwrap();
    let mut be = CpuBackend::new(model.clone(), pool(), 64, 8);
    be.set_expert_streaming(StreamConfig { cache_bytes: Some(0), io_threads: 2, ..Default::default() }).unwrap();
    let mut b = Engine::with_backend(model, tok, Box::new(be));
    b.eval_tokens(&toks).unwrap();
    assert_eq!(a.logits(), b.logits());
    assert!(b.stream_stats().is_some());
    let _ = std::fs::remove_file(&path);
}

#[test]
fn dense_models_refuse_expert_streaming() {
    let spec = SyntheticSpec::tiny("llama", GgmlType::Q4_0);
    let path = write_model(&spec, "dense");
    let g = Arc::new(GgufFile::open_streaming(&path).unwrap());
    let (model, _) = load_model_from(g).unwrap();
    let mut be = CpuBackend::new(model, pool(), 64, 8);
    assert!(be.set_expert_streaming(StreamConfig::default()).is_err());
    let _ = std::fs::remove_file(&path);
}
