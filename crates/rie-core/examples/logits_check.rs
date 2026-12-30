//! Compare the CPU backend's logits with reference logits from another implementation
//! (e.g. Hugging Face transformers on a tiny random model, see `scripts/hf_parity/`).
//!
//! `logits_check MODEL.gguf` reads `MODEL.gguf.tokens` (i32) and `MODEL.gguf.logits`
//! (f32, one row of `n_vocab` per token) and prints the worst relative error per token,
//! for one batch, token by token, and in batches of 5. Exits non-zero above `--tol`.

use rie_core::gguf::GgufFile;
use rie_core::model::{cpu::CpuBackend, Backend, Model};
use rie_core::threadpool::{PoolConfig, ThreadPool};
use std::sync::Arc;
use std::time::Duration;

fn read<T: Copy>(path: &str, f: impl Fn([u8; 4]) -> T) -> Vec<T> {
    std::fs::read(path).unwrap_or_else(|e| panic!("{path}: {e}")).chunks_exact(4).map(|c| f(c.try_into().unwrap())).collect()
}

fn rel(a: &[f32], b: &[f32]) -> f32 {
    let scale = b.iter().fold(0.0f32, |m, v| m.max(v.abs())).max(1e-6);
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max) / scale
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let path = &args[1];
    let tol: f32 = args.iter().position(|a| a == "--tol").map(|i| args[i + 1].parse().unwrap()).unwrap_or(1e-3);
    let tokens: Vec<u32> = read(&format!("{path}.tokens"), |b| i32::from_le_bytes(b) as u32);
    let want = read(&format!("{path}.logits"), f32::from_le_bytes);
    let model = Arc::new(Model::load(Arc::new(GgufFile::open(path).unwrap())).unwrap());
    let nv = model.cfg.n_vocab;
    let n = tokens.len();
    assert_eq!(want.len(), n * nv, "reference logits do not match {n} tokens x {nv}");
    let pool = Arc::new(ThreadPool::new(PoolConfig { n_threads: 4, cores: vec![], spin: Duration::from_micros(20) }));
    let mut worst = 0.0f32;
    for (label, batch) in [("one batch", n), ("token by token", 1), ("batches of 5", 5)] {
        let mut be = CpuBackend::new(model.clone(), pool.clone(), n + 8, batch);
        let mut got = vec![0.0; n * nv];
        let mut pos = 0;
        while pos < n {
            let end = (pos + batch).min(n);
            be.forward(&tokens[pos..end], pos, true, &mut got[pos * nv..end * nv]).unwrap();
            pos = end;
        }
        let errs: Vec<f32> = (0..n).map(|t| rel(&got[t * nv..(t + 1) * nv], &want[t * nv..(t + 1) * nv])).collect();
        let m = errs.iter().cloned().fold(0.0, f32::max);
        let argmax = |v: &[f32]| v.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
        let agree = (0..n).filter(|&t| argmax(&got[t * nv..(t + 1) * nv]) == argmax(&want[t * nv..(t + 1) * nv])).count();
        println!("{label:>15}: max rel err {m:.2e}, top-1 agrees on {agree}/{n} tokens");
        worst = worst.max(m);
    }
    if worst > tol {
        eprintln!("FAIL: {worst:.2e} > {tol:.0e}");
        std::process::exit(1);
    }
}
