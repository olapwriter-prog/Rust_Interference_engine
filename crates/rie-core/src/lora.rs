//! LoRA adapter (`adapter.gguf`) and LoRA-MoE bundle (`router.json` + `experts/*/adapter.gguf`)
//! loader and forward application (`ENGINE_LORA.md`).
//!
//! Each adapted projection adds `s * B * (A * x)` after bias, where `s = alpha / r`,
//! `A` is `[r x n_in]`, and `B` is `[n_out x r]` in `Weight` row-major form.

use crate::error::{bail, Error, Result};
use crate::gguf::GgufFile;
use crate::kernels::dot_f32;
use crate::tensor::Weight;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

#[derive(Clone)]
pub struct LoraPair {
    pub a: Weight,
    pub b: Weight,
    pub rank: usize,
}

impl LoraPair {
    /// Materialize `scale * B * A` in `[n_out x n_in]` row-major `f32` order.
    pub fn matmul_delta(&self, scale: f32) -> Vec<f32> {
        let (r, n_in, n_out) = (self.rank, self.a.cols, self.b.rows);
        let mut a = vec![0.0f32; r * n_in];
        for k in 0..r {
            self.a.dequant_row(k, &mut a[k * n_in..(k + 1) * n_in]);
        }
        let mut b_row = vec![0.0f32; r];
        let mut out = vec![0.0f32; n_out * n_in];
        for o in 0..n_out {
            self.b.dequant_row(o, &mut b_row);
            let dst = &mut out[o * n_in..(o + 1) * n_in];
            for k in 0..r {
                let c = scale * b_row[k];
                if c != 0.0 {
                    let arow = &a[k * n_in..(k + 1) * n_in];
                    dst.iter_mut().zip(arow).for_each(|(d, &av)| *d += c * av);
                }
            }
        }
        out
    }
}

#[derive(Default, Clone)]
pub struct ExpertLora {
    pub gate: Option<LoraPair>,
    pub up: Option<LoraPair>,
    pub down: Option<LoraPair>,
}

#[derive(Default, Clone)]
pub struct LayerLora {
    pub attn_q: Option<LoraPair>,
    pub attn_k: Option<LoraPair>,
    pub attn_v: Option<LoraPair>,
    pub attn_output: Option<LoraPair>,
    pub ffn_gate: Option<LoraPair>,
    pub ffn_up: Option<LoraPair>,
    pub ffn_down: Option<LoraPair>,
    pub ffn_gate_shexp: Option<LoraPair>,
    pub ffn_up_shexp: Option<LoraPair>,
    pub ffn_down_shexp: Option<LoraPair>,
    pub experts: Vec<ExpertLora>,
    pub in_proj_qkv: Option<LoraPair>,
    pub in_proj_z: Option<LoraPair>,
    pub ssm_out: Option<LoraPair>,
}

pub struct LoraAdapter {
    pub layers: Vec<LayerLora>,
    pub scale: f32,
    pub alpha: f32,
    pub rank: usize,
    _gguf: Arc<GgufFile>,
}

fn load_pair(g: &GgufFile, prefix: &str) -> Result<Option<LoraPair>> {
    let na = format!("{prefix}.weight.lora_a");
    let nb = format!("{prefix}.weight.lora_b");
    let (Some(ta), Some(tb)) = (g.tensor(&na), g.tensor(&nb)) else {
        return Ok(None);
    };
    let a = unsafe { Weight::from_raw(ta.ty, ta.n_rows(), ta.row_len(), g.tensor_data(ta)) };
    let b = unsafe { Weight::from_raw(tb.ty, tb.n_rows(), tb.row_len(), g.tensor_data(tb)) };
    if a.rows != b.cols {
        bail!(Format, "{na} rank {} != {nb} cols {}", a.rows, b.cols);
    }
    let rank = a.rows;
    Ok(Some(LoraPair { a, b, rank }))
}

#[derive(Clone, Debug, PartialEq)]
pub struct LoraCandidateScore {
    pub group: String,
    pub expert: Option<String>,
    pub similarity: f32,
}

#[derive(Clone, Debug, PartialEq)]
pub struct LayerLoraTrace {
    pub layer: usize,
    pub projections: Vec<&'static str>,
    pub active_experts: Vec<usize>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct LoraEngagementTrace {
    pub mode: &'static str,
    pub selected_expert: Option<String>,
    pub selected_group: Option<String>,
    pub similarity: f32,
    pub used_fallback: bool,
    pub rank: usize,
    pub alpha: f32,
    pub scale: f32,
    pub adapted_layers: Vec<LayerLoraTrace>,
    pub candidate_scores: Vec<LoraCandidateScore>,
}

impl LayerLora {
    /// Non-empty projection names adapted on this transformer block.
    pub fn adapted_projections(&self) -> Vec<&'static str> {
        let mut out = Vec::new();
        for (name, present) in [
            ("attn_q", self.attn_q.is_some()),
            ("attn_k", self.attn_k.is_some()),
            ("attn_v", self.attn_v.is_some()),
            ("attn_output", self.attn_output.is_some()),
            ("ffn_gate", self.ffn_gate.is_some()),
            ("ffn_up", self.ffn_up.is_some()),
            ("ffn_down", self.ffn_down.is_some()),
            ("ffn_gate_shexp", self.ffn_gate_shexp.is_some()),
            ("ffn_up_shexp", self.ffn_up_shexp.is_some()),
            ("ffn_down_shexp", self.ffn_down_shexp.is_some()),
            ("attn_qkv", self.in_proj_qkv.is_some()),
            ("attn_gate", self.in_proj_z.is_some()),
            ("ssm_out", self.ssm_out.is_some()),
        ] {
            if present {
                out.push(name);
            }
        }
        if !self.active_expert_ids().is_empty() {
            out.push("ffn_exps");
        }
        out
    }

    /// Native MoE expert indices inside this layer that carry LoRA adapters.
    pub fn active_expert_ids(&self) -> Vec<usize> {
        self.experts
            .iter()
            .enumerate()
            .filter_map(|(idx, e)| (e.gate.is_some() || e.up.is_some() || e.down.is_some()).then_some(idx))
            .collect()
    }
}

impl LoraAdapter {
    /// Per-layer trace listing every adapted block and projection in this `adapter.gguf`.
    pub fn layer_traces(&self) -> Vec<LayerLoraTrace> {
        self.layers
            .iter()
            .enumerate()
            .filter_map(|(layer, ll)| {
                let projections = ll.adapted_projections();
                if projections.is_empty() {
                    None
                } else {
                    Some(LayerLoraTrace { layer, projections, active_experts: ll.active_expert_ids() })
                }
            })
            .collect()
    }

    /// Load a llama.cpp-compatible LoRA GGUF (`adapter.gguf`).
    pub fn load(path: impl AsRef<Path>, n_layer: usize) -> Result<Self> {
        let path = path.as_ref();
        let file = if path.is_dir() { path.join("adapter.gguf") } else { path.to_path_buf() };
        let g = Arc::new(GgufFile::open(&file)?);
        let alpha = g.get_f32("adapter.lora.alpha").unwrap_or(16.0);
        let mut layers = Vec::with_capacity(n_layer);
        let mut rank = 0usize;
        let prefix = "blk.";
        for il in 0..n_layer {
            let layer_pat = format!("{prefix}{il}.");
            let mut max_ex: Option<usize> = None;
            for t in &g.tensors {
                if let Some(rest) = t.name.strip_prefix(&layer_pat) {
                    for stem in ["ffn_gate_exps.", "ffn_up_exps.", "ffn_down_exps.", "ffn_gate.", "ffn_up.", "ffn_down."] {
                        if let Some(tail) = rest.strip_prefix(stem) {
                            if let Some((idx_s, _)) = tail.split_once('.') {
                                if let Ok(idx) = idx_s.parse::<usize>() {
                                    max_ex = Some(max_ex.map_or(idx, |m| m.max(idx)));
                                }
                            }
                        }
                    }
                }
            }
            let p = |m: &str| load_pair(&g, &format!("blk.{il}.{m}"));
            let mut experts = Vec::new();
            if let Some(mx) = max_ex {
                experts.reserve(mx + 1);
                for ex in 0..=mx {
                    let eg = p(&format!("ffn_gate_exps.{ex}"))?.or(p(&format!("ffn_gate.{ex}"))?);
                    let eu = p(&format!("ffn_up_exps.{ex}"))?.or(p(&format!("ffn_up.{ex}"))?);
                    let ed = p(&format!("ffn_down_exps.{ex}"))?.or(p(&format!("ffn_down.{ex}"))?);
                    for pair in [&eg, &eu, &ed].into_iter().flatten() {
                        if rank == 0 {
                            rank = pair.rank;
                        }
                    }
                    experts.push(ExpertLora { gate: eg, up: eu, down: ed });
                }
            }
            let ll = LayerLora {
                attn_q: p("attn_q")?,
                attn_k: p("attn_k")?,
                attn_v: p("attn_v")?,
                attn_output: p("attn_output")?,
                ffn_gate: p("ffn_gate")?,
                ffn_up: p("ffn_up")?,
                ffn_down: p("ffn_down")?,
                ffn_gate_shexp: p("ffn_gate_shexp")?,
                ffn_up_shexp: p("ffn_up_shexp")?,
                ffn_down_shexp: p("ffn_down_shexp")?,
                experts,
                in_proj_qkv: p("attn_qkv")?,
                in_proj_z: p("attn_gate")?,
                ssm_out: p("ssm_out")?,
            };
            for pair in [
                &ll.attn_q,
                &ll.attn_k,
                &ll.attn_v,
                &ll.attn_output,
                &ll.ffn_gate,
                &ll.ffn_up,
                &ll.ffn_down,
                &ll.ffn_gate_shexp,
                &ll.ffn_up_shexp,
                &ll.ffn_down_shexp,
                &ll.in_proj_qkv,
                &ll.in_proj_z,
                &ll.ssm_out,
            ]
            .into_iter()
            .flatten()
            {
                if rank == 0 {
                    rank = pair.rank;
                }
            }
            layers.push(ll);
        }
        if rank == 0 {
            return Err(Error::Format(format!("{}: no LoRA tensors found", file.display())));
        }
        Ok(LoraAdapter { layers, scale: alpha / rank as f32, alpha, rank, _gguf: g })
    }

    /// Add `s * B * (A * x)` into `out` (`n_tok * n_out`) for `x` (`n_tok * n_in`).
    pub fn apply(&self, pair: Option<&LoraPair>, x: &[f32], n_tok: usize, out: &mut [f32]) {
        let Some(p) = pair else { return };
        let (r, n_in, n_out) = (p.rank, p.a.cols, p.b.rows);
        debug_assert!(x.len() >= n_tok * n_in);
        debug_assert!(out.len() >= n_tok * n_out);
        let s = self.alpha / r as f32;
        let mut h = vec![0.0f32; r];
        let mut a_row = vec![0.0f32; n_in];
        let mut b_row = vec![0.0f32; r];
        for t in 0..n_tok {
            let xt = &x[t * n_in..(t + 1) * n_in];
            for k in 0..r {
                p.a.dequant_row(k, &mut a_row);
                h[k] = dot_f32(&a_row, xt);
            }
            let yt = &mut out[t * n_out..(t + 1) * n_out];
            for (o, yv) in yt.iter_mut().enumerate() {
                p.b.dequant_row(o, &mut b_row);
                *yv += s * dot_f32(&b_row, &h);
            }
        }
    }
}

/// SplitMix64 finalizer matching `Rust_Trainer::moe::mix64` and `ENGINE_LORA.md` §6.
#[inline]
pub fn mix64(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[derive(Clone, Debug)]
pub struct LoraRouter {
    pub feature: String,
    pub dim: usize,
    pub idf: Vec<f32>,
    pub centroids: Vec<Vec<f32>>,
    pub names: Vec<String>,
    pub experts: Vec<Option<String>>,
    pub fallback: Option<String>,
    pub min_similarity: f32,
}

#[derive(Clone, Debug, PartialEq)]
pub struct LoraRoute {
    pub group: Option<usize>,
    pub similarity: f32,
    pub expert: Option<String>,
}

impl LoraRouter {
    pub fn from_json_str(src: &str) -> Result<Self> {
        let root = json_mini::parse(src).map_err(Error::Format)?;
        let json_mini::Val::Obj(map) = root else {
            bail!(Format, "router.json root must be an object");
        };
        let get = |k: &str| map.iter().find(|(kk, _)| kk == k).map(|(_, v)| v);
        let feature = match get("feature") {
            Some(json_mini::Val::Str(s)) => s.clone(),
            _ => bail!(Format, "router.json missing 'feature'"),
        };
        if feature != "tfidf_hash_v1" {
            bail!(Unsupported, "unsupported LoRA router feature '{feature}'");
        }
        let dim = match get("dim") {
            Some(json_mini::Val::Num(v)) if *v >= 1.0 => *v as usize,
            _ => bail!(Format, "router.json missing valid 'dim'"),
        };
        let min_similarity = match get("min_similarity") {
            Some(json_mini::Val::Num(v)) => *v as f32,
            _ => 0.1,
        };
        let fallback = match get("fallback") {
            Some(json_mini::Val::Str(s)) => Some(s.clone()),
            _ => None,
        };
        let idf = match get("idf") {
            Some(json_mini::Val::Arr(arr)) => json_mini::to_f32_vec(arr)?,
            _ => bail!(Format, "router.json missing 'idf' array"),
        };
        if idf.len() != dim {
            bail!(Format, "router.json idf length {} != dim {dim}", idf.len());
        }
        let centroids = match get("centroids") {
            Some(json_mini::Val::Arr(arr)) => arr
                .iter()
                .map(|c| match c {
                    json_mini::Val::Arr(v) => {
                        let fv = json_mini::to_f32_vec(v)?;
                        if fv.len() != dim {
                            bail!(Format, "router.json centroid length {} != dim {dim}", fv.len());
                        }
                        Ok(fv)
                    }
                    _ => bail!(Format, "router.json centroid must be an array"),
                })
                .collect::<Result<Vec<_>>>()?,
            _ => bail!(Format, "router.json missing 'centroids'"),
        };
        let names = match get("names") {
            Some(json_mini::Val::Arr(arr)) => arr
                .iter()
                .map(|v| match v {
                    json_mini::Val::Str(s) => Ok(s.clone()),
                    _ => bail!(Format, "router.json name must be a string"),
                })
                .collect::<Result<Vec<_>>>()?,
            None => (0..centroids.len()).map(|i| format!("c{i}")).collect(),
            _ => bail!(Format, "router.json 'names' must be an array"),
        };
        let experts = match get("experts") {
            Some(json_mini::Val::Arr(arr)) => arr
                .iter()
                .map(|v| match v {
                    json_mini::Val::Str(s) => Ok(Some(s.clone())),
                    json_mini::Val::Null => Ok(None),
                    _ => bail!(Format, "router.json expert entries must be string or null"),
                })
                .collect::<Result<Vec<_>>>()?,
            _ => bail!(Format, "router.json missing 'experts'"),
        };
        if experts.len() != centroids.len() {
            bail!(Format, "router.json experts len {} != centroids len {}", experts.len(), centroids.len());
        }
        Ok(LoraRouter { feature, dim, idf, centroids, names, experts, fallback, min_similarity })
    }

    pub fn features(&self, prompt: &[u32]) -> Vec<f32> {
        let mut counts: BTreeMap<usize, u32> = BTreeMap::new();
        for &t in prompt {
            *counts.entry((mix64(t as u64) % self.dim as u64) as usize).or_default() += 1;
        }
        for w in prompt.windows(2) {
            let key = (1u64 << 63) | ((w[0] as u64) << 32) | (w[1] as u64);
            *counts.entry((mix64(key) % self.dim as u64) as usize).or_default() += 1;
        }
        let mut v = vec![0.0f32; self.dim];
        let mut norm2 = 0.0f32;
        for (b, c) in counts {
            let val = (1.0 + (c as f32).ln()) * self.idf[b];
            v[b] = val;
            norm2 += val * val;
        }
        let n = norm2.sqrt();
        if n > 0.0 {
            v.iter_mut().for_each(|x| *x /= n);
        }
        v
    }

    pub fn route(&self, prompt: &[u32]) -> LoraRoute {
        self.route_scored(prompt).0
    }

    /// Route `prompt` and return both the chosen expert and sorted similarity scores for all candidates.
    pub fn route_scored(&self, prompt: &[u32]) -> (LoraRoute, Vec<LoraCandidateScore>) {
        let u = self.features(prompt);
        let mut best = (None, f32::NEG_INFINITY);
        let mut scores = Vec::with_capacity(self.centroids.len());
        for (i, c) in self.centroids.iter().enumerate() {
            let s = dot_f32(&u, c);
            if s > best.1 {
                best = (Some(i), s);
            }
            scores.push(LoraCandidateScore {
                group: self.names.get(i).cloned().unwrap_or_else(|| format!("c{i}")),
                expert: self.experts[i].clone(),
                similarity: s,
            });
        }
        scores.sort_by(|a, b| b.similarity.total_cmp(&a.similarity));
        let route = match best.0 {
            Some(i) if best.1 >= self.min_similarity => {
                LoraRoute { group: Some(i), similarity: best.1, expert: self.experts[i].clone().or_else(|| self.fallback.clone()) }
            }
            _ => LoraRoute { group: None, similarity: best.1, expert: self.fallback.clone() },
        };
        (route, scores)
    }

    pub fn used_experts(&self) -> Vec<String> {
        let mut v: Vec<String> = self.experts.iter().flatten().cloned().collect();
        v.extend(self.fallback.clone());
        v.sort();
        v.dedup();
        v
    }
}

/// Routed LoRA-MoE bundle (`<dir>/router.json` + `<dir>/experts/<name>/adapter.gguf`).
pub struct LoraBundle {
    pub router: LoraRouter,
    pub adapters: BTreeMap<String, Arc<LoraAdapter>>,
}

impl LoraBundle {
    pub fn load(dir: impl AsRef<Path>, n_layer: usize) -> Result<Self> {
        let dir = dir.as_ref();
        let rpath = dir.join("router.json");
        let text = std::fs::read_to_string(&rpath)?;
        let router = LoraRouter::from_json_str(&text)?;
        let mut adapters = BTreeMap::new();
        for name in router.used_experts() {
            let apath = dir.join("experts").join(&name).join("adapter.gguf");
            adapters.insert(name, Arc::new(LoraAdapter::load(&apath, n_layer)?));
        }
        Ok(LoraBundle { router, adapters })
    }

    /// Select the expert name and loaded adapter for a prompt token sequence.
    pub fn route_adapter(&self, prompt: &[u32]) -> (Option<String>, Option<Arc<LoraAdapter>>) {
        let (r, _, adapter) = self.route_adapter_scored(prompt);
        (r.expert, adapter)
    }

    /// Select the expert and return the full candidate score trace for cross-verification.
    pub fn route_adapter_scored(&self, prompt: &[u32]) -> (LoraRoute, Vec<LoraCandidateScore>, Option<Arc<LoraAdapter>>) {
        let (r, scores) = self.router.route_scored(prompt);
        let adapter = r.expert.as_deref().and_then(|name| self.adapters.get(name).cloned());
        (r, scores, adapter)
    }

    /// Layer-by-layer ledger for every expert loaded inside this bundle.
    pub fn summary_ledger(&self) -> BTreeMap<String, Vec<LayerLoraTrace>> {
        self.adapters.iter().map(|(name, adapter)| (name.clone(), adapter.layer_traces())).collect()
    }
}

/// Either a single `adapter.gguf` or a `router.json`-routed LoRA-MoE bundle.
#[derive(Clone)]
pub enum LoraSelection {
    Single(Arc<LoraAdapter>),
    Bundle(Arc<LoraBundle>),
}

impl LoraSelection {
    pub fn load(path: impl AsRef<Path>, n_layer: usize) -> Result<Self> {
        let p = path.as_ref();
        if p.is_dir() && p.join("router.json").exists() {
            Ok(LoraSelection::Bundle(Arc::new(LoraBundle::load(p, n_layer)?)))
        } else {
            Ok(LoraSelection::Single(Arc::new(LoraAdapter::load(p, n_layer)?)))
        }
    }
}

/// Resolve `<stem>.adapters/ACTIVE` next to a GGUF model path if present and non-empty.
/// Returns the bundle directory if `router.json` is present, otherwise `<id>/adapter.gguf`.
pub fn active_adapter_path(model_path: &Path) -> Option<PathBuf> {
    let dir = model_path.with_extension("adapters");
    let active = dir.join("ACTIVE");
    let id = std::fs::read_to_string(active).ok()?;
    let id = id.trim();
    if id.is_empty() {
        return None;
    }
    let entry = dir.join(id);
    if entry.join("router.json").exists() {
        return Some(entry);
    }
    let cand = entry.join("adapter.gguf");
    cand.exists().then_some(cand)
}

mod json_mini {
    use crate::error::{Error, Result};

    #[allow(dead_code)]
    pub enum Val {
        Null,
        Bool(bool),
        Num(f64),
        Str(String),
        Arr(Vec<Val>),
        Obj(Vec<(String, Val)>),
    }

    pub fn to_f32_vec(arr: &[Val]) -> Result<Vec<f32>> {
        arr.iter()
            .map(|v| match v {
                Val::Num(n) => Ok(*n as f32),
                _ => Err(Error::Format("expected number array in router.json".into())),
            })
            .collect()
    }

    struct P<'a> {
        b: &'a [u8],
        i: usize,
    }
    impl<'a> P<'a> {
        fn ws(&mut self) {
            while self.i < self.b.len() && self.b[self.i].is_ascii_whitespace() {
                self.i += 1;
            }
        }
        fn peek(&mut self) -> std::result::Result<u8, String> {
            self.ws();
            self.b.get(self.i).copied().ok_or_else(|| "unexpected EOF in json".into())
        }
        fn expect(&mut self, ch: u8) -> std::result::Result<(), String> {
            let got = self.peek()?;
            if got != ch {
                return Err(format!("expected '{}' at byte {}", ch as char, self.i));
            }
            self.i += 1;
            Ok(())
        }
        fn str(&mut self) -> std::result::Result<String, String> {
            self.expect(b'"')?;
            let mut out = String::new();
            while self.i < self.b.len() {
                let c = self.b[self.i];
                self.i += 1;
                if c == b'"' {
                    return Ok(out);
                }
                if c == b'\\' {
                    let esc = *self.b.get(self.i).ok_or_else(|| "unterminated escape".to_string())?;
                    self.i += 1;
                    match esc {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' if self.i + 4 <= self.b.len() => {
                            let hex = std::str::from_utf8(&self.b[self.i..self.i + 4]).map_err(|e| e.to_string())?;
                            let cp = u32::from_str_radix(hex, 16).map_err(|e| e.to_string())?;
                            self.i += 4;
                            if let Some(ch) = char::from_u32(cp) {
                                out.push(ch);
                            }
                        }
                        _ => out.push(esc as char),
                    }
                } else {
                    out.push(c as char);
                }
            }
            Err("unterminated string in json".into())
        }
        fn val(&mut self) -> std::result::Result<Val, String> {
            match self.peek()? {
                b'{' => {
                    self.i += 1;
                    let mut entries = Vec::new();
                    if self.peek()? == b'}' {
                        self.i += 1;
                        return Ok(Val::Obj(entries));
                    }
                    loop {
                        let k = self.str()?;
                        self.expect(b':')?;
                        let v = self.val()?;
                        entries.push((k, v));
                        match self.peek()? {
                            b',' => self.i += 1,
                            b'}' => {
                                self.i += 1;
                                break;
                            }
                            other => return Err(format!("unexpected '{}' in object", other as char)),
                        }
                    }
                    Ok(Val::Obj(entries))
                }
                b'[' => {
                    self.i += 1;
                    let mut items = Vec::new();
                    if self.peek()? == b']' {
                        self.i += 1;
                        return Ok(Val::Arr(items));
                    }
                    loop {
                        items.push(self.val()?);
                        match self.peek()? {
                            b',' => self.i += 1,
                            b']' => {
                                self.i += 1;
                                break;
                            }
                            other => return Err(format!("unexpected '{}' in array", other as char)),
                        }
                    }
                    Ok(Val::Arr(items))
                }
                b'"' => Ok(Val::Str(self.str()?)),
                b't' if self.b[self.i..].starts_with(b"true") => {
                    self.i += 4;
                    Ok(Val::Bool(true))
                }
                b'f' if self.b[self.i..].starts_with(b"false") => {
                    self.i += 5;
                    Ok(Val::Bool(false))
                }
                b'n' if self.b[self.i..].starts_with(b"null") => {
                    self.i += 4;
                    Ok(Val::Null)
                }
                _ => {
                    let s = self.i;
                    while self.i < self.b.len() && matches!(self.b[self.i], b'0'..=b'9' | b'-' | b'+' | b'.' | b'e' | b'E') {
                        self.i += 1;
                    }
                    let txt = std::str::from_utf8(&self.b[s..self.i]).map_err(|e| e.to_string())?;
                    let num: f64 = txt.parse().map_err(|e: std::num::ParseFloatError| e.to_string())?;
                    Ok(Val::Num(num))
                }
            }
        }
    }

    pub fn parse(src: &str) -> std::result::Result<Val, String> {
        P { b: src.as_bytes(), i: 0 }.val()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::writer::GgufWriter;
    use crate::gguf::Value;
    use crate::quant::GgmlType;

    #[test]
    fn lora_gguf_load_apply_and_active_resolution() {
        let dir = std::env::temp_dir().join(format!("rie-lora-unit-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("foo.adapters/v1")).unwrap();
        let model_path = dir.join("foo.gguf");
        std::fs::write(&model_path, b"dummy").unwrap();
        std::fs::write(dir.join("foo.adapters/ACTIVE"), "v1\n").unwrap();

        let (n_in, n_out, r) = (4usize, 3usize, 2usize);
        let a = [1.0f32, 0.0, -1.0, 2.0, 0.5, 1.5, 0.0, -0.5]; // r x n_in
        let b = [2.0f32, -1.0, 0.5, 1.0, -0.5, 0.25]; // n_out x r
        let mut w = GgufWriter::new();
        w.kv("adapter.lora.alpha", Value::F32(4.0)); // scale = 4/2 = 2.0
        w.tensor("blk.0.attn_q.weight.lora_a", &[n_in as u64, r as u64], GgmlType::F32, a.iter().flat_map(|v| v.to_le_bytes()).collect());
        w.tensor("blk.0.attn_q.weight.lora_b", &[r as u64, n_out as u64], GgmlType::F32, b.iter().flat_map(|v| v.to_le_bytes()).collect());
        let apath = dir.join("foo.adapters/v1/adapter.gguf");
        std::fs::write(&apath, w.to_bytes()).unwrap();

        assert_eq!(active_adapter_path(&model_path).as_deref(), Some(apath.as_path()));
        let adapter = LoraAdapter::load(&apath, 2).unwrap();
        assert_eq!(adapter.rank, r);
        assert_eq!(adapter.scale, 2.0);
        assert!(adapter.layers[0].attn_q.is_some());
        assert!(adapter.layers[1].attn_q.is_none());

        let x = [1.0f32, 2.0, 3.0, 4.0];
        let mut out = [10.0f32, 20.0, 30.0];
        adapter.apply(adapter.layers[0].attn_q.as_ref(), &x, 1, &mut out);
        // h = A x = [1*1 + 0 - 3 + 8, 0.5 + 3 + 0 - 2] = [6.0, 1.5]
        // s*B*h = 2 * [2*6 - 1.5, 0.5*6 + 1.5, -0.5*6 + 0.25*1.5] = [21.0, 9.0, -5.25]
        for (got, exp) in out.iter().zip([31.0f32, 29.0, 24.75]) {
            assert!((got - exp).abs() < 1e-5, "{got} vs {exp}");
        }
        let delta = adapter.layers[0].attn_q.as_ref().unwrap().matmul_delta(adapter.scale);
        assert_eq!(delta.len(), n_out * n_in);
        let dot_ref: f32 = delta[0..n_in].iter().zip(&x).map(|(u, v)| u * v).sum();
        assert!((dot_ref - 21.0).abs() < 1e-5);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn lora_bundle_router_and_active_dir() {
        let dir = std::env::temp_dir().join(format!("rie-lora-bundle-unit-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let bundle = dir.join("m.adapters/b1");
        std::fs::create_dir_all(bundle.join("experts/xql")).unwrap();
        std::fs::create_dir_all(bundle.join("experts/general")).unwrap();
        std::fs::write(dir.join("m.gguf"), b"x").unwrap();
        std::fs::write(dir.join("m.adapters/ACTIVE"), "b1\n").unwrap();

        let mk = |p: &Path, val: f32| {
            let mut w = GgufWriter::new();
            w.kv("adapter.lora.alpha", Value::F32(2.0));
            w.tensor("blk.0.ffn_gate.weight.lora_a", &[2, 1], GgmlType::F32, [1.0f32, 0.0].iter().flat_map(|v| v.to_le_bytes()).collect());
            w.tensor("blk.0.ffn_gate.weight.lora_b", &[1, 2], GgmlType::F32, [val, val].iter().flat_map(|v| v.to_le_bytes()).collect());
            std::fs::write(p, w.to_bytes()).unwrap();
        };
        mk(&bundle.join("experts/xql/adapter.gguf"), 3.0);
        mk(&bundle.join("experts/general/adapter.gguf"), 0.5);

        let dim = 256usize;
        let prompt_xql = [10u32, 20, 30];
        let tmp_r = LoraRouter {
            feature: "tfidf_hash_v1".into(),
            dim,
            idf: vec![1.0; dim],
            centroids: vec![],
            names: vec![],
            experts: vec![],
            fallback: None,
            min_similarity: 0.5,
        };
        let c_xql = tmp_r.features(&prompt_xql);
        let c_str = c_xql.iter().map(|v| format!("{v:.6}")).collect::<Vec<_>>().join(",");
        let json = format!(
            "{{\"feature\":\"tfidf_hash_v1\",\"dim\":{dim},\"min_similarity\":0.5,\"fallback\":\"general\",\"names\":[\"xql\"],\"experts\":[\"xql\"],\"idf\":[{idf}],\"centroids\":[[{c_str}]]}}",
            idf = vec!["1.0"; dim].join(",")
        );
        std::fs::write(bundle.join("router.json"), json).unwrap();

        assert_eq!(active_adapter_path(&dir.join("m.gguf")).as_deref(), Some(bundle.as_path()));
        let sel = LoraSelection::load(&bundle, 1).unwrap();
        let LoraSelection::Bundle(b) = sel else { panic!("expected bundle") };
        assert_eq!(b.route_adapter(&prompt_xql).0.as_deref(), Some("xql"));
        assert_eq!(b.route_adapter(&[99, 100, 101]).0.as_deref(), Some("general"));
        let (route, scores, ad) = b.route_adapter_scored(&prompt_xql);
        assert_eq!(route.expert.as_deref(), Some("xql"));
        assert_eq!(scores.len(), 1);
        assert_eq!(scores[0].group, "xql");
        assert!(scores[0].similarity > 0.99);
        let traces = ad.expect("adapter").layer_traces();
        assert_eq!(traces.len(), 1);
        assert_eq!(traces[0].layer, 0);
        assert_eq!(traces[0].projections, vec!["ffn_gate"]);
        let ledger = b.summary_ledger();
        assert!(ledger.contains_key("xql") && ledger.contains_key("general"));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
