//! `rie` — run GGUF language models on phones and desktops.

use clap::{Args, Parser, Subcommand};
use rie_core::chat::{Message, Role};
use rie_core::cpu::CpuTopology;
use rie_core::engine::{load_model_from, make_pool, Engine, EngineConfig, GenerateParams, Repack};
use rie_core::gguf::GgufFile;
use rie_core::model::cpu::CpuBackend;
use rie_core::quant::GgmlType;
use rie_core::testing::SyntheticSpec;
use rie_core::{CpuFeatures, SamplerParams};
use std::io::{BufRead, Write};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

#[derive(Parser)]
#[command(name = "rie", version, about = "Rust Inference Engine — fast LLM inference on mobile CPUs and GPUs")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Generate text from a prompt.
    Run(RunArgs),
    /// Interactive chat using the model's chat template.
    Chat(ChatArgs),
    /// Answer questions about a document collection the MeMo way (arXiv:2605.15156): the
    /// model given with -m (the Executive) questions a small fine-tuned memory model
    /// (--memory) in three stages, then writes the answer. Reads questions from stdin
    /// when -q is not given.
    Memo(MemoArgs),
    /// Measure prompt-processing and generation speed (llama-bench style).
    Bench(BenchArgs),
    /// Show model metadata.
    Info { model: PathBuf },
    /// Tokenizer efficiency on text files (fertility = tokens per word); works with
    /// vocab-only GGUF files too. Compare models before picking one for a language.
    Tokstats {
        model: PathBuf,
        /// Text files to measure.
        #[arg(required = true)]
        files: Vec<PathBuf>,
    },
    /// Show CPU topology, SIMD features and GPUs.
    Device,
    /// Measure this machine (free RAM, SSD reads, cores) against a model and print the
    /// flags to run it, ending with one JSON line ({"recommended_args": …}).
    Autotune {
        #[arg(short, long)]
        model: PathBuf,
        /// Context window to plan for.
        #[arg(short = 'c', long, default_value_t = 4096)]
        ctx: usize,
        /// Random expert reads for the SSD test.
        #[arg(long, default_value_t = 96)]
        samples: usize,
        /// RAM to leave for other programs, in GB.
        #[arg(long, default_value_t = 1.5)]
        ram_headroom_gb: f64,
    },
    /// Write a synthetic model (random weights, real shapes) to a GGUF file for testing.
    Synth {
        /// Preset name (see `bench --synthetic`) or "tiny-<arch>".
        preset: String,
        #[arg(long, default_value = "Q4_0")]
        wtype: String,
        #[arg(short, long)]
        out: PathBuf,
        /// Training context length to record in the file.
        #[arg(long)]
        ctx: Option<usize>,
        /// Chat template to embed: chatml or llama3 (default: none).
        #[arg(long)]
        chat_template: Option<String>,
    },
    /// Re-quantize a model (e.g. F32/F16 → 4-bit Q4_0 or 8-bit Q8_0).
    Quantize {
        input: PathBuf,
        output: PathBuf,
        /// Target type: Q4_0, Q8_0 or F16.
        #[arg(long = "type", default_value = "Q4_0")]
        ty: String,
    },
    /// Convert a dense model into a mixture of experts (or fuse/pack LoRA experts
    /// `--lora` / bundle dir natively into an MoE GGUF). Measure quality with `perplexity` afterwards.
    Moefy {
        input: PathBuf,
        output: PathBuf,
        /// Experts per layer.
        #[arg(long, default_value_t = 8)]
        experts: usize,
        /// Experts evaluated per token.
        #[arg(long, default_value_t = 2)]
        used: usize,
        /// Calibration text (target-domain sample); without it, a data-free router is used.
        #[arg(long)]
        calib: Option<PathBuf>,
        /// Max calibration tokens.
        #[arg(long, default_value_t = 512)]
        calib_tokens: usize,
        /// Neurons kept in an always-on shared expert (chosen from calibration; the rest become the routed experts).
        #[arg(long, default_value_t = 0)]
        shared: usize,
        #[arg(short, long, default_value_t = 4)]
        threads: usize,
        /// LoRA adapter GGUF(s) or a `router.json` LoRA-MoE bundle directory to pack/merge into MoE.
        #[arg(long)]
        lora: Vec<PathBuf>,
        /// Optional per-expert calibration text files matching `--lora` order.
        #[arg(long)]
        expert_calib: Vec<PathBuf>,
    },
    /// Find layers that predict better when they run twice: scores every candidate on the
    /// first half of a text and checks the best ones on the second half. Small gains are
    /// usually noise: confirm them with `rie perplexity` on other texts.
    Layers {
        #[command(flatten)]
        common: Common,
        #[arg(short, long)]
        file: PathBuf,
        /// 512-token windows per half.
        #[arg(long, default_value_t = 4)]
        windows: usize,
    },
    /// Compute perplexity over a text file.
    Perplexity {
        #[command(flatten)]
        common: Common,
        #[arg(short, long)]
        file: PathBuf,
        #[arg(long, default_value_t = 16)]
        windows: usize,
    },
}

#[derive(Args, Clone)]
struct Common {
    /// Path to a GGUF model.
    #[arg(short, long)]
    model: Option<PathBuf>,
    /// Worker threads for everything (default: all cores for prompts; for generation the
    /// fastest count, found while generating).
    #[arg(short, long)]
    threads: Option<usize>,
    /// Threads for prompt processing only (default: --threads, or all cores).
    #[arg(long)]
    threads_batch: Option<usize>,
    /// Run a block of layers more than once per token, e.g. 12-15 (twice) or 12-15x3.
    /// Slower, and most models get worse: find candidates with `rie layers`.
    #[arg(long, value_parser = parse_repeat)]
    repeat_layers: Option<(usize, usize, usize)>,
    /// Repack low-bit weights (IQ1, IQ2, IQ3, Q3_K) in RAM: faster, same results, but about
    /// 4.75 bits per weight of extra memory. auto (if it fits in half of the free RAM), on, off.
    #[arg(long, default_value = "auto", value_parser = |s: &str| Repack::parse(s).ok_or("use auto, on or off"))]
    repack: Repack,
    /// Context window.
    #[arg(short = 'c', long, default_value_t = 4096)]
    ctx: usize,
    /// Prompt batch size.
    #[arg(short = 'b', long, default_value_t = 64)]
    batch: usize,
    /// Do not pin threads to performance cores.
    #[arg(long)]
    no_pin: bool,
    /// Run on the GPU (Vulkan / Metal) — requires building with `--features gpu`.
    #[arg(long)]
    gpu: bool,
    /// Lock model weights in RAM.
    #[arg(long)]
    mlock: bool,
    /// KV-cache format: f16, q8_0 (~47% less KV memory), turbo4 (8-bit keys + TurboQuant
    /// 4-bit values, ~61% less) or turbo4-kv (both 4-bit, ~74% less, experimental: loses
    /// quality on some models). The GPU backend falls back to q8_0.
    #[arg(long, default_value = "f16")]
    kv: String,
    /// Stream layers from flash: run models larger than free RAM (slower, flash-bound).
    #[arg(long)]
    stream: bool,
    /// MoE models larger than RAM: stream the routed experts from the SSD into a RAM
    /// expert cache with direct reads, predicting the next layers' experts (TokenWing-style).
    /// `rie autotune -m MODEL` suggests the settings for this machine.
    #[arg(long)]
    stream_experts: bool,
    /// RAM for the expert cache in GB (default: free RAM minus --ram-headroom-gb minus
    /// the rest of the model).
    #[arg(long)]
    expert_cache_gb: Option<f64>,
    /// RAM to leave for other programs when sizing the expert cache, in GB.
    #[arg(long, default_value_t = 1.5)]
    ram_headroom_gb: f64,
    /// Threads reading experts from the SSD.
    #[arg(long, default_value_t = 4)]
    io_threads: usize,
    /// MoE layers ahead whose experts are predicted and read early (0 = off).
    #[arg(long, default_value_t = 2)]
    lookahead: usize,
    /// Prompt batch while streaming experts (each expert is read about once per batch).
    #[arg(long, default_value_t = 256)]
    stream_batch: usize,
    /// Optional LoRA adapter GGUF (`adapter.gguf` or directory containing it).
    #[arg(long)]
    lora: Option<PathBuf>,
}

#[derive(Args)]
struct SampleArgs {
    #[arg(long, default_value_t = 0.7)]
    temp: f32,
    #[arg(long, default_value_t = 40)]
    top_k: usize,
    #[arg(long, default_value_t = 0.95)]
    top_p: f32,
    #[arg(long, default_value_t = 0.05)]
    min_p: f32,
    #[arg(long, default_value_t = 1.1)]
    repeat_penalty: f32,
    #[arg(long, default_value_t = 0)]
    seed: u64,
}

impl SampleArgs {
    fn params(&self) -> SamplerParams {
        SamplerParams {
            temperature: self.temp,
            top_k: self.top_k,
            top_p: self.top_p,
            min_p: self.min_p,
            repeat_penalty: self.repeat_penalty,
            seed: if self.seed == 0 {
                std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos() as u64
            } else {
                self.seed
            },
            ..Default::default()
        }
    }
}

#[derive(Args)]
struct RunArgs {
    #[command(flatten)]
    common: Common,
    #[command(flatten)]
    sample: SampleArgs,
    /// Prompt text.
    #[arg(short, long)]
    prompt: String,
    /// Max tokens to generate.
    #[arg(short = 'n', long, default_value_t = 256)]
    n_predict: usize,
    /// Wrap the prompt in the model's chat template as a user message.
    #[arg(long)]
    chat: bool,
    /// Optional system prompt (with --chat).
    #[arg(long)]
    system: Option<String>,
}

#[derive(Args)]
struct ChatArgs {
    #[command(flatten)]
    common: Common,
    #[command(flatten)]
    sample: SampleArgs,
    #[arg(long)]
    system: Option<String>,
    #[arg(short = 'n', long, default_value_t = 1024)]
    n_predict: usize,
    /// Override the chat template (llama3, chatml, gemma, phi3, mistral, granite, raw).
    #[arg(long)]
    template: Option<String>,
}

#[derive(Args)]
struct MemoArgs {
    /// The Executive model and how to run it (-m, --stream-experts, -t, …).
    #[command(flatten)]
    common: Common,
    /// The memory model: a small GGUF fine-tuned on question–answer pairs about your
    /// documents (or a base model plus --memory-lora).
    #[arg(long)]
    memory: PathBuf,
    /// LoRA adapter holding the memory fine-tune.
    #[arg(long)]
    memory_lora: Option<PathBuf>,
    /// Context window of the memory model (each question starts a fresh context).
    #[arg(long, default_value_t = 2048)]
    memory_ctx: usize,
    /// System prompt for the memory model, when it was fine-tuned with one (Qwen2.5's
    /// default system prompt is added automatically for Qwen2.5 chat templates).
    #[arg(long)]
    memory_system: Option<String>,
    /// The question (otherwise questions are read from stdin, one per line).
    #[arg(short, long)]
    question: Option<String>,
    /// Most sub-questions in the grounding stage.
    #[arg(long, default_value_t = 6)]
    max_subquestions: usize,
    /// Executive calls for entity identification (paper: 7).
    #[arg(long, default_value_t = 7)]
    entity_rounds: usize,
    /// Executive calls for answer seeking (paper: 8).
    #[arg(long, default_value_t = 8)]
    seek_rounds: usize,
    /// Most follow-up questions per Executive call.
    #[arg(long, default_value_t = 4)]
    asks_per_round: usize,
    /// Let a thinking Executive (Qwen3.5/Qwen4 templates) reason before each reply;
    /// much slower, and needs a larger --executive-tokens.
    #[arg(long)]
    think: bool,
    /// Token limit of one Executive reply.
    #[arg(long, default_value_t = 768)]
    executive_tokens: usize,
    /// Token limit of one memory answer.
    #[arg(long, default_value_t = 160)]
    memory_tokens: usize,
    /// Print each result as one JSON line on stdout instead of text.
    #[arg(long)]
    json: bool,
    /// Do not print the memory model's answers while working.
    #[arg(long)]
    quiet: bool,
}

#[derive(Args)]
struct BenchArgs {
    #[command(flatten)]
    common: Common,
    /// Benchmark a synthetic model with the shape of a popular model instead of a file.
    /// One of: smollm2-360m, qwen2.5-0.5b, qwen3-0.6b, gemma-3-1b, llama-3.2-1b,
    /// qwen2.5-1.5b, qwen3-1.7b, llama-3.2-3b, qwen3-4b, phi-4-mini.
    #[arg(long)]
    synthetic: Option<String>,
    /// Weight type for --synthetic (Q4_0, Q4_K, Q8_0, F16, …).
    #[arg(long, default_value = "Q4_0")]
    wtype: String,
    /// Prompt tokens.
    #[arg(short = 'p', long, default_value_t = 128)]
    n_prompt: usize,
    /// Generated tokens.
    #[arg(short = 'n', long, default_value_t = 64)]
    n_gen: usize,
    /// Repetitions.
    #[arg(short = 'r', long, default_value_t = 1)]
    reps: usize,
}

fn engine_config(c: &Common) -> EngineConfig {
    EngineConfig {
        n_threads: c.threads,
        n_threads_batch: c.threads_batch,
        repack: c.repack,
        repeat_layers: c.repeat_layers,
        n_ctx: c.ctx,
        n_batch: c.batch,
        pin_threads: !c.no_pin,
        mlock: c.mlock,
        kv_type: rie_core::KvType::parse(&c.kv).unwrap_or_else(|| {
            eprintln!("unknown --kv '{}', using f16", c.kv);
            rie_core::KvType::F16
        }),
        stream_layers: c.stream,
        stream_experts: c.stream_experts.then(|| rie_core::stream::StreamConfig {
            cache_bytes: c.expert_cache_gb.map(|g| (g * 1e9) as u64),
            headroom: (c.ram_headroom_gb * 1e9) as u64,
            io_threads: c.io_threads.max(1),
            lookahead: c.lookahead,
            elastic: c.expert_cache_gb.is_none(),
        }),
        stream_batch: c.stream_batch,
        ..Default::default()
    }
}

fn build_engine(c: &Common, gguf: Arc<GgufFile>) -> Result<Engine, Box<dyn std::error::Error>> {
    let t0 = Instant::now();
    let (mut model, tok) = load_model_from(gguf)?;
    let mut cfg = engine_config(c);
    if c.gpu {
        cfg.repack = Repack::Off;
    }
    cfg.prepare_model(&mut model);
    let n_ctx = cfg.n_ctx.min(model.cfg.ctx_train).max(16);
    let backend: Box<dyn rie_core::Backend> = if c.gpu {
        #[cfg(feature = "gpu")]
        {
            Box::new(rie_gpu::GpuBackend::new(
                model.clone(),
                rie_gpu::GpuConfig { n_ctx, max_batch: c.batch.min(64), kv_q8: cfg.kv_type != rie_core::KvType::F16, ..Default::default() },
            )?)
        }
        #[cfg(not(feature = "gpu"))]
        {
            return Err("this binary was built without GPU support (rebuild with --features gpu)".into());
        }
    } else {
        let mut b = CpuBackend::with_kv_type(model.clone(), make_pool(&cfg), n_ctx, cfg.batch(), cfg.kv_type);
        cfg.apply_streaming(&mut b);
        if cfg.repeat_layers.is_some() {
            b.set_layer_order(&cfg.layer_order(model.layers.len()))?;
        }
        Box::new(b)
    };
    let mut e = Engine::with_backend(model, tok, backend);
    let lora_path = c.lora.clone().or_else(|| c.model.as_deref().and_then(rie_core::lora::active_adapter_path));
    if let Some(lp) = lora_path {
        let sel = rie_core::lora::LoraSelection::load(&lp, e.model.cfg.n_layer)?;
        e.set_lora_selection(Some(sel))?;
    }
    eprintln!(
        "loaded {} ({}, {} layers, {:.2} GB weights, main type {}) in {:.2}s on {}",
        e.model.cfg.name.as_deref().unwrap_or("model"),
        e.model.cfg.arch_name,
        e.model.cfg.n_layer,
        e.model.weight_bytes() as f64 / 1e9,
        e.model.main_type().name(),
        t0.elapsed().as_secs_f64(),
        e.backend_name()
    );
    Ok(e)
}

fn open_model(c: &Common) -> Result<Arc<GgufFile>, Box<dyn std::error::Error>> {
    let path = c.model.as_ref().ok_or("--model is required")?;
    if c.stream || c.stream_experts {
        Ok(Arc::new(GgufFile::open_streaming(path)?))
    } else {
        Ok(Arc::new(GgufFile::open(path)?))
    }
}

fn print_stream_stats(e: &Engine) {
    if let Some(s) = e.stream_stats() {
        eprintln!("[{}]", s.summary());
    }
}

fn print_stats(s: &rie_core::GenerationStats) {
    eprintln!(
        "\n[prompt: {} tok ({} cached) {:.1} tok/s | generation: {} tok {:.1} tok/s | stop: {:?}]",
        s.prompt_tokens,
        s.reused_tokens,
        s.prompt_tps(),
        s.generated_tokens,
        s.gen_tps(),
        s.stop
    );
}

fn main() {
    if let Err(e) = real_main() {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

fn real_main() -> Result<(), Box<dyn std::error::Error>> {
    let cli = Cli::parse();
    match cli.cmd {
        Cmd::Device => {
            let topo = CpuTopology::detect();
            print!("{topo}");
            println!("SIMD: {}  ->  kernels: {}", CpuFeatures::get().describe(), CpuFeatures::get().kernel_name());
            println!("default threads: {}", topo.recommended_threads());
            #[cfg(feature = "gpu")]
            for a in rie_gpu::list_adapters() {
                println!("GPU: {a}");
            }
        }
        Cmd::Autotune { model, ctx, samples, ram_headroom_gb } => autotune(&model, ctx, samples, ram_headroom_gb)?,
        Cmd::Tokstats { model, files } => {
            let g = GgufFile::open(&model)?;
            let tok = rie_core::Tokenizer::from_gguf(&g)?;
            println!(
                "{:<28} {:>7} {:>7} {:>9} {:>11} {:>9} {:>10}",
                "file", "words", "tokens", "fertility", "chars/token", "partial", "round-trip"
            );
            for f in files {
                let text = std::fs::read_to_string(&f)?;
                let s = tok.stats(&text);
                let name = f.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
                println!(
                    "{:<28} {:>7} {:>7} {:>9.2} {:>11.2} {:>8.0}% {:>10}",
                    name,
                    s.words,
                    s.tokens,
                    s.fertility(),
                    s.chars_per_token(),
                    100.0 * s.partial_tokens as f32 / s.tokens.max(1) as f32,
                    if s.round_trip { "ok" } else { "MISMATCH" }
                );
            }
        }
        Cmd::Info { model } => {
            let g = GgufFile::open(&model)?;
            let cfg = rie_core::ModelConfig::from_gguf(&g)?;
            println!("{cfg:#?}");
            println!("GGUF v{}, {} tensors", g.version, g.tensors.len());
            let mut types: Vec<(GgmlType, u64)> = Vec::new();
            for t in &g.tensors {
                match types.iter_mut().find(|(ty, _)| *ty == t.ty) {
                    Some((_, n)) => *n += t.size_bytes,
                    None => types.push((t.ty, t.size_bytes)),
                }
            }
            for (ty, n) in types {
                println!("  {:6} {:8.1} MB", ty.name(), n as f64 / 1e6);
            }
            if let Some(t) = g.get_str("tokenizer.ggml.model") {
                println!("tokenizer: {t} (pre: {})", g.get_str("tokenizer.ggml.pre").unwrap_or("-"));
            }
        }
        Cmd::Run(a) => {
            let mut e = build_engine(&a.common, open_model(&a.common)?)?;
            let params = GenerateParams { max_tokens: a.n_predict, sampler: a.sample.params(), ..Default::default() };
            let mut out = std::io::stdout();
            let cb = |s: &str| {
                print!("{s}");
                let _ = out.flush();
                true
            };
            let stats = if a.chat {
                let mut msgs = Vec::new();
                if let Some(s) = a.system {
                    msgs.push(Message::new(Role::System, s));
                }
                msgs.push(Message::new(Role::User, a.prompt));
                e.chat(&msgs, &params, cb)?
            } else {
                print!("{}", a.prompt);
                e.generate(&a.prompt, &params, cb)?
            };
            println!();
            print_stats(&stats);
            print_stream_stats(&e);
        }
        Cmd::Chat(a) => {
            let mut e = build_engine(&a.common, open_model(&a.common)?)?;
            if let Some(t) = &a.template {
                e.template = rie_core::chat::ChatTemplate::from_name(t).ok_or("unknown template")?;
            }
            eprintln!("chat template: {:?}. Type /reset to clear, /quit to exit.", e.template);
            let params = GenerateParams { max_tokens: a.n_predict, sampler: a.sample.params(), ..Default::default() };
            let mut msgs = Vec::new();
            if let Some(s) = &a.system {
                msgs.push(Message::new(Role::System, s.clone()));
            }
            let stdin = std::io::stdin();
            loop {
                eprint!("\n> ");
                let mut line = String::new();
                if stdin.lock().read_line(&mut line)? == 0 {
                    break;
                }
                let line = line.trim();
                match line {
                    "" => continue,
                    "/quit" | "/exit" => break,
                    "/reset" => {
                        msgs.retain(|m: &Message| m.role == Role::System);
                        e.reset();
                        continue;
                    }
                    _ => {}
                }
                msgs.push(Message::new(Role::User, line));
                let mut reply = String::new();
                let stats = e.chat(&msgs, &params, |s| {
                    print!("{s}");
                    let _ = std::io::stdout().flush();
                    reply.push_str(s);
                    true
                })?;
                msgs.push(Message::new(Role::Assistant, reply));
                print_stats(&stats);
                print_stream_stats(&e);
            }
        }
        Cmd::Memo(a) => memo(a)?,
        Cmd::Bench(a) => {
            let gguf = match &a.synthetic {
                Some(name) => {
                    let wtype = parse_type(&a.wtype)?;
                    let spec = SyntheticSpec::preset(name, wtype)
                        .ok_or_else(|| format!("unknown preset '{name}' (try one of {:?})", SyntheticSpec::PRESETS))?;
                    eprintln!("building synthetic {name} ({:?} weights)…", spec.wtype);
                    Arc::new(GgufFile::from_bytes(spec.build())?)
                }
                None => open_model(&a.common)?,
            };
            let mut e = build_engine(&a.common, gguf)?;
            println!("| model | backend | test | t/s |");
            println!("|---|---|---|---|");
            let name = a.synthetic.clone().unwrap_or_else(|| e.model.cfg.name.clone().unwrap_or_default());
            let (mut pp, mut tg) = (Vec::new(), Vec::new());
            for _ in 0..a.reps.max(1) {
                let r = e.bench(a.n_prompt, a.n_gen)?;
                pp.push(r.prompt_tps);
                tg.push(r.gen_tps);
            }
            let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
            println!("| {name} {} | {} | pp{} | {:.2} |", e.model.main_type().name(), e.backend_name(), a.n_prompt, mean(&pp));
            println!("| {name} {} | {} | tg{} | {:.2} |", e.model.main_type().name(), e.backend_name(), a.n_gen, mean(&tg));
            print_stream_stats(&e);
        }
        Cmd::Synth { preset, wtype, out, ctx, chat_template } => {
            let wtype = parse_type(&wtype)?;
            let spec = match preset.strip_prefix("tiny-") {
                Some(arch) => SyntheticSpec::tiny(arch, wtype),
                None => SyntheticSpec::preset(&preset, wtype).ok_or("unknown preset")?,
            };
            let mut spec = spec;
            if let Some(c) = ctx {
                spec.ctx = c;
            }
            spec.chat_template = chat_template;
            std::fs::write(&out, spec.build())?;
            println!("wrote {}", out.display());
        }
        Cmd::Quantize { input, output, ty } => {
            let target = parse_type(&ty)?;
            let src = GgufFile::open(&input)?;
            let before = std::fs::metadata(&input)?.len();
            let img = rie_core::convert::quantize_model(&src, target)?;
            std::fs::write(&output, &img)?;
            println!("wrote {} ({:.1} MB → {:.1} MB, {})", output.display(), before as f64 / 1e6, img.len() as f64 / 1e6, target.name());
        }
        Cmd::Moefy { input, output, experts, used, calib, calib_tokens, shared, threads, lora, expert_calib } => {
            let g = Arc::new(GgufFile::open(&input)?);
            let need_tok = calib.is_some() || !expert_calib.is_empty();
            let (base_model, tok_opt) = if need_tok || !lora.is_empty() {
                let (m, t) = load_model_from(g.clone())?;
                (Some(m), Some(t))
            } else {
                (None, None)
            };
            let calib_toks = match calib {
                Some(p) => {
                    let tok = tok_opt.as_ref().unwrap();
                    let mut t = tok.encode(&std::fs::read_to_string(p)?, true, false);
                    t.truncate(calib_tokens);
                    Some(t)
                }
                None => None,
            };
            let (img, rep, final_experts) = if !lora.is_empty() {
                let n_layer = base_model.as_ref().unwrap().cfg.n_layer;
                let mut specs = rie_core::convert::load_lora_specs(&lora, n_layer)?;
                for (i, ep) in expert_calib.iter().enumerate() {
                    if let Some(sp) = specs.get_mut(i) {
                        let tok = tok_opt.as_ref().unwrap();
                        let mut t = tok.encode(&std::fs::read_to_string(ep)?, true, false);
                        t.truncate(calib_tokens);
                        sp.calib = Some(t);
                    }
                }
                let final_experts = if specs.len() >= 2 { specs.len() } else { experts };
                let (img, rep) = rie_core::convert::moefy_lora(
                    g,
                    &rie_core::convert::MoefyLoraOptions {
                        specs,
                        n_expert: Some(experts),
                        n_used: used,
                        calib: calib_toks,
                        threads,
                        ..Default::default()
                    },
                )?;
                (img, rep, final_experts)
            } else {
                let opts = rie_core::convert::MoefyOptions {
                    n_expert: experts,
                    n_used: used,
                    calib: calib_toks,
                    threads,
                    shared,
                    calib_cap: calib_tokens.max(8),
                    ..Default::default()
                };
                let (img, rep) = rie_core::convert::moefy(g, &opts)?;
                (img, rep, experts)
            };
            std::fs::write(&output, &img)?;
            for r in &rep {
                match r.routed_mass {
                    Some(m) => println!(
                        "layer {:3}: {final_experts} experts × {} neurons, router keeps {:.1}% of activation mass",
                        r.layer,
                        r.expert_size,
                        100.0 * m
                    ),
                    None => println!("layer {:3}: {final_experts} experts × {} neurons (data-free router)", r.layer, r.expert_size),
                }
            }
            println!("wrote {}: feed-forward compute per token is now {used}/{final_experts} of the experts", output.display());
        }
        Cmd::Layers { common, file, windows } => {
            let mut e = build_engine(&common, open_model(&common)?)?;
            find_repeats(&mut e, &std::fs::read_to_string(file)?, windows)?;
        }
        Cmd::Perplexity { common, file, windows } => {
            let mut e = build_engine(&common, open_model(&common)?)?;
            let text = std::fs::read_to_string(file)?;
            let t0 = Instant::now();
            let ppl = e.perplexity(&text, windows)?;
            println!("perplexity: {ppl:.4} ({:.1}s)", t0.elapsed().as_secs_f64());
        }
    }
    let _ = Duration::ZERO;
    Ok(())
}

/// `A-B` or `A` (run twice), optionally followed by `xN`.
fn parse_repeat(s: &str) -> Result<(usize, usize, usize), String> {
    let (range, times) = s.split_once('x').unwrap_or((s, "2"));
    let (a, b) = range.split_once('-').unwrap_or((range, range));
    match (a.parse(), b.parse(), times.parse()) {
        (Ok(a), Ok(b), Ok(n)) if a <= b && n > 0 => Ok((a, b, n)),
        _ => Err("use FIRST-LAST or FIRST-LASTxTIMES, e.g. 12-15x2".into()),
    }
}

/// Which layers predict better when run twice? (`rie layers`)
fn find_repeats(e: &mut Engine, text: &str, windows: usize) -> Result<(), Box<dyn std::error::Error>> {
    let n = e.model.layers.len();
    let mut mid = text.len() / 2;
    while !text.is_char_boundary(mid) {
        mid += 1;
    }
    let (tune, check) = text.split_at(mid);
    let mut score = |block: Option<(usize, usize)>, text: &str| -> rie_core::Result<f64> {
        let cfg = EngineConfig { repeat_layers: block.map(|(a, b)| (a, b, 2)), ..Default::default() };
        e.set_layer_order(&cfg.layer_order(n))?;
        e.perplexity(text, windows)
    };
    let base = score(None, tune)?;
    println!("perplexity with every layer once: {base:.3}");
    let mut tried: Vec<((usize, usize), f64)> = Vec::new();
    for l in 0..n {
        tried.push(((l, l), score(Some((l, l)), tune)?));
    }
    tried.sort_by(|a, b| a.1.total_cmp(&b.1));
    // grow blocks around the best single layers
    let seeds: Vec<usize> = tried.iter().take(3).map(|t| t.0 .0).collect();
    for l in seeds {
        for len in [2, 4] {
            let a = l.saturating_sub(len / 2);
            let block = (a, (a + len - 1).min(n - 1));
            if !tried.iter().any(|t| t.0 == block) {
                tried.push((block, score(Some(block), tune)?));
            }
        }
    }
    tried.sort_by(|a, b| a.1.total_cmp(&b.1));
    let base_check = score(None, check)?;
    println!("{:>9} {:>10} {:>8} {:>16}", "layers", "first half", "change", "second half");
    let mut best = None;
    for &((a, b), p) in tried.iter().take(3) {
        let c = score(Some((a, b)), check)?;
        println!(
            "{:>9} {p:>10.3} {:>7.1}% {c:>8.3} ({:+.1}%)",
            format!("{a}-{b}"),
            100.0 * (p / base - 1.0),
            100.0 * (c / base_check - 1.0)
        );
        if p < base * 0.97 && c < base_check * 0.97 && best.is_none() {
            best = Some((a, b));
        }
    }
    let worst = tried.last().unwrap();
    println!("worst: {}-{} ({:+.0}%)", worst.0 .0, worst.0 .1, 100.0 * (worst.1 / base - 1.0));
    match best {
        Some((a, b)) => println!("both halves improve: --repeat-layers {a}-{b} may help; confirm with `rie perplexity` on other texts"),
        None => println!("no block improves both halves by 3%: run every layer once"),
    }
    Ok(())
}

fn parse_type(s: &str) -> Result<GgmlType, String> {
    let up = s.to_uppercase();
    for t in [
        GgmlType::F32,
        GgmlType::F16,
        GgmlType::Q4_0,
        GgmlType::Q4_1,
        GgmlType::Q5_0,
        GgmlType::Q8_0,
        GgmlType::Q4_K,
        GgmlType::Q5_K,
        GgmlType::Q6_K,
        GgmlType::Q2_K,
        GgmlType::Q3_K,
        GgmlType::IQ1_S,
        GgmlType::IQ1_M,
        GgmlType::IQ2_XXS,
        GgmlType::IQ2_XS,
        GgmlType::IQ2_S,
        GgmlType::IQ3_XXS,
        GgmlType::IQ3_S,
        GgmlType::IQ4_NL,
        GgmlType::IQ4_XS,
    ] {
        if t.name() == up {
            return Ok(t);
        }
    }
    Err(format!("unsupported weight type {s}"))
}

/// `rie autotune`: what this machine has free, how fast the SSD reads experts, and the
/// flags that follow.
fn memo(a: MemoArgs) -> Result<(), Box<dyn std::error::Error>> {
    use rie_core::memo::{memo_query, LocalModel, MemoConfig, MemoEvent};
    // the memory model first: it is small, and an expert-streaming Executive then sizes
    // its expert cache from the RAM that is left
    let mc = Common {
        model: Some(a.memory.clone()),
        ctx: a.memory_ctx,
        stream: false,
        stream_experts: false,
        gpu: false,
        lora: a.memory_lora.clone(),
        ..a.common.clone()
    };
    let mut mem_engine = build_engine(&mc, open_model(&mc)?)?;
    let mut exec_engine = build_engine(&a.common, open_model(&a.common)?)?;
    let cfg = MemoConfig {
        max_subquestions: a.max_subquestions.max(1),
        entity_rounds: a.entity_rounds,
        seek_rounds: a.seek_rounds,
        asks_per_round: a.asks_per_round.max(1),
        memory_tokens: a.memory_tokens,
        executive_tokens: a.executive_tokens,
        ..Default::default()
    };
    let questions: Box<dyn Iterator<Item = String>> = match &a.question {
        Some(q) => Box::new(std::iter::once(q.clone())),
        None => {
            eprintln!("memo: type a question per line (Ctrl-D to quit)");
            Box::new(std::io::stdin().lock().lines().map_while(Result::ok))
        }
    };
    for q in questions {
        let q = q.trim();
        if q.is_empty() {
            continue;
        }
        let t0 = Instant::now();
        let mut exec = LocalModel::new(&mut exec_engine);
        exec.think = a.think;
        let mut mem = LocalModel::new(&mut mem_engine);
        if a.memory_system.is_some() {
            mem.default_system = a.memory_system.clone();
        }
        let quiet = a.quiet;
        let r = memo_query(&mut exec, &mut mem, q, &cfg, &mut |ev| {
            if quiet {
                return;
            }
            match ev {
                MemoEvent::Step(s) => {
                    eprintln!("  [{}] Q: {}\n  {:>width$}A: {}", s.stage.name(), s.question, "", s.answer, width = s.stage.name().len() + 2)
                }
                MemoEvent::Candidates(c) => eprintln!("  candidates: {}", c.join(" | ")),
                MemoEvent::Entity { name, confirmed } => {
                    eprintln!("  entity: {name} ({})", if *confirmed { "confirmed" } else { "best guess" })
                }
            }
        })?;
        if a.json {
            println!("{}", r.to_json());
        } else {
            println!("{}", r.answer);
        }
        eprintln!("[memo: {} executive calls, {} memory questions, {:.1}s]", r.executive_calls, r.memory_calls, t0.elapsed().as_secs_f64());
        print_stream_stats(&exec_engine);
    }
    Ok(())
}

fn autotune(path: &std::path::Path, ctx: usize, samples: usize, headroom_gb: f64) -> Result<(), Box<dyn std::error::Error>> {
    use rie_core::stream::{expert_bytes, non_expert_bytes};
    use rie_core::sysio::{aligned_span, mem_info, AlignedBuf, DirectFile};
    let gb = |b: u64| b as f64 / 1e9;
    let topo = CpuTopology::detect();
    let threads = topo.recommended_threads();
    let mem = mem_info();
    let g = Arc::new(GgufFile::open_streaming(path)?);
    let (model, _) = load_model_from(g)?;
    let c = &model.cfg;
    let experts = expert_bytes(&model);
    let other = non_expert_bytes(&model);
    let ple = model.ple_table.as_ref().map_or(0, |t| t.size_bytes() as u64);
    let n_attn = c.layer_is_linear.iter().filter(|&&l| !l).count().max(if c.delta.is_some() { 0 } else { c.n_layer });
    let kv = (2 * n_attn * c.kv_dim() * ctx.min(c.ctx_train) * 2) as u64;
    println!(
        "machine: {} | {} cores used by default | SIMD {}",
        topo.soc.as_deref().unwrap_or("CPU"),
        threads,
        CpuFeatures::get().kernel_name()
    );
    match mem {
        Some(m) => println!("RAM: {:.1} GB total, {:.1} GB free", gb(m.total), gb(m.available)),
        None => println!("RAM: unknown on this OS"),
    }
    println!(
        "model: {} ({}), {:.1} GB: {:.1} GB routed experts, {:.1} GB used every token{}, KV cache {:.2} GB at {} tokens",
        c.name.as_deref().unwrap_or("model"),
        c.arch_name,
        gb(model.weight_bytes() as u64),
        gb(experts),
        gb(other),
        if ple > 0 { format!(", {:.1} GB n-gram table (a few rows per token)", gb(ple)) } else { String::new() },
        gb(kv),
        ctx.min(c.ctx_train)
    );

    // SSD: random expert reads, one thread (latency) and four threads (throughput)
    let mut spans: Vec<(u64, u64)> = Vec::new();
    let base = model.gguf.data().as_ptr() as u64;
    for l in &model.layers {
        if let rie_core::model::Ffn::Moe(m) = &l.ffn {
            for e in &m.experts {
                for w in [&e.gate, &e.up, &e.down] {
                    spans.push(aligned_span(w.data().as_ptr() as u64 - base, w.size_bytes() as u64));
                }
            }
        }
    }
    let ssd = if spans.is_empty() {
        None
    } else {
        let mut seed = 0x9E37_79B9u64;
        let mut pick: Vec<(u64, u64)> = (0..samples.max(4))
            .map(|_| {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                spans[(seed % spans.len() as u64) as usize]
            })
            .collect();
        let read = |list: &[(u64, u64)], f: &DirectFile| -> std::io::Result<u64> {
            let mut n = 0u64;
            for &(s, e) in list {
                let buf = AlignedBuf::new((e - s) as usize);
                n += unsafe { f.read_raw(s, buf.as_mut_ptr(), (e - s) as usize)? } as u64;
            }
            Ok(n)
        };
        let f = DirectFile::open(path)?;
        let direct = f.direct;
        let half = pick.len() / 2;
        let t0 = Instant::now();
        let n1 = read(&pick[..half], &f)?;
        let lat = t0.elapsed().as_secs_f64() / half as f64;
        let rest: Vec<(u64, u64)> = pick.split_off(half);
        let t0 = Instant::now();
        let n4: u64 = std::thread::scope(|sc| {
            let hs: Vec<_> = rest
                .chunks(rest.len().div_ceil(4))
                .map(|ch| sc.spawn(move || DirectFile::open(path).and_then(|f| read(ch, &f)).unwrap_or(0)))
                .collect();
            hs.into_iter().map(|h| h.join().unwrap_or(0)).sum()
        });
        let bw = n4 as f64 / t0.elapsed().as_secs_f64();
        println!(
            "SSD: {:.1} ms per expert projection read, {:.2} GB/s with 4 threads ({} reads{})",
            lat * 1e3,
            bw / 1e9,
            if direct { "direct" } else { "cached" },
            if direct { "" } else { ", so these numbers may come from the file cache" }
        );
        let _ = n1;
        Some(bw)
    };

    let headroom = (headroom_gb * 1e9) as u64;
    let free = mem.map(|m| m.available).unwrap_or(0);
    let resident_all = experts + other + kv;
    let mut args = format!("-m {} -t {threads} -c {}", path.display(), ctx.min(c.ctx_train));
    if mem.is_some() && resident_all + headroom < free {
        println!("advice: the whole model fits in free RAM; no streaming needed.");
    } else if experts > 0 {
        let cache = free.saturating_sub(headroom + other + kv);
        let active = experts as f64 * c.n_expert_used as f64 / c.n_expert.max(1) as f64 / 1.0;
        let held = (cache as f64 / experts as f64).min(1.0);
        println!(
            "advice: stream the experts. A {:.1} GB expert cache holds {:.0}% of them; each token uses {:.2} GB of experts.",
            gb(cache),
            held * 100.0,
            active / 1e9
        );
        if let Some(bw) = ssd {
            // misses fall roughly with the share held (routing repeats experts a lot more than
            // uniformly, so this is a pessimistic bound)
            let miss = active * (1.0 - held);
            if miss > 0.0 {
                println!(
                    "       with a cold cache the SSD alone limits decoding to about {:.1} tokens/s; warm caches do better.",
                    bw / miss
                );
            }
        }
        args += &format!(" --stream-experts --expert-cache-gb {:.1} --io-threads 4 --lookahead 2 --stream-batch 256", gb(cache).max(0.5));
    } else {
        println!("advice: the model does not fit in free RAM and has no experts to stream; stream layers (slow).");
        args += " --stream";
    }
    println!("{{\"recommended_args\": \"{}\"}}", args.replace('\\', "\\\\").replace('"', "\\\""));
    Ok(())
}
