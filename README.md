# RIE — Rust Inference Engine for phones

A from-scratch LLM inference engine in Rust, in the spirit of llama.cpp, built to get the
most out of **phone CPUs and GPUs**. It runs standard **GGUF** models (the files you'd use
with llama.cpp / Ollama / LM Studio) on Android, iOS, Linux, macOS and Windows.

```
rie run  -m qwen2.5-1.5b-instruct-q4_0.gguf --chat -p "Why is the sky blue?"
rie chat -m Llama-3.2-3B-Instruct-Q4_K_M.gguf
rie bench -m gemma-3-1b-it-Q4_0.gguf            # llama-bench style pp/tg numbers
rie bench --synthetic qwen3-1.7b --wtype Q4_0   # no download needed: random weights, real shapes
rie device                                      # SoC clusters, SIMD features, GPUs
```

## What makes it fast on phones

| Problem on phones | What RIE does |
|---|---|
| Matrix multiplies dominate, and phones have int8 dot-product hardware | Weights stay in their ggml block format; activations are quantized to int8 on the fly. Inner loops use **`SDOT`** (Armv8.2 dotprod) and **`SMMLA`** (Armv8.6 i8mm, 2×2 register tiles), detected **at runtime**, so one binary runs the best kernels on every phone, with plain-NEON and scalar fallbacks. |
| Mixed core types (big.LITTLE / DynamIQ) | Reads `/sys` cluster frequencies, `cpu_capacity` and MIDR registers (Cortex-A5xx/A7xx/X-series, Oryon, …), uses **only performance cores** by default, **pins** worker threads to them, and hands out work **dynamically** so faster cores do more of it. Sets QoS *user-interactive* on iOS. |
| Hundreds of small parallel regions per token | Custom fork/join pool: workers spin briefly between jobs (sub-µs hand-off) and then sleep on a condvar, so idle phones don't burn battery. Q/K/V and gate/up matmuls each run in a single parallel region. |
| Prompt processing (prefill) is compute-bound | Batched forward pass: each weight block is unpacked once and reused for 4 tokens (dotprod/AVX2/SSSE3) or for 8 tokens in 2-row `SMMLA` tiles (i8mm, every int8 format except Q4_1/Q5_1). |
| Prompts want every core, generation does not | Prompts run on all cores (phones: performance cores). For generation the engine times the first tokens and settles on the fastest thread count for this model and machine. `-t N` fixes both. |
| Laptops without a GPU run 2- and 3-bit files | IQ1/IQ2/IQ3/Q3_K weights are **repacked losslessly** at load into 4-bit table codes that one byte shuffle decodes (`--repack auto`: only if the copy fits in half of the available RAM). Otherwise the original blocks run on SIMD kernels. |
| Limited RAM, apps get killed | Zero-copy **mmap** of the GGUF file (the OS can page weights in and out), optional `mlock`, **f16, 8-bit or 4-bit TurboQuant KV cache**, **ring-buffer KV for sliding-window layers** (Gemma 2/3 keep only `window + batch` positions there), and **layer streaming** (`--stream`) for models larger than free RAM. |
| Long contexts eat RAM and bandwidth | **TurboQuant KV cache** (`--kv turbo4`, [details](docs/turboquant.md)): values are rotated by a random Hadamard transform, centred and stored as 4-bit Lloyd–Max codes; keys stay 8-bit. The cache is 2.5× smaller than f16, perplexity +3.6% on Qwen2.5-0.5B, and 14% faster at a 3k context. Attention never decompresses the cache (int8 byte-shuffle kernels: NEON `tbl`, AVX2 `pshufb`). |
| Big models | `rie quantize` (F32/F16 → 4-bit) and `rie moefy` (dense → mixture of experts with a calibrated router: only the top-k experts run per token). |
| MoE models larger than RAM (laptops too) | **Expert streaming** (`--stream-experts`, after [TokenWing](https://github.com/runmyai/tokenwing)): routed experts are read from the SSD with direct reads (`FILE_FLAG_NO_BUFFERING` / `O_DIRECT`) into a RAM expert cache sized from free RAM, the next two layers' experts are predicted and read ahead, demand reads go first, eviction by decayed use counts, and prompts run layer by layer in large batches. Bit-identical results. `rie autotune -m MODEL` prints the flags for the machine. Works on Windows, Linux, macOS and Android; see [docs/expert-streaming.md](docs/expert-streaming.md), which also walks through Qwen4-35B-A3B on a 32 GB Windows laptop. |
| Chat apps re-send the whole conversation | **Prompt-prefix reuse**: only tokens after the longest prefix shared with the previous request are evaluated. |
| GPUs vary widely (Adreno, Mali, Xclipse, PowerVR, Apple) | `rie-gpu` runs the **entire forward pass in portable WGSL** via wgpu (Vulkan on Android, Metal on iOS). No f16 or subgroup extensions needed; weights are uploaded once and only the logits come back to the CPU. |

### SoCs it accounts for

Snapdragon 8 Elite / 8 Elite Gen 5 (Oryon), 8 Gen 3/2/1, 7-series · Dimensity 9400/9300/9200/9000,
8000-series · Tensor G2–G5 · Exynos 2400/2500 · Apple A15–A19 · older Cortex-A53/A55/A7x devices.
Cores are classified from frequency, `cpu_capacity` and micro-architecture. For example, on
Snapdragon 8 Gen 3 it picks X4 + 5×A720 (6 threads) and skips the A520s; on Tensor G4 it picks
X4 + 3×A720; on 8 Elite all 8 Oryon cores. These cases are covered by unit tests.

On **Windows** laptops and desktops, `rie device` reads the P-cores and E-cores of Intel hybrid
CPUs (e.g. Core i5-1345U: 2 P + 8 E) and counts one thread per physical core; `--stream` and
`--stream-experts` use `PrefetchVirtualMemory`/`VirtualUnlock` and unbuffered reads there.

## Supported models

| Architecture (`general.architecture`) | Models |
|---|---|
| `llama`, `mistral` | Llama 2, **Llama 3.1/3.2**, Mistral 7B, SmolLM/SmolLM2, TinyLlama, DeepSeek-R1-Distill-Llama |
| `qwen2` | **Qwen2.5** 0.5B–7B, Qwen2.5-Coder, DeepSeek-R1-Distill-Qwen |
| `qwen3` | **Qwen3** 0.6B–8B dense |
| `phi3` | Phi-3/3.5-mini, **Phi-4-mini** (fused QKV, partial rotary) |
| `gemma`, `gemma2`, `gemma3` | Gemma 2B/7B, Gemma 2 2B/9B (soft-capping, SWA), **Gemma 3 1B/4B** text (SWA 5:1, dual RoPE base) |
| `granite` | IBM Granite 3.x dense |
| `qwen3moe` | **Qwen3-30B-A3B** and other Qwen3 mixture-of-experts models (CPU backend) |
| `qwen2moe` | Qwen1.5-MoE / Qwen2-MoE (shared expert, CPU backend) |
| `llama` + `*_exps` tensors | Mixtral-style MoE (CPU backend) |
| `qwen35`, `qwen35moe` | Qwen3.5 dense and MoE hybrids (Gated DeltaNet + gated attention, CPU backend) |
| `qwen4exp` | **Qwen4-35B-A3B** text, Qwen3.8-Flash-Next (CPU backend; see below) |
| `gpt-oss` | **gpt-oss-20b** (MXFP4 experts, attention sinks, YaRN, CPU backend) |
| `muse-glimmer` | **Muse Glimmer 1.5** text (3:1 sliding RoPE / global NoPE layers, gated attention, CPU backend) |
| `inkling2`, `inkling2_loop` | **Inkling 2 Mini** / Small text and the Loop variants (NVFP4 experts, CPU backend; see below) |

**Qwen4** (`qwen4exp`, as llama.cpp writes it) runs its full text model: Gated DeltaNet layers
with llama.cpp's tiled value heads, gated attention with **QSA sparse attention** (each query
reads the best `top_k / compress_ratio` pooled key blocks plus its own unfinished block, which is
exactly dense attention until a context of about `top_k` tokens), **hyper-connections** (4
residual streams mixed by a low-rank gate before every block; the last mixer is the output norm),
**PLE n-gram hash embeddings** (rows read straight from the memory-mapped table; FP8 tables
supported), interleaved M-RoPE sections for text positions, and the gated shared-expert MoE.
Merged tensors written by current converters (`attn_qkv_gate`, `ssm_beta_alpha`,
`hc_*_down_inject`, `ffn_gate_up_exps`) load as they are. The MTP drafter block and the vision
tower are skipped (no speculative decoding, text only). `tests/qwen4exp.rs` checks every token
against an independent implementation of llama.cpp's `qwen4exp` graph.

**gpt-oss** and **Muse Glimmer** are checked against Hugging Face `transformers` itself:
`scripts/hf_parity/` builds tiny random models with the official modeling code, writes them as
GGUF with llama.cpp's conversion rules, and `tests/hf_parity.rs` compares every token's logits
(`cargo run --release -p rie-core --example logits_check -- FILE.gguf` checks any such file).
gpt-oss uses the Harmony chat format (answers go to the `final` channel).

**Inkling 2** runs its own forward pass (`model/inkling.rs`): a hidden-state conditioned
relative-position bias with per-query sinks in place of RoPE, clipped Q/K, log-scaled
positions on the full-attention layers, static and input-dependent short convolutions,
attention over depth across blocks of layers, and a sigmoid-routed MoE with a softcapped
SwiGLU. The Loop variant runs its core layers several times, mixing gated messages from the
previous pass into each layer's inputs. Its KV cache is f32, and its convolution state, like
DeltaNet's, means a changed prompt prefix is evaluated again from the start.

**Quantizations:** F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K
(so Q4_K_M, Q5_K_M, Q6_K and Q8_0 files all work), IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S,
IQ4_NL and IQ4_XS (so IQ2_M, IQ3_M and Unsloth's UD-IQ files), plus F8_E4M3 tables, MXFP4 and NVFP4 (generic path). On ARM every int8 format
has SIMD kernels; on x86 all but Q4_1 and Q5_1 have AVX2 kernels (Q8_0, Q4_0, Q4_K and Q6_K also SSSE3 kernels for pre-AVX2 CPUs).

### Measured on an Apple M4 (4 P + 6 E cores, 16 GB, CPU only)

Tokens per second, prompt / generation, best of two or more runs of `rie bench`, default threads:

| Model | Before | Now |
|---|---|---|
| Qwen3-4B IQ2_M | not supported | 128 / 32 (`--repack off`: 78 / 13) |
| Qwen2.5-1.5B shape, Q3_K | 3 / 3 | 339 / 77 |
| Qwen2.5-1.5B shape, Q2_K | 4 / 4 | 301 / 77 |
| Qwen2.5-1.5B shape, Q4_K | 116 / 68 | 293 / 81 |
| Qwen2.5-1.5B shape, Q5_K | 80 / 58 | 280 / 69 |
| Qwen2.5-1.5B shape, Q6_K | 125 / 52 | 314 / 65 |
| SmolLM2-360M Q4_K_M | 252 / 169 | 941 / 190 |

llama.cpp (build 8960, CPU only) reaches 72 / 14 on the same IQ2_M file with its best thread count.

**Tokenizers:** SentencePiece-BPE (`llama`) and byte-level BPE (`gpt2`) with the Llama-3,
Qwen2, Qwen3.5/Qwen4, GPT-2, SmolLM and GPT-4o pre-tokenizers. **Chat templates:** Llama 3, ChatML (Qwen,
SmolLM), Gemma, Phi-3, Mistral, Granite, Harmony (gpt-oss), all auto-detected.

### Picking a model for a phone

| Phone RAM | Good choices (instruct, GGUF) |
|---|---|
| 6–8 GB | Qwen3-0.6B/1.7B, Llama-3.2-1B, Gemma-3-1B, SmolLM2-1.7B |
| 12 GB | Llama-3.2-3B, Qwen3-4B, Phi-4-mini, Gemma-3-4B (text) |
| 16–24 GB | Qwen3-8B, Llama-3.1-8B (Q4); Qwen3-30B-A3B (Q3_K/Q4_K, ~3B active parameters per token, so it generates at roughly 3B-model speed) |

On ARM CPUs, **Q4_0** is usually the fastest format (cheapest to unpack, plus i8mm tiles).
**Q4_K_M** gives better quality at about the same size.

## Tool calling, agents and on-device learning

`rie-server` is an OpenAI-compatible server and a drop-in for `llama-server`, built for tool
harnesses such as the stitaP tool harness:

- **Grammar-constrained tool calls:** small models can't emit broken JSON, unknown tools or
  wrong argument names.
- **Online reinforcement learning:** a mixture of low-rank *correction experts* with a
  learned router sits on the output layer. It learns from `/v1/feedback`,
  `/v1/corrections` and, with `--auto-reward`, from tool errors the harness sends back.
- **Memory on the phone** (`--memory DIR`): every request, action and tool result is
  recorded in a compact journal with a TurboQuant 4-bit index. Relevant observations are
  recalled into the context automatically, or through a built-in `recall_memory` tool the
  server runs itself. The weakest observations are forgotten when the store fills up.
- **Tool knowledge:** tool definitions are harvested from every request. Each tool's
  failures (*limitations*) and the arguments that worked (*expectations*) are learned from
  the results and kept as Markdown cards (`DIR/tools/NAME.md`, hand-editable) that are
  shown to the model. `--tool-recall K` offers only the K tools most relevant to the request.
- **Ask the phone** (`POST /v1/ask`, `--headless-tools FILE`): runs every relevant
  headless tool (Termux:API phone data, scripts, local HTTP services) in parallel, with
  model-filled, schema-valid arguments. The results are rendered as one categorized
  answer page in a fixed style: HTML, a JSON spec for native views, and Markdown. See
  [docs/ask-the-phone.md](docs/ask-the-phone.md).
- **Phones:** included in the static ARM64 build, so it runs in Termux next to the agent.

See [docs/tool-harness.md](docs/tool-harness.md).

## MeMo: a fine-tuned model as the memory

[MeMo](https://arxiv.org/abs/2605.15156) answers questions about a document collection
from a small model fine-tuned on it (the *memory model*), questioned by a larger
*Executive* model in three stages: grounding, entity identification, and answer seeking
followed by a final synthesis. The budgets and temperatures are the paper's. Both models run locally:

```sh
rie memo -m Qwen4-35B-A3B-Q4_K_M.gguf --stream-experts -c 8192 --memory memo-1.5b-Q8_0.gguf
rie-server -m EXECUTIVE.gguf --memo-model MEMORY.gguf   # POST /v1/memo {"question": …}
```

See [docs/memo.md](docs/memo.md).

## Indian languages and speech

- **Measured:** Telugu costs 8.7–14.8× more tokens than the same English text on common
  tokenizers, against Sarvam's reported 1.4–2.1 tokens/word for Sarvam-1. `rie tokstats`
  measures any model, so you can choose a model before deploying.
- **Correct handling of Indian scripts:**
  - NFC normalization before tokenizing;
  - exact round-trip, and streaming that never splits a letter;
  - UTF-8-safe constrained tool calls;
  - Indic-aware word splitting for memory and tool selection;
  - a Telugu/Hindi lexicon for picking tools described in English.
- **Telugu and Hindi answer pages** with Indian digit grouping.
- **Speech:** numbers, currency (₹, lakh, crore), percentages and times are spoken as
  Telugu or Hindi words. Text goes to the voice sentence by sentence while the reply
  streams, through Android's system TTS or any local engine (`--tts`),
  `/v1/audio/speech` and `/v1/speech/prepare`.

See [docs/indian-languages.md](docs/indian-languages.md).

## Repository layout

```
crates/rie-core   engine: GGUF, quant formats, SIMD kernels, thread pool, SoC topology,
                  transformer, tokenizers, sampler, chat templates, Engine API
crates/rie-gpu    wgpu backend: WGSL kernels for the full forward pass
crates/rie-cli    `rie` command-line tool
crates/rie-ffi    C ABI (include/rie.h), Android JNI → librie.so / librie.a
crates/rie-server OpenAI/llama-server-compatible server: constrained tool calls, online RL
bindings/android  Kotlin wrapper (ai.rie.RieEngine) + example Activity
bindings/ios      Swift package (RieEngine) over the C API
scripts/          build-android.sh, build-ios.sh
```

## Google Colab

[`notebooks/rie_colab.ipynb`](notebooks/rie_colab.ipynb) builds the engine on a Colab
runtime, downloads a real GGUF model from Hugging Face, runs the compatibility check
([`scripts/colab_check.sh`](scripts/colab_check.sh): build, tests, speed, generation,
Telugu, server, optional GPU) and shows a PASS/FAIL report. See [docs/colab.md](docs/colab.md).

## Building

```bash
cargo build --release                      # CPU-only CLI: target/release/rie
cargo build --release --features gpu -p rie-cli   # + Vulkan/Metal backend (--gpu flag)
```

### Android

```bash
cargo install cargo-ndk
rustup target add aarch64-linux-android x86_64-linux-android
scripts/build-android.sh            # or --gpu; copies librie.so into bindings/android/rie
# Benchmark directly on a phone:
adb push target/aarch64-linux-android/release/rie model.gguf /data/local/tmp/
adb shell /data/local/tmp/rie bench -m /data/local/tmp/model.gguf
adb shell /data/local/tmp/rie device
```

In an app:

```kotlin
val engine = RieEngine.load(modelFile.path)          // threads = performance cores, pinned
engine.chat(listOf(RieEngine.ChatMessage("user", "Hi!"))) { piece -> show(piece); true }
```

### Benchmark your phone (no NDK, no app)

Download the `rie-android-arm64-static` artifact from the latest CI run, or build it
yourself with `scripts/build-android-static.sh`. Then, with the phone connected over USB
debugging:

```bash
scripts/phone-bench.sh                      # synthetic Qwen2.5-0.5B / Llama-3.2-1B / Qwen3-1.7B shapes
scripts/phone-bench.sh my-model.gguf        # plus your own GGUF files
PRESETS="llama-3.2-3b qwen3-4b" WTYPES=Q4_0 THREADS="auto 4 6 8" scripts/phone-bench.sh
```

It prints a markdown report: SoC and core clusters, prompt and generation tok/s across
thread counts, the i8mm vs. dotprod vs. NEON kernel tiers, and the 8-bit KV cache. Set
`ADB=local` to run it inside Termux on the phone itself.

### iOS

```bash
scripts/build-ios.sh                # on macOS; produces bindings/ios/build/RIE.xcframework
```

Then add `bindings/ios` as a Swift package:

```swift
let engine = try RieEngine(modelPath: path)
try engine.chat([.init(role: .user, content: "Hi!")]) { piece in print(piece, terminator: ""); return true }
```

### C / C++

See [`crates/rie-ffi/include/rie.h`](crates/rie-ffi/include/rie.h) and the smoke test
[`crates/rie-ffi/tests/c_api.c`](crates/rie-ffi/tests/c_api.c).

### Rust

```rust
use rie_core::{Engine, EngineConfig, GenerateParams, chat::{Message, Role}};
let mut engine = Engine::load("model.gguf", EngineConfig::default())?;
engine.chat(&[Message::new(Role::User, "Hello")], &GenerateParams::default(), |t| { print!("{t}"); true })?;
```

## Tuning knobs

| Option | Default | Notes |
|---|---|---|
| `--threads` / `n_threads` | all cores for prompts, tuned for generation | Fixes the count for both. `--threads-batch` sets prompts alone. |
| `--repack auto\|on\|off` | auto | Low-bit weights in RAM as 4-bit table codes: same results, faster, about 4.75 bits per weight of extra memory |
| `--repeat-layers A-B` | off | Run a block of layers twice per token. `rie layers -m MODEL -f TEXT` searches for blocks that help. None did on SmolLM2-360M or Qwen3-4B: an apparent 1.8% gain became a 0.4–2.8% loss on longer texts |
| `--ctx` | 4096 | KV memory = 2 × layers × kv_heads × head_dim × ctx × 2 bytes |
| `--batch` | 64 | Prompt chunk size; larger is faster prefill but uses more scratch memory |
| `--kv q8_0` | f16 | 8-bit KV cache: ~47% less KV memory (logits within ~2% of f16) |
| `--kv turbo4` | f16 | 8-bit keys + TurboQuant 4-bit values: ~61% less KV memory, +3.6% perplexity, faster at long contexts (GPU backend: uses q8_0). `turbo4-kv` (both 4-bit, 74% less) is experimental: measure your model first |
| `--stream` | off | Stream layers from flash: run models bigger than free RAM (speed then bound by flash reads) |
| `--no-pin` | pinning on | Disable if the OS restricts affinity |
| `RIE_DISABLE=i8mm,dotprod,neon,avx2,ssse3,simd` | — | Force slower kernels (A/B testing, debugging) |

## Correctness testing

* **Kernels:** every quant type × SIMD path is checked against scalar dequantize-then-dot
  references (`tests/kernels.rs`).
* **Whole model:** the optimized forward pass is compared logit-by-logit with an
  independent, naive f32 transformer written straight from the model math
  (`tests/model.rs`). This covers all 8 architectures, batched prefill vs. token-by-token
  decode, sliding-window ring buffers, tied embeddings, and 1–4 threads. The F16/F32 models
  agree to about 0.05%.
* **ARM:** the same tests run under QEMU in CI for three CPU tiers: i8mm+dotprod, dotprod
  only, and a baseline Cortex-A53.
* **GPU:** `rie-gpu` is compared with the CPU backend on Mesa lavapipe (software Vulkan)
  in CI. F16 models agree to about 1e-6.

```bash
cargo test --workspace
cargo test -p rie-core --target aarch64-unknown-linux-gnu   # needs qemu-user + aarch64 gcc
```

## Status and limitations

* All correctness checks so far ran under emulation (QEMU for ARM, lavapipe for the GPU).
  **Performance has not yet been measured on physical phones.** `rie bench` and
  `rie bench --synthetic <preset>` exist to do that.
* The GPU matmul kernels are portable but not yet tuned per vendor (no subgroup or
  cooperative-matrix paths). On many phones the CPU path will be as fast as the GPU or
  faster for token generation, which is limited by memory bandwidth. The GPU mainly helps
  prefill and frees up the CPU. On the GPU, formats other than F16/Q8_0/Q4_0/Q4_K/Q6_K are
  converted to Q8_0 at load time.
* MoE models run on the CPU backend only (the GPU backend reports them as unsupported, and
  the C/Kotlin/Swift API falls back to the CPU). Each token is routed to its top-k experts,
  and during prompt processing tokens are grouped by expert.
* Not supported yet: gpt-oss and DeepSeek-style MoE, vision/audio towers, YaRN beyond the
  trained context, TQ* quantizations, Hadamard-folded (`prism.hadamard`) files, speculative decoding including
  Qwen4's MTP drafter, SME2 kernels (Armv9.2: Dimensity 9500, 8 Elite Gen 5, Apple M4/A19).
* When the context fills up during generation, the oldest half of the conversation (after
  `n_keep` tokens) is dropped and the rest is re-evaluated, so generation continues
  (`GenerateParams::context_shift`, on by default). The 8-bit KV cache works on both the CPU
  and GPU backends; the 4-bit TurboQuant cache is CPU-only so far.
* `rie moefy` is exact when all experts are used. With fewer experts, quality depends on
  how sparse the model's activations are, so check it with `rie perplexity`, and plan a
  short fine-tune when the loss is too high. Converting to MoE saves compute and weight
  reads per token, **not storage**: every expert stays in the file. MoEfied files use a
  RIE-specific gating key and are not interchangeable with llama.cpp.

## License

MIT OR Apache-2.0
