# TurboQuant, layer streaming, quantization and MoEfication

## TurboQuant in RIE

[TurboQuant](https://arxiv.org/abs/2504.19874) (Zandieh et al., 2025) quantizes vectors
online, with no calibration:

1. Multiply each vector by a fixed random orthogonal matrix. RIE uses random sign flips
   followed by a normalized Walsh–Hadamard transform over power-of-two blocks (O(d log d),
   no matrix stored).
2. After the rotation every coordinate is close to Gaussian, whatever the input looked
   like: outlier channels (common in RoPE'd keys) are spread over the whole block.
3. So one scalar quantizer, the Lloyd–Max codebook for N(0,1), is near-optimal for every
   coordinate, with a single scale per rotation block.

It is implemented natively in `rie-core/src/turbo.rs`. The [`turbovec`](https://crates.io/crates/turbovec)
crate implements the same idea for vector search, but it needs Rust 1.89 and pulls in
rayon/statrs/rand. It also is a search index, not an attention kernel.

### TurboQuant KV cache (`--kv turbo4`)

Two modes:

| Mode | Keys | Values | Bytes per 128-value head (K+V) | vs f16 |
|---|---|---|---|---|
| f16 | f16 | f16 | 512 | 100% |
| `q8_0` | Q8_0 | Q8_0 | 272 | 53% |
| **`turbo4`** (recommended) | Q8_0 | TurboQuant-4, centred | **202** | **39%** |
| `turbo4-kv` (experimental) | TurboQuant-4, centred | TurboQuant-4, centred | 132 | 26% |

**Why keys stay 8-bit.** Many models put large outliers into keys. Qwen2, for example,
adds a big bias to every key. RoPE then rotates that bias by a different angle at every
position, so it is not constant across the cache. With one 4-bit scale per vector the
outlier sets the scale, and the 4-bit noise swamps the part that differs between tokens.
Values do not carry RoPE and quantize well.

**Centring.** Each layer and KV head subtracts a fixed mean vector μ, taken from the first
batch stored, before quantizing. It is added back exactly. For keys, q·μ is added to every
score; it is the same for all keys of a query, so softmax would ignore it anyway, but adding
it keeps soft-capped models exact. For values, μ is added once per output, because
attention weights sum to one. Tested for exactness with large μ, with and without
soft-capping.

**The attention math stays exact in the rotated domain**, because the rotation is
orthogonal:

* **scores** (`turbo4-kv`): `q·k = (Rq)·(Rk)`. The query is rotated once per head and
  int8-quantized, and keys are scored straight from their 4-bit codes: a byte shuffle
  (`tbl` on NEON, `pshufb` on AVX2) turns codes into int8 codebook values, followed by an
  int8 dot product.
* **values:** `Σ pᵢ vᵢ = Rᵀ Σ pᵢ (R vᵢ)`. The weighted sum is accumulated in the rotated
  domain, then rotated back once per head.

#### Quality on a real model

Qwen2.5-0.5B-Instruct Q4_0, 13,293-token public-domain story, 512-token windows scoring
the second half (llama.cpp's method), identical token ids in both engines:

| KV cache | RIE perplexity | vs f16 | llama.cpp |
|---|---|---|---|
| f16 | 23.654 | — | 23.654 |
| q8_0 | 24.056 | +1.7% | 23.926 (+1.15%) |
| **turbo4** | **24.510** | **+3.6%** | — |
| turbo4-kv | 46.68 | +97% | — |
| turbo4 as first shipped (both 4-bit, no centring) | 576.6 | broken | — |

Random-weight tests could not see this: the first version passed them. The opt-in test
`kv_formats_keep_real_model_perplexity` (`RIE_TEST_MODEL=model.gguf cargo test --release
-p rie-core --test model kv_formats`) now guards it with a real model. Use `turbo4-kv`
only after measuring your model with `rie perplexity --kv turbo4-kv`.

#### Speed

Same model, 3,000-token prompt then 64 generated tokens, 4 threads, x86 cloud VM (AVX2):

| KV cache | prompt tok/s | generation tok/s |
|---|---|---|
| f16 | 108.7 | 21.1 |
| q8_0 | 83.6 | 18.6 |
| **turbo4** | **124.3** | **24.1** |
| turbo4-kv | 122.0 | 23.9 |

`turbo4` is both smaller and faster than f16 at long contexts, because attention reads fewer
bytes per token. Q8_0 is slower here because its value path has no SIMD kernel yet.

### Compressed memory index

`TurboIndex` stores vectors as 2- or 4-bit codes plus one scale. It scores queries with a
per-query byte lookup table and never decompresses the stored vectors. The on-device
memory (see [tool-harness.md](tool-harness.md#memory-and-tool-knowledge)) uses it at 256
dimensions × 4 bits, which is 132 bytes per observation.

## Layer streaming (`--stream`)

Weights are memory-mapped. With `--stream`, while layer *l* runs, layer *l+1* is prefetched
from flash (`MADV_WILLNEED`), and layer *l−1*'s pages are released (`MADV_DONTNEED`). The
pages are re-read transparently next time. Peak weight RSS becomes about two layers plus the
embeddings and the output head, so a model larger than free RAM keeps running instead of
being killed by the low-memory killer. Speed is then bound by flash read bandwidth (UFS 4.0:
~4 GB/s). Without `--stream`, nothing changes.

## 32/16-bit → 4-bit: `rie quantize`

```bash
rie quantize model-f16.gguf model-q4_0.gguf --type Q4_0     # or Q8_0, F16
```

Every weight matrix is re-quantized. The output head (or the tied embedding) is kept at
Q8_0, and norms and biases stay as they are. Example: a Qwen2.5-0.5B-shaped model goes from
992 MB to 350 MB. For the best 4-bit quality (k-quants, importance matrices), llama.cpp's
`llama-quantize` output loads directly.

## Dense → mixture of experts: `rie moefy`

```bash
rie moefy model-q4_0.gguf model-moe.gguf --experts 8 --used 2 --calib sample.txt
```

1. The dense model is run over the calibration text, and every feed-forward input is
   recorded.
2. In each layer, neurons that fire together are clustered into equal-size experts
   (balanced k-means on activation patterns).
3. A router is fitted by ridge regression to predict each expert's activation mass from the
   input. This is a closed-form solve: no back-propagation and no GPU.
4. At run time only the top `--used` experts are evaluated, and they are summed with weight
   1 (GGUF key `rie.expert_gating = "unit"`).

Facts to keep in mind:

* **Exact at `--used = --experts`**: tested.
* **Saves compute and weight reads, not storage.** All experts remain in the file. On the
  synthetic Qwen2.5-0.5B shape, 8 experts with 2 active raised generation from 35.9 to
  58.5 tok/s and prompt speed from 152 to 328 tok/s (x86, 4 threads).
* **Quality depends on activation sparsity.** The report prints, per layer, how much
  activation mass the router keeps on the calibration set. On random weights it is close to
  `used/experts` (no structure to find). Real models are much sparser, especially
  ReLU-family ones. Measure with `rie perplexity` before and after. If the loss is too high,
  use more active experts or fine-tune the converted model briefly (MoEfication papers
  recover most of the quality that way). Training is outside this engine.
* MoEfied files need RIE: llama.cpp would apply softmax gating to them.
