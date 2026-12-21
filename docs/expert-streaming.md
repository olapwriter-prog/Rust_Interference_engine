# Expert streaming: MoE models larger than RAM

RIE can run a mixture-of-experts model whose file is larger than the free RAM, by keeping
the routed experts on the SSD and reading the ones each token needs into a RAM cache. The
design follows [TokenWing](https://github.com/runmyai/tokenwing) (MIT, by Run My AI), the
llama.cpp fork that streams experts from NVMe; this is an independent Rust implementation
of its CPU path.

## How it works

* **What streams.** Only the routed experts of the MoE layers. Attention, DeltaNet layers,
  shared experts, routers, hyper-connections, embeddings and the output head stay in the
  memory-mapped file and remain in RAM after the first token. Qwen4's n-gram (PLE) table is
  read a few rows per token straight from the mapping.
* **RAM expert cache.** Each MoE layer gets a pool of slots; a slot holds one expert's gate,
  up and down rows. The slot count comes from free RAM minus a headroom for other programs
  (`--ram-headroom-gb`, default 1.5) minus the rest of the model, or from
  `--expert-cache-gb`. Slot memory is allocated as the cache fills.
* **Direct reads.** Experts are read with unbuffered I/O that skips the OS file cache
  (`FILE_FLAG_NO_BUFFERING` on Windows, `O_DIRECT` on Linux, `F_NOCACHE` on macOS), so the
  cache never holds a second copy. Each read asks for the 4 KiB-aligned span around the
  expert, so standard GGUF files work as they are (TokenWing re-lays its files out instead).
  If the file system refuses direct reads, RIE reads through the file cache and says so.
* **I/O threads.** `--io-threads` threads (default 4) read in parallel, each with its own
  file handle (on Windows, reads through one handle are serialized). Experts a layer has
  selected and that are missing (demand reads) always go before predictions.
* **Prediction, two layers ahead.** The routers of the next `--lookahead` MoE layers
  (default 2) are applied to the current layer's input plus its shared-expert output
  (TokenWing's predictor) and their top-k experts are read while the current layer
  computes. A prediction takes a slot only when an I/O thread starts it; predictions still
  queued when their layer runs are dropped. The first layers of each token are predicted
  from the token embeddings.
* **Eviction.** A slot's value is its use count, halved every 64 tokens; the lowest value
  leaves first, ties to the least recently used. A prefetched expert that was not used is
  worth 0, but another prefetch for the same token does not evict it.
* **Elastic RAM.** Without `--expert-cache-gb`, the cache gives slot memory back while free
  RAM is below half the headroom and grows again when there is room.
* **Long prompts.** While streaming experts, prompts run in batches of `--stream-batch`
  tokens (default 256) through one layer at a time, and each layer's experts are read about
  once per batch, in windows that fit the layer's slots, with the next window's reads
  overlapping the current window's compute.
* **Same results.** Streaming only decides where the expert bytes come from: every selected
  expert is computed with its full weights, and the weighted sum runs in the same order as
  without streaming, so the logits are bit-identical (`tests/stream.rs`,
  `tests/qwen4exp.rs`).

`rie run`, `rie chat` and `rie bench` print the cache counters at the end, for example:

```
[experts: 81.2% from RAM (2140 prefetched in time), 1544 demand reads, 3010 prefetches (870 unused), 9.84 GB read, 41.3s waiting, 3120/3120 slots in use, direct reads]
```

## Flags

| Flag | Default | What it does |
|---|---|---|
| `--stream-experts` | off | Turn on the expert cache (MoE models; others fall back to `--stream`) |
| `--expert-cache-gb N` | from free RAM | Fixed cache size (turns the elastic sizing off) |
| `--ram-headroom-gb N` | 1.5 | RAM left for other programs when sizing the cache |
| `--io-threads N` | 4 | SSD reader threads |
| `--lookahead N` | 2 | MoE layers predicted ahead; 0 turns prefetching off |
| `--stream-batch N` | 256 | Prompt batch while streaming experts |
| `--stream` | off | Also release attention/DeltaNet weights of finished layers from RAM (for very small RAM) |

`rie-server` takes the same flags except `--stream-batch` (it uses `--batch`).
`rie autotune -m MODEL` measures free RAM and the SSD and prints the flags for the machine,
ending with one JSON line: `{"recommended_args": "…"}`.

## Qwen4-35B-A3B on a Windows 11 laptop

Written for a Dell Latitude 5440 class machine: Intel Core i5-1345U (2 P-cores + 8
E-cores), 32 GB DDR4 (about 10 GB free with the usual apps open), NVMe SSD, Intel Iris Xe
(the GPU is not used; RIE's GPU backend does not run MoE or DeltaNet models). These steps
were not run on that laptop yet; the Windows code is built and tested by the `windows` job
in CI.

1. **Install Rust** from <https://rustup.rs> (`rustup-init.exe`; it offers the Visual Studio
   Build Tools it needs).
2. **Build** in a terminal (PowerShell or `cmd`) inside the repository:
   ```
   cargo build --release -p rie-cli -p rie-server
   ```
3. **Get the model**: a `Qwen4-35B-A3B` GGUF in Q4_K_M, Q6_K or Q8_0 (RIE has no IQ*
   kernels, so not UD-IQ4_XS). Put it on the NVMe drive and keep a few GB free on it.
4. **Measure the machine**:
   ```
   target\release\rie autotune -m D:\models\Qwen4-35B-A3B-Q4_K_M.gguf
   ```
   It prints the free RAM, how much of the model is routed experts, the SSD's read speed
   for expert-sized reads, and the flags, for example
   `-t 8 -c 4096 --stream-experts --expert-cache-gb 6.0 --io-threads 4 --lookahead 2 --stream-batch 256`.
   `rie device` shows the P-cores and E-cores it found.
5. **Run**:
   ```
   target\release\rie chat -m D:\models\Qwen4-35B-A3B-Q4_K_M.gguf --stream-experts -t 8 -c 4096
   ```
   or serve an OpenAI-compatible API for other tools:
   ```
   target\release\rie-server -m D:\models\Qwen4-35B-A3B-Q4_K_M.gguf --stream-experts --port 8080
   ```

What to expect: the first tokens are slow while the cache warms up, then the speed settles
as the experts the conversation uses stay in RAM. More free RAM means fewer SSD reads, so
closing the browser and other large programs helps most. Run on AC power: on battery,
Windows slows both the CPU and the SSD.

## Not ported from TokenWing

* GPU parts: VRAM expert caches, whole MoE layers on the GPU, GPU prompt waves.
* Chunked prefetches (512 KiB pieces interleaved with demand reads), promoting a queued
  prefetch to a demand read, and the per-projection ready flags.
* The trained prediction correction, the usage census that fills empty slots when idle,
  the read-ahead window for prompts over 4,096 tokens, and chat states saved on disk.
* Reading from several SSDs at once.
