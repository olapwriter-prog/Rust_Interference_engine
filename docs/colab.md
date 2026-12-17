# Running RIE on Google Colab

Open [`notebooks/rie_colab.ipynb`](../notebooks/rie_colab.ipynb) in Colab (File → Open
notebook → GitHub, or upload it) and run the cells from top to bottom. The notebook:

1. shows the runtime (CPU, SIMD, RAM, disk, GPU);
2. clones the engine (with a `GITHUB_TOKEN` Colab secret if the repository is private);
3. installs Rust with rustup;
4. downloads a real GGUF model from Hugging Face (default: Qwen2.5-0.5B-Instruct, Q4_0);
5. runs [`scripts/colab_check.sh`](../scripts/colab_check.sh) and shows its report as a
   table;
6. lets you chat with the model, and optionally tries the Vulkan GPU backend.

`scripts/colab_check.sh` works on any Linux machine, so the same check runs locally or in
CI:

```bash
scripts/colab_check.sh                              # synthetic model, no download
MODEL=/path/model.gguf scripts/colab_check.sh       # a real model
GPU=1 FULL_TESTS=1 scripts/colab_check.sh           # also GPU backend and every test
```

Every check prints PASS, FAIL, SKIP or WARN, and the run does not stop at the first
failure. The summary is written to `colab_report.json`.

## What is checked

| Check | How |
|---|---|
| machine, SIMD, disk | `/proc/cpuinfo`, `/proc/meminfo`, `df` (AVX2 is required for the fast x86 kernels) |
| Rust | installs rustup if missing; needs rustc ≥ 1.82 |
| build | `cargo build --release -p rie-cli -p rie-server`, timed |
| tests | `rie-core` unit tests (all crates with `FULL_TESTS=1`) |
| device | `rie device`: CPU topology and the kernel family it picked |
| speed | `rie bench` with the f16 and TurboQuant-4 KV caches |
| generation | `rie run`, greedy |
| Telugu | `rie tokstats` on `examples/text/telugu.txt` vs `english.txt`: tokens per word, round-trip |
| server | `rie-server`: `/health`, `/v1/chat/completions`, `/v1/speech/prepare` (Telugu numbers), `/v1/ask` (Telugu page, demo tools) |
| GPU (optional) | builds `--features gpu`, looks for a Vulkan adapter, benchmarks it |

## Results on a Colab-like machine

Measured in a cloud VM shaped like a free Colab runtime: Intel Xeon @ 2.30 GHz with AVX2,
limited to 2 threads, clean build, synthetic Qwen2.5-0.5B-shaped model (random weights,
real shapes and Q4_0 format). Colab itself and real-model numbers are not measured here.
Run the notebook for those.

| Check | Result |
|---|---|
| clean release build | 53 s on 2 threads |
| unit tests | 42 passed |
| CPU detection | AVX2 kernels, 2 threads (after the fix below) |
| speed, f16 KV | prompt 114.8 tok/s, generation 16.3 tok/s |
| speed, TurboQuant-4 KV | prompt 97.8 tok/s, generation 15.2 tok/s (it pays off at long contexts, not at 256 tokens) |
| generation, server, Telugu speech text, `/v1/ask` Telugu page | pass |
| **result** | **compatible** |

The numbers depend on the Colab CPU you are given.

**Fixed while testing:** the engine counted every CPU in the machine, not only the CPUs
the process may use. Under a CPU limit (taskset, Docker `--cpus`, cpusets) it then ran
4 threads on 2 CPUs: generation fell from 15.2 to 6.6 tok/s. It now reads the process's
CPU affinity and caps the default thread count at `available_parallelism`.

## Known limits on Colab

* **GPU:** the GPU backend uses Vulkan (wgpu). Colab's NVIDIA runtime may not ship the
  Vulkan driver files. If no adapter is found, the check reports it and the engine runs on
  the CPU. CUDA is not used.
* **Build time:** the first release build compiles everything with full link-time
  optimization: 53 s on 2 vCPUs in the test above, allow a few minutes on a slower
  runtime. Later runs reuse `target/` while the runtime is alive.
* **Ports:** the server listens on `127.0.0.1` inside the runtime. Use it from notebook
  cells (`curl`, `requests`), or forward it with Colab's port tools if you want a browser
  tab.
