#!/usr/bin/env bash
# Compatibility check for Google Colab (works on any Linux x86-64 or ARM64 machine).
#
# Usage (from the repository root):
#   scripts/colab_check.sh                    # synthetic model (no download needed)
#   MODEL=/content/model.gguf scripts/colab_check.sh
#   GPU=1 scripts/colab_check.sh              # also try the Vulkan GPU backend
#   FULL_TESTS=1 scripts/colab_check.sh       # run the whole test suite (slower)
#
# Every check prints PASS / FAIL / SKIP and the run never stops at the first failure.
# A summary table is printed at the end and written to colab_report.json.

set -uo pipefail
cd "$(dirname "$0")/.."
ROOT=$PWD
WORK=${WORK:-$ROOT/target/colab-check}
mkdir -p "$WORK"
PORT=${PORT:-18080}
THREADS=${THREADS:-$(nproc)}
RESULTS=()

record() { # name status detail
  RESULTS+=("$1|$2|$3")
  printf '%-28s %-5s %s\n' "$1" "$2" "$3"
}

section() { printf '\n== %s ==\n' "$1"; }

# ---------------------------------------------------------------- environment
section "Environment"
OS=$(. /etc/os-release 2>/dev/null && echo "$PRETTY_NAME" || uname -s)
CPU=$(grep -m1 "model name" /proc/cpuinfo 2>/dev/null | cut -d: -f2- | sed 's/^ *//' || uname -m)
FLAGS=$(grep -m1 -E "^(flags|Features)" /proc/cpuinfo 2>/dev/null || true)
SIMD=""
for f in avx2 fma f16c avx512f asimddp i8mm; do
  [[ " $FLAGS " == *" $f "* ]] && SIMD="$SIMD $f"
done
MEM_GB=$(awk '/MemTotal/ {printf "%.1f", $2/1048576}' /proc/meminfo)
DISK_GB=$(df -Pk "$ROOT" | awk 'NR==2 {printf "%.0f", $4/1048576}')
GLIBC=$(ldd --version 2>/dev/null | head -1 | grep -oE '[0-9]+\.[0-9]+$' || echo "?")
GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1 || true)
VK_ICD=$(ls /usr/share/vulkan/icd.d/ /etc/vulkan/icd.d/ 2>/dev/null | grep -E '\.json$' | tr '\n' ' ' || true)
echo "os: $OS | cpu: $CPU ($(nproc) threads) | simd:${SIMD:- none} | ram: ${MEM_GB} GB | free disk: ${DISK_GB} GB | glibc: $GLIBC"
echo "gpu: ${GPU_NAME:-none} | vulkan drivers: ${VK_ICD:-none}"
record "machine" PASS "$(uname -m), $(nproc) threads, ${MEM_GB} GB RAM"
if [[ "$(uname -m)" == "x86_64" && " $SIMD " != *" avx2 "* ]]; then
  record "simd" WARN "no AVX2: scalar kernels (slow)"
else
  record "simd" PASS "${SIMD# }"
fi
if awk "BEGIN {exit !($DISK_GB < 5)}"; then record "disk" FAIL "${DISK_GB} GB free, need ~5 GB"; else record "disk" PASS "${DISK_GB} GB free"; fi

# ---------------------------------------------------------------- Rust toolchain
section "Rust toolchain"
if ! command -v cargo >/dev/null 2>&1; then
  [[ -f "$HOME/.cargo/env" ]] && . "$HOME/.cargo/env"
fi
if ! command -v cargo >/dev/null 2>&1; then
  echo "installing Rust with rustup (minimal profile)..."
  curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal >/dev/null 2>&1 && . "$HOME/.cargo/env"
fi
if command -v cargo >/dev/null 2>&1; then
  RV=$(rustc --version | awk '{print $2}')
  if printf '1.82.0\n%s\n' "$RV" | sort -V -C; then record "rust" PASS "rustc $RV"; else record "rust" FAIL "rustc $RV < 1.82 (run: rustup update)"; fi
else
  record "rust" FAIL "could not install Rust"
fi

# ---------------------------------------------------------------- build
section "Build (release)"
T0=$(date +%s)
if cargo build --release -p rie-cli -p rie-server -j "$(nproc)" >"$WORK/build.log" 2>&1; then
  record "build" PASS "$(( $(date +%s) - T0 )) s on $(nproc) threads"
else
  record "build" FAIL "see $WORK/build.log"
  tail -20 "$WORK/build.log"
fi
RIE=$ROOT/target/release/rie
SERVER=$ROOT/target/release/rie-server

# ---------------------------------------------------------------- tests
section "Tests"
if [[ "${FULL_TESTS:-0}" == 1 ]]; then TEST_ARGS=(--workspace --exclude rie-gpu); else TEST_ARGS=(-p rie-core --lib); fi
if cargo test --release "${TEST_ARGS[@]}" >"$WORK/test.log" 2>&1; then
  record "tests" PASS "$(grep -E '^test result' "$WORK/test.log" | awk '{s+=$4} END {print s}') passed (${TEST_ARGS[*]})"
else
  record "tests" FAIL "see $WORK/test.log"
  grep -E "panicked|FAILED" "$WORK/test.log" | head -10
fi

[[ -x "$RIE" ]] || { echo "no rie binary: stopping"; exit 1; }

# ---------------------------------------------------------------- device detection
section "Device detection"
if "$RIE" device >"$WORK/device.log" 2>&1; then
  record "device" PASS "$(grep -m1 'kernels:' "$WORK/device.log" | sed 's/.*kernels: //') kernels, $(grep -m1 'default threads' "$WORK/device.log" | awk '{print $3}') threads"
else
  record "device" FAIL "see $WORK/device.log"
fi

# ---------------------------------------------------------------- model
section "Model"
if [[ -n "${MODEL:-}" && -f "${MODEL:-}" ]]; then
  record "model" PASS "$(basename "$MODEL") ($(du -h "$MODEL" | cut -f1))"
else
  MODEL=$WORK/synthetic-qwen2.5-0.5b-q4_0.gguf
  [[ -f "$MODEL" ]] || "$RIE" synth qwen2.5-0.5b --wtype Q4_0 --chat-template chatml -o "$MODEL" >/dev/null 2>&1
  if [[ -f "$MODEL" ]]; then record "model" SKIP "no MODEL given: synthetic Qwen2.5-0.5B shape (random weights)"; else record "model" FAIL "could not create a model"; fi
fi

# ---------------------------------------------------------------- speed
section "Speed (rie bench)"
for kv in f16 turbo4; do  # turbo4 = 8-bit keys + 4-bit values
  if "$RIE" bench -m "$MODEL" -p 256 -n 64 -t "$THREADS" --kv "$kv" >"$WORK/bench-$kv.log" 2>&1; then
    PP=$(grep -E '\| pp[0-9]+ ' "$WORK/bench-$kv.log" | tail -1 | awk -F'|' '{gsub(/ /,"",$5); print $5}')
    TG=$(grep -E '\| tg[0-9]+ ' "$WORK/bench-$kv.log" | tail -1 | awk -F'|' '{gsub(/ /,"",$5); print $5}')
    record "bench kv=$kv" PASS "prompt ${PP:-?} tok/s, generation ${TG:-?} tok/s"
  else
    record "bench kv=$kv" FAIL "see $WORK/bench-$kv.log"
  fi
done

# ---------------------------------------------------------------- generation
section "Generation"
if OUT=$("$RIE" run -m "$MODEL" -t "$THREADS" -p "The capital of India is" -n 24 --temp 0 2>"$WORK/run.log"); then
  record "generate" PASS "$(printf '%s' "$OUT" | tr '\n' ' ' | cut -c1-60)"
else
  record "generate" FAIL "see $WORK/run.log"
fi

# ---------------------------------------------------------------- Telugu tokenization
section "Telugu tokenization"
if TS=$("$RIE" tokstats "$MODEL" examples/text/telugu.txt examples/text/english.txt 2>&1); then
  TE=$(echo "$TS" | awk '/telugu.txt/ {print $4}')
  EN=$(echo "$TS" | awk '/english.txt/ {print $4}')
  RT=$(echo "$TS" | awk '/telugu.txt/ {print $NF}')
  record "telugu tokens/word" PASS "Telugu $TE vs English $EN, round-trip $RT"
else
  record "telugu tokens/word" FAIL "$TS"
fi

# ---------------------------------------------------------------- server
section "Server (OpenAI-compatible)"
SARGS=(-m "$MODEL" -c 4096 -t "$THREADS" --port "$PORT")
if command -v python3 >/dev/null 2>&1; then SARGS+=(--headless-tools examples/phone-tools/demo.json); fi
"$SERVER" "${SARGS[@]}" >"$WORK/server.log" 2>&1 &
SPID=$!
trap 'kill $SPID 2>/dev/null' EXIT
UP=0
for _ in $(seq 1 120); do
  if curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then UP=1; break; fi
  sleep 0.5
done
if [[ $UP == 1 ]]; then
  record "server start" PASS "port $PORT"
  R=$(curl -s "http://127.0.0.1:$PORT/v1/chat/completions" -H 'Content-Type: application/json' \
    -d '{"messages":[{"role":"user","content":"Hello"}],"max_tokens":16,"temperature":0}')
  if echo "$R" | grep -q '"choices"'; then record "chat completion" PASS "$(echo "$R" | grep -o '"completion_tokens":[0-9]*')"; else record "chat completion" FAIL "${R:0:120}"; fi
  R=$(curl -s "http://127.0.0.1:$PORT/v1/speech/prepare" -H 'Content-Type: application/json' -d '{"input":"బ్యాలెన్స్ ₹2,431.75"}')
  if echo "$R" | grep -q 'రెండు వేల'; then record "telugu speech text" PASS "numbers verbalized in Telugu"; else record "telugu speech text" FAIL "${R:0:120}"; fi
  if command -v python3 >/dev/null 2>&1; then
    R=$(curl -s "http://127.0.0.1:$PORT/v1/ask" -H 'Content-Type: application/json' -d '{"question":"ఈరోజు వాతావరణం ఎలా ఉంది?"}')
    if echo "$R" | grep -q '"lang":"te"'; then record "ask (Telugu page)" PASS "$(echo "$R" | grep -o '"tools":[0-9]*' | head -1)"; else record "ask (Telugu page)" FAIL "${R:0:120}"; fi
  else
    record "ask (Telugu page)" SKIP "python3 missing (demo tools)"
  fi
else
  record "server start" FAIL "see $WORK/server.log"
fi
kill $SPID 2>/dev/null; wait $SPID 2>/dev/null; trap - EXIT

# ---------------------------------------------------------------- GPU (optional)
section "GPU (optional, GPU=1)"
if [[ "${GPU:-0}" == 1 ]]; then
  if cargo build --release -p rie-cli --features gpu >"$WORK/build-gpu.log" 2>&1; then
    if "$RIE" device 2>&1 | tee "$WORK/device-gpu.log" | grep -qiE 'vulkan|metal|gpu'; then
      if "$RIE" bench -m "$MODEL" -p 256 -n 64 --gpu >"$WORK/bench-gpu.log" 2>&1; then
        record "gpu bench" PASS "$(grep -E '\| tg[0-9]+ ' "$WORK/bench-gpu.log" | tail -1 | awk -F'|' '{gsub(/ /,"",$5); print $5}') tok/s generation"
      else
        record "gpu bench" FAIL "see $WORK/bench-gpu.log (no Vulkan driver for this GPU?)"
      fi
    else
      record "gpu" FAIL "no Vulkan adapter found (Colab's NVIDIA driver may ship without Vulkan): CPU only"
    fi
  else
    record "gpu build" FAIL "see $WORK/build-gpu.log"
  fi
else
  record "gpu" SKIP "set GPU=1 to try the Vulkan backend"
fi

# ---------------------------------------------------------------- summary
section "Summary"
FAILS=0
{
  echo "["
  for i in "${!RESULTS[@]}"; do
    IFS='|' read -r n s d <<<"${RESULTS[$i]}"
    [[ $s == FAIL ]] && FAILS=$((FAILS + 1))
    d=${d//\\/\\\\}; d=${d//\"/\\\"}
    printf '  {"check": "%s", "status": "%s", "detail": "%s"}%s\n' "$n" "$s" "$d" "$([[ $i -lt $((${#RESULTS[@]} - 1)) ]] && echo ,)"
  done
  echo "]"
} >"$ROOT/colab_report.json"
printf '%-28s %-5s %s\n' CHECK STATUS DETAIL
for r in "${RESULTS[@]}"; do IFS='|' read -r n s d <<<"$r"; printf '%-28s %-5s %s\n' "$n" "$s" "$d"; done
echo
echo "report: $ROOT/colab_report.json"
[[ $FAILS == 0 ]] && echo "RESULT: compatible" || echo "RESULT: $FAILS check(s) failed"
exit $(( FAILS > 0 ))
