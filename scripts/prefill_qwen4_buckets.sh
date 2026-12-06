#!/usr/bin/env bash
# Validate the FQ_QWEN4_BUCKETS instrumentation: one chunk-1024 prefill with
# the split on, printed beside the uninstrumented control from the sweep.
# usage: scripts/prefill_qwen4_buckets.sh
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
CLI="$ROOT/.build/release/FinchMoECLI"
MODEL="/Users/hai/qwen4-bench/Qwen4-35B-A3B-4bit-vision.finch"
PROMPT="$ROOT/docs/benchmark-prompts/real-generation-v1/long-synthesis.json"

echo "=== instrumented: FQ_QWEN4_BUCKETS=1 chunk=1024 ==="
FQ_PREFILL_COUNTERS=1 FQ_QWEN4_BUCKETS=1 "$CLI" \
  --model "$MODEL" \
  --messages-file "$PROMPT" \
  --max-new 1 --max-context 4096 --temperature 0 --top-k 1 \
  --counters --prefill-chunk-tokens 1024 \
  2>&1 | grep -E "^\[stop|^prefill_counters|^\[counters scope=prefill"
