#!/usr/bin/env bash
# Phase 0 chunk sweep: Qwen4 4-bit, the frozen 2.9K long-synthesis prompt,
# internal SSD, warm page cache. One warmup pass (discarded), then three
# interleaved measured passes. One fresh process per run, greedy sampling,
# a single decode token so the footer's prefill wall is the measurement.
#
# usage: scripts/prefill_sweep.sh
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
CLI="$ROOT/.build/release/FinchMoECLI"
MODEL="/Users/hai/qwen4-bench/Qwen4-35B-A3B-4bit-vision.finch"
PROMPT="$ROOT/docs/benchmark-prompts/real-generation-v1/long-synthesis.json"
CHUNKS=(512 1024 2048 4096)
ROUNDS=(warmup 1 2 3)
OUT="$ROOT/benchmark-results/prefill-phase0/$(date +%Y%m%d-%H%M%S)"
mkdir -p "$OUT"

run_one() {
  local chunk="$1" round="$2"
  local stem="$OUT/chunk-${chunk}-round-${round}"
  FQ_PREFILL_COUNTERS=1 /usr/bin/time -l "$CLI" \
    --model "$MODEL" \
    --messages-file "$PROMPT" \
    --max-new 1 \
    --max-context 4096 \
    --temperature 0 \
    --top-k 1 \
    --counters \
    --prefill-chunk-tokens "$chunk" \
    > "$stem.stdout" 2> "$stem.stderr"
  local footer prefill_counters rss
  footer="$(grep -h '^\[stop=' "$stem.stderr" | head -1)"
  prefill_counters="$(grep -h '^prefill_counters ' "$stem.stderr" | head -1)"
  rss="$(grep -h 'maximum resident set size' "$stem.stderr" | head -1 | awk '{print $1}')"
  echo "[chunk=$chunk round=$round] $footer | $prefill_counters | rss_bytes=$rss"
}

for round in "${ROUNDS[@]}"; do
  for chunk in "${CHUNKS[@]}"; do
    echo "=== chunk=$chunk round=$round ==="
    run_one "$chunk" "$round"
  done
done | tee "$OUT/summary.txt"
