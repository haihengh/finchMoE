#!/usr/bin/env python3
"""Phase 0 sweep-matrix driver: the legs the first sweep did not cover.

One fresh FinchMoECLI process per run, greedy sampling, one decode token.
A per-run timeout (kill + WEDGE marker) keeps the engine's intermittent
request wedges from stalling the whole matrix; a wedged warmup aborts its
leg. Results land in benchmark-results/prefill-phase0/<date>-<leg>/ with a
summary.txt, alongside the first sweep's directory.

usage: python3 scripts/prefill_matrix.py [leg1,leg2,...]   (default: all)
"""
import datetime
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLI = os.path.join(ROOT, ".build/release/FinchMoECLI")
PROMPTS = os.path.join(ROOT, "docs/benchmark-prompts/real-generation-v1")
INTERNAL = "/Users/hai/qwen4-bench/Qwen4-35B-A3B-4bit-vision.finch"
EXTERNAL = "/Volumes/samsung 2t/code/flash-qwen/models/Qwen4-35B-A3B-4bit-vision.finch"

# (name, model, prompt file, max-context, extra env, per-run timeout seconds)
LEGS = [
    ("8k-internal-warm", INTERNAL, "long-8k.json", 16384, {}, 600),
    ("8k-external-warm", EXTERNAL, "long-8k.json", 16384, {}, 900),
    ("32k-internal-warm", INTERNAL, "long-32k.json", 32768, {}, 1500),
    ("32k-external-warm", EXTERNAL, "long-32k.json", 32768, {}, 2400),
    ("2.9k-internal-cold", INTERNAL, "long-synthesis.json", 4096,
     {"FINCHMOE_IO_NOCACHE": "1"}, 240),
    ("2.9k-external-cold", EXTERNAL, "long-synthesis.json", 4096,
     {"FINCHMOE_IO_NOCACHE": "1"}, 300),
    ("8k-internal-cold", INTERNAL, "long-8k.json", 16384,
     {"FINCHMOE_IO_NOCACHE": "1"}, 900),
    ("8k-external-cold", EXTERNAL, "long-8k.json", 16384,
     {"FINCHMOE_IO_NOCACHE": "1"}, 1200),
    ("32k-internal-cold", INTERNAL, "long-32k.json", 32768,
     {"FINCHMOE_IO_NOCACHE": "1"}, 2400),
    ("32k-external-cold", EXTERNAL, "long-32k.json", 32768,
     {"FINCHMOE_IO_NOCACHE": "1"}, 3600),
]
CHUNKS = [512, 1024, 2048, 4096]
ROUNDS = ["warmup", "1", "2", "3"]

OUT_ROOT = os.path.join(ROOT, "benchmark-results", "prefill-phase0")


def run_one(leg, leg_dir, chunk, round, model, prompt, max_context, env, timeout):
    stem = os.path.join(leg_dir, f"chunk-{chunk}-round-{round}")
    e = dict(os.environ)
    e.update(env)
    e["FQ_PREFILL_COUNTERS"] = "1"
    cmd = ["/usr/bin/time", "-l", CLI,
           "--model", model,
           "--messages-file", os.path.join(PROMPTS, prompt),
           "--max-new", "1",
           "--max-context", str(max_context),
           "--temperature", "0",
           "--top-k", "1",
           "--counters",
           "--prefill-chunk-tokens", str(chunk)]
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, env=e,
                           timeout=timeout)
        with open(stem + ".stdout", "w") as f:
            f.write(p.stdout)
        with open(stem + ".stderr", "w") as f:
            f.write(p.stderr)
        footer = next((l for l in p.stderr.splitlines()
                       if l.startswith("[stop=")), "")
        pc = next((l for l in p.stderr.splitlines()
                   if l.startswith("prefill_counters ")), "")
        rss = next((l for l in p.stderr.splitlines()
                    if "maximum resident set size" in l), "")
        rss_b = rss.split()[0] if rss else "-"
        summary = f"[chunk={chunk} round={round}] {footer} | {pc} | rss_bytes={rss_b}"
        print(f"[{leg}] {summary}", flush=True)
        with open(os.path.join(leg_dir, "summary.txt"), "a") as f:
            f.write(summary + "\n")
        return True
    except subprocess.TimeoutExpired:
        print(f"[{leg}] chunk={chunk} round={round} WEDGE (timeout {timeout}s)",
              flush=True)
        return False


def main():
    legs = sys.argv[1].split(",") if len(sys.argv) > 1 else [l[0] for l in LEGS]
    for name, model, prompt, max_context, env, timeout in LEGS:
        if name not in legs:
            continue
        leg_dir = os.path.join(
            OUT_ROOT, f"{datetime.date.today():%Y%m%d}-{name}")
        os.makedirs(leg_dir, exist_ok=True)
        print(f"=== leg {name} ({prompt}, max-context {max_context}) ===",
              flush=True)
        for round in ROUNDS:
            for chunk in CHUNKS:
                ok = run_one(name, leg_dir, chunk, round, model, prompt,
                             max_context, env, timeout)
                if not ok and round == "warmup":
                    print(f"[{name}] warmup wedged - aborting leg", flush=True)
                    return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
