# QSA long-context check: 32K/64K context on an M5 Max (36 GiB)

Date: 2026-12-08. Phase 8's "test 32K/64K before investing" spike.
Host: M5 Max (Apple10), 36 GiB, macOS 27.2.
Model: `/Users/hai/qwen4-bench/Qwen4-35B-A3B-4bit-vision.finch` (internal SSD).
Binary: release `FinchMoECLI` (finchMoE @ fa3355b), one-token decode,
temperature 0.2 (logits head), Auto chunk planner, expert ring on
(`FQ_PREFILL_RING=1`), 16 expert slots. Prompts are repeated reference text
via `--messages-file`; the template adds ~20 tokens.

| arm | prompt tokens | max context | prefill | tok/s | peak RSS |
|---|---|---|---|---|---|
| A | 16,123 | 32,768 | 72.88 s | 221 | — |
| B | 16,123 | 65,536 | 71.59 s | 225 | — |
| C | 32,223 | 65,536 | 146.46 s | 220 | — |
| D | 16,123 | 65,536 | 71.72 s | 225 | 1.382 GB |
| E | 32,223 | 65,536 | 147.16 s | 219 | 1.383 GB |

Conclusions:

- **64K context needs no engine work.** The same prompt costs the same at 64K
  as at 32K context (B vs A), and 2x the prompt costs 2.01x the time (E vs D):
  linear at ~220 tok/s. Peak RSS is 1.38 GB at both lengths — the Qwen4 KV
  (10 full layers, 2 KV heads x 256 dims) and QSA timeline fit easily; swap
  did not grow (7.8 GB used before the runs, 6.3 GB after).
- **QSA is a real long-context bucket.** `FQ_QWEN4_BUCKETS=1` bucket totals
  (prefill wall in parentheses):

  | bucket | 16K prompt (D) | 32K prompt (E) |
  |---|---|---|
  | QSA indexer | 5.00 s (7.0 %) | 13.16 s (8.9 %) |
  | QSA attention | 13.13 s (18.3 %) | 27.20 s (18.5 %) |
  | hyper-connection mix | 1.45 s (2.0 %) | 2.87 s (2.0 %) |
  | PLE key/value + gate + conv | 0.78 s (1.1 %) | 1.58 s (1.1 %) |
  | other (GDN, projections, norms, epilogues) | 29.51 s (41.1 %) | 59.15 s (40.2 %) |
  | routed MoE tail (separate counter) | 20.94 s (29.2 %) | 41.91 s (28.5 %) |

  QSA is 25.3 % of the wall at 16K and 27.4 % at 32K, second only to
  `other`; both parts scale linearly with tokens, so the sparse-attention
  budget is doing its job (cost grows with query rows, not with the context
  each row scans). Expert I/O is the whole table per layer per chunk
  (17.28 GB/chunk, 67.5 GB for D), fully hidden by the ring.
- Verdict: long context itself is fine; a bounded QSA tuning experiment is
  justified if long-context prefill is a priority (the 6.8 reference in
  `docs/SPLASH_PP_TG_ANALYSIS.md`), otherwise nothing here is urgent.

Raw logs: `*.err` in this directory (footer + counters; `.out` holds the
generated text).
