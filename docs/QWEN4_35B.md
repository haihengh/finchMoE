# Qwen4-35B-A3B local support

Qwen4-35B-A3B (Hugging Face `Qwen/Qwen4-35B-A3B`, revision
`849378c8db0d4537b7c6731738147378729d8920`) uses the Qwen3.8-Flash-Next
stack — hyper-connections, QSA sparse attention, and the PLE n-gram table —
at the Qwen3.6 35B geometry. The Finch engine treats it as a new `qwen4`
family whose runtime feature gates follow the Qwen3.8 path while the
dimensions come from `ArchConfig.qwen4_35B_A3B`.

## Local installs

Both builds were repacked from the BF16 snapshot with `--include-vision`, so
they carry the 27-layer / 1152-wide Qwen4 vision tower:

- `models/Qwen4-35B-A3B-4bit-vision.finch` — 4-bit routed experts, 4-bit PLE,
  4-bit attention/embedding/shared, int8 GDN and router. 33,977,436,807 bytes
  installed.
- `models/Qwen4-35B-A3B-3bit-vision.finch` — same resident weights, 3-bit
  routed experts. 29,950,873,527 bytes installed.

Both are published for download:

- [`haihengh/Qwen4-35B-A3B-finch-4bit-vision`](https://huggingface.co/haihengh/Qwen4-35B-A3B-finch-4bit-vision)
- [`haihengh/Qwen4-35B-A3B-finch-3bit-vision`](https://huggingface.co/haihengh/Qwen4-35B-A3B-finch-3bit-vision)

The app pins the 4-bit repository at `dbb8f5b4f75e16800d97dfd4f02dbccebbaf3ac3`
and the 3-bit repository at `d8bd0ee1520aa032871d3846bef7dbf658e307a0`.

The app selector shows both under **Qwen 4**. A row reports Installed when its
directory is present and offers **Download** when it is not; the download is
the manifest's declared file set, verified file by file. A local folder can
still be selected directly.

## Architecture

| field | value |
|---|---|
| layers | 40 (30 GDN + 10 QSA) |
| hidden | 2048 |
| experts | 256, top-8 + shared |
| attention | 16 Q / 2 KV, head dim 256 |
| GDN | 16 key / 32 value heads, 128, conv 4 |
| hyper-connections | 4 streams, low rank 256 |
| QSA indexer | 4 Q / 1 KV, 128, budget 2048, block 4 |
| PLE | 128 parts × 1,250,028 rows × 128 cols, layer 1 |
| vocab | 248,320 |
| context | 1,048,576 native |

## Engine/test changes

- New `qwen4` family string and `ArchConfig.qwen4_35B_A3B`.
- Repacker family detection for `qwen4_moe_text` / `qwen4_moe`, PLE geometry
  derived from `ple_embed_dim` and `ngram_vocab_size_base`, and a
  `tokenizer-compat/` preference so the native `Qwen4Tokenizer` class does
  not reach swift-transformers.
- Runtime tensor validation routes `qwen4` through the Qwen3.8 layer schema.
- Tokenizer family maps `qwen4_moe` onto the Qwen ChatML handling.
- App descriptors and picker rows for 4-bit and 3-bit vision installs.

## Benchmark

Mac17,14 (36 GB), macOS 27.2.1, the models on the **external Samsung volume**,
4K context, prompt cache **off**, temperature 0, max 256 new tokens. Three
prompts: TCP/UDP explanation
(26 prompt tokens), train average-speed reasoning (49), and a Python
longest-palindrome task (44). TTFT is client-observed time to first content
token; decode is completion tokens divided by time after the first token.
The prefill figure is the server's live metric and is approximate on prompts
this short.

| model | installed | TTFT avg | prefill tok/s | decode tok/s | total avg |
|---|---:|---:|---:|---:|---:|
| Qwen4 35B 4-bit vision | 33.98 GB | 1.36 s | ~29 | 24.2 | 10.69 s |
| Qwen4 35B 3-bit vision | 29.95 GB | 1.15 s | ~34 | 25.8 | 10.26 s |
| Qwen3.6 35B 3-bit vision | 16.93 GB | 0.84 s | ~48 | 32.4 | 7.62 s |
| Qwen3.6 35B 4-bit text | 20.01 GB | 1.06 s | ~39 | 26.6 | 9.47 s |

Individual Qwen4 TTFTs: 4-bit 1.15 / 1.33 / 1.60 s; 3-bit 1.10 / 1.30 /
1.06 s. Qwen3.6 3-bit vision was 0.85 / 0.80 / 0.86 s.

## Storage: internal vs external SSD

The table above ran from the external Samsung volume. The same host, binary,
prompts and settings were then run from a copy on the internal 926 GB
"Macintosh HD" (Apple Fabric NVMe). **Warm** is the engine default, with the
OS page cache allowed; **nocache** sets `FINCHMOE_IO_NOCACHE=1` so routed-
expert preads bypass the page cache and the storage path is what is measured.
Each cell is TTFT / decode tok/s, averaged over the three prompts after a
discarded warmup:

| model | internal warm | external warm | internal nocache | external nocache |
|---|---:|---:|---:|---:|
| Qwen4 4-bit | 0.72 s / 28.2 | 1.51 s / 18.1 | 0.76 s / 25.2 | 1.45 s / 11.9 |
| Qwen4 3-bit | 0.76 s / 29.5 | 1.11 s / 20.4 | 0.68 s / 28.4 | 0.96 s / 17.9 |
| Qwen3.6 3-bit vision | 0.48 s / 35.6 | 0.76 s / 31.3 | 0.49 s / 32.3 | 0.80 s / 22.7 |
| Qwen3.6 4-bit text | 0.53 s / 32.3 | 1.14 s / 24.5 | 0.58 s / 27.9 | 1.31 s / 15.3 |

Model load was ~2.3 s for every cell: the receipt path skips hashing and the
resident weights are small, so load time is not what separates the two
volumes. Decode is. Internal is 1.45-1.56x the external warm decode for the
Qwen4 builds and 1.6-2.1x in the page-cache-independent `nocache` run; the
four Qwen4 4-bit totals were 9.69 s internal warm, 15.56 s external warm,
10.84 s internal nocache and 24.05 s external nocache. The gap is largest when
the install cannot stay in the OS page cache, which is exactly the 16 GB M4
mini case: a 30-34 GB install is streamed from disk on every token, so the
internal NVMe is the right place to keep it. Qwen3.6 3-bit vision remains the
fastest build on either volume; on internal storage Qwen4 is ~20% behind it in
decode rather than the ~40% the external warm numbers suggested.

Two caveats on this run: the Hugging Face upload of the same external model
was active, and the internal copies had just been written, so their page cache
was warm. The `nocache` columns are the cleaner storage comparison; the warm
columns are what the app sees with a cache that fits.

## Quality sample

- TCP/UDP: all four produce accurate five-bullet answers.
- 5-machines/5-widgets puzzle: Qwen4 4-bit, Qwen4 3-bit, and Qwen3.6 3-bit
  all answer 5 minutes with correct reasoning.
- Train average-speed: Qwen4 4-bit answered **48 km/h** correctly with the
  harmonic-mean check; Qwen4 3-bit answered **50 km/h** and made an arithmetic
  slip in the harmonic-mean line; Qwen3.6 3-bit answered 48 km/h correctly.
  (Qwen3.6 4-bit was not scored on the long-form quality run.)
- Longest-palindrome code: Qwen4 4-bit produced a clean, correct
  expand-around-center implementation; Qwen4 3-bit's implementation is
  correct but leaves an unused helper in the answer; Qwen3.6 3-bit is clean
  and correct.

This is a small sample, not a benchmark suite. It points to the Qwen4 4-bit
build as the quality pick and to 3-bit Qwen4 as more quantization-sensitive
than the 3.6 3-bit build. The full EvalPlus HumanEval run below confirms that
split.

## HumanEval

EvalPlus HumanEval, greedy, 164 problems, the same frozen server protocol used
for the 3.6 and 3.8 cells: system "You are a helpful assistant good at
coding.", one sample, top_p 0.95, 768-token cap, 4,096 context. Both Qwen4
cells generated 164/164 samples — no exclusions or missing tasks.

| model | HumanEval base pass@1 | HumanEval+ pass@1 |
|---|---:|---:|
| Qwen4 35B 4-bit | **89.6% (147/164)** | **86.0% (141/164)** |
| Qwen4 35B 3-bit | **84.1% (138/164)** | **81.1% (133/164)** |
| Qwen3.6 35B 4-bit | 90.9% (149/164) | 87.8% (144/164) |
| Qwen3.6 35B 3-bit | 90.9% (149/164) | 86.6% (142/164) |
| Qwen3.8 Flash-Next 125B 4-bit | 94.5% (155/164) | 92.1% (151/164) |

The Qwen3.6 and Qwen3.8 rows are the published reference cells from the
finchMoE README; the Qwen4 cells were run on the current 36 GB host from the
internal-SSD copies. The protocol is identical, but generation-host differences
can affect the length-capped tail, so read small deltas with that in mind.

- **Qwen4 4-bit is at Qwen3.6-35B coding quality, not above it.** It is 2
  problems (1.2 pt) below the 3.6 4-bit base score and 3 problems (1.8 pt) below
  HumanEval+. The binomial standard error at p≈0.9, n=164 is ~2.2 points, so
  this is a wash: it gains 7 problems the 3.6 4-bit cell missed (62, 99, 113,
  124, 129, 147, 160) and loses 9 (25, 39, 63, 67, 81, 103, 110, 127, 137).
- **Qwen4 3-bit is a real regression.** It is 11 problems (6.7 pt) below the
  3.6 3-bit base score and 9 problems (5.5 pt) below HumanEval+ — roughly three
  standard errors. It gains only 5 problems and loses 16 relative to the 3.6
  3-bit cell. The 4-bit build is the quality pick; 3-bit is the smaller/faster
  build and should be treated as such.
- **The vendor “near 125B” positioning is not supported by this coding
  benchmark.** Qwen4 4-bit is 8 problems (4.9 pt) below Qwen3.8-125B base and
  10 problems (6.1 pt) below HumanEval+.
- The stable hard core — 32, 93, 130, 132, 145, 163 — fails in every model; it
  is model difficulty, not the Qwen4 port. A few failures have an empty
  fail-test list (1 in the 4-bit cell, 3 in the 3-bit cell, including the
  shared 32), the crash/truncation signature; there are no excluded tasks and
  no missing samples. The 3-bit cell's 16 lost problems relative to the 3.6
  3-bit cell (39, 57, 59, 65, 83, 86, 89, 95, 109, 114, 120, 124, 125, 126,
  127, 137) are the quantization-sensitive tail.

Artifacts: `finchMoE/quality/humaneval/finchmoe-qwen4-{4bit,3bit}_openai_temp_0.0*`.

The vision tower is present and passes the app's vision-capable probe, but
the benchmark above is text-only: the local OpenAI-compatible server does not
accept image inputs. The app's decode-service vision path is shared with
Qwen3.6/3.8 and is the place to run an image turn.

## Using it

Launch the app — FinchApp's `dist/FinchMoE.app`, or this repo's
`.build/release/FinchMoEMac` — open the model selector, choose the Qwen 4 row,
then **Download** (or **Load** if the directory is already under `models/`).
On a 36 GB machine the 4-bit build is the quality option; the
3-bit build leaves more memory and is slightly faster. On a 16 GB M4 Mac mini
both rely on expert and PLE streaming; the 3-bit build's expert cache is the
smaller of the two (about 0.82 GiB at 16 slots).
