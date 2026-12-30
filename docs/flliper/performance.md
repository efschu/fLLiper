# Performance

[← README](../../README.md)

Every number on this page was **measured** on one reference machine. The
[mixture-of-experts models](#mixture-of-experts-models) were measured in December 2026 and have their
own section. Everything else ran in the container, over the barlink transport: what is of 30 December 2026
on the v0.1.0 tree, the rest on release-candidate builds between 25 September and 6 October 2026.
`not measured` means exactly that.

* **Reference machine:** 1× RTX 5090 at 400 W and 2× RTX 3080 at 230 W, PCIe, no NVLink or P2P.
* Every run used the **KV cache in FP8 (E4M3)** and the **Mamba (GDN) state in BF16**, read from the
  server arguments of every group that ran.
* **Prefill and decode are tokens/s; flip times are seconds** and are never folded into a throughput
  figure. There are no projections on this page.
* **Prefill tokens/s on this page** = prompt tokens / (time to first token − flip time), measured at
  the front, median of 3 runs; the flip that brought the KV back to D is given separately.
* **Decode tokens/s** are summed over the batch. They scatter by about 3–10 % between runs of the
  same probe, because decode over barlink is not bitwise deterministic and the speculative acceptance
  rate varies ([known issue](KNOWN_ISSUES.md#decode-output-over-barlink-is-not-bitwise-deterministic)).
  The D step time per decode round is the robust measure and is given below as well.
* **Flip times** are wall times at the front. The first flip of each direction in a boot is a
  one-off cold cost and is listed separately.

## Charts by context depth

Charts by context depth, of September and October 2026, are in [`docs/perf/`](../perf/) (see its README for what
each chart shows and how it was measured): one chart per model and format.

![Qwen3.8-27B INT8 performance by context depth](../perf/qwen38-27b-int8.svg)

![Qwen3.8-27B NVFP4 performance by context depth](../perf/qwen38-27b-nvfp4.svg)

![Qwen3.8-27B FP8 performance by context depth](../perf/qwen38-27b-fp8.svg)

The numbers behind the charts are in [`docs/perf/perf_data.json`](../perf/perf_data.json);
`docs/perf/render_perf_tables.py` draws the charts from it.

## Key figures

Throughput in tokens/s. Prefill: median of 3 runs, needle test MATCH 3/3 at every size. Decode: code
probe, 10k context.

| Model · format (profile) | Prefill 8k | Prefill 32k | Prefill 128k | Decode bs 1 | Decode bs 2 | Measured |
|---|---|---|---|---|---|---|
| Qwen3.8-27B · INT8 (`27b`) | 5,876 | 6,955 | 4,106 | 161.05 | 273.70 | 26 September 2026 |
| Qwen3.8-27B · NVFP4 (`27b-nvfp4`) | 5,035 | 5,448 | 3,714 ³ | 193.87 | 334.89 | 30 December 2026 |
| Qwen3.8-27B · FP8 (`27b-fp8`) | 3,245 | 3,425 | 2,733 ³ | 162.59 | 294.78 | 30 December 2026 |

The rows of 30 December 2026 were measured in the same way: a warm-up prompt, then the median of
three runs; for decode 512 tokens of code behind 10,000 tokens of text, one cold run first, two
conversations added up. But it was another build and another text to write: compare the decode with
September's only roughly.

³ One run.

### Flip times (s)

From the beginning of a flip to its end, measured at the front on 30 December 2026. `n` is the
number of flips from P to D and from D to P, without the first one in each direction.

| Model · format (profile) | P→D, median | P→D, longest | D→P, median | D→P, longest | n |
|---|---|---|---|---|---|
| Qwen3.8-27B · INT8 (`27b`) | 0.87 s | 2.53 s | 0.90 s | 1.59 s | 30 / 31 |
| Qwen3.8-27B · NVFP4 (`27b-nvfp4`) | 1.00 s | 2.69 s | 0.91 s | 1.55 s | 18 / 19 |
| Qwen3.8-27B · FP8 (`27b-fp8`) | 1.02 s | 2.17 s | 1.03 s | 1.18 s | 13 / 14 |

The first flip after a start took 1.2 to 1.4 s from P to D and 1.6 to 3.2 s from D to P. The flips
in the September tables below are of older builds, and those took longer.

### 27B prefill (P group)

**Later build, 26 September 2026.** Chunk policy `dynamic` with the short-prompt bypass (prompts of at
most 8,192 tokens run `fixed`). Median of 3 runs, needle test MATCH 3/3 at every size. Every ladder
starts with one warm-up request, so the flips below are warm flips. INT8 with a 42/11/11 stage cut.

| Prompt | INT8, prefill tokens/s | INT8, P→D flip after it | NVFP4, prefill tokens/s | NVFP4, P→D flip after it |
|---|---|---|---|---|
| 2k | 3,298 | 2.27 s | 2,130 | 1.84 s |
| 8k | 5,876 | 1.82 s | 4,880 | 1.43 s |
| 32k | 6,955 | 1.84 s | 5,377 | 1.57 s |
| 128k | 4,106 | 2.33 s | not measured | not measured |

In the INT8 boot the chunk planner chose 1,024-token chunks at 32k and 128k.

**Earlier build, same day**, before the short-prompt bypass. Prefill in tokens/s, with the P→D flip
after it in seconds:

| Prompt | INT8 `fixed` | flip | INT8 `dynamic` | flip | NVFP4 `fixed` | flip | NVFP4 `dynamic` | flip |
|---|---|---|---|---|---|---|---|---|
| 2k | 3,721 | 2.08 s | 3,546 | 2.07 s | 3,170 | 1.70 s | 3,035 | 1.71 s |
| 8k | 6,725 | 1.76 s | 6,650 | 1.77 s | 5,311 | 1.38 s | 5,186 | 1.38 s |
| 32k | 6,589 | 1.83 s | 7,078 | 1.78 s | 5,356 | 1.42 s | 5,519 | 1.43 s |
| 128k | 3,534 | 2.23 s | 4,080 | 2.24 s | 2,915 | 1.89 s | 3,674 | 1.92 s |

The INT8 figures at 2k and 8k of the later build lie below those of the earlier build by more than
those at 32k and 128k; the cause has not been analysed. Upstream SGLang `--enable-dynamic-chunking`
measured 2,688 / 2,931 / 2,783 / 2,045 tokens/s on the same prompts (INT8, earlier build) and is not
used. NVFP4 at 128k with the short-prompt bypass is not measured.

### 27B decode (D group)

**Later build, 26 September 2026.** 512 generated tokens per request. Cell = warm median of 3 runs in
tokens/s, summed over the batch; the single cold run is in brackets.

| Probe | INT8, bs 1 | INT8, bs 2 | NVFP4, bs 1 | NVFP4, bs 2 |
|---|---|---|---|---|
| code @ 10k | 161.05 (153.55) | 273.70 (247.34) | 176.27 (176.21) | 300.94 (293.68) |
| prose @ 10k | 73.20 (83.04) | 145.95 (145.95) | 84.93 (84.31) | 147.11 (90.28) |
| thinking @ 10k | 147.65 (140.66) | 265.87 (271.16) | 159.99 (157.57) | 305.80 (314.27) |
| code @ 32k | 150.74 (145.21) | 263.13 (169.77) | 160.69 (161.61) | 289.44 (280.23) |
| code @ 128k | 129.86 (142.74) | 210.42 (203.02) | 150.43 (142.94) | 221.31 (204.07) |
| code @ 240k | 121.38 (124.54) | 175.84 (160.89) | 141.20 (134.16) | 199.73 (183.61) |

D step time of the same runs, in ms per decode round: the GPU time of the slowest rank per round,
mean over all warm rounds of the 3 runs (219–615 rounds per cell, except ⁵).

| Probe | INT8, bs 1 | INT8, bs 2 | NVFP4, bs 1 | NVFP4, bs 2 |
|---|---|---|---|---|
| code @ 10k | 31.43 | 36.46 | 28.10 | 33.51 |
| prose @ 10k | 31.59 | 36.26 ⁵ | 28.10 | 33.47 |
| thinking @ 10k | 31.47 | 36.40 | 27.76 | 32.91 |
| code @ 32k | 31.95 | 37.60 | 29.69 | 35.13 |
| code @ 128k | 34.85 | 43.71 | 31.72 | 40.37 |
| code @ 240k | 38.37 | 49.76 | 34.17 | 45.88 |

The standard error is at most 0.12 ms per cell, except NVFP4 code @ 32k bs 1 (±0.61), code @ 128k
bs 2 (±0.35) and code @ 10k bs 2 (±0.18). NVFP4 is faster per round than INT8 in every cell of this
pair of boots. Single tokens/s cells, and warm-versus-cold differences such as INT8 prose @ 10k, are
noisy.

⁵ INT8 prose @ 10k bs 2: only 27 warm rounds.

**Earlier build, same day.** bs 1, 10k context, 1,024 generated tokens, two code runs per boot.
Tokens/s:

| Profile | code | prose | thinking |
|---|---|---|---|
| `27b-nvfp4` | 195.56 / 184.13 | 84.87 | 172.96 |
| `27b` INT8 | 181.21 / 166.42 | 79.07 | 152.74 |
| `27b-fp8` | not probed | not probed | not probed |

### Agent load

Flips per request under a Claude Code agent workload, Qwen3.8-27B, before and after the agent-turn
change (counted over the agent requests in the front logs, 25 September 2026).

| Format | Before | After |
|---|---|---|
| INT8 | 1.36 | 0.21 |
| NVFP4 | 1.34 | 0.20 |

The flips that remain are the long ones (prefills that need P), so the mean time per flip rises
([flip times](#flip-times-s)).

## Mixture-of-experts models

Measured from 23 to 26 December 2026 on development builds, started with
`python -m flliper.launch_server`. The machine is the reference machine plus two Tesla V100 16 GB at
250 W, all cards behind one PCIe 4.0 x16 switch, with a Ryzen 9 5950X and 128 GB of RAM. Mistral 5
Nano does not use the V100 cards.

| | Qwen3.8-Flash-Next | Mistral 5 Nano 95B | Mistral 5 Flash 422B |
|---|---|---|---|
| Weights | NVFP4 experts, 16-bit dense layers | MXFP4 experts, MXFP8 dense layers ([rounded by the server](models.md#weights)) | EXL3 3.0 bpw |
| Draft | DFlash2 | MTP | MTP |
| KV cache / recurrent state | INT8 / FP32 | INT8 / FP32 | INT8 / FP32 |
| Sessions at the same time | up to 8 | up to 8 | up to 2 |
| Decode, 1 session (tokens/s) | 409 / 235 / 142 | 278 | 46.5 / 58.6 / 62.2 |
| Decode, 8 sessions (tokens/s) | 863–963 | 1,000 | – |

Prefill in tokens/s:

| Prompt | Qwen3.8-Flash-Next | Mistral 5 Nano 95B | Mistral 5 Flash 422B |
|---|---|---|---|
| 10k | 5,894 | 11,955 | – |
| 30k | – | – | 1,859 |
| 71k | 7,400 | – | – |
| 163k / 172k | 7,397 | 11,905 | – |
| 200k / 208k | 7,588 | 11,275 | – |
| 294k | – | – | 1,957 |
| 387k / 402k | 6,614 | 9,439 | – |

Time to the first token of a follow-up question:

| New tokens | Conversation | Qwen3.8-Flash-Next | Mistral 5 Nano 95B |
|---|---|---|---|
| about 40 | 163k / 172k | 0.43 s | 0.20 s |
| about 300 | 10k | 0.73 s | 0.15 s |
| about 300 | 71k | 1.24 s | – |

* Prefill is the number of prompt tokens divided by the time to the first token at the client, with
  nothing in the cache. For prompts of 200k and more and for Mistral 5 Flash it is the time of the whole
  request, including an answer of at most 178 tokens.
* Decode is measured at temperature 0 and depends on the text because of speculative decoding. The three
  values of Flash-Next are Python code (8 answers), reasoning (6) and prose (6). In all other decode runs
  code, explanations and stories take turns. Mistral 5 Flash answered short questions (350 tokens).
* With eight sessions, all sessions write without a pause; the figure is the median of the rates the server
  reports. Flash-Next: the range of three runs of 60 seconds (863, 951 and 963). Mistral 5 Nano: two runs of
  30 seconds.
* The three decode values of Mistral 5 Flash are three questions in a row on a topic that is new to the
  server. Experts in use move from host RAM to the cards, so later answers are faster.
* Follow-up times are medians of 3 to 10 questions. One of the ten short questions to Flash-Next took
  6.6 s because its KV cache was read back from disk.

### DeepSeek-V4.1-Flash

Measured on 30 December 2026 on the v0.1.0 tree, eight places for conversations, thinking off. The experts are those of the EXL3
checkpoint or those of Unsloth's GGUF UD-IQ1_S ([how to use them](../basic_usage/deepseek_v4_1_flash.md#smaller-experts-optional)):

| | UD-IQ1_S experts | EXL3 experts |
|---|---|---|
| Decode, 1 session, code / prose (tokens/s) | 262 / 131 | 91 / 64 |
| Decode, 8 sessions at once, four of each (tokens/s) | 342 | 95 |
| Prefill, 92k / 93k (tokens/s) | 7,307 | 5,615 |
| Follow-up question behind it, time to the first token | 0.15 s | 0.33 s |

* Decode at temperature 0: means of three questions each, every one asked once. UD-IQ1_S, answers of 775 to 800 tokens: 265, 256
  and 264 for code, 115, 144 and 136 for prose; at temperature 0.6 it was 255 and 133. EXL3, answers of 644 to 800 tokens: 89, 85
  and 98 for code, 55, 65 and 70 for prose; at temperature 0.6 it was 85 and 65.
* The questions were new to the server, but the experts in use had had time to find their places: it had been up for 35 minutes with
  UD-IQ1_S, for six with EXL3.
* Eight sessions: the middle of the rates the server reported while eight answers were being written at temperature 0: 281, 343, 368
  and 341 with UD-IQ1_S, 46, 87, 103 and 107 with EXL3.
* Prefill as above, nothing in the cache.

A long prompt, time to the first token; three words hidden in it had to come back, and did:

| Experts | Prompt | | In the ordinary way | Through all five cards |
|---|---|---|---|---|
| UD-IQ1_S | 226k, alone | right after a start | 29.3 s | 25.4 s |
| UD-IQ1_S | 234k, beside seven conversations that are being written (they wait until it is read) | after many prompts | 35.8 s | 26.5 s |
| EXL3 | 234k, alone | right after a start | 39.4 s | 33.8 s |

With UD-IQ1_S the ordinary way takes longer once the main card holds the experts of earlier prompts. The server chooses the way by
itself.
