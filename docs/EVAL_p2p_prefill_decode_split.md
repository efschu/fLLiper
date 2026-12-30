# EVAL — P2P outlook: solo-5090 prefill against distributed decode (rig 1)

Rough analysis based. **No re-measuring, no boot,
no GPU.** Everything below is either an already measured anchor (with source)
or a roofline/addition computation on it. The basis for every comparison is the
**current TP=3-uneven-DCP configuration**.

Hardware: 5090 32607 MiB / ~1,79 TB/s / sm120; 2x 3080 20480 MiB / ~0,76 TB/s /
sm86; all PHB, GPU0 on x4, no P2P today. Assumed change: driver update
brings P2P, **3080s only over the small 256-MiB BAR window, 5090 full
32-GiB-BAR** (DESIGN_201, P2P-PRAEZISIERUNG).

---

## 0. Summary in five lines

1. **A solo-5090 prefill contains zero cross-card traffic. P2P applies
   exactly 0 % on that.** The solo path is today already ~3.1x faster than the
   TP=3-Prefill (3510 against 1114 Tok/s per 2048er-Chunk) — and indeed exact, because
   it does not pay the 68-%-Kollektivboden.
2. **The upper bound that P2P can give the TP=3 prefill is the solo
   self.** With collective floor = 0, the window stays = max(rank compute) =
   586,5 ms per 2048 (the 3080s clock) = 3492 tok/s ~ 3510 tok/s solo. The
   entire TP parallelism of the prefill goes today toward compensating the
   slow cards on top.
3. **The 256-MiB window plays no role in the activation handover** (10-20
   KiB per layer limit at bs=1, 5,3 KiB/token KV per 3080 below 4:1:1 — this
   window only binds from ~49k tokens per handover). It is exclusively a
   no chunking, no bandwidth question, and only for GB-class KV movement.
4. **The premise "decode is compute-bound" does not hold.** bs=1 decode is
   bandwidth-/latency-bound; a 4:1:1 split is the prefill-optimal
   compute ratio, applied to the wrong phase. And a *layer* split
   is structurally the wrong tool at bs=1: it adds up stage times,
   while TP adds bandwidths.
5. **The only place where P2P structurally changes this rig** is the
   Collective floor in the TP prefill (+20 to +69 % estimated, hard ceiling +213 %)
   and the new tier rung *peer-VRAM* for COLD KV items. For hot
   KV pages, peer VRAM stays unusable (computation in §5.3).
6. **The 5090 is half idle against its compute ceiling in decode (46-51 % of
   GEMM power), but occupied at 61-68 % against the memory ceiling** — and the
   idle time is interleaved lock-step wait time, no fillable block.
   More layers on top of it was run twice: **+2,8 % (below the
   detection limit) and −13,7 %**. What really fills the idle time is batch
   (427 tok/s @bs16), speculation (2,89x) and a second concurrent lane
   (E 1,440) — §4.1.
7. **The optimum is four-axis, and the four optima are apart:**
   Compute 5,19:1:1 · bandwidth 2,35:1:1 · latency/hops TP=1 solo · max-KV
   ~1:1:1. Today `auto-performance` drives the compromise 1,74:1:1. **P2P
   does not shift any of these optima** — it lifts the prefill curve in parallel
   (level lever, not a structure lever) — §4.2.

---

## 1. The anchors (all measured, source in parentheses)

| Size | Value | Source |
|---|---:|---|
| TP=3 prefill window, FP8, 2048er chunk (cold 21765) | **1837,6 ms = 1114 Tok/s** | CollectiveClock |
| of which 5090: compute / wait | 196,6 / 1641,1 ms |
| of which 3080s: compute / wait | 586,5 / 558,5 · 1251,0 / 1279,3 ms |
| Wait time share per rank | **~68 % of the window** | |
| Shard rebalance 6,1,1 (A/B) | window −7,6 %, floor unmoved (1188,0→1190,7), e2e **+8,2 %**, decode −13,7 %, context −47,9 % | rejected |
| Solo-5090-Prefill, Q3-GGUF, graph, TP=1-Lane | **283 ms/1k = 3534 Tok/s**; 2048er 583,1-583,7 ms = **3510 Tok/s** | Slice B/C |
| Solo-5090-Decode, Q3-GGUF, graph, no-spec | **16,10-16,23 ms/Schritt = 61,6-62,1 Tok/s** | Lane-Spec R6/R7a |
| TP=3-Decode FP8+MTP, bs=1 | 91,92 Tok/s; Verify-Boden 33,65 ms; accept 3,13 | Baseline / Slice C |
| Decode ladder Q6-GGUF+MTP (code/prose) | TP=2 88,38 / 72,22 → TP=3 **118,01 / 98,62** (+33,5 % / +36,6 %) | #73 K-Quant |
# | collective budget in decode (critical GPU time) | **15,8 % (single) / 23,6 % (dual)** | verdict |
| PP hop per layer boundary @bs=1 | 142 us payload + **249 us metadata** (uncached gloo pickle) | DESIGN_201 §1.3/§3.2 |
| PP=2 44/20, Q3, 9313er-context | 44,2 Tok/s | Slice-1-Smoke |
| Nesting coupling (two lanes, byte-shared weights) | 4,2 % Decode / 4,3 % Prefill / 0 % KV | EVAL_272 |
| Concurrency alliance+lane, card equivalent E | Prefill lane 0,974 → **1,130**; decode lane 0,914 → **1,440** | Slice C3 |
| Lane spec caught: verify cost | **~12,5 ms fixed + 3,7 ms per row**; K=1 round 24,77 ms | round 6/R7a |
| RDMA aperture finding (nearest relative) | BAR size moves **nothing**: rc5090 (32 GiB BAR) vs rc3080 (256 MiB BAR) ≤0,02 us delta at every stage | W1 |

Model geometry (from `config.json`, not estimated): 64 layers, `full_attention_
interval 4` → **16 Full-Attention-Layer**, `num_key_value_heads 4`, `head_dim 256`
→ **KV = 32,0 KiB/token at fp8** (64,0 KiB at bf16). Crosscheck: measured
TP=3 pool 883.584 tokens × 32 KiB = 27,0 GiB — matches the logged
8,4-10,5 GB free VRAM. `hidden_size 5120` → Activation per layer limit
**10,0 KiB/Token** (bf16), mit Residual 20,0 KiB.

---

## 2. Scenario 1 — short prefill SOLO on the 5090, decode layer 4:1:1

### 2.1 The prefill itself

| | today | with P2P | load-bearing assumptions | what the probe decides |
|---|---:|---:|---|---|
| Solo 5090 prefill 1k (Q3) | **3534 Tok/s** | **3534 Tok/s (±0)** | A TP=1 prefill performs not a single collective and not a single card transfer | nothing — there is no path on which P2P could act |
| Solo-5090-Prefill 2048 (Q3) | **3510 Tok/s** | 3510 Tok/s (±0) | dito | — |
| Solo-5090 prefill 2048 (Q4) | 3200-3500 tok/s (estimated) | ±0 | prefill is compute-bound; Q4_K vs Q3_K only changes the dequant load | Q4-K quant kernel efficiency on sm120 |
| **Reference: TP=3 prefill 2048** | **1114 Tok/s** | 1343-1884 Tok/s | §3 | collective transport path |

**The solo prefill already wins 3,1x against TP=3 today — without P2P.** The reason
stands in: 68 % of the TP window is collective cost, and the remaining 32 %
are clocked by the 3080s (586,5 ms compute against 196,6 ms on the 5090).
If the 5090 computes the same window alone, it needs ~3 × 196,6 = 590 ms —
measured 583 ms. The computation closes within 1,2 %.

### 2.2 The handover to the 3080 decode layer — here P2P could have an effect

After a solo prefill, the entire KV sits on the 5090; the layers that
decode on the 3080s should be, they need their KV share there. Below 4:1:1 holds
each 3080 **1/6 of the layers → 5,33 KiB/Token** (fp8).

| Prefill length | KV per 3080 | today (host bounce, 6,5/13,4 GB/s D2H+H2D) | with P2P (1 hop) | share of prefill window |
|---:|---:|---:|---:|---:|
| 1024 Tok | 5,3 MiB | ~1,6-2,6 ms | ~0,8-1,3 ms | **0,3-0,5 %** |
| 2048 Tok | 10,7 MiB | ~3,2-5,2 ms | ~1,6-2,6 ms | 0,3-0,4 % |
| 32768 Tok | 171 MiB | ~51-84 ms | ~26-42 ms | 0,3-0,5 % |

**Verdict: P2P does not change anything measurable about the short prefill including handover
(<0,5 %).** The handover scales with the same constant as the prefill
itself; the share stays constantly small.

**Aperture question, answered directly:** 5,3-171 MiB per handover are below the
nominal 256 MiB aperture. The window binds for the first time at
`256 MiB / 5,33 KiB = 49.152 Token` per single handover — and even then
it is a **chunking** question, not a bandwidth question. For the **activations** at the
Layer limits (10-20 KiB at bs=1, ~20 MiB at 2048er prefill chunk) is the
window is 4-5 orders of magnitude too large to ever play a role.
The aperture becomes relevant only during **KV migration and weight/
spill movement in GB class** (§5).

### 2.3 Der 4:1:1-Decode-Layer-Split

A layer split is **sequential** at bs=1: `T = Σ_i f_i/BW_i + Hops`. With
`r = BW_5090/BW_3080 = 2,35`:

| Arrangement | model T/T_solo | Q3-GGUF decode | comment |
|---|---:|---:|---|
| solo 5090 | 1,000 | **61,9 tok/s** (measured) | reference |
| 4:1:1 Layer-Split, 2 Hops | 0,667 + 0,333·2,35 + 2·0,391 ms/16,15 ms = **1,448** | ~42,8 Tok/s | −31 % gegen solo |
| 4:1:1 mit P2P | **1,436** | ~43,1 Tok/s | +0,8 % |
| 4:1:1 with P2P + shape cache | 1,404 | ~44,1 tok/s | +3,0 % |

Supporting assumptions: (a) hop = 142 us payload + 249 us metadata (measured);
(b) P2P removes 60-80 % of the payload stage (host staging + sync), the pure
Wire time for 10-20 KiB is 1-3 us — the rest is fixed cost;
(c) **the 249 us metadata are pickled gloo messages over the host and
are not touched by P2P at all**. The named, unbuilt
shape cache is thus the **bigger** lever than P2P.

**Key point: the price of the layer split is the sequential bandwidth term
(+45 %), not the wire (+5 %). P2P addresses the wrong 5 %.**

---

## 3. Scenario 2 — the AWQ-BF16-INT4 reference checkpoint

### 3.1 Fit computation on 32 GB (5090, 32607 MiB total)

Fixed items (measured anchors): CUDA/process base ~1536 MiB · graphs +
Aktivierungen ~1500 MiB · flashinfer-Workspace ~412 MiB · Prefill-Scratch
~700 MiB · GDN state ~69 MiB per session (3×23 MiB, sizer anchor from the
baseline boot) · MTP/NEXTN head 1500-2684 MiB (the measured 2684-MiB complement
is dominated by `lm_head` 248320×5120).
→ **Fixed block ~5,4 GiB with MTP, ~3,9 GiB without.**

| Checkpoint | Weights | Fixed block | KV remainder | Token @fp8-KV (32 KiB) | Verdict |
|---|---:|---:|---:|---:|---|
| **Q3_K_M GGUF** | 12,87 GiB | 5,4 | **13,6 GiB** | **~445.000** | fits comfortably |
| **Q4_K_M GGUF** | 15,66 GiB | 5,4 | **10,8 GiB** | **~354.000** | fits comfortably |
| Q6_K GGUF | 20,98 GiB | 5,4 | 5,5 GiB | ~180.000 | still fits |
| Qwen3.6-27B-FP8 | 23,3 GiB | 5,4 | 3,1 GiB | ~102.000 | measured **OOM** in the practical boot (slice B: 25 GiB + 4,7 GiB rank-0 floor + 3 GiB lane items > 32,6 GiB) |
| **AWQ-BF16-INT4** | **26,37 GiB** | 5,4 | **0,04 GiB** | **~1.300** | **does NOT fit** |
| AWQ without MTP | 26,37 GiB | 3,9 | 1,55 GiB | ~50.000 | physically on the edge, no usable operating point |

**The reference checkpoint blocks the solo prefill path.** That is not a
Fine-tuning: 26,37 GiB weights leave no room on 31,8 GiB usable VRAM
room for head + graphs + KV. For the solo prefill, **Q4_K_M is the
obvious choice** (10,8 GiB KV remainder = 354k tokens on one card, more than the
half of today's rig pool of 883k).

### 3.2 Prefill tok/s for AWQ, short content

| arrangement | today | with P2P | load-bearing assumptions | what the probe decides |
|---|---:|---:|---|---|
| AWQ TP=3 uneven DCP (the real path) | **1050-1300 Tok/s** | **1250-1550 Tok/s** | anchor FP8 1155,9 Tok/s @1172 Tok; AWQ-marlin dequantizes to bf16 and bypasses the Triton FP8 path of the 5090 (which eats 8 % of the prefill kernel time) → rather at the upper edge | whether P2P touches the collective floor at all |
| AWQ solo 5090 | **not runnable** (§3.1) | not runnable | weights alone 26,37 GiB | — (fit is arithmetic, not a measurement question) |
| *hypothetical*, if AWQ solo fit | 3500-5000 Tok/s | ±0 | Lower bound = measured Q3-GGUF solo number 3510; upper bound = 5090 compute extrapolation 196,6 ms / shard share ~0,5 → 393 ms/2048 = 5210 Tok/s | Kernel efficiency marlin-prefill on sm120 |
| **Q4_K_M solo 5090 (the realizable replacement)** | **3200-3500 tok/s** | ±0 | §2.1 | Q4 dequant cost |

**Verdict for question 2: the robust number for AWQ is 1050-1300 tok/s
(today) or 1250-1550 tok/s (with P2P) — the 3x jump is at the AWQ checkpoint
not reachable, but only via a quant switch to Q4-GGUF.**

### 3.3 What P2P does for TP=3 prefill — the one spot where it really counts

The window is `max(Rang-Compute) + Kollektivboden = 586,5 + 1251 = 1837,6 ms`.
The floor is **immune** to shard redistribution (1188,0 → 1190,7 ms
at −7,6 % window, e2e anyway +8,2 % — rejected). It is therefore the only
remaining attack surface, and P2P is the first candidate for it.

| assumption about the floor | window | tok/s | delta to today |
|---|---:|---:|---:|
| today (host-staged collectives) | 1837,6 ms | 1114 | — |
| P2P removes 25 % of the floor | 1524,8 ms | 1343 | **+20,6 %** |
| P2P removes 60 % of the floor | 1087,1 ms | 1884 | **+69,1 %** |
| Boden = 0 (physische Decke) | 586,5 ms | 3492 | +213 % |

Die 25-60-%-Spanne stuetzt sich auf den GDR-Befund, dass ohne Direktpfad
**~86 % of collective cost is host staging** (cross-rig measured —
intra-rig the share is unknown and that is exactly the probe question). The ceiling
is remarkable: **perfect P2P brings the TP=3 prefill exactly to the
solo-5090 number**, because then the 3080s set the clock. More is not
structurally possible with this card mix.

---

## 4. Honest check of the "compute-bound" premise

| Phase | Binding | Evidence | Consequence for the split ratio |
|---|---|---|---|
| Prefill | **compute-bound — premise holds** | 5090 196,6 ms vs 3080 586,5 ms compute for similar shards; SM-saturating (C3: two SM-saturating loads cannot both run at full capacity) | 4:1:1 is approximately the right ratio — **for the prefill** |
| Decode bs=1 | **bandwidth-/latency-bound — premise does NOT hold** | TP=2→TP=3 measures +33,5 %, bandwidth addition predicts +29,8 % (4 pp); GDN kernel = 1,49-1,84 % of the decode wall; collectives 15,8 % | ratio must be ∝ bandwidth (2,35:1:1), not ∝ compute (4:1:1) — **and the mechanism must be TP, not layer split** |

So the 4:1:1 number is the **prefill-optimal ratio, to which
decode phase applied**. Under a layer split it is doubly unsuitable:
wrong ratio, and a mechanism that adds stage times instead
Bandwidths (DESIGN_201 §3.3: "PP is by construction exactly S times worse
as ideal TP"). The layer split only earns its slot via
**Capacity**, never over speed.

---

## 4.1 The 5090 is half idle in decode — what does "more layers on it" bring?

The observation is correct, but it argues against a
other axis than suspected, and the crosscheck has already been run twice
worden.

### 4.1.1 Where the "50 %" come from — and where NOT

**Not from `utilization.gpu`.** The counter reads **90-93 % on all** in decode
three cards**, in both A/B arms; it is explicitly used as a wait proxy
logged as useless (decode kernels are small and back to back, the
counter saturates). The sensitive axis is board power.

Against the own calibration anchors per card (idle / membw / GEMM):

| Card | idle | membw anchor | GEMM anchor | decode measured | vs GEMM | vs membw |
|---|---:|---:|---:|---:|---:|---:|
| **5090** | 47,8 W | 434 W | **576 W** | 265 W / 278-293 W (rankwait) | **46-51 %** | 61-68 % |
| 3080 | 73,2 W | 303 W | 319 W | 276 W | **87 %** | 91 % |
| 3080 | 72,5 W | 290 W | 319 W | 276 W | 87 % | 95 % |

**This is the "50 %": the 5090 is at ~46-51 % of its own
GEMM ceiling, the 3080er at 87 %.** Against the *memory* ceiling the distance is
significantly smaller (61-68 % versus 91-95 %). Precisely this signature — far from the
compute ceiling, closer to the memory ceiling, and neither fully exploited — is a
**latency-bound** operating point: too few concurrent memory requests to
to saturate GDDR7, and by orders of magnitude too little arithmetic for the SMs.

Zweiter Punkt, der die Frage entschaerft: die 5090 traegt heute schon **46,5 %
compute share** instead of the evenly distributed 33,3 % (`--rank-mlp-ratio [6,1,1]`,
auto-performance) — and in doing so draws the **least** performance at bs=16
(222 W against ~240 W each for the 3080s) and is in **every** batch bucket and in
both spec configurations the most J/token-efficient card (bs=1 5,96 against
5,93/6,05; bs=16 0,51 against 0,59/0,60). The concentration has thus already
stattgefunden.

### 4.1.2 The idle time is not a block that can be filled

Within a lock-step TP step, the idle time is **interleaved**, not
zusammenhaengend:

* During the MLP segment (217,7 us) **the 3080s idle** — measured
  451/454 ms of 1600 ms span (28 %) spinning in NCCL kernels, "by design",
  because `[6,1,1]` concentrates the MLP on the 5090.
* The **clock** is still set by GPU2 (3080): *"under lock-step TP the slowest rank
  sets the pace, and that rank is GPU2"* — also das Attention-/KV-Segment.

More layers on the 5090 thereby extend **exactly the segment in which the
3080s wait anyway**, and does not shorten the segment that binds. The
gain only kicks in once the segments balance out — and beyond that
beyond that, the 5090 itself becomes the clock source.

### 4.1.3 Two crosschecks already run in exactly this direction

| A/B | what was shifted | effect decode | side costs |
|---|---|---:|---|
| `rankwait` capacity `[2,3,3]` → perf `[2,1,1]` | KV share of the 5090 **doubles** | **73,84 → 75,89 Tok/s = +2,8 %** | 5090 +5,5 % power draw; the effect lies below the A/B's own resolving power (≤3 % "by construction" not resolvable) |
| Prefill rebalance to `6,1,1` | MLP concentrated even harder | **−13,7 %** (ms/Verify +14,4 %) | context **−47,9 %**; prefill e2e anyway +8,2 % → **rejected** |

**Both times the work demonstrably moved** (the 5090 measurably draws
more performance), and both times it did not result in **any** system throughput.
This is the most robust part of the answer: the direction is not untested,
it has been tested and has not paid off.

### 4.1.4 What the model says about residual potential — and where the gap lies

Lock-step optimum is `s_r ∝ c_r`. Today `s_5090 = 46,5 %`;
bandbreitenproportional waeren `1,79/3,31 = 54,1 %`, compute-proportional
(sm120 ~2,4x sm86) ~54,5 % — both axes point to **~54 %**.

```
heute      t_5090 = 0,465·W/1,79 = 0,2598·W ;  t_3080 = 0,2675·W/0,76 = 0,3520·W  → max 0,3520·W
balanciert t_5090 = 0,541·W/1,79 = 0,3022·W ;  t_3080 = 0,2295·W/0,76 = 0,3020·W  → max 0,3021·W
Gain on the compute segment: 1,165  →  +16,5 %
```

At a compute share of ~60 % of the decode step, that's **+5 to +10 %
e2e** — against measured +2,8 % (below the significance limit) and −13,7 %. The
Gap between model and measurement has two named causes, and neither of them
is "more layers":

1. **The split axes are coupled to the KV capacity** — `6,1,1` costs
   47,9 % context, and the alliance KV will be limited by the tightest rank anyway
   dimensioned (the 1444 MiB that the speed dial frees up on the 5090,
   do not move `max_total_num_tokens`).
2. **The 5090 runs a handicapped kernel path**: 44 % of its
   decode kernel time runs through the Triton `_w8a8_block_fp8_matmul`, while
   the 3080s use cutlass/cublas — in the validation log as *"the largest
   single-rank lever currently known on this rig"* . As long as that stands,
   more work on the 5090 is more work in the slow path.

### 4.1.5 The load case — here part of the answer turns

The question explicitly targets the load case, and there the
the picture in **three** points in favor of the 5090 — but only one of these is
"mehr Layer":

| lever under load | measured | why it really fills the 5090 idle time |
|---|---:|---|
| **Batch instead of layer** | 40 → **427 tok/s** (bs=1 → bs=16), 5090 the most efficient card in every bucket | GEMM-`M` grows; that's exactly what saturates the idle SMs. FP8 scales 1→8 sessions **7,2x** (nearly linear) |
| **Speculation (MTP/adaptive)** | 40,3 → **90,7 / 116,3 Tok/s** (2,25x / 2,89x), board power 640 instead of 729 W | Verify is a multi-line forward = artificial batch. Largest measured converter of 5090 idle time into tokens |
| **second concurrent lane on the same card** | card equivalent **E 1,440** (decode lane) vs 0,914 serial = **+57,5 %** | The gap is filled by an *independent* load instead of more layers of the same lock-step round |
| more layer/shard on the 5090 | +2,8 % (below significance limit) / −13,7 % | extends the segment in which the 3080s wait anyway (§4.1.2) |

And the P2P reference, because that's the actual question of this document:
**the collective budget grows with the load** — 15,8 % (single) to **23,6 %
(dual)** of the critical GPU time. The decode lever of P2P is in the load case
so bigger than at bs=1:

| operating point | collective budget | P2P decode outlook |
|---|---:|---:|
| bs=1 | 15,8 % | **+5 bis +12 %** |
| Lastfall (dual/concurrency) | 23,6 % | **+8 bis +18 %** |

### 4.1.6 Answer in one sentence

The 5090 is half idle in decode against its **compute ceiling**, against the
**memory ceiling** but ~2/3 occupied, and its idle time is interleaved
lock-step wait time instead of a fillable block — more layers extend
therefore the wrong segment (measured +2,8 % or −13,7 %), while batch,
speculation and a second concurrent lane demonstrably the same idle time
into throughput (up to 427 tok/s, 2.89x, E 1,440). The only still open
# "more work on the 5090" items is the shift from 46,5 % to ~54 %
compute share (model: +5-10 % e2e) — and that only makes sense **after**
the cutlass FP8 path for sm120 has replaced the 44-%-Triton share.

---

## 4.2 The optimum is four-axis — and the four optima point apart

Clarification 2026-07-29: there is one optimum each for *utilizable
compute*, for *memory bandwidth*, for *latency/hops* — depending on phase
weighted differently — and during prefill additionally depends on **which
max-KV one actually wants**. That's exactly how it is, and the four optima lie
demonstrably at four different points on this rig.

### 4.2.1 Calibrating the axes (from measured points, not from the datasheet)

From the compute time per rank, 2048er chunk, and the measured compute share
0,4648 of the energy dataset:

```
5090:  s = 0,465  →  196,6 ms   →   t5(s) = 422,8 ms · s
3080:  s = 0,2675 →  586,5 ms   →   t3(s) = 2192,5 ms · s
                    Compute-Kapazitaetsverhaeltnis  5090 : 3080 = 5,19 : 1
                    Bandbreitenverhaeltnis (Datenblatt) 1,79/0,76 = 2,35 : 1
```

The compute ratio is **more than twice as spread out as the
bandwidth ratio** — that's where the whole conflict comes from.

### 4.2.2 Die vier Optima, ausgerechnet

| axis | target function | optimum | `s_5090` | ratio |
|---|---|---|---:|---|
| **Compute (Prefill)** | `min max_r s_r·W/c_r` | `s ∝ c` | **0,722** | **5,19 : 1 : 1** |
| **Bandbreite (Decode)** | `min max_r s_r·W/b_r` | `s ∝ b` | **0,541** | **2,35 : 1 : 1** |
| **Latency / hops** | `min N_koll·τ(N)` or `min H·(142+249 us)` | fewest ranks | — | **TP=1, solo** |
| **max KV** | `max N·min_r (V_r − fix_r(s_r) − s_r·W)` | `min` scratch, `max` headroom of the tightest rank | **~0,33** | **~1 : 1 : 1**, all cards |
| *heute (auto-performance)* | — | — | *0,465* | *1,74 : 1 : 1* |
| *user suggestion* | — | — | *0,667* | *4 : 1 : 1* |

The reason for the KV row is measured and not modeled: the prefill-
Scratch **scales with the MLP shard** (`6,1,1` no longer boots at reserve
3000, needs 4500,2700,2700), and the fleet KV is set by the **tightest rank**
dimensioned. Concentration therefore costs twice: more scratch on the
target card, less headroom minimum across the group. Evidenced by the
measured **−47,9 % context** at `6,1,1`.

### 4.2.3 The trade-off as a worked-through curve

`Fenster = max(422,8·s5 ; 1096,3·(1−s5)) + Kollektivboden 1251 ms` (the floor is
immune to redistribution), decode as a bandwidth model with
Compute share ~60 % of the step, context linear between the two measured
points (0,465 → 883k; 0,750 → 460k) interpolated:

| `s_5090` | Verhaeltnis | max-Compute | **Prefill Tok/s** | **Decode vs Optimum** | **max KV (Token)** |
|---:|---|---:|---:|---:|---:|
| 0,333 | 1:1:1 (even) | 731,0 ms | 1033 | −21 % | **~1.079k** |
| **0,465** | **1,74:1:1 (today)** | **586,5 ms** | **1114** | **−8 %** | **883k (measured)** |
| 0,541 | 2,35:1:1 (**Decode-Opt**) | 503,2 ms | 1167 | **Optimum** | ~770k |
| 0,667 | 4:1:1 | 365,2 ms | 1267 | −12 % | ~583k |
| **0,722** | **5,19:1:1 (Prefill-Opt)** | **305,1 ms** | **1316** | **−17 %** | **~502k** |
| 0,750 | 6:1:1 (run) | 317,1 ms | 1327 | −19 % (**measured −13,7 % vs. today**) | **460k (measured)** |

**Validation of the model on the one row that was really run:**
at `s5 = 0,75` the bandwidth model says **−11,7 %** decode compared to today
ahead, measured **−13,7 %**. Two percentage points deviation on a
independently derived curve — the axes are correctly calibrated.

**The curve reads like this:** from even to prefill optimum, prefill gains
**+27 %** and the context loses **−53 %**; the decode has its own
Optimum in the middle at 0,541 and falls off on **both** sides. There is
no point at which two of the three are optimal at the same time.

### 4.2.4 What that means in practice — three rules

1. **The max-KV one wants is the input parameter, not the
   result.** It chooses the admissible `s5` range, and only within that may you
   seek the phase optimum. Whoever needs 883k tokens may use `s5 ≤ 0,465` — then
   the prefill is capped at ≤1114 tok/s, no matter what the compute axis says.
   Whoever gets by with 500k buys +18% prefill with it and pays 9% decode.
2. **Latency optimum and KV optimum are diametral** (TP=1 against TP=3 even) —
   that is not an ugliness, it **is** the KV pressure staircase from result 9: it's just that
   runs on the latency-optimal rung for as long as the KV allows, and
   rises under pressure toward the capacity optimum. The staircase is thus exactly
   the trajectory through this four-axis field, not a separate feature.
3. **A single `s` cannot serve prefill and decode at the same time** —
   the optima are 0,541 vs 0,722 apart. The resolution is not a
   trade-off value, but rather **two simultaneous geometries on the same bytes**
   (§6): a prefill-concentrated lane and a bandwidth-balanced
   decode group, byte-shared over the nesting. The compromise value 0,465, which
   `auto-performance` chooses today is exactly the symptom of the fact that the
   runtime so far has to choose **one** `s`.

### 4.2.5 Where P2P intervenes in this field

On **one** of the four axes, namely the one that dominates everything today:

| Axis | Effect of P2P |
|---|---|
| Compute | **none** — kernel time per rank stays as it is |
| Bandwidth (intra-card) | **none** — GDDR rate does not change |
| **Latenz / Kollektive** | **die einzige** — Boden 1251 ms von 1837,6 ms; −25 bis −60 % geschaetzt |
| max KV | **indirectly**: new tier rung peer-VRAM for cold items, ~+10 % pool (§5.3) |

**The consequence is the most interesting statement of this section:** because P2P
only lowers the collective floor, and the floor is an **additive, `s`-independent**
term is, P2P does not shift **a single one of the four optima** — it lifts the whole
prefill curve in parallel. With a floor lowered by 40 % the same
Rows: even 1300, today 1516, decode-opt 1631, 4:1:1 1899, prefill-opt 2010
tok/s. The ranking and all trade-off ratios stay identical. **P2P
is thus a level lever, not a structure lever** — it makes every choice in
this table better, but it does not change which one should be hit.

---

## 5. Scenario 3 — Propagation over the KV pressure staircase (DESIGN_201 result 9)

### 5.1 The staircase, with numbers at each rung

| Rung | Prefill | Decode | KV capacity | Effect of P2P |
|---|---:|---:|---:|---|
| **0 — TP=1-lane solo 5090** (Q3/Q4) | **3510 Tok/s** (measured) | **61,9 Tok/s** (measured, no-spec) | 445k (Q3) / 354k (Q4) tokens | **0 %** — no cross-card traffic |
| **1 — TP=2** (5090 + x8-3080 = cuda:2) | ~1370-1580 Tok/s (model) | ~88 Tok/s (model ×1,42; measured Q6+MTP 88,38) | ~2/3 of the TP=3 pool | Floor smaller (2 ranks) → +15-45 % prefill |
| **2 — TP=3 uneven DCP** | **1114 Tok/s** (measured) | ~115 Tok/s model; measured Q6+MTP **118,01**, FP8+MTP **91,92** | **883k Token** (measured) | **+20-69 % Prefill**, **+5-12 % Decode** |

Model factors for the decode (bandwidth addition, ideal): solo 1,00 / TP=2
1,42 / TP=3 1,85. The measured step TP=2→TP=3 confirms the model at 4
percentage points — **TP scales on this rig almost bandwidth-proportionally, the
collective floor does NOT eat the decode**. That's exactly why the
decode outlook from P2P small: the upper bound is the measured collective budget
of **15,8 % (bs=1) / 23,6 % (dual)** of the critical GPU time, and P2P removes
of which only the host-staging share → realistically **+5-12 %**.

**With P2P, the staircase becomes asymmetric:** the climb costs less
Prefill speed as today (the prefill penalty per rung shrinks), while the
decode gain per rung stays practically unchanged. That makes the climbing
cheaper under KV pressure **and shifts the hysteresis threshold from result 9**
downward — a real but secondary effect.

### 5.2 "What happens if only the 5090 decodes"

| | Prefill | Decode bs=1 | KV-Pool |
|---|---:|---:|---:|
| TP=3 uneven DCP (heute) | 1114 Tok/s | 91,9-118 Tok/s | 883k Token |
| solo 5090 (Q3/Q4) | **3510 Tok/s (+215 %)** | **61,9 Tok/s (−34 bis −48 %)** | 445k / 354k Token |

**Solo is a prefill/TTFT machine, the group a decode machine.** Who
lets the 5090 decode alone, buys 3,1x Prefill for ~40 % Decode and the
half capacity. P2P shifts **nothing** in this swap (§2.1, §5.1
Sprosse 0).

### 5.3 Peer-VRAM as a new tier rung — and its hard limit

P2P opens up in the tier ladder from result 8 (own VRAM → **peer-VRAM** →
host RAM → remote RAM) a new rung. Two computations on this:

**Where it pays off.** It is measured that the group's KV from the tightest rank
is dimensioned, and those are the 3080s — 1444 MiB, which the speed dial applies to
that the 5090 frees up do not change `max_total_num_tokens` (slice C). Could the
3080 ranks park cold KV pages on the 5090 reserve (~1,4-3,3 GiB measured
free), that would be `2,8 GiB / 32 KiB ≈ +90k Token`, so **roughly +10 % Rig-Pool**
— and the good direction: writing happens to the **5090 with full 32-GiB BAR**,
not through the 256-MiB window.

**Where it does NOT pay off.** For *hot* KV pages, peer VRAM is unusable:
attention reads the whole history at each step. At 32k context = 1 GiB KV; were
of that 10 % remote, that costs per decode step `100 MiB / 6-13 GB/s = 8-17 ms`
against a 16 ms step. **P2P makes the move ~2x cheaper, makes
remote KV not hot-readable, though.** Peer VRAM thus strictly stays a
spill/session offload class, just like host RAM — only one hop
closer and without consuming host RAM bandwidth (the expert streaming
and need spill anyway).

### 5.4 Direction choice — the one concrete consequence of the window asymmetry

Because the 5090 has full BAR and the 3080s only 256 MiB, each
GB-class movement as **"the small card pulls/writes into the big one"** to
formulate, not the other way around. The related measured finding supports the
Direction question: on the RDMA path, the switch path costs only
+2,8 %, for non-posted reads **+53 %** — direction is on this rig
more expensive than size. The test must measure both directions separately per pair.

---

## 6. "Optimal shifted for each application" — what that concretely means

There is **no** single split that optimizes both phases; the optima
point in opposite directions:

| Phase | Optimum | Why | measured evidence |
|---|---|---|---|
| Prefill (compute-, SM-bound) | **Concentration on the 5090, TP=1** | every additional rank brings the 3080 clock (586,5 ms) and the collective floor (68 %) with it | 3510 against 1114 Tok/s |
| Decode bs=1 (bandwidth-bound) | **TP over ALL cards**, shard ∝ bandwidth; never layer split | TP adds bandwidths, PP adds times | Ladder 62 / 88 / 118 tok/s |

The configuration that delivers both at the same time is thus **not a
better ratio, but two simultaneous geometries on the same bytes**
— exactly the multi-group runtime: a TP=1 prefill/PD lane on
of the 5090 next to the TP=3 decode group, weights byte-shared over the nesting.
The costs are quantified and small:

* Nesting-Kopplung: **4,2 % Decode / 4,3 % Prefill / 0 % KV** (EVAL_272);
* Nebenlaeufigkeitsgewinn: Kartenaequivalent **E 1,130 Prefill-Lane / 1,440
  decode lane** against 0,974/0,914 serial (slice C3);
* Price of the protected class below real concurrency: **+9,7 %**,
  identified as the root cause of SM contention (`prefill_wait_ms` = 0,01 ms).

**P2P does not change this recommendation.** It stands today already, without P2P, and
the figures for it are measured, not estimated. P2P only improves the
Association prefill (§3.3) — exactly the path that this arrangement would take anyway
umgeht.

---

## 7. What the probe run alone decides

1. **Does Allreduce/Broadcast even run device-direct under this P2P?**
   The entire §3.3 gain (+20 to +69 % TP-prefill) depends on this. NCCL has
   on this rig never uses the BAR; whether it does so with P2P is open.
2. **Effectively usable aperture per directed pair** (nominal 256 MiB is a
   upper bound, not a promise). For everything in this analysis except
   GB-class KV migration the answer is irrelevant — that is itself a
   Result: **the aperture must not dominate the build decisions.**
3. **Cost of a window remap** (us or ms?). Decides whether
   aperture chunking over rejection>aperture the right default policy
   is. With 40 chunks per 10-GiB KV migration, even a ms remap
   vernachlaessigbar.
4. **How much of the 142-us payload stage per hop really falls away?** The
   249 us metadata definitely does not go away — the shape cache stays the
   bigger, independent levers.
5. **Direction asymmetry per pair** (§5.4), separated for read and write,
   root port vs. switch card.

Not to be measured, because it is decided arithmetically: the fit table in §3.1 and the
Finding that a solo prefill has no transfer path for P2P to act on
koennte.

---

## Geltungsbereich

Applies to **this rig** (5090 + 2x 3080, PHB, GPU0 on x4) and **this model**
(Qwen3.6-27B, 64 Layer, 16 Full-Attention-Layer, hidden 5120). Alle
P2P numbers carry the caveat from DESIGN_201 P2P-PRAEZISIERUNG: aperture and
transport path are unknown until tested, and nothing here is to be taken as an expectation
formulated, which the probe is expected to confirm. The non-P2P numbers are measured
and stand independently of it. This rig is the lower bound: a rig with NVLink or
full lanes shifts every collective statement — no verdict on P2P as
Konzept.
