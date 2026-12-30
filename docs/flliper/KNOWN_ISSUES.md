# Known issues and limits

[← README](../../README.md)

Every figure is **measured** on the reference machine (1× RTX 5090 at 400 W, 2× RTX 3080 at 230 W,
container unless noted) on release-candidate builds from September 2026, or is explicitly marked
**model** (a projection). Only what has the date 30 December 2026 was measured on the v0.1.0 tree. Items that name an
environment variable, flag or setting that is "built, default off" describe code that exists in the
tree but whose effect has not been measured on a real machine.

## Another program on the main card can stop the server

If another program takes memory of the main card while DeepSeek-V4.1 reads a prompt, the server may stop; the
other models are not protected against it either. Conversations that were finished come back from the disk after
a new start. To avoid it, say before the start how much memory the other program needs, for example with
`RESERVE_MIB=4000` ([how](../basic_usage/deepseek_v4_1_flash.md#good-to-know)), for Qwen3.8-27B with
`--user-reserve-mib` ([how](quickstart.md#keeping-vram-free-for-your-own-programs)).

## DeepSeek-V4.1: one line in the log after which you should restart the server

If the log of DeepSeek-V4.1 says `still in use when its experts came home`, restart the server, because a card could
compute with a wrong expert from then on. We have never seen this line, in 314 cases in which it could have come.

## Mistral 5 Flash 422B: little memory is left when a third conversation begins

When a third conversation begins beside two that are being answered, very little of the RTX 5090's memory can be free
for a moment: 101 MiB in one run on 30 December 2026, without an error. Should it run out, the server may stop. With
`RESERVE_MIB=500` in front of the start command the new conversation waits until that much stays free.

## On a nearly full disk hardly any conversation is kept

The server keeps 35 GB of the disk free; when less is free it deletes the oldest conversations, and up to 2 % of
`POT_GB` more than it has to, 5.6 GB at the default of 280. If only a few GB are left for conversations, nearly all of
them go at once and are read again from the beginning when they go on. Leave at least 55 GB free, or set `POT_GB`
(Qwen3.8-27B: `FLLIPER_L3_POT_GB`) to what the disk has room for beside the 35 GB.

## Transport

### NCCL transport is slower than barlink

`FLLIPER_TRANSPORT=nccl` works as a fallback for hosts without the barlink chain, but decode is
slower on PCIe hardware without GPUDirect P2P.

* **Measured:** decode step time +16 to +18 % on every probe and every rank (step period 32.52 →
  37.66 ms), one pair of boots with the same probes, 25 September 2026. At constant speculative
  acceptance that is about **−13 to −15 % decode throughput**.
* **Cause:** one bs-1 decode round issues 217 collectives (129 all-reduce of 80 KiB, 48 all-gather,
  16 all-to-all of 96 KiB, 24 in the draft). Without GPUDirect P2P, NCCL runs them over host shared
  memory at about 25 µs each; barlink runs them over BAR1. This is a pure transport cost, **not a
  correctness defect**: outputs and flips were correct on NCCL (generation test, needle test at 148k
  MATCH).
* A fusion of the DCP collectives (217 → 185 collectives per round, bit-identical) is built but not
  merged or measured; **model:** −0.3 to −1.4 ms per round.
* The raw decode probes of that pair differed by −13 % (code) to −40 % (prose). The −40 % is not a
  transport cost: the barlink run contained one 40-round window of unusually high prose acceptance
  (accept length 6.53); without it acceptance was equal (prose 2.17 vs. 2.15).
* NCCL has **not been accepted on the current CUDA 13 image.**
* Not supported on purpose: `NCCL_P2P_DISABLE` changes, `NCCL_PROTO=LL128` (no 128-byte atomicity over
  PCIe/SHM), custom all-reduce, symmetric memory and MSCCL++ (they need CUDA IPC peer access; forced
  P2P corrupts silently on this hardware).
* Co-locating several ranks on one card needs NCCL 2.30 or newer; the image ships NCCL 2.28.9, so
  co-location is refused at launch.

### Conversations of the 27B that do not fit on a card go through host memory

At a flip the K/V and the recurrent states of the 27B's conversations go straight from card to card,
in both directions, as its weights do ([how much room there is](features.md#features-in-detail)).
What does not fit on a card goes through host memory, and so does a flip whose direct way fails. The
answers are the same, and the log names it (`PDFLIP-DIRECT`).

* On the way back to prefill those conversations go along that somebody waits for. When nobody
  waits, the one used last goes, and those before it up to 65,536 tokens together. The others are
  read from host memory when they go on.
* `-e FLLIPER_PDFLIP_DIRECT_HANDOVER=0` switches the direct way from prefill to decode off,
  `-e FLLIPER_PDFLIP_DIRECT_BACK=0` the one back.

### Some flip lanes fall back to host staging

In two accepted boots in September, three of twelve P-group flip lanes connected to host
staging instead of BAR1 (`connect: no window served`). The flips completed; the lanes are slower.
The cause has not been analysed. On 30 December 2026 it did not happen: in 131 flips of three boots, one
of each format, no byte of the weights went through host memory.

## Decode output over barlink is not bitwise deterministic

The D group's output over barlink is not bitwise reproducible from run to run. Because speculative
decoding compares draft and target tokens, **acceptance varies by about 3–10 % between runs of the
same probe, and decode tokens/s comparisons are noisy**. Example, INT8 prose at 10k, bs 1, four
boots on 26 September 2026: 73.20, 74.88, 77.24 and 79.07 tokens/s.

* **Cause, part 1 (fixed):** the barlink *oneshot* all-reduce summed the ranks' bf16 partials in a
  rank-dependent order, so the ranks of one group could hold different bytes after the same reduction.
  A CPU test (bf16 emulation of the kernel's per-add rounding) shows that the old order is
  rank-dependent and the new one is not. Every rank sums 0..R−1 now
  (`FLLIPER_BARLINK_BAR1_CANON_ORDER`, on for the 27B; `0` = the old
  order). What this alone changes in the figures above has not been measured. Mesh and ring reductions
  have always handed every rank the same bytes.
* **Cause, part 2 (remaining):** bf16 summation order in the reductions themselves, which differs
  from the single-GPU order by construction.
* **Consequence:** compare configurations by **step time** (ms per decode round, per rank), not by
  tokens/s; compare tokens/s only within one boot or pooled over several runs.

## NVFP4: the old in-place Marlin path is broken and refused

The old NVFP4 path of `--fp4-gemm-backend native-mixed`, in which the 3080 ranks ran Marlin W4A16
with the weight content permuted in place around every flip
(`FLLIPER_FP4_NATIVE_MIXED_SM8X=marlin`), **serves wrong output on the current tree**.

* **Measured:** needle test MISS after the first flip (prefill ladder 1 of 9 MATCH), 8 failed
  decode-ladder repetitions, about 35 tokens/s at 10k context (degenerate; the default path did
  84–176 tokens/s at 10k with needle test MATCH).
* The 5090 ran its normal native W4A4 kernel (`flashinfer_cutlass`) in that boot.
  `FLLIPER_FP4_NATIVE_MIXED_SM12X=marlin` does not exist: the tree refuses it at load, so the 5090
  was never on Marlin.
* **Guard:** `FLLIPER_FP4_NATIVE_MIXED_SM8X=marlin` is refused at load with a named error
  (`NVFP4-SM8X-MARLIN-GUARD`) unless `FLLIPER_FP4_ALLOW_BROKEN_SM8X_MARLIN=1` is set, for diagnosis
  only. The default (`FLLIPER_FP4_NATIVE_MIXED_SM8X=w4a8`, INT8 tensor cores on the native bytes) is
  unaffected.
* **Cause (found in the code, fixed in this tree, not re-verified on a GPU):** the wake converts
  target and draft separately and re-stamped every layer as native first. The DFlash2 draft's
  `lm_head` IS the target's module, so the draft call permuted the already-converted head a second
  time: in that boot the D ranks converted 149 layers (2591 MiB) to native before each sleep but
  129 + 21 = 150 layers (2819 MiB) back to Marlin after each wake, and the needle test missed from
  the first flip on. `flagged_layers` / `model_to_marlin` now take one caller-owned id set that the
  wake hook shares across the models (`weight_updater._pdflip_nvfp4_marlin_after_wake`), so a shared
  layer is converted once. CPU tests are red without and green with the fix
  (`test_nvfp4_marlin_inplace.py`: shared layer over three flips returns to the load-time Marlin
  bytes; a layer already done is skipped). No boot has run it since, so **the guard stays** for the
  dense native-mixed path until one `FLLIPER_FP4_ALLOW_BROKEN_SM8X_MARLIN=1` boot shows 149 layers
  to native, 129 + 20 back, and the needle MATCH.
* **Not affected:** the NextFlash NVFP4 checkpoints (nvidia and dealignai). The class needs a DENSE
  NVFP4 linear or an NVFP4 `lm_head` (only those are stamped for the in-place permutation; MoE
  experts never are) shared by target and draft. Both NextFlash exports keep `lm_head`,
  `embed_tokens`, attention, linear attention, router, shared expert, hyper connections, PLE and
  vision in BF16 and quantize only `mlp.experts`; their experts run through the MoE Marlin repack
  (`marlin_utils_fp4.prepare_moe_nvfp4_layer_for_marlin*`), which is a different path, needs no
  flip-time permutation and is not behind this guard (needle MATCH 5/5 in the f2, f3 and d1 boots).

## Flip times

* **The first flips of a boot take longer:** 1.2–1.4 s from P to D and 1.6–3.2 s from D to P, later
  ones about 1 s (30 December 2026, [all figures](performance.md#flip-times-s)). Send one warm-up
  request after `serving`.

### Long waits under agent load

Under agent load on the 27B line, the time from a request's arrival until P was awake reached 113 s
in September 2026. End to end it was typically 66–70 s, and about 180 s in the worst case. The
[rules for a flip](SCHEDULER_RULES.md) are others since then, and this load has not been measured
again. There is no hard cap on the D→P latency in this release.

## Census stall of several seconds on long prompts

On long prompts the producer-phase census (a diagnostic ledger of 524,288 keys) evicts its oldest
entries in a way that becomes quadratic once the ledger is full, and the scheduler thread stalls
inside it.

* **Measured:** 6.3 s in the 240k P→D flip of one NVFP4 boot, 4.9 s in one of the chunk-ladder
  boots, 0.5 s in the D-reshard boots. **Model:** 5–8 s at 128k–240k context. The reported
  `LOAD-DEVICE 0.89 GB/s` of those flips is the same stall, not a slow transfer.
* **Fix:** O(1) eviction (`FLLIPER_PDFLIP_CENSUS_O1_EVICT`, on for the 27B;
  `0` = the old way). Same contents, order and counters, pinned by a test; 5.69 s → 0.19 s for
  that state on a CPU, not measured by itself on a real machine.
* **Workaround:** `--match-refusal-census-every 0` disarms the census (a diagnostic record; with it
  disarmed its writers are no-ops).

## Rare 0.5 s decode hiccups

Decode occasionally stalls for about 0.5 s in a single round. The cause is open; Python garbage
collection in the scheduler is the leading suspicion, not proven. What stands in memory once the
server is up is therefore kept out of the collector's way (`gc.freeze()`), for every model with a start
command or a profile; `FLLIPER_PDFLIP_GC_FREEZE=0` = not. A rank-side GC instrument
(`--gc-warning-threshold-secs` > 0, default off) and the upstream `FLLIPER_LOG_GC=1` show what is left.

## Host RAM per profile

The entrypoint warns below the host `MemAvailable` threshold of the profile and starts anyway; the
container memory cap must be set with `--memory` and an equal `--memory-swap`.

| Profile | `MemAvailable` ≥ | Container cap | Basis |
|---|---|---|---|
| `27b*` | 80 GiB | 104g | peak 70.1 (INT8) / 71.7 GiB (FP8) incl. host base load, plus headroom; the cap is an upper limit, it does not set memory aside |

`/dev/shm` counts against the container cap.

## Prefill stage cut depends on the power limit

The P group's layer cut across the three cards follows each card's measured compute speed, which
depends on its power limit (reference: 5090 400 W of 600 W, 3080 230 W of 320 W). A cut calibrated at
these limits is unbalanced on a machine with other limits. The cut is configurable, not hard-wired;
recording the power limit in the stage model and in every calibration record, so that a stale record
is named instead of silently used, is built but not merged.

`27b` and `27b-fp8` work the cut out at the start, from the speed of the cards: 44/11/9 and 44/10/10
layers on the reference machine. `27b-nvfp4` has a fixed one, 49/8/7.

## 27B formats and features

* **FP8** runs weight-only (W8A16 Marlin) on all cards, so its prefill is slower than the one of INT8.
* **NVFP4 draft trade-off.** `27b-nvfp4` uses the NVFP4 DFlash2 draft by default. Against the W8
  draft it gives +2.1 % D KV capacity (1,019,520 vs. 998,176 tokens) but lower acceptance (length 3.73
  vs. 3.98) and −3 to −8 % decode (one native boot). The W8 draft stays selectable via
  `FLLIPER_DRAFT`.
* **D resharding** (`--d-reshard wake`) depends on the format (measured on 26 September 2026, per-depth
  step time, one boot per arm):
  * **INT8: loss.** Per-rank compute got more even (max 22.6 → 21.1 ms), but the step time got
    +0.9 to +2.5 % worse, deeper contexts worse.
  * **NVFP4: gain.** Split 98:19:19: step time −2.4 to −6.1 % up to 128k, but +2.3 % at 240k bs 1.
    `27b-nvfp4` starts without it.
  * `wake` balances per-rank *sums*, while a round costs the per-segment maxima.
    `--d-reshard wake-seg` minimises the segment round. `27b` starts with it, together with
    `--d-token-placement bandwidth`.

## DeepSeek-V4 does not run on RTX 50 cards

This is DeepSeek-V4, not V4.1, which computes its attention another way and runs. On the RTX 50 series, and on RTX PRO cards
with Blackwell, V4's attention asks FlashInfer for a function that version 0.7.0, the one of this release, no longer has. The server
stops with an `ImportError` that names `_decode_dsv4_dispatchable`. RTX 30 and RTX 40 cards take another way, which does not need it.
`FLLIPER_SM120_FLASHMLA_BACKEND=triton` chooses that way on an RTX 50 card too; we have not tried it. The repair comes after 0.1.

## FP8 is slower on RTX 40 cards than it could be

The kernels of this release were compiled for the RTX 30 and 50 series. They hold no FP8 multiplication for an RTX 40 card, so
the server computes there with the one the RTX 30 cards use. That one is right but slower, and the log names it
(`FP8-SM89-FALLBACK`).

The same line advises to compile `sgl-kernel` for these cards too. For now that changes nothing: the server looks into the
compiled file for what it holds, but calls zstandard with an argument that version 0.25.0 does not know
(`python/flliper/srt/utils/wheel_sass.py`). So it cannot read the packed part and stays with the slower kernel. We know this from the
code and the files, we have no RTX 40 card. The repair comes after 0.1.

## Unit tests of the P/D flip are out of date

Some of the unit tests around the P/D flip still compare the wording and the plans of an older state of the code, and
fail; the flip itself passed its acceptance on the reference machine.

## Operation

* **No authentication** on the front. Publish it on loopback or a trusted network only.
* **One reference machine.** Reserves, host-RAM thresholds and calibration are measurements of one
  machine; on a different card inventory the preflight refuses rather than guesses. Only 3 cards have
  been proven. Multi-node is out of scope.
* **Rename in progress.** v0.1.0 is the first release under the fLLiper name; old environment names,
  `MODE=weg2` and the old HTTP routes are accepted for one release (see the
  [release notes](RELEASE_NOTES.md#migration-from-htsglang-and-sglang-names)).
