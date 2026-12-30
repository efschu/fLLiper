# Release notes: fLLiper v0.1.0

[← README](../../README.md)

> v0.1.0 is the first release under the fLLiper name. The figures of the 27B in these notes were
> measured on one reference machine: what has the date 30 December 2026 on the v0.1.0 tree, the rest
> on release-candidate builds between 25 September and 6 October 2026. No container image is handed
> out, your machine builds it once ([how](build_image.md)).

**How to read the figures**

* **measured**: taken on the reference machine (1× RTX 5090 at 400 W, 2× RTX 3080 at 230 W), in the
  container, over the barlink transport.
* **model**: a projection from a planner or a time model, never a measurement.
* Throughput is in tokens/s. Flip times are given separately, in seconds, and are never folded into a
  throughput figure.
* Unless a line says otherwise, every figure ran with the KV cache in FP8 (E4M3) and the Mamba (GDN)
  state in BF16.

## Highlights

* One container image (CUDA 13) for heterogeneous consumer GPUs without NVLink or GPUDirect P2P.
* `pdflip`: prefill in pipeline parallel on all cards, decode in tensor parallel on all cards; the
  cards flip between the two layouts, in about one second ([figures](performance.md#flip-times-s)).
* barlink: card-to-card transport over BAR1 as the default; NCCL as an explicit fallback.
* Uneven TP and DCP splits sized per card; HiCache L1 (GPU), L2 (host RAM) and L3 (disk) across flips.
* Qwen3.8-27B in INT8, NVFP4 and FP8. **It is experimental in 0.1**, and so is the flip it runs on. The
  [mixture-of-experts models with a start script](models.md#mixture-of-experts-models-without-a-profile) do without the flip.
* An offline planner and a dashboard with a profile editor.

## Features

### `pdflip`: P/D flip on shared cards (experimental)

* `MODE=pdflip` starts the flip launcher: group P (pipeline parallel), group D (tensor parallel with
  speculative decoding) and a front with OpenAI-compatible `/v1/chat/completions` and
  Anthropic-compatible `/v1/messages`. Readiness: `GET /pdflip/state` returns `"state": "serving"`;
  `/weg2/state` answers as an alias.
* Idle policy of the `27b` profiles, as set in the profile and logged at start: the idle layout is P;
  short requests of up to 4,096 new tokens are served by D without a flip; D holds for 10 s before it
  flips back. The launcher defaults differ (`--idle-layout tp`, no hold); arguments given after
  `serve` win over the profile.
* Measured flip times: see the [flip table](performance.md#flip-times-s).

### barlink transport

* Default `FLLIPER_TRANSPORT=bar1`: all-reduce, all-gather, the weight exchange at the flip and the
  conversations that cross it, in both directions, run card-to-card through BAR1 windows (bar-to-bar
  DMA; patched open driver and the `dmabuf_holder` module). In every accepted boot all 12 D-group
  flip lanes ran over BAR1. Conversations the other group has no room for go through host memory
  ([how much room](features.md#features-in-detail)).
* No silent fallback: `bar1` with an incomplete host chain is refused at start and the missing piece
  is named (negative test passed). There is no `auto` mode.
* `bar1probe` sub-command: the barlink test for your host, in the same environment as `serve`.

### Heterogeneous GPUs, uneven TP and DCP

* Ranks map to cards by NVML UUID. TP and DCP shares are uneven and sized per card; the per-rank KV
  pool follows. D-group KV pool on 30 December 2026, KV cache FP8 E4M3: Qwen3.8-27B INT8 273,901 /
  236,108 / 229,452 tokens on 5090 / 3080 / 3080, 730,400 effective; NVFP4 989,280, FP8 684,096
  effective.
* The profile checks the card inventory at start (`FLLIPER_EXPECT_GPUS=0` disables the check).

### HiCache L1/L2/L3

* L1: the KV pool on the GPUs, sized per card.
* L2: one host-RAM arena shared by all ranks; the per-rank `--hicache-size` is a staging buffer only.
* L3: a file store on the `store` volume (150 GB cap on the reference machine).
* The cache write path is never switched off: what does not go from card to card crosses the flip
  through it. It is designed to stay out of the critical path of a running prefill or decode.

### Formats

| Format | Profile | Kernels | Status |
|---|---|---|---|
| INT8 W8A8 (compressed-tensors) | `27b` | INT8 on all cards | experimental, default |
| NVFP4 (ModelOpt) | `27b-nvfp4` | 5090: FlashInfer CUTLASS `mm_fp4`; 3080: W4A8 on INT8 tensor cores, same byte layout | experimental |
| FP8 block 128×128 | `27b-fp8` | weight-only W8A16 Marlin | experimental |

### Speculative decoding

* Qwen3.8-27B: DFlash2 draft, W8 by default. `27b-nvfp4` uses the NVFP4 DFlash2 draft; the W8 draft
  is selectable with `FLLIPER_DRAFT` (trade-off in the [known issues](KNOWN_ISSUES.md)).
* Qwen3.8-Flash-Next: DFlash2 draft, too. The other models bring their own,
  Mistral 5 Flash 422B with the drafter's experts from another package
  ([which](models.md#mixture-of-experts-models-without-a-profile)).

### Dynamic prefill chunks (27B)

* `--p-chunk-policy dynamic`, the default in `27b` and `27b-nvfp4`: a per-request chunk plan over a
  per-stage time model. The fixed plan always competes; the dynamic plan is used only if it gains at
  least 1 %. Prompts of at most 8,192 tokens (`--p-chunk-dynamic-min-tokens`) run `fixed`. To switch
  back: `-e FLLIPER_P_CHUNK_POLICY=fixed`.
* Measured results are in [performance](performance.md#27b-prefill-p-group). Before the short-prompt
  bypass, P time at 128k was −14 % (INT8) and −21 % (NVFP4) against `fixed` (26 September 2026).
* Upstream SGLang `--enable-dynamic-chunking` measured 2,688 / 2,931 / 2,783 / 2,045 tokens/s on the
  same prompts (INT8) and is not used.

### Agent turns stay on D (27B)

* The front prices tool blocks first, lets turns served by D teach it the prefix span, and prices known
  prefixes in measured tokens. A Claude Code turn with a short new tail no longer goes
  P → flip → D → flip.
* Measured flips per request under agent load, 25 September 2026: INT8 1.36 → 0.21, NVFP4 1.34 → 0.20.
  The flips that remain are the ones for long prompts.

### Container and operation

* One CUDA 13 image for all models. It holds three profiles of Qwen3.8-27B; the other models are started with
  the scripts in `scripts/serve`.
  CUDA 13, torch cu130, sgl-kernel `0.4.4` for `86;120a`, FlashInfer `0.7.0`, CuTe DSL `4.7.1`,
  NCCL `2.28.9+cuda13.0`.
* Sub-commands, with `MODE=pdflip`: `serve` (default), `dryrun`, `preflight` (exit code 3 with a named reason),
  `selfcheck`, `version`, `bar1probe`.
* Preflight checks: card inventory, `/dev/shm` size, host `MemAvailable`, tree identity, model and
  draft paths and format, writable state directories, barlink chain.
* JIT and autotune caches are persistent volumes, stamped per code line. The limits on compiling kernels and on
  connecting the cards are 7,200 s: they end a hang, not a slow first start.
* Time to `serving` on 30 December 2026 with the kernels there, in the volumes or in the image:
  `27b` 4 min 18 s, `27b-nvfp4` 4 min 52 s and 5 min 36 s, `27b-fp8` 4 min 47 s. An image you built
  yourself has no kernels of a model yet, and the first start compiles them all: 26 minutes with
  `27b` (28 December 2026). `27b-nvfp4` has some of its own besides: where only those were missing,
  the first start took 11 minutes.
* Instrumentation is off by default; `FLLIPER_INSTRUMENTS=1` turns on the measurement environment
  used for acceptance.

## Transports

| Transport | Selection | Status | Measured |
|---|---|---|---|
| barlink (BAR1) | default, `FLLIPER_TRANSPORT=bar1` | supported | all figures in these notes |
| NCCL | `FLLIPER_TRANSPORT=nccl` (barlink fully off) | fallback, not accepted on the CUDA 13 image | decode step time +16 to +18 %, i.e. about −13 to −15 % decode at equal acceptance (Qwen3.8-27B INT8, one pair of boots, 25 September 2026) |

One bs-1 decode round issues 217 collectives. Without GPUDirect P2P, NCCL runs them over host shared
memory at about 25 µs each; barlink avoids that path. NCCL tuning was deliberately deferred. The NCCL
delta has not been measured on the release image.

## Known limits

Details and figures: [KNOWN_ISSUES.md](KNOWN_ISSUES.md).

* **NCCL** is slower than barlink and not accepted on the CUDA 13 image.
* **Decode over barlink is not bitwise deterministic**, so speculative acceptance and decode tokens/s
  vary by about 3–10 % between runs.
* **The first flips of the 27B after a start** take up to 3.2 s, later ones about 1 s.
* **Long waits for prefill under agent load:** up to 113 s from arrival until P is awake, measured in
  September 2026 and not again since; there is no hard cap.
* **Census stall** of several seconds on long prompts (the fix is not measured on a real machine).
* **Host RAM** thresholds per profile; the acceptance and entrypoint thresholds still disagree.
* **The prefill stage cut depends on the power limit** of the cards.
* **One reference machine:** reserves and calibration are measurements of one machine; other card
  inventories are refused. Only 3 cards have been proven. Multi-node is out of scope.
* **No authentication** on the front.

## Migration from htsglang and SGLang names

v0.1.0 renames the product, the Python package and the P/D flip subsystem. Each old name that is used
is listed once in a deprecation line at start. The old spelling is read for one release cycle.

| What | Old | New |
|---|---|---|
| Python package | `sglang` | `flliper` (no import alias in v0.1.0) |
| P/D flip subsystem | `weg2` (`sglang.srt.weg2`) | `pdflip` (`flliper.srt.pdflip`) |
| Container mode | `MODE=weg2` | `MODE=pdflip` (`MODE=weg2` accepted as alias) |
| Runtime environment | `SGLANG_*` | `FLLIPER_*` |
| Flip environment | `SGLANG_WEG2_*` | `FLLIPER_PDFLIP_*` |
| Container / product environment | `HTSGLANG_*` | `FLLIPER_*` (`HTSGLANG_TAG` → `FLLIPER_BOOT_TAG`) |
| CLI flags | `--weg2-*` | `--pdflip-*` |
| HTTP routes | `/weg2/state`, `/weg2/flip`, … | `/pdflip/state`, `/pdflip/flip`, … (old routes answer as aliases) |
| Log markers | `WEG2-*` | `PDFLIP-*` |
| Process titles | `sglang::scheduler_TP0` … | `flliper::scheduler_TP0` … |
| Image | `ghcr.io/efschu/htsglang:<tag>` | `flliper:0.1`, which you [build yourself](build_image.md) |
| Host cache directory | `~/.cache/sglang` | `~/.cache/flliper`, with a read fallback to the old directory |
| Container and host state paths | `$FLLIPER_RIG_ROOT`, `/var/lib/htsglang`, `/etc/htsglang`, `/run/htsglang`, `~/.cache/htsglang-planner` | `/opt/flliper`, `/var/lib/flliper`, `/etc/flliper`, `/run/flliper`, `~/.cache/flliper-planner`; a directory that exists only under the old name is used as it is |
| API namespace | `x-htsglang` (request and response fields, `/x-htsglang/workbench/*`) | `x-flliper`; responses carry the new name, requests (and the old workbench routes) are accepted in both |
| systemd units | `htsglang-serving@`, `htsglang-watchdog@`, `htsglang-planner`, `htsglang-preflight`, `htsglang.target` | `flliper-*`, `flliper.target` |

**Environment compatibility path.**

* At `import flliper`, `SGLANG_*` and `FLLIPER_*` are mirrored into each other in `os.environ`. Old
  profiles and scripts keep working, and foreign readers that only know the old names (`sgl_kernel`,
  JIT CUDA sources) still see the values. If both spellings are set and differ, the new name wins and
  a warning names both variables.
* Child processes receive only the canonical spelling.
* Scripts that `import sglang` must change the import.

**Kept on purpose:** the kernel wheel `sgl_kernel` (renamed only with a wheel rebuild), upstream
attribution, foreign package names (`sglang-router`, `sglang-kernel`, gRPC wire names), the engine's
Prometheus metric names (`sglang:*`) and the flip subsystem's metric names (`weg2_*`), so existing
dashboards keep their history.
