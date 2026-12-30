# Changes from SGLang

fLLiper is derived from [SGLang](https://github.com/sgl-project/sglang), which is licensed under the
Apache License, Version 2.0. This file is the statement of changes required by Section 4(b) of that
license: it says that the files in this repository have been changed relative to the SGLang version
they were derived from, and it describes the changes at module level.

* **Upstream base:** SGLang commit `82e7cdcff9` (2026-07-12). What was taken over from SGLang after
  that commit is listed under [Later changes taken over from SGLang](#later-changes-taken-over-from-sglang).
* **Authoritative record:** the git history of this repository starts with a single commit and does
  not contain SGLang's history. Comparing this tree with an SGLang checkout of `82e7cdcff9` (after
  mapping `python/sglang` to `python/flliper`) gives the exact and complete list of changes. This
  document is a summary, not a substitute for it.
* **Every file may be modified.** Every file under `python/flliper` that also exists in SGLang may
  have been modified. All files carry the copyright and license headers they had upstream; those
  headers have been kept, including the attribution lines of the projects SGLang itself adapted code
  from. Files that were added by fLLiper carry the Apache-2.0 license of this repository unless they
  state another license (see [NOTICE](NOTICE)).

## Changes that apply to the whole tree

| Change | Detail |
|---|---|
| Package rename | The Python package `sglang` is `flliper`. Imports, module paths, torch custom-op namespace (`torch.ops.flliper`), process titles (`flliper::scheduler_TP0`) and logger names follow. There is no `sglang` import alias in v0.1.0. |
| Environment variables | `SGLANG_*` became `FLLIPER_*`. The old spelling is still read and mirrored onto the new one, a conflicting pair is resolved in favour of the new name with a warning, and a deprecation line is logged (`flliper/_compat_boot.py`, `flliper/srt/name_compat.py`). |
| Brand strings | Help texts, log messages and prose that named SGLang name fLLiper. Copyright lines, license headers, attribution lines, upstream URLs and upstream model identifiers were left as they are. |
| Kept on purpose | The kernel wheel `sgl_kernel` (distribution `sglang-kernel`), the C++ namespaces used by the JIT kernel sources, foreign package names (`sglang-router`, gRPC wire names), and the engine's Prometheus metric names (`sglang:*`), so existing dashboards keep working. |
| Language | Identifiers and comments that were not English were translated to English in the code that was added. |

## Size of the change

Measured by comparing `python/` of SGLang `82e7cdcff9` with `python/` of this tree, after replacing
every spelling of the project names (`sglang`, `SGLang`, `flliper`, `fLLiper`, ...) by one token on
both sides, so that the rename alone does not count as a modification.

| | Files |
|---|---:|
| Upstream entries under `python/` (files and links) | 3,460 |
| carried over identical apart from the project name | 2,146 |
| modified | 546 (about +226,000 / -19,000 lines; 108 of them by 8 lines or fewer) |
| no longer there | 768 |
| Added by fLLiper (about 1,375,000 lines) | 2,097 |

The line counts of the modified files are approximate. What is no longer there is described under
[What this repository no longer carries from SGLang](#what-this-repository-no-longer-carries-from-sglang).

## Later changes taken over from SGLang

SGLang is developed further. These later changes were taken over, adapted to this tree; the files
name them in their headers or at the place.

| Source | What | Where (below `python/flliper/`) |
|---|---|---|
| commit `f101650` (2026-11-30) | Qwen-Image 2.1 | `multimodal_gen/` (the files named `qwenimage21` / `qwen_image21`, `runtime/kernels21/`, `runtime/layers/quantization/` for Comfy INT8, `runtime/cache/conditioning.py`) |
| pull request 59290 | Mistral Large 5: configuration, linear attention, sparse attention and its K/V pool | `srt/configs/mistral_large_5.py`, `srt/layers/attention/linear/gdp_backend.py`, `srt/layers/attention/sparse_mqa_backend.py`, `srt/layers/attention/dsa/triton_sparse_mqa.py`, `srt/mem_cache/sparse_mqa_kv_pool.py` |
| commit `1340ab9` (December 2026) | DeepSeek-V4.1's images: patches as bytes, and what the processor of the model hands to the runtime | `srt/multimodal/deepseek_v41_image.py`, `srt/multimodal/processors/deepseek_v41.py` |
| pull request 36122 | GGUF kernels for the I-quant types | `jit_kernel/csrc/gguf_iq_mmq/`, `jit_kernel/gguf_iq_mmq.py` |
| pull request 36933 | decode rows inside a prefill chunk | `srt/managers/`, `srt/pdflip/mixed_d_short.py` |
| pull requests 31488, 30096, 33459 | speculative decoding with a grammar and with log probabilities | `srt/speculative/spec_grammar_overlap.py`, `srt/speculative/dflash_utils.py`, `srt/speculative/dflash_worker_v2.py` |
| pull request 30822 | the same picks from run to run in speculative decoding | `srt/speculative/eagle_utils.py` |
| pull request 33934 | a fix of the pipeline-parallel scheduler | `srt/managers/scheduler_pp_mixin.py` |
| pull request 32701 | freeing a sequence's pages without waiting for the card | `srt/mem_cache/allocator/paged.py` |
| pull request 31480 | choice of the sparse attention's index kernel by card | `srt/layers/attention/dsv4/indexer_arch.py` |
| pull request 9 of the fork `kanadaj/sglang` | the sparse attention's index keys in the host cache | `srt/mem_cache/qsa_pool_host.py` |

## New subsystems

All paths are below `python/flliper/` unless stated otherwise.

| Module | What it is |
|---|---|
| `srt/pdflip/` | The prefill/decode flip subsystem (about 390 files). A launcher starts two complete server groups of one model on the same cards, a pipeline-parallel group P for long prefill and a tensor-parallel group D for decode with speculative decoding, plus a front that routes requests, decides when to flip, exchanges weights, KV pages and recurrent state through the cache tiers, and answers the OpenAI-compatible and Anthropic-compatible APIs. Includes the flip policy, the admission and queue rules, the card inventory and topology gates, vision-tower scheduling, health and watchdog instruments, and the dual layout in which P and D stay awake at the same time. |
| `srt/mem_ledger/` | An exact VRAM ledger: card total = operator reserve + itemised internal demand + KV pool. An overcommitted configuration is refused at argument-parsing time with the itemisation. |
| `srt/planner/`, `planner/` | The offline configuration planner (`python -m flliper.planner`): from a model checkpoint and a hardware description it answers whether a configuration fits, with which rank-to-card map, budgets and split ratios, and what it buys over an even split in capacity terms (not throughput). Includes the profile editor served as a single self-contained web page. |
| `srt/formhp_*.py`, `srt/layers/moe/formhp_*`, `srt/speculative/formhp_*` | "Form B", the layout the released models run in: one card computes the dense parts and holds the KV cache, every other card and the CPU hold experts, and experts move between the cards and host memory while the server runs. Prefill and decode share one process group. Includes the kernels, the decode loop in C++ and the bookkeeping of what lies where. |
| `srt/expfmt/` | Formats of expert weights (NVFP4, EXL3, GGUF, GPTQ, AWQ and others): one description per format, with loader, memory layout and kernels per card generation and for the CPU. |
| `srt/projection/` | Projecting directions out of the activations while serving, switched on per request. |
| `srt/rank_role.py`, `srt/form_a_*.py`, `srt/flip_*.py` | "Form A", a decode layout for mixture-of-experts models in which one card hosts all dense parts and the whole KV cache while the other cards hold only experts, and the helpers that carry state across a flip. |
| `srt/distributed/device_communicators/barlink*.py` | barlink, a collective and point-to-point transport that writes directly into peer PCIe BAR1 windows (28 files). It needs no NVLink and no GPUDirect P2P and also works with small BAR windows. |
| `srt/distributed/pp_*.py`, `dual_group.py`, `corridor_vector.py`, ... | Pipeline-stage crossing, group management for two groups on shared cards, and per-card free-memory floors. |
| `srt/layers/dcp/` | Uneven decode context parallelism: the KV cache is owned in per-rank shares that follow each card's capacity, plus phase-flip and reshard planning. |
| `srt/layers/moe/` (new files) | Expert offload and expert store (experts swap between card and host store), expert placement and heat migration, ledgers for pinned host memory. |
| `srt/layers/attention/qsa/` and others | A sparse-attention path with an indexer, Form A attention across ranks, FlashInfer workspace and graph-split helpers. |
| `srt/layers/quantization/` (new files) | NVFP4 for compute capability 8.6 as W4A8 on INT8 tensor cores over the same byte layout the 5090 uses natively, INT8 and FP8 paths for the 5090 and 3080, FP8 dequantisation fallbacks. |
| `srt/mem_cache/` (new files) | HiCache extensions for flips: a host arena shared by all ranks, L3 write-behind, canonical KV page store, Mamba/GDN state pools, pinned-memory budgeting, flip write-back and phase guards. |
| `srt/model_loader/gguf_*.py` | A GGUF adapter framework with adapters for Qwen3.5/3.6, Gemma-4, DFlash drafts and DeepSeek-V4, and a lossless MXFP4 repack. |
| `srt/model_executor/` (new files) | Weight arenas, rotation and layout-boundary planning, offload registers, graph replay census, lane scheduling for the dual layout. |
| `srt/speculative/` (new files) | Draft-KV producers, cross-algorithm drafter routing, adaptive chains, speculative-state synchronisation across ranks. |
| `srt/managers/` (new files, about 105) | Scheduler components added for the flip, for cache write paths, invariant checks and metrics. |
| `srt/uneven_perf.py`, `srt/knob_resolution.py`, `srt/removed_cli_flags.py`, ... | Sizing and performance model for uneven splits, resolution of interacting settings, handling of retired flags. |
| `srt/rigmon/` | Host-side telemetry: samples GPU state and the engine's metrics continuously and independent of any browser. |
| `srt/registry/` | An engine registry and a cross-process VRAM reservation ledger, for several engines of which some are resident. |
| `srt/memtier/` | A node-level registry of memory tiers (VRAM, host RAM, disk) shared by the spill consumers. |
| `srt/turnkey/`, `srt/liveness/`, `srt/boot_matrix/` | Automatic boot and serving watchdog, client liveness handling, and an integration boot matrix that checks feature combinations. |
| `srt/training/`, `srt/workbench/` | Optional: training and fine-tuning as a tenant that runs while the rig is idle (wrapping an external training suite as a subprocess), and the queue for such idle-time work. |
| `srt/video_enhance/` | Optional, separate-process tenant: a video enhancement stream server (super-resolution, resize, frame interpolation, NVENC). |
| `jit_kernel/` (new files) | NVFP4 W4A8 kernels and their build and cache checks, Marlin switches. |
| `kernels/` (new files) | Additional kernel helpers. |

Outside `python/`, this repository also adds, among others:

| Path | What it is |
|---|---|
| `tools/rig_dashboard/` (package `rigdash`) | The dashboard: live tiles, boots, history, cards, flip times, profile editor and planner on one page. |
| `tools/profiles/`, `docker/flliper/`, `docker/pdflip-release/`, `deploy/` | Release tooling, the container image definition and entrypoint, model profiles, and deployment helpers. |
| `devtools/`, `scripts/`, `clients/` | Developer tools, measurement and probe scripts, a browser-extension client. |
| `test/`, `tests/` | The tests of all this. SGLang's tests of what stayed were kept. |
| `docs/` | Design notes, analyses and the documentation of this project. SGLang's own pages were taken out (see below). |

## What this repository no longer carries from SGLang

fLLiper serves a few models on NVIDIA cards. Whatever else SGLang brings along was taken out, file by file, after checking that nothing left here uses it.

| Taken out | What it was |
|---|---|
| Model files under `srt/models/` and their processors under `srt/multimodal/processors/` | All language, vision, audio, embedding and reward models except the ones listed below. |
| `srt/hardware_backend/{npu,musa,xpu,mlx}` and what only served them | Ascend, Moore Threads, Intel XPU and Apple. AWQ and GPTQ on NVIDIA (`hardware_backend/gpu`) stay. |
| Most of `multimodal_gen/` | Every picture, video and 3D model except Qwen-Image 2.1. |
| `docs_new/`, SGLang's pages in `docs/`, `examples/`, most of `benchmark/` | SGLang's documentation, examples and benchmarks. |
| `sgl-model-gateway/`, `experimental/` | SGLang's two routers for many servers, written in Rust. |
| `.github/`, `.claude/`, `scripts/{ci,ci_monitor,code_sync}`, `3rdparty/amd`, SGLang's Dockerfiles and Kubernetes files in `docker/`, its logos in `assets/` | SGLang's own workflows, agent instructions, image builds and logos. |

Model files that stay: Qwen (2, 2.5-VL, 3, 3-VL, 3.5 to 3.8, Omni), Mistral (7B to Large 5), Llama, Llava, Pixtral, Phi-3 and InternLM3 as Llama variants,
Dbrx, DeepSeek, the DFlash, DSpark and MTP drafters, and the fallback to the Transformers implementation.

## Heavily modified upstream modules

These upstream files carry the largest changes. The counts are approximate lines added in the
modified file.

| Module | Main changes |
|---|---|
| `srt/managers/scheduler.py` (+22,000), `scheduler_pp_mixin.py` (+11,500), `schedule_policy.py`, `schedule_batch.py`, `cache_controller.py` | Phase-flip integration (park, quiesce, resume, cut-over), pipeline-parallel prefill group, admission and priority rules, cache-controller write paths that survive flips, invariant checks. |
| `srt/managers/scheduler_components/weight_updater.py` (+12,000) | Weight exchange at flips. |
| `srt/mem_cache/unified_radix_cache.py` (+14,000), `hicache_storage.py` (+6,600), `memory_pool.py`, `memory_pool_host.py`, `lru_file_evictor.py`, `hybrid_cache/`, `unified_cache_components/mamba_component.py` | HiCache across flips, shared host arena, L3 disk tier with write-behind and eviction, Mamba/GDN state in the cache, KV pools whose backing follows the phase. |
| `srt/server_args.py` (+13,700), `srt/environ.py` (+5,000), `srt/arg_groups/` | Rank-to-GPU mapping and per-rank memory budgets (`--rank-gpu-id`, `--rank-gpu-memory-mib`), uneven shares (`--rank-tp-ratio`, `--rank-kv-ratio`, `--rank-mlp-ratio`, `--rank-moe-ratio`, `--rank-role`), the flip and dual-layout settings, and the settings' environment counterparts. |
| `srt/model_executor/model_runner_kv_cache_mixin.py` (+6,900), `model_runner.py`, `pool_configurator.py`, `runner/decode_cuda_graph_runner.py`, `runner/prefill_cuda_graph_runner.py` | Per-card KV pool sizing, graphs that survive a layout change, measured memory budgets. |
| `srt/layers/attention/flashinfer_backend.py` (+7,000), `triton_backend.py`, `hybrid_linear_attn_backend.py`, `linear/gdn_backend.py` | Uneven decode context parallelism, graph-split prefill, GDN state handling. |
| `srt/layers/moe/fused_moe_triton/layer.py` (+2,000), `fused_marlin_moe.py`, `moe_runner/marlin.py` | Expert offload and store, resident-expert pools, Marlin MoE paths. |
| `srt/layers/quantization/gguf.py`, `fp8.py`, `fp8_utils.py`, `modelopt_quant.py`, `compressed_tensors/` | GGUF compute paths, FP8 fallbacks for compute capability 8.6, NVFP4 variants, uneven-shard loading. |
| `srt/speculative/dflash_worker_v2.py`, `eagle_worker_v2.py`, `eagle_utils.py`, `adaptive_spec_params.py` | Draft placement and draft-KV handling across flips, adaptive speculation, determinism across ranks. |
| `srt/distributed/parallel_state.py`, `utils.py` | Process groups for P and D on the same cards and the uneven splits. |
| `srt/entrypoints/http_server.py`, `anthropic/serving.py`, `openai/` | Front-facing behaviour for the flip front (readiness, state, routing hooks), Anthropic-compatible `/v1/messages` details. |
| `srt/model_loader/weight_utils.py`, `loader.py` | Streaming and uneven loading, GGUF and expert-store loading. |
| `srt/utils/common.py`, `torch_memory_saver_adapter.py`, `watchdog.py` | Memory-release and watchdog helpers used by the flip. |
| `sgl-kernel/` (24 files) | GGUF quantisation kernels (`mmvq`, `moe`, `vecdotq` and others), INT8 GEMM dispatch, KV-cache transfer kernels, loader utilities. |

Other upstream modules (models, multimodal processors, JIT kernels, lora, constrained decoding,
observability and so on) have small changes, mostly Form A or flip hooks, uneven-shard support,
bug fixes, and the rename.

## What this document does not claim

* The module descriptions summarise what the code in each module is for. They are not a statement
  of performance or maturity; see the README and the notes under `docs/flliper/` for what has been
  measured and what has not.
* Counts are approximate and describe the state of release 0.1.
