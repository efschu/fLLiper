# Features

[← README](../../README.md)

## How it works

`pdflip` runs two complete server layouts of one model on the same cards, plus a front that decides
which layout is awake. Only one layout holds the GPUs at any time.
It serves the container profiles and is experimental in 0.1; the mixture-of-experts models with a start
script run without it.

* **Group P** runs pipeline parallel over all cards and serves long prefills.
* **Group D** runs tensor parallel with speculative decoding and serves decode and short prefills.
* **The front** serves OpenAI-compatible `/v1/chat/completions` and Anthropic-compatible
  `/v1/messages`. It routes each request to P or D and flips the cards when the other group is
  needed.

A **flip** puts the awake group to sleep (its memory is released, not its process), exchanges what
the other layout needs (weights, KV pages through the HiCache store, recurrent state) and wakes the
other group. A request whose uncached part is at most **X** tokens (`--tp-prefill-max-tokens`) is
short: D prefills it itself while it is awake and no flip happens. X is derived from measured curves
over the cache depth. [All rules of the scheduler](SCHEDULER_RULES.md).

## Features in detail

* **P/D flip on shared cards.** A flip takes about one second in either direction, the first ones after
  a start up to three ([flip times](performance.md#flip-times-s)).
* **barlink over BAR1 (default transport).** Collectives and weights move card-to-card through
  BAR1 windows (bar-to-bar DMA through a [patched open driver and a small kernel module](rtx_driver.md)).
  At a flip the conversations of the 27B go card-to-card as well, in both directions, as long as the
  other group has room for them: P has 24 places for recurrent states and room for 230,000 to 357,000
  tokens, depending on the format. What does not fit goes through host memory, with the same answers;
  the log says of every flip what went which way (`PDFLIP-DIRECT`).
  If any part of the host chain is missing, the start is **refused and the missing piece is named**.
  There is no silent fallback. NCCL is available as an explicit fallback
  (`FLLIPER_TRANSPORT=nccl`) and is slower on this hardware
  ([known issue](KNOWN_ISSUES.md#nccl-transport-is-slower-than-barlink)).
* **Heterogeneous GPUs with uneven TP and DCP.** Ranks are mapped to cards by NVML UUID, never by
  index, and several ranks may share a card. Tensor-parallel and decode-context-parallel (DCP) splits
  are uneven: the larger card holds a larger share of the weights and of the KV cache.
* **HiCache in three tiers, across flips.**
  * **L1** is the KV pool on the GPUs, sized per card. D-group KV pool of Qwen3.8-27B INT8 (KV cache FP8
    E4M3) on 30 December 2026: 273,901 tokens on the 5090 and 236,108 / 229,452 tokens on the 3080s,
    730,400 tokens effective. NVFP4: 989,280, FP8: 684,096 tokens effective.
  * **L2** is one host-RAM arena shared by all ranks. The per-rank `--hicache-size` is only a staging
    buffer. What does not go card-to-card at a flip crosses it through this arena.
  * **L3** is a file store on disk (the `store` volume; a 150 GB cap on the reference machine).
  * The cache write path is designed to stay out of the critical path of a running prefill or decode.
* **NVFP4 on both GPU generations.** One NVFP4 byte layout serves both groups. The 5090 (sm_120) runs
  FlashInfer CUTLASS `mm_fp4` on it. The 3080s (sm_86, no FP4 hardware) run W4A8 on INT8 tensor
  cores and read the same bytes. This covers the main model and the NVFP4 draft. Nothing is
  re-laid-out at the flip.
* **Dynamic prefill chunks (27B).** `--p-chunk-policy dynamic` plans the chunk sequence of each
  request as a flow shop over a per-stage time model. The fixed plan always competes, and the
  dynamic plan is only used if it gains at least 1 %. Prompts of at most 8,192 tokens bypass it.
* **Speculative decoding.** DFlash2 drafts for Qwen3.8-27B (W8 or NVFP4) and Qwen3.8-Flash-Next; the other
  models bring their own, Mistral 5 Flash 422B with the drafter's experts from another package
  ([which](models.md#mixture-of-experts-models-without-a-profile)).
* **Vision.** The vision tower runs in the prefill layout on memory borrowed for the purpose (weights
  or expert rows, depending on the model), and the turn continues on D. An image request costs one
  flip to P.
* **Agent turns stay on D (27B).** The front prices tool blocks and known prefixes. A Claude Code
  turn with a short new tail is served by D without a round trip through P
  ([figures](performance.md#agent-load)).
* **Graphics memory is promised, not guessed.** Whoever needs memory books it first, and a promise counts for every
  other decision from the moment it is given, not from the moment the memory is taken. The free memory a card reports
  is never enough by itself: what has been promised and is still to come is taken off it, or the promise is withdrawn
  first. Memory you want to keep free for other programs stays free, too.
* **Planner and dashboard.** The offline planner answers whether a configuration fits, with which
  rank-to-card map, budgets and split ratios, and what it buys over an even split in capacity terms.
  It refuses by name rather than guessing. The dashboard shows live state and hosts the profile
  editor.
* **Acceptance under agent load.** Serving candidates were accepted under a real Claude Code agent
  workload against `/v1/messages`, not only under synthetic probes (see the
  [known issues](KNOWN_ISSUES.md) for the cases that did not pass).

