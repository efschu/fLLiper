# Supported models and formats

[← README](../../README.md)

**Everything with a container profile is experimental in 0.1:** Qwen3.8-27B in every format, and the change between
prefill and decode it runs on (the flip). 0.1 is made for the
[mixture-of-experts models with a start script](#mixture-of-experts-models-without-a-profile). "Experimental" says how
mature the 27B is in 0.1, "accepted" that a profile was tested on the reference machine: all three were.

The image of 0.1 holds the three profiles of the table below. Qwen3.8-Flash-Next is started with
[`scripts/serve/qwen3.8-flash-next.sh`](../../scripts/serve/qwen3.8-flash-next.sh) ([how](../basic_usage/qwen3_8_flash_next.md)).

The evidence below comes from release-candidate builds on the reference machine (1x RTX 5090 and
2x RTX 3080) in September and early October 2026. The three profiles have been started on the v0.1.0
tree as well, and every answer was right. The image is one that your machine builds once
([how](build_image.md)).

Whether a profile starts just like that says the field `PROFILE_STATUS` in its file; its words are German, and the start log
prints them as they are:

* `abgenommen` (accepted: tested on the reference machine) starts: `27b`, `27b-nvfp4` and `27b-fp8`.
* `experimentell` (experimental), `formnachweis` (ran once, but never in a container) and `hochrechnung` (calculated for cards
  nobody has started it on) start only with `-e FLLIPER_ALLOW_EXPERIMENTAL=1`, and with a warning.
* Anything else is refused, and the message says why.

Every profile that can boot runs the **KV cache in FP8 (E4M3)** and the **Mamba (GDN) state in
BF16**; this was read from the server arguments of every group that ran in the boots cited here.

| Profile | Model | Weight format | Draft | Layout | Starts | Evidence |
|---|---|---|---|---|---|---|
| `27b` | Qwen3.8-27B | INT8 W8A8 (compressed-tensors) | DFlash2 W8 | flip | yes, the default | needle test MATCH, 40 minutes of agent load, no watchdog event, no OOM kill; started on the v0.1.0 tree |
| `27b-nvfp4` | Qwen3.8-27B | NVFP4 (ModelOpt, mixed precision) | DFlash2 NVFP4 (W8 selectable) | flip | yes | needle test MATCH 3/3 before and after flips; started on the v0.1.0 tree |
| `27b-fp8` | Qwen3.8-27B | FP8 block 128×128, run weight-only W8A16 | DFlash2 W8 | flip | yes | needle test MATCH; started on the v0.1.0 tree |

Notes:

* **Profile names** may change in a later release.

## Mixture-of-experts models without a profile

These models run with `python -m flliper.launch_server`; there is no container profile for them yet.
One card holds the dense layers and every card holds experts. Experts that fit on no card stay in host
RAM, where the CPU computes them. Figures are in
[performance](performance.md#mixture-of-experts-models). Each model starts with switches of its own:
[defaults per model](model_defaults.md).

| Model | Checkpoint | Weights | Draft |
|---|---|---|---|
| Qwen3.8-Flash-Next | [`nvidia/Qwen3.8-Flash-Next-NVFP4`](https://huggingface.co/nvidia/Qwen3.8-Flash-Next-NVFP4) | NVFP4 experts, 16-bit dense layers | [`incoai/Qwen3.8-Flash-Next-DFlash2`](https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2) |
| Mistral 5 Nano 95B (Preview) | [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) | MXFP4 experts, MXFP8 dense layers ([rounded by the server](#weights)) | MTP, part of the checkpoint |
| Mistral 5 Flash 422B (Preview) | [`aitamedia/NemoChonk-Flash-422B-EXL3-3.0bpw`](https://huggingface.co/aitamedia/NemoChonk-Flash-422B-EXL3-3.0bpw), a quantization of [`mistralai/NemoChonk-Flash-422B-A24B-Preview`](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview) | EXL3 3.0 bpw | MTP, its experts at 2.0 / 1.5 bits from [`jayleaton/NemoChonk-Flash-422B-A24B-EXL3-TensorFold`](https://huggingface.co/jayleaton/NemoChonk-Flash-422B-A24B-EXL3-TensorFold) |
| DeepSeek-V4.1-Flash-1214 | [`Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-2xRTX-PRO-6000`](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-2xRTX-PRO-6000), Engram tables from [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) | EXL3 2.5 bpw | DSpark, part of the checkpoint |

Each has a start command in `scripts/serve/` and a page on its weights, how to convert them, and the settings:
[Qwen3.8-Flash-Next](../basic_usage/qwen3_8_flash_next.md), [Mistral 5 Nano 95B](../basic_usage/nemochonk_nano_95b.md),
[Mistral 5 Flash 422B](../basic_usage/nemochonk_flash_422b.md), [DeepSeek-V4.1-Flash](../basic_usage/deepseek_v4_1_flash.md).

DeepSeek-V4, without the .1, does not run on RTX 50 cards in 0.1 ([known issue](KNOWN_ISSUES.md#deepseek-v4-does-not-run-on-rtx-50-cards)).

**Ways to ask.** All of them answer on `/v1/chat/completions`, `/v1/completions`, `/v1/messages` and `/generate`. `/v1/responses` is there on the four above,
not on the 27B, whose front passes on only the first four.

**How much a model thinks.** `reasoning_effort` on `/v1/chat/completions`, `reasoning.effort` on `/v1/responses` and `output_config.effort` on `/v1/messages` take the same words, and each means the same
on all three. A model that does not have a level gives the nearest it has; the two Mistral models give `low` for all they do not have.

| asked for | Qwen3.8-Flash-Next, Qwen3.8-27B | Mistral 5 Nano 95B, Mistral 5 Flash 422B | DeepSeek-V4.1-Flash |
|---|---|---|---|
| nothing | xhigh | low | high |
| `none` | no thinking | low | no thinking |
| `minimal` | low | low | low |
| `low` | low | low | low |
| `medium` | medium | low | high |
| `high` | xhigh | high | high |
| `xhigh` | xhigh | low | high |
| `max` | xhigh | max | max |

Any other word is refused with HTTP 400, and the answer names these.

**Pictures in a question** (`image_url` on `/v1/chat/completions`):

* Qwen3.8-Flash-Next, Mistral 5 Nano 95B: yes, nothing to set.
* Mistral 5 Flash 422B: yes, once its image part is there ([step 3 on its page](../basic_usage/nemochonk_flash_422b.md)). Without it the server reads text only.
* Qwen3.8-27B: yes, nothing to set. A picture is always read by the prefill group, so the first word waits for a change of the phase.
* DeepSeek-V4.1-Flash: yes, nothing to set. A picture is computed on the RTX 5090 and takes memory there only meanwhile. A long prompt with a new picture is read in wide pieces on that card: 171,000
  tokens took 33 seconds to the first token.

Videos: none of the five takes them. The four above answer with HTTP 400 and say so, the 27B with HTTP 501. Single frames can be sent as pictures.

**Answers in a given form.** `/v1/responses` ignores a schema in `text.format`: the request is answered, but nothing holds
the answer to the schema. Use `response_format` on `/v1/chat/completions` for that. Whether a model enforces it is on its
page. The 27B enforces it as well, and writes such an answer in the compact form, with one blank behind a comma and a colon. Say in the prompt that you want JSON.

## Weights

**No model weights are shipped.** Each profile names its checkpoints by path under `/models` inside the
container (the `PROFILE_MODEL` and `PROFILE_DRAFT` lines of its profile file; `27b` has them from
`27b-base.env`). Mount your checkpoint directory there, read-only, and obtain the weights under their own
licenses. **The INT8 weights of `27b` are not public yet in the form it wants.** Most of them are those of
[`lokeshe09/Qwen3.8-27B-INT8`](https://huggingface.co/lokeshe09/Qwen3.8-27B-INT8) (Apache-2.0), unchanged. The three
large projections of each recurrent layer and the token embedding are in 16 bits there; we rounded them to INT8. The
weights of `27b-nvfp4` and `27b-fp8` are public, with their drafts, all under Apache-2.0:
[where to get them](quickstart.md#qwen38-27b-and-the-container-profiles-experimental).
The NVFP4 draft is a quantization of `incoai/Qwen3.8-27B-DFlash2`.

The entrypoint detects the format of the mounted checkpoint and refuses a mismatch
(`FLLIPER_FORMAT_CHECK=0` switches the check off). Two NVFP4 flavours are told apart on purpose:
`nvfp4-modelopt` and `nvfp4-ct` (compressed-tensors) load through different code paths. A GGUF
directory is recognised even when it also carries a `config.json`.

**What the server rounds while it loads.** Some weights lie in a checkpoint in 16 bits, and the server computes with fewer:

| Model | Weights | In the server |
|---|---|---|
| Mistral 5 Nano 95B | attention, shared experts and dense blocks | MXFP8, with the scales in the checkpoint |
| Mistral 5 Nano 95B | `lm_head` and the 160 projections of the recurrent layers | MXFP8, with scales the server computes |
| Mistral 5 Nano 95B, Mistral 5 Flash 422B | eight matrices of the drafter | MXFP8; the scales are in the Nano's checkpoint, for the 422B the server computes them |
| DeepSeek-V4.1-Flash with its experts in EXL3 | the matrices of the two Engram blocks | six bits |

A drafter only proposes words, the model decides on each of them.
