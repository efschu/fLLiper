<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/flliper-logo-dark.svg">
    <img alt="fLLiper: fast Large Language inference, Parallel Elastic Runtime" src="assets/flliper-logo.svg" width="540">
  </picture>
</p>

# fLLiper

An LLM server for one PC with mismatched NVIDIA GPUs, built on
[SGLang](https://github.com/sgl-project/sglang). Each card gets the share of the model that fits its
memory and speed. The cards exchange data directly over PCIe, without NVLink.

## Performance

| Model | Format | GPUs | Decode, 1&nbsp;session | Decode, parallel | Prefill (prompt) | Follow-up |
|---|---|---|---|---|---|---|
| [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) | INT8 | 5090, 2×&nbsp;3080 | 161 | 274 (2&nbsp;sessions) | 6,955 (33k) +&nbsp;1.8&nbsp;s&nbsp;flip | – |
| Qwen3.8-27B | NVFP4 | 5090, 2×&nbsp;3080 | 194 | 335 (2&nbsp;sessions) | 5,448 (32k) +&nbsp;1.0&nbsp;s&nbsp;flip | – |
| [Qwen3.8-Flash-Next](https://huggingface.co/nvidia/Qwen3.8-Flash-Next-NVFP4) | NVFP4 | 5090, 2×&nbsp;3080, 2×&nbsp;V100 | 409 / 235 / 142 | 863–963 (8&nbsp;sessions) | 8,270 (233k) | 0.43&nbsp;s |
| Mistral 5 Nano 95B ([NemoChonk-Nano-95B-A7B](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)) | MXFP4 experts, MXFP8 dense | 5090, 2×&nbsp;3080 | 278 | 1,000 (8&nbsp;sessions) | 11,600 (221k) | 0.20&nbsp;s |
| Mistral 5 Flash 422B ([NemoChonk-Flash-422B-A24B](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview)) | EXL3 3&nbsp;bpw | 5090, 2×&nbsp;3080, 2×&nbsp;V100 | 47 / 59 / 62 | – | 1,830 (100k) | – |
| DeepSeek-V4.1-Flash ([DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)) | EXL3 2.5&nbsp;bpw | 5090, 2×&nbsp;3080, 2×&nbsp;V100 | 91 / 64 | 95 (8&nbsp;sessions) | 5,615 (93k) | 0.33&nbsp;s |
| DeepSeek-V4.1-Flash | GGUF UD-IQ1_S experts, EXL3 dense | 5090, 2×&nbsp;3080, 2×&nbsp;V100 | 262 / 131 | 342 (8&nbsp;sessions) | 7,307 (92k) | 0.15&nbsp;s |

Decode and prefill in tokens/s. Follow-up is the time to the first token of a short question after a
long prompt. Flash-Next is shown writing code, reasoning and prose. DeepSeek is shown writing code and
prose; its first answer after a start takes up to about 3 seconds longer. Mistral 5 Flash speeds up within a
topic; shown are the first, second and third question. The dense layers of Mistral 5 Nano are in 16 bits in
its checkpoint, and the server [rounds them](docs/flliper/models.md#weights) while it loads.

Measured in December 2026, the 27B in INT8 in September, on one PC: RTX 5090 (400 W), RTX 3080 20 GB (230 W), Tesla
V100 16 GB (250 W), Ryzen 9 5950X, 128 GB RAM. [More figures](docs/flliper/performance.md)

Qwen3.8-27B is experimental in 0.1. It also runs in FP8. DeepSeek's experts can come out of a GGUF file as well.
[Models and formats](docs/flliper/models.md)

## How it works

Dense models switch between two layouts on the same cards: a pipeline for long prompts, tensor
parallelism for decode. That switch is the flip in the table; short prompts skip it.

Mixture-of-experts models keep the dense layers on the fastest card and spread the experts over all
cards. What does not fit runs on the CPU.

The API is compatible with OpenAI and Anthropic. [All features](docs/flliper/features.md)

## Hardware

* NVIDIA RTX 30 or 50 series on Linux. The 40 series is accepted but untested.
* The mixture-of-experts models are set up for exactly the cards in the table: Nano 95B for the three
  RTX cards, the other three for two Tesla V100 besides.
* A 128 GB machine for the mixture-of-experts models, 80 GB of free host RAM for the 27B.
* 200 to 400 GB on a local NVMe disk, depending on the model.
* For direct copies between the cards: NVIDIA's open driver with a small patch, and a kernel module.
  Both are in `tools/rtx_driver`, [here is how to install them](docs/flliper/rtx_driver.md). Without
  them the servers run as well, only slower: [what is different then](docs/flliper/rtx_driver.md#without-it).

The container profiles are made for one 5090 and two 3080. Other cards have not been tried yet.
[Details](docs/flliper/hardware.md)

## Quickstart

Mistral 5 Nano 95B on an RTX 5090 and two RTX 3080 20 GB, with about 270 GB on a local NVMe disk:

```bash
git clone https://github.com/efschu/fLLiper.git flliper
cd flliper
docker build -f docker/Dockerfile --build-arg REVISION=$(git rev-parse HEAD) -t flliper:0.1 .

python3 -m venv ~/hf-cli && . ~/hf-cli/bin/activate
pip install huggingface_hub
hf download mistralai/NemoChonk-Nano-95B-A7B-Preview --local-dir /data/NemoChonk-Nano-95B-A7B

export MODEL_DIR=/data/NemoChonk-Nano-95B-A7B DATA_DIR=/data/flliper-nano
scripts/serve/nemochonk-nano-95b.sh prepare     # once, 16 minutes
scripts/serve/nemochonk-nano-95b.sh             # ends with "server answers at http://127.0.0.1:31030"
```

The script finds the cards and says all at once what is missing, before it starts anything.
Building the image takes about 40 minutes, once ([what it needs](docs/flliper/build_image.md)). The server has no
authentication, so keep the port private. [Step by step](docs/flliper/quickstart.md)

The other mixture-of-experts models have a start script each in `scripts/serve` as well.
[Weights and settings, model by model](docs/flliper/models.md). Of
[Qwen3.8-27B](docs/flliper/quickstart.md#qwen38-27b-and-the-container-profiles-experimental) the INT8 weights are not
public yet; those in NVFP4 and FP8 are.

[Known issues](docs/flliper/KNOWN_ISSUES.md) · [Release notes](docs/flliper/RELEASE_NOTES.md) ·
[Coming from SGLang or htsglang](docs/flliper/RELEASE_NOTES.md#migration-from-htsglang-and-sglang-names)

## License

[Apache 2.0](LICENSE). Derived from SGLang, Copyright the SGLang Team; see
[changes](CHANGES_FROM_SGLANG.md) and [third-party notices](NOTICE).
