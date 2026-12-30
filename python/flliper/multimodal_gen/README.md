# Image generation: Qwen-Image 2.1

This package generates and edits images with Qwen-Image 2.1 and its eight-step Turbo checkpoint. It is the only image model in this repository.

## Inside the language model's server

This is the way fLLiper uses it. The language model's server frees a card, loads the image model there, computes the image and gives the card back. No second server and no second process is started. [INPROCESS.md](INPROCESS.md) describes the interface, the files it reads and how much memory each step takes.

The additional Python packages are in [requirements-bild.txt](requirements-bild.txt). Install them with `--no-deps`, none of them may replace the server's own packages.

## As a server of its own

```bash
flliper serve --model-type diffusion --model-path Qwen/Qwen-Image-2.1-Turbo --num-gpus 1
```

It answers on the OpenAI-compatible image endpoints. This way comes from SGLang and is not tested here.

## Where the code comes from

- [SGLang](https://github.com/sgl-project/sglang) (Apache-2.0): the package itself and the kernels for Qwen-Image 2.1.
- [FastVideo](https://github.com/hao-ai-lab/FastVideo) (Apache-2.0): SGLang's package started as a fork of it.
- [xDiT](https://github.com/xdit-project/xDiT) (Apache-2.0): the parallelism library.
- [diffusers](https://github.com/huggingface/diffusers) (Apache-2.0): the pipeline design and the Qwen-Image components.
