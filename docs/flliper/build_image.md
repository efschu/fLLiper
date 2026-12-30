# Building the image

[← README](../../README.md)

One container image holds everything the server needs except the drivers and the weights. `docker/Dockerfile` says how
it is made, and your machine can make it. That takes no graphics card.

**You need**

- Docker 23 or newer with its plugin buildx: Docker's own packages bring it, beside `docker.io` of Ubuntu or Debian
  install `docker-buildx`,
- about 60 GB of free space where Docker keeps its data. The finished image takes 18 GB of it,
- an internet connection: the build downloads Ubuntu, NVIDIA's compilers, the Python packages and four files of this
  release,
- some patience: it took us 38 minutes on eight cores.

1. Get the repository with git. An archive without the folder `.git` will not do: the build takes the sources from
   there, as they were committed.

   ```bash
   git clone https://github.com/efschu/fLLiper.git flliper
   cd flliper
   ```

2. Build the image. The start commands look for the name `flliper:0.1`; `IMAGE=` in front of them names another one.

   ```bash
   docker build -f docker/Dockerfile --build-arg REVISION=$(git rev-parse HEAD) -t flliper:0.1 .
   ```

3. Ask it what it is. The answer names the commit it was built from.

   ```bash
   docker run --rm -e MODE=pdflip flliper:0.1 version
   ```

**The first start of each model takes longer.** It compiles the kernels for your cards: 9 minutes for Mistral 5 Nano
95B on our machine, 25 for Qwen3.8-Flash-Next, 10 for Mistral 5 Flash 422B, 7 for DeepSeek-V4.1-Flash. They stay in two
Docker volumes, so the next start does not wait for them. If you want them in an image, for a second machine with the
same cards for example, start every model once and run

```bash
docker/add_kernels.sh flliper:0.1 flliper:0.1-kernels          # with the 27B: what you gave for REV as a third argument, if there is more than one
```

It says how many kernels went in. If it finds that a model was never started, or that the new image would compile one
of FlashInfer's or torch's kernels again, it names it and makes no image. In front of the command you can tell it
more; the names are `27b` and those of the scripts in `scripts/serve` without `.sh`:

- `WITHOUT="27b deepseek-v4.1-flash"`: do without the kernels of these models.
- `SEEN="nemochonk-nano-95b"`: you did start this one, its container is gone.
- `STARTED=<image>`: you started the models with an earlier image. A kernel is taken over if the content of its
  sources has stayed the same. The kernels of Triton and of this server carry a checksum of their sources in their
  names; one whose source has changed is not used and is compiled at the first start.

A start may still compile a few. For some kernels it measures several forms against each other on your card, and
another winner can need one that no start has needed before.

**On another computer.** The kernels are machine code for one kind of card each, and their names say which. On another
kind the first start compiles its own, as if there were none. The version of the driver is in no name and in no check,
so another one should take them as they are, if it knows CUDA 13.0 (12.8 for the V100). That is how we read the
sources. We have not tried it on another computer.

**The four files** are FlashInfer and this repository's own kernels for the RTX cards, 1Cat-vLLM for the Tesla V100, and
FFmpeg without its parts under the GPL. `docker/Dockerfile` has their names and checksums. The build takes them from the
page of the release. If you have them already, put them into one folder, let `python3 -m http.server 8000` serve it, and
add `--build-arg FILES=http://<your address>:8000`.

**Licences.** The image holds NVIDIA's compilers and libraries under NVIDIA's own agreements, and many packages of others
under theirs. Section 7 of [NOTICE](../../NOTICE) lists them. Read it before you hand an image on to somebody else.
