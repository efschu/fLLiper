# Qwen3.8-Flash-Next

A mixture of experts on one RTX 5090 (32 GB), two RTX 3080 (20 GB) and two Tesla V100 (16 GB). The weights stay as NVIDIA published them: experts in NVFP4, everything else in 16 bits, nothing is quantized again. All experts fit on the five
cards. A second, small model, DFlash2, drafts eight tokens ahead. The context is 1 048 576 tokens; keys and values lie in host memory, conversations also on disk. Questions may contain pictures.

The settings are for exactly these cards. Other cards need another split and are not supported yet.

## What the host needs

- Linux and Docker with the NVIDIA container toolkit
- 128 GB of memory and swap. The server uses nearly all of it: run nothing large beside it
- about 400 GB on a local NVMe disk: 134 GB for the weights, 136 GB for two more forms of the experts, 125 GB for conversations (up to 280 GB where there is room). The weights have to stay on it: the embeddings of each layer are read from there for every token
- NVIDIA's driver with the open kernel modules. With a patch to them the cards copy straight into each other's memory; without it the server works, but slower: [direct copies between the cards](../flliper/rtx_driver.md)
- a second NVIDIA driver for the V100 cards, 580, their last one, under names of its own so that both fit side by side: [how to build and install it](../flliper/v100_driver.md)

## The server

The start scripts come with the repository. Everything else is in an image that your machine builds once, in about 40 minutes ([what that takes](../flliper/build_image.md)). The commands on this page are given in the folder of the repository.

```bash
git clone https://github.com/efschu/fLLiper.git flliper
cd flliper
docker build -f docker/Dockerfile --build-arg REVISION=$(git rev-parse HEAD) -t flliper:0.1 .        # the name the scripts look for; IMAGE= names another one
```

## Weights

`MODEL_DIR` is the folder of the weights, `DRAFT_DIR` the one of the drafter.

1. Download both (133 GB and 1.2 GB). The weights have a licence of NVIDIA's, the drafter is Apache-2.0.

   ```bash
   python3 -m venv ~/hf-cli && . ~/hf-cli/bin/activate        # Debian and Ubuntu want `apt install python3-venv` first
   pip install huggingface_hub
   hf download nvidia/Qwen3.8-Flash-Next-NVFP4       --local-dir /data/Qwen3.8-Flash-Next
   hf download incoai/Qwen3.8-Flash-Next-DFlash2 --local-dir /data/Qwen3.8-Flash-Next-DFlash2
   ```

2. Convert the experts once (2 × 68 GB, 2.5 minutes on the RTX 5090 and 4 on a V100):

   ```bash
   MODEL_DIR=/data/Qwen3.8-Flash-Next scripts/serve/qwen3.8-flash-next.sh prepare
   ```

   This writes the experts twice more, into `MODEL_DIR/.formcache`: in the layout in which the RTX cards compute them and in the one of the V100 cards. The numbers do not change. The server reads these files while it runs, whenever an expert
   moves to another card.

## Start

```bash
MODEL_DIR=/data/Qwen3.8-Flash-Next DRAFT_DIR=/data/Qwen3.8-Flash-Next-DFlash2 DATA_DIR=/data/flliper-qwen scripts/serve/qwen3.8-flash-next.sh
docker logs -f flliper-qwen          # ready: "The server is fired up and ready to roll!"
```

A start takes about seven minutes. The first start compiles the kernels for your cards: 25 minutes in all on our machine, more on a slower processor. The script waits for it and ends with `server answers at http://…`, or with an error; Ctrl-C ends only the waiting. Meanwhile `docker ps` says `starting`, and `docker top flliper-qwen | grep -E 'cicc|ptxas'` shows the compiler at work. The server speaks the OpenAI and the Anthropic protocol on `http://127.0.0.1:31030`, the model is called `Qwen3.8-Flash-Next`. A `response_format` on `/v1/chat/completions` is enforced.

The script finds the cards, how fast their slots are, the memory and both drivers by itself. If something does not fit, it says all of it at once and starts nothing. `DRY=1` prints the command and starts nothing.

`docker stop flliper-qwen` ends the server, `docker rm flliper-qwen` clears the way for the next start. The container is started with a patience of 100 seconds, so give `docker stop` no shorter `-t`.

| Variable | Default | |
|---|---|---|
| `MODEL_DIR`, `DRAFT_DIR` | – | the weights, the drafter |
| `DATA_DIR` | – | a folder of your own on a fast local disk: what the server learns about the experts. One for each model: in a shared one each model writes its count of the experts over the other's and begins anew |
| `V100_DRIVER` | `/usr/local/lib/nvidia-v` | where the second driver lies |
| `NV_SOURCE` | found in `/usr/src` or `/opt` | the source of the running NVIDIA driver, for its headers. Only for direct copies between the cards |
| `IMAGE`, `NAME` | `flliper:0.1`, `flliper-qwen` | image and container |
| `HOST`, `PORT` | 127.0.0.1, 31030 | the same for every model; there is no authentication: do not open it to a network you do not trust |
| `WAIT_S` | 3600 | so many seconds the script waits for the server's answer; 0 = it ends as soon as the container runs |
| `CONTEXT` | 1048576 | tokens of one conversation. The model was trained for 262 144; a conversation that grows beyond them is read again from its beginning with stretched positions (YaRN), at 2, 3 and 4 times that length |
| `TOKENS` | 2097152 | tokens the running requests share |
| `SEATS` | 8 | conversations that calculate at the same time, at the most. The memory of a further one, about 380 MiB of the RTX 5090, is taken when it comes and given back when it ends; more than so many wait. 1 = always exactly one. `REQUESTS`, the older name, is read where `SEATS` is not set |
| `DISK_GIB` | 90 | only with `POT_DIR=""`: conversations of this model kept on disk |
| `POT_DIR`, `POT_GB` | `flliper-conversations` beside `DATA_DIR`, 280 | one folder for the conversations of all models you run, and how many GB they may take there together. What was not used for the longest time goes first, whichever model it is of. 35 GB of the disk stay free beside them: when less is free, also because of other files, the oldest go. Set `POT_GB` to what the disk has room for. `POT_DIR=""` = each model keeps its own in `DATA_DIR` |
| `RESERVE_MIB` | 0 | memory of the RTX 5090 the server leaves alone, for example for a game. A request that would need it waits while others are answered; if it does not fit alone either it is refused, and the message says how much is missing |
| `MAX_PIXELS` | 4194304 | a larger picture in a question is scaled down to this |
| `MEMORY` | all but 8 GB | the most the container may take of the host's memory |
| `CGROUP` | `flliper.slice` where the host keeps Docker's containers to some of its cores, else Docker's | a slice of its own with all cores. `none` = Docker's, and the script says how many cores that leaves |
| `GPUS` | the first that fit | with more RTX cards of a kind: which ones, by PCI address (`0000:01:00.0`) or UUID, separated by commas |
| `PICTURES_DIR` | – | experimental: let the server make pictures, see below |
| `PROJECTION_DIR` | – | a directory with `manifest.json`: the same model with some directions taken out, served as `Qwen3.8-Flash-Next:abl` |
| `SAVER` | in the image | the patched library of `torch_memory_saver` |
| `EXTRA_ENV`, `EXTRA_VOLUMES` | – | more `-e` and `-v` for docker, separated by blanks. Arguments behind the script's name go to the server |

## Pictures the server makes

Experimental. With Qwen-Image 2.1 Turbo beside it, the same server also makes and edits pictures, on the RTX 5090. Its experts leave the card for that time and answers wait. Without `PICTURES_DIR` such a request is refused.

```bash
hf download Qwen/Qwen-Image-2.1-Turbo --local-dir /data/pictures/Qwen-Image-2.1-Turbo --exclude "transformer/*.safetensors" "text_encoder/*.safetensors"
hf download Comfy-Org/Qwen-Image-2.1  --local-dir /data/pictures/Comfy-Qwen-Image-2.1 diffusion_models/qwen_image_2.1_turbo_int8_convrot.safetensors text_encoders/qwen3vl_8b_int8_convrot.safetensors
```

`PICTURES_DIR` is then `/data/pictures`. These weights are for research only, read their licence.

## Good to know

- **Compiled kernels** lie in two Docker volumes, `flliper-kernels-…` and `flliper-triton-…`, named after the image. The first start of a model fills them. A newer image gets
  volumes of its own: `docker volume ls -q -f name=flliper-` lists them, `docker volume rm` takes an old one away.
- **All models share the room for conversations.** They lie in `flliper-conversations` beside `DATA_DIR`, one folder for each model, and take 280 GB together (`POT_DIR`, `POT_GB`). What was not used for the longest time goes first,
  whichever model it is of. If conversations of an earlier version lie in `DATA_DIR/l3`, the script says so and names the command that brings them there: once, while no server runs.
- **Conversations of the same model from a version before 0.1** are taken over by `scripts/serve/adopt_store.py OLD NEW`, once, while no server runs. Their files bear other names there; never rename them by hand. It takes seconds and no room, on XFS as `mkfs.xfs` makes it, or btrfs.
- **The server learns.** It counts which experts are asked for and keeps the count in `DATA_DIR/state`. By this count a start places the busy ones on the RTX 5090. The first start has none of yours yet and goes by the one that comes with the scripts (`scripts/serve/counts`, taken from the questions a release is tested with). While it runs, the busy ones move there as well. Without direct copies between
  the cards none moves from an RTX card to another meanwhile: [what that means](../flliper/rtx_driver.md#without-it).
- **A conversation is found again by its text.** Tools stand at the beginning of a prompt. The server sorts them by name, but a tool that is missing in one request makes the whole conversation be read anew. Let your client connect all its MCP
  servers before it sends the first message.
- **Room for a game or another program.** Set `RESERVE_MIB` to as much of the RTX 5090 as that program needs. The server leaves this memory alone, and what the program takes of it costs the server nothing. Only the reserve is
  a promise. A program that takes more gets room as well, but the server notices it only once it has taken memory, and then sends experts away: one that asks at once for more than is free is refused by the driver, and many
  games ask once. What a program has taken comes back to the server when it ends. Without a reserve this server frees memory on command: `POST /vram/yield` with `{"card": 0, "mib": 4096}` finishes
  what it is writing, frees that much and then stands still; requests wait until `POST /vram/resume` with `{"card": 0}`. The other models' servers do not have this.
- **The V100 cards may sit in slow slots.** The start measures the link of each and gives it experts accordingly.
