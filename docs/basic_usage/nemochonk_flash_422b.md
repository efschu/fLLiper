# NemoChonk-Flash-422B-A24B

A mixture of experts with 422 billion weights on one RTX 5090 (32 GB), two RTX 3080 (20 GB), two Tesla V100 (16 GB) and a processor with 128 GB of memory. The model stays as its publishers packed it, EXL3 at 3.0 bits,
but for the drafter: its experts come from another package (step 3 under Weights), and eight of its matrices, in 16 bits in the checkpoint, are rounded to MXFP8 by the server while it loads. The drafter only proposes words, the model decides on each of them. The context is 1 048 576 tokens; keys and values lie in host memory, long conversations also on disk.

These settings are for exactly these cards. Other cards need another split and are not supported yet.

## What the host needs

- Linux, Docker with the NVIDIA container toolkit, 128 GB of memory and swap, about 200 GB free on an NVMe disk; conversations use up to 280 GB where there is room
- two NVIDIA drivers side by side: the current open one for the RTX cards and 580 for the V100s (their last one), [how to build and install it](../flliper/v100_driver.md)
- a patch to the first of the two. With it the cards copy straight into each other's memory; without it the server works, but slower: [direct copies between the cards](../flliper/rtx_driver.md)

## The server

The start scripts come with the repository. Everything else is in an image that your machine builds once, in about 40 minutes ([what that takes](../flliper/build_image.md)). The commands on this page are given in the folder of the repository.

```bash
git clone https://github.com/efschu/fLLiper.git flliper
cd flliper
docker build -f docker/Dockerfile --build-arg REVISION=$(git rev-parse HEAD) -t flliper:0.1 .        # the name the scripts look for; IMAGE= names another one
```

## Files

`MODEL_DIR` is the checkpoint, `DATA_DIR` a directory of your own on the NVMe disk.

1. Download the checkpoint, EXL3 at 3.0 bits (176 GB), into `MODEL_DIR`. Its licence is Mistral's own, read `LICENSE.md` on [the model's page](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview) first.

   ```bash
   python3 -m venv ~/hf-cli && . ~/hf-cli/bin/activate        # Debian and Ubuntu want `apt install python3-venv` first
   pip install huggingface_hub
   hf download aitamedia/NemoChonk-Flash-422B-EXL3-3.0bpw --revision 13e48fc4aaaffc1daf4c3e2c429d1aca0531128d \
     --local-dir /data/NemoChonk-Flash-422B-A24B-EXL3-3.0bpw
   ```

   By their checksums its weights are the files we measured with, but we have not started this folder itself yet. It brings the image part along (3.4 GB of the 176), which ours did not; the server takes it from step 3.

2. The index of its experts (2 MB, a few minutes, no card needed). It lets the server read one expert at a time straight from the checkpoint:

   ```bash
   MODEL_DIR=/data/NemoChonk-Flash-422B-A24B-EXL3-3.0bpw scripts/serve/nemochonk-flash-422b.sh prepare
   ```

3. The image part (3.2 GiB), from Mistral's own checkpoint, and the experts of the MTP head at 2.0 / 1.5 bits (2.3 GiB), from `jayleaton/NemoChonk-Flash-422B-A24B-EXL3-TensorFold`. Only these tensors are downloaded:

   ```bash
   export DATA_DIR=/data/flliper-422b
   mkdir -p "$DATA_DIR"
   python3 tools/nemochonk_flash/fetch_parts.py vision "$DATA_DIR/vision.safetensors"
   python3 tools/nemochonk_flash/fetch_parts.py mtp    "$DATA_DIR/mtp-experts-175.safetensors"
   ```

   Both are optional, but the script asks for a file that is not there. Start with `VISION_FILE=""` to go without the image part: the server then reads text only. Start with `MTP_FILE=""` to go without the other: it takes the
   MTP experts of the checkpoint, which cost 3.3 GiB more of host memory.

## Start

```bash
MODEL_DIR=/data/NemoChonk-Flash-422B-A24B-EXL3-3.0bpw DATA_DIR=/data/flliper-422b scripts/serve/nemochonk-flash-422b.sh
docker logs -f flliper-422b          # ready: "CXXWARM BOOT OK"
```

The script finds the cards, how fast their slots are, the memory and the drivers by itself. If something does not fit, it says all of it at once and starts nothing. `DRY=1` prints the command and starts nothing.

A start takes about six minutes. The first start compiles the kernels for your cards: 10 minutes in all on our machine, more on a slower processor. The script waits for it and ends with `server answers at http://…`, or with an error; Ctrl-C ends only the waiting. Meanwhile `docker ps` says `starting`, and `docker top flliper-422b | grep -E 'cicc|ptxas'` shows the compiler at work. The server speaks the OpenAI and the Anthropic protocol on `http://127.0.0.1:31030`. A `response_format` on `/v1/chat/completions` is enforced.

`docker stop flliper-422b` ends it. The server takes 20 to 40 seconds for that, up to 80 while an answer is being written; the container is started with a patience of 100 seconds, so give `docker stop` no shorter `-t`.

| Variable | Default | |
|---|---|---|
| `MODEL_DIR` | – | the weights |
| `DATA_DIR` | – | a folder of your own on a fast local disk: what the server learns about the experts. One for each model: in a shared one each model writes its count of the experts over the other's and begins anew |
| `VISION_FILE`, `MTP_FILE` | the two files of step 3 in `DATA_DIR` | `""` = without |
| `V100_DRIVER` | `/usr/local/lib/nvidia-v` | the folder of the second driver |
| `NV_SOURCE` | found in `/usr/src` or `/opt` | the source of the running NVIDIA driver, for its headers. Only for direct copies between the cards |
| `IMAGE`, `NAME` | `flliper:0.1`, `flliper-422b` | image and container |
| `HOST`, `PORT` | 127.0.0.1, 31030 | the same for every model; there is no authentication: do not open it to a network you do not trust |
| `WAIT_S` | 3600 | so many seconds the script waits for the server's answer; 0 = it ends as soon as the container runs |
| `CONTEXT` | 1048576 | tokens, shared by the running requests |
| `SEATS` | 4 | answers written at the same time, 12 at the most; who comes beyond that waits. A seat takes its place on the cards when a second answer begins beside the first, and gives it back when that one ends. 1 = one seat for good. `REQUESTS`, the older name, is read where `SEATS` is not set |
| `DISK_GIB` | 30 | only with `POT_DIR=""`: conversations of this model kept on disk; one of 240 000 tokens takes about 4 GiB |
| `POT_DIR`, `POT_GB` | `flliper-conversations` beside `DATA_DIR`, 280 | one folder for the conversations of all models you run, and how many GB they may take there together. What was not used for the longest time goes first, whichever model it is of. 35 GB of the disk stay free beside them: when less is free, also because of other files, the oldest go. Set `POT_GB` to what the disk has room for. `POT_DIR=""` = each model keeps its own in `DATA_DIR` |
| `RESERVE_MIB` | 0 | memory of the RTX 5090 the server leaves alone, for example for a game |
| `MEMORY`, `PROTECT` | all but 4 GB, all but 14 GB | the most the container may take of the host's memory, and how much of that is kept from being swapped out |
| `CGROUP` | `flliper.slice` | a slice of its own, for that protection; `none` = Docker's |
| `CPUS` | all | the cores the container may use, for example `0-15` |
| `GPUS` | the first that fit | with more cards of a kind: which ones, by PCI address (`0000:01:00.0`) or UUID, separated by commas |
| `V100_A`, `V100_B` | found | the order of the two V100s, by PCI address |
| `EXL3_EXT_DIR` | `/opt/flliper/exl3-ext` | inside the image: the EXL3 kernels of the RTX cards |
| `PROJECTION_DIR` | – | a directory with `manifest.json`: the same model with some directions taken out, served as `NemoChonk-Flash-422B-A24B:abl` |
| `EXTRA_ENV`, `EXTRA_VOLUMES` | – | more `-e` and `-v` for docker, separated by blanks. Arguments behind the script's name go to the server |

## Good to know

- **The server learns.** It counts which experts are asked for and keeps the count in `DATA_DIR/state`. By this count a start places the busy ones on the RTX 5090. The first start has none of yours yet and goes by the one that comes with the scripts (`scripts/serve/counts`, taken from the questions a release is tested with). While it runs, the busy ones move there as well, but only where the cards can
  copy straight into each other's memory. Without NVIDIA's patched driver every expert stays where the start put it: [what that means](../flliper/rtx_driver.md#without-it).
- **All models share the room for conversations.** They lie in `flliper-conversations` beside `DATA_DIR`, one folder for each model, and take 280 GB together (`POT_DIR`, `POT_GB`). What was not used for the longest time goes first,
  whichever model it is of. If conversations of an earlier version lie in `DATA_DIR/l3`, the script says so and names the command that brings them there: once, while no server runs.
- **Compiled kernels** lie in two Docker volumes, `flliper-kernels-…` and `flliper-triton-…`, named after the image. The first start of a model fills them. A newer image gets
  volumes of its own: `docker volume ls -q -f name=flliper-` lists them, `docker volume rm` takes an old one away.
- **Host memory is full by design.** About 71 GiB of experts lie there. If the system swaps them out, answers stop for seconds. The script gives the server a slice of its own with protected memory (`CGROUP`, `PROTECT`; needs
  root, systemd and cgroup v2). It is a soft protection: do not run anything large beside the server.
- **A conversation is found again by its text.** Tools stand at the beginning of a prompt. The server sorts them by name, but a tool that is missing in one request makes the whole conversation be read anew. Let your client connect all its MCP
  servers before it sends the first message.
- **Room for a game or another program.** Set `RESERVE_MIB` to as much of the RTX 5090 as that program needs. The server leaves this memory alone, and what the program takes of it costs the server nothing. Only the reserve is
  a promise. A program that takes more gets room as well, but the server notices it only once it has taken memory, and then sends experts away: one that asks at once for more than is free is refused by the driver, and many
  games ask once. What a program has taken comes back to the server when it ends. This server frees no memory on command (`POST /vram/yield` is refused): set the reserve before the start.
