# NemoChonk-Nano-95B-A7B

A mixture of experts with 95 billion weights on one RTX 5090 (32 GB) and two RTX 3080 (20 GB). The experts stay as Mistral published them, in MXFP4, and all of them fit on the three
cards. The context is 1 048 576 tokens; keys and values lie in host memory, conversations also on disk.

The dense layers lie in Mistral's checkpoint in 16 bits, and the server rounds them to MXFP8 while it loads. For attention, shared experts and dense blocks the checkpoint has the scales. For the `lm_head` and the 160 projections of the recurrent layers it has none, so
the server computes its own. This takes 3.6 GiB less of the RTX 5090, which is room for experts.

The settings are for exactly these cards. Other cards need another split and are not supported yet.

## What the host needs

- Linux and Docker with the NVIDIA container toolkit
- 128 GB of memory, which is what the model was measured with
- about 270 GB on a local NVMe disk: 63 GB for the weights, 48 GB for a second form of the experts, 150 GB for conversations (up to 280 GB where there is room), some GB for compiled kernels
- NVIDIA's driver with the open kernel modules. With a patch to them the cards copy straight into each other's memory; without it the server works, but slower: [direct copies between the cards](../flliper/rtx_driver.md)

## The server

The start scripts come with the repository. Everything else is in an image that your machine builds once, in about 40 minutes ([what that takes](../flliper/build_image.md)). The commands on this page are given in the folder of the repository.

```bash
git clone https://github.com/efschu/fLLiper.git flliper
cd flliper
docker build -f docker/Dockerfile --build-arg REVISION=$(git rev-parse HEAD) -t flliper:0.1 .        # the name the scripts look for; IMAGE= names another one
```

## Weights

`MODEL_DIR` is the folder of the weights.

1. Download them (63 GB). Their licence is Mistral's own, read `LICENSE.md` first.

   ```bash
   python3 -m venv ~/hf-cli && . ~/hf-cli/bin/activate        # Debian and Ubuntu want `apt install python3-venv` first
   pip install huggingface_hub
   hf download mistralai/NemoChonk-Nano-95B-A7B-Preview --local-dir /data/NemoChonk-Nano-95B-A7B
   ```

2. Convert them once (48 GB, 16 minutes on the RTX 5090):

   ```bash
   MODEL_DIR=/data/NemoChonk-Nano-95B-A7B scripts/serve/nemochonk-nano-95b.sh prepare
   ```

   This writes the experts a second time, into `MODEL_DIR/.formcache`, in the layout in which the cards compute them. The numbers do not change. The server reads this file while it runs, whenever an expert moves to another card.

## Start

```bash
MODEL_DIR=/data/NemoChonk-Nano-95B-A7B DATA_DIR=/data/flliper-nano scripts/serve/nemochonk-nano-95b.sh
docker logs -f flliper-nano-95b          # ready: "The server is fired up and ready to roll!"
```

A start takes three to six minutes. The first start compiles the kernels for your cards: 9 minutes in all on our machine, more on a slower processor. The script waits for it and ends with `server answers at http://…`, or with an error; Ctrl-C ends only the waiting. Meanwhile `docker ps` says `starting`, and `docker top flliper-nano-95b | grep -E 'cicc|ptxas'` shows the compiler at work. The server speaks the OpenAI and the Anthropic protocol on `http://127.0.0.1:31030`, the model is called `NemoChonk-Nano-95B-A7B`. A `response_format` on `/v1/chat/completions` is enforced.

The script finds the cards, how fast their slots are, the memory and the driver by itself. If something does not fit, it says all of it at once and starts nothing. `DRY=1` prints the command and starts nothing.

`docker stop flliper-nano-95b` ends the server, `docker rm flliper-nano-95b` clears the way for the next start. The container is started with a patience of 100 seconds, so give `docker stop` no shorter `-t`.

| Variable | Default | |
|---|---|---|
| `MODEL_DIR` | – | the weights |
| `DATA_DIR` | – | a folder of your own on a fast local disk: what the server learns about the experts. One for each model: in a shared one each model writes its count of the experts over the other's and begins anew |
| `NV_SOURCE` | found in `/usr/src` or `/opt` | the source of the running NVIDIA driver, for its headers. Only for direct copies between the cards |
| `IMAGE`, `NAME` | `flliper:0.1`, `flliper-nano-95b` | image and container |
| `HOST`, `PORT` | 127.0.0.1, 31030 | the same for every model; there is no authentication: do not open it to a network you do not trust |
| `WAIT_S` | 3600 | so many seconds the script waits for the server's answer; 0 = it ends as soon as the container runs |
| `CONTEXT` | 1048576 | tokens of one conversation |
| `TOKENS` | 2097152 | tokens the running requests share |
| `SEATS` | 8 | answers written at the same time; who comes beyond that waits. A seat takes its place on the cards when a second answer begins beside the first, and gives it back when that one ends. 1 = one seat for good. `REQUESTS`, the older name, is read where `SEATS` is not set |
| `DISK_GIB` | 150 | only with `POT_DIR=""`: conversations of this model kept on disk |
| `POT_DIR`, `POT_GB` | `flliper-conversations` beside `DATA_DIR`, 280 | one folder for the conversations of all models you run, and how many GB they may take there together. What was not used for the longest time goes first, whichever model it is of. 35 GB of the disk stay free beside them: when less is free, also because of other files, the oldest go. Set `POT_GB` to what the disk has room for. `POT_DIR=""` = each model keeps its own in `DATA_DIR` |
| `RESERVE_MIB` | 0 | memory of the RTX 5090 the server leaves alone, for example for a game. A request that would need it waits while others are answered; if it does not fit alone either it is refused, and the message says how much is missing |
| `MEMORY` | all but 8 GB | the most the container may take of the host's memory |
| `CGROUP` | `flliper.slice` where the host keeps Docker's containers to some of its cores, else Docker's | a slice of its own with all cores. `none` = Docker's, and the script says how many cores that leaves |
| `GPUS` | the first that fit | with more cards of a kind: which ones, by PCI address (`0000:01:00.0`) or UUID, separated by commas |
| `PROJECTION_DIR` | – | a directory with `manifest.json`: the same model with some directions taken out, served as `NemoChonk-Nano-95B-A7B:abl` |
| `EXTRA_ENV`, `EXTRA_VOLUMES` | – | more `-e` and `-v` for docker, separated by blanks. Arguments behind the script's name go to the server |

## Good to know

- **All models share the room for conversations.** They lie in `flliper-conversations` beside `DATA_DIR`, one folder for each model, and take 280 GB together (`POT_DIR`, `POT_GB`). What was not used for the longest time goes first,
  whichever model it is of. If conversations of an earlier version lie in `DATA_DIR/l3`, the script says so and names the command that brings them there: once, while no server runs.
- **The server learns.** It counts which experts are asked for and keeps the count in `DATA_DIR/state`. By this count a start places the busy ones on the RTX 5090. The first start has none of yours yet and goes by the one that comes with the scripts (`scripts/serve/counts`, taken from the questions a release is tested with). While it runs, the busy ones move there as well, but only where the cards can
  copy straight into each other's memory. Without NVIDIA's patched driver every expert stays where the start put it: [what that means](../flliper/rtx_driver.md#without-it).
- **A conversation is found again by its text.** Tools stand at the beginning of a prompt. The server sorts them by name, but a tool that is missing in one request makes the whole conversation be read anew. Let your client connect all its MCP
  servers before it sends the first message.
- **Compiled kernels** lie in two Docker volumes, `flliper-kernels-…` and `flliper-triton-…`, named after the image. The first start of a model fills them. A newer image gets
  volumes of its own: `docker volume ls -q -f name=flliper-` lists them, `docker volume rm` takes an old one away.
- **Room for a game or another program.** Set `RESERVE_MIB` to as much of the RTX 5090 as that program needs. The server leaves this memory alone, and what the program takes of it costs the server nothing. Only the reserve is
  a promise. A program that takes more gets room as well, but the server notices it only once it has taken memory, and then sends experts away: one that asks at once for more than is free is refused by the driver, and many
  games ask once. What a program has taken comes back to the server when it ends. This server frees no memory on command (`POST /vram/yield` is refused): set the reserve before the start.
