# DeepSeek-V4.1-Flash

DeepSeek-V4.1-Flash-1214 on one RTX 5090 (32 GB), two RTX 3080 (20 GB), two Tesla V100 (16 GB), the processor and an NVMe disk. The model stays as Mia-AiLab packed it, EXL3 at 2.5 bits, but for two things:

- The matrices of the two Engram blocks lie there in 16 bits, and the server rounds them to six while it loads. That leaves 354 MiB more of the RTX 5090 to experts. `EXTRA_ENV="FLLIPER_DS41_ENGRAM_PACKED=0"` in front of the start command keeps the 16 bits.
- The routers' bias is the one DeepSeek published. Mia-AiLab's files have it rounded to 16 bits.

The context is set to 1 048 576 tokens. Answers have been checked with prompts of up to 357 503 tokens so far. One of 92 717 tokens is read at 5 615 tokens a second, its first token comes after 16.5 seconds; one of 234 311 goes through all five cards at once, at 6 940 tokens a second, and its first token comes after 33.8 seconds. The next question in the same conversation reads only what is new: its first token comes after less than a second.

A little under half of its 15 360 experts lie on the cards. The rest lies in host memory, where the processor computes them; the ones a conversation asks for most move onto the cards while it runs. The Engram tables, 203 GB, stay on the disk, and
every token reads its own rows from them.

The settings are for exactly these cards. Other cards need another split and are not supported yet.

## What the host needs

- Linux and Docker with the NVIDIA container toolkit
- 128 GB of memory, which is what the model was measured with, and some swap
- a processor with AVX2. It was measured with 16 cores
- about 400 GB: 184 GB for the weights, 204 GB for the Engram tables and the token embedding, some GB for compiled kernels. Conversations come on top: 35 GB at the least, up to 280 GB where there is room. **The tables have to lie on an NVMe disk**, the weights should: experts are read from them while the server runs
- two NVIDIA drivers side by side: the current open one for the RTX cards and 580 for the V100s (their last one), [how to build and install it](../flliper/v100_driver.md)
- a patch to the first of the two. With it the cards copy straight into each other's memory; without it the server works, but slower: [direct copies between the cards](../flliper/rtx_driver.md)

## The server

The start scripts come with the repository. Everything else is in an image that your machine builds once, in about 40 minutes ([what that takes](../flliper/build_image.md)). The commands on this page are given in the folder of the repository.

```bash
git clone https://github.com/efschu/fLLiper.git flliper
cd flliper
docker build -f docker/Dockerfile --build-arg REVISION=$(git rev-parse HEAD) -t flliper:0.1 .        # the name the scripts look for; IMAGE= names another one
```

## Weights

`MODEL_DIR` is the folder of the weights, `ENGRAM_DIR` the one of the tables. Both are under the MIT licence. The revisions are the ones the server was tested with.

1. Download the weights (184 GB) and, from DeepSeek's own repository, the two files with the tables (203 GB):

   ```bash
   python3 -m venv ~/hf-cli && . ~/hf-cli/bin/activate        # Debian and Ubuntu want `apt install python3-venv` first
   pip install huggingface_hub
   hf download Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-2xRTX-PRO-6000 --revision 1de5e12afe3615d0bef641646bb13db941049123 \
     --local-dir /data/DeepSeek-V4.1-Flash-EXL3-2.5bpw
   hf download deepseek-ai/DeepSeek-V4.1-Flash-1214 --revision 1589ebaad349c28fa53ee02584ff0b48c1728522 --local-dir /mnt/fast/DeepSeek-V4.1-Flash-Engram \
     model.safetensors.index.json model-00047-of-00048.safetensors model-00048-of-00048.safetensors
   ```

2. Write the index of the experts once (2 MB, no card needed):

   ```bash
   MODEL_DIR=/data/DeepSeek-V4.1-Flash-EXL3-2.5bpw scripts/serve/deepseek-v4.1-flash.sh prepare
   ```

   It goes into `MODEL_DIR/.formcache` and lets the server read one expert at a time straight from the checkpoint. This step converts no weights.

## Smaller experts, optional

The server can take the 15 360 routed experts from Unsloth's GGUF `UD-IQ1_S` instead, 1.6 to 2.1 bits a weight. One of them is a third smaller: about two thirds lie on the cards then, not a little under half, and 35 GiB in host memory
instead of 90. The token embedding stays in memory then, too (1.3 GB): a round of an answer is 0.2 ms shorter for it. The matrices of the two Engram blocks come from the GGUF files, too, in six bits. Everything else (attention, shared experts, router, embedding, drafter, images, the Engram tables) stays the one of `MODEL_DIR`, so both folders are needed. Fewer bits an expert are less exact answers.

With them a prompt of 226 000 tokens is read at 8 900 tokens a second: right after a start its first token comes after 25.4 seconds. It goes through all five cards at once; in the ordinary way it was 29.3 seconds. After many prompts, one of 234 000 beside seven conversations that are being written
(they wait until it is read) took 26.5 seconds through all five cards and 35.8 in the ordinary way, which takes longer once the main card holds the experts of earlier prompts. The server chooses between the two by itself, by which it reckons to be faster. Code is written at 262 tokens a second and prose at 131 (one conversation, temperature 0). Measured on 30 December 2026.

```bash
hf download unsloth/DeepSeek-V4.1-Flash-1214-GGUF --revision d84dcdef7b153330554f89c54070152486b12b8f --include 'UD-IQ1_S/*-0000[1-4]-of-00005.gguf' \
  --local-dir /data/DeepSeek-V4.1-Flash-GGUF
```

122 GB, under the MIT licence like the rest. The fifth part, the Engram tables once more, is not needed. Start the server with `GGUF_DIR=/data/DeepSeek-V4.1-Flash-GGUF/UD-IQ1_S` beside the variables below; the files are only read, nothing
is converted.

## Start

```bash
MODEL_DIR=/data/DeepSeek-V4.1-Flash-EXL3-2.5bpw ENGRAM_DIR=/mnt/fast/DeepSeek-V4.1-Flash-Engram DATA_DIR=/data/flliper-deepseek scripts/serve/deepseek-v4.1-flash.sh
docker logs -f flliper-deepseek          # ready: "The server is fired up and ready to roll!"
```

A start takes three to four minutes (188 to 236 seconds), with the experts of UD-IQ1_S less than three (148 to 171): of those 35 GiB lie in host memory and have to be put there, of EXL3's 90. That is on our machine, with the V100s' driver as this repository builds it. The first start compiles the kernels for your cards: 7 minutes in all, more on a slower processor. The script waits for it and ends with `server answers at http://…`, or with an error; Ctrl-C ends only the waiting. Meanwhile `docker ps` says `starting`, and `docker top flliper-deepseek | grep -E 'cicc|ptxas'` shows the compiler at work. The server speaks the OpenAI and the Anthropic protocol on `http://127.0.0.1:31030`, the model is called `DeepSeek-V4.1-Flash`.

**Images** go in as `image_url` parts of a message, as a URL or `data:image/...;base64,...`, several in one request, anywhere in a conversation, also in the results of tools. An image takes up to 1 024 tokens. Its encoder (926 MB) lies in
host memory and is on the RTX 5090 only while it computes one. `EXTRA_ENV="FLLIPER_FORMHP_VISION=off"` switches images off; a request with one is refused then.

**The form of an answer is enforced** for `response_format` (`json_schema`, `json_object`), `json_schema`, `regex`, `ebnf` and a tool call that has to be made (`tool_choice` `"required"` or one function), also behind the model's
thinking. Such an answer is computed token by token, without the drafter, and is slower for it. `structural_tag` is not enforced: a request with it is refused with HTTP 400. With `tool_choice` `"auto"` the model's tool calls are read as
usual, those of tools marked `strict` too, but nobody checks them against the schema.

**Look once whether the driver has taken the experts' memory:**

```bash
docker logs flliper-deepseek 2>&1 | grep 'cudaHostRegister('
```

No line, or lines with small ranges, is right. `the range stays unpinned` behind a range of a billion bytes or more says that the driver has refused it: the answers are right all the same, but every copy to that card is slow. End
whatever else holds memory and start again. If the line comes back, leave more experts unregistered: `EXTRA_ENV="FLLIPER_FORMHP_COLD_PAGED_GIB=8"`, the script itself sets 6.

**Look once whether the Engram tables are read by their native reader:**

```bash
docker logs flliper-deepseek 2>&1 | grep 'DS41 Engram: no native reader'
```

No line is right. The image brings the reader, and the compiler for it where it has to be built anew. With the line the answers are the same, but a prompt's rows come from the disk one after the other: before the server had this reader it read
long prompts at 400 to 750 tokens a second, so 100 000 tokens would take two to four minutes instead of 20 seconds.

The script finds the cards, how fast their slots are, the memory, the disk and the drivers by itself. If something does not fit, it says all of it at once and starts nothing. `DRY=1` prints the command and starts nothing.

`docker stop flliper-deepseek` ends the server, `docker rm flliper-deepseek` clears the way for the next start. The container is started with a patience of 100 seconds, so give `docker stop` no shorter `-t`.

| Variable | Default | |
|---|---|---|
| `MODEL_DIR` | – | the weights |
| `ENGRAM_DIR` | – | the Engram tables, on an NVMe disk. The first start writes the token embedding beside them (1.3 GB, into `.formcache`), which saves as much memory. If the folder cannot be written, the server starts all the same and the 1.3 GB stay in memory, as they do with `GGUF_DIR` |
| `DATA_DIR` | – | a folder of your own on a fast local disk: what the server learns about the experts. One for each model: in a shared one each model writes its count of the experts over the other's and begins anew |
| `GGUF_DIR` | – | the folder with parts 1 to 4 of `UD-IQ1_S`: the routed experts come from there, see above |
| `V100_DRIVER` | `/usr/local/lib/nvidia-v` | the folder of the second driver |
| `NV_SOURCE` | found in `/usr/src` or `/opt` | the source of the running NVIDIA driver, for its headers. Only for direct copies between the cards |
| `IMAGE`, `NAME` | `flliper:0.1`, `flliper-deepseek` | image and container |
| `HOST`, `PORT` | 127.0.0.1, 31030 | the same for every model; there is no authentication: do not open it to a network you do not trust |
| `WAIT_S` | 3600 | so many seconds the script waits for the server's answer; 0 = it ends as soon as the container runs |
| `CONTEXT` | 1048576 | tokens of one conversation |
| `SEATS` | 8 | answers written at the same time, 8 at the most; who comes beyond that waits, and `/v1/loads` counts him as waiting. Each may have `CONTEXT` tokens; where the RTX 5090 has no room for all of them together, the one that came last waits. A seat takes its place on the RTX 5090 when a second answer begins beside the first, and gives it back when that one ends. A prompt is read as a whole: the answers beside it go on behind it, and short prompts that have come meanwhile are read before the next long one. 1 = one seat for good |
| `DISK_GIB` | 30 | only with `POT_DIR=""`: conversations of this model kept on disk; one of 100 000 tokens takes about 150 MB |
| `POT_DIR`, `POT_GB` | `flliper-conversations` beside `DATA_DIR`, 280 | one folder for the conversations of all models you run, and how many GB they may take there together. What was not used for the longest time goes first, whichever model it is of. 35 GB of the disk stay free beside them: when less is free, also because of other files, the oldest go. Set `POT_GB` to what the disk has room for. `POT_DIR=""` = each model keeps its own in `DATA_DIR` |
| `RESERVE_MIB` | 0 | memory of the RTX 5090 the server leaves alone, for example for a game. A conversation that would need it waits while others are answered; if it does not fit alone either it is refused, and the message says how much is missing |
| `MEMORY` | all but 8 GB | the most the container may take of the host's memory |
| `CGROUP` | `flliper.slice` where the host keeps Docker's containers to some of its cores, else Docker's | a slice of its own with all cores. `none` = Docker's, and the script says how many cores that leaves |
| `GPUS` | the first that fit | with more cards of a kind: which ones, by PCI address (`0000:01:00.0`) or UUID, separated by commas |
| `EXL3_EXT_DIR` | `/opt/flliper/exl3-ext` | inside the image: the EXL3 kernels of the RTX cards |
| `PROJECTION_DIR` | – | a directory with `manifest.json`: the same model with some directions taken out, served as `DeepSeek-V4.1-Flash:abl` |
| `EXTRA_ENV`, `EXTRA_VOLUMES` | – | more `-e` and `-v` for docker, separated by blanks. Arguments behind the script's name go to the server |

## Not yet

- **A long prompt of a request that asks for log probabilities** is read in ordinary passes, at some 2,200 tokens a second. The answers are the same.
- **Conversations outlive a restart.** They are kept in host memory and from there on the disk. Whoever comes back to one that has left host memory gets it from there; what the disk has let go of is read once from its beginning.
- **A long prompt with a new image** is read in wide pieces on the RTX 5090: 171,000 tokens took 33 seconds to the first token.
- **In front of a tool call** the answer ends with three line breaks that do not belong there.

## Good to know

- **Host memory is full by design.** 90 GiB of experts lie there, 35 with those of UD-IQ1_S. Do not run anything large beside the server: what the system has to swap out makes answers stop for seconds.
- **All models share the room for conversations.** They lie in `flliper-conversations` beside `DATA_DIR`, one folder for each model, and take 280 GB together (`POT_DIR`, `POT_GB`). What was not used for the longest time goes first,
  whichever model it is of. If conversations of an earlier version lie in `DATA_DIR/l3`, the script says so and names the command that brings them there: once, while no server runs.
- **The server learns.** It counts which experts are asked for and keeps the count in `DATA_DIR/state`. By this count a start places the busy ones on the cards. The first start has none of yours yet and goes by the one that comes with the scripts (`scripts/serve/counts`, taken from the questions a release is tested with).
- **The drafter keeps part of its experts.** Of the 128 a block has, those stay on the card that hold 99 % of its picks, counted over the starts before; the room goes to the experts of the text model. The answers are the same.
  `EXTRA_ENV="FLLIPER_DS41_DRAFT_EXPERTS=0"` keeps all of them, a number so many a block.
- **Compiled kernels** lie in two Docker volumes, `flliper-kernels-…` and `flliper-triton-…`, named after the image. The first start of a model fills them. A newer image gets
  volumes of its own: `docker volume ls -q -f name=flliper-` lists them, `docker volume rm` takes an old one away.
- **Room for a game or another program.** Set `RESERVE_MIB` to as much of the RTX 5090 as that program needs. The server leaves this memory alone, and what the program takes of it costs the server nothing. Only the reserve is
  a promise. A program that takes more gets room as well, but the server notices it only once it has taken memory, and then sends experts away: one that asks at once for more than is free is refused by the driver, and many
  games ask once. What a program has taken comes back to the server when it ends. This server frees no memory on command (`POST /vram/yield` is refused): set the reserve before the start.
