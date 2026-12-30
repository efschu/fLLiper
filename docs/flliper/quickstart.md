# Quickstart (Docker)

[← README](../../README.md)

## Mistral 5 Nano 95B, step by step

You need an RTX 5090 (32 GB), two RTX 3080 (20 GB), 128 GB of memory, about 270 GB on a local NVMe disk, and
Linux with Docker and the NVIDIA container toolkit. [All of it, and every setting](../basic_usage/nemochonk_nano_95b.md)

1. Get the repository, for the start scripts, and build the image, for everything else. That takes about 40 minutes, once,
   and 60 GB of free space ([more](build_image.md)). `flliper:0.1` is the name the scripts look for.

   ```bash
   git clone https://github.com/efschu/fLLiper.git flliper
   cd flliper
   docker build -f docker/Dockerfile --build-arg REVISION=$(git rev-parse HEAD) -t flliper:0.1 .
   ```

2. Download the weights (63 GB). Their licence is Mistral's own: read `LICENSE.md` on
   [the model's page](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) first. On Debian and Ubuntu the
   first line wants `apt install python3-venv` before it.

   ```bash
   python3 -m venv ~/hf-cli && . ~/hf-cli/bin/activate
   pip install huggingface_hub
   hf download mistralai/NemoChonk-Nano-95B-A7B-Preview --local-dir /data/NemoChonk-Nano-95B-A7B
   ```

3. Write the experts once in the form in which the cards compute them (48 GB, 16 minutes on the RTX 5090), then
   start. `DATA_DIR` is an empty folder of your own on a local disk with XFS or ext4.

   ```bash
   export MODEL_DIR=/data/NemoChonk-Nano-95B-A7B DATA_DIR=/data/flliper-nano
   scripts/serve/nemochonk-nano-95b.sh prepare
   scripts/serve/nemochonk-nano-95b.sh
   ```

   Whatever is missing the script says all at once, and then starts nothing. The first start compiles the kernels for
   your cards, that takes some minutes more. Every other one takes three to six minutes and ends with
   `server answers at http://127.0.0.1:31030`, as the first does.

4. Ask:

   ```bash
   curl -s http://127.0.0.1:31030/v1/chat/completions -H 'content-type: application/json' \
     -d '{"model": "NemoChonk-Nano-95B-A7B", "messages": [{"role": "user", "content": "Hello"}]}'
   ```

   `docker stop flliper-nano-95b` ends the server, `docker rm flliper-nano-95b` clears the way for the next start.
   **It has no authentication**: do not open the port to a network you do not trust. Whoever reaches it can empty the
   cache and stop the server. Only the conversations stored on the disk cannot be removed over it, unless you set a key
   for that (`--admin-api-key`).

**Without NVIDIA's patched driver** the server starts as well, only slower:
[what is different then](rtx_driver.md#without-it).

**On a host with SELinux** (Fedora, RHEL) Docker may keep the container from reading the folders it is given. We have not
tried one. If that happens, print the command with `DRY=1` and start it yourself with `--security-opt label=disable`.

**The other mixture-of-experts models** go the same way, each with a script in `scripts/serve` and a page of its own:
[Qwen3.8-Flash-Next](../basic_usage/qwen3_8_flash_next.md), [Mistral 5 Flash 422B](../basic_usage/nemochonk_flash_422b.md),
[DeepSeek-V4.1-Flash](../basic_usage/deepseek_v4_1_flash.md). They need two Tesla V100 besides.

## Qwen3.8-27B and the container profiles (experimental)

**You cannot start the default profile yet.** `27b` wants an INT8 version of Qwen3.8-27B that is not public in this form:
lokeshe09's, in which we rounded more matrices to INT8 ([which](models.md#weights)). The two others have public weights.
Weights and draft, all under Apache-2.0, in the revisions they were tested in (`hf` is from step 2 above):

```bash
# 27b-nvfp4, 24 GB
hf download RadixArk/Qwen3.8-27B-NVFP4 --revision 319f741cce68d7914884900c138a1fbb70a42f30 --local-dir /your/models/Qwen3.8-27B-NVFP4-RadixArk
hf download maurienne-ai/Qwen3.8-27B-DFlash2-NVFP4-RTNcal --revision bd7a934213c47a9e7ef69eef36bb3325f47fd1f1 --local-dir /your/models/Qwen3.8-27B-DFlash2-NVFP4-RTNcal
# 27b-fp8, 33 GB
hf download Qwen/Qwen3.8-27B-FP8 --revision 017b9c7af6b5689d5dd426a76e0bc077eb5ca20a --local-dir /your/models/Qwen3.8-27B-FP8
hf download lued/Qwen3.8-27B-DFlash2-W8 --revision f454fa8e6a84387bf006f849584f72541cc29118 --local-dir /your/models/Qwen3.8-27B-DFlash2-W8-lued
```

The image holds profiles of this model alone. Qwen3.8-Flash-Next has a start command of its own,
[`scripts/serve/qwen3.8-flash-next.sh`](../../scripts/serve/qwen3.8-flash-next.sh) ([how](../basic_usage/qwen3_8_flash_next.md)).

```bash
IMAGE=flliper:0.1            # built as in the first step above
PROFILE=27b-nvfp4            # or 27b-fp8, or 27b with its weights
REV=$(git rev-parse --short HEAD)       # as when you built it: every image has its own volumes for the kernels

docker run -d --name flliper-$PROFILE \
  --gpus all --device /dev/dmabuf_holder \
  --security-opt apparmor=unconfined -v /sys/devices:/sys/devices \
  -v /path/to/nvidia-open-driver-source:/opt/nvidia-open-595:ro \
  --shm-size=48g --ulimit memlock=-1:-1 --init \
  --memory 104g --memory-swap 104g --oom-score-adj 500 \
  -p 127.0.0.1:30030:30030 \
  -v /your/models:/models:ro \
  -v /your/state/evidence:/var/lib/flliper/evidence \
  -v /your/state/arb:/var/lib/flliper/arb \
  -v /your/state/store:/var/lib/flliper/hicache \
  -v /your/state/cache:/root/.cache/flliper \
  -v flliper-27b-cu130-$REV-triton:/root/.triton \
  -v flliper-27b-cu130-$REV-flashinfer:/root/.cache/flashinfer \
  -v flliper-27b-cu130-$REV-torchext:/root/.cache/torch_extensions \
  -v flliper-27b-cu130-$REV-tvmffi:/root/.cache/tvm-ffi \
  -v flliper-27b-cu130-$REV-cutedsl:/root/.cache/cute-dsl \
  -e MODE=pdflip -e FLLIPER_PROFILE=$PROFILE \
  $IMAGE serve
```

**Without NVIDIA's patched driver** there is no `/dev/dmabuf_holder`, and Docker does not start a container with a
`--device` that is not there. Leave out `--device /dev/dmabuf_holder` and the volumes `/sys/devices` and
`/opt/nvidia-open-595`, and add `-e FLLIPER_TRANSPORT=nccl` ([more](#choosing-a-transport)).

**Cores.** If your host keeps Docker's containers to some of its cores (`cat /sys/fs/cgroup/system.slice/cpuset.cpus.effective`
shows fewer than `/sys/fs/cgroup/cpuset.cpus.effective`), add `--cgroup-parent flliper.slice`: the server then has all of
them.

**Disk.** 110 GB free where Docker keeps its containers, and room for the conversations, see below.

**Models.** The shipped profiles are measurements of one reference machine and look for their
checkpoints under `/models` (`FLLIPER_MODELS_DIR` changes the directory). The directory names are in the
`PROFILE_MODEL` and `PROFILE_DRAFT` lines of the profile file
(`docker/flliper/profiles_release/<profile>.env`). `27b` has them from `27b-base.env`:
`Qwen3.8-27B-INT8-gdncov-vocabembed` and `Qwen3.8-27B-DFlash2-W8-lued`. No weights are shipped; see
[models](models.md).

**Plain server.** Without `MODE=pdflip` the container runs `python -m flliper.launch_server`, configured
by environment variables.

The entrypoint uses `/var/lib/flliper/{evidence,arb,hicache}` and `/root/.cache/flliper` when they
are volumes (`FLLIPER_PDFLIP_EVIDENCE_DIR`, `FLLIPER_PDFLIP_GPU_ARB` and `FLLIPER_PDFLIP_STORE_ROOT`
override them). Without a volume, evidence, arb and the cache stay in the container layer and the
start log says so. The conversations (`hicache`) need one: the start is refused when they would lie in
the container layer or on ZFS. All profiles together keep up to 280 GB of them, and what nobody has
used for the longest time goes first. 35 GB more stay free: when less is free, also because of other
files on the disk, the oldest conversations go until it is again. On a disk with hardly more room than
that none of them stay. `-e FLLIPER_L3_POT_GB=50` makes it 50, and with `=0` each profile has a limit of
its own (150, `--store-max-gb`). The old names `/var/lib/htsglang/...` and `/root/.cache/sglang` are
still accepted.

**Room for the first start.** With `MODE=pdflip` a start wants the whole of its own store free on that
disk, and the 35 GB beside it: 185 GB the first time, later less by what already lies there.
`FLLIPER_L3_POT_GB` does not change that. With less the start is refused before anything is loaded (`W57`
in the log, with the figures), and nothing is deleted. On a smaller disk give the store less, behind
`serve`: `$IMAGE serve --store-max-gb 60` wants 95 GB the first time, and `-e FLLIPER_L3_POT_GB=60` beside
it keeps the store at that later on. Too small a value is refused as well, and the log names the smallest
that works.

### Choosing a profile

`FLLIPER_PROFILE` selects the format of the weights and the layout. The start log shows the choice as
`ENTRYPOINT names: profile from FLLIPER_PROFILE -> '<profile>'`. An unknown or empty profile is
refused (exit code 3), never replaced by the default. The old `HTSGLANG_*` names still work; if both
are set, the `FLLIPER_*` value wins and a `CONFLICT` line names both.

* `27b` (INT8) is the default and the reference for every figure of the 27B.
* `27b`, `27b-nvfp4` and `27b-fp8` start just like that.
* `27b-nvfp4` uses the NVFP4 draft. The W8 draft can be selected with `-e FLLIPER_DRAFT=<path>`.
* The dynamic chunk policy is the default in `27b` and `27b-nvfp4`.
  `-e FLLIPER_P_CHUNK_POLICY=fixed` switches back; the entrypoint reports the override.

### Choosing a transport

`FLLIPER_TRANSPORT=bar1` is the default and needs the full host chain in [hardware](hardware.md);
[direct copies between the cards](rtx_driver.md) says how to build and install it.
`FLLIPER_TRANSPORT=nccl` switches barlink off completely. It does not need `/dev/dmabuf_holder`,
`/sys/devices` or the driver headers, and it is slower
([known issue](KNOWN_ISSUES.md#nccl-transport-is-slower-than-barlink)). There is no `auto` mode:
`bar1` with an incomplete chain is refused and the missing piece is named.

### Keeping VRAM free for your own programs

`serve ... --user-reserve-mib 4000,0,0` leaves 4000 MiB of the RTX 5090 free while the server runs, with the
27B in both of its phases. The list has the RTX 5090 first and then the RTX 3080 in the order of their numbers, whatever number the
RTX 5090 has; one number alone holds for every card.
The server then keeps fewer tokens on the card. A value it cannot start with is refused before anything is
loaded, and the message names the largest one that works.

### Protecting the host

Always pass `--memory`, an equal `--memory-swap` (no swap) and `--oom-score-adj 500`. Under host
memory pressure the container then dies before the host's own services. The entrypoint prints a
warning when host `MemAvailable` is below the profile's threshold ([hardware](hardware.md)); the start
goes on.

### Readiness, a request, stop

```bash
curl -s http://127.0.0.1:30030/pdflip/state      # ready when "state": "serving"; /weg2/state answers as an alias
curl -s http://127.0.0.1:30030/v1/models             # its name: the folder of the weights
curl -s http://127.0.0.1:30030/v1/chat/completions -H 'content-type: application/json' \
  -d '{"model": "Qwen3.8-27B-NVFP4-RadixArk", "messages": [{"role": "user", "content": "Hello"}]}'
docker stop -t 180 flliper-$PROFILE
```

Send one warm-up request after `serving`: the first P→D flip of a boot is a one-off cold cost.
**The front has no authentication.** Publish it on loopback or on a trusted network only.

Other sub-commands after the image name, with `-e MODE=pdflip` as above:

* `dryrun`: the resolved launcher argv and budgets, without CUDA;
* `preflight`: all checks; exits with code 3 and a named reason on refusal;
* `selfcheck`, `version`;
* `bar1probe`: the barlink test for your host, in the same environment as `serve`.

A start takes four to six minutes, once the kernels for your cards are there. An image you built yourself has no
kernels of a model yet, and the first start compiles them all: with `27b` that was 26 minutes on our machine, more on
a slower processor. `27b-nvfp4` has some of its own besides: where only those were missing, the first start took 11
minutes. Meanwhile `docker ps` says `starting`, and `docker top flliper-$PROFILE | grep -E 'cicc|ptxas'` shows the
compiler at work. The kernels stay in the volumes, the next start does not wait for them.
[An image can bring them, too](build_image.md).

## Claude Code / Anthropic API

```bash
export ANTHROPIC_BASE_URL=http://127.0.0.1:31030      # a container profile: 30030
export ANTHROPIC_AUTH_TOKEN=unused      # the front does not check it
export ANTHROPIC_MODEL=NemoChonk-Nano-95B-A7B      # or the name that /v1/models gives
claude
```
