#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Serves DeepSeek-V4.1-Flash-1214 (EXL3, 2.5 bits) on one RTX 5090, two RTX 3080 20 GB, two Tesla V100 16 GB, the processor and an NVMe disk.
#
#   MODEL_DIR=... scripts/serve/deepseek-v4.1-flash.sh prepare                              once: an index of the experts beside the checkpoint (2 MB, no card needed)
#   MODEL_DIR=... ENGRAM_DIR=... DATA_DIR=... scripts/serve/deepseek-v4.1-flash.sh          start
#   DRY=1 ... scripts/serve/deepseek-v4.1-flash.sh                                          print the command only, one argument a line
#
# The script finds the cards, their PCIe links and the memory itself and says what is missing. Weights and settings: docs/basic_usage/deepseek_v4_1_flash.md
set -euo pipefail
. "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/common.sh"
DOC=docs/basic_usage/deepseek_v4_1_flash.md

need MODEL_DIR "the checkpoint, Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-2xRTX-PRO-6000"
IMAGE=${IMAGE:-flliper:0.1}
NAME=${NAME:-flliper-deepseek}
HOST=${HOST:-127.0.0.1}
PORT=${PORT:-31030}
CONTEXT=${CONTEXT:-1048576}                       # tokens of one conversation
SEATS=${SEATS:-8}                                 # answers written at the same time, at most 8. A further seat takes its place on the card only while somebody sits on it; 1 = one seat for good
DISK_GIB=${DISK_GIB:-30}                          # conversations kept on disk
RESERVE_MIB=${RESERVE_MIB:-0}                     # of the RTX 5090, left free for something else (a game)
V100_DRIVER=${V100_DRIVER:-/usr/local/lib/nvidia-v}      # the second driver, as tools/v100_driver/install.sh puts it there
EXL3_EXT_DIR=${EXL3_EXT_DIR:-/opt/flliper/exl3-ext}      # in the image: the EXL3 kernels of the RTX cards
PROJECTION_DIR=${PROJECTION_DIR:-}                # optional: a directory with manifest.json, served as <model>:abl
GGUF_DIR=${GGUF_DIR:-}                            # optional: a folder with the parts 1 to 4 of UD-IQ1_S out of unsloth/DeepSeek-V4.1-Flash-1214-GGUF. The routed experts are read from there, 1.6 to 2.1 bits instead of 2.5; everything else stays MODEL_DIR's
INDEX=${MODEL_DIR:-}/.formcache/payload-exl3-v1.bin

[ -z "${REQUESTS:-}" ] || bad "REQUESTS is called SEATS here: answers written at the same time, 1 to 8"
((SEATS >= 1 && SEATS <= 8)) || bad "SEATS=$SEATS: this model writes 1 to 8 answers at the same time, who comes beyond that waits"

look_at_docker
need_file "${MODEL_DIR:-}/config.json" "download the checkpoint"
[ "${1:-}" != prepare ] || prepare 1 "$INDEX" index exl3

read_cards
want "RTX 5090" 32000 1
want "RTX 3080" 20000 2
want_v100 2
need_file "$INDEX" "scripts/serve/deepseek-v4.1-flash.sh prepare"
need ENGRAM_DIR "the Engram tables, shards 47 and 48 of deepseek-ai/DeepSeek-V4.1-Flash-1214 and their index"
if [ -n "${ENGRAM_DIR:-}" ]; then
  for f in model.safetensors.index.json model-00047-of-00048.safetensors model-00048-of-00048.safetensors; do need_file "$ENGRAM_DIR/$f" "download it from deepseek-ai/DeepSeek-V4.1-Flash-1214"; done
  look_at_disk "$ENGRAM_DIR" "the tables stay there, and every token reads 48 rows from all over their 203 GB"
fi
need DATA_DIR "a folder of your own on a fast local disk: what the server learns about the experts, the conversations"
look_at_memory 128
look_at_cores
look_at_folder $((DISK_GIB + 1)) conversations
look_at_port

args=(docker run -d --name "$NAME" --restart=no --stop-timeout 100 --gpus "$(card_list)" --network host         # 100 s to end in order: Docker's own 10 would cut the cards' teardown
  --memory "$MEMORY" --shm-size 16g --mount type=tmpfs,dst=/dev/shm/flliper
  --cap-add SYS_ADMIN --cap-add SYS_NICE --cap-add SYS_PTRACE --security-opt apparmor=unconfined
  --ulimit core=0 --ulimit memlock=-1 --ulimit rtprio=99)
[ -z "$CGROUP" ] || args+=(--cgroup-parent "$CGROUP")
look_at_copies
add_v100
vol "${MODEL_DIR:-}:/m:ro"
vol "${ENGRAM_DIR:-}:/e:ro"
projection
# the experts of host memory lie in one shared file that the server makes itself. Pages of 2 MiB brought it nothing, and to make them the kernel twice swapped 5 to 6.6 GiB of the server out
if grep -Eqs '\[(always|within_size|advise|force)\]' "$ROOT/sys/kernel/mm/transparent_hugepage/shmem_enabled"; then
  note "this kernel makes large pages for shared memory (transparent_hugepage/shmem_enabled): while the experts are loaded it may swap the server or other programs out for them. [never], the usual setting, avoids that"
fi
# the token embedding: the first start writes it beside the Engram tables (1.3 GB), every token reads its row there and it no longer lies in memory. With the experts of GGUF_DIR there is room for it: the card fetches a row by itself then,
# where the drafter waited 0.2 ms a round for the host to lay it ready
if [ -z "${ENGRAM_DIR:-}" ] || [ -n "$GGUF_DIR" ]; then :               # (said above)
elif [ -w "$ENGRAM_DIR" ]; then
  FOLDERS+=("$ENGRAM_DIR/.formcache"); vol "$ENGRAM_DIR/.formcache:/embed"; env_ FLLIPER_DS41_EMBED_DIR=/embed
else note "ENGRAM_DIR=$ENGRAM_DIR cannot be written: the token embedding stays in memory, 1.3 GB of it"; fi
keep state /var/lib/htsglang/evidence
conversations
kernels

# the cards
env_ CUDA_DEVICE_ORDER=PCI_BUS_ID
env_ CUDA_VISIBLE_DEVICES="$(card_order)"
env_ FLLIPER_FOREIGN_RANKS="$(v100_ranks)"
env_ FLLIPER_FORMHP_PEER_CARDS="$(partner_cards)"
env_ FLLIPER_EXL3_EXT_DIR="$EXL3_EXT_DIR"
env_ FLLIPER_FORMHP_V100_RUN_ROWS=64
env_ FLLIPER_FORMHP_V100_SPARE_SLOTS=0
env_ FLLIPER_FORMHP_V100_STATION_PLACES=8            # how many experts of the other cards a V100 has room for in passing: with 4 the RTX 5090 stood up to 6 s in a prompt of 357 000 tokens
# the experts: a good half of them lies in host memory, where the processor computes them; the busy ones move onto the cards
env_ FLLIPER_FORMHP=1
env_ FLLIPER_FORMHP_SHM_DIR=/dev/shm/flliper
counted_experts deepseek-v4.1-flash
env_ FLLIPER_FORMHP_HEAT_RING=1
env_ FLLIPER_FORMHP_PROMO_RULE=share
env_ FLLIPER_FORMHP_BUFSWAP_PREFILL_XCHG=1
env_ FLLIPER_FORMHP_LEND_ROWS=1
env_ FLLIPER_FORMHP_LEND_HEIGHT_STAND_S=0
env_ FLLIPER_FORMHP_PARTNER_LEND=1                  # these three belong together: the partners' staging lies in expert rows
env_ FLLIPER_FORMHP_PARTNER_LEND_RING=peer:36,v100:16
env_ FLLIPER_FORMHP_PEER_SIDE_MIB=peer:0,v100:-640
env_ FLLIPER_FORMHP_ZC=0
env_ FLLIPER_FORMHP_ZC_ZMAX=8
env_ FLLIPER_FORMHP_CPU_STORE_DIR=off               # the checkpoint's own rows are what the processor computes: no second copy
env_ FLLIPER_FORMHP_CPU_HUGEPAGES=0
env_ FLLIPER_FORMHP_CPU_LIB_DIR=/root/.cache/flliper-formhp-graph-lib/cpu
env_ FLLIPER_FORMHP_GRAPH_LIB_DIR=/root/.cache/flliper-formhp-graph-lib
# host memory: 88 GiB of experts leave little room for anything else
env_ FLLIPER_FORMHP_COLD_PIN_V100=0
env_ FLLIPER_FORMHP_COLD_PAGED_GIB=6                # the least used experts, not registered with the driver: the RTX 5090's refused all 88 GiB in one piece, and then every copy to it is slow
if [ -n "$GGUF_DIR" ]; then
  for n in 1 2 3 4; do need_file "$GGUF_DIR/DeepSeek-V4.1-Flash-1214-UD-IQ1_S-0000$n-of-00005.gguf" "download UD-IQ1_S from unsloth/DeepSeek-V4.1-Flash-1214-GGUF; its fifth part, the Engram tables, is not needed"; done
  vol "$GGUF_DIR:/g:ro"; args+=(-e FLLIPER_DS41_EXPERTS_GGUF=/g)
  args+=(-e FLLIPER_FORMHP_COLD_PIN_V100=1)         # the V100s fetch them from host memory by themselves: 40 GiB beside the 35 of other cards' memory, and their driver registers 87
  args+=(-e FLLIPER_FORMHP_COLD_PAGED_GIB=0)        # two thirds of them lie on the cards and 41 GiB in host memory: the driver takes all of it (of a name's values docker takes the last)
  args+=(-e FLLIPER_FORMHP_PEER_SIDE_MIB=peer:-260,v100:-1325)      # what the partner cards hold beside these experts is less than beside EXL3's: 1 763 MiB at the most on an RTX 3080 and 1 131 on a V100, beside prompts of 230 000 tokens and four answers at once; the experts get the rest
  args+=(-e FLLIPER_FORMHP_PD_PLACES=2)             # a long prompt through all cards: a partner card has room for two pieces, taken from its experts while the prompt is read. 226 000 tokens in 25.4 s to the first token; when this was set it was 31.4, and 35.9 with room for one
fi
env_ FLLIPER_FORMHP_FORMSTORE_HOST_MARLIN_MIB=680
env_ FLLIPER_FORMHP_SWAP_SLOTS=2
env_ FLLIPER_FORMHP_PF_XCHG_DEPTH=2
env_ FLLIPER_BARLINK_HOST_SLOT_MIB=4
# reading a prompt
env_ FLLIPER_FORMHP_PROMPT_ROWS=16384                 # the widest piece of a long prompt; where the card has less room the server takes narrower ones
env_ FLLIPER_FORMHP_PASS_POST_MIB=4200
env_ FLLIPER_FORMHP_CHUNK_CACHE_TRIM_HEADROOM_MIB=128
env_ FLLIPER_FORMHP_COLD_STREAM_ALL_FRAC=0.7           # from which width on a window's experts are all brought ahead: where the server begins, it learns the width itself
env_ FLLIPER_FORMHP_COPY_GATE=event                   # the experts of a wide piece come in small copies with the partners' answers in between, on the RTX 5090 without a probe first
env_ FLLIPER_FORMHP_COLD_STREAM_RING=96
env_ FLLIPER_FORMHP_COLD_STREAM_RING_DEEP=96
env_ FLLIPER_FORMHP_PEER_PFGRAPH=0
env_ FLLIPER_FORMHP_PFCARD_SMALL_ROWS=8192
env_ FLLIPER_FORMHP_PF_OVERLAP_MIN_RANGE_ROWS=768
env_ FLLIPER_FORMHP_PF_RELIEF=off
env_ FLLIPER_FORMHP_SHORT_READ=0
# conversations go to host memory, then to disk; they outlive a restart
env_ FLLIPER_FORMHP_L3D_DIR=/var/lib/htsglang/l3/deepseek-v4.1
env_ FLLIPER_FORMHP_L3D_GIB="$DISK_GIB"
# the Engram tables, the drafter; images: their encoder is on the first card for one request at a time ("off": images are refused)
env_ FLLIPER_DS41_ENGRAM_DIR=/e
env_ FLLIPER_FORMHP_DRAFTER=mtp
env_ FLLIPER_FORMHP_VISION=lease
# the start: the 13 GB that are no routed experts by eight readers, in pieces of up to 16 MiB and at most 1 GiB ahead. Page by page through a memory map one thread took 36 s for them
env_ FLLIPER_WEIGHT_LOADER_PREAD=1
env_ FLLIPER_WEIGHT_LOADER_PREAD_STREAM=1
env_ FLLIPER_WEIGHT_LOADER_COALESCE_MIB=16
# the process
env_ FLLIPER_PDFLIP_EVIDENCE_DIR=/var/lib/htsglang/evidence
env_ FLLIPER_BARLINK_LAUNCH_DUMP=0
env_ FLLIPER_FORMHP_OUTPUT_FIRST=0
env_ FLLIPER_FORMHP_SERVING_DEADLINE_S=60
env_ FLLIPER_GIL_SWITCH_INTERVAL_MS=0.2
env_ FLLIPER_PDFLIP_GC_FREEZE=1
env_ FLLIPER_PDFLIP_GC_WARN_SECS=0.05
env_ PORT="$PORT"                                                                                 # for the image's health check
extras

args+=(--entrypoint python "$IMAGE" -m flliper.launch_server
  --model-path /m --served-model-name DeepSeek-V4.1-Flash --host "$HOST" --port "$PORT"
  --tp-size 5 --rank-gpu-id 0,1,2,1003,1004 --rank-role host,worker,worker,worker,worker --rank-tp-ratio 1,0,0,0,0
  --rank-gpu-memory-mib 30000,19000,19000,16144,16144 --barlink --barlink-transport host
  --moe-runner-backend marlin --attention-backend triton
  --skip-server-warmup --enable-cache-report
  --cuda-graph-backend-decode=full --cuda-graph-bs-decode 1 --cuda-graph-backend-prefill=disabled
  --reasoning-parser deepseek-v41 --tool-call-parser deepseekv41
  --max-total-tokens "$((SEATS * CONTEXT))" --context-length "$CONTEXT" --max-running-requests "$SEATS" --chunked-prefill-size 8192
  --client-liveness-timeouts llm_stream=3600)
[ "$RESERVE_MIB" = 0 ] || args+=(--rank-user-reserve-mib "$RESERVE_MIB,0,0,0,0")
args+=("$@")
launch
