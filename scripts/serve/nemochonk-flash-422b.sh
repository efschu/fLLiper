#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Serves NemoChonk-Flash-422B-A24B (EXL3, 3.0 bits) on one RTX 5090, two RTX 3080 20 GB, two V100 16 GB and the processor.
#
#   MODEL_DIR=... scripts/serve/nemochonk-flash-422b.sh prepare                 once: an index of the experts beside the checkpoint (2 MB, no card needed)
#   MODEL_DIR=... DATA_DIR=... scripts/serve/nemochonk-flash-422b.sh            start
#   DRY=1 ... scripts/serve/nemochonk-flash-422b.sh                             print the command only, one argument a line
#
# The script finds the cards, their PCIe links and the memory itself and says what is missing. Weights and settings: docs/basic_usage/nemochonk_flash_422b.md
set -euo pipefail
. "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/common.sh"
DOC=docs/basic_usage/nemochonk_flash_422b.md

need MODEL_DIR "the checkpoint, EXL3 at 3.0 bits"
IMAGE=${IMAGE:-flliper:0.1}
NAME=${NAME:-flliper-422b}
HOST=${HOST:-127.0.0.1}
PORT=${PORT:-31030}
CONTEXT=${CONTEXT:-1048576}                       # tokens; the running requests share them
SEATS=${SEATS:-${REQUESTS:-4}}                    # answers written at the same time, at most. A seat takes its place on the cards only while somebody sits on it; 1 = one seat for good
DISK_GIB=${DISK_GIB:-30}                          # conversations kept on disk
RESERVE_MIB=${RESERVE_MIB:-0}                     # of the RTX 5090, left free for something else (a game)
CGROUP=${CGROUP-flliper.slice}                    # a slice of its own, so that the host does not swap the experts out for others; none = Docker's
CPUS=${CPUS:-$(cat "$ROOT/sys/fs/cgroup/cpuset.cpus.effective" 2>/dev/null || true)}      # the processor computes experts: all cores there are
V100_A=${V100_A:-}; V100_B=${V100_B:-}            # optional: the PCI addresses of the two V100s, if the script's order is not to hold (the faster link first, then the lower address)
V100_DRIVER=${V100_DRIVER:-/usr/local/lib/nvidia-v}      # the second driver, as tools/v100_driver/install.sh puts it there
EXL3_EXT_DIR=${EXL3_EXT_DIR:-/opt/flliper/exl3-ext}      # in the image: the EXL3 kernels of the RTX cards
PROJECTION_DIR=${PROJECTION_DIR:-}                # optional: a directory with manifest.json, served as <model>:abl
INDEX=${MODEL_DIR:-}/.formcache/payload-exl3-v1.bin
# 71 GiB of experts lie in host memory: the container may have all of it but 4 GB, and all but 14 GB are kept from being swapped out while others want some
have=$(awk '/^MemTotal:/ { printf "%d", $2 / 1048576 + 0.5 }' "$ROOT/proc/meminfo")
MEMORY=${MEMORY:-$((have > 24 ? have - 4 : 20))g}
PROTECT=${PROTECT:-$((have > 24 ? have - 14 : 10))g}
# A round has to stay below 51 rows. Ten experts a token make 256 / 10 rows a launch, and from the third launch on another kernel computes them (exl3_cuda.py, grouped_min_rows). That one shares its
# locks with the kernels of the mixer, which run beside it: two of them at a time can wait for each other for good
ROWS=4                                            # of a round, for one answer: its token and the drafts
MOST=$((2 * (256 / 10) / ROWS))
((SEATS <= MOST)) || bad "SEATS=$SEATS is too many: this model writes at most $MOST answers at the same time, with more of them a round can come to a standstill"

look_at_docker
need_file "${MODEL_DIR:-}/config.json" "download the checkpoint"
[ "${1:-}" != prepare ] || prepare 1 "$INDEX" index exl3

read_cards
want "RTX 5090" 32000 1
want "RTX 3080" 20000 2
want_v100 2
if [ -n "$V100_A$V100_B" ]; then
  for a in "$V100_A" "$V100_B"; do [[ -n $a && " ${V100[*]} " == *" $a "* ]] || bad "V100_A=$V100_A V100_B=$V100_B: these have to be the two V100s there are (${V100[*]})"; done
  V100=("$V100_A" "$V100_B")
fi
need_file "$INDEX" "scripts/serve/nemochonk-flash-422b.sh prepare"
need DATA_DIR "a folder on a fast local disk: what the server learns about the experts, the conversations"
VISION_FILE=${VISION_FILE-${DATA_DIR:+$DATA_DIR/vision.safetensors}}               # "" = no images
MTP_FILE=${MTP_FILE-${DATA_DIR:+$DATA_DIR/mtp-experts-175.safetensors}}            # "" = the checkpoint's own MTP experts, 3.3 GiB more
[ -z "$VISION_FILE" ] || need_file "$VISION_FILE" 'tools/nemochonk_flash/fetch_parts.py vision; or VISION_FILE="": no images'
[ -z "$MTP_FILE" ] || need_file "$MTP_FILE" 'tools/nemochonk_flash/fetch_parts.py mtp; or MTP_FILE="": the ones of the checkpoint'
look_at_memory 128
look_at_cores
look_at_folder $((DISK_GIB + 1)) conversations
look_at_port

args=(docker run -d --name "$NAME" --restart=no --stop-timeout 100 --gpus "$(card_list)" --network host --ipc host         # 100 s to end in order: Docker's own 10 would cut the cards' teardown
  --memory "$MEMORY" --shm-size 16g
  --cap-add SYS_ADMIN --cap-add SYS_NICE --cap-add SYS_PTRACE --security-opt apparmor=unconfined
  --ulimit core=0 --ulimit memlock=-1 --ulimit rtprio=99)
[ -z "$CPUS" ] || args+=(--cpuset-cpus "$CPUS")
[ -z "$CGROUP" ] || args+=(--cgroup-parent "$CGROUP" --memory-reservation "$PROTECT")
look_at_copies
add_v100
vol "${MODEL_DIR:-}:/m:ro"
keep state /var/lib/htsglang/evidence
keep cpu-store /var/lib/htsglang/formhp-cpu-store
conversations
FOLDERS+=(/dev/shm/flliper-formhp-422b)
kernels
[ -z "$VISION_FILE" ] || { vol "$VISION_FILE:/files/vision.safetensors:ro"; env_ FLLIPER_ML5_VISION_FILE=/files/vision.safetensors; }
[ -z "$MTP_FILE" ] || { vol "$MTP_FILE:/files/mtp-experts.safetensors:ro"; env_ FLLIPER_ML5_MTP_EXL3=/files/mtp-experts.safetensors; }
projection

# the cards
env_ CUDA_DEVICE_ORDER=PCI_BUS_ID
env_ CUDA_VISIBLE_DEVICES="$(card_order)"
env_ FLLIPER_FOREIGN_RANKS="$(v100_ranks)"
env_ FLLIPER_FORMHP_PEER_CARDS="$(partner_cards)"
env_ FLLIPER_EXL3_EXT_DIR="$EXL3_EXT_DIR"
env_ FLLIPER_FORMHP_EXTERNAL_PEERS=2
env_ FLLIPER_FORMHP_V100_PEER_WINDOW=bar1
env_ FLLIPER_FORMHP_V100_RUN_ROWS=64
env_ FLLIPER_FORMHP_V100_SPARE_SLOTS=0
# the experts: where they lie, how they move
env_ FLLIPER_FORMHP=1
env_ FLLIPER_FORMHP_SHM_DIR=/dev/shm/flliper-formhp-422b
counted_experts nemochonk-flash-422b
env_ FLLIPER_FORMHP_HEAT_RING=1
env_ FLLIPER_FORMHP_SWAP_SLOTS=16
env_ FLLIPER_FORMHP_PROMO_RULE=looks
env_ FLLIPER_FORMHP_BUFSWAP_PREFILL_XCHG=1
env_ FLLIPER_FORMHP_LEND_HEIGHT_STAND_S=0
env_ FLLIPER_FORMHP_PARTNER_LEND=1                  # these three belong together: the partners' staging lies in expert rows
env_ FLLIPER_FORMHP_PARTNER_LEND_RING=peer:48,v100:24
env_ FLLIPER_FORMHP_PEER_SIDE_MIB=peer:-555,v100:-241
env_ FLLIPER_FORMHP_RAM_SHARE=1
env_ FLLIPER_FORMHP_RAM_SHARE_MAX=4
env_ FLLIPER_FORMHP_ZC=0
env_ FLLIPER_FORMHP_ZC_ZMAX=8
env_ FLLIPER_FORMHP_CPU_STORE_DIR=off
env_ FLLIPER_FORMHP_CPU_HUGEPAGES=0
env_ FLLIPER_FORMHP_CPU_LIB_DIR=/root/.cache/flliper-formhp-graph-lib/cpu
env_ FLLIPER_FORMHP_GRAPH_LIB_DIR=/root/.cache/flliper-formhp-graph-lib
# reading a prompt
env_ FLLIPER_FORMHP_PROMPT_ROWS=12288                 # the widest piece of a long prompt; where the card has less room the server takes narrower ones
env_ FLLIPER_FORMHP_PROMPT_ROWS_COMPANY=1
env_ FLLIPER_FORMHP_PASS_POST_MIB=3700
env_ FLLIPER_FORMHP_CHUNK_PLAN_LINE_MIB=1024
env_ FLLIPER_FORMHP_CHUNK_CACHE_TRIM_HEADROOM_MIB=128
env_ FLLIPER_FORMHP_COLD_PLAN_FIRST=1
env_ FLLIPER_FORMHP_COLD_STREAM_RING=96
env_ FLLIPER_FORMHP_COLD_STREAM_RING_DEEP=96
env_ FLLIPER_FORMHP_COLD_VIEWS=1
env_ FLLIPER_FORMHP_STAGED_KEEP=1
env_ FLLIPER_FORMHP_PFCARD_SMALL_ROWS=8192
env_ FLLIPER_FORMHP_PF_OVERLAP_MIN_RANGE_ROWS=768
env_ FLLIPER_FORMHP_PF_RELIEF=off
env_ FLLIPER_FORMHP_SHORT_READ=0
env_ FLLIPER_ML5_PASS_LOWPEAK=1
env_ FLLIPER_ML5_W8A16_PREFILL_KERNEL=halves
# keys, values and states: in host memory, on disk
env_ FLLIPER_ML5_STATE=pool
env_ FLLIPER_FORMHP_KV_STREAM=1
env_ FLLIPER_FORMHP_KVINDEX_HOST_ROWS=262144
env_ FLLIPER_FORMHP_L3D_DIR=/var/lib/htsglang/l3/nc422b
env_ FLLIPER_FORMHP_L3D_GIB="$DISK_GIB"
# the drafter, the round
env_ FLLIPER_FORMHP_DRAFTER=mtp
env_ FLLIPER_ML5_WINDOW_RANK=ab                       # who goes first on the card in a round: both orders are recorded, the mixer before the experts is the one that runs. So it was in the runs this model passed
env_ FLLIPER_FORMHP_MTP_PROBE=0
env_ FLLIPER_ML5_MTP_KEEP=256
# the process
env_ FLLIPER_PDFLIP_EVIDENCE_DIR=/var/lib/htsglang/evidence
env_ FLLIPER_FORMHP_OUTPUT_FIRST=0
env_ FLLIPER_FORMHP_SERVING_DEADLINE_S=60
env_ FLLIPER_GIL_SWITCH_INTERVAL_MS=0.2
env_ FLLIPER_PDFLIP_GC_FREEZE=1
env_ FLLIPER_PDFLIP_GC_WARN_SECS=0.05
env_ PORT="$PORT"                                                                                 # for the image's health check
extras

args+=(--entrypoint python "$IMAGE" -m flliper.launch_server
  --model-path /m --served-model-name NemoChonk-Flash-422B-A24B --host "$HOST" --port "$PORT"
  --tp-size 5 --rank-gpu-id 0,1,2,1003,1004 --rank-role host,worker,worker,worker,worker --rank-tp-ratio 1,0,0,0,0
  --rank-gpu-memory-mib 30000,19000,19000,16144,16144 --barlink --barlink-transport host
  --moe-runner-backend marlin --fp4-gemm-backend marlin --attention-backend sparse_mqa
  --skip-server-warmup --sleep-on-idle --enable-cache-report
  --cuda-graph-bs-decode); for ((b = 1; b <= SEATS; b++)); do args+=("$b"); done
args+=(--cuda-graph-backend-decode=full --cuda-graph-backend-prefill=disabled
  --speculative-algorithm NEXTN --speculative-num-steps $((ROWS - 1)) --speculative-eagle-topk 1 --speculative-num-draft-tokens $ROWS
  --speculative-draft-model-path /m --speculative-draft-placement solo
  --tool-call-parser mistral --reasoning-parser mistral
  --max-total-tokens "$CONTEXT" --context-length "$CONTEXT" --max-running-requests "$SEATS" --chunked-prefill-size 4096 --page-size 1
  --preferred-sampling-params '{"min_p":0.005}' --client-liveness-timeouts llm_stream=3600)
[ "$RESERVE_MIB" = 0 ] || args+=(--rank-user-reserve-mib "$RESERVE_MIB,0,0,0,0")
args+=("$@")

SLICE_LOW=${PROTECT^^}
launch
