#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Serves NemoChonk-Nano-95B-A7B (Mistral's MXFP4 experts as they are, its 16-bit dense layers rounded to MXFP8) on one RTX 5090 and two RTX 3080 20 GB.
#
#   MODEL_DIR=... scripts/serve/nemochonk-nano-95b.sh prepare        once: writes the experts in the cards' own form beside the checkpoint
#   MODEL_DIR=... DATA_DIR=... scripts/serve/nemochonk-nano-95b.sh   start
#   DRY=1 ... scripts/serve/nemochonk-nano-95b.sh                    print the command only, one argument a line
#
# The script finds the cards, their PCIe links and the memory itself and says what is missing. Weights and settings: docs/basic_usage/nemochonk_nano_95b.md
set -euo pipefail
. "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/common.sh"
DOC=docs/basic_usage/nemochonk_nano_95b.md

need MODEL_DIR "the checkpoint, mistralai/NemoChonk-Nano-95B-A7B-Preview"
IMAGE=${IMAGE:-flliper:0.1}
NAME=${NAME:-flliper-nano-95b}
HOST=${HOST:-127.0.0.1}
PORT=${PORT:-31030}
CONTEXT=${CONTEXT:-1048576}                       # tokens of one conversation
TOKENS=${TOKENS:-2097152}                         # tokens the running requests share, in host memory
SEATS=${SEATS:-${REQUESTS:-8}}                    # answers written at the same time, at most. A seat takes its place on the cards only while somebody sits on it; 1 = one seat for good
DISK_GIB=${DISK_GIB:-150}                         # conversations kept on disk
RESERVE_MIB=${RESERVE_MIB:-0}                     # of the RTX 5090, left free for something else (a game)
PROJECTION_DIR=${PROJECTION_DIR:-}                # optional: a directory with manifest.json, served as <model>:abl
EXPERTS=${MODEL_DIR:-}/.formcache/marlin-grouped-fp4-e2m1_4b_g32_float8_e8m0fnu_none_ct-pack-quantized-v1.bin

read_cards
want "RTX 5090" 32000 1
look_at_docker
need_file "${MODEL_DIR:-}/params.json" "download the checkpoint"
[ "${1:-}" != prepare ] || prepare 48 "$EXPERTS" rtx marlin

want "RTX 3080" 20000 2
need_file "$EXPERTS" "scripts/serve/nemochonk-nano-95b.sh prepare"
need DATA_DIR "a folder on a fast local disk: what the server learns about the experts, the conversations"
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
vol "${MODEL_DIR:-}:/m:ro"
keep state /var/lib/htsglang/evidence
conversations
kernels
projection

# the cards
env_ CUDA_DEVICE_ORDER=PCI_BUS_ID
env_ CUDA_VISIBLE_DEVICES="$(card_order)"
env_ FLLIPER_FORMHP_PEER_CARDS="$(partner_cards)"
# the experts: where they lie, how they move
env_ FLLIPER_FORMHP=1
env_ FLLIPER_FORMHP_SHM_DIR=/dev/shm/flliper
counted_experts nemochonk-nano-95b
env_ FLLIPER_FORMHP_LEND_ROWS=1
env_ FLLIPER_FORMHP_CPU_STORE_DIR=off                                                             # all of them fit on the three cards
env_ FLLIPER_FORMHP_CPU_LIB_DIR=/root/.cache/flliper-formhp-graph-lib/cpu
env_ FLLIPER_FORMHP_GRAPH_LIB_DIR=/root/.cache/flliper-formhp-graph-lib
# reading a prompt, the first token
env_ FLLIPER_FORMHP_COLD_PLAN_FIRST=0
env_ FLLIPER_FORMHP_OUTPUT_FIRST=0
# the drafter, the conversations on disk
env_ FLLIPER_FORMHP_DRAFTER=mtp
env_ FLLIPER_FORMHP_L3D_GIB="$DISK_GIB"
# the process
env_ FLLIPER_PDFLIP_EVIDENCE_DIR=/var/lib/htsglang/evidence
env_ FLLIPER_BARLINK_LAUNCH_DUMP=0
env_ FLLIPER_GIL_SWITCH_INTERVAL_MS=0.2
env_ FLLIPER_PDFLIP_GC_FREEZE=1
env_ FLLIPER_PDFLIP_GC_WARN_SECS=0.05
env_ PORT="$PORT"                                                                                 # for the image's health check
extras

args+=(--entrypoint python "$IMAGE" -m flliper.launch_server
  --model-path /m --served-model-name NemoChonk-Nano-95B-A7B --host "$HOST" --port "$PORT"
  --tp-size 3 --rank-gpu-id 0,1,2 --rank-role host,worker,worker --rank-tp-ratio 1,0,0
  --rank-gpu-memory-mib 30000,19000,19000 --barlink --barlink-transport host
  --moe-runner-backend marlin --fp4-gemm-backend marlin --attention-backend sparse_mqa
  --skip-server-warmup --sleep-on-idle --enable-cache-report
  --cuda-graph-bs-decode); for ((b = 1; b <= SEATS; b++)); do args+=("$b"); done
args+=(--cuda-graph-backend-decode=full --cuda-graph-backend-prefill=disabled
  --speculative-algorithm NEXTN --speculative-num-steps 3 --speculative-eagle-topk 1 --speculative-num-draft-tokens 4
  --speculative-draft-model-path /m --speculative-draft-placement solo
  --tool-call-parser mistral --reasoning-parser mistral
  --max-total-tokens "$TOKENS" --context-length "$CONTEXT" --max-running-requests "$SEATS" --chunked-prefill-size 8192 --page-size 1
  --preferred-sampling-params '{"min_p": 0.005}')
[ "$RESERVE_MIB" = 0 ] || args+=(--rank-user-reserve-mib "$RESERVE_MIB,0,0")
args+=("$@")
launch
