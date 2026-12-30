#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Serves Qwen3.8-Flash-Next (NVIDIA's NVFP4 weights, DFlash2 drafter) on one RTX 5090, two RTX 3080 20 GB and two Tesla V100 16 GB.
#
#   MODEL_DIR=... scripts/serve/qwen3.8-flash-next.sh prepare                              once: writes the experts in the cards' own forms beside the checkpoint
#   MODEL_DIR=... DRAFT_DIR=... DATA_DIR=... scripts/serve/qwen3.8-flash-next.sh           start
#   DRY=1 ... scripts/serve/qwen3.8-flash-next.sh                                         print the command only, one argument a line
#
# The script finds the cards, their PCIe links and the memory itself and says what is missing. Weights and settings: docs/basic_usage/qwen3_8_flash_next.md
set -euo pipefail
. "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/common.sh"
DOC=docs/basic_usage/qwen3_8_flash_next.md

need MODEL_DIR "the checkpoint, nvidia/Qwen3.8-Flash-Next-NVFP4"
IMAGE=${IMAGE:-flliper:0.1}
NAME=${NAME:-flliper-qwen}
HOST=${HOST:-127.0.0.1}
PORT=${PORT:-31030}
CONTEXT=${CONTEXT:-1048576}                       # tokens of one conversation; beyond 262 144 the positions are stretched (YaRN), in steps, only for a conversation that needs it
TOKENS=${TOKENS:-2097152}                         # tokens the running requests share, in host memory
SEATS=${SEATS:-${REQUESTS:-8}}                    # conversations that calculate at the same time, at the most: the memory of a further one comes with it and goes when it ends. 1 = always one
DISK_GIB=${DISK_GIB:-90}                          # conversations kept on disk
RESERVE_MIB=${RESERVE_MIB:-0}                     # of the RTX 5090, left free for something else (a game)
V100_DRIVER=${V100_DRIVER:-/usr/local/lib/nvidia-v}      # the second driver, as tools/v100_driver/install.sh puts it there
MAX_PIXELS=${MAX_PIXELS:-4194304}                 # a larger picture in a question is scaled down to this
PICTURES_DIR=${PICTURES_DIR:-}                    # optional, experimental: the folder with the two parts of Qwen-Image 2.1, for pictures the server makes
PROJECTION_DIR=${PROJECTION_DIR:-}                # optional: a directory with manifest.json, served as <model>:abl
SAVER=${SAVER:-/opt/flliper/tms/torch_memory_saver_hook_mode_preload_cu13_ring_current.so}               # in the image: torch_memory_saver with this project's patch
FORMS=${MODEL_DIR:-}/.formcache

read_cards
want "RTX 5090" 32000 1
look_at_docker
need_file "${MODEL_DIR:-}/config.json" "download the checkpoint"
[ "${1:-}" != prepare ] || prepare 69 "$FORMS/marlin-nvfp4-v1.bin" rtx marlin 69 "$FORMS/1cat-nvfp4-i0-v1.bin" v100 1cat

want "RTX 3080" 20000 2
want_v100 2
for f in marlin-nvfp4-v1.bin 1cat-nvfp4-i0-v1.bin; do need_file "$FORMS/$f" "scripts/serve/qwen3.8-flash-next.sh prepare"; done
need DRAFT_DIR "the drafter, incoai/Qwen3.8-Flash-Next-DFlash2"
[ -z "${DRAFT_DIR:-}" ] || need_file "$DRAFT_DIR/model.safetensors" "download the drafter"
need DATA_DIR "a folder on a fast local disk: what the server learns about the experts, the conversations"
look_at_memory 128
look_at_cores
look_at_folder $((DISK_GIB + 35)) conversations           # the store leaves 32 GiB of the disk free
look_at_port

args=(docker run -d --name "$NAME" --restart=no --stop-timeout 100 --gpus "$(card_list)" -p "$HOST:$PORT:$PORT"
  --memory "$MEMORY" --oom-score-adj 500 --shm-size 16g --mount type=tmpfs,dst=/dev/shm/flliper
  --cap-add SYS_ADMIN --cap-add SYS_NICE --cap-add SYS_PTRACE --security-opt apparmor=unconfined
  --ulimit core=0 --ulimit memlock=-1 --ulimit rtprio=99)
[ -z "$CGROUP" ] || args+=(--cgroup-parent "$CGROUP")
look_at_copies
add_v100
vol "${MODEL_DIR:-}:/m:ro"
vol "${DRAFT_DIR:-}:/d:ro"
keep state /var/lib/htsglang/evidence
conversations
kernels
projection

# the cards
env_ CUDA_DEVICE_ORDER=PCI_BUS_ID
env_ CUDA_VISIBLE_DEVICES="$(card_order)"
env_ FLLIPER_FOREIGN_RANKS="$(v100_ranks)"
env_ FLLIPER_FORMHP_PEER_CARDS="$(partner_cards)"
env_ FLLIPER_FORMHP_PF_COMPACT=2,3                  # both V100 get only the rows of a prompt that hit an expert of theirs
env_ FLLIPER_FORMHP_PEERWAIT_MEMOP=0
env_ FLLIPER_FORMHP_CLASS_COST_US="marlin/bf16=69.44,0.1139,lookups;sm70_nvfp4_fp16/fp16=95.23,0.2021,lookups,13.2;sm70_nvfp4_fp16/fp16/slowlink=190,0.5626,lookups,1.65"
env_ FLLIPER_FORMHP_CLASS_COST_PREFILL_SHARE=0.6
# a V100 on a much slower link may hand half of its experts on to the other one. Between equals the default holds, a quarter: more would fill one of them to the last place, and a full card
# takes no part in the exchange of experts
if ((${#V100[@]} == 2)) && awk -v a="$(link "${V100[0]}" 1)" -v b="$(link "${V100[1]}" 1)" 'BEGIN { exit !(b < a / 2) }'; then env_ FLLIPER_FORMHP_CLASS_COST_STEP=0.5; fi
# the experts: where they lie, how they move
env_ FLLIPER_FORMHP=1
env_ FLLIPER_FORMHP_SHM_DIR=/dev/shm/flliper
env_ FLLIPER_FORMHP_BOOT_WINDOW_DIR=/dev/shm/flliper
counted_experts qwen3.8-flash-next
env_ FLLIPER_FORMHP_PLAN_ROWS=24
env_ FLLIPER_FORMHP_FORMSTORE_HOST_MARLIN_MIB=38912                                               # experts ready for the RTX cards, in host memory
env_ FLLIPER_FORMHP_FORMSTORE_1CAT_MIB=v100a:3712,v100b:1024                                      # and for the V100 cards
env_ FLLIPER_FORMHP_FORMSTORE_MARLIN_MIB=16
env_ FLLIPER_FORMHP_CPU_STORE_DIR=off                                                             # all of them fit on the five cards
env_ FLLIPER_FORMHP_AHEAD_COPY=0
env_ FLLIPER_FORMHP_GRAPH_LIB_DIR=/root/.cache/flliper-formhp-graph-lib
for l in cpu door zc; do env_ "FLLIPER_FORMHP_${l^^}_LIB_DIR=/root/.cache/flliper-formhp-graph-lib/$l"; done
# reading a prompt
env_ FLLIPER_FORMHP_NEXT_QUESTION=0
env_ FLLIPER_FORMHP_COLD_FORM_STREAM=0
env_ FLLIPER_FORMHP_PF_RELIEF_PEER_SLOTS=88
env_ FLLIPER_FORMHP_L2PF_MID_MIB=32
env_ FLLIPER_FORCE_QSA_ROWS_CONFIG=sm120:32=32/8/2,64=64/8/2,128=64/4/2,512=32/4/2,inf=64/8/2
env_ FLLIPER_FORCE_FP8_MARLIN=1
env_ FLLIPER_MOE_MARLIN_ATOMIC_ADD=0                 # the default, said aloud: in the runs this model passed the experts' kernel added its parts under a lock, on every card
env_ FLLIPER_FLASHINFER_WORKSPACE_SIZE=100663296
env_ FLLIPER_FLA_L2NORM_RUNTIME_T=1
env_ FLLIPER_ROPE_LAZY_CACHE=1
# an experiment, not used here: long prompts through a pipeline over all five cards. Its threshold lies above every context; what the V100 cards hold ready for it is small
env_ FLLIPER_FORMHP_PF2B_MIN_PENDING_TOKENS=2000000
env_ FLLIPER_FORMHP_PF2B_FORCE_FIRST_N=0
env_ FLLIPER_FORMHP_PF2B_SWITCH_PROBE=0
env_ FLLIPER_FORMHP_PF2B_STAGE_CARDS=5090,3080a,3080b,v100a,v100b
env_ FLLIPER_FORMHP_PF2B_FIXED_CUT=v100b:28-29,v100a:37-40
env_ FLLIPER_FORMHP_PF2B_FIXED_KEEP=v100b:28-28,v100a:37-37
env_ FLLIPER_FORMHP_PF2B_FIXED_PREFIX=1048576
env_ FLLIPER_FORMHP_PF2B_FIXED_REQS=1
env_ FLLIPER_FORMHP_V100_STAGE_MIB=v100a:1650,v100b:1300
# the embeddings of each layer, 50 GB: they stay in the checkpoint, every token reads its own from the disk
env_ FLLIPER_QWEN4_PLE_CKPT_GATHER=pread
env_ FLLIPER_QWEN4_PLE_DECODE_PREAD_PROCS=8
env_ FLLIPER_QWEN4_PLE_DECODE_PREAD_THREADS=8
env_ FLLIPER_QWEN4_PLE_FILE_SKIP_DEVICE_CHECK=1
env_ FLLIPER_PDFLIP_FORM_A_PLE_FULL_VOCAB=1
env_ FLLIPER_PDFLIP_PLE_DECODE_PREFETCH=1
env_ FLLIPER_PDFLIP_PLE_STAGE_AUTONOMOUS=1
env_ FLLIPER_PDFLIP_PLE_STAGE_BEHIND_REPLAY=1
env_ FLLIPER_PDFLIP_PLE_STAGE_BONUS_EARLY=1
env_ FLLIPER_PDFLIP_PLE_STATE_HANDOFF=1
# keys, values and states: on the card, in host memory, on disk
env_ FLLIPER_PDFLIP_GROUP=D
env_ FLLIPER_PDFLIP_FORM=arch=moe,experts=offload,draft=dflash,p_draft=none,kv=qsa_forma,flip=family,vision=transient,profile=nextflash,model=Qwen3.8-Flash-Next
env_ FLLIPER_HICACHE_FILE_BACKEND_STORAGE_DIR=/var/lib/htsglang/l3/conversations
env_ FLLIPER_HICACHE_ARENA_DIR=/dev/shm/flliper-arena
env_ FLLIPER_HICACHE_ARENA_HOST=1
env_ FLLIPER_HICACHE_ARENA_GIB=2
env_ FLLIPER_HICACHE_ARENA_KV_PAGE_BYTES=786432
env_ FLLIPER_HICACHE_ARENA_MAMBA_SLOTS=16
env_ FLLIPER_HICACHE_ARENA_MAMBA_SLOTS_MAX=16
env_ FLLIPER_HICACHE_ARENA_LOAD_BLOCK_QUOTA=16
env_ FLLIPER_HICACHE_BIGRAM_KEYS=1
env_ FLLIPER_HICACHE_DRAIN_AGREE_EVERY=8
env_ FLLIPER_HICACHE_READ_BUFFERS=256
env_ FLLIPER_HICACHE_STORAGE_BATCH=1024
env_ FLLIPER_PDFLIP_HICACHE_DRAFT_TIER=off
env_ FLLIPER_PDFLIP_BUBBLE_PUBLISH=1
env_ FLLIPER_PDFLIP_STORE_SHORT_TAIL=1
env_ FLLIPER_ANTHROPIC_INLINE_SYSTEM_IN_PLACE=1      # a system message in the middle of a conversation stays there: the text before it is found again
env_ FLLIPER_PDFLIP_TURN_ANCHOR_TOKEN=248045        # <|im_start|>: where a turn ends, its state is kept
env_ FLLIPER_FORMHP_STATECACHE_ANCHOR_TOKENS=$((SEATS * 12 * 16384))                              # twelve states a conversation, one every 16 384 tokens
env_ FLLIPER_FORMHP_L3_ANCHOR_LEAF_GRACE_S=60
env_ FLLIPER_PDFLIP_ENABLE_D_PARK_END=1
env_ FLLIPER_PDFLIP_ENABLE_CUT_WORKER_END=1
env_ FLLIPER_PDFLIP_ENABLE_TAIL_STAGE_EARLY=1
env_ FLLIPER_PDFLIP_TAIL_STAGE_WORKER=1
env_ FLLIPER_PDFLIP_TAIL_KEEP_MIB=512
env_ FLLIPER_PINNED_HOST_RESERVE_GIB=2
# the drafter, questions with pictures
env_ FLLIPER_FORMHP_DRAFTER=dflash2
env_ FLLIPER_FORMHP_AK_RUN_FULL_EVERY=1
env_ FLLIPER_DFLASH_WINDOW_POOL=1
env_ FLLIPER_FORMHP_VISION=lease
env_ FLLIPER_MM_IMAGE_MAX_PIXELS="$MAX_PIXELS"
env_ FLLIPER_PDFLIP_ENABLE_MROPE_IMAGE_EXTENT_ONLY=1
if [ -n "$PICTURES_DIR" ]; then
  turbo=Qwen-Image-2.1-Turbo comfy=Comfy-Qwen-Image-2.1
  need_file "$PICTURES_DIR/$turbo/model_index.json" "download Qwen/Qwen-Image-2.1-Turbo"
  for f in diffusion_models/qwen_image_2.1_turbo_int8_convrot text_encoders/qwen3vl_8b_int8_convrot; do need_file "$PICTURES_DIR/$comfy/$f.safetensors" "download it from Comfy-Org/Qwen-Image-2.1"; done
  vol "$PICTURES_DIR:/pictures:ro"
  env_ FLLIPER_IMAGE_MODEL_PATH=/pictures/$turbo
  env_ FLLIPER_IMAGE_TRANSFORMER_WEIGHTS=/pictures/$comfy/diffusion_models/qwen_image_2.1_turbo_int8_convrot.safetensors
  env_ FLLIPER_IMAGE_TEXT_ENCODER_WEIGHTS=/pictures/$comfy/text_encoders/qwen3vl_8b_int8_convrot.safetensors
  env_ FLLIPER_IMAGE_TRITON_CACHE_DIR=/root/.cache/triton-pictures
else env_ FLLIPER_FORMHP_IMAGE_PHASE=0; fi
# the process
env_ FLLIPER_PDFLIP_EVIDENCE_DIR=/var/lib/htsglang/evidence
env_ FLLIPER_FORMHP_CXXWARM_STRICT=0                # a round the warm-up did not get recorded is recorded by the first request that needs it. 1 = such a server does not start
env_ FLLIPER_WEIGHT_LOADER_COALESCE_MIB=32          # reads what lies side by side in the checkpoint in one go
env_ FLLIPER_PDFLIP_TMS_PRELOAD_SO="$SAVER"
env_ FLLIPER_MEMORY_SAVER_CUDA_GRAPH=1
env_ FLLIPER_PDFLIP_GRAPH_UPLOAD_AT_CAPTURE=1
env_ FLLIPER_NAN_GUARD=1
env_ FLLIPER_IDLE_BLOCKING_POLL=1
env_ FLLIPER_BARLINK_LAUNCH_DUMP=0
env_ FLLIPER_FORMHP_CACHE_PINS=0
env_ FLLIPER_ENABLE_HEALTH_ENDPOINT_GENERATION=0
env_ FLLIPER_GIL_SWITCH_INTERVAL_MS=0.2
env_ FLLIPER_PDFLIP_GC_FREEZE=1
env_ FLLIPER_PDFLIP_GC_WARN_SECS=0.5
env_ MALLOC_ARENA_MAX=2
env_ PORT="$PORT"                                                                                 # for the image's health check
extras

args+=(--entrypoint python "$IMAGE" -m flliper.launch_server
  --model-path /m --served-model-name Qwen3.8-Flash-Next --host 0.0.0.0 --port "$PORT"
  --json-model-override-args '{"language_model_only":true,"text_config":{"rope_parameters":{"rope_type":"yarn","factor":4,"original_max_position_embeddings":262144,"staged":true}}}'
  --tp-size 5 --rank-gpu-id 0,1,2,1003,1004 --rank-role host,worker,worker,worker,worker --rank-tp-ratio 1,0,0,0,0
  --rank-gpu-memory-mib 25920,16792,17376,16144,16144 --rank-user-reserve-mib "$RESERVE_MIB,0,0,0,0"
  --barlink --barlink-transport host --barlink-bar1-window-mib 16,TP_0=32,DCP_0=40 --barlink-uncovered-class refuse --barlink-bar1-cap-cycles 300000000000
  --collective-census-interval 50 --scheduler-distributed-teardown
  --moe-runner-backend marlin --fp4-gemm-backend marlin --linear-attn-decode-backend triton --enable-memory-saver
  --skip-server-warmup --enable-cache-report --enable-metrics
  --cuda-graph-bs-decode); for ((b = 1; b <= SEATS; b++)); do args+=("$b"); done
args+=(--cuda-graph-backend-decode=full --cuda-graph-backend-prefill=disabled --num-continuous-decode-steps 2
  --speculative-algorithm DFLASH --speculative-draft-model-path /d --speculative-draft-model-quantization unquant --speculative-draft-placement solo
  --speculative-num-draft-tokens 8 --speculative-draft-window-size 2048 --enable-linear-replayssm-spec --linear-replayssm-cache-len 16
  --tool-call-parser qwen3_coder --reasoning-parser qwen3 --chat-template-default-kwargs '{"preserve_thinking": true}'
  --max-total-tokens "$TOKENS" --context-length "$CONTEXT" --max-kv-per-request "$CONTEXT" --tp-prefill-max-tokens "$CONTEXT"
  --max-running-requests "$SEATS" --chunked-prefill-size 16384 --page-size 64 --kv-cache-dtype int8_g64 --mamba-ssm-dtype float32
  --ple-offload-embedding --ple-offload-backend checkpoint --mamba-slot-reorder --kv-backing-relief --mamba-radix-cache-strategy extra_buffer
  --enable-hierarchical-cache --hicache-host-role staging --hicache-size 16 --hicache-mamba-host-mib 300 --hicache-canonical-kv-page
  --hicache-write-policy write_back --hicache-mem-layout layer_first --hicache-storage-backend file --hicache-io-backend direct
  --hicache-storage-backend-extra-config "{\"max_size\":\"$((DISK_GIB << 30))\",\"min_free_space\":\"34359738368\",\"max_size_scope\":\"shared\"}" "$@")
launch
