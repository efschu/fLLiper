#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# formhp_d2d_bench_run.sh -- runs scripts/formhp/formhp_d2d_bench.py (formhp-d2d-1029) in a THROWAWAY container on the host, with exactly the
# barlink pieces the Form B server container gets (gen/create_args_nf-formb.txt, built by mk_create_args_formb.sh / boot_formb.sh):
#   --gpus device=0,1,2 (by UUID below), --device /dev/dmabuf_holder, --cap-add SYS_ADMIN (cudaHostRegister(IoMemory) of a BAR1 mapping
#   without PeerMappingOverride), --security-opt apparmor=unconfined + rw -v /sys/devices:/sys/devices (resource1_wc writable),
#   --ulimit memlock=-1:-1 (pinned buffers), and the open-kernel-module tree -v .../nvidia-open-595:/opt/nvidia-open-595:ro (the dma-buf
#   export fallback compiles against its headers when cuMemGetHandleForAddressRange refuses -- a run without it says: "dma-buf export not
#   possible" on every rank, no region, every D2D arm empty). The reg key is the HOST driver's PeerMappingOverride -- reported, not mounted
#   (without it SYS_ADMIN carries the IoMemory registration, as in the server container).
#
#   bash scripts/formhp/formhp_d2d_bench_run.sh          # run on the container host (where `ssh host` works)
#   D2D_RUN_PRINT=1 bash scripts/formhp/formhp_d2d_bench_run.sh   # print the remote commands, run nothing (the CPU test uses this)
#
# Steps: refuse when the NF server container runs or NVML lists a compute process on any card; --dry-run (cards + PCIe physics) in one
# container; then the measurement in a second one under `timeout -s KILL 660` (the bench itself stops its children after 600 s; a KILLed
# docker client does not stop its container, so this script `docker kill`s exactly the container it named). JSON + log land in
# D2D_OUT (default /tmp/d2d_bench).
# It books no gpuq window: the caller holds one on all three cards.
set -uo pipefail
IMAGE=${D2D_IMAGE:-flliper:0.1.0-formb191-cu130}
SUB=/srv/rootfs
SRC=${D2D_SRC:-/srv/flliper/wt-fl-d2d-1029}            # in the container view of the worktree
OUT=${D2D_OUT:-/tmp/d2d_bench}
STAMP=$(date -u +%m%d_%H%M%S)
NAME_DRY=formhp-d2d-bench-dry-$STAMP
NAME_RUN=formhp-d2d-bench-$STAMP
JSON=d2d_bench_$STAMP.json
LOG=$OUT/d2d_bench_$STAMP.log
SERVER=flliper-nf-formb
NVSRC=$SUB/opt/nvidia-open-595              # host path of the driver tree the server container mounts
PRINT=${D2D_RUN_PRINT:-0}

q() { printf '%q' "$1"; }
remote() {  # remote <command string>: one ssh -n per call
    if [ "$PRINT" = 1 ]; then echo "REMOTE: $1"; return 0; fi
    ssh -n host "$1"
}

[ -f "$SRC/scripts/formhp/formhp_d2d_bench.py" ] || { echo "no bench script under $SRC"; exit 2; }
mkdir -p "$OUT"

# -- preflight on the host: server container down, no compute process, reg key, the device node --------------------------------------
PRE='set -e
if [ "$(docker inspect -f "{{.State.Running}}" '"$SERVER"' 2>/dev/null)" = true ]; then echo "REFUSED: '"$SERVER"' is running (stop the server first)"; exit 3; fi
APPS=$(nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_memory --format=csv,noheader)
if [ -n "$APPS" ]; then echo "REFUSED: compute processes on the cards:"; echo "$APPS"; exit 3; fi
[ -e /dev/dmabuf_holder ] || { echo "REFUSED: /dev/dmabuf_holder missing on the host"; exit 3; }
for d in kernel-open/common/inc src/common/sdk/nvidia/inc; do [ -d '"$NVSRC"'/$d ] || { echo "REFUSED: driver tree '"$NVSRC"'/$d missing"; exit 3; }; done
grep -q "PeerMappingOverride: 1" /proc/driver/nvidia/params 2>/dev/null && echo "regkey PeerMappingOverride=1" || echo "WARN: PeerMappingOverride not 1 (SYS_ADMIN carries the IoMemory registration)"
nvidia-smi --query-gpu=index,uuid,name,pci.bus_id,pcie.link.gen.current,pcie.link.width.current --format=csv,noheader'
echo "== preflight (host)"
remote "$PRE" | tee "$LOG"
rc=${PIPESTATUS[0]}
[ "$rc" = 0 ] || { echo "preflight refused (rc $rc), nothing started" | tee -a "$LOG"; exit 3; }

DOCKER_COMMON="--rm --gpus all --security-opt apparmor=unconfined --cap-add SYS_ADMIN --cap-add SYS_PTRACE --ulimit memlock=-1:-1 \
--device /dev/dmabuf_holder -v /sys/devices:/sys/devices -v $(q "$NVSRC"):/opt/nvidia-open-595:ro -v $(q "$SUB$SRC"):/src:ro \
-v $(q "$SUB$OUT"):/out -e FLLIPER_BARLINK_BAR1_NV_SOURCE=/opt/nvidia-open-595 -e PYTHONPATH=/src/python -e PYTHONUNBUFFERED=1 -w /src \
--entrypoint python3"

echo "== dry run (cards + physics)" | tee -a "$LOG"
remote "timeout -s KILL 180 docker run --name $NAME_DRY $DOCKER_COMMON $(q "$IMAGE") scripts/formhp/formhp_d2d_bench.py --dry-run; \
rc=\$?; [ \$rc = 137 ] && docker kill $NAME_DRY >/dev/null 2>&1; exit \$rc" 2>&1 | tee -a "$LOG"
rc=${PIPESTATUS[0]}
[ "$rc" = 0 ] || { echo "dry run failed (rc $rc), no measurement" | tee -a "$LOG"; exit 4; }

echo "== measurement (timeout -s KILL 660)" | tee -a "$LOG"
remote "timeout -s KILL 660 docker run --name $NAME_RUN $DOCKER_COMMON $(q "$IMAGE") scripts/formhp/formhp_d2d_bench.py --timeout-s 600 \
--out /out/$JSON; rc=\$?; [ \$rc = 137 ] && docker kill $NAME_RUN >/dev/null 2>&1; exit \$rc" 2>&1 | tee -a "$LOG"
rc=${PIPESTATUS[0]}
echo "== done rc=$rc json=$OUT/$JSON log=$LOG" | tee -a "$LOG"
exit "$rc"
