#!/bin/bash
# v100_graphlib.sh -- the prebuilt sm70 exchange library of the V100 peers: BUILD once on the box that has CUDA 12.8 (host), CHECK before every boot.
# formhp-einecode B1 (review 12.11.): the peer's exchange kernels (formhp_peer_graph.peer_lib(SM70) = formhp_graph_ops.graph_lib, the SAME .cu sources as the 3080's) are cached under
# a name that carries the SOURCE HASH. Without FLLIPER_FORMHP_GRAPH_LIB_DIR the cache is the peer's own /tmp and every first boot compiles in the middle of the boot (make + nvcc:
# boot acceptance JIT-BUILD=0 violated, a failed build = V100PeerError). This script puts the library into a permanent directory and checks it, WITHOUT ever building in `check`.
#
#   bash python/flliper/srt/layers/moe/formhp_v100_container/v100_graphlib.sh build [--force]   # builds (nvcc = the sm70 profile's /usr/local/cuda-12.8/bin/nvcc), then runs the check
#   bash python/flliper/srt/layers/moe/formhp_v100_container/v100_graphlib.sh check             # PRE-BOOT CHECK: loads the library from the cache like the peer does; named FAIL (rc 3) when it is missing /
#                                                                 # built from other sources / ABI drift; never compiles
#   bash python/flliper/srt/layers/moe/formhp_v100_container/v100_graphlib.sh path              # the expected file name for THIS source tree
#
# Environment (all optional):
#   TREE   the source tree whose sources are hashed -- MUST be the tree the image / the boot runs (default: the tree this script sits in). A library built from another tree has
#          another name: `check` then says MISS, which is the point.
#   VPY    the V100 interpreter (default /opt/flliper/v100/bin/python, as v100_init.sh)
#   FLLIPER_FORMHP_GRAPH_LIB_DIR   cache directory (default /opt/flliper/v100/graphlib)
#   FLLIPER_V100_NVCC              another sm70 nvcc (default: the profile's /usr/local/cuda-12.8/bin/nvcc); the generic NVCC variable is NOT read for sm70 (B2)
# Boot acceptance: v100_init.sh runs this entry's `check` itself before it starts a peer (same env line as the peers, same tree; rc != 0 = the container refuses, host NOT started), and the
# peers then load prebuilt-only (formhp_v100_peer.graphlib_prebuilt_only) -- no compiler runs in the boot.
# The boot line (starter): hand the directory to the peers through the container's DREI_V100_PEER_ENV, which wins over the passed-through FLLIPER_* variables:
#   FORMB_EXTRA_DENV="... DREI_V100_PEER_ENV=FLLIPER_FORMHP_GRAPH_LIB_DIR=<directory>"
# (the directory must be visible in the container at the same path.)
# The peer log then carries `FORMHP-V100-GRAPHLIB HIT path=...` (a `MISS` line = a JIT build in the boot).
set -u
MODE=${1:-}
[ -n "$MODE" ] || { echo "usage: $0 {build [--force]|check|path}" >&2; exit 2; }
shift
HERE=$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd)   # .../<tree>/python/flliper/srt/layers/moe/formhp_v100_container
TREE=${TREE:-$(cd "$HERE/../../../../../.." && pwd)}
VPY=${VPY:-${FLLIPER_V100_SCHED_PYTHON:-${FLLIPER_V100_HOME:-/opt/flliper/v100}/bin/python}}      # the one place of these paths: formhp_v100_home.py
DIR=${FLLIPER_FORMHP_GRAPH_LIB_DIR:-${FLLIPER_V100_HOME:-/opt/flliper/v100}/graphlib}
RANK=$TREE/python/flliper/srt/layers/moe/formhp_v100_container/v100_rank.py
[ -x "$VPY" ] || { echo "v100_graphlib: V100 python $VPY not found (VPY=...)" >&2; exit 2; }
[ -f "$RANK" ] || { echo "v100_graphlib: $RANK not found (TREE=...)" >&2; exit 2; }
case "$MODE" in build|check|path) ;; *) echo "usage: $0 {build [--force]|check|path}" >&2; exit 2;; esac
[ "$MODE" = "build" ] && mkdir -p "$DIR"
# the peer's own kind of environment: clean (env -i), no device visible (neither build nor check needs one), only the variables named here
EXTRA=()
if [ -n "${FLLIPER_V100_NVCC:-}" ]; then
  EXTRA+=("FLLIPER_V100_NVCC=$FLLIPER_V100_NVCC")
  # the nvcc PATH is part of the library's hash (graph_ops._sources_tag): the boot peers must compute the same -- v100_init.sh excludes FLLIPER_V100_NVCC from the passed-through
  # variables, so it has to ride DREI_V100_PEER_ENV; otherwise their boot says MISS and v100_init's pre-start check refuses (review 12.11.)
  echo "v100_graphlib: NOTE FLLIPER_V100_NVCC=$FLLIPER_V100_NVCC changes the library's file name; give the peers the same: DREI_V100_PEER_ENV=\"FLLIPER_V100_NVCC=$FLLIPER_V100_NVCC FLLIPER_FORMHP_GRAPH_LIB_DIR=$DIR\"" >&2
fi
# NVV = nvv_c.sh of the tree (in the container: <TREE>/python/flliper/srt/layers/moe/formhp_v100_container/nvv_c.sh): the entry the peers start through (the private mount namespace with the 580
# libcuda path); set it for a check that must see the peers' interpreter environment (`docker exec`); unset on the box that only builds.
PRE=()
[ -n "${NVV:-}" ] && { [ -x "$NVV" ] || { echo "v100_graphlib: NVV=$NVV is not executable" >&2; exit 2; }; PRE=("$NVV"); }
exec env -i PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin HOME=/root LANG=C.UTF-8 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= \
  "FLLIPER_FORMHP_GRAPH_LIB_DIR=$DIR" ${EXTRA[@]+"${EXTRA[@]}"} ${PRE[@]+"${PRE[@]}"} "$VPY" -I "$RANK" --graphlib "$MODE" "$@"
