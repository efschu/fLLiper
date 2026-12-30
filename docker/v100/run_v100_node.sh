#!/usr/bin/env bash
# run_v100_node.sh -- SKETCH of the docker run for the V100 node (node 1 of a two-node pdflip start on ONE host).
# plan-v100-zwei-treiber-1023.md §2.3/§4. Not run anywhere yet (stage 4). Prints the command with --print.
#   NV580=/opt/nvidia-580.196.07 (extracted .run, read-only)   IMAGE=flliper-v100:cu126
set -euo pipefail
PRINT=0; if [ "${1:-}" = "--print" ]; then PRINT=1; shift; fi
NV580=${NV580:-/opt/nvidia-580.196.07}; IMAGE=${IMAGE:-flliper-v100:cu126}; SOCK=${SOCK:-/run/flliper-barlink}
LIBS=(libcuda.so.580.196.07 libnvidia-ml.so.580.196.07 libnvidia-ptxjitcompiler.so.580.196.07 libnvidia-nvvm.so.580.196.07
      libnvidia-gpucomp.so.580.196.07)
args=(docker run --rm --name flliper-v100-node --privileged --network host --ipc host
      --device /dev/nvidia-legacy/nvidiactl:/dev/nvidiactl
      --device /dev/nvidia-legacy/nvidia0:/dev/nvidia0 --device /dev/nvidia-legacy/nvidia1:/dev/nvidia1
      --device /dev/nvidia-legacy/nvidia-uvm:/dev/nvidia-uvm --device /dev/nvidia-legacy/nvidia-uvm-tools:/dev/nvidia-uvm-tools
      --device /dev/dmabuf_holder
      -v "$SOCK:$SOCK" -v "$NV580/nvidia-smi:/usr/bin/nvidia-smi:ro")
for l in "${LIBS[@]}"; do args+=(-v "$NV580/$l:/usr/lib/x86_64-linux-gnu/$l:ro"); done
args+=(-e LD_LIBRARY_PATH=/usr/lib/x86_64-linux-gnu -e FLLIPER_LEGACY_NODE=1 "$IMAGE" "$@")
# NOTE: --privileged copies the host /dev into the container, including the open driver's /dev/nvidia* (major 195). The --device
# mappings above shadow nvidiactl/nvidia0/nvidia1/uvm; entrypoint.sh refuses if /dev/nvidiactl is still major 195. /dev/nvidia2
# (open driver) stays visible but the 580 libs never open it without a matching /proc/driver/nvidia/gpus entry -- check at P2.5.
# The SONAME symlinks (libcuda.so.1 -> .580.196.07 etc.) are created by ldconfig in the entrypoint of the built image.
if [ "$PRINT" = 1 ]; then printf '%q ' "${args[@]}"; echo; else "${args[@]}"; fi
