#!/usr/bin/env bash
# V100 container entrypoint (plan-v100-zwei-treiber-1023.md §2.3). SKETCH, stage 4.
# 1. libcuda/NVML 580 read /proc/driver/nvidia/params etc.: bind the legacy procfs dir over it (own mount namespace, privileged).
# 2. Refuse to start if /dev/nvidiactl is the open driver's node (major 195) -- the 580 libs would talk to the 595 RM.
# 3. Tell the launcher which cards this node owns (FLLIPER_LEGACY_NODE_UUIDS, read by card_identity.arch_gate).
set -euo pipefail
if [ ! -d /proc/driver/nvidia_legacy ]; then echo "REFUSED: /proc/driver/nvidia_legacy missing (legacy module not loaded)" >&2; exit 3; fi
ldconfig   # SONAME links (libcuda.so.1 ...) for the bind-mounted 580 libs
mkdir -p /proc/driver/nvidia 2>/dev/null || true
mount --bind /proc/driver/nvidia_legacy /proc/driver/nvidia
maj=$(( $(stat -c '0x%t' /dev/nvidiactl) ))
if [ "$maj" = 195 ]; then echo "REFUSED: /dev/nvidiactl has major 195 (open nvidia) -- map /dev/nvidia-legacy/* instead" >&2; exit 4; fi
grep -q "580\." /proc/driver/nvidia/version || { echo "REFUSED: /proc/driver/nvidia/version is not 580" >&2; exit 5; }
# legacy-node marker in the container's OWN /run (card_identity.legacy_node_here): proves the node, unlike an environment variable that could leak
mkdir -p /run/flliper && head -1 /proc/driver/nvidia/version > /run/flliper/legacy-node
if [ -z "${FLLIPER_LEGACY_NODE_UUIDS:-}" ]; then
  FLLIPER_LEGACY_NODE_UUIDS=$(nvidia-smi --query-gpu=uuid --format=csv,noheader | paste -sd, -)
  export FLLIPER_LEGACY_NODE_UUIDS
fi
echo "V100 node: driver $(head -1 /proc/driver/nvidia/version | grep -o '580\.[0-9.]*'), cards ${FLLIPER_LEGACY_NODE_UUIDS}"
exec "$@"
