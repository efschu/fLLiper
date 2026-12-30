#!/bin/bash
# Build the Weg-2 one-backup torch_memory_saver preload hook (cu13) from the
# vendored, patched csrc (python/flliper/srt/pdflip/tms_csrc/PATCH.md).
#
#   scripts/pdflip/tms/build_tms_preload.sh [--out-dir DIR] [--venv VENV] [--cuda 13|12]
#
# --cuda 12 (S5a, 10.11.): the SAME patched sources against the CUDA 12 runtime of a venv (nvidia/cuda_runtime: include + libcudart.so.12) -- the hook of a
# Volta card under driver 580 (cu128 torch); the output name carries ``cu12``. One source state for every card: only the runtime it links differs.
#
# Prints the path of the built .so on stdout.  Idempotent: the output name
# carries the sha256 of the sources, an existing file is reused.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
TREE=$(cd "$HERE/../../.." && pwd)
SRC="$TREE/python/flliper/srt/pdflip/tms_csrc"
# Rig defaults; an image overrides them by environment (docker plan, stage B).
# Unset or empty -> the literals below, exactly as before. --venv/--out-dir win.
VENV=${FLLIPER_PDFLIP_VENV:-${FLLIPER_RIG_ROOT:-/srv/flliper}/htsglang-gpu/.venv}
OUT_DIR=${FLLIPER_PDFLIP_TMS_OUT_DIR:-${FLLIPER_PDFLIP_GPU_ARB:-${FLLIPER_RIG_ROOT:-/srv/flliper}/gpu-arb}/weg2/tms}
CUDA=13
EXTRA_INC=""
while [ $# -gt 0 ]; do
  case "$1" in
    --cuda) CUDA=$2; shift 2;;
    --out-dir) OUT_DIR=$2; shift 2;;
    --venv) VENV=$2; shift 2;;
    *) echo "unknown arg $1" >&2; exit 2;;
  esac
done
case "$CUDA" in
  13) CU13="$VENV/lib/python3.12/site-packages/nvidia/cu13"; RT_LIB=libcudart.so.13; RT_FLAGS="-l:libcudart.so.13"; TOOLKITS="/usr/local/cuda /usr/local/cuda-13.0";;
  12) CU13="$VENV/lib/python3.12/site-packages/nvidia/cuda_runtime"; RT_LIB=libcudart.so.12; RT_FLAGS="-l:libcudart.so.12 -Wl,-rpath,$CU13/lib"; TOOLKITS="/usr/local/cuda-12.8 /usr/local/cuda-12.9";;
  *) echo "--cuda 13 or 12" >&2; exit 2;;
esac
# The headers below crt/ belong to the compiler: a Python environment without NVIDIA's compiler package has none, the toolkit has
[ -f "$CU13/include/crt/host_defines.h" ] || for t in $TOOLKITS; do [ -f "$t/include/crt/host_defines.h" ] && { EXTRA_INC="-I$t/include"; break; }; done
[ -f "$CU13/include/cuda_runtime_api.h" ] || { echo "no cu$CUDA headers at $CU13/include" >&2; exit 1; }
[ -f "$CU13/lib/$RT_LIB" ] || { echo "no $RT_LIB at $CU13/lib" >&2; exit 1; }
STUBS=""
for d in /usr/local/cuda/lib64/stubs /usr/local/cuda-12.9/lib64/stubs /usr/local/cuda-12.8/lib64/stubs "$CU13/lib/stubs"; do
  [ -f "$d/libcuda.so" ] && { STUBS=$d; break; }
done
[ -n "$STUBS" ] || { echo "no libcuda.so stub found for linking" >&2; exit 1; }
SHA=$(cat "$SRC"/core.cpp "$SRC"/core.h "$SRC"/entrypoint.cpp "$SRC"/api_forwarder.cpp "$SRC"/api_forwarder.h "$SRC"/host_ring.cpp "$SRC"/host_ring.h "$SRC"/utils.h "$SRC"/macro.h | sha256sum | cut -c1-12)
mkdir -p "$OUT_DIR"
OUT="$OUT_DIR/torch_memory_saver_hook_mode_preload_cu${CUDA}_ring_$SHA.so"
if [ -f "$OUT" ]; then echo "$OUT"; exit 0; fi
TMP=$(mktemp -d)
g++ -std=c++17 -O3 -fPIC -shared -DUSE_CUDA=1 -DTMS_HOOK_MODE_PRELOAD=1 \
  -I"$CU13/include" $EXTRA_INC "$SRC/api_forwarder.cpp" "$SRC/core.cpp" "$SRC/entrypoint.cpp" \
  "$SRC/host_ring.cpp" \
  -L"$CU13/lib" -L"$STUBS" $RT_FLAGS -lcuda -ldl -lpthread -o "$TMP/out.so"
mv "$TMP/out.so" "$OUT"; rmdir "$TMP"
echo "$OUT"
