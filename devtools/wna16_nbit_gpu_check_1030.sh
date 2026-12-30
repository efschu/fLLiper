#!/bin/bash
# desk/wna16-nbit-native-1030: GPU check of the native N-bit kernels, for the NF desk to run in its window.
#   1) CUDA correctness tests (2..8 bit, sym/zp, bf16/fp16, gemv/mma variants, M 1..80) on a 3080
#   2) tile/stage/split-K sweep per card (devtools/wna16_nbit_tune_1030.py) -> python/flliper/jit_kernel/wna16_nbit_table.json
#      (merged per sm tag; commit it afterwards), then
#   3) microbench on the real Minachist tensors (native vs 6->8 widening + Marlin, M 1/8/16/24/32/40/48/4096/16384)
#      on a 3080 and on the 5090 (skipped if the 5090 holds > 2000 MiB)
# Protocol: no run while GPULOCK exists; every docker run under the local flock /tmp/q1_gpu.lock.
# Usage: devtools/wna16_nbit_gpu_check_1030.sh [OUTDIR]   (default /tmp/wna16_gpu_check)
set -u
OUT=${1:-/tmp/wna16_gpu_check}
WT=/srv/rootfs/srv/flliper/wt-fl-nbit-1030
CK=/models/Qwen3.8-Flash-Next-INT4-Mixed-AutoRound-Minachist-abl-wxp
IMG=flliper:0.1.0-formb208-cu130
LOCK=/tmp/GPULOCK
mkdir -p "$OUT"
run() {  # $1 = device, $2 = command inside the container, $3 = log
  [ -e "$LOCK" ] && { echo "GPULOCK present, skipped" > "$3"; return 3; }
  flock /tmp/q1_gpu.lock ssh -n host "docker run --rm --cpus 4 -e MAX_JOBS=4 --gpus '\"device=$1\"' --entrypoint /bin/bash \
    -v $WT:/w -v $CK:/ckpt:ro -e PYTHONPATH=/w/python -w /w $IMG -c '$2'" > "$3" 2>&1
}
run 1 "/opt/venv/bin/python -m pytest test/registered/unit/layers/test_wna16_nbit_cuda_1030.py -q 2>&1 | tail -5" "$OUT/cuda_tests_3080.log"
run 1 "/opt/venv/bin/python devtools/wna16_nbit_tune_1030.py; /opt/venv/bin/python devtools/wna16_nbit_bench_1030.py --ckpt /ckpt --reps 20" "$OUT/bench_3080.log"
U=$(ssh -n host "nvidia-smi --id=0 --query-gpu=memory.used --format=csv,noheader,nounits")
if [ "${U:-99999}" -le 2000 ]; then
  run 0 "/opt/venv/bin/python -m pytest test/registered/unit/layers/test_wna16_nbit_cuda_1030.py -q -k \"False-6 or True-6\" 2>&1 | tail -5; /opt/venv/bin/python devtools/wna16_nbit_tune_1030.py; /opt/venv/bin/python devtools/wna16_nbit_bench_1030.py --ckpt /ckpt --reps 20" "$OUT/bench_5090.log"
else
  echo "5090 busy ($U MiB), skipped" > "$OUT/bench_5090.log"
fi
grep -hE "passed|failed|skipped|GPULOCK|busy|slower than Marlin|^#   N=" "$OUT"/*.log
echo "logs in $OUT (bench lines are JSON: us_native / us_widen8_marlin / graph_us_* / rel_err_*)"
