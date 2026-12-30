#!/bin/bash
# desk/formhp-w6gemm-1031: GPU check of the Humming route of the int6 dense linears, for the operator to run in a gpuq window (NO GPU is taken here).
#   0) the native kernels' own dispatch table for the card (devtools/wna16_nbit_tune_1030.py -> jit_kernel/wna16_nbit_table.json, shipped EMPTY
#      today): the fair baseline of the A/B -- the bench's "native" column is the heuristic of the 3080 sweep until this ran on the 5090
#   1) CUDA tests: bit-exact repack + dequant (identity activation), every M range vs the exact fp64 dequant, graph capture, finalize
#      (test/registered/unit/layers/test_wna16_humming_cuda_1031.py), then the old native CUDA tests (the route must not have moved them)
#   2) the kernel-alone microbench (devtools/wna16_humming_bench_1031.py): Humming vs native vs 6->8 Marlin, bs1 / bs6 verify rows /
#      prefill chunks, achieved GB/s and the fraction of the card's peak, the int6 dense set per verify round in ms
#   3) the load-time gate on the real checkpoint tensors (one layer per merged shape) -- the WNA16-HUMMING GATE lines say adopt / refuse and why
# Image requirement (the line's image has NO humming-kernels yet): humming-kernels==0.1.10 with cuda-bindings jinja2 pyelftools filelock
# nvidia-ml-py tabulate tqdm; run time needs g++ and the CUDA headers (nvrtc.h, cuda/std). This script pip-installs them into the throwaway
# container when ``import humming`` fails (network needed once) and keeps the JIT cubins in HUMMING_CACHE_DIR on the host (persisted: the
# first run compiles ~one cubin per (shape, M range), later runs hit the cache).
# Protocol: no run while GPULOCK exists; every run under the local flock /tmp/q1_gpu.lock; one card at a time.
# Usage: devtools/wna16_humming_gpu_check_1031.sh [OUTDIR]   (default /tmp/wna16_humming_check)
set -u
OUT=${1:-/tmp/wna16_humming_check}
WT=${WT:-/srv/flliper/wt-fl-w6gemm-1031}
CK=${CK:-/models/Qwen3.8-Flash-Next-INT4-Mixed-AutoRound-Minachist-abl-wxp}
IMG=${IMG:-flliper:0.1.0-formb208-cu130}
HC=${HC:-/srv/flliper/humming-cache}
LOCK=/tmp/GPULOCK
PIPDEPS="humming-kernels==0.1.10 cuda-bindings jinja2 pyelftools filelock nvidia-ml-py tabulate tqdm"
mkdir -p "$OUT" "$HC"
run() {  # $1 = device (NVML index), $2 = command inside the container, $3 = log
  [ -e "$LOCK" ] && { echo "GPULOCK present, skipped" > "$3"; return 3; }
  flock /tmp/q1_gpu.lock docker run --rm --cpus 4 -e MAX_JOBS=4 --gpus "\"device=$1\"" --entrypoint /bin/bash \
    -v "$WT":/w -v "$CK":/ckpt:ro -v "$HC":/hc -e PYTHONPATH=/w/python -e HUMMING_CACHE_DIR=/hc -w /w "$IMG" -c \
    "/opt/venv/bin/python -c 'import humming' >/dev/null 2>&1 || /opt/venv/bin/pip install -q $PIPDEPS; $2" > "$3" 2>&1
}
PY=/opt/venv/bin/python
for CARD in 1 0; do   # 3080 first (NVML 1), then the 5090 (NVML 0; skipped if another process holds it)
  NAME=$([ "$CARD" = 0 ] && echo 5090 || echo 3080)
  if [ "$CARD" = 0 ]; then
    U=$(nvidia-smi --id=0 --query-gpu=memory.used --format=csv,noheader,nounits)
    if [ "${U:-99999}" -gt 2000 ]; then echo "5090 busy ($U MiB), skipped" > "$OUT/5090.log"; continue; fi
    PEAK=1662
  else
    PEAK=760
  fi
  run $CARD "$PY devtools/wna16_nbit_tune_1030.py --table /tmp/table_$NAME.json" "$OUT/native_tune_$NAME.log"
  run $CARD "$PY -m pytest test/registered/unit/layers/test_wna16_humming_cuda_1031.py test/registered/unit/layers/test_wna16_nbit_cuda_1030.py -q 2>&1 | tail -15" "$OUT/cuda_tests_$NAME.log"
  run $CARD "$PY devtools/wna16_humming_bench_1031.py --json /tmp/bench_$NAME.json --peak-gbs $PEAK --marlin; cp /tmp/bench_$NAME.json /hc/ 2>/dev/null" "$OUT/bench_$NAME.log"
  run $CARD "$PY - <<'EOF'
import json, os, sys, torch, logging
logging.basicConfig(level=logging.INFO, format='%(message)s')
os.environ.pop('FLLIPER_WNA16_HUMMING', None)
sys.path.insert(0, 'devtools')
from flliper.srt.layers.quantization.compressed_tensors.schemes import wna16_humming as H
from flliper.srt.layers.quantization import wna16_nbit_triton as nb
from flliper.srt.layers.quantization.compressed_tensors.schemes.compressed_tensors_wNa16 import CompressedTensorsWNA16
from safetensors import safe_open
idx = json.load(open('/ckpt/model.safetensors.index.json'))['weight_map']
PAIRS = [('model.language_model.layers.0.linear_attn.in_proj_qkv', 'model.language_model.layers.0.linear_attn.in_proj_z'),
         ('model.language_model.layers.3.self_attn.q_proj', 'model.language_model.layers.3.self_attn.k_proj', 'model.language_model.layers.3.self_attn.v_proj'),
         ('model.language_model.layers.0.linear_attn.out_proj',), ('model.language_model.layers.0.mlp.shared_expert.gate_proj', 'model.language_model.layers.0.mlp.shared_expert.up_proj'),
         ('model.language_model.layers.0.mlp.shared_expert.down_proj',)]
dev = torch.device('cuda', 0)
for names in PAIRS:
    wps, wss = [], []
    for nm in names:
        with safe_open('/ckpt/' + idx[nm + '.weight_packed'], 'pt') as h:
            wps.append(h.get_tensor(nm + '.weight_packed')); wss.append(h.get_tensor(nm + '.weight_scale'))
    wp, ws = torch.cat(wps, 0), torch.cat(wss, 0)
    n, k = wp.shape[0], wp.shape[1] * 32 // 6
    s = CompressedTensorsWNA16(strategy='group', num_bits=6, group_size=64, symmetric=True)
    layer = torch.nn.Module()
    with torch.device(dev):
        s.create_weights(layer, output_size=n, input_size=k, output_partition_sizes=[n], input_size_per_partition=k, params_dtype=torch.bfloat16, weight_loader=None)
    layer.weight_packed.load_column_parallel_weight(wp.to(dev), tp_rank=0)
    layer.weight_scale.load_column_parallel_weight(ws.to(dev), tp_rank=0)
    s.process_weights_after_loading(layer)
    print('RESULT', n, k, s.precision_label(layer), H.census(), flush=True)
EOF" "$OUT/gate_$NAME.log"
done
grep -hE "passed|failed|skipped|GPULOCK|busy|WNA16-HUMMING|RESULT|# decode rows|# int6 dense set" "$OUT"/*.log
echo "logs in $OUT (bench lines are JSON: us_native / us_humming / us_marlin8 / gbs_* / peak_frac_* / rel_err_*; tables: /tmp/table_*.json in the container)"
