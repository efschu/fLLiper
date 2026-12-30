# shellcheck shell=bash
# V100 plan (plan-v100-zwei-treiber-1023.md section 12): ONE parametric set for both forms.
#   V100_FORM=tp4  (default) D = TP4 / P = PP4 on 2 x RTX 3080 + 2 x Tesla V100 -- the 5090 stays Seat 1
#   V100_FORM=tp5            D = TP5 / P = PP5 on RTX 5090 + 2 x RTX 3080 + 2 x Tesla V100 -- only while Seat 1 is off
# STATUS prepared: NOT bootable. The launcher refuses sm_70 (HW-ARCH) unless the legacy node names the V100
# (FLLIPER_LEGACY_NODE_UUIDS, docker/v100/entrypoint.sh), the sm_70 kernel set does not exist yet (plan section 7) and the
# two-node start (host image node 0, cu126 legacy node 1) is not built. Ratios and cuts are NOT pinned: the launcher solves
# uneven TP, KV ratio and PP cut for the inventory (uneven stays on, rank ratios are proportions).
# NVFP4 / FP8 profiles have no V100 form (sm_70: no FP4/FP8 kernels); bf16 stays the group dtype, the V100 ranks compute fp32/fp16 locally.
V100_FORM=${V100_FORM:-tp4}
case "$V100_FORM" in
  tp5)
    PROFILE_GPUS="NVIDIA GeForce RTX 5090=1;NVIDIA GeForce RTX 3080=2;Tesla V100-PCIE-16GB=2"
    PROFILE_CARD_COUNT=5
    PROFILE_INVENTORY="RTX5090,RTX3080,RTX3080,TeslaV100,TeslaV100"
    V100_SEAT_NOTE="needs Seat 1 (RTX 5090) off for the whole boot"
    ;;
  tp4)
    PROFILE_GPUS="NVIDIA GeForce RTX 3080=2;Tesla V100-PCIE-16GB=2"
    PROFILE_CARD_COUNT=4
    PROFILE_INVENTORY="RTX3080,RTX3080,TeslaV100,TeslaV100"
    V100_SEAT_NOTE="RTX 5090 stays Seat 1"
    ;;
  *) echo "V100_FORM must be tp4 or tp5, got '$V100_FORM'" >&2; return 2 2>/dev/null || exit 2 ;;
esac
PROFILE_STATUS=vorbereitet
PROFILE_PLACEHOLDER=1
# rank layout: node 0 = host image ranks (cu130, open 595), node 1 = legacy node ranks (cu126, 580 legacy), contiguous
V100_NODES="node0=$((PROFILE_CARD_COUNT - 2)) node1=2"
# the launcher's own solvers decide these; drop rig-pinned values inherited from the 3-card basis
_v100_drop() {
  local f=$1 out=() i
  for ((i = 0; i < ${#PROFILE_ARGS[@]}; i++)); do
    if [ "${PROFILE_ARGS[i]}" = "$f" ]; then i=$((i + 1)); continue; fi
    [[ "${PROFILE_ARGS[i]}" == "$f="* ]] && continue
    out+=("${PROFILE_ARGS[i]}")
  done
  PROFILE_ARGS=("${out[@]}")
}
for _f in --pp-stage-ratio --pp-attn-stage-ratio --rank-tp-ratio --rank-kv-ratio --d-reshard-presets --user-reserve-mib; do _v100_drop "$_f"; done
unset _f
