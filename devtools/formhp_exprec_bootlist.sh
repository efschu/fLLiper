#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# formhp-exprec-1029: the boot A/B list of a run through every combination -- one FORMB_EXTRA_ENV per boot, booted one
# after the other on the SAME image (line head + this branch), each measured like every Form B boot (decode bs1 / bs6 + prefill,
# against) plus the KLD of its combination against B0.
#
# The KLD below is teacher-forced (prompt logprobs = the PREFILL arithmetic of every card). The decode arithmetic of a card rounds
# the same way as its prefill arithmetic, so its quality number is the prefill boot's with that card at that value; the decode-only
# boots (B3) are speed controls.
#
# Per boot:   FORMB_EXTRA_ENV="<line>" <the usual boot command>          (mk_create_args_formb.sh reads it)
#             wait READY, cohgate, then the usual decode bs1/bs6 + prefill measurement
#             python devtools/formhp_exprec_kld.py dump --url http://127.0.0.1:<port> --out /tmp/exprec_kld_<id>.npz
#             python devtools/formhp_exprec_kld.py compare /tmp/exprec_kld_B0.npz /tmp/exprec_kld_<id>.npz
# Boot log lines to read: "FORMHP-EXPREC switches ...", "FORMHP-EXPREC role=... selftest=PASSED|FAILED", "FORMHP-PFFP4 ...",
# "FORMHP-ZC ... arith=...".
set -euo pipefail

declare -a ID LINE WHY
add() { ID+=("$1"); LINE+=("$2"); WHY+=("$3"); }

add B0 "FLLIPER_FORMHP_EXPREC=0" \
    "reference: every card w4a16 on Marlin, ZC in the CPU tier's arithmetic, PFFP4 off (= the line before this branch); KLD base"
add B1 "FLLIPER_FORMHP_EXP_W4A16_KERNEL=exprec FLLIPER_FORMHP_EXP_PREFILL_5090=w4a16" \
    "w4a16 everywhere through the exprec chain instead of Marlin: the chain / launch effect alone (no int8), against B0"
add B2 "" \
    "the code default (user 18:25Z): decode w4a16 on both cards (Marlin), prefill 5090 w4a4 (PFFP4 FP4-TC), 3080 w4a16"
add B3 "FLLIPER_FORMHP_EXP_DECODE_5090=w4a4" \
    "CONTROL 5090 decode w4a4 (exprec int8-TC; ZC w4a4) -- is it unexpectedly much faster than Marlin? prefill as B2"
add B4 "FLLIPER_FORMHP_EXP_DECODE_5090=w4a8 FLLIPER_FORMHP_EXP_PREFILL_5090=w4a8" \
    "5090 w4a8 decode (control) + prefill (Q8 per 32 on the int8 tensor cores); ZC Q8_0"
add B5 "FLLIPER_FORMHP_EXP_DECODE_3080=w4a8 FLLIPER_FORMHP_EXP_PREFILL_3080=w4a8" \
    "3080 w4a8 decode (control) + prefill: the user's 17:20Z picture for the 3080; prefill default switches only on a measured gain"
add B6 "FLLIPER_FORMHP_EXP_DECODE_3080=w4a4 FLLIPER_FORMHP_EXP_PREFILL_3080=w4a4" \
    "3080 w4a4 decode (control) + prefill (NVFP4 activations on the int8 tensor cores; sm_86 has no FP4 MMA)"
add B7 "FLLIPER_FORMHP_EXPREC_PF_FP4=0 FLLIPER_FORMHP_PFFP4=0" \
    "kernel A/B of the default: 5090 prefill w4a4 on the int8 chain instead of the FP4 tensor cores (same activation rounding)"
add B8 "FLLIPER_FORMHP_EXP_PREFILL_3080=w4a8" \
    "candidate default if B5 shows a prefill gain: B2 + 3080 prefill w4a8 (decode stays w4a16)"

case "${1:-list}" in
  list)
    for i in "${!ID[@]}"; do
      printf '%s\tFORMB_EXTRA_ENV="%s"\n\t# %s\n' "${ID[$i]}" "${LINE[$i]}" "${WHY[$i]}"
    done ;;
  env)   # print the FORMB_EXTRA_ENV of one boot: formhp_exprec_bootlist.sh env B3
    for i in "${!ID[@]}"; do [[ "${ID[$i]}" == "${2:-}" ]] && { printf '%s\n' "${LINE[$i]}"; exit 0; }; done
    echo "unknown boot id ${2:-}" >&2; exit 2 ;;
  *) echo "usage: $0 [list | env <id>]" >&2; exit 2 ;;
esac
