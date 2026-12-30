# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1223: what ONE call of fused_marlin_moe needs and does, as plain arithmetic -- for the call itself and for whoever sizes its caches ahead (the memory plan of EVERY rank, a peer's
held scratch). No kernel, no library: a rank whose environment has none of them (the V100 workers have no sgl_kernel) runs the same plan.

23.12., the first start of another model behind Mistral Large 5's changes: ranks 3 and 4 died in formhp_plan.peer_prefill_transient_mib_for -> planned_marlin_call -> the import of
fused_marlin_moe, which takes sgl_kernel at module level. The three rules stood in that module since c9765eb9c7."""
from __future__ import annotations

import os
from typing import Tuple


def marlin_act_epilogue(activation: str, is_gated: bool, clamp_limit, on_cuda: bool, use_atomic_add: bool, gemm1_n: int, N: int) -> bool:
    """v100 A1: whether the first GEMM writes the clamped relu2 in its epilogue -- Mistral Large 5's non-gated experts, on a card, the
    deterministic reduce branch (the epilogue needs use_atomic_add = mul_topk_weights = False), the switch on. ONE source for the call and
    for whoever sizes its caches ahead (:func:`marlin_cache_numels`)."""
    return bool(activation == "clamped_relu2" and not is_gated and clamp_limit is not None and on_cuda and not use_atomic_add
                and int(gemm1_n) == int(N) and marlin_act_on())


def marlin_cache_numels(M: int, topk: int, K: int, N: int, gemm1_n: int, act_in_gemm: bool) -> Tuple[int, int]:
    """(cache13, cache2) element counts of ONE :func:`fused_marlin_moe` call. cache13 holds the first GEMM's product [M*topk, gemm1_n]
    and, once the activation has read it, the second GEMM's output (cache3 [M*topk, K]) -- one region, max(gemm1_n, K). With the
    activation in the first GEMM's epilogue (v100 A1) the product goes straight into cache2 as the activation, so cache13 holds cache3
    alone: M*topk*K (nemochonk-1222; Mistral Large 5 at a 2048-row
    sub-chunk, K 768, N 4096, top-10: 160 -> 30 MiB). cache2 = M*topk*N either way."""
    lanes = int(M) * int(topk)
    return lanes * (int(K) if act_in_gemm else max(int(gemm1_n), int(K))), lanes * int(N)


def marlin_act_on() -> bool:
    """v100 A1: ``FLLIPER_ML5_MARLIN_ACT`` (default 1): Mistral Large 5's clamped relu2 in the first Marlin GEMM's epilogue; 0 = the
    separate kernel after it."""
    return str(os.environ.get("FLLIPER_ML5_MARLIN_ACT", "1") or "1").strip() != "0"
