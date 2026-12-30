# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1220 (v100 r1, main):
Mistral Large 5's router after its GEMM as ONE kernel -- one program a row:

  scores = 1 / (1 + exp(-logits))                 torch's CUDA sigmoid (ATen sigmoid_kernel_cuda: expf, IEEE division)
  keys   = scores + bias   (or logits + bias)      the load-balancing bias in its space (params.json router_bias_space)
  ids    = the k largest keys, descending; among EQUAL keys the lower index first -- the kernel's rule (a stable descending sort
           of the keys, then the first k: ``route_expected``). On the card torch.topk chooses the same (sbtopk's gatherTopK takes
           the keys above the k-th, then the equal ones in index order; measured 21.12., karte/v100/glue-1220/route_diag.py:
           "T all equal -> [0, 1, ..., 9]"); torch documents no such promise and the CPU's topk chooses otherwise ({337..344,
           349, 350} for an all-equal row): the checks (``route_check``) hold the kernel to the rule on its OWN keys and to the
           torch chain only where the 10th and 11th keys differ
  w      = scores[ids] / sum(scores[ids]) * scale  division first, then the scale (as ``w / w.sum(-1, keepdim=True) * scale``)

Replaces eight kernels of the torch chain (sigmoid, bias add, radix / bitonic top-k, gather, sum, division, scale: 0.43 ms a decode
round over 29 routers, karte/v100/glue-1220/seg_table.txt). Named differences to the chain: the order of EXACTLY equal keys inside
the top-k (the kernel: the lower index first; torch's bitonic sort of the k: no promise), and the normalising sum's order
(sequential here, torch's reduce tree there: the weights can differ in the last bit). The logits are read as float32 whatever
their dtype (the router GEMM's are float32); the torch chain of the checks is the float32 one, too (g1c: the K3'''' boot of
21.12. ran the selftest inside the loader's ``set_default_torch_dtype(bfloat16)``, its rows came out bf16 and
torch.sigmoid rounded the REFERENCE's keys to bf16 -- 16 of 32 rows chose otherwise; not the kernel, the reference).
Basalt (MIT, src/models/mistral5): the router's sigmoid / bias / top-k / normalisation fused after its product -- the idea; the
kernel is ours (Triton).
"""
from __future__ import annotations

from typing import Optional, Tuple

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

__all__ = ["route_topk", "route_reference", "route_keys", "route_expected", "route_check"]


def _interpreting() -> bool:
    import os

    return str(os.environ.get("TRITON_INTERPRET", "") or "") not in ("", "0")


@triton.jit
def _keys_scores(lg, b, HAS_BIAS: tl.constexpr, BIAS_LOGIT: tl.constexpr, INTERP: tl.constexpr):
    """scores = 1 / (1 + exp(-lg)), keys = scores (+ bias, or lg + bias): ONE definition for the route kernel and the probe that hands
    the kernel's keys to the checks (``route_keys``) -- the same instructions, the same bits."""
    if INTERP:
        e = tl.exp(-lg)                    # Triton's interpreter has no libdevice (the tests)
    else:
        e = libdevice.exp(-lg)             # expf: what torch's CUDA sigmoid calls
    sc = tl.math.div_rn(1.0, 1.0 + e)      # IEEE division
    if HAS_BIAS:
        if BIAS_LOGIT:
            keys = lg + b
        else:
            keys = sc + b
    else:
        keys = sc
    return keys, sc


@triton.jit
def _keys_kernel(logit_ptr, bias_ptr, keys_ptr, sc_ptr, E, stride_l, stride_o, BLOCK_E: tl.constexpr, HAS_BIAS: tl.constexpr,
                 BIAS_LOGIT: tl.constexpr, INTERP: tl.constexpr = False):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_E)
    m = offs < E
    lg = tl.load(logit_ptr + row * stride_l + offs, mask=m, other=0.0).to(tl.float32)
    b = tl.load(bias_ptr + offs, mask=m & HAS_BIAS, other=0.0).to(tl.float32)
    keys, sc = _keys_scores(lg, b, HAS_BIAS, BIAS_LOGIT, INTERP)
    tl.store(keys_ptr + row * stride_o + offs, keys, mask=m)
    tl.store(sc_ptr + row * stride_o + offs, sc, mask=m)


@triton.jit
def _route_kernel(logit_ptr, bias_ptr, ids_ptr, w_ptr, E, stride_l, stride_i, stride_w, scale,
                  K: tl.constexpr, K_PAD: tl.constexpr, BLOCK_E: tl.constexpr, HAS_BIAS: tl.constexpr,
                  BIAS_LOGIT: tl.constexpr, INTERP: tl.constexpr = False):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_E)
    m = offs < E
    lg = tl.load(logit_ptr + row * stride_l + offs, mask=m, other=0.0).to(tl.float32)
    b = tl.load(bias_ptr + offs, mask=m & HAS_BIAS, other=0.0).to(tl.float32)
    keys, sc = _keys_scores(lg, b, HAS_BIAS, BIAS_LOGIT, INTERP)
    keys = tl.where(m, keys, float("-inf"))
    # v100-1225: a row that is not finite has no largest key: every pick was E, an expert that does not exist, and the count of such ids ended the server (TierMapError). It asks for the first K now, with NaN for
    # weights: the row stays broken, whoever looks at the end of the model sees it, and nothing reads beyond a table on the way there
    broken = tl.sum(tl.where(keys != keys, 1, 0), axis=0) > 0
    kk = tl.arange(0, K_PAD)
    wv = tl.zeros([K_PAD], tl.float32)
    iv = tl.zeros([K_PAD], tl.int32)
    total = 0.0
    for j in tl.static_range(K):
        mx = tl.max(keys, axis=0)
        idx = tl.min(tl.where(keys == mx, offs, BLOCK_E), axis=0)          # the lower index among equal keys
        idx = tl.where(broken, j, idx)
        s = tl.sum(tl.where(offs == idx, sc, 0.0), axis=0)                 # exact: one value and zeros
        wv = tl.where(kk == j, s, wv)
        iv = tl.where(kk == j, idx, iv)
        total = total + s                                                  # ((s0 + s1) + s2) + ...
        keys = tl.where(offs == idx, float("-inf"), keys)
    out = tl.where(broken, float("nan"), tl.math.div_rn(wv, total) * scale)
    live = kk < K
    tl.store(w_ptr + row * stride_w + kk, out, mask=live)
    tl.store(ids_ptr + row * stride_i + kk, iv.to(tl.int64), mask=live)


def route_topk(logits: torch.Tensor, bias: Optional[torch.Tensor], bias_logit: bool, top_k: int, scale: float
               ) -> Tuple[torch.Tensor, torch.Tensor]:
    """logits [T, E] (the router GEMM's float32; any float dtype is read as float32) -> (ids int64 [T, k], weights float32 [T, k]);
    one kernel, allocates the outputs."""
    t_n, e = (int(v) for v in logits.shape)
    logits = logits.contiguous()
    ids = torch.empty((t_n, top_k), dtype=torch.int64, device=logits.device)
    w = torch.empty((t_n, top_k), dtype=torch.float32, device=logits.device)
    if t_n:
        b = bias if bias is not None else logits
        _route_kernel[(t_n,)](logits, b, ids, w, e, logits.stride(0), ids.stride(0), w.stride(0), float(scale),
                              K=int(top_k), K_PAD=triton.next_power_of_2(int(top_k)), BLOCK_E=triton.next_power_of_2(e),
                              HAS_BIAS=bias is not None, INTERP=_interpreting(),
                              BIAS_LOGIT=bool(bias_logit), num_warps=4)
    return ids, w


def route_keys(logits: torch.Tensor, bias: Optional[torch.Tensor], bias_logit: bool) -> Tuple[torch.Tensor, torch.Tensor]:
    """The route kernel's OWN (keys, scores) [T, E] float32 (``_keys_scores`` in a probe kernel: the same instructions)."""
    t_n, e = (int(v) for v in logits.shape)
    logits = logits.contiguous()
    keys = torch.empty((t_n, e), dtype=torch.float32, device=logits.device)
    sc = torch.empty_like(keys)
    if t_n:
        b = bias if bias is not None else logits
        _keys_kernel[(t_n,)](logits, b, keys, sc, e, logits.stride(0), keys.stride(0), BLOCK_E=triton.next_power_of_2(e),
                             HAS_BIAS=bias is not None, BIAS_LOGIT=bool(bias_logit), INTERP=_interpreting(), num_warps=4)
    return keys, sc


def route_expected(keys: torch.Tensor, scores: torch.Tensor, top_k: int, scale: float) -> Tuple[torch.Tensor, torch.Tensor]:
    """The kernel's rule in torch: a STABLE descending sort of the keys (equal keys keep their index order), the first k; the weights
    as the kernel forms them (sequential float32 sum, the division, then the scale)."""
    ids = torch.sort(keys, dim=-1, descending=True, stable=True).indices[:, :top_k]
    s = scores.gather(1, ids)
    total = s[:, 0].clone()
    for j in range(1, top_k):
        total = total + s[:, j]
    return ids, s / total[:, None] * scale


def route_reference(logits: torch.Tensor, bias: Optional[torch.Tensor], bias_logit: bool, top_k: int, scale: float
                    ) -> Tuple[torch.Tensor, torch.Tensor]:
    """The torch chain the kernel replaces (models/mistral_large_5.LatentShortcutMoE.route before r1) on the float32 logits it had
    (the router in float32), whatever ``logits``' dtype -- a bf16 tensor here would round the reference's keys (g1c)."""
    logits = logits.float()
    bias = None if bias is None else bias.float()
    scores = torch.sigmoid(logits)
    keys = scores
    if bias is not None:
        keys = (logits + bias) if bias_logit else (scores + bias)
    ids = keys.topk(top_k, dim=-1).indices
    w = scores.gather(1, ids)
    return ids, w / w.sum(-1, keepdim=True) * scale


def _ulps(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """float32 ulp distance (both read as float32 first: exact for bf16 / fp16; g1b viewed a bf16 tensor as int32 and raised)."""
    return (a.float().contiguous().view(torch.int32).to(torch.int64) - b.float().contiguous().view(torch.int32).to(torch.int64)).abs()


@torch.no_grad()
def route_check(logits: torch.Tensor, bias: Optional[torch.Tensor], bias_logit: bool, top_k: int, scale: float,
                near_ulps: int = 2, sigmoid_ulps_max: int = 4) -> dict:
    """The routing kernel against (1) its RULE on its OWN keys -- the k largest, equal keys by the lower index, in that order: must be
    exact; (2) torch's float32 sigmoid: the kernel's scores within ``sigmoid_ulps_max`` ulps (the card: 0 of 2^20 values differ,
    route_diag 21.12.); (3) the float32 torch chain (torch.sigmoid + torch.topk): a row whose chosen SET differs is explained
    when the kernel's OWN keys at the 10th and 11th place are equal or within ``near_ulps`` plus twice the measured sigmoid deviation
    (a tie torch.topk may break otherwise; on the card: 2 ulps), else unexplained (a fault). Everything in float32 whatever the
    inputs' dtype (g1c: a reference with coarser keys -- g1's bf16 one at the boot of 21.12. -- ties where the kernel's
    keys do not; tying on the reference's side explains nothing). ``describe(row)``: the row's three id lists (kernel, rule, torch)
    and both sides' keys at the places 9-12, for the error lines."""
    lf = logits.float()
    bf = None if bias is None else bias.float()
    ids, w = route_topk(lf, bf, bias_logit, top_k, scale)
    keys, sc = route_keys(lf, bf, bias_logit)
    ids_x, w_x = route_expected(keys, sc, top_k, scale)
    rule_rows = [int(r) for r in (ids != ids_x).any(-1).nonzero().flatten()]
    ids_t, _ = route_reference(lf, bf, bias_logit, top_k, scale)
    st = torch.sigmoid(lf)
    tkeys = st if bf is None else ((lf + bf) if bias_logit else (st + bf))
    set_k, set_t = ids.sort(-1).values, ids_t.sort(-1).values
    diff_rows = [int(r) for r in (set_k != set_t).any(-1).nonzero().flatten()]
    sig = _ulps(sc, st)
    sig_max = int(sig.max().item()) if sig.numel() else 0
    tol = int(near_ulps) + 2 * min(sig_max, int(sigmoid_ulps_max))
    explained, unexplained = [], []
    for r in diff_rows:
        v = keys[r].sort(descending=True).values
        gap = int(_ulps(v[top_k - 1:top_k], v[top_k:top_k + 1]).item())
        (explained if gap <= tol else unexplained).append(r)

    def describe(r: int) -> str:
        lo, hi = max(0, top_k - 2), top_k + 2
        kk = [float(v) for v in keys[r].sort(descending=True).values[lo:hi].tolist()]
        tk = [float(v) for v in tkeys[r].sort(descending=True).values[lo:hi].tolist()]
        return (f"row {r}: kernel {ids[r].tolist()} rule {ids_x[r].tolist()} torch {ids_t[r].tolist()}; keys at places {lo + 1}-{hi}: "
                f"kernel {kk} torch {tk}")

    return {"rule_rows": rule_rows, "weights_ulp": int(_ulps(w, w_x).max().item()) if w.numel() else 0,
            "torch_diff_rows": diff_rows, "explained_rows": explained, "unexplained_rows": unexplained,
            "sigmoid_bits_differ": int((sig != 0).sum().item()), "sigmoid_ulp_max": sig_max, "sigmoid_ulps_max": int(sigmoid_ulps_max),
            "tie_tol_ulps": tol, "values": int(st.numel()), "ids": ids, "ids_torch": ids_t, "describe": describe}
