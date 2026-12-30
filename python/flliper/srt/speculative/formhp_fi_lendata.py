# SPDX-License-Identifier: Apache-2.0
"""cxx-dauerschleife-1105 §16 (chain_gate, DFlash draft lengths as data): is the loaded FlashInfer prefill kernel the one that takes a plan
made on length BOUNDS?

The draft plans on the bounds (every row = window + block kv entries; for full windows exactly today's plan) and the round's real indptrs
reach the kernel on the device. Stock FlashInfer derives the per-request chunk count from the RUNTIME kv length (``num_kv_chunks =
ceil_div(min(kv_len, ..), kv_chunk_size)``, prefill.cuh) and writes the partial outputs with that stride, while the merge reads them with the
PLAN's merge_indptr: a row shorter than its bound gets wrong attention (measured 05.11. on the 5090: max_abs 0.3-2.9 against a torch
reference). The fLLiper §16 patch takes the planned count (``o_indptr`` span / qo_len): identical for exact plans (bit for bit, all 9 test
sets), exact within bf16 rounding on the bounds.

The C++ engine's self-tests cannot see a wrong kernel (engine and Python round run the same one), so the switch needs both:
* the MARKER: the include tree of the loaded flashinfer carries the patch at exactly its 2 sites (``prefill.cuh``);
* the PROBE: one tiny cuda-graph wrapper of the draft's attention shape on the draft's card -- a plan on the exact lengths and a plan on the
  bounds + the device indptrs of a mixed batch (a full row, a 1-token row, a half row) give the same output within rounding. This also
  catches an AOT / jit-cache module of the same name built without the patch (``is_aot`` wins over the patched source).
Either missing: ``FORMHP-DRAFT-LEN-DATA OFF by=<name>`` and today's chain_gate behaviour (rows shorter than the window stay in Python)."""

from __future__ import annotations

import logging
import pathlib
from typing import Any, Dict, Optional, Tuple

import torch

logger = logging.getLogger(__name__)

MARK = "FORMHP-DRAFT-LEN-DATA"
PATCH_MARKER = "fLLiper §16"
PATCH_SITES = 2
#: the probe's bound on |bounds plan - exact plan| (unpatched: 0.3-2.9; patched: <= 0.008 at bf16, measured 05.11.)
PROBE_TOL = 0.05

_RESULT: Dict[Tuple[Any, ...], Tuple[bool, str]] = {}


def include_dir() -> Optional[pathlib.Path]:
    try:
        from flashinfer.jit import env as jit_env
    except Exception:  # noqa: BLE001
        return None
    return pathlib.Path(jit_env.FLASHINFER_INCLUDE_DIR)


def marker_sites(root: Optional[pathlib.Path] = None) -> int:
    """How many §16 sites the loaded flashinfer's prefill.cuh carries (-1 = no readable header)."""
    root = include_dir() if root is None else root
    if root is None:
        return -1
    p = pathlib.Path(root) / "flashinfer" / "attention" / "prefill.cuh"
    try:
        return p.read_text(errors="replace").count(PATCH_MARKER)
    except OSError:
        return -1


def probe(device: torch.device, num_qo_heads: int, num_kv_heads: int, head_dim: int, q_dtype: torch.dtype, kv_dtype: torch.dtype,
          window: int, block: int, workspace: Optional[torch.Tensor] = None) -> Tuple[bool, str]:
    """(ok, detail): the bounds plan against the exact plan on a mixed batch, through a cuda-graph wrapper like the draft's. ``workspace``:
    the draft backend's float workspace (the probe runs between rounds, stream-ordered; nothing extra on the card), else a 256 MiB one."""
    import flashinfer

    split = int(window) + int(block)
    lens = [int(window), 1, max(1, int(window) // 2 + 3)]
    bs = len(lens)
    g = torch.Generator(device=device)
    g.manual_seed(1105)
    slots = bs * split + 16
    k = torch.randn(slots, 1, num_kv_heads, head_dim, device=device, dtype=torch.float32, generator=g).to(kv_dtype)
    v = torch.randn(slots, 1, num_kv_heads, head_dim, device=device, dtype=torch.float32, generator=g).to(kv_dtype)
    q = torch.randn(bs * block, num_qo_heads, head_dim, device=device, dtype=torch.float32, generator=g).to(q_dtype)
    ws = workspace if isinstance(workspace, torch.Tensor) and workspace.is_cuda else torch.empty(256 << 20, dtype=torch.uint8, device=device)
    qo_buf = torch.zeros(bs + 1, dtype=torch.int32, device=device)
    kv_buf = torch.zeros(bs + 1, dtype=torch.int32, device=device)
    idx_buf = torch.zeros(bs * split, dtype=torch.int32, device=device)
    last_buf = torch.ones(bs, dtype=torch.int32, device=device)
    wr = flashinfer.BatchPrefillWithPagedKVCacheWrapper(ws, "NHD", use_cuda_graph=True, qo_indptr_buf=qo_buf, paged_kv_indptr_buf=kv_buf,
                                                        paged_kv_indices_buf=idx_buf, paged_kv_last_page_len_buf=last_buf)
    qo = torch.arange(bs + 1, dtype=torch.int32) * int(block)
    kv = torch.zeros(bs + 1, dtype=torch.int32)
    kv[1:] = torch.cumsum(torch.tensor([x + int(block) for x in lens], dtype=torch.int32), 0)
    idx = torch.arange(int(kv[-1]), dtype=torch.int32, device=device)
    ones = torch.ones(bs, dtype=torch.int32)

    def plan(qo_h, kv_h, ind):
        wr.plan(qo_h, kv_h, ind, ones, num_qo_heads, num_kv_heads, head_dim, 1, causal=True, q_data_type=q_dtype, kv_data_type=kv_dtype)

    plan(qo, kv, idx)
    exact = wr.run(q, (k, v)).clone()
    kv_b = torch.arange(bs + 1, dtype=torch.int32) * split
    plan(qo, kv_b, torch.arange(int(kv_b[-1]), dtype=torch.int32, device=device))
    qo_buf.copy_(qo.to(device))
    kv_buf.copy_(kv.to(device))
    idx_buf[: int(kv[-1])].copy_(idx)
    bounds = wr.run(q, (k, v))
    d = (bounds.float() - exact.float()).abs()
    rows = [float(d[i * block:(i + 1) * block].max()) for i in range(bs)]
    ok = bool(torch.isfinite(bounds).all()) and max(rows) <= PROBE_TOL
    return ok, f"lens {lens} split {split} max_abs per row {[round(r, 4) for r in rows]} (tolerance {PROBE_TOL})"


def check(device: torch.device, num_qo_heads: int, num_kv_heads: int, head_dim: int, q_dtype: torch.dtype, kv_dtype: torch.dtype,
          window: int, block: int, workspace: Optional[torch.Tensor] = None) -> Tuple[bool, str]:
    """Marker + probe, once per process and shape; logs ON or ``OFF by=<name>``. ``by`` names: fi_unpatched (no / not 2 marker sites),
    fi_probe (the kernel computes the bounds plan wrong: an unpatched AOT / jit-cache module), fi_probe_error (the probe raised)."""
    key = (str(device), int(num_qo_heads), int(num_kv_heads), int(head_dim), str(q_dtype), str(kv_dtype), int(window), int(block))
    got = _RESULT.get(key)
    if got is not None:
        return got
    n = marker_sites()
    if n != PATCH_SITES:
        res = (False, f"fi_unpatched: {n} of {PATCH_SITES} '{PATCH_MARKER}' sites in {include_dir()}/flashinfer/attention/prefill.cuh")
    else:
        try:
            ok, detail = probe(device, num_qo_heads, num_kv_heads, head_dim, q_dtype, kv_dtype, window, block, workspace)
            res = (True, detail) if ok else (False, f"fi_probe: {detail}")
        except Exception as exc:  # noqa: BLE001 -- a probe failure costs the switch, never the round
            res = (False, f"fi_probe_error: {type(exc).__name__}: {str(exc).splitlines()[0] if str(exc) else ''}")
    _RESULT[key] = res
    if res[0]:
        logger.info("%s probe PASS: the loaded FlashInfer prefill takes a plan on the length bounds (%s)", MARK, res[1])
    else:
        logger.error("%s OFF by=%s -- rows shorter than the draft window stay in Python (chain_gate), as before", MARK, res[1])
    return res
