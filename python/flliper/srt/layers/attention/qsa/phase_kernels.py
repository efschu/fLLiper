"""formhp-attnsel-1029: which kernel computes attention in prefill and in decode, per layer type -- and the switch that makes
both phases use the same one.

The default stays what the line runs today; "same"
is an option until that is decided.

What runs today (NF dealignai-NVFP4, Form B, attention on the 5090 host only -- the 3080 peers are Form-A workers that
"attend nothing"):

* QSA full attention (12 layers, top-k 2051 of an fp8 e4m3 pool, page 64):
    - prefill, prefix-free extend -> Triton ``_sparse_gqa_prefill`` over the chunk's OWN bf16 K/V (never rounded to fp8);
    - prefill with a prefix        -> Triton rows kernel ``_sparse_attn_rows_fwd`` over the fp8 pool (in-kernel e4m3 decode);
    - target verify (DFlash round) -> FlashInfer ``trtllm_batch_decode_with_kv_cache`` = xqa on sm120, fp8 pack;
    - plain decode                 -> the Triton rows kernel.
  So prefill and verify differ in kernel, in K/V rounding (bf16 vs fp8 for the first chunk) and in the score scaling (the
  Triton kernels round ``q * scale * log2e`` to bf16 before QK^T; xqa scales the fp32 QK^T). xqa also splits a row over
  ``min(SMs / (rows * kv heads), tiles)`` CTAs, i.e. its summation order changes with the batch.
* QSA indexer: TileLang ``mqa_prefill`` in prefill, TileLang ``mqa_decode`` in decode/verify; both read the same bf16
  compressed keys; top-k = the JIT ``fast_topk`` (k 512) in both, whose output order is the atomic collection order.
* GDN (36 layers): chunked ``chunk_gated_delta_rule`` in prefill, ReplaySSM ``gdn_replayssm_spec_decode`` in verify.
  Not switched here (see ``GDN_NOTE``): the verify kernel needs the spec ring, a recurrent prefill gives no chunk states for
  the radix track and costs several times the chunked one.
* DFlash2 draft (5 layers): one kernel in every phase (FlashInfer paged prefill, TARGET_VERIFY form, fp8 KV); the draft's
  "prefill" materializes K/V without attention.

Switches (env, read once per process):

``FLLIPER_QSA_PREFILL_KERNEL``  auto | rows | xqa
    auto = today. rows = every extend (prefix-free too) through the rows kernel over the fp8 pool, after the chunk's K/V
    were written (the decode's K/V rounding). xqa = every extend through the verify's xqa path (fp8 pack per query row, in
    row chunks of the verify scratch -- no new workspace).
``FLLIPER_QSA_DECODE_KERNEL``   auto | rows | xqa
    auto = today (verify xqa where FlashInfer's trtllm decode exists and DCP is off, plain decode rows). rows / xqa = that
    kernel for verify AND plain decode.
``FLLIPER_QSA_INDEXER_PREFILL_KERNEL``  auto | decode
    decode = the indexer's TileLang decode MQA scores the prefill rows too (per-row page table over the same pool keys).
``FLLIPER_QSA_TOPK_SORTED``     0 | 1
    1 = every top-k row is sorted ascending before expansion, so the attention sums its rows in one canonical order
    (fast_topk's order is the atomic collection order -- not reproducible from run to run).
``FLLIPER_QSA_XQA_NB_SUB_SEQ``  0 | n
    n > 0 pins xqa's CTAs per row (exported as XQA_NB_SUB_SEQ, read by FlashInfer's launcher): the summation order no
    longer depends on how many rows the call carries.
``FLLIPER_ATTN_SAME_KERNEL``    off | decode | prefill   (Sammelschalter)
    decode  = the decode kernel computes the prefill too: QSA prefill := the resolved verify kernel (xqa on sm120), indexer
              prefill := decode MQA, top-k sorted, rows config pinned, xqa sub-sequences pinned (default 4).
    prefill = the prefill kernel computes the decode too, where it can: QSA verify and decode := rows (the prefill-with-prefix
              kernel; the prefix-free kernel reads the chunk's bf16 K/V, which a decode never has, so the prefill side
              becomes rows as well), top-k sorted, rows config pinned.
    A per-type switch left at ``auto`` takes the Sammelschalter's value; an explicit value that contradicts it is a hard
    error at backend init (no silent precedence).
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, replace
from typing import Optional, Tuple

import torch

logger = logging.getLogger(__name__)

PREFILL_CHOICES = ("auto", "rows", "xqa")
DECODE_CHOICES = ("auto", "rows", "xqa")
INDEXER_PREFILL_CHOICES = ("auto", "decode")
SAME_CHOICES = ("off", "decode", "prefill")

#: CTAs per xqa row when the Sammelschalter pins it and FLLIPER_QSA_XQA_NB_SUB_SEQ names none: fixed, so the split -- and with
#: it the summation order -- is the same for 8 verify rows and for a 48-row prefill slice (FlashInfer's own heuristic gives
#: min(170 / (rows * 2), tiles) on the 5090: ~10 at bs1, 1 at bs6).
SAME_XQA_NB_SUB_SEQ = 4

GDN_NOTE = (
    "GDN stays chunk_gated_delta_rule in prefill and ReplaySSM gdn_replayssm_spec_decode in verify: the verify kernel needs "
    "the spec ring (no prefill form), a recurrent prefill yields no 64-token chunk states for the radix track "
    "(_track_mamba_state_extend) and costs ~16-49 ms per GDN layer and 16k chunk against 3.4 ms chunked (computed, see "
    "the formhp-attnsel-1029 report)"
)


def _norm(raw, choices, name: str) -> str:
    value = str(raw if raw is not None else "").strip().lower() or choices[0]
    if value not in choices:
        raise ValueError(f"{name}={raw!r}: must be one of {list(choices)}")
    return value


@dataclass(frozen=True)
class QsaPhaseRequest:
    """The switches as the user set them (validated, not yet resolved)."""

    prefill: str = "auto"
    decode: str = "auto"
    indexer_prefill: str = "auto"
    topk_sorted: bool = False
    xqa_nb_sub_seq: int = 0
    same: str = "off"


def request_from_env() -> QsaPhaseRequest:
    from flliper.srt.environ import envs

    field = envs.FLLIPER_QSA_XQA_NB_SUB_SEQ
    nb = int(field.get())
    if nb < 0:
        raise ValueError(f"FLLIPER_QSA_XQA_NB_SUB_SEQ={nb}: must be >= 0 (0 = FlashInfer's heuristic)")
    if nb == 0 and not field.is_set():
        # formhp-determ-1101 (a): unset defaults to the FIXED split SAME_XQA_NB_SUB_SEQ, so a row's summation order no
        # longer depends on how many rows the call carries (see the constant's comment). The sammelschalter already ships
        # this exact value, so its cost is the known cost of the same-on form; bs1 pays a little parallelism (~10 -> 4
        # sub-CTAs per row inside the ~35 us attn segment), bs6 gains a little (heuristic ~1 -> 4). An explicit 0 keeps
        # FlashInfer's heuristic for A/B.
        nb = SAME_XQA_NB_SUB_SEQ
    return QsaPhaseRequest(
        prefill=_norm(envs.FLLIPER_QSA_PREFILL_KERNEL.get(), PREFILL_CHOICES, "FLLIPER_QSA_PREFILL_KERNEL"),
        decode=_norm(envs.FLLIPER_QSA_DECODE_KERNEL.get(), DECODE_CHOICES, "FLLIPER_QSA_DECODE_KERNEL"),
        indexer_prefill=_norm(
            envs.FLLIPER_QSA_INDEXER_PREFILL_KERNEL.get(), INDEXER_PREFILL_CHOICES, "FLLIPER_QSA_INDEXER_PREFILL_KERNEL"
        ),
        topk_sorted=bool(envs.FLLIPER_QSA_TOPK_SORTED.get()),
        xqa_nb_sub_seq=nb,
        same=_norm(envs.FLLIPER_ATTN_SAME_KERNEL.get(), SAME_CHOICES, "FLLIPER_ATTN_SAME_KERNEL"),
    )


@dataclass(frozen=True)
class QsaPhasePlan:
    """Resolved kernels. ``prefill_free`` / ``prefill_prefix``: 'prefill' (Triton prefix-free kernel, chunk bf16 K/V), 'rows',
    'xqa', 'ck' (Triton chunk kernel over gathered K/V, rows path off); ``verify`` / ``decode``: 'xqa', 'rows', 'fa' (packed
    FA varlen fallback)."""

    prefill_free: str
    prefill_prefix: str
    verify: str
    decode: str
    indexer_prefill: str  # 'prefill' (TileLang mqa_prefill) | 'decode' (TileLang mqa_decode)
    topk_sorted: bool
    pin_rows: bool
    xqa_nb_sub_seq: int
    same: str

    def describe(self) -> str:
        return (
            f"qsa prefill(prefix-free)={self.prefill_free} prefill(prefix)={self.prefill_prefix} verify={self.verify} "
            f"decode={self.decode} | indexer prefill={'mqa_decode' if self.indexer_prefill == 'decode' else 'mqa_prefill'} "
            f"decode=mqa_decode topk_sorted={int(self.topk_sorted)} | rows_pin={int(self.pin_rows)} "
            f"xqa_nb_sub_seq={self.xqa_nb_sub_seq or 'heuristic'} | same={self.same}"
        )


def _today(xqa_available: bool, rows_armed: bool, dcp_size: int, fa_available: bool) -> QsaPhasePlan:
    """The line's routing before this change (qwen_sparse_attn_backend: _forward_extend_impl, forward_decode,
    _forward_paged_attention, _speculative_rows_route)."""
    prefix = "rows" if (dcp_size > 1 or rows_armed) else "ck"
    if xqa_available and dcp_size <= 1:
        verify = "xqa"
    elif dcp_size > 1 or rows_armed or not fa_available:
        verify = "rows"
    else:
        verify = "fa"
    if dcp_size <= 1 and rows_armed:
        decode = "rows"
    else:
        decode = verify
    return QsaPhasePlan(
        prefill_free="prefill",
        prefill_prefix=prefix,
        verify=verify,
        decode=decode,
        indexer_prefill="prefill",
        topk_sorted=False,
        pin_rows=False,
        xqa_nb_sub_seq=0,
        same="off",
    )


def resolve_plan(
    req: QsaPhaseRequest,
    *,
    xqa_available: bool,
    rows_armed: bool,
    dcp_size: int,
    fa_available: bool,
) -> QsaPhasePlan:
    """Resolve the switches against what this rank can run. Raises ValueError for a contradiction or an impossible kernel."""
    plan = _today(xqa_available, rows_armed, dcp_size, fa_available)
    xqa_ok = bool(xqa_available and dcp_size <= 1)

    def need_xqa(who: str):
        if not xqa_ok:
            raise ValueError(
                f"{who}=xqa: FlashInfer's trtllm/xqa decode is not available on this rank "
                f"(needs sm100/sm120 with flashinfer.decode.trtllm_batch_decode_with_kv_cache, and DCP off; dcp_size={dcp_size})"
            )

    prefill, decode, indexer = req.prefill, req.decode, req.indexer_prefill
    if req.same == "decode":
        # the decode kernel the server actually runs per round is the verify kernel (DFlash); plain decode follows it
        same_kernel = decode if decode != "auto" else plan.verify
        if same_kernel == "fa":
            raise ValueError(
                "FLLIPER_ATTN_SAME_KERNEL=decode: the decode kernel resolves to the packed FA varlen fallback, which has no "
                "prefill form here; set FLLIPER_QSA_DECODE_KERNEL=rows or xqa"
            )
        if prefill not in ("auto", same_kernel):
            raise ValueError(
                f"FLLIPER_ATTN_SAME_KERNEL=decode wants the decode kernel ({same_kernel}) in prefill, but "
                f"FLLIPER_QSA_PREFILL_KERNEL={prefill}"
            )
        prefill = decode = same_kernel
        if indexer not in ("auto", "decode"):
            raise ValueError(f"FLLIPER_ATTN_SAME_KERNEL=decode contradicts FLLIPER_QSA_INDEXER_PREFILL_KERNEL={indexer}")
        indexer = "decode"
    elif req.same == "prefill":
        for name, value in (("FLLIPER_QSA_PREFILL_KERNEL", prefill), ("FLLIPER_QSA_DECODE_KERNEL", decode)):
            if value not in ("auto", "rows"):
                raise ValueError(
                    f"FLLIPER_ATTN_SAME_KERNEL=prefill puts the prefill-with-prefix kernel (rows) into both phases, but "
                    f"{name}={value}"
                )
        if indexer == "decode":
            raise ValueError(
                "FLLIPER_ATTN_SAME_KERNEL=prefill keeps the indexer's prefill MQA, but FLLIPER_QSA_INDEXER_PREFILL_KERNEL=decode "
                "(the prefill MQA has no graph-capturable decode form: it gathers the keys through host-side lengths)"
            )
        prefill = decode = "rows"

    if prefill == "xqa":
        need_xqa("FLLIPER_QSA_PREFILL_KERNEL")
        plan = replace(plan, prefill_free="xqa", prefill_prefix="xqa")
    elif prefill == "rows":
        plan = replace(plan, prefill_free="rows", prefill_prefix="rows")
    if decode == "xqa":
        need_xqa("FLLIPER_QSA_DECODE_KERNEL")
        plan = replace(plan, verify="xqa", decode="xqa")
    elif decode == "rows":
        plan = replace(plan, verify="rows", decode="rows")

    same_on = req.same != "off"
    nb = req.xqa_nb_sub_seq
    if same_on and nb == 0 and "xqa" in (plan.prefill_prefix, plan.verify):
        nb = SAME_XQA_NB_SUB_SEQ
    return replace(
        plan,
        indexer_prefill="decode" if indexer == "decode" else "prefill",
        topk_sorted=bool(req.topk_sorted or same_on),
        pin_rows=same_on,
        xqa_nb_sub_seq=nb,
        same=req.same,
    )


def worker_request(req: QsaPhaseRequest) -> QsaPhaseRequest:
    """The request on a rank that never attends (Form-A worker) and has no xqa: explicit xqa becomes rows (the process-wide
    parts -- top-k order, indexer, pins -- stay as asked)."""
    return replace(
        req,
        prefill="rows" if req.prefill == "xqa" else req.prefill,
        decode="rows" if req.decode == "xqa" else req.decode,
    )


def streamed_request(req: QsaPhaseRequest) -> QsaPhaseRequest:
    """formhp-xqastream-1102: the request on a rank whose KV pool is STREAMED (FORMHP-KVSTREAM). The verify / decode xqa route packs the resident
    arena through the layer's residency map after a resolve (QwenSparseAttnBackend._kvs_resolve_for_pack), so xqa stays where the card has it; a
    prefill on a streamed pool never takes the plan's kernel (the chunk's own K/V or the staged prefix), so an explicit prefill xqa becomes rows.
    The process-wide parts (top-k order, indexer, pins, the fixed xqa split of formhp-determ-1101) stay as asked."""
    return replace(req, prefill="rows" if req.prefill == "xqa" else req.prefill)


def default_plan() -> QsaPhasePlan:
    """Today's routing on an xqa-capable host rank (used by backends built without __init__, e.g. unit-test doubles)."""
    return _today(True, True, 1, False)


# ----------------------------------------------------------------------------------------------------------------------
# process-wide state the indexer and the rows launcher read (the backend resolves once per process and installs it)

_INSTALLED = {"plan": None}


def install_plan(plan: QsaPhasePlan) -> None:
    _INSTALLED["plan"] = plan
    if plan.xqa_nb_sub_seq > 0:
        have = os.environ.get("XQA_NB_SUB_SEQ")
        if have is not None and have.strip() != str(plan.xqa_nb_sub_seq):
            raise ValueError(
                f"XQA_NB_SUB_SEQ={have!r} is already exported and differs from the plan's {plan.xqa_nb_sub_seq} "
                "(FLLIPER_QSA_XQA_NB_SUB_SEQ / FLLIPER_ATTN_SAME_KERNEL); set one of them"
            )
        # FlashInfer's xqa launcher reads it with getenv at every launch; set before any capture so the graphs bake it
        os.environ["XQA_NB_SUB_SEQ"] = str(plan.xqa_nb_sub_seq)


def installed_plan() -> Optional[QsaPhasePlan]:
    return _INSTALLED["plan"]


def process_wide(plan: QsaPhasePlan) -> tuple:
    """The parts of a plan that act process-wide (indexer, top-k order, rows pin, xqa split); the kernel routing itself is
    per backend."""
    return (plan.indexer_prefill, plan.topk_sorted, plan.pin_rows, plan.xqa_nb_sub_seq, plan.same)


def topk_sorted() -> bool:
    """Whether the indexer sorts every top-k row (the installed plan, else the env request)."""
    plan = _INSTALLED["plan"]
    if plan is not None:
        return bool(plan.topk_sorted)
    req = request_from_env()
    return bool(req.topk_sorted or req.same != "off")


def indexer_prefill_kernel() -> str:
    """'prefill' (TileLang mqa_prefill, today) or 'decode' (the decode MQA scores the prefill rows)."""
    plan = _INSTALLED["plan"]
    if plan is not None:
        return plan.indexer_prefill
    req = request_from_env()
    return "decode" if (req.indexer_prefill == "decode" or req.same == "decode") else "prefill"


def sort_block_indices(block_indices: torch.Tensor, row_chunk: int = 2048) -> torch.Tensor:
    """Each row ascending with the -1 lanes last, in row slices of ``row_chunk`` (the sort's int64 index transient stays
    ``row_chunk * K * 16`` bytes: 16 MiB at K 512). Pure device ops, capturable."""
    if block_indices.numel() == 0:
        return block_indices
    big = torch.iinfo(torch.int32).max
    out = torch.empty_like(block_indices)
    rows = block_indices.shape[0]
    for start in range(0, rows, max(1, int(row_chunk))):
        part = block_indices[start : start + row_chunk]
        key = torch.where(part >= 0, part.to(torch.int32), torch.full_like(part, big, dtype=torch.int32))
        sorted_key, _ = torch.sort(key, dim=-1)
        out[start : start + row_chunk] = torch.where(
            sorted_key == big, torch.full_like(sorted_key, -1), sorted_key
        ).to(block_indices.dtype)
    return out


def xqa_available_here(device, dcp_size: int) -> Tuple[bool, str]:
    """(available, why) for FlashInfer's trtllm/xqa sparse decode on ``device``."""
    if dcp_size > 1:
        return False, f"dcp_size={dcp_size}"
    if device is None or torch.device(device).type != "cuda" or not torch.cuda.is_available():
        return False, "no CUDA device"
    from flliper.srt.layers.attention.qwen_sparse_attn_backend import _resolve_trtllm_sparse_decode

    if _resolve_trtllm_sparse_decode() is None:
        return False, "flashinfer trtllm decode unavailable or arch not sm100/sm120"
    return True, ""


__all__ = [
    "GDN_NOTE",
    "QsaPhasePlan",
    "QsaPhaseRequest",
    "SAME_XQA_NB_SUB_SEQ",
    "default_plan",
    "indexer_prefill_kernel",
    "install_plan",
    "installed_plan",
    "request_from_env",
    "resolve_plan",
    "sort_block_indices",
    "topk_sorted",
    "xqa_available_here",
]
