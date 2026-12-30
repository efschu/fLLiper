"""Sparse-attention backend for Qwen4-Exp models with an indexer.

The backend is installed as the full-attention side of Qwen4-Exp's hybrid backend;
linear-attention layers continue to use GDN.
"""

from __future__ import annotations

import logging
import math
import os
from copy import copy
from functools import lru_cache
from types import SimpleNamespace as types_namespace
from typing import Dict, Optional, Tuple

import msgspec
import time

import torch
import torch.nn.functional as F

from flliper.srt.formhp_denseclock import dense_mark
from flliper.srt.layers.attention.base_attn_backend import AttentionBackend
from flliper.srt.layers.attention.qsa.config import (
    is_qwen_qsa,
    parse_qsa_profile,
)
from flliper.srt.layers.attention.qsa.kernel import qsa_sparse_attention
from flliper.srt.layers.attention.qsa.metadata import (
    QSAIndexerMetadata,
    build_group_ring_slots,
    build_pending_ring_slots,
    build_rope_position_matrix,
    compressed_decode_view,
    qsa_ring_depth,
    qsa_ring_depth_for,
)
from flliper.srt.layers.attention.qsa import verify_direct as _verify_direct
from flliper.srt.layers.attention.qsa.sparse_attn import (
    sparse_attn_rows_triton,
    qwen_sparse_fa2_cu_seqlens_triton,
    qwen_sparse_kv_extraction_compact_triton,
    qwen_sparse_valid_counts_triton,
    sparse_gqa_fwd_interface_triton,
    sparse_gqa_fwd_interface_triton_ck,
)
from flliper.srt.model_executor.forward_batch_info import ForwardMode

logger = logging.getLogger(__name__)


def _host_ints(v, n: int):
    """The first ``n`` entries of a host length vector as ints; None when the
    batch carries none (or a device tensor, which would cost a sync)."""
    if v is None:
        return None
    if isinstance(v, torch.Tensor):
        if v.device.type != "cpu":
            return None
        v = v.tolist()
    try:
        out = [int(x) for x in list(v)[:n]]
    except (TypeError, ValueError):
        return None
    return out if len(out) == n else None


_QSA_LENS_SAID = [0]


def qsa_forward_lens(forward_batch) -> Optional[list]:
    """formhp-qsalens-1102 (230z4-6, gpucore.717/.726/.833: ``_sparse_gqa_chunk_prefill`` top-k position >= n, Xid 13; 9009426a4 masks it in the
    kernel and the newest rows were then MISSING from the attention): the extend path reads each sequence's length ``n`` from the HOST mirror
    (``forward_batch.seq_lens_cpu``: the staged K/V rows, ``req_to_token[row, :n]``, the kernel's ``cu_seqlens_k``, the metadata's
    ``max_length``) while the indexer selects positions below the DEVICE ``seq_lens``. Beside a side read (``_side_read_guard``) the two can
    differ (same class as FI-PLAN-INDPTR / the 230v relay), so there every row takes ``max(host, device)``, read back once per forward and cached
    on the forward batch (one sync, only beside a side read; never in a capture). Elsewhere the host list, unchanged. A difference is NAMED
    (row, both, rid): ``FORMHP-QSA-LENS``. FLLIPER_FLASHINFER_KV_INDICES_FIT=0 (the shared Notaus) = the host list as before."""
    host = getattr(forward_batch, "seq_lens_cpu", None)
    if host is None:
        return None
    lens = [int(x) for x in host.tolist()] if isinstance(host, torch.Tensor) else [int(x) for x in host]
    cached = getattr(forward_batch, "_qsa_lens_checked", None)
    if cached is not None and len(cached) == len(lens):
        return cached
    try:
        from flliper.srt.layers.attention.flashinfer_backend import _kv_indices_fit_on, _side_read_guard

        live = _kv_indices_fit_on() and _side_read_guard()
    except Exception:  # noqa: BLE001 -- no backend module: the host list
        live = False
    if not live:
        return lens
    try:
        if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
            return lens
        dev = getattr(forward_batch, "seq_lens", None)
        if dev is None or int(dev.numel()) < len(lens):
            return lens
        dev_l = [int(x) for x in dev[: len(lens)].to("cpu").tolist()]
    except Exception:  # noqa: BLE001 -- unreadable: the host list
        return lens
    # Condition on qsalens: max(host, device) is only right when the device length never counts positions that are RESERVED but not written
    # (the chained next-round draft / kv_reserve-ahead keep their lengths in ``kv_allocated_len`` / ``nxt_kv_lens``, never in ``seq_lens``: an extend's
    # ``seq_lens`` IS prefix + extend, written by this very forward before the attention reads; a decode tail's is the committed length + 1, its token
    # written the same way). The check that pins it: a device length larger than the host's must end on a position whose req_to_token slot is ALLOCATED
    # (``req_to_token[row, device - 1] != 0``; 0 = the padded dummy slot = nothing there) -- else that row keeps the host length, named. (It cannot see
    # an allocated-but-unwritten slot: that part rests on the construction above.)
    out = list(lens)
    unallocated = []
    r2t = getattr(getattr(forward_batch, "req_to_token_pool", None), "req_to_token", None)
    pool_idx = getattr(forward_batch, "req_pool_indices", None)
    for i, (a, b) in enumerate(zip(lens, dev_l)):
        if b <= a:
            continue
        try:
            ok = r2t is not None and pool_idx is not None and b - 1 < int(r2t.shape[1]) and int(r2t[int(pool_idx[i]), b - 1]) != 0
        except Exception:  # noqa: BLE001 -- unreadable: the host length stays
            ok = False
        if ok:
            out[i] = b
        else:
            unallocated.append((i, a, b))
    if unallocated:
        logger.warning(
            "FORMHP-QSA-LENS the device seq_lens counts a position with NO allocated slot -- rows (row, host, device) %s: those rows keep the host "
            "length (the device length is not trusted beyond the allocation)", unallocated[:4],
        )
    bad = [(i, a, b) for i, (a, b) in enumerate(zip(lens, dev_l)) if a != b]
    if bad:
        _QSA_LENS_SAID[0] += 1
        if _QSA_LENS_SAID[0] <= 8:
            rids = [str(x)[:12] for x in (getattr(forward_batch, "rids", None) or ())]
            logger.warning(
                "FORMHP-QSA-LENS beside a side read the host seq_lens_cpu differs from the device seq_lens -- rows (row, host, device) %s, rids %s: the "
                "extend takes max(host, device) per row, the newest rows stay in the attention (n=%d)", bad[:4], rids[:4], _QSA_LENS_SAID[0],
            )
    try:
        forward_batch._qsa_lens_checked = out
    except Exception:  # noqa: BLE001 -- a frozen stand-in: no cache
        pass
    return out


def qsa_prefix_grain_violations(forward_batch, ratio: int, n: int):
    """K11: the rows whose extend prefix is not a multiple of the QSA compress
    ratio, read from the HOST lengths only (no device sync). Same arithmetic
    as the device write plan: ``prefix = max(seq_len - extend_len, 0)``; the
    scheduler's ``extend_prefix_lens_cpu`` when the pair is missing. Returns
    ``[(row, prefix), ...]``; empty when aligned or when no host lengths exist."""
    r = int(ratio)
    if r <= 1 or n <= 0:
        return []
    seq = _host_ints(getattr(forward_batch, "seq_lens_cpu", None), n)
    ext = _host_ints(getattr(forward_batch, "extend_seq_lens_cpu", None), n)
    if seq is not None and ext is not None:
        prefixes = [max(s - e, 0) for s, e in zip(seq, ext)]
    else:
        prefixes = _host_ints(getattr(forward_batch, "extend_prefix_lens_cpu", None), n)
        if prefixes is None:
            return []
    # S37: the decode TAIL rows of a MIXED forward are decode steps (ring members, qsa_mixed_tail_*), not extends
    tails = qsa_mixed_tail_rows_host(forward_batch, n)
    return [(i, p) for i, p in enumerate(prefixes) if p % r and not (tails and tails[i])]


def _qsa_is_mixed(forward_batch) -> bool:
    mode = getattr(forward_batch, "forward_mode", None)
    try:
        return bool(mode is not None and mode.is_mixed())
    except Exception:  # noqa: BLE001 - a stand-in without the predicate is no mixed forward
        return False


def qsa_mixed_tail_rows_host(forward_batch, n: int):
    """S37 (rc10 D-TP1, QSA-PREFIX-GRAIN after the first ``MIXED-D mixed``): the 1-token rows of a MIXED
    forward, from the HOST extend lengths -- the running decodes ``mix_with_running`` appended as 1-token extends
    (``extend_lens += [1] * running_bs``) and a 1-token short prefill, for which the decode treatment is the same
    (aligned prefix: the token is a pending-tail token either way, no group closes). None outside a MIXED forward
    or without host lengths."""
    if not _qsa_is_mixed(forward_batch):
        return None
    ext = _host_ints(getattr(forward_batch, "extend_seq_lens_cpu", None), n)
    if ext is None:
        return None
    return [e == 1 for e in ext]


def qsa_mixed_tail_mask(forward_batch, extend_lens: torch.Tensor):
    """S37: the device twin of :func:`qsa_mixed_tail_rows_host` (no sync); None outside a MIXED forward."""
    if not _qsa_is_mixed(forward_batch):
        return None
    return extend_lens.long() == 1


def qsa_check_prefix_grain(forward_batch, ratio: int, n: int) -> None:
    """K11 named stop BEFORE the write-plan kernels: an extend whose prefix
    splits a compressed group raises here with the rid instead of reaching the
    text-less device assert that killed NF h16p PP0 (15.10.)."""
    bad = qsa_prefix_grain_violations(forward_batch, ratio, n)
    if not bad:
        return
    rids = getattr(forward_batch, "rids", None) or []
    row, prefix = bad[0]
    rid = rids[row] if row < len(rids) else "?"
    raise RuntimeError(
        f"QSA-PREFIX-GRAIN rid={rid} prefix={prefix} ratio={int(ratio)} "
        f"row={row} rows_bad={len(bad)}: an extend prefix splits a compressed "
        "group -- the chunk before it ended off the grain (K11; the producer is "
        "the scheduler's chunk end, PrefillAdder._pdflip_floor_chunk_to_grain)"
    )


_TRTLLM_SPARSE_PAGE_SIZE = 64


@lru_cache(maxsize=1)
def _resolve_trtllm_sparse_decode():
    """FlashInfer paged decode for the post-gather sparse attention;
    the FA4 varlen fallback runs a prefill-shaped kernel at decode row counts."""
    from flliper.srt.utils import is_sm100_supported, is_sm120

    # This path is numerically validated on SM100 and SM120. Do not widen it
    # to every SM12x device: it silently corrupts long-context decode on
    # SM121/GB10.
    if not (is_sm100_supported() or is_sm120()):
        return None
    try:
        from flashinfer.decode import trtllm_batch_decode_with_kv_cache
    except ImportError:
        return None
    return trtllm_batch_decode_with_kv_cache


# formhp-xqafp8-1028: on an xqa arch (FlashInfer's ``auto`` takes ``xqa`` for sm_120, ``trtllm-gen`` only for sm_10x) the decode
# reads an FP8 e4m3 cache with a bf16 query itself (``kv_scale = bmm2_scale * o_scale`` = 1.0; e4m3 -> bf16 is exact). The
# bf16 pack dequantized every selected row on the way in: per verify row and layer 1 MB fp8 read + 4 MB bf16 written + 4 MB read
# (formb154 bs6, 48 rows: ~432 MB, 266-279 us a full-attention layer, linear in the rows from 16 rows on). The fp8 pack is a
# byte copy (1 + 1 + 1 MB). One self-test per (q heads, kv heads, head dim, top-k, q dtype) and process decides it.
_XQA_FP8_STATE: Dict[Tuple, dict] = {}
_XQA_FP8_REL_MAX = 0.02
_XQA_FP8_REL_MEAN = 0.005


def _xqa_arch_major(device) -> int:
    """Compute-capability major of ``device`` (0 off CUDA)."""
    if device is None or torch.device(device).type != "cuda":
        return 0
    return int(torch.cuda.get_device_capability(device)[0])


def _capturing() -> bool:
    try:
        return bool(torch.cuda.is_current_stream_capturing())
    except Exception:  # noqa: BLE001 -- no CUDA: never capturing
        return False


def _xqa_fp8_pack_wanted(k_dtype: torch.dtype, arch_major: int) -> bool:
    """The fp8 pack is asked for: switch on, an FP8 e4m3 pool, and the decode is xqa (sm_12x; sm_10x runs trtllm-gen)."""
    from flliper.srt.environ import envs

    return bool(envs.FLLIPER_QSA_XQA_FP8_PACK.get()) and k_dtype == torch.float8_e4m3fn and int(arch_major) == 12


def _trtllm_sparse_pack_decode(
    q, k_buffer, v_buffer, req_to_token, req_rows, topk_indices, sequence_lens, valid_counts, cu_strided, block_tables,
    packed_k, packed_v, scaling, page, stride, workspace, trtllm_decode, page_table=None, page_shift=0, kv_int8=None,
):
    """Gather the selected rows into the page-aligned scratch (its dtype decides: the query dtype dequantizes an FP8 pool,
    an fp8 scratch copies its bytes) and run the paged decode over it. ``page_table`` / ``page_shift`` (formhp-xqastream-1102): a streamed
    pool's residency map -- ``k_buffer`` / ``v_buffer`` are its arena, read through the map."""
    batch, topk = topk_indices.shape
    qwen_sparse_valid_counts_triton(sequence_lens, topk_indices, valid_counts, batch, topk)
    qwen_sparse_kv_extraction_compact_triton(
        k_buffer,
        v_buffer,
        req_to_token,
        req_rows,
        topk_indices,
        sequence_lens,
        cu_strided,
        packed_k,
        packed_v,
        batch,
        topk,
        zero_fill_cols=stride,
        page_table=page_table,
        page_shift=page_shift,
        **({} if kv_int8 is None else {"kv_int8": kv_int8}),  # formhp-kvint8-1102: the packed int8 pool is dequantised into the 16-bit scratch
    )
    num_kv_heads = k_buffer.shape[1] if kv_int8 is None else int(kv_int8.kv_heads)
    head_dim = k_buffer.shape[2] if kv_int8 is None else int(kv_int8.head_dim)
    kc = packed_k[: batch * stride].view(-1, page, num_kv_heads, head_dim).permute(0, 2, 1, 3)
    vc = packed_v[: batch * stride].view(-1, page, num_kv_heads, head_dim).permute(0, 2, 1, 3)
    return trtllm_decode(
        query=q.contiguous(),
        kv_cache=(kc, vc),
        workspace_buffer=workspace,
        block_tables=block_tables,
        seq_lens=valid_counts,
        max_seq_len=stride,
        bmm1_scale=scaling,
        bmm2_scale=1.0,
    )


_QSA_ROWS_COMPACT = {"on": None}


_QSA_ROWS_FUSED = {"on": None}


def _qsa_rows_fused_on() -> bool:
    """FLLIPER_QSA_ROWS_FUSED (default 1): graph-path rows resolve + owner
    compaction in one Triton launch (qsa/rows_resolve.py); 0 = the torch
    chain + compact_owned_rows (the fn8ab form)."""
    if _QSA_ROWS_FUSED["on"] is None:
        _QSA_ROWS_FUSED["on"] = os.environ.get("FLLIPER_QSA_ROWS_FUSED", "1").strip().lower() not in ("0", "false", "off", "")
    return _QSA_ROWS_FUSED["on"]


def _qsa_rows_fused_route(metadata, topk_indices, req_to_token, eager: bool) -> bool:
    """Whether _rows_and_counts resolves through the fused Triton launch
    (qsa/rows_resolve.py): always on the graph path (Task #53), and on an
    EAGER forward only with FLLIPER_PDFLIP_QSA_ROWS_FUSED_EAGER (fnFL2 H65).

    H65: the eager torch chain (_logical_to_physical -> _local_rows) of a
    16k P prefix chunk holds, per full-attention layer, the int64 copy of the
    [16384, 2051] top-k (269 MB), the gathered slots, a full_like and the
    where result (134 MB each) plus the masks -- ~0.57 GB of transient above
    the 134-MB rows it returns; the fused kernel writes the rows (and the
    counts) directly. Same rows for the valid-first top-k QSA hands over;
    the counts bound the kernel loop, whose trailing all -1 blocks were exact
    no-ops -- the attention output is bit-identical."""
    return bool(
        _qsa_rows_fused_on()
        and (getattr(metadata, "is_cuda_graph", False) or eager)
        and topk_indices.is_cuda
        and req_to_token is not None
        and metadata.row_req_pool_indices is not None
    )


def _qsa_rows_compact_on() -> bool:
    """FLLIPER_QSA_ROWS_COMPACT (default 1): under DCP, bound every query's
    sparse-attention loop to the rows this rank owns instead of masking the
    foreign lanes (Task #42)."""
    if _QSA_ROWS_COMPACT["on"] is None:
        import os

        _QSA_ROWS_COMPACT["on"] = str(os.environ.get("FLLIPER_QSA_ROWS_COMPACT", "1")).strip() not in ("", "0")
    return bool(_QSA_ROWS_COMPACT["on"])


@lru_cache(maxsize=1)
def _qsa_rows_path_armed() -> bool:
    """fn5e 2026-09-16 (PP=3, a 3080 stage): the packed varlen fallback of
    the paged decode path is FA4 cute on this venv (no FA2), and cute's MLIR
    refused to build on sm86 ('Operation creation failed', pack_gqa).  The
    DCP rows kernel (WP3b) already handles dcp_size <= 1 (rows = slots) and
    is the proven decode path of the TP=3 boots, so it is the default on
    every rank; FLLIPER_QSA_ROWS_PATH=0 restores the paged FA path."""
    import os
    return os.environ.get("FLLIPER_QSA_ROWS_PATH", "1") != "0"


def _rows_pin_text() -> str:
    from flliper.srt.layers.attention.qsa.sparse_attn import rows_config_pin

    cfg = rows_config_pin()
    return "off (table by row count)" if cfg is None else "%d/%d/%d for every row count" % tuple(cfg)


_QSA_DENSE_CHECK_LOGS = [0]


def _qsa_dense_check_mode() -> str:
    """fn5i 2026-09-19: FLLIPER_QSA_DENSE_CHECK=1 compares every single-request,
    prefix-free extend (target prefill AND the draft's extend after prefill)
    against a dense causal reference over the same q/k/v and logs the
    deviation; =subst additionally returns the reference (the draft extend
    then runs on exact attention, so SPEC-TF tells whether the rest of the
    draft forward is sound)."""
    import os

    value = os.environ.get("FLLIPER_QSA_DENSE_CHECK", "").strip().lower()
    if value in ("", "0", "off", "false"):
        return ""
    if value in ("subst", "subst_global"):
        return value
    return "check"


def _qsa_global_kv_map(
    head_offset: int, local_heads: int, total_heads: int, total_kv_heads: int
) -> torch.Tensor:
    """kv head index of every LOCAL q head under the model's GLOBAL GQA
    grouping: global q head h belongs to kv head ``h // (H // KV)``. Under the
    REPLICATED-KV geometry (kv < tp) a rank holds ALL kv heads but only a
    slice of the q heads, so the kernels' local grouping
    ``q_local // (hq_local // hkv)`` names the wrong kv head for every rank
    whose slice does not start at a kv-group boundary AND span whole groups
    (fn5i 19.09.: rank 0 = heads 0..11 = all of kv group 0, kernel pairs
    heads 6..11 with kv head 1)."""
    if total_heads % total_kv_heads:
        raise ValueError(f"heads {total_heads} not a multiple of kv heads {total_kv_heads}")
    group = total_heads // total_kv_heads
    return (torch.arange(local_heads) + int(head_offset)) // group


def _qsa_dense_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    scaling: float,
    kv_map: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Dense causal GQA attention in fp32 over one prefix-free sequence.

    ``q`` [n, hq, d], ``k``/``v`` [n, hkv, d]. Without ``kv_map`` kv head j
    serves q heads ``j*g .. (j+1)*g-1`` with ``g = hq // hkv`` (the sparse
    kernels' LOCAL grouping); with ``kv_map`` ([hq] kv index per q head) the
    given assignment is used (see _qsa_global_kv_map). Returns [n, hq*d] in
    q's dtype."""
    n, hq, d = q.shape
    hkv = k.shape[1]
    qf = q.float().transpose(0, 1)
    if kv_map is None:
        if hq % hkv:
            raise ValueError(f"q heads {hq} not a multiple of kv heads {hkv}")
        g = hq // hkv
        kf = k[:n].float().transpose(0, 1).repeat_interleave(g, 0)
        vf = v[:n].float().transpose(0, 1).repeat_interleave(g, 0)
    else:
        idx = kv_map.to(device=q.device, dtype=torch.long)
        kf = k[:n].float().transpose(0, 1).index_select(0, idx)
        vf = v[:n].float().transpose(0, 1).index_select(0, idx)
    scores = torch.matmul(qf, kf.transpose(1, 2)) * float(scaling)
    causal = torch.ones(n, n, dtype=torch.bool, device=q.device).tril()
    scores = scores.masked_fill(~causal, float("-inf"))
    probs = torch.softmax(scores, dim=-1)
    out = torch.matmul(probs, vf)
    return out.transpose(0, 1).reshape(n, hq * d).to(q.dtype)


def _qsa_dense_check_eligible(forward_batch, rows: int, k: torch.Tensor) -> bool:
    seq_lens = getattr(forward_batch, "seq_lens_cpu", None)
    ext_lens = getattr(forward_batch, "extend_seq_lens_cpu", None)
    if seq_lens is None or ext_lens is None or len(seq_lens) != 1 or len(ext_lens) != 1:
        return False
    if int(seq_lens[0]) != int(ext_lens[0]) or int(ext_lens[0]) != rows:
        return False
    return k.dim() == 3 and k.shape[0] >= rows and 1 < rows <= 2048


def _speculative_rows_route(
    dcp_size: int, rows_armed: bool, q_is_cuda: bool, fa_available: bool
) -> bool:
    """Whether a speculative-paged forward (target verify / draft extend)
    takes the WP3b rows kernel: always under DCP, on every CUDA rank while the
    rows path is armed (FLLIPER_QSA_ROWS_PATH, default on -- the same rule as
    the decode path since fn5e), and whenever no FA varlen kernel exists."""
    return bool(dcp_size > 1 or (rows_armed and q_is_cuda) or not fa_available)


def _resolve_flash_attn_varlen_func_or_none():
    try:
        return _resolve_flash_attn_varlen_func()
    except (ImportError, AttributeError):
        return None


def _resolve_flash_attn_varlen_func():
    from flliper.srt.utils import is_sm121

    if is_sm121():
        from flliper.kernels.ops.attention import (
            qwen38_qsa_sm121_varlen,
        )

        return qwen38_qsa_sm121_varlen
    try:
        from flash_attn import flash_attn_varlen_func

        return flash_attn_varlen_func
    except ImportError:
        pass
    try:
        from flash_attn.cute.interface import flash_attn_varlen_func as cute_varlen_func

        def flash_attn_varlen_func(*args, **kwargs):
            output = cute_varlen_func(*args, **kwargs)
            # The cute interface returns (out, lse); lse is None here.
            return output[0] if isinstance(output, tuple) else output

        return flash_attn_varlen_func
    except (ImportError, AttributeError) as exc:
        # AttributeError: an FA4 build that does not match the installed CuTe DSL (e.g. FA4 b15 with
        # cutlass-dsl 4.7.1) fails inside its own import; treat it like a missing FA4.
        raise ImportError(
            "QSA decode requires flash_attn (FA2) or flash-attn-4 "
            "(FA4 cute) for its packed varlen fallback."
        ) from exc


def _req_slots_host(forward_batch) -> list:
    """formhp-pf2b-nosync2-1124 (113): the batch's request slots as a host list. A PF2b stage forward carries them on the host
    (formhp_pf2b_meta.REQ_SLOTS_HOST: the values its spec wrote into ``req_pool_indices``); ``req_pool_indices.tolist()`` reads the card and
    waits for everything queued before it -- Z1C29: "56 x _forward_streamed_prefix_extend (qwen_sparse_attn_backend.py:2931)" of a
    16 384-row pass's 709 waits (7 QSA layers x 8 blocks). Part ``reqs`` of formhp_blocking_sync.pf2b_nosync; any other batch: the read -- once a batch (qwen-vorlauf-1223: it was one at
    every QSA layer of both ranges, 24 a pass, each a wait for all the card had queued)."""
    host = getattr(forward_batch, "pf2b_req_slots_host", None)
    if host is not None and len(host) == int(forward_batch.req_pool_indices.shape[0]):
        try:
            from flliper.srt import formhp_blocking_sync as _bs

            if _bs.pf2b_nosync("reqs"):
                return [int(x) for x in host]
        except Exception:  # noqa: BLE001 -- no Form B module: the read of before
            pass
    idx = forward_batch.req_pool_indices
    memo = getattr(forward_batch, "_formhp_req_slots", None)
    if memo is not None and memo[0] is idx:
        return memo[1]
    out = idx.tolist()
    try:
        forward_batch._formhp_req_slots = (idx, out)
    except AttributeError:  # a batch object without room for it: read again
        pass
    return out


def _pf2b_nosync_osize() -> bool:
    """formhp-pf2b-nosync-1124 (101): repeat_interleave's size from the host -- switchable at run time (formhp_blocking_sync.pf2b_nosync)."""
    try:
        from flliper.srt import formhp_blocking_sync as _bs

        return bool(_bs.pf2b_nosync("osize"))
    except Exception:  # noqa: BLE001 -- no Form B module: the size read of before
        return False


class QwenSparseAttnMetadata(msgspec.Struct, frozen=True):
    """Per-forward metadata consumed by core sparse attention."""

    sequence_lengths: torch.Tensor
    token_to_batch_idx: torch.Tensor
    token_slot_table: torch.Tensor
    indexer_metadata: QSAIndexerMetadata
    row_req_pool_indices: Optional[torch.Tensor] = None
    is_cuda_graph: bool = False
    fa2_valid_counts: Optional[torch.Tensor] = None
    fa2_cu_seqlens_k: Optional[torch.Tensor] = None
    fa2_cu_seqlens_q: Optional[torch.Tensor] = None


class QSAMTPSharedSparseIndices:
    """Draft-extend top-k reused by one MTP iteration's decode steps,
    causally valid because a draft moves at most speculative_num_steps positions.
    Row ``num_requests`` is the trash row for padded/degenerate requests."""

    def __init__(
        self, *, layer_ids, num_requests, token_topk, tail_width, device
    ) -> None:
        self.layer_slots = {int(l): i for i, l in enumerate(sorted(layer_ids))}
        self.tail_width = tail_width
        self.trash_row = num_requests
        # Logical index 0 keeps never-captured rows (graph warmup dummies)
        # attending exactly the first token instead of an empty/invalid set.
        self.indices = torch.zeros(
            (len(self.layer_slots), num_requests + 1, token_topk + tail_width),
            dtype=torch.int32,
            device=device,
        )
        self.captured_len = torch.ones(
            (len(self.layer_slots), num_requests + 1),
            dtype=torch.int32,
            device=device,
        )
        self._tail_offsets = torch.arange(tail_width, device=device)

    def capture(
        self,
        topk_indices: torch.Tensor,
        req_pool_indices: torch.Tensor,
        captured_lens: torch.Tensor,
        layer_id: int,
    ) -> None:
        slot = self.layer_slots[int(layer_id)]
        rows = req_pool_indices.to(torch.long)
        self.indices[slot, :, : topk_indices.shape[1]].index_copy_(
            0, rows, topk_indices.to(self.indices.dtype)
        )
        self.captured_len[slot].index_copy_(0, rows, captured_lens.to(torch.int32))

    def lookup(
        self,
        req_pool_indices: torch.Tensor,
        current_positions: torch.Tensor,
        layer_id: int,
    ) -> torch.Tensor:
        """Frozen selection plus a tail of positions drafted since the capture;
        tail slots past current_position hold -1, which downstream drops."""
        slot = self.layer_slots[int(layer_id)]
        rows = req_pool_indices.to(torch.long)
        out = self.indices[slot, rows]
        base = self.captured_len[slot, rows].to(torch.int64)
        tail = base.unsqueeze(1) + self._tail_offsets.unsqueeze(0)
        valid = tail <= current_positions.to(torch.int64).unsqueeze(1)
        out[:, out.shape[1] - self.tail_width :] = torch.where(valid, tail, -1).to(
            out.dtype
        )
        return out


from flliper.srt import formhp_kvstream as _kvstream  # formhp-kvstream-1102 (light: heavy imports are inside its functions)


def _rows_kernel_kw(pool):
    """formhp-kvint8-1102: ``{"kv_int8": geometry}`` for the int8 rows kernel over the packed pool / arena, ``{}`` for an fp8 / 16-bit pool (the old call)."""
    from flliper.srt import formhp_kvint8 as _ki

    g = _ki.pool_geometry(pool)
    return {} if g is None else {"kv_int8": g}

_CKBOUND = {"calls": 0, "logged": 0}


def _ckbound_probe(topk_rows, n, m, forward_batch, i, layer_id) -> None:
    """formhp-qsa-ckbound-diag-1102: the indexer already drops positions >= its own sequence length (expand_qsa_block_indices),
    so a top-k position >= n here means the attention's n (forward_batch.seq_lens_cpu, the HOST mirror) is shorter than the
    indexer's (device) length -- the 230z5/z6 Xid 13 class. The kernel masks them now (formhp-qsa-ckbound-1102); this names the
    mismatch: sampled (the first 256 calls, then every 512th), one host sync per sampled call, at most 20 lines per process."""
    _CKBOUND["calls"] += 1
    c = _CKBOUND["calls"]
    if _CKBOUND["logged"] >= 20 or not (c <= 256 or c % 512 == 0) or topk_rows.numel() == 0:
        return
    try:
        if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
            return
        mx = int(topk_rows.max().item())
        if mx < n:
            return
        dev = forward_batch.seq_lens
        dev_n = int(dev[i].item()) if dev is not None and dev.numel() > i else -1
        try:
            from flliper.srt import formhp_pdconc as _pdc

            side = bool(_pdc.side_read_active())
        except Exception:  # noqa: BLE001
            side = None
        _CKBOUND["logged"] += 1
        logger.warning(
            "FORMHP-QSA-CKBOUND top-k position past the attention's sequence: layer %d seq %d n_host=%d n_device=%d extend=%d "
            "max_idx=%d side_read=%s (masked in the kernel; a host/device length mismatch drops the newest rows from attention)",
            int(layer_id), int(i), int(n), dev_n, int(m), mx, side,
        )
    except Exception as exc:  # noqa: BLE001
        from flliper.srt.distributed.device_communicators.barlink_abort_gate import note_poison

        note_poison("qsa ckbound probe", exc)
        _CKBOUND["logged"] = 20
        logger.warning("FORMHP-QSA-CKBOUND probe off: %s", exc)


_ROWSBOUND = {"calls": 0, "logged": 0, "acc": None, "pin": None, "ev": None, "seen": 0}
#: review 30: the gap count is accumulated ON THE DEVICE every call (no host read in the forward); a non-blocking copy to pinned memory
#: is started every ROWSBOUND_READ_EVERY calls and read by a later call once its event has completed -- never a stall, never a sync
ROWSBOUND_READ_EVERY = 64


def _rowsbound_report(total: int, width: int) -> None:
    new = int(total) - int(_ROWSBOUND["seen"])
    _ROWSBOUND["seen"] = int(total)
    if new <= 0 or _ROWSBOUND["logged"] >= 20:
        return
    try:
        from flliper.srt import formhp_pdconc as _pdc

        side = bool(_pdc.side_read_active())
    except Exception:  # noqa: BLE001
        side = None
    _ROWSBOUND["logged"] += 1
    logger.warning(
        "FORMHP-QSA-ROWSBOUND %d top-k position(s) at or past the host slot-table width (last width %d) but below the device length "
        "since the last read (total %d): the host/device length gap; read through req_to_token (formerly clamped to an older slot) "
        "side_read=%s",
        new, int(width), int(total), side,
    )


def _rowsbound_probe(topk_indices, metadata) -> None:
    """formhp-qsa-rowsbound-1102: the rows path's twin of FORMHP-QSA-CKBOUND. A valid top-k position (below the DEVICE length the
    indexer and the mask use) at or past ``token_slot_table``'s width (``max_length`` from the HOST lengths) is the host/device gap;
    the eager translation reads it through ``req_to_token`` now (formerly clamped to an older token's slot).

    Review 30: no host read in the forward. Every call adds its gap count to a device counter (a few tiny kernels, no sync); every
    ``ROWSBOUND_READ_EVERY`` calls one non-blocking copy of the counter to pinned memory is started with an event, and a LATER call
    reads it only once ``event.query()`` says it is done (the nan-guard's lagged pattern). On a CPU tensor the counter is read at once
    (no device to stall). Never inside a capture; at most 20 lines per process."""
    _ROWSBOUND["calls"] += 1
    if _ROWSBOUND["logged"] >= 20 or topk_indices.numel() == 0:
        return
    try:
        if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
            return
        width = int(metadata.token_slot_table.shape[1])
        seq_ids = metadata.token_to_batch_idx.long()
        row_len = metadata.sequence_lengths.to(torch.int64).index_select(0, seq_ids)
        lane = topk_indices.to(torch.int64)
        gap = ((lane >= width) & (lane < row_len.unsqueeze(1))).sum()
        acc = _ROWSBOUND["acc"]
        if acc is None or acc.device != gap.device:
            acc = _ROWSBOUND["acc"] = torch.zeros((), dtype=torch.int64, device=gap.device)
            _ROWSBOUND["ev"] = None
        acc.add_(gap)
        if acc.device.type != "cuda":
            _rowsbound_report(int(acc), width)
            return
        ev = _ROWSBOUND["ev"]
        if ev is not None:
            if ev.query():
                _ROWSBOUND["ev"] = None
                _rowsbound_report(int(_ROWSBOUND["pin"].item()), width)  # pinned host memory: the copy behind ev finished, no device read
            return
        if _ROWSBOUND["calls"] % ROWSBOUND_READ_EVERY == 0:
            pin = _ROWSBOUND["pin"]
            if pin is None:
                pin = _ROWSBOUND["pin"] = torch.zeros((), dtype=torch.int64).pin_memory()
            pin.copy_(acc, non_blocking=True)
            ev = torch.cuda.Event()
            ev.record()
            _ROWSBOUND["ev"] = ev
    except Exception as exc:  # noqa: BLE001
        from flliper.srt.distributed.device_communicators.barlink_abort_gate import note_poison

        note_poison("qsa rowsbound probe", exc)
        _ROWSBOUND["logged"] = 20
        logger.warning("FORMHP-QSA-ROWSBOUND probe off: %s", exc)



def _kvi8(backend, pool=None):
    """formhp-kvint8-1104: the int8 geometry of ``backend``'s KV pool through its ``_kv_int8_geometry`` when it has one (the backend, or a test double that
    sets it), else through the class method -- so a double built for the fp8 paths (no int8 hook, e.g. the stagepersist / kvstream doubles) reads its pool's
    format instead of failing on the missing attribute."""
    fn = getattr(backend, "_kv_int8_geometry", None)
    if fn is None:
        return QwenSparseAttnBackend._kv_int8_geometry(backend, pool)
    return fn(pool) if pool is not None else fn()


class QwenSparseAttnBackend(AttentionBackend):
    """QSA backend using trtllm-gen decode with a packed FA2/FA4 fallback."""

    # Every seq_lens_cpu read here has a device fallback (one readback);
    # the graphed decode path never reads it, so opting out is safe.
    needs_cpu_seq_lens: bool = False
    #: the verify rows whose cells are made resident and read together; 0 = all of a call's (speculative/formhp_wide_round: 64 rows of one request over a K/V ring that is mapped for two seats)
    query_chunk: int = 0

    def __init__(self, runner=None) -> None:
        self.runner = runner
        self.token_to_kv_pool = getattr(runner, "token_to_kv_pool", None)
        self.device = getattr(runner, "device", None)
        model_config = getattr(runner, "model_config", None)
        config = getattr(model_config, "hf_text_config", None)
        if config is None:
            config = getattr(model_config, "hf_config", None)
        self.qsa_profile = parse_qsa_profile(config)
        self.max_context_len = int(getattr(model_config, "context_len", 0))
        self.compress_ratio = (
            self.qsa_profile.compress_ratio
            if self.qsa_profile is not None
            else int(getattr(config, "indexer_compress_ratio", 4))
        )
        req_pool = getattr(runner, "req_to_token_pool", None)
        self.req_to_token = getattr(req_pool, "req_to_token", None)
        self.req_to_token_pool = req_pool
        self.forward_metadata: Optional[QwenSparseAttnMetadata] = None
        self._init_dcp(runner, model_config)
        self._cuda_graph_metadata: Dict[
            Tuple[ForwardMode, int], QwenSparseAttnMetadata
        ] = {}
        self._cuda_graph_max_tokens = 0
        self._fa2_scratch: Dict[
            Tuple[int, int, torch.dtype, torch.device],
            Tuple[torch.Tensor, torch.Tensor],
        ] = {}
        self._graph_seq_lens = None
        self._graph_token_to_batch = None
        self._graph_cu_seqlens_q = None
        self._graph_fa2_valid_counts = None
        self._graph_fa2_cu_seqlens_k = None
        self._graph_write_locs = None
        self._graph_compressed_page_table = None
        self._graph_compressed_lengths = None
        self._graph_prefix_lengths = None
        self._graph_dummy_token_slot_table = None
        self._graph_dummy_out_cache_loc = None
        self._graph_row_req_pool_indices = None
        self._trtllm_sparse_tables = {}
        self._mtp_shared_sparse_indices = None
        self._trtllm_workspace = None
        self._graph_extend_lens = None
        self._graph_extend_lens_pin = None
        self._phase_plan = self._resolve_phase_plan()
        #: qwen-vorlauf-1223: the QSA layers' ids in the model by their number in the streamed pool, as the prompts' passes meet them (what the pool's load-back wait asks for)
        self._roll_ids: Dict[int, int] = {}
        if self.token_to_kv_pool is not None and _kvstream.pool_streamed(self.token_to_kv_pool) and not self.is_draft_worker and self.dcp_size <= 1:
            _kvstream.note_arena_backend(True, roll=True)  # a wide pass brings a prompt's earlier cells ONCE a layer, whole and ahead of time (formhp_kvstream, THE ROLLING ARENA)
        # H101b: the boot prewarm asks every QSA backend (target, draft, draft
        # steps) for the rows specialization it launches (weak registration).
        from flliper.srt.layers.attention.qsa.sparse_attn import (
            register_rows_prewarm_provider,
        )

        register_rows_prewarm_provider(self)

    def _resolve_phase_plan(self):
        """formhp-attnsel-1029: resolve FLLIPER_QSA_*_KERNEL / FLLIPER_ATTN_SAME_KERNEL once for this backend (see
        qsa/phase_kernels.py), install it process-wide (indexer, rows pin, XQA_NB_SUB_SEQ) and name it in one log line."""
        from flliper.srt.layers.attention.qsa import phase_kernels as pk
        from flliper.srt.layers.attention.qsa.sparse_attn import (
            _get_rows_config,
            pin_rows_config,
        )

        xqa_ok, why = pk.xqa_available_here(self.device, int(getattr(self, "dcp_size", 1) or 1))
        _streamed = _kvstream.pool_streamed(getattr(self, "token_to_kv_pool", None))
        # formhp-xqastream-1102 (replaces the rows-only rule of formhp-kvstream-1102): on a streamed pool the xqa pack reads the resident arena
        # through the layer's residency map after a resolve (_forward_trtllm_sparse -> _kvs_resolve_for_pack), so xqa stays where the card has it;
        # only a prefill xqa becomes rows (pk.streamed_request) and the FA packed fallback is refused (_forward_paged_attention).
        try:
            from flliper.srt.rank_role import this_rank_is_form_a_worker

            attends = not this_rank_is_form_a_worker()
        except Exception:  # noqa: BLE001 -- no rank role installed (unit doubles, single-rank tools): this rank attends
            attends = True
        req = pk.request_from_env()
        if _streamed:
            req = pk.streamed_request(req)
        if not attends and not xqa_ok:
            # a Form-A worker never runs this backend's attention (rows_prewarm / mqa_prewarm skip it the same way): an
            # xqa request meant for the host must not stop the peer's boot -- it routes rows, named in the line below
            req = pk.worker_request(req)
        rows_armed = True if _streamed else _qsa_rows_path_armed()
        dcp = int(getattr(self, "dcp_size", 1) or 1)
        plan = pk.resolve_plan(
            req,
            xqa_available=xqa_ok,
            rows_armed=rows_armed,
            dcp_size=dcp,
            # only the rows-off, no-xqa, no-DCP route consults FA; importing FA4 cute anywhere else would cost boot time
            fa_available=(
                _resolve_flash_attn_varlen_func_or_none() is not None
                if (not xqa_ok and not rows_armed and dcp <= 1)
                else False
            ),
        )
        installed = pk.installed_plan()
        if installed is not None and pk.process_wide(installed) != pk.process_wide(plan):
            # the routing may differ per backend (a DCP target vs its dcp-1 draft); the process-wide parts may not
            raise ValueError(
                f"QSA phase kernels: process-wide settings differ between two backends: {installed.describe()} vs "
                f"{plan.describe()}"
            )
        pk.install_plan(plan)
        if plan.pin_rows and torch.cuda.is_available():
            # the table's widest band (sm120: 64/8/2, spill-free, the 16k-chunk build) for every row count
            pin_rows_config(_get_rows_config(1 << 62))
        logger.info(
            "ATTN-PHASE-KERNELS %s | xqa %s | rows pin %s | gdn: %s | dflash2 draft: flashinfer paged prefill in every phase "
            "(one kernel)",
            plan.describe(),
            "available" if xqa_ok else f"unavailable ({why})",
            _rows_pin_text(),
            pk.GDN_NOTE,
        )
        return plan

    def _plan(self):
        """The resolved plan, or None for a backend built without __init__ (unit doubles): every caller then keeps the
        routing of the line before formhp-attnsel-1029 bit for bit."""
        plan = getattr(self, "_phase_plan", None)
        if plan is None and _kvstream.pool_streamed(getattr(self, "token_to_kv_pool", None)):
            # formhp-kvstream-review9-1102 (review 9 SHOULD): without a plan the legacy routing picks xqa / FA2 packs, which index the pool by token slot inside their
            # own gather -- on a streamed pool that reads the ARENA by a token slot (wrong rows, silently). Never: raise.
            raise RuntimeError("FORMHP-KVSTREAM: a streamed KV pool needs the resolved phase plan (rows kernel only); this backend has none")
        return plan

    def rows_prewarm_signatures(self) -> list:
        """H101b: the specializations ``_attend_rows`` launches the rows kernel
        with on this rank -- derived from the model and the KV pool, not from a
        launch (see qsa/rows_prewarm.py): the first full-attention layer this
        rank's pool holds (its q heads; under DCP the group's gathered heads, as
        ``_attend_rows`` gathers them), its head_dim, the model dtype, the rows
        width K = indexer_budget + compress_ratio - 1 (``expand_qsa_block_indices``
        / ``select_prefill_tokens``: 2048 + 4 - 1 = 2051 on NF) and the pool
        tensors as ``get_key_buffer`` hands them out (fp8 or 16-bit decides the
        decode variant). Under QSA MTP index sharing the draft decode steps
        launch the shared selection's width (K + speculative_num_steps + 1,
        eagle_worker_v2) as a second build. Empty when this backend launches no
        rows kernel here."""
        from flliper.srt.layers.attention.qsa.sparse_attn import rows_prewarm_signature
        from flliper.srt.layers.radix_attention import RadixAttention

        profile = self.qsa_profile
        runner = self.runner
        pool = self.token_to_kv_pool
        if pool is None:
            pool = getattr(runner, "token_to_kv_pool", None)
        model = getattr(runner, "model", None)
        if profile is None or pool is None or model is None:
            return []
        dtype = getattr(runner, "dtype", None)
        if not isinstance(dtype, torch.dtype):
            dtype = getattr(getattr(runner, "model_config", None), "dtype", None)
        if not isinstance(dtype, torch.dtype):
            return []
        widths = [int(profile.budget) + int(profile.compress_ratio) - 1]
        shared = self._mtp_shared_sparse_indices
        if shared is not None and int(shared.indices.shape[-1]) not in widths:
            widths.append(int(shared.indices.shape[-1]))
        for module in model.modules():
            if not isinstance(module, RadixAttention):
                continue
            try:
                k_pool = pool.get_key_buffer(module.layer_id)
                v_pool = pool.get_value_buffer(module.layer_id)
            except Exception:  # noqa: BLE001 -- not a layer of this pool
                continue
            heads = int(module.tp_q_head_num)
            if self.dcp_size > 1:
                heads = int(sum(self._dcp_group_q_head_counts(heads)))
            return [
                rows_prewarm_signature(
                    heads=heads,
                    head_dim=int(module.head_dim),
                    dtype=dtype,
                    k=k,
                    k_pool=k_pool,
                    v_pool=v_pool,
                    source="derived",
                    kv_int8=_kvi8(self, pool),
                )
                for k in widths
            ]
        return []

    # ------------------------------------------------------------------
    # WP3b: uneven DCP (this line's token-sharded KV pool) for the sparse
    # attention. Upstream's QSA backend reads and writes the pool with the
    # GLOBAL req_to_token slots; under --rank-tp-ratio every rank stores only
    # the rows it owns (layers/dcp/owner.py), so the write is masked to the
    # owned rows and the read runs over this rank's OWNED subset of every
    # query's top-k, on ALL q heads (gathered across the DCP group), and the
    # partials are LSE-merged exactly as the dense Triton/FlashInfer paths do.
    # fn1u boot 2026-09-16: without this TP0 (4100 of 32772 rows) asserted
    # out of bounds in the indexer's compressed cache; the sparse attention
    # would have been next.
    # ------------------------------------------------------------------
    def _init_dcp(self, runner, model_config) -> None:
        self.dcp_size = 1
        self.dcp_rank = 0
        self.uneven_dcp = False
        self.uneven_dcp_weighted = False
        self.cp_S = self.cp_lo = self.cp_hi = self.cp_ratio = 0
        self.dcp_kv_replicated_heads = True
        # S3b: the Form A geometry when the token cut spreads the KV over
        # the group (None on every other path, byte-identical).
        self.form_a_dcp = None
        # S3c: the dtype of the host's q/k/v -- a worker's [T, 0, D]
        # slices must match it in every gather.
        self.form_a_dtype = None
        self.dcp_model_config = model_config
        self.is_draft_worker = bool(getattr(runner, "is_draft_worker", False))
        if runner is None or model_config is None:
            return
        try:
            from flliper.srt.runtime_context import get_parallel

            parallel = get_parallel()
            dcp_size = int(parallel.attn_dcp_size)
            dcp_rank = int(parallel.attn_dcp_rank)
            attn_tp_size = int(parallel.attn_tp_size)
        except Exception:
            return
        if dcp_size <= 1:
            return
        from flliper.srt.distributed.utils import (
            attn_kv_replicated,
            uneven_dcp_active,
            uneven_dcp_kv_replicated,
        )
        from flliper.srt.layers.dcp.owner import (
            dcp_weighted_owner_bounds,
            register_owner_bounds_consumer,
        )

        uneven_plan = uneven_dcp_kv_replicated(dcp_size)
        if self.is_draft_worker:
            # Same exclusion as the dense backends: the draft's pool keeps the
            # full token context, so DCP is off for this instance.
            return
        if self._init_form_a_dcp(model_config, dcp_size, dcp_rank):
            self.form_a_dtype = runner.dtype
            return
        self.dcp_size = dcp_size
        self.dcp_rank = dcp_rank
        self.uneven_dcp = bool(uneven_plan)
        self.uneven_dcp_weighted = self.uneven_dcp and uneven_dcp_active(dcp_size)
        total_kv = int(model_config.get_total_num_kv_heads())
        self.dcp_kv_replicated_heads = (
            attn_kv_replicated(attn_tp_size, total_kv) if self.uneven_dcp else False
        )
        if self.uneven_dcp and not self.dcp_kv_replicated_heads:
            raise ValueError(
                "QSA sparse attention under uneven DCP needs replicated kv heads "
                f"(kv heads {total_kv} >= attention TP {attn_tp_size}); the "
                "head-sharded kv gather is not wired for this backend."
            )
        if self.uneven_dcp_weighted:
            self.cp_S, self.cp_lo, self.cp_hi, self.cp_ratio = dcp_weighted_owner_bounds(
                dcp_size, dcp_rank
            )
            register_owner_bounds_consumer(self)
        logger.info(
            "[qsa-dcp] sparse attention on DCP rank %d/%d (%s owner rule%s)",
            dcp_rank,
            dcp_size,
            "weighted" if self.uneven_dcp_weighted else "even",
            f", cp_S={self.cp_S} [{self.cp_lo},{self.cp_hi})" if self.uneven_dcp_weighted else "",
        )

    def _init_form_a_dcp(self, model_config, dcp_size: int, dcp_rank: int) -> bool:
        """S3b: Form A x the token cut. The host holds every q/kv head and
        the indexer; every rank owns a token range of the full-attention KV.
        The replicated-kv-heads refusal below does not apply: the pool holds
        all kv heads on every rank because the HOST's k/v are shared (collective
        A), not because every rank projects them. Returns True when it took
        the instance (layers/attention/qsa/form_a_dcp.py)."""
        from flliper.srt.distributed.utils import uneven_dcp_active
        from flliper.srt.layers.attention.qsa.form_a_dcp import (
            form_a_dcp_geometry,
            qsa_topk_width,
        )
        from flliper.srt.layers.dcp.owner import (
            dcp_weighted_owner_bounds,
            register_owner_bounds_consumer,
        )
        from flliper.srt.rank_role import installed_role_plan

        if installed_role_plan() is None:
            return False
        total_q = int(model_config.hf_text_config.num_attention_heads)
        total_kv = int(model_config.get_total_num_kv_heads())
        head_dim = int(model_config.head_dim)
        # S3c: a worker has no attention layer to read these from; they
        # are the host's RadixAttention values (head_dim**-0.5, the QSA
        # layers' scale) and the indexer's output width.
        geo = form_a_dcp_geometry(
            total_q,
            total_kv,
            dcp_size,
            dcp_rank,
            head_dim=head_dim,
            topk_width=qsa_topk_width(model_config.hf_text_config),
            scaling=head_dim**-0.5,
        )
        if geo is None:
            return False
        if not uneven_dcp_active(dcp_size):
            raise ValueError(
                "#239 S3b: Form A with DCP needs the planner's token vector "
                "installed (weighted owner rule); none is active."
            )
        self.dcp_size = dcp_size
        self.dcp_rank = dcp_rank
        self.uneven_dcp = True
        self.uneven_dcp_weighted = True
        self.dcp_kv_replicated_heads = True
        self.form_a_dcp = geo
        self.cp_S, self.cp_lo, self.cp_hi, self.cp_ratio = dcp_weighted_owner_bounds(
            dcp_size, dcp_rank
        )
        register_owner_bounds_consumer(self)
        logger.info(
            "[qsa-dcp] sparse attention on DCP rank %d/%d (weighted owner rule, "
            "cp_S=%d [%d,%d), Form A %s: q heads %s, kv heads %s)",
            dcp_rank,
            dcp_size,
            self.cp_S,
            self.cp_lo,
            self.cp_hi,
            "host" if geo.is_host else "worker",
            geo.q_counts,
            geo.kv_counts,
        )
        return True

    def refresh_dcp_owner_bounds(self) -> None:
        """Cutover hook (the owner-bounds registry requires it of every
        consumer): re-derive the cached weighted owner bounds from the freshly
        installed token vector. Idle-boundary only, never mid-forward. fn1v
        boot 2026-09-16: registering without it refused at backend init."""
        if not self.uneven_dcp_weighted:
            return
        from flliper.srt.layers.dcp.owner import dcp_weighted_owner_bounds

        self.cp_S, self.cp_lo, self.cp_hi, self.cp_ratio = dcp_weighted_owner_bounds(
            self.dcp_size, self.dcp_rank
        )

    def _dcp_group_q_head_counts(self, local_heads: int) -> list:
        from flliper.srt.layers.attention.triton_backend import (
            _plan_aware_dcp_group_q_head_counts,
        )

        return _plan_aware_dcp_group_q_head_counts(
            self.dcp_model_config, self.dcp_size, local_heads
        )

    def _set_kv_buffer(self, forward_batch, layer, k: torch.Tensor, v: torch.Tensor) -> None:
        """Store this forward's k/v: every row on a non-DCP pool, only the
        owned rows (at their compact slot) under DCP -- the dense backends'
        write rule, stated through the same shared helpers."""
        loc = forward_batch.out_cache_loc
        if self.dcp_size <= 1:
            self.token_to_kv_pool.set_kv_buffer(layer, loc, k, v)
            return
        geo = self.form_a_dcp
        if geo is not None:
            # S3b collective A: the host's k/v reach every owner. A
            # worker hands its [T, 0, D] slices as they are (S3c).
            from flliper.srt.layers.attention.qsa.form_a_dcp import share_kv
            from flliper.srt.runtime_context import get_parallel

            rows = int(loc.shape[0])
            if geo.is_host:
                k = k.reshape(rows, geo.kv_heads, -1)
                v = v.reshape(rows, geo.kv_heads, -1)
            k, v = share_kv(k, v, get_parallel().dcp_group, geo)
        if self.uneven_dcp_weighted:
            from flliper.srt.layers.dcp.owner import dcp_weighted_write_slots

            loc, mask = dcp_weighted_write_slots(
                loc, self.cp_S, self.cp_lo, self.cp_hi, self.cp_ratio
            )
        else:
            from flliper.srt.layers.dcp.owner import dcp_even_write_mask

            mask = dcp_even_write_mask(
                forward_batch.positions,
                loc.numel(),
                self.dcp_size,
                self.dcp_rank,
                getattr(forward_batch, "dcp_kv_mask", None),
            )
            loc = loc // self.dcp_size
        self.token_to_kv_pool.set_kv_buffer(layer, loc, k, v, dcp_kv_mask=mask)

    def _local_rows(self, slots: torch.Tensor) -> torch.Tensor:
        """Global KV slots (-1 = none) -> this rank's pool rows, -1 where the
        slot is invalid or owned by another rank."""
        if self.dcp_size <= 1:
            return slots.to(torch.int32)
        valid = slots >= 0
        if self.uneven_dcp_weighted:
            from flliper.srt.layers.dcp.owner import dcp_weighted_read_slots

            compact, owned = dcp_weighted_read_slots(
                slots.clamp(min=0), self.cp_S, self.cp_lo, self.cp_hi, self.cp_ratio
            )
        else:
            safe = slots.clamp(min=0)
            owned = (safe % self.dcp_size) == self.dcp_rank
            compact = (safe // self.dcp_size).to(torch.int32)
        return torch.where(valid & owned, compact, torch.full_like(compact, -1))

    def _topk_rows(self, topk_indices: torch.Tensor, metadata) -> torch.Tensor:
        """Per-query top-k (logical positions) -> this rank's pool rows.

        formhp-qsa-rowsbound-1102: the EAGER route translated through ``token_slot_table`` = ``req_to_token[row, :max_length]`` with
        ``max_length`` from the HOST lengths (qsa_forward_lens), while the mask ``logical < sequence_lengths`` uses the DEVICE lengths
        the indexer selected with. With host < device (the side-read class) a valid position >= max_length was CLAMPED to the last
        column: the newest cells read an older token's slot, silently. Translate through ``req_to_token`` itself (the graph route's
        code, no width): bit-identical for every position below max_length, the true slot above it. The probe names such a gap."""
        if getattr(metadata, "is_cuda_graph", False):
            slots = self._logical_to_physical_graph(topk_indices, metadata)
        elif self.req_to_token is not None and metadata.row_req_pool_indices is not None:
            _rowsbound_probe(topk_indices, metadata)
            slots = self._logical_to_physical_graph(topk_indices, metadata)
        else:
            slots = self._logical_to_physical(topk_indices, metadata)
        return self._local_rows(slots)

    def _rows_and_counts(
        self, topk_indices: Optional[torch.Tensor], metadata, rows: Optional[int] = None
    ):
        """(rows, counts-or-None): the graph path resolves and compacts in ONE
        Triton launch (qsa/rows_resolve.py, Task #53 Sitz 5) when
        FLLIPER_QSA_ROWS_FUSED is on (default); every other path keeps the
        torch chain and lets _attend_rows compact -- unless
        FLLIPER_PDFLIP_QSA_ROWS_FUSED_EAGER routes the eager forwards (the P
        prefix chunks) through the same launch (_qsa_rows_fused_route, H65)."""
        from flliper.srt.environ import envs

        form_a = self.form_a_dcp
        if form_a is not None:
            # S3b collective T: the indexer runs on the host only; every
            # owner resolves its rows from the host's top-k.
            from flliper.srt.layers.attention.qsa.form_a_dcp import share_topk
            from flliper.srt.runtime_context import get_parallel

            # A worker passes None and the query row count (S3c): it
            # receives the host's [rows, K] top-k.
            if topk_indices is not None:
                rows, device = int(topk_indices.shape[0]), topk_indices.device
            else:
                device = metadata.token_to_batch_idx.device
            topk_indices = share_topk(
                topk_indices,
                int(rows),
                int(form_a.topk_width),
                get_parallel().dcp_group,
                form_a,
                device,
            )
        eager = bool(envs.FLLIPER_PDFLIP_QSA_ROWS_FUSED_EAGER.get())
        if _qsa_rows_fused_route(metadata, topk_indices, self.req_to_token, eager):
            from flliper.srt.layers.attention.qsa.rows_resolve import (
                MODE_EVEN,
                MODE_NONE,
                MODE_WEIGHTED,
                qsa_rows_resolve,
            )

            if self.dcp_size <= 1:
                mode, kw = MODE_NONE, {}
            elif self.uneven_dcp_weighted:
                mode, kw = MODE_WEIGHTED, dict(
                    cp_S=self.cp_S, cp_lo=self.cp_lo, cp_hi=self.cp_hi, cp_ratio=self.cp_ratio
                )
            else:
                mode, kw = MODE_EVEN, dict(world=self.dcp_size, rank=self.dcp_rank)
            if not getattr(self, "_rows_fused_logged", False):
                self._rows_fused_logged = True
                logger.info(
                    "[qsa-rows] fused resolve+compaction armed (mode %d, dcp %d, K %d)",
                    mode, self.dcp_size, int(topk_indices.shape[1]),
                )
            if not getattr(metadata, "is_cuda_graph", False) and not getattr(
                self, "_rows_fused_eager_logged", False
            ):
                self._rows_fused_eager_logged = True
                logger.info(
                    "[qsa-rows] EAGER forwards resolve through the fused launch too "
                    "(FLLIPER_PDFLIP_QSA_ROWS_FUSED_EAGER, H65; first: %d rows x K %d, mode %d)",
                    int(topk_indices.shape[0]), int(topk_indices.shape[1]), mode,
                )
            return qsa_rows_resolve(
                topk_indices,
                metadata.token_to_batch_idx,
                metadata.sequence_lengths,
                metadata.row_req_pool_indices,
                self.req_to_token,
                mode=mode,
                **kw,
            )
        return self._topk_rows(topk_indices, metadata), None

    def _logical_to_physical_graph(
        self, logical_indices: torch.Tensor, metadata
    ) -> torch.Tensor:
        """The rows path under a CUDA graph (fn3q, 19.09.): the capture-time
        ``token_slot_table`` is the ``(rows, 1)`` dummy of
        ``_capture_cuda_graph_metadata`` and NO replay refresh rewrites it (the
        replay-prep rebuilds the paged-path buffers only), so
        ``_logical_to_physical`` clamped every top-k position to column 0 and
        every graph decode attended KV slot 0 -- coherent text, no context
        (needle MISS at 351 and 10k tokens alike; the B2 divergence at
        character 5). Resolve through ``req_to_token`` instead: a stable
        address, indexed by ``row_req_pool_indices`` -- a graph buffer the
        replay-prep does refresh -- which is exactly what the eager table
        (``self.req_to_token[req_pool_indices]``) holds. Pure device ops, so
        the capture records it and every replay reads the live table."""
        req_to_token = self.req_to_token
        if req_to_token is None or metadata.row_req_pool_indices is None:
            raise RuntimeError(
                "QSA graph rows path needs req_to_token and row_req_pool_indices"
            )
        sequence_ids = metadata.token_to_batch_idx.long()
        if sequence_ids.numel() != logical_indices.shape[0]:
            raise ValueError("QSA top-k rows do not match query rows")
        row_lengths = metadata.sequence_lengths.to(torch.int32).index_select(
            0, sequence_ids
        )
        valid = (logical_indices >= 0) & (logical_indices < row_lengths.unsqueeze(1))
        req_rows = metadata.row_req_pool_indices.long().index_select(0, sequence_ids)
        safe = logical_indices.clamp(min=0, max=req_to_token.shape[1] - 1).long()
        slots = req_to_token[req_rows[:, None], safe]
        return torch.where(valid, slots, torch.full_like(slots, -1)).to(torch.int32)

    def form_a_worker_attention(self, forward_batch, layer_id: int) -> None:
        """S3c: one full-attention layer on a Form A WORKER -- the host's
        collective sequence A [, T, Q, M] with this rank's owned rows.

        The worker has no attention module, no q/k/v and no indexer; it
        enters the SAME backend paths the host runs (``_set_kv_buffer``,
        ``_rows_and_counts``, ``_attend_rows``) with ``[T, 0, D]`` slices,
        so the two sides cannot drift into different collective orders.
        Called by form_a_worker_forward before the layer's MoE-input carrier,
        which is where the host's attention sits in its layer."""
        from flliper.srt.layers.attention.qsa.form_a_dcp import form_a_attends

        geo = self.form_a_dcp
        if geo is None or geo.is_host:
            raise ValueError(
                "#239 S3c: form_a_worker_attention on a rank that is not a Form A "
                "DCP worker (geometry %r)" % (geo,)
            )
        layer = self._form_a_worker_layer(int(layer_id))
        loc = forward_batch.out_cache_loc
        rows = int(loc.shape[0])
        empty = torch.empty(
            (rows, 0, geo.head_dim), dtype=self.form_a_dtype, device=loc.device
        )
        self._set_kv_buffer(forward_batch, layer, empty, empty)
        if not form_a_attends(forward_batch):
            return
        metadata = self._resolve_metadata(forward_batch)
        owned, counts = self._rows_and_counts(None, metadata, rows=rows)
        self._attend_rows(empty, layer, owned, counts)

    def _form_a_worker_layer(self, layer_id: int):
        """What the pool write and the attend read of a layer object: its id
        (the pool's full-attention map) and its softmax scale."""
        cache = self.__dict__.setdefault("_form_a_worker_layers", {})
        layer = cache.get(layer_id)
        if layer is None:
            from types import SimpleNamespace

            layer = SimpleNamespace(
                layer_id=int(layer_id),
                scaling=float(self.form_a_dcp.scaling),
                head_dim=int(self.form_a_dcp.head_dim),
                tp_q_head_num=0,
                tp_k_head_num=0,
                tp_v_head_num=0,
            )
            cache[layer_id] = layer
        return layer

    def _kv_int8_geometry(self, pool=None):
        """formhp-kvint8-1102: the int8 geometry (``formhp_kvint8.Geometry``) of this backend's KV pool, None for an fp8 / 16-bit pool (every
        reader below then runs exactly as before)."""
        from flliper.srt import formhp_kvint8 as _ki

        return _ki.pool_geometry(pool if pool is not None else getattr(self, "token_to_kv_pool", None))

    def _kv_dequant(self, packed, q_dtype):
        """formhp-kvint8-1102: packed int8 cells ``[n, 1, row_bytes]`` -> ``[n, kv_heads, head_dim]`` in ``q_dtype`` (written straight into an output of that dtype,
        a few thousand rows at a time: review 36 F3, the fp32 temporaries of the whole sequence are never built)."""
        from flliper.srt import formhp_kvint8 as _ki

        geo = _kvi8(self)
        return _ki.dequantize_rows(packed, geo.kv_heads, geo.head_dim, dtype=q_dtype)

    def _kv_effect_pending(self) -> bool:
        """formhp-kvint8 review 36 F2: the once-per-boot FEATURE-EFFECT probe is still to run and this rank's pool is the int8 cell."""
        from flliper.srt import formhp_kvint8 as _ki

        return _ki.effect_pending() and _kvi8(self) is not None

    def _kv_effect_layers(self) -> int:
        """formhp-kvint8-1104: the QSA layers of THIS rank's KV pool (the full pool of the hybrid / QSA pool): the per-layer kv_int8 probe logs its FEATURE-EFFECT
        line when all of them were probed. 1 when the pool does not say (a test double): the line comes after the first layer, as before."""
        pool = getattr(self, "token_to_kv_pool", None)
        for p in (getattr(pool, "full_kv_pool", None), pool):
            n = getattr(p, "layer_num", None)
            if isinstance(n, int) and n > 0:
                return n
        return 1

    def _kv_effect_probe(self, q, k, v, layer, forward_batch, num_valid_rows: int) -> None:
        """formhp-kvint8 review 36 F2 / v6: the probe on the REAL rows of the last sequence of this extend (its chunk K/V and queries); see
        ``formhp_kvint8.maybe_log_effect``. ELIGIBLE only for the first real request (``formhp_kvint8`` FEATURE-EFFECT block): the batch carries
        ``rids`` (only ``ForwardBatch.init_new`` from scheduler requests sets them -- pfgraph eager / graph runs and the graph runners do not), the last
        sequence's rid is not the boot warmup's (``WARMUP_RID_PREFIX``), its chunk has >= ``EFFECT_MIN_ROWS`` rows. An ineligible extend only resolves
        what an earlier probe left on the way (no host wait). Never raises."""
        try:
            from flliper.srt import formhp_kvint8 as _ki

            rids = getattr(forward_batch, "rids", None)
            lens = getattr(forward_batch, "extend_seq_lens_cpu", None)
            m = int([int(x) for x in lens][-1]) if lens else 0
            n = int(num_valid_rows)
            eligible = (
                bool(rids)
                and not str(rids[-1]).startswith(_ki.WARMUP_RID_PREFIX)
                and _ki.EFFECT_MIN_ROWS <= m <= n
            )
            if not eligible:
                _ki.maybe_log_effect(q, None, None, layer.scaling, int(layer.layer_id), eligible=False)
                return
            hd = int(layer.head_dim)
            kk = k[:n][n - m : n].reshape(m, -1, hd)
            vv = v[:n][n - m : n].reshape(m, -1, hd)
            _ki.maybe_log_effect(q[n - m : n], kk, vv, layer.scaling, int(layer.layer_id), expected_layers=QwenSparseAttnBackend._kv_effect_layers(self))
        except Exception as exc:  # noqa: BLE001 -- an instrument never takes the server down
            logger.warning("FORMHP-KVINT8 FEATURE-EFFECT probe not run (%s: %s)", type(exc).__name__, exc)

    def _kv_logical_buffers(self, k_buffer, v_buffer, q_dtype):
        """formhp-kvint8-1102: (K, V) as ``[rows, kv_heads, head_dim]`` in ``q_dtype`` for the dense readers (CPU reference, chunk-prefill gather):
        dequantised from the packed int8 cells, or the pool buffers themselves."""
        geo = _kvi8(self)
        if geo is None:
            return k_buffer, v_buffer
        from flliper.srt import formhp_kvint8 as _ki

        return (
            _ki.dequantize_rows(k_buffer, geo.kv_heads, geo.head_dim, dtype=q_dtype),
            _ki.dequantize_rows(v_buffer, geo.kv_heads, geo.head_dim, dtype=q_dtype),
        )

    def _attend_rows(
        self, q: torch.Tensor, layer, rows: torch.Tensor, row_counts=None
    ) -> torch.Tensor:
        """Sparse attention over ``rows`` for this rank's q heads; under DCP the
        group's heads are gathered, the owned partial computed, and the
        partials LSE-merged back to this rank's heads."""
        pool = self.token_to_kv_pool
        k_pool = pool.get_key_buffer(layer.layer_id)
        v_pool = pool.get_value_buffer(layer.layer_id)
        _kw = _rows_kernel_kw(pool)  # formhp-kvint8-1102
        _sp = _kvstream.pool_streams(pool)
        if _sp is not None:
            # formhp-kvstream-1102: the pool's K/V live in pinned host RAM; make every block the selection names resident in the layer's ring and read the
            # rows translated into it (k_pool / v_pool above are the ARENA). On device, capturable; the counts stay (the -1 lanes are unchanged).
            rows = _kvstream.layer_stream(pool, layer.layer_id).resolve(rows.to(torch.int32).contiguous())  # global id -> local
        if self.dcp_size <= 1:
            out, _ = sparse_attn_rows_triton(
                q.contiguous(), k_pool, v_pool, rows, layer.scaling, row_counts=row_counts, **_kw
            )
            return out
        from flliper.srt.layers.dcp.comm import (
            cp_all_gather_heads_uneven,
            cp_lse_ag_out_a2a_mha_uneven,
            cp_lse_ag_out_ar_mha_uneven,
            lse_merge_mode,
        )
        from flliper.srt.runtime_context import get_parallel

        group = get_parallel().dcp_group
        form_a = self.form_a_dcp
        counts = (
            form_a.q_counts
            if form_a is not None
            else self._dcp_group_q_head_counts(q.shape[1])
        )
        q_all = cp_all_gather_heads_uneven(q.contiguous(), group, counts)
        if row_counts is None and _qsa_rows_compact_on():
            # Task #42: loop only over the rows this rank owns (see
            # sparse_attn.compact_owned_rows); the foreign lanes are -1 here.
            from flliper.srt.layers.attention.qsa.sparse_attn import compact_owned_rows

            rows, row_counts = compact_owned_rows(rows)
        if row_counts is not None:
            out, lse = sparse_attn_rows_triton(
                q_all, k_pool, v_pool, rows, layer.scaling, row_counts=row_counts, **_kw
            )
        else:
            out, lse = sparse_attn_rows_triton(q_all, k_pool, v_pool, rows, layer.scaling, **_kw)
        # The merge scales in fp32 and hands back fp32 (fn1x 2026-09-16: every
        # rank died in o_proj with 'float != BFloat16'); the layer's output
        # projection expects the query dtype.
        merge = cp_lse_ag_out_a2a_mha_uneven if lse_merge_mode() == "a2a" else cp_lse_ag_out_ar_mha_uneven
        return merge(out, lse, group, counts).to(q.dtype)

    @staticmethod
    def _is_speculative_paged_mode(forward_mode) -> bool:
        if forward_mode is None:
            return False
        return forward_mode.is_target_verify() or forward_mode.is_draft_extend_v2()

    def _ring_depth(self, pool=None) -> int:
        """qsa8: pending-ring rows per request of the pool (``qsa_ring_depth``)."""
        pool = pool if pool is not None else self.token_to_kv_pool
        if pool is None:
            pool = getattr(self.runner, "token_to_kv_pool", None)
        return qsa_ring_depth(pool, self.compress_ratio) if pool is not None else self.compress_ratio

    def _require_chain_speculation(self, forward_mode, spec_info) -> None:
        if forward_mode is None or not (
            forward_mode.is_target_verify() or forward_mode.is_draft_extend_v2()
        ):
            return
        if forward_mode.is_target_verify() and int(getattr(spec_info, "topk", 1) or 1) != 1:
            raise NotImplementedError(
                "Qwen QSA target verification supports only speculative_eagle_topk=1"
            )
        # Target verify exposes ``draft_token_num``, draft extend ``num_tokens_per_req``
        # (the same reading as ``_speculative_max_row_length``).
        window = int(
            getattr(spec_info, "draft_token_num", getattr(spec_info, "num_tokens_per_req", 0))
            or 0
        )
        need = qsa_ring_depth_for(self.compress_ratio, window)
        depth = self._ring_depth()
        if need > depth:
            # Every row stores its key into ``req * depth + position % depth`` before the
            # groups the window closes are compressed from the ring; a window wider than
            # ``depth - ratio + 1`` overwrites members of such a group within one forward.
            raise NotImplementedError(
                f"Qwen QSA pending index-key ring has {depth} rows per request "
                f"(compress ratio {self.compress_ratio}); a speculative window of "
                f"{window} tokens needs {need}. The pool sizes the ring from "
                "--speculative-num-draft-tokens / --speculative-num-steps at boot "
                "(model_runner_kv_cache_mixin._qsa_ring_depth_for_server)"
            )

    @staticmethod
    def _speculative_max_row_length(forward_batch, sequence_lengths) -> int:
        """Sync-free host-side over-bound for the token-slot gather width:
        request length plus the draft window covers every speculative row."""
        seq_lens_cpu = forward_batch.seq_lens_cpu
        if seq_lens_cpu is None or seq_lens_cpu.numel() == 0:
            logger.warning_once(
                "QSA speculative metadata without CPU request lengths: the "
                "token-slot bound reads them back once per forward"
            )
            return max(1, int(sequence_lengths.max()))
        spec_info = forward_batch.spec_info
        # Target verify exposes ``draft_token_num`` while draft-extend exposes
        # ``num_tokens_per_req`` (upstream form; EagleDraftExtendInput has no
        # draft_token_num). Both modes use this gather-width bound.
        draft_window = int(
            getattr(spec_info, "draft_token_num", getattr(spec_info, "num_tokens_per_req", 0))
            or 0
        )
        return max(1, int(seq_lens_cpu.max()) + draft_window)

    @staticmethod
    def _speculative_row_to_request(forward_batch, num_rows: int) -> torch.Tensor:
        batch_size = int(forward_batch.req_pool_indices.numel())
        if batch_size == 0:
            if num_rows == 0:
                return torch.zeros(
                    0,
                    dtype=torch.long,
                    device=forward_batch.req_pool_indices.device,
                )
            raise ValueError(
                "QSA speculative query rows cannot be mapped to an empty batch: "
                f"rows={num_rows}"
            )
        extend_seq_lens = getattr(forward_batch, "extend_seq_lens", None)
        if extend_seq_lens is not None:
            # DP token padding rows belong to no request; alias them to request row 0,
            # as the CUDA-graph layout does, so gathers stay in bounds.
            repeats = extend_seq_lens[:batch_size].to(dtype=torch.long)
            # formhp-pfgap-1110: the rows of the extend mapping from the batch's HOST lengths when it carries them -- ``repeats.sum().item()``
            # and a ``repeat_interleave`` without ``output_size`` are each a device read (a host wait for every kernel queued before it) once
            # per eager verify / draft-extend forward; ``output_size`` makes the interleave sync-free. No host mirror: the old reads.
            host_lens = _host_ints(getattr(forward_batch, "extend_seq_lens_cpu", None), batch_size)
            host_rows = None if host_lens is None else int(sum(host_lens))
            real_rows = host_rows if host_rows is not None else int(repeats.sum().item())
            if real_rows > num_rows:
                raise ValueError(
                    "QSA speculative query rows are fewer than the extend "
                    f"mapping: rows={num_rows}, mapped={real_rows}"
                )
            row_to_request = torch.repeat_interleave(
                torch.arange(
                    batch_size,
                    dtype=torch.long,
                    device=forward_batch.req_pool_indices.device,
                ),
                repeats,
                **({} if host_rows is None else {"output_size": host_rows}),
            )
            padding = num_rows - real_rows
            if padding:
                row_to_request = torch.cat(
                    [
                        row_to_request,
                        row_to_request.new_zeros(padding),
                    ]
                )
            return row_to_request
        if num_rows % batch_size != 0:
            raise ValueError(
                "QSA speculative query rows cannot be mapped to requests: "
                f"rows={num_rows}, batch={batch_size}"
            )
        return torch.arange(
            batch_size,
            dtype=torch.long,
            device=forward_batch.req_pool_indices.device,
        ).repeat_interleave(num_rows // batch_size)

    @staticmethod
    def _as_cpu_int_tensor(values, size: int) -> torch.Tensor:
        if isinstance(values, torch.Tensor):
            return values[:size].detach().cpu().to(torch.int32)
        return torch.tensor(values[:size], dtype=torch.int32)

    @classmethod
    def _graph_speculative_layout(
        cls,
        bs: int,
        num_tokens: int,
        req_pool_indices: torch.Tensor,
        seq_lens_cpu,
        forward_mode,
        spec_info,
        num_padding: int = 0,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        base_lengths = cls._as_cpu_int_tensor(seq_lens_cpu, bs)
        if forward_mode.is_target_verify():
            extend_len = int(spec_info.draft_token_num)
            extend_lengths = torch.full((bs,), extend_len, dtype=torch.int32)
        else:
            extend_lengths_cpu = getattr(spec_info, "extend_seq_lens_cpu", None)
            if extend_lengths_cpu is not None:
                extend_lengths = cls._as_cpu_int_tensor(extend_lengths_cpu, bs)
                if extend_lengths.numel() < bs:
                    extend_lengths = torch.cat(
                        [
                            extend_lengths,
                            torch.zeros(bs - extend_lengths.numel(), dtype=torch.int32),
                        ]
                    )
            else:
                extend_lengths = torch.full(
                    (bs,), num_tokens // max(bs, 1), dtype=torch.int32
                )
        num_padding = max(0, min(int(num_padding), bs))
        if num_padding:
            extend_lengths = extend_lengths.clone()
            extend_lengths[bs - num_padding :] = 0
        effective_lengths = (
            base_lengths + extend_lengths
            if forward_mode.is_target_verify()
            else base_lengths
        )

        row_lengths = []
        row_prefix_lengths = []
        for seq_len, extend_len in zip(
            effective_lengths.tolist(), extend_lengths.tolist()
        ):
            prefix_len = max(int(seq_len) - int(extend_len), 0)
            row_lengths.append(
                torch.arange(
                    prefix_len + 1,
                    prefix_len + int(extend_len) + 1,
                    dtype=torch.int32,
                ).clamp_max(int(seq_len))
            )
            row_prefix_lengths.append(
                torch.full((int(extend_len),), prefix_len, dtype=torch.int32)
            )
        row_lengths = (
            torch.cat(row_lengths) if row_lengths else torch.empty(0, dtype=torch.int32)
        )
        row_prefix_lengths = (
            torch.cat(row_prefix_lengths)
            if row_prefix_lengths
            else torch.empty(0, dtype=torch.int32)
        )
        actual_rows = row_lengths.numel()
        if actual_rows > num_tokens:
            raise ValueError(
                "QSA CUDA graph speculative layout has inconsistent token count: "
                f"capacity={num_tokens}, actual={actual_rows}"
            )
        repeats = extend_lengths.to(device=req_pool_indices.device, dtype=torch.long)
        row_req_pool_indices = torch.repeat_interleave(req_pool_indices[:bs], repeats)
        # A draft-extend replay may hold fewer accepted rows than the captured shape;
        # the runner packs real rows first, so give the tail inert metadata.
        padding = num_tokens - actual_rows
        if padding:
            row_lengths = torch.cat(
                [row_lengths, torch.ones(padding, dtype=torch.int32)]
            )
            row_prefix_lengths = torch.cat(
                [row_prefix_lengths, torch.zeros(padding, dtype=torch.int32)]
            )
            dummy_req = (
                req_pool_indices[0]
                if req_pool_indices.numel()
                else torch.zeros((), dtype=torch.int32, device=req_pool_indices.device)
            )
            row_req_pool_indices = torch.cat(
                [
                    row_req_pool_indices,
                    dummy_req.to(row_req_pool_indices.dtype).expand(padding),
                ]
            )
        return row_lengths, row_req_pool_indices, row_prefix_lengths

    def _empty_metadata(self, forward_batch) -> QwenSparseAttnMetadata:
        """Well-formed zero-row metadata for IDLE/zero-request forwards."""

        device = forward_batch.seq_lens.device
        sequence_lengths = torch.zeros(0, dtype=torch.int32, device=device)
        token_to_batch_idx = torch.zeros(0, dtype=torch.int32, device=device)
        token_slot_table = torch.zeros((0, 1), dtype=torch.int32, device=device)
        out_cache_loc = getattr(forward_batch, "out_cache_loc", None)
        if out_cache_loc is None:
            out_cache_loc = torch.zeros(0, dtype=torch.int64, device=device)
        indexer_metadata = QSAIndexerMetadata(
            sequence_lengths=sequence_lengths,
            token_to_batch_idx=token_to_batch_idx,
            token_slot_table=token_slot_table,
            out_cache_loc=out_cache_loc,
            token_to_kv_pool=self.token_to_kv_pool,
            compress_ratio=self.token_to_kv_pool.qsa_compress_ratio,
            block_topk=self.token_to_kv_pool.qsa_block_topk,
        )
        return QwenSparseAttnMetadata(
            sequence_lengths=sequence_lengths,
            token_to_batch_idx=token_to_batch_idx,
            token_slot_table=token_slot_table,
            indexer_metadata=indexer_metadata,
            row_req_pool_indices=torch.zeros(0, dtype=torch.int32, device=device),
        )

    @staticmethod
    def _qsa_write_plan(
        *,
        token_slot_table,
        start_blocks,
        end_blocks,
        capacity,
        compress_ratio,
        row_token_starts=None,
        prefix_lens=None,
        compressed_capacity=None,
    ):
        """Compact per-row block ranges into ``capacity`` write entries,
        a shape-derived bound (no sync); padding writes the inert reserved slot 0."""
        device = token_slot_table.device
        # The table width is a host-side bound;
        # assert on device so a short table fails loudly without a sync.
        torch._assert_async(
            (end_blocks * compress_ratio <= token_slot_table.shape[1]).all(),
            "QSA-TABLE-WIDTH: end_blocks*ratio exceeds token_slot_table width",
        )
        counts = (end_blocks - start_blocks).clamp_min(0)
        ends = torch.cumsum(counts, 0)
        starts = ends - counts
        entries = torch.arange(capacity, dtype=torch.long, device=device)
        # Which row owns each compacted entry, and its ordinal within the row.
        rows = torch.searchsorted(ends, entries, right=True)
        valid = entries < ends[-1] if counts.numel() else entries < 0
        rows = torch.where(valid, rows.clamp_max(max(counts.numel() - 1, 0)), 0)
        blocks = torch.where(valid, start_blocks[rows] + entries - starts[rows], 0)
        raw_locs = token_slot_table[rows, blocks * compress_ratio].long() // compress_ratio
        if compressed_capacity is not None:
            # formhp-xid-door-1111 (A): a write slot outside the compressed buffer (all layers in ONE flat allocation) writes the inert slot 0 and is counted
            from flliper.srt.layers.attention.qsa import oob_door

            raw_locs = oob_door.guard_values(raw_locs, int(compressed_capacity), device, valid)
        write_locs = torch.where(
            valid,
            raw_locs,
            torch.zeros_like(blocks),
        ).to(torch.int32)
        group_end_positions = blocks * compress_ratio + (compress_ratio - 1)
        member_rows = None
        if row_token_starts is not None:
            # member_rows index this forward's packed token rows;
            # the chunk is group-aligned, so a group starts at block * ratio - prefix.
            member_rows = torch.where(
                valid,
                row_token_starts[rows] + blocks * compress_ratio - prefix_lens[rows],
                torch.zeros_like(blocks),
            )
        return write_locs, group_end_positions, rows, member_rows

    def _qsa_build_write_plan(
        self,
        *,
        forward_batch,
        speculative_paged: bool,
        token_slot_table,
        sequence_lengths,
    ):
        ratio = self.token_to_kv_pool.qsa_compress_ratio
        lengths = sequence_lengths.long()
        end_blocks = lengths // ratio
        if forward_batch.forward_mode.is_decode() or speculative_paged:
            # A paged row compresses exactly the block its length completes;
            # its members come from the per-request pending ring.
            start_blocks = end_blocks - (lengths % ratio == 0).long()
            return self._qsa_write_plan(
                token_slot_table=token_slot_table,
                start_blocks=start_blocks,
                end_blocks=end_blocks,
                capacity=int(lengths.numel()),
                compress_ratio=ratio,
                compressed_capacity=int(self.token_to_kv_pool.qsa_compressed_capacity),
            )
        extend_lens = forward_batch.extend_seq_lens
        if extend_lens is None:
            raise ValueError("QSA extend write plan requires extend_seq_lens")
        extend_lens = extend_lens.long()[: lengths.numel()]
        prefix_lens = (lengths - extend_lens).clamp_min(0)
        # Prefix sharing is page-granular and the page is a ratio
        # multiple, so a matched prefix always covers whole groups. A
        # misaligned prefix would leave a shared group half-written.
        # K11: the HOST lengths name the row before any kernel runs; the device
        # assert stays as the backstop for a batch without host lengths.
        qsa_check_prefix_grain(forward_batch, ratio, int(lengths.numel()))
        # S37: the decode TAIL rows of a MIXED forward are no extends -- they take no part in the extend plan (their
        # group is compressed from the ring, ``_qsa_mixed_tail_plan``) and are exempt from the grain backstop
        tail = qsa_mixed_tail_mask(forward_batch, extend_lens)
        aligned = prefix_lens % ratio == 0
        torch._assert_async(
            (aligned if tail is None else (aligned | tail)).all(),
            "QSA-PREFIX-GRAIN: an extend prefix splits a compressed group",
        )
        start_blocks = prefix_lens // ratio
        if tail is not None:
            start_blocks = torch.where(tail, end_blocks, start_blocks)
        # Each row spans at most ceil(extend_len / ratio) blocks, so the
        # token count and row count bound the plan without a sync.
        capacity = int(forward_batch.input_ids.numel()) // ratio + int(lengths.numel())
        row_token_starts = torch.cumsum(extend_lens, 0) - extend_lens
        return self._qsa_write_plan(
            token_slot_table=token_slot_table,
            start_blocks=start_blocks,
            end_blocks=end_blocks,
            capacity=capacity,
            compress_ratio=ratio,
            row_token_starts=row_token_starts,
            prefix_lens=prefix_lens,
            compressed_capacity=int(self.token_to_kv_pool.qsa_compressed_capacity),
        )

    def _qsa_mixed_tail_plan(self, *, forward_batch, token_slot_table, sequence_lengths):
        """S37: the DECODE write plan of a MIXED forward's tail rows -- each closes at most the group its length
        completes (``start = end - (len % ratio == 0)``, the decode rule of ``_qsa_build_write_plan``), members
        from the pending ring. ``(write_locs, group_end_positions, rows, tail_mask)`` or None when the forward
        has no tails."""
        extend_lens = forward_batch.extend_seq_lens
        if extend_lens is None:
            return None
        lengths = sequence_lengths.long()
        tail = qsa_mixed_tail_mask(forward_batch, extend_lens.long()[: lengths.numel()])
        if tail is None:
            return None
        ratio = self.token_to_kv_pool.qsa_compress_ratio
        end_blocks = lengths // ratio
        start_blocks = torch.where(tail, end_blocks - (lengths % ratio == 0).long(), end_blocks)
        write_locs, group_positions, rows, _ = self._qsa_write_plan(
            token_slot_table=token_slot_table,
            start_blocks=start_blocks,
            end_blocks=end_blocks,
            capacity=int(lengths.numel()),
            compress_ratio=ratio,
            compressed_capacity=int(self.token_to_kv_pool.qsa_compressed_capacity),
        )
        return write_locs, group_positions, rows, tail

    def _metadata_from_forward_batch(self, forward_batch) -> QwenSparseAttnMetadata:
        self._require_chain_speculation(
            forward_batch.forward_mode,
            getattr(forward_batch, "spec_info", None),
        )
        if self.device is None:
            self.device = forward_batch.seq_lens.device
        if not self.max_context_len:
            self.max_context_len = self.req_to_token.shape[1]
        if forward_batch.forward_mode.is_idle() or forward_batch.seq_lens.numel() == 0:
            # DP idle forwards reach metadata init even though layers skip attention;
            # so do the zero-row DECODE steps the MTP wrapper makes of them.
            return self._empty_metadata(forward_batch)
        original_mode = getattr(forward_batch, "_original_forward_mode", None)
        if original_mode is not None and self._is_speculative_paged_mode(original_mode):
            # DP MAX_LEN pseudo-extend sets extend_seq_lens == 1 per request,
            # losing the draft fan-out this mapping needs.
            raise ValueError(
                "QSA cannot build metadata for DP MAX_LEN pseudo-extend of "
                f"speculative mode {original_mode}: token rows would be "
                "mis-mapped to requests"
            )
        speculative_paged = self._is_speculative_paged_mode(forward_batch.forward_mode)
        seq_lens_host = None  # formhp-pfgap-1110: the extend batch's lengths on the host (the indexer's packed-key gather reads them)
        if speculative_paged:
            logical_positions = forward_batch.positions
            if logical_positions.ndim == 2:
                logical_positions = logical_positions[0]
            logical_positions = logical_positions.flatten()
            sequence_lengths = (logical_positions + 1).to(torch.int32)
            row_to_request = self._speculative_row_to_request(
                forward_batch, logical_positions.numel()
            )
            row_req_pool_indices = forward_batch.req_pool_indices.index_select(
                0, row_to_request
            )
            max_length = self._speculative_max_row_length(
                forward_batch, sequence_lengths
            )
            token_slot_table = self.req_to_token[
                row_req_pool_indices.long(), :max_length
            ].to(torch.int32)
            token_to_batch_idx = torch.arange(
                sequence_lengths.numel(),
                device=sequence_lengths.device,
                dtype=torch.int32,
            )
        else:
            sequence_lengths = forward_batch.seq_lens.to(torch.int32)
            batch_size = sequence_lengths.numel()
            if forward_batch.seq_lens_cpu is not None:
                max_length = int(max(qsa_forward_lens(forward_batch)[:batch_size]))  # formhp-qsalens-1102 (host list unless a side read is live)
                if forward_batch.forward_mode.is_extend():
                    seq_lens_host = tuple(int(x) for x in qsa_forward_lens(forward_batch)[:batch_size])  # formhp-pfgap-1110
            else:
                max_length = int(sequence_lengths.max())
            row_req_pool_indices = forward_batch.req_pool_indices[:batch_size]
            token_slot_table = self.req_to_token[
                row_req_pool_indices.long(), :max_length
            ].to(torch.int32)
            positions = forward_batch.positions
            num_position_tokens = (
                positions.shape[-1] if positions.ndim == 2 else positions.numel()
            )
            if forward_batch.forward_mode.is_decode():
                if num_position_tokens != batch_size:
                    raise ValueError(
                        "QSA decode requires exactly one query row per request: "
                        f"rows={num_position_tokens}, batch={batch_size}"
                    )
                token_to_batch_idx = torch.arange(
                    batch_size,
                    device=sequence_lengths.device,
                    dtype=torch.int32,
                )
            else:
                extend_seq_lens = forward_batch.extend_seq_lens
                if extend_seq_lens is None:
                    raise ValueError("QSA extend metadata requires extend_seq_lens")
                # formhp-pf2b-nosync-1124 (101): the output size is known on the host (the batch's own extend_seq_lens_cpu, the same lengths) --
                # without it repeat_interleave reads the repeats' sum back from the card, i.e. waits for everything queued on the stream before
                # (one such wait per layer and micro-batch of a PF2b stage pass: the stage thread and its card took turns instead of overlapping)
                _ext_cpu = getattr(forward_batch, "extend_seq_lens_cpu", None)
                _known = (
                    {"output_size": int(sum(int(v) for v in _ext_cpu))}
                    if _ext_cpu is not None and len(_ext_cpu) == int(batch_size)
                    and _pf2b_nosync_osize()
                    else {}
                )
                token_to_batch_idx = torch.repeat_interleave(
                    torch.arange(
                        batch_size,
                        device=sequence_lengths.device,
                        dtype=torch.int32,
                    ),
                    extend_seq_lens.to(torch.long),
                    **_known,
                )
                # More mapped rows than physical would index past them;
                # fewer is fine (DP MAX_LEN padding is trimmed downstream).
                if token_to_batch_idx.numel() > num_position_tokens:
                    raise ValueError(
                        "QSA extend request mapping exceeds token rows: "
                        f"mapping={token_to_batch_idx.numel()}, "
                        f"positions={num_position_tokens}"
                    )
        decode_page_table = None
        decode_lengths = None
        decode_logical_positions = None
        pending_ring_slots = None
        compress_group_ring_locs = None
        extend_rope_matrix = None
        write_locs, group_positions, group_sequence_ids, group_member_rows = (
            self._qsa_build_write_plan(
                forward_batch=forward_batch,
                speculative_paged=speculative_paged,
                token_slot_table=token_slot_table,
                sequence_lengths=sequence_lengths,
            )
        )
        decode_like = speculative_paged or forward_batch.forward_mode.is_decode()
        tail_plan = None
        if not decode_like:
            tail_plan = self._qsa_mixed_tail_plan(
                forward_batch=forward_batch,
                token_slot_table=token_slot_table,
                sequence_lengths=sequence_lengths,
            )
        ring_always_rows = tail_plan[3] if tail_plan is not None else None
        tail_write_locs = None
        tail_group_ring_locs = None
        if decode_like:
            decode_logical_positions = (
                logical_positions.to(torch.int32)
                if speculative_paged
                else sequence_lengths - 1
            )
            ring_logical_positions = decode_logical_positions
        else:
            extend_positions = forward_batch.positions
            if extend_positions.ndim == 2:
                extend_positions = extend_positions[0]
            ring_logical_positions = extend_positions.flatten()[
                : token_to_batch_idx.numel()
            ]
        if not self.should_reuse_mtp_sparse_indices(forward_batch):
            if decode_like:
                pool = self.token_to_kv_pool
                decode_page_table, decode_lengths = compressed_decode_view(
                    num_pages=int(pool.qsa_compressed_capacity) // int(pool.qsa_compressed_page_size),
                    compressed_page_size=pool.qsa_compressed_page_size,
                    compress_ratio=pool.qsa_compress_ratio,
                    sequence_lengths=sequence_lengths,
                    token_slot_table=token_slot_table,
                )
            pending_ring_slots = build_pending_ring_slots(
                token_to_batch_idx=token_to_batch_idx,
                req_pool_indices=row_req_pool_indices,
                sequence_lengths=sequence_lengths,
                logical_positions=ring_logical_positions,
                compress_ratio=self.compress_ratio,
                ring_depth=self._ring_depth(),
                is_extend=group_member_rows is not None,
                always_rows=ring_always_rows,
            )
            if tail_plan is not None and tail_plan[0].numel():
                # S37: the tails' groups, members from the ring (the decode branch below, for these rows)
                tail_write_locs = tail_plan[0]
                tail_group_ring_locs = build_group_ring_slots(
                    req_pool_indices=row_req_pool_indices,
                    group_end_positions=tail_plan[1].long(),
                    sequence_ids=tail_plan[2].long(),
                    compress_ratio=self.compress_ratio,
                    ring_depth=self._ring_depth(),
                )
            if write_locs.numel():
                if group_member_rows is not None:
                    rope_source = (
                        forward_batch.mrope_positions
                        if forward_batch.mrope_positions is not None
                        else forward_batch.positions
                    )
                    extend_rope_matrix = build_rope_position_matrix(
                        rope_source, token_to_batch_idx.numel()
                    )
                else:
                    compress_group_ring_locs = build_group_ring_slots(
                        req_pool_indices=row_req_pool_indices,
                        group_end_positions=group_positions.long(),
                        sequence_ids=group_sequence_ids.long(),
                        compress_ratio=self.compress_ratio,
                        ring_depth=self._ring_depth(),
                    )
        indexer_metadata = QSAIndexerMetadata(
            sequence_lengths=sequence_lengths,
            token_to_batch_idx=token_to_batch_idx,
            token_slot_table=token_slot_table,
            out_cache_loc=forward_batch.out_cache_loc,
            token_to_kv_pool=self.token_to_kv_pool,
            compress_ratio=self.token_to_kv_pool.qsa_compress_ratio,
            block_topk=self.token_to_kv_pool.qsa_block_topk,
            req_pool_indices=row_req_pool_indices,
            write_locs=write_locs,
            compress_group_positions=group_positions,
            compress_sequence_ids=group_sequence_ids,
            compress_member_rows=group_member_rows,
            decode_page_table=decode_page_table,
            decode_lengths=decode_lengths,
            decode_logical_positions=decode_logical_positions,
            pending_ring_slots=pending_ring_slots,
            compress_group_ring_locs=compress_group_ring_locs,
            extend_rope_matrix=extend_rope_matrix,
            ring_always_rows=ring_always_rows,
            tail_write_locs=tail_write_locs,
            tail_group_ring_locs=tail_group_ring_locs,
            sequence_lengths_cpu=seq_lens_host,
            prefill_plan={} if seq_lens_host is not None else None,
        )
        return QwenSparseAttnMetadata(
            sequence_lengths=sequence_lengths,
            token_to_batch_idx=token_to_batch_idx,
            token_slot_table=token_slot_table,
            indexer_metadata=indexer_metadata,
            row_req_pool_indices=row_req_pool_indices,
        )

    def init_forward_metadata(self, forward_batch):
        if forward_batch.forward_mode.is_idle():
            self.forward_metadata = None
            return
        self.forward_metadata = self._metadata_from_forward_batch(forward_batch)

    def init_forward_metadata_out_graph(
        self,
        forward_batch,
        in_capture: bool = False,
    ):
        if in_capture:
            num_tokens = (
                forward_batch.input_ids.shape[0]
                if self._is_speculative_paged_mode(forward_batch.forward_mode)
                else forward_batch.batch_size
            )
            self._capture_cuda_graph_metadata(
                bs=forward_batch.batch_size,
                num_tokens=num_tokens,
                req_pool_indices=forward_batch.req_pool_indices,
                seq_lens=forward_batch.seq_lens,
                forward_mode=forward_batch.forward_mode,
                spec_info=forward_batch.spec_info,
            )
        else:
            num_padding = getattr(forward_batch, "num_padding", None)
            self._replay_cuda_graph_metadata(
                bs=forward_batch.batch_size,
                req_pool_indices=forward_batch.req_pool_indices,
                seq_lens=forward_batch.seq_lens,
                forward_mode=forward_batch.forward_mode,
                spec_info=forward_batch.spec_info,
                seq_lens_cpu=forward_batch.seq_lens_cpu,
                num_padding=num_padding if num_padding is not None else 0,
            )

    def init_cuda_graph_state(self, max_bs: int, max_num_tokens: int) -> None:
        if self.device is None:
            raise RuntimeError(
                "QSA backend requires a ModelRunner to initialize CUDA graph state"
            )
        self._cuda_graph_max_tokens = max_num_tokens
        max_blocks = math.ceil(self.max_context_len / self.compress_ratio)
        max_pages = max(
            1,
            math.ceil(max_blocks / self.token_to_kv_pool.qsa_compressed_page_size),
        )
        self._graph_seq_lens = torch.zeros(
            max_num_tokens, dtype=torch.int32, device=self.device
        )
        self._graph_token_to_batch = torch.arange(
            max_num_tokens, dtype=torch.int32, device=self.device
        )
        self._graph_cu_seqlens_q = torch.arange(
            max_num_tokens + 1, dtype=torch.int32, device=self.device
        )
        self._graph_fa2_valid_counts = torch.zeros(
            max_num_tokens, dtype=torch.int32, device=self.device
        )
        self._graph_fa2_cu_seqlens_k = torch.zeros(
            max_num_tokens + 1, dtype=torch.int32, device=self.device
        )
        self._graph_write_locs = torch.zeros(
            max_num_tokens, dtype=torch.int32, device=self.device
        )
        self._graph_compressed_page_table = torch.zeros(
            (max_num_tokens, max_pages), dtype=torch.int32, device=self.device
        )
        self._graph_compressed_lengths = torch.zeros(
            max_num_tokens, dtype=torch.int32, device=self.device
        )
        self._graph_prefix_lengths = torch.zeros(
            max_num_tokens, dtype=torch.int32, device=self.device
        )
        self._graph_dummy_token_slot_table = torch.zeros(
            (max_num_tokens, 1), dtype=torch.int32, device=self.device
        )
        self._graph_dummy_out_cache_loc = torch.zeros(
            max_num_tokens, dtype=torch.int64, device=self.device
        )
        self._graph_row_req_pool_indices = torch.zeros(
            max_num_tokens, dtype=torch.int32, device=self.device
        )
        self._graph_logical_positions = torch.zeros(
            max_num_tokens, dtype=torch.int32, device=self.device
        )
        self._graph_state_slots = torch.zeros(
            max_num_tokens, dtype=torch.int64, device=self.device
        )
        self._graph_ring_group_locs = torch.zeros(
            (max_num_tokens, self.compress_ratio),
            dtype=torch.int32,
            device=self.device,
        )
        # Two pinned halves: when a replay refills the pinned buffer,
        # the previous async HtoD copy from it may still be queued.
        self._graph_extend_lens = torch.zeros(
            max_bs, dtype=torch.int32, device=self.device
        )
        self._graph_extend_lens_pin = [
            torch.zeros(max_bs, dtype=torch.int32, pin_memory=True) for _ in range(2)
        ]
        self._extend_lens_pin_idx = 0

    def _capture_cuda_graph_metadata(
        self,
        *,
        bs,
        num_tokens,
        req_pool_indices,
        seq_lens,
        forward_mode,
        spec_info,
    ) -> None:
        self._require_chain_speculation(forward_mode, spec_info)
        if self.token_to_kv_pool is None:
            self.token_to_kv_pool = getattr(self.runner, "token_to_kv_pool", None)
        if self.req_to_token is None:
            req_pool = getattr(self.runner, "req_to_token_pool", None)
            self.req_to_token = getattr(req_pool, "req_to_token", None)
            self.req_to_token_pool = req_pool
        if self._graph_seq_lens is None or self.token_to_kv_pool is None:
            raise RuntimeError("QSA CUDA graph state is not initialized")
        pool = self.token_to_kv_pool
        speculative_paged = self._is_speculative_paged_mode(forward_mode)
        metadata_rows = num_tokens if speculative_paged else bs
        if speculative_paged:
            row_lengths, row_req_pool_indices, row_prefix_lengths = (
                self._graph_speculative_layout(
                    bs,
                    num_tokens,
                    req_pool_indices,
                    seq_lens[:bs].detach().cpu(),
                    forward_mode,
                    spec_info,
                    num_padding=bs,
                )
            )
            self._graph_prefix_lengths[:metadata_rows].copy_(
                row_prefix_lengths.to(device=self.device)
            )
            self._graph_seq_lens[:metadata_rows].copy_(
                row_lengths.to(device=self.device)
            )
            self._graph_row_req_pool_indices[:metadata_rows].copy_(
                row_req_pool_indices.to(torch.int32)
            )
        else:
            self._graph_seq_lens[:bs].copy_(seq_lens[:bs].to(torch.int32))
            self._graph_row_req_pool_indices[:bs].copy_(
                req_pool_indices[:bs].to(torch.int32)
            )
            self._graph_prefix_lengths[:bs].copy_(
                (seq_lens[:bs] - 1).clamp_min(0).to(torch.int32)
            )
        indexer_metadata = QSAIndexerMetadata(
            sequence_lengths=self._graph_seq_lens[:metadata_rows],
            token_to_batch_idx=self._graph_token_to_batch[:metadata_rows],
            token_slot_table=self._graph_dummy_token_slot_table[:metadata_rows],
            out_cache_loc=self._graph_dummy_out_cache_loc[:metadata_rows],
            token_to_kv_pool=pool,
            compress_ratio=pool.qsa_compress_ratio,
            block_topk=pool.qsa_block_topk,
            req_pool_indices=self._graph_row_req_pool_indices[:metadata_rows],
            is_cuda_graph=True,
            graph_write_locs=self._graph_write_locs[:metadata_rows],
            graph_compressed_page_table=self._graph_compressed_page_table[
                :metadata_rows
            ],
            graph_compressed_lengths=self._graph_compressed_lengths[:metadata_rows],
            graph_prefix_lengths=self._graph_prefix_lengths[:metadata_rows],
            decode_logical_positions=self._graph_logical_positions[:metadata_rows],
            pending_ring_slots=self._graph_state_slots[:metadata_rows],
            graph_ring_group_locs=self._graph_ring_group_locs[:metadata_rows],
        )
        metadata = QwenSparseAttnMetadata(
            sequence_lengths=self._graph_seq_lens[:metadata_rows],
            token_to_batch_idx=self._graph_token_to_batch[:metadata_rows],
            token_slot_table=self._graph_dummy_token_slot_table[:metadata_rows],
            indexer_metadata=indexer_metadata,
            row_req_pool_indices=self._graph_row_req_pool_indices[:metadata_rows],
            is_cuda_graph=True,
            fa2_valid_counts=self._graph_fa2_valid_counts[:metadata_rows],
            fa2_cu_seqlens_k=self._graph_fa2_cu_seqlens_k[: metadata_rows + 1],
            fa2_cu_seqlens_q=self._graph_cu_seqlens_q[: metadata_rows + 1],
        )
        self._cuda_graph_metadata[(forward_mode, bs)] = metadata
        self.forward_metadata = metadata

    def _replay_cuda_graph_metadata(
        self,
        *,
        bs,
        req_pool_indices,
        seq_lens,
        forward_mode,
        spec_info,
        seq_lens_cpu,
        num_padding: int = 0,
    ) -> None:
        self._require_chain_speculation(forward_mode, spec_info)
        metadata = self._cuda_graph_metadata[(forward_mode, bs)]
        # Compressed addressing is arithmetic over req_to_token; pure reads below.
        if self._can_replay_with_gpu_kernels(metadata, seq_lens):
            self._replay_cuda_graph_metadata_gpu(
                metadata,
                bs=bs,
                req_pool_indices=req_pool_indices,
                seq_lens=seq_lens,
                forward_mode=forward_mode,
                spec_info=spec_info,
                seq_lens_cpu=seq_lens_cpu,
                num_padding=num_padding,
            )
            self.forward_metadata = metadata
            return
        # Host-fallback staging only (non-CUDA pools): an explicit slow-path readback, never the serving path. nemochonk-1224: the REAL lengths, as the kernels above read
        # them -- the host's (``seq_lens_cpu``) are the scheduler's bound, ahead of them by a round's rows: every group key of a round landed in a later group's place, and nothing said so.
        seq_lens_cpu = seq_lens[:bs].cpu()
        if self._is_speculative_paged_mode(forward_mode):
            row_lengths, row_req_pool_indices, row_prefix_lengths = (
                self._graph_speculative_layout(
                    bs,
                    metadata.sequence_lengths.numel(),
                    req_pool_indices,
                    seq_lens_cpu,
                    forward_mode,
                    spec_info,
                    num_padding=num_padding or 0,
                )
            )
            metadata.sequence_lengths.copy_(row_lengths.to(device=self.device))
            metadata.row_req_pool_indices.copy_(row_req_pool_indices.to(torch.int32))
            metadata.indexer_metadata.graph_prefix_lengths.copy_(
                row_prefix_lengths.to(device=self.device)
            )
        else:
            metadata.sequence_lengths.copy_(seq_lens[:bs].to(torch.int32))
            metadata.row_req_pool_indices.copy_(req_pool_indices[:bs].to(torch.int32))
            metadata.indexer_metadata.graph_prefix_lengths.copy_(
                (seq_lens[:bs] - 1).clamp_min(0).to(torch.int32)
            )
        self._update_qsa_cuda_graph_metadata(
            metadata.indexer_metadata, metadata.row_req_pool_indices
        )
        self.forward_metadata = metadata

    def _can_replay_with_gpu_kernels(self, metadata, seq_lens) -> bool:
        if self.req_to_token is None:
            return False
        from flliper.srt.layers.attention.qsa.graph_metadata import (
            supports_graph_metadata_kernels,
        )

        return seq_lens.is_cuda and supports_graph_metadata_kernels(
            metadata.indexer_metadata.token_to_kv_pool, seq_lens.device
        )

    def _stage_extend_lens(self, spec_info, bs: int, num_tokens: int):

        extend_lens = getattr(spec_info, "extend_seq_lens_tensor", None)
        if extend_lens is not None and extend_lens.numel() >= bs:
            return extend_lens[:bs]
        pin = self._graph_extend_lens_pin[self._extend_lens_pin_idx]
        self._extend_lens_pin_idx = 1 - self._extend_lens_pin_idx
        values = getattr(spec_info, "extend_seq_lens_cpu", None)
        if values is None:
            # Mirrors the legacy fallback: an even per-request share of the
            # captured token capacity.
            pin[:bs].fill_(num_tokens // max(bs, 1))
        elif isinstance(values, torch.Tensor):
            pin[:bs].copy_(values[:bs].to(torch.int32))
        else:
            pin[:bs].copy_(torch.tensor(values[:bs], dtype=torch.int32))
        staged = self._graph_extend_lens
        staged[:bs].copy_(pin[:bs], non_blocking=True)
        return staged[:bs]

    def _replay_cuda_graph_metadata_gpu(
        self,
        metadata,
        *,
        bs,
        req_pool_indices,
        seq_lens,
        forward_mode,
        spec_info,
        seq_lens_cpu,
        num_padding: int = 0,
    ) -> None:
        """Sync-free replay refresh: nothing here may read back to the host,
        since launch_graph_metadata rebuilds every per-row graph buffer on device."""

        from flliper.srt.layers.attention.qsa.graph_metadata import (
            launch_graph_metadata,
        )

        indexer = metadata.indexer_metadata
        pool = indexer.token_to_kv_pool
        speculative = self._is_speculative_paged_mode(forward_mode)
        num_rows = metadata.sequence_lengths.numel() if speculative else bs
        num_padding = max(0, min(int(num_padding or 0), bs))
        if bs <= 0 or num_rows <= 0:
            return

        if speculative:
            if forward_mode.is_target_verify():
                mode = 1
                extend_lens = None
                extend_len = int(spec_info.draft_token_num)
            else:
                mode = 2
                extend_len = 0
                extend_lens = self._stage_extend_lens(spec_info, bs, num_rows)
        else:
            mode = 0
            extend_lens = None
            extend_len = 0
        launch_graph_metadata(
            mode=mode,
            bs=bs,
            num_rows=num_rows,
            seq_lens=seq_lens,
            req_pool_indices=req_pool_indices,
            extend_lens=extend_lens,
            extend_len=extend_len,
            num_padding=num_padding,
            metadata=metadata,
            req_to_token=self.req_to_token,
            pool=pool,
        )

    def _update_qsa_cuda_graph_metadata(
        self, metadata: QSAIndexerMetadata, req_pool_indices: torch.Tensor
    ) -> None:
        """Replay refresh for pools/devices without the graph_metadata kernels."""
        if self.req_to_token is None:
            raise RuntimeError("QSA req_to_token table is not initialized")
        pool = metadata.token_to_kv_pool
        lengths = metadata.sequence_lengths.long()
        req_indices = req_pool_indices.long()
        ratio = metadata.compress_ratio
        full_page = pool.qsa_compressed_page_size * ratio

        current_positions = (lengths - 1).clamp_min(0)
        compressed_lengths = torch.div(lengths, ratio, rounding_mode="floor")
        metadata.graph_compressed_lengths.copy_(compressed_lengths.to(torch.int32))

        # Boundary rows write their group's slot (last raw slot // ratio);
        # every other row keeps the inert reserved slot 0.
        boundary = (lengths % ratio == 0) & (lengths > 0)
        last_locs = self.req_to_token[req_indices, current_positions].long()
        from flliper.srt.layers.attention.qsa import oob_door as _oob  # formhp-xid-door-1111 (A): a write slot outside the compressed buffer writes the inert slot 0, counted

        slot_wl = _oob.guard_values(last_locs // ratio, int(pool.qsa_compressed_capacity), last_locs.device, boundary)
        write_locs = torch.where(
            boundary,
            slot_wl,
            torch.zeros_like(lengths),
        )
        metadata.graph_write_locs.copy_(write_locs.to(torch.int32))

        metadata.decode_logical_positions.copy_(current_positions.to(torch.int32))
        metadata.pending_ring_slots.copy_(
            build_pending_ring_slots(
                token_to_batch_idx=metadata.token_to_batch_idx,
                req_pool_indices=req_pool_indices,
                sequence_lengths=metadata.sequence_lengths,
                logical_positions=current_positions,
                compress_ratio=ratio,
                is_extend=False,
                ring_depth=self._ring_depth(pool),
            )
        )
        metadata.graph_ring_group_locs.copy_(
            build_group_ring_slots(
                req_pool_indices=req_pool_indices,
                group_end_positions=current_positions,
                sequence_ids=metadata.token_to_batch_idx.long(),
                compress_ratio=ratio,
                ring_depth=self._ring_depth(pool),
            ).to(torch.int32)
        )

        # Page-table entries are full-KV page ids from the token-slot rows.
        page_table = metadata.graph_compressed_page_table
        max_pages = page_table.shape[1]
        row_width_pages = self.req_to_token.shape[1] // full_page
        num_pages = min(max_pages, row_width_pages)
        table = (
            self.req_to_token[req_indices, : num_pages * full_page : full_page].long()
            // full_page
        ).clamp_min(0)
        page_table[:, :num_pages].copy_(table.to(torch.int32))

    def get_indexer_metadata(self, layer_id: int, forward_batch):
        if self.forward_metadata is None:
            self.init_forward_metadata(forward_batch)
        assert self.forward_metadata is not None
        return self.forward_metadata.indexer_metadata

    def set_mtp_shared_sparse_indices(self, state) -> None:
        self._mtp_shared_sparse_indices = state

    def should_reuse_mtp_sparse_indices(self, forward_batch) -> bool:
        """Draft decode steps reuse the draft-extend selection."""
        return (
            self._mtp_shared_sparse_indices is not None
            and forward_batch.forward_mode.is_decode()
        )

    def should_capture_mtp_sparse_indices(self, forward_batch) -> bool:
        """Capture on both draft-extend flavors (a DP MAX_LEN rewrite is neither):
        DRAFT_EXTEND_V2, and the draft runner's plain post-prefill EXTEND."""
        if self._mtp_shared_sparse_indices is None:
            return False
        if forward_batch._original_forward_mode is not None:
            return False
        mode = forward_batch.forward_mode
        return mode.is_draft_extend_v2() or mode.is_extend_without_speculative()

    def capture_mtp_sparse_indices(
        self, topk_indices: torch.Tensor, forward_batch, layer_id: int, metadata=None
    ) -> None:
        """Store each request's final accepted row as the iteration seed."""
        if topk_indices.shape[0] == 0:
            return
        if metadata is None:
            metadata = self.get_indexer_metadata(layer_id, forward_batch)
        if metadata.is_cuda_graph or forward_batch.forward_mode.is_draft_extend_v2():
            self._capture_mtp_sparse_indices_from_extend_lens(
                topk_indices, forward_batch, metadata, layer_id
            )
            return
        if metadata.req_pool_indices is None or metadata.req_pool_indices.numel() == 0:
            return
        state = self._mtp_shared_sparse_indices
        row_to_req = metadata.get_token_to_batch_idx().long()
        row_req_pool_indices = metadata.req_pool_indices[
            row_to_req[: topk_indices.shape[0]]
        ]
        is_last = torch.ones_like(row_req_pool_indices, dtype=torch.bool)
        if row_req_pool_indices.numel() > 1:
            is_last[:-1] = row_req_pool_indices[:-1] != row_req_pool_indices[1:]
        anchor_rows = is_last.nonzero().flatten()
        req_rows = row_req_pool_indices[anchor_rows]
        captured_lens = metadata.get_seqlens_expanded()[anchor_rows]
        state.capture(topk_indices[anchor_rows], req_rows, captured_lens, layer_id)

    @staticmethod
    def _capture_extend_seq_lens(forward_batch) -> torch.Tensor:
        """Same resolution order as _stage_extend_lens,
        so the capture and in-graph layout read the same replay-refreshed buffer."""
        spec_info = getattr(forward_batch, "spec_info", None)
        extend_seq_lens = getattr(spec_info, "extend_seq_lens_tensor", None)
        if extend_seq_lens is None:
            extend_seq_lens = getattr(forward_batch, "extend_seq_lens", None)
        if extend_seq_lens is None:
            raise RuntimeError(
                "QSA draft-extend capture requires GPU extend lengths "
                "(spec_info.extend_seq_lens_tensor or "
                "forward_batch.extend_seq_lens)"
            )
        return extend_seq_lens

    def _capture_mtp_sparse_indices_from_extend_lens(
        self, topk_indices, forward_batch, metadata, layer_id: int
    ) -> None:
        """DRAFT_EXTEND_V2 packs each request as [front rows][draft-window rows],
        so its last accepted row is block_end - (window - front - num_accept);
        rows with no real request (zero extend, padding slot 0) go to the trash row."""

        state = self._mtp_shared_sparse_indices
        bs = int(forward_batch.batch_size)
        if bs == 0 or forward_batch.req_pool_indices.numel() < bs:
            return
        request_extend_lens = self._capture_extend_seq_lens(forward_batch)[:bs].long()
        block_ends = request_extend_lens.cumsum(0) - 1
        spec_info = forward_batch.spec_info
        num_accept_tokens = getattr(spec_info, "num_accept_tokens", None)
        if num_accept_tokens is not None and num_accept_tokens.numel() >= bs:
            # Only EagleDraftExtendInput carries accept counts;
            # prefill-side EXTEND has no draft window, so its rows end at the seed.
            front_tokens = int(spec_info.num_front_tokens)
            anchor_rows = block_ends - (
                request_extend_lens - front_tokens - num_accept_tokens[:bs].long()
            )
        else:
            anchor_rows = block_ends
        anchor_rows = anchor_rows.clamp(min=0, max=topk_indices.shape[0] - 1)
        req_pool_rows = forward_batch.req_pool_indices[:bs].long()
        req_rows = torch.where(
            (request_extend_lens > 0) & (req_pool_rows > 0),
            req_pool_rows,
            state.trash_row,
        )
        captured_lens = metadata.get_seqlens_expanded()[anchor_rows]
        state.capture(
            topk_indices.index_select(0, anchor_rows),
            req_rows,
            captured_lens,
            layer_id,
        )

    def lookup_mtp_sparse_indices(self, forward_batch, layer_id: int) -> torch.Tensor:
        metadata = self.get_indexer_metadata(layer_id, forward_batch)
        logical_positions = metadata.decode_logical_positions
        if logical_positions is None:
            logical_positions = metadata.get_seqlens_expanded() - 1
        return self._mtp_shared_sparse_indices.lookup(
            forward_batch.req_pool_indices,
            logical_positions,
            layer_id,
        )

    def get_cuda_graph_seq_len_fill_value(self):
        return 1

    def _resolve_metadata(self, forward_batch) -> QwenSparseAttnMetadata:
        if self.forward_metadata is None:
            self.init_forward_metadata(forward_batch)
        assert self.forward_metadata is not None
        return self.forward_metadata

    @staticmethod
    def _logical_to_physical(
        logical_indices: torch.Tensor, metadata: QwenSparseAttnMetadata
    ) -> torch.Tensor:
        sequence_ids = metadata.token_to_batch_idx.long()
        if sequence_ids.numel() != logical_indices.shape[0]:
            raise ValueError("QSA top-k rows do not match query rows")
        row_lengths = metadata.sequence_lengths.to(torch.int32).index_select(
            0, sequence_ids
        )
        valid = (logical_indices >= 0) & (logical_indices < row_lengths.unsqueeze(1))
        safe = logical_indices.clamp(
            min=0, max=metadata.token_slot_table.shape[1] - 1
        ).long()
        slots = metadata.token_slot_table[sequence_ids[:, None], safe]
        return torch.where(valid, slots, torch.full_like(slots, -1)).to(torch.int32)

    def forward_extend(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer,
        forward_batch,
        save_kv_cache: bool = True,
        topk_indices: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> torch.Tensor:
        mode = _qsa_dense_check_mode()
        if not mode or topk_indices is None:
            return self._forward_extend_impl(
                q, k, v, layer, forward_batch, save_kv_cache, topk_indices, **kwargs
            )
        rows = int(topk_indices.shape[0])
        q3 = q.reshape(-1, layer.tp_q_head_num, layer.head_dim)
        eligible = _qsa_dense_check_eligible(forward_batch, rows, k) and q3.shape[0] >= rows
        ref = ref_global = None
        if eligible:
            ref = _qsa_dense_reference(q3[:rows], k, v, layer.scaling)
            kv_map = self._qsa_global_kv_map_for_layer(layer, k.shape[1])
            if kv_map is not None:
                ref_global = _qsa_dense_reference(
                    q3[:rows], k, v, layer.scaling, kv_map=kv_map
                )
        output = self._forward_extend_impl(
            q, k, v, layer, forward_batch, save_kv_cache, topk_indices, **kwargs
        )
        if ref is None:
            return output
        self._qsa_dense_check_log(
            mode, layer, forward_batch, output, ref, rows, ref_global=ref_global
        )
        chosen = ref_global if mode == "subst_global" else ref if mode == "subst" else None
        if chosen is not None and output.shape[0] >= rows:
            output = output.clone()
            output[:rows] = chosen.reshape(rows, -1).to(output.dtype)
        return output

    def _rank_local_kv_head(self, layer) -> Optional[int]:
        """kv head this rank's q heads attend to when the layer holds ALL kv
        heads under REPLICATED-KV (attn_replicated_kv_local_head), else None
        (single-head layer, no plan, or the geometry does not apply)."""
        cached = getattr(layer, "_qsa_rank_local_kv_head", "unset")
        if cached != "unset":
            return cached
        head = None
        try:
            from flliper.srt.distributed.utils import attn_replicated_kv_local_head
            from flliper.srt.runtime_context import get_parallel

            cfg = self.dcp_model_config
            total_kv = int(cfg.get_total_num_kv_heads()) if cfg is not None else 0
            if cfg is not None and int(layer.tp_k_head_num) == total_kv and total_kv > 1:
                parallel = get_parallel()
                total_q = int(cfg.hf_text_config.num_attention_heads)
                head = attn_replicated_kv_local_head(
                    total_q, total_kv, int(parallel.attn_tp_size), int(parallel.attn_tp_rank)
                )
        except Exception as exc:
            logger.warning("QSA rank-local kv head unresolved (all heads kept): %r", exc)
            head = None
        layer._qsa_rank_local_kv_head = head
        return head

    def _rank_local_kv_inputs(self, layer, k: torch.Tensor, v: torch.Tensor):
        """fn5m 19.09.: the prefix-free extend attends rank-locally with the
        forward's own k/v; under REPLICATED-KV only this rank's kv head may
        feed the kernel (its local grouping pairs the wrong head otherwise)."""
        head = self._rank_local_kv_head(layer)
        if head is None or k.dim() != 3 or k.shape[1] <= 1:
            return k, v
        return k.narrow(1, head, 1), v.narrow(1, head, 1)

    def _qsa_global_kv_map_for_layer(self, layer, total_kv_heads: int):
        """[hq_local] kv index per local q head under the GLOBAL grouping, or
        None when no shard plan is installed (then local == global)."""
        try:
            from flliper.srt.distributed.utils import tp_plan_active
            from flliper.srt.layers.attention.triton_backend import (
                _plan_aware_dcp_group_q_head_counts,
            )
            from flliper.srt.runtime_context import get_parallel

            parallel = get_parallel()
            tp_size = int(parallel.attn_tp_size)
            if tp_size <= 1 or not tp_plan_active(tp_size):
                return None
            rank = int(parallel.attn_tp_rank)
            hq = int(layer.tp_q_head_num)
            counts = _plan_aware_dcp_group_q_head_counts(
                self.dcp_model_config, tp_size, hq
            )
            if len(counts) != tp_size or int(counts[rank]) != hq:
                return None
            return _qsa_global_kv_map(
                sum(int(c) for c in counts[:rank]), hq, sum(int(c) for c in counts), total_kv_heads
            )
        except Exception as exc:  # diagnostics never kill the forward
            logger.warning("QSA-DENSE-CHECK global map unavailable: %r", exc)
            return None

    def _qsa_dense_check_log(
        self, mode, layer, forward_batch, output, ref, rows, ref_global=None
    ):
        if _QSA_DENSE_CHECK_LOGS[0] >= 240:
            return
        _QSA_DENSE_CHECK_LOGS[0] += 1
        try:
            a = output[:rows].float().reshape(rows, -1)
            b = ref.float().reshape(rows, -1)
            diff = (a - b).abs()
            cos = F.cosine_similarity(a, b, dim=-1)
            gtxt = ""
            if ref_global is not None:
                c = ref_global.float().reshape(rows, -1)
                dg = (a - c).abs()
                cg = F.cosine_similarity(a, c, dim=-1)
                gtxt = (
                    f" GLOBAL: max_abs={float(dg.max()):.4g} mean_abs={float(dg.mean()):.4g}"
                    f" cos_mean={float(cg.mean()):.4f} cos_min={float(cg.min()):.4f}"
                    f" local_vs_global_max_abs={float((b - c).abs().max()):.4g}"
                )
            pool = self.token_to_kv_pool
            loc = getattr(forward_batch, "out_cache_loc", None)
            loc_min = int(loc.min()) if loc is not None and loc.numel() else -1
            loc_max = int(loc.max()) if loc is not None and loc.numel() else -1
            logger.warning(
                "QSA-DENSE-CHECK mode=%s draft=%s layer=%d fmode=%s rows=%d hq=%d hkv=%d "
                "max_abs=%.4g mean_abs=%.4g ref_mean_abs=%.4g cos_mean=%.4f cos_min=%.4f "
                "cos_first8=%s pool_size=%s loc_min=%d loc_max=%d dcp=%d%s",
                mode,
                self.is_draft_worker,
                int(layer.layer_id),
                getattr(forward_batch.forward_mode, "name", str(forward_batch.forward_mode)),
                rows,
                int(layer.tp_q_head_num),
                int(layer.tp_k_head_num),
                float(diff.max()),
                float(diff.mean()),
                float(b.abs().mean()),
                float(cos.mean()),
                float(cos.min()),
                [round(float(x), 3) for x in cos[:8].tolist()],
                getattr(pool, "size", None),
                loc_min,
                loc_max,
                int(self.dcp_size),
                gtxt,
            )
        except Exception as exc:  # diagnostics never kill the forward
            logger.warning("QSA-DENSE-CHECK skipped: %r", exc)

    def _forward_extend_impl(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer,
        forward_batch,
        save_kv_cache: bool = True,
        topk_indices: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> torch.Tensor:
        if topk_indices is None:
            raise ValueError("QSA sparse attention requires topk_indices")
        roll = self._roll_use(layer, forward_batch) if save_kv_cache and q.is_cuda else None  # before the store: the writer lays the chunk's cells into it
        if save_kv_cache:
            self._set_kv_buffer(forward_batch, layer, k, v)
            dense_mark("~kv_store")  # FORMHP-DENSECLOCK-FINE (qwen-v100-1223): the new rows are packed and stored; no-op outside the verify's capture
        q = q.reshape(-1, layer.tp_q_head_num, layer.head_dim)
        num_output_rows = q.shape[0]
        num_valid_rows = topk_indices.shape[0]
        if num_valid_rows > num_output_rows:
            raise ValueError(
                "QSA top-k rows exceed query rows: "
                f"topk={num_valid_rows}, query={num_output_rows}"
            )
        # DP attention may pad q beyond the indexer's query rows.
        # The kernels see only valid rows; the output is zero-padded to q's row count.
        q = q[:num_valid_rows]
        if self._is_speculative_paged_mode(forward_batch.forward_mode):
            output = self._forward_paged_attention(
                q, layer, forward_batch, topk_indices
            )
            return self._pad_extend_output(output, num_output_rows)
        if save_kv_cache and self._kv_effect_pending():
            self._kv_effect_probe(q, k, v, layer, forward_batch, num_valid_rows)
        if not q.is_cuda:
            metadata = self._resolve_metadata(forward_batch)
            slots = self._logical_to_physical(topk_indices, metadata)
            pool = self.token_to_kv_pool
            _kc, _vc = self._kv_logical_buffers(
                pool.get_key_buffer(layer.layer_id), pool.get_value_buffer(layer.layer_id), q.dtype
            )
            output = qsa_sparse_attention(
                q,
                _kc,
                _vc,
                slots,
                layer.scaling,
            )
            return self._pad_extend_output(output, num_output_rows)

        topk_indices = topk_indices.to(torch.int32).contiguous()
        extend_lens = [int(x) for x in forward_batch.extend_seq_lens_cpu]
        sequence_lens = qsa_forward_lens(forward_batch)  # formhp-qsalens-1102: max(host, device) beside a side read, else the host list
        prefix_lens = [
            sequence_lens[i] - extend_lens[i] for i in range(len(extend_lens))
        ]
        cu_seqlens_q = F.pad(
            forward_batch.extend_seq_lens.to(q.device, dtype=torch.int32).cumsum(0),
            (1, 0),
        ).contiguous()
        plan = self._plan()
        # formhp-attnsel-1029: the extend's kernel per FLLIPER_QSA_PREFILL_KERNEL / FLLIPER_ATTN_SAME_KERNEL; 'rows' and 'xqa'
        # read the chunk's K/V back from the fp8 pool (written above), i.e. with the decode's rounding
        kernel = None if plan is None else (plan.prefill_prefix if any(prefix_lens) else plan.prefill_free)
        if _kvstream.pool_streamed(self.token_to_kv_pool):
            kernel = None  # formhp-kvstream-1102: the chunk's own K/V (prefix-free) or the staged prefix (below); never n_q = chunk rows through the ring
        # the two NEW routes (xqa; rows on a prefix-free extend) read the chunk's K/V back from the pool; rows WITH a prefix is
        # the line's own path and keeps its behavior unchanged
        if (kernel == "xqa" or (kernel == "rows" and not any(prefix_lens))) and not save_kv_cache:
            raise ValueError(
                f"QSA extend kernel {kernel!r} reads the chunk's K/V from the pool, but this extend does not store them "
                "(save_kv_cache=False); FLLIPER_QSA_PREFILL_KERNEL=auto keeps the prefill kernel on the chunk's own K/V"
            )
        if kernel == "xqa":
            output = self._forward_xqa_extend(q, layer, forward_batch, topk_indices)
            return self._pad_extend_output(output, num_output_rows)
        if kernel == "rows" and not any(prefix_lens):
            metadata = self._resolve_metadata(forward_batch)
            rows, counts = self._rows_and_counts(topk_indices, metadata)
            output = self._attend_rows(q, layer, rows, counts)
            return self._pad_extend_output(output, num_output_rows)
        if not any(prefix_lens):
            k_loc, v_loc = self._rank_local_kv_inputs(
                layer, k[:num_valid_rows], v[:num_valid_rows]
            )
            output = sparse_gqa_fwd_interface_triton(
                q.contiguous(),
                k_loc.contiguous(),
                v_loc.contiguous(),
                max(sequence_lens, default=1),
                topk_indices,
                cu_seqlens_q,
                layer.scaling,
            )
            if roll is not None:  # the prompt's first rows attended on their own K / V: their cells stand for range B and the passes behind
                roll.stored()
                self._roll_onward(roll)
            return self._pad_extend_output(output, num_output_rows)

        if _kvstream.pool_streamed(self.token_to_kv_pool):
            return self._pad_extend_output(
                self._forward_streamed_prefix_extend(q, layer, forward_batch, topk_indices, sequence_lens, extend_lens, roll=roll), num_output_rows
            )

        if (kernel == "rows" and q.is_cuda) or self.dcp_size > 1 or (_qsa_rows_path_armed() and q.is_cuda) or (q.is_cuda and _kvi8(self) is not None):
            # review 36 F3: an int8 pool on the card takes the rows kernel here too (it reads the packed rows in place) -- the dense fallback below would unpack
            # every sequence
            # WP3b: the prefix rows live on their owner ranks; attend the owned
            # subset on the gathered heads and LSE-merge (see _attend_rows).
            # fn5e: also the non-DCP branch -- see _qsa_rows_path_armed.
            metadata = self._resolve_metadata(forward_batch)
            rows, counts = self._rows_and_counts(topk_indices, metadata)
            output = self._attend_rows(q, layer, rows, counts)
            return self._pad_extend_output(output, num_output_rows)

        # The validated chunk-prefill kernel consumes tightly packed full-context
        # K/V. Current-chunk K/V has already been committed to the cache above.
        pool = self.token_to_kv_pool
        k_buffer = pool.get_key_buffer(layer.layer_id)
        v_buffer = pool.get_value_buffer(layer.layer_id)
        req_to_token = self.req_to_token_pool.req_to_token
        req_indices = _req_slots_host(forward_batch)
        if _kvi8(self) is not None:
            # review 36 F3: unreachable by construction -- a non-CUDA q returned above (the CPU reference reads the pool through ``_kv_logical_buffers``), and an int8
            # pool on the card took the rows route (it reads the packed rows in place). The dense path below would unpack EVERY sequence into fp32 temporaries
            # (~4-6 KB per token and layer, unbooked): never let an int8 pool reach it silently.
            raise RuntimeError("FORMHP-KVINT8: the dense chunk-prefill gather has no int8 form; an int8 pool is read by the rows kernel (--kv-cache-dtype fp8_e4m3 for the fp8 cell)")
        k_parts = [
            k_buffer.index_select(
                0, req_to_token[req_indices[i], : sequence_lens[i]].long()
            )
            for i in range(len(sequence_lens))
        ]
        v_parts = [
            v_buffer.index_select(
                0, req_to_token[req_indices[i], : sequence_lens[i]].long()
            )
            for i in range(len(sequence_lens))
        ]
        sequence_lens_tensor = torch.tensor(
            sequence_lens, dtype=torch.int32, device=q.device
        )
        cu_seqlens_k = F.pad(sequence_lens_tensor.cumsum(0), (1, 0)).contiguous()
        output = sparse_gqa_fwd_interface_triton_ck(
            q.contiguous(),
            torch.cat(k_parts),
            torch.cat(v_parts),
            topk_indices,
            cu_seqlens_q,
            cu_seqlens_k,
            sequence_lens_tensor,
            layer.scaling,
        )
        return self._pad_extend_output(output, num_output_rows)

    # ---- qwen-vorlauf-1223: the prompt's earlier cells once a pass and layer (formhp_kvstream, THE ROLLING ARENA) -------------------------------------------------
    def _roll_use(self, layer, forward_batch):
        """This layer's use of the rolling arena, its writer armed for the store that follows, or None: CHUNK-FIT did not admit the pass with one, a decode / verify window, no pass scope,
        a recording, another request's rows only."""
        if int(_kvstream._STAGE.get("arena_cap", 0)) <= 0 or not _kvstream._STAGE.get("arena_roll") or self.dcp_size > 1 or self.is_draft_worker:
            return None
        pool = self.token_to_kv_pool
        if self._is_speculative_paged_mode(forward_batch.forward_mode) or not _kvstream.pool_streamed(pool):
            return None
        ls = _kvstream.layer_stream(pool, layer.layer_id)
        ls.arena_sink = None
        bounds = [0]
        for n in forward_batch.extend_seq_lens_cpu:
            bounds.append(bounds[-1] + int(n))
        use = _kvstream.arena_for(
            forward_batch, ls, _kvstream.pool_streams(pool), bounds, qsa_forward_lens(forward_batch), getattr(forward_batch, "kvs_end_lens", None), getattr(forward_batch, "rids", None)
        )
        if use is not None:
            self._roll_ids[int(ls.layer)] = int(layer.layer_id)
            ls.arena_sink = use.write
            use.pages(self.req_to_token_pool.req_to_token[_req_slots_host(forward_batch)[use.b]], int(getattr(_kvstream.pool_streams(pool), "page_size", 1)))
        return use

    def _roll_onward(self, roll) -> None:
        """The attention of this layer is launched: give the place back and, behind the pass's last range, bring the next QSA layer's cells into it."""
        roll.release()
        roll.onward(_kvstream.pool_streams(self.token_to_kv_pool).layer_streams, wait=getattr(self.token_to_kv_pool, "_wait_for_layer", None), ids=self._roll_ids)

    def _roll_attend(self, roll, ls, q_i, ti, row, n: int, m: int, dtype, i8, layer, cu):
        """The attention of the arena's prompt on the card's own cells: rows [0, n) of the place are the sequence's cells [0, n) -- the earlier ones brought once, the chunk's laid there by the
        writer --, the picks are positions; one outside [0, n) reads nothing, as in the staged form. ``cu`` = this sequence's (0, m, 0, n) on the card. None = the staged form serves the
        call."""
        t0 = time.perf_counter()
        ev = _kvstream.attn_events(q_i)
        _kvstream.ev_record(ev, 0)
        got = roll.stage(ti, row, n)
        if got is None:
            return None
        k_i, v_i, picks, _release = got
        _kvstream.note_topk_cells(int(ti.numel()) // max(1, m))
        idx = torch.where(picks < n, picks, -1).contiguous()  # beside the picks: their size and a byte a lane, what the pass has booked for the staged form's renumbering
        t1 = time.perf_counter()
        _kvstream.ev_record(ev, 1)

        def attend(k_, v_):
            if i8 is not None:
                return sparse_attn_rows_triton(q_i.contiguous(), k_, v_, idx, layer.scaling, kv_int8=i8)[0]
            return sparse_gqa_fwd_interface_triton_ck(q_i.contiguous(), k_, v_, idx, cu[0:2], cu[2:4], cu[3:4], layer.scaling, max_q=m)

        out = attend(k_i, v_i)
        _kvstream.ev_record(ev, 2)
        _kvstream.note_attn_stage(n, m, int(k_i.numel() * k_i.element_size() + v_i.numel() * v_i.element_size()), (t1 - t0) * 1000.0, (time.perf_counter() - t1) * 1000.0, ev,
                                  eligible=False, compacted=True)
        if _kvstream.arena_selftest_due(n, roll.how):
            with _kvstream.arena_selftest_scope(m, int(ti.numel()) // max(1, m), n) as room:
                if room:  # the same call on the whole sequence gathered from the host copy: the reference
                    rows = row[:n]
                    ref = attend(ls.gather_rows(rows, "k").view(dtype).reshape(k_i.shape), ls.gather_rows(rows, "v").view(dtype).reshape(v_i.shape))
                    if not _kvstream.arena_selftest_judge(out, ref, n, int(layer.layer_id), roll.how):
                        out = ref
        return out

    def _forward_streamed_prefix_extend(self, q, layer, forward_batch, topk_indices, sequence_lens, extend_lens, roll=None) -> torch.Tensor:
        """formhp-kvstream-1102: an extend WITH a prefix on a streamed pool: each sequence's K/V (the chunk was appended above) is STAGED from the host copy
        into one tightly packed card buffer through its req_to_token row (``LayerStream.gather_rows``; nemochonk-1222, corrected: Basalt does NOT stage from host
        memory -- its cache lives in VRAM, core/pooled_kv.hpp, and its attend reads the picks by position from there, sdsa.cu:484-503), then the
        validated chunk-prefill kernel runs on it exactly as in the resident path -- ONE SEQUENCE AT A TIME (the kernel is per-sequence independent), so the
        transient is the largest sequence's buffer for one layer, not the batch's sum. formhp-kvstage-price-1102: that transient is what CHUNK-FIT books
        (``formhp_kvstream.staging_need_bytes``); the staged tensors' bytes are noted here for the measurement.

        formhp-attncompact-always-1103 (P1): the buffer is ``min(n, m x cells_per_row)`` and holds only the cells the indices name (``compact_cells``: the sort
        path for few lanes, the O(n)-scratch bitmap path for many); the -1 lanes of the buffer read nothing from the host, so the uplink carries the named cells
        only -- whenever the width is known and the pass's booking covers it (``stage_plan``), no longer only when the buffer is at most half the sequence.
        P5: the kernel's ``cu_q`` / ``cu_k`` / ``kv_lens`` are views of ONE device tensor built per call from a pinned host tensor (one async copy), and its grid
        height is the host's ``m`` -- no ``torch.tensor(..., device=cuda)`` (a pageable copy = a stream sync per sequence and layer) and no ``.item()``."""
        pool = self.token_to_kv_pool
        # P0C H1 (review P4): the rows this path stages come from the HOST copy through ``gather_rows`` (a kernel on the
        # current stream), not through a pool accessor. Today they are ordered behind the load-back of THIS layer twice over: the indexer of the same layer
        # waited before on the same stream, and the ``pool.get_key_buffer(layer.layer_id).dtype`` read a few lines below calls ``_wait_for_layer`` itself. So
        # this explicit join is REDUNDANT today -- kept as the guard for the day either of those changes (an indexer branch that skips
        # ``get_qsa_compressed_k_buffer``, an accessor without the wait, the dtype read moved or replaced by a constant). It is a device-side
        # ``wait_event`` on the layer's load event (no host block); a second wait on the same event costs a few microseconds per layer and call.
        wait = getattr(pool, "_wait_for_layer", None)
        if callable(wait):
            wait(layer.layer_id)
        sp = _kvstream.pool_streams(pool)
        ls = _kvstream.layer_stream(pool, layer.layer_id)  # formhp-kvstream-layerid-1102: global id -> the full pool's local slot
        req_to_token = self.req_to_token_pool.req_to_token
        req_indices = _req_slots_host(forward_batch)
        dtype = pool.get_key_buffer(layer.layer_id).dtype
        _i8 = _kvi8(self, pool)
        meta = _kvstream.extend_meta_for(forward_batch, q.device, sequence_lens, extend_lens)  # P5: [S, 4] int32 (0, m, 0, n), one copy per pass, no host wait
        # formhp-stagepersist-1103 (1a): the END length of every request (ForwardBatch.kvs_end_lens, from the scheduler's requests) is the persistent staging buffer's capacity
        # source; None (a batch built elsewhere) = the per-call buffer, named (``stage_acquire`` reason ``no-end-len``)
        end_lens = getattr(forward_batch, "kvs_end_lens", None)
        rids = getattr(forward_batch, "rids", None)
        # W2: a pass with several requests makes its ONE buffer at the first call for the LARGEST capacity of its requests (a later, larger request never frees and re-makes it)
        pass_cap = (
            _kvstream.pass_capacity_cells(end_lens, sequence_lens, extend_lens, int(topk_indices.numel()) // max(1, sum(int(x) for x in extend_lens)))
            if end_lens is not None
            else 0
        )
        outs = []
        row0 = 0
        for i, n in enumerate(sequence_lens):
            m = int(extend_lens[i])
            _ckbound_probe(topk_indices[row0 : row0 + m], n, m, forward_batch, i, layer.layer_id)
            slots = req_to_token[req_indices[i], :n]
            if roll is not None and i == roll.b:  # qwen-vorlauf-1223: the pass's longest prompt has its cells on the card
                got = self._roll_attend(roll, ls, q[row0 : row0 + m], topk_indices[row0 : row0 + m], slots, n, m, dtype, _i8, layer, meta[i])
                if got is not None:
                    outs.append(got)
                    self._roll_onward(roll)
                    row0 += m
                    continue
                roll.release()
            _t0 = time.perf_counter()  # formhp-attnstage-1103: host + card ms of the staging vs the kernel launch (events: no wait, resolved at the take)
            _ev = _kvstream.attn_events(q)
            _kvstream.ev_record(_ev, 0)
            ti = topk_indices[row0 : row0 + m]
            cpr = int(ti.numel()) // max(1, m)
            _kvstream.note_topk_cells(cpr)
            n_buf, compact, _scr = _kvstream.stage_plan(n, m, cpr, int(ti.element_size()), int(slots.element_size()))
            ti_k, _cnt, _cev = ti, None, None
            if compact:
                # formhp-attnstage-compact-1103 / formhp-attncompact-always-1103: stage only the cells the indices name into a FIXED-size buffer (no host wait); the
                # kernel gets the same values in the same order through renumbered indices, kv_lens / cu_q unchanged (its visible-limit and validity rule read the
                # true length) = bit-identical. The slot rows: the cells' req_to_token entries, -1 for the padding (a zero row, no host read).
                _cev = _kvstream.compact_events(q)  # formhp-p1instr-1103 (1-I): the card ms of the compaction, by event (no wait)
                _kvstream.ev_record(_cev, 0)
                cells, ti_k, _count, _path = _kvstream.compact_cells(ti, n, n_buf)
                _kvstream.ev_record(_cev, 1)
                rows_s = slots.index_select(0, cells.clamp(min=0))
                rows_s.masked_fill_(cells < 0, -1)
                del cells
                slots = rows_s
                n_stage = n_buf
                _cnt = _kvstream.count_to_host(q, _count)
            else:
                n_stage = n
            # formhp-stagepersist-1103 (1a): the K / V buffers of the prompt's persistent holder (one pair for the whole prompt, every layer and chunk); None = the per-call
            # buffer as before (the reason is logged by stage_acquire). The lease ends right after the kernel launch (stream order keeps the next gather behind the kernel)
            lease = _kvstream.stage_acquire(
                q.device, n_stage, (end_lens[i] if end_lens is not None and i < len(end_lens) else None), n - m, m, ls.row_bytes,
                rid=(rids[i] if rids is not None and i < len(rids) else None), n_seq=n, compact=compact, cpr=cpr, pass_cap=pass_cap,
            )
            try:
                k_i = ls.gather_rows(slots, "k", count_bytes=not compact, out=None if lease is None else lease.k).view(dtype).reshape(n_stage, sp.head_num, sp.head_dim)
                v_i = ls.gather_rows(slots, "v", count_bytes=not compact, out=None if lease is None else lease.v).view(dtype).reshape(n_stage, sp.head_num, sp.v_head_dim)
                _t1 = time.perf_counter()
                _kvstream.ev_record(_ev, 1)
                # the bytes THIS call allocated (+ the index scratch): the persistent pair counts at the call that made it (capacity, K + V), the calls that re-use it add none
                _kvstream.note_staged((int(k_i.numel() * k_i.element_size() + v_i.numel() * v_i.element_size()) if lease is None else lease.new_bytes) + _scr)
                if _i8 is not None:
                    # formhp-kvint8-1102 composed: the STAGED rows are the packed int8 cells (the compacted buffer of 528 B rows -- ``gather_rows`` moves whole rows, 33 x 16 B,
                    # aligned -- or the whole sequence), so ``ti_k`` (renumbered when compacted) indexes them directly; the int8 rows kernel reads them (no 16-bit copy: the
                    # transient is the packed 2 x 528 B per staged cell, priced by CHUNK-FIT through ``note_geometry(528)``). It has no cu_q / kv_lens (those are the ck
                    # kernel's: P5 meta is not used here). Review 14 MUST 2: the rows kernel has NO ``token < kv_len`` mask, so an index >= the staged rows (a padded /
                    # reserve-ahead lane) must be -1. A compacted ``ti_k`` is < the unique count <= n_stage (or -1) by construction: no clamp, no unpriced index temporaries;
                    # the whole-sequence staging clamps (~7 B per lane, lanes <= n, < 0.7 % of the 1056 B per staged cell).
                    idx = ti_k.to(torch.int32)
                    if not compact:
                        idx = torch.where((idx >= 0) & (idx < n_stage), idx, -1)
                    idx = idx.contiguous()
                    outs.append(sparse_attn_rows_triton(q[row0 : row0 + m].contiguous(), k_i, v_i, idx, layer.scaling, kv_int8=_i8)[0])
                else:
                    outs.append(
                        sparse_gqa_fwd_interface_triton_ck(
                            q[row0 : row0 + m].contiguous(),
                            k_i,
                            v_i,
                            ti_k,
                            meta[i, 0:2],
                            meta[i, 2:4],
                            meta[i, 3:4],
                            layer.scaling,
                            max_q=m,
                        )
                    )
            finally:
                if lease is not None:
                    lease.release()
            _kvstream.ev_record(_ev, 2)
            if compact:
                _kvstream.note_compact(n, n_stage, _cnt, lanes=m * cpr, scratch=_scr, cev=_cev)
            _kvstream.note_attn_stage(n, m, int(k_i.numel() * k_i.element_size() + v_i.numel() * v_i.element_size()), (_t1 - _t0) * 1000.0,
                                      (time.perf_counter() - _t1) * 1000.0, _ev, eligible=compact, compacted=compact)
            del k_i, v_i  # this sequence's staging is released before the next one is staged
            row0 += m
        return outs[0] if len(outs) == 1 else torch.cat(outs)

    @staticmethod
    def _pad_extend_output(output: torch.Tensor, num_rows: int) -> torch.Tensor:
        output = output.reshape(output.shape[0], -1)
        if output.shape[0] == num_rows:
            return output
        if output.shape[0] > num_rows:
            raise ValueError(
                "QSA attention output rows exceed padded query rows: "
                f"output={output.shape[0]}, query={num_rows}"
            )
        padded = output.new_zeros((num_rows, output.shape[1]))
        padded[: output.shape[0]].copy_(output)
        return padded

    def _get_fa2_scratch(
        self,
        capacity: int,
        num_kv_heads: int,
        head_dim: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        key = (num_kv_heads, head_dim, dtype, device)
        buffers = self._fa2_scratch.get(key)
        if buffers is None or buffers[0].shape[0] < capacity:
            shape = (capacity, num_kv_heads, head_dim)
            buffers = (
                torch.empty(shape, dtype=dtype, device=device),
                torch.empty(shape, dtype=dtype, device=device),
            )
            self._fa2_scratch[key] = buffers
        return buffers[0][:capacity], buffers[1][:capacity]

    def _get_trtllm_sparse_tables(self, batch, pages_per_row, page, device):
        key = (batch, pages_per_row, device)
        cached = self._trtllm_sparse_tables.get(key)
        if cached is None:
            stride = pages_per_row * page
            cu = torch.arange(batch + 1, dtype=torch.int32, device=device) * stride
            block_tables = (
                torch.arange(batch, dtype=torch.int32, device=device)[:, None]
                * pages_per_row
                + torch.arange(pages_per_row, dtype=torch.int32, device=device)[None, :]
            ).contiguous()
            cached = (cu, block_tables)
            self._trtllm_sparse_tables[key] = cached
        return cached

    def _forward_trtllm_sparse(
        self,
        q: torch.Tensor,
        k_buffer: torch.Tensor,
        v_buffer: torch.Tensor,
        layer,
        forward_batch,
        metadata,
        topk_indices: torch.Tensor,
        trtllm_decode,
    ) -> torch.Tensor:
        """Pack selected KV at page-aligned row strides for FlashInfer's paged decode,
        driven by a static arange block table and the per-row valid counts.

        P2a (plan-5k-alle-bs-1107): on the int8 cell the pack and xqa are replaced by ONE split-KV launch that reads the packed int8 rows straight from the
        pool (qsa/verify_direct.py; ``FLLIPER_QSA_VERIFY_INT8_DIRECT``, default ON, 0 = the pack below). No pack scratch, no xqa workspace, no valid-count pass."""
        _i8_direct = _kvi8(self)
        if _i8_direct is not None and _verify_direct.direct_on():
            return self._forward_verify_int8_direct(q, k_buffer, v_buffer, layer, forward_batch, metadata, topk_indices, _i8_direct)
        batch, topk = topk_indices.shape
        page = _TRTLLM_SPARSE_PAGE_SIZE
        pages_per_row = (topk + page - 1) // page
        stride = pages_per_row * page
        device = q.device
        sequence_lens = metadata.sequence_lengths
        if metadata.is_cuda_graph:
            valid_counts = metadata.fa2_valid_counts
            if valid_counts is None:
                raise RuntimeError("QSA CUDA graph metadata is incomplete")
        else:
            valid_counts = torch.empty(batch, dtype=torch.int32, device=device)
        cu_strided, block_tables = self._get_trtllm_sparse_tables(
            batch, pages_per_row, page, device
        )
        capacity_rows = self._cuda_graph_max_tokens if metadata.is_cuda_graph else batch
        if self._trtllm_workspace is None:
            self._trtllm_workspace = torch.zeros(
                128 * 1024 * 1024, dtype=torch.uint8, device=device
            )
        # Gather into the query dtype (an FP8 pool is dequantized on the way in), or -- formhp-xqafp8-1028 -- as fp8 bytes when
        # the decode is xqa and its self-test found the fp8 cache equal to the bf16 pack.
        pack_dtype = q.dtype
        if _xqa_fp8_pack_wanted(k_buffer.dtype, _xqa_arch_major(device)) and self._xqa_fp8_selftest(
            q, k_buffer, layer, topk, trtllm_decode
        ):
            pack_dtype = k_buffer.dtype
        _i8 = _kvi8(self)
        packed_k, packed_v = self._get_fa2_scratch(
            max(capacity_rows, batch) * stride,
            k_buffer.shape[1] if _i8 is None else int(_i8.kv_heads),
            k_buffer.shape[2] if _i8 is None else int(_i8.head_dim),
            pack_dtype,
            k_buffer.device,
        )
        req_rows = (
            metadata.row_req_pool_indices
            if metadata.row_req_pool_indices is not None
            else forward_batch.req_pool_indices
        )
        page_table, page_shift = None, 0
        if _kvstream.pool_streams(self.token_to_kv_pool) is not None:
            # formhp-xqastream-1102: k_buffer / v_buffer are the layer's ARENA; make the blocks of exactly the pack's lanes resident, then the pack
            # reads them through the residency map (same lanes, same layout, same bytes as the resident pack -> xqa unchanged)
            page_shift = _kvstream.CELLS_PER_BLOCK.bit_length() - 1
            # review 43: the top-k comes back without the lanes an overflowed resolve could not place (the valid count follows)
            page_table, topk_indices = self._kvs_resolve_for_pack(layer, topk_indices, sequence_lens, req_rows)
        output = _trtllm_sparse_pack_decode(
            q,
            k_buffer,
            v_buffer,
            self.req_to_token_pool.req_to_token,
            req_rows,
            topk_indices,
            sequence_lens,
            valid_counts,
            cu_strided,
            block_tables,
            packed_k,
            packed_v,
            layer.scaling,
            page,
            stride,
            self._trtllm_workspace,
            trtllm_decode,
            page_table=page_table,
            page_shift=page_shift,
            kv_int8=_i8,
        )
        return output.reshape(q.shape[0], -1)

    def _forward_verify_int8_direct(self, q, k_buffer, v_buffer, layer, forward_batch, metadata, topk_indices, geo) -> torch.Tensor:
        """P2a: the verify (or xqa extend slice) over the packed int8 pool without a pack. Same inputs as ``_trtllm_sparse_pack_decode`` (the query rows'
        top-k positions, lengths and request rows); a streamed pool's blocks are made resident first and read through the residency map
        (``_kvs_resolve_for_pack``: the same resolve the pack used). Capturable: no host read, no sync, no allocation after the first call."""
        req_rows = (
            metadata.row_req_pool_indices
            if metadata.row_req_pool_indices is not None
            else forward_batch.req_pool_indices
        )
        sequence_lens = metadata.sequence_lengths
        rows, step = int(q.shape[0]), int(self.query_chunk)
        if 0 < step < rows:
            some = lambda a: types_namespace(sequence_lengths=sequence_lens[a:a + step], row_req_pool_indices=req_rows[a:a + step])  # noqa: E731
            return torch.cat([self._forward_verify_int8_direct(q[a:a + step], k_buffer, v_buffer, layer, forward_batch, some(a), topk_indices[a:a + step], geo) for a in range(0, rows, step)])
        page_table, page_shift = None, 0
        if _kvstream.pool_streams(self.token_to_kv_pool) is not None:
            page_shift = _kvstream.CELLS_PER_BLOCK.bit_length() - 1
            dense_mark("~kv_meta")  # FORMHP-DENSECLOCK-FINE (qwen-v100-1223): between the two marks the selected cells' blocks are made resident; what is left of ``attn`` is the kernel and its merge
            page_table, topk_indices = self._kvs_resolve_for_pack(layer, topk_indices, sequence_lens, req_rows, reader_masks=True)
            dense_mark("~kv_resolve")
        requests = getattr(forward_batch, "req_pool_indices", None)
        sessions = int(requests.numel()) if requests is not None else 0
        output = _verify_direct.qsa_verify_int8_direct(
            q,
            k_buffer,
            v_buffer,
            self.req_to_token_pool.req_to_token,
            req_rows,
            topk_indices,
            sequence_lens,
            layer.scaling,
            geo,
            page_table=page_table,
            page_shift=page_shift,
            per_session=int(q.shape[0]) // sessions if sessions and int(q.shape[0]) % sessions == 0 else 0,
        )
        return output.reshape(q.shape[0], -1)

    def _kvs_resolve_for_pack(self, layer, topk_indices: torch.Tensor, sequence_lens: torch.Tensor, req_rows: torch.Tensor, reader_masks: bool = False):
        """formhp-xqastream-1102: the resolve of a streamed layer for the xqa pack; returns (the layer's residency map, the pack's top-k).

        Review 43 (review): a resolve that overflows (ctl[3]; the ring sizing rules it out, a too small FLLIPER_FORMHP_KV_STREAM_SLOTS does not) leaves
        blocks without a page. Their lanes are taken out of the top-k here (qsa_topk_drop_unplaced: stable, -1 appended), so the valid count the
        pack computes from it shrinks -- the rows path's -1 semantics; without an overflow the top-k is returned unchanged in value.

        The pack's lanes are query row ``b``'s top-k positions with ``0 <= pos < sequence_lens[b]``, read at ``req_to_token[req_rows[b], pos]``
        (_compact_kv). The fused rows resolve (one Triton launch, graph-capturable) computes the same slots for the same lanes when its sequence ids
        are the identity -- the pack indexes the lengths and request rows by the query row, so the identity is the pack's own indexing whatever
        token_to_batch_idx says. Its owned-first order does not matter here: resolve only needs the SET of blocks (it makes them resident, drains the
        pending writes and copies the misses); the translated rows it returns are not used, the pack translates through the map itself.

        v100-1224: with FLLIPER_FORMHP_KVS_MANY the resolve looks the positions up itself (LayerStream.resolve_lanes), so the rows are not computed in front of it; and for a reader that
        leaves out a lane without a page by itself (``reader_masks``: qsa/verify_direct._lane_slots, which counts a row outside the pool as well) the top-k stays as it is."""
        ls = _kvstream.layer_stream(self.token_to_kv_pool, layer.layer_id)
        if _kvstream.many_on():
            topk_indices = topk_indices.to(torch.int32).contiguous()
            sequence_lens, req_rows = ((t if t.dtype in (torch.int32, torch.int64) else t.to(torch.int64)).contiguous() for t in (sequence_lens, req_rows))
            ls.resolve_lanes(topk_indices, sequence_lens, req_rows, self.req_to_token_pool.req_to_token)
            return ls.page_table, topk_indices if reader_masks else self._kvs_drop_unplaced(ls, topk_indices, sequence_lens, req_rows)
        from flliper.srt.layers.attention.qsa.rows_resolve import MODE_NONE, qsa_rows_resolve

        batch = int(topk_indices.shape[0])
        cache = self.__dict__.setdefault("_kvs_pack_row_ids", {})
        key = (batch, str(topk_indices.device))
        ids = cache.get(key)
        if ids is None:  # a stable buffer per row count (captured graphs keep its address)
            ids = torch.arange(batch, dtype=torch.int32, device=topk_indices.device)
            cache[key] = ids
        rows, _ = qsa_rows_resolve(
            topk_indices, ids, sequence_lens, req_rows, self.req_to_token_pool.req_to_token, mode=MODE_NONE
        )
        ls.resolve(rows, translate=False)  # formhp-kvsattn-1103: the pack reads through the map; the translated rows were never used
        return ls.page_table, self._kvs_drop_unplaced(ls, topk_indices, sequence_lens, req_rows)

    def _kvs_drop_unplaced(self, ls, topk_indices: torch.Tensor, sequence_lens: torch.Tensor, req_rows: torch.Tensor) -> torch.Tensor:
        from flliper.srt.layers.attention.qsa.rows_resolve import qsa_topk_drop_unplaced

        return qsa_topk_drop_unplaced(
            topk_indices, sequence_lens, req_rows, self.req_to_token_pool.req_to_token, ls.page_table,
            _kvstream.CELLS_PER_BLOCK.bit_length() - 1,
        )

    def _xqa_extend_row_chunk(self) -> int:
        """Query rows per xqa launch in an extend: the verify scratch's capacity (max verify rows of the decode graphs), so
        the extend reuses that workspace and allocates nothing (formhp-attnsel-1029, exact VRAM). Without graphs: 64 rows
        (2 x 64 x 2112 x Hkv x D bytes of fp8 pack, 138 MiB at Hkv 2 / D 256 -- the verify path's own eager size class)."""
        return max(1, int(self._cuda_graph_max_tokens or 64))

    def _forward_xqa_extend(self, q: torch.Tensor, layer, forward_batch, topk_indices: torch.Tensor) -> torch.Tensor:
        """formhp-attnsel-1029: an extend (prefill chunk) through the verify's xqa path -- every query row is one xqa
        'request' over its own selected rows, packed like a verify row (fp8 bytes when the self-test passed). Row slices of
        ``_xqa_extend_row_chunk`` rows, so the pack scratch is the verify's."""
        trtllm_decode = _resolve_trtllm_sparse_decode() if self.dcp_size <= 1 else None
        if trtllm_decode is None:
            raise RuntimeError("QSA extend kernel xqa: FlashInfer's trtllm decode is unavailable on this rank")
        metadata = self._resolve_metadata(forward_batch)
        pool = self.token_to_kv_pool
        k_buffer = pool.get_key_buffer(layer.layer_id)
        v_buffer = pool.get_value_buffer(layer.layer_id)
        topk_indices = topk_indices.to(torch.int32).contiguous()
        rows = int(topk_indices.shape[0])
        seq_ids = metadata.token_to_batch_idx.to(device=q.device, dtype=torch.long)
        if seq_ids.numel() != rows:
            raise ValueError(f"QSA xqa extend: top-k rows {rows} != query rows {seq_ids.numel()}")
        req_rows_all = (
            metadata.row_req_pool_indices
            if metadata.row_req_pool_indices is not None
            else forward_batch.req_pool_indices
        ).to(device=q.device, dtype=torch.int32).index_select(0, seq_ids)
        seq_all = metadata.sequence_lengths.to(device=q.device, dtype=torch.int32).index_select(0, seq_ids)
        out = q.new_empty(rows, q.shape[1] * q.shape[2])
        step = self._xqa_extend_row_chunk()
        for start in range(0, rows, step):
            end = min(rows, start + step)
            part = types_namespace(
                sequence_lengths=seq_all[start:end],
                row_req_pool_indices=req_rows_all[start:end],
                is_cuda_graph=False,
                fa2_valid_counts=None,
            )
            out[start:end] = self._forward_trtllm_sparse(
                q[start:end],
                k_buffer,
                v_buffer,
                layer,
                forward_batch,
                part,
                topk_indices[start:end],
                trtllm_decode,
            )
        return out

    def _xqa_fp8_selftest(self, q, k_buffer, layer, topk: int, trtllm_decode) -> bool:
        """formhp-xqafp8-1028: once per (q heads, kv heads, head dim, top-k, q dtype) and process, on synthetic rows of this shape:
        the fp8 pack's decode against the bf16 pack's. Inside a CUDA graph capture it never runs (undecided = the bf16 pack for that
        call; the capture's eager warm-up runs first). Any difference above the tolerance, or an error, keeps the bf16 pack."""
        Hq, Hkv, D = int(q.shape[1]), int(k_buffer.shape[1]), int(k_buffer.shape[2])
        key = (Hq, Hkv, D, int(topk), str(q.dtype))
        st = _XQA_FP8_STATE.get(key)
        if st is not None:
            return bool(st["ok"])
        if _capturing():
            return False
        device = q.device
        page = _TRTLLM_SPARSE_PAGE_SIZE
        pages_per_row = (int(topk) + page - 1) // page
        stride = pages_per_row * page
        rows = 4
        ctx = 2 * int(topk) + 7
        pool_rows = rows * ctx + 64
        g = torch.Generator().manual_seed(1028)
        ok, why = False, ""
        try:
            k_pool = (torch.randn(pool_rows, Hkv, D, generator=g) * 2.0).to(k_buffer.dtype).to(device)
            v_pool = (torch.randn(pool_rows, Hkv, D, generator=g) * 2.0).to(k_buffer.dtype).to(device)
            req_to_token = torch.randperm(pool_rows, generator=g)[: rows * ctx].reshape(rows, ctx).to(torch.int32).to(device)
            lens = [ctx, int(topk), max(1, int(topk) // 3), int(topk) + 1]
            seq = torch.tensor(lens, dtype=torch.int32)
            idx = torch.full((rows, int(topk)), -1, dtype=torch.int32)
            for r, n_ctx in enumerate(lens):
                n = min(n_ctx, int(topk))
                idx[r, :n] = torch.randperm(n_ctx, generator=g)[:n].sort().values.to(torch.int32)
            qt = torch.randn(rows, Hq, D, generator=g).to(q.dtype).to(device)
            seq, idx = seq.to(device), idx.to(device)
            req_rows = torch.arange(rows, dtype=torch.int32, device=device)
            cu_strided, block_tables = self._get_trtllm_sparse_tables(rows, pages_per_row, page, device)
            if self._trtllm_workspace is None:
                self._trtllm_workspace = torch.zeros(128 * 1024 * 1024, dtype=torch.uint8, device=device)
            outs = []
            for dt in (k_buffer.dtype, q.dtype):
                pk = torch.empty((rows * stride, Hkv, D), dtype=dt, device=device)
                pv = torch.empty_like(pk)
                vc = torch.empty(rows, dtype=torch.int32, device=device)
                outs.append(_trtllm_sparse_pack_decode(
                    qt, k_pool, v_pool, req_to_token, req_rows, idx, seq, vc, cu_strided, block_tables, pk, pv, layer.scaling, page,
                    stride, self._trtllm_workspace, trtllm_decode).float())
            got, ref = outs
            diff = (got - ref).abs()
            max_d, mean_d = float(diff.max()), float(diff.mean())
            max_r, mean_r = float(ref.abs().max()), float(ref.abs().mean())
            ok = bool(torch.isfinite(got).all()) and max_d <= _XQA_FP8_REL_MAX * max_r + 1e-6 and mean_d <= _XQA_FP8_REL_MEAN * mean_r + 1e-6
            why = (f"max_abs {max_d:.3g} (ref max {max_r:.3g}, limit {_XQA_FP8_REL_MAX:g}x) mean_abs {mean_d:.3g} (ref mean "
                   f"{mean_r:.3g}, limit {_XQA_FP8_REL_MEAN:g}x)")
        except Exception as exc:  # noqa: BLE001 -- an unsupported fp8 cache keeps the bf16 pack, named in the log
            ok, why = False, f"{type(exc).__name__}: {exc}"
        _XQA_FP8_STATE[key] = {"ok": ok, "why": why}
        (logger.info if ok else logger.error)(
            "QSA-XQA-FP8 self-test %s (q heads %d, kv heads %d, head dim %d, top-k %d, %d rows): %s; packed KV per verify row "
            "%s (fp8 %d B, bf16 %d B a layer)",
            "PASSED -> fp8 pack" if ok else "FAILED -> bf16 pack", Hq, Hkv, D, int(topk), rows, why,
            "fp8" if ok else "bf16", 2 * stride * Hkv * D, 4 * stride * Hkv * D,
        )
        return ok

    def forward_decode(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer,
        forward_batch,
        save_kv_cache: bool = True,
        topk_indices: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> torch.Tensor:
        if topk_indices is None:
            raise ValueError("QSA sparse attention requires topk_indices")
        if save_kv_cache:
            self._set_kv_buffer(forward_batch, layer, k, v)
        q = q.reshape(-1, layer.tp_q_head_num, layer.head_dim)
        plan = self._plan()
        if plan is None:
            # a backend built without __init__ (unit doubles): the line's rule before formhp-attnsel-1029, verbatim
            decode_kernel = None
            use_rows = self.dcp_size <= 1 and _qsa_rows_path_armed() and q.is_cuda
        else:
            decode_kernel = plan.decode
            use_rows = q.is_cuda and decode_kernel == "rows"
        if use_rows:
            # fn5e: rows kernel on every rank (see _qsa_rows_path_armed); formhp-attnsel-1029: also when
            # FLLIPER_QSA_DECODE_KERNEL / FLLIPER_ATTN_SAME_KERNEL name it (under DCP _attend_rows merges the owned rows)
            metadata = self._resolve_metadata(forward_batch)
            rows, counts = self._rows_and_counts(topk_indices, metadata)
            return self._attend_rows(q, layer, rows, counts).reshape(q.shape[0], -1)
        return self._forward_paged_attention(
            q, layer, forward_batch, topk_indices, kernel=decode_kernel if q.is_cuda else None
        )

    def _forward_paged_attention(
        self,
        q: torch.Tensor,
        layer,
        forward_batch,
        topk_indices: torch.Tensor,
        kernel: Optional[str] = None,
    ) -> torch.Tensor:
        pool = self.token_to_kv_pool
        k_buffer = pool.get_key_buffer(layer.layer_id)
        v_buffer = pool.get_value_buffer(layer.layer_id)
        if not q.is_cuda:
            metadata = self._resolve_metadata(forward_batch)
            # (nemochonk-1224: a recorded round's ``token_slot_table`` is a dummy of one column -- each chosen row was read from the cell of row 0, in rounds of any width alike)
            slots = (self._logical_to_physical_graph if metadata.is_cuda_graph else self._logical_to_physical)(topk_indices, metadata)
            _kc, _vc = self._kv_logical_buffers(k_buffer, v_buffer, q.dtype)
            output = qsa_sparse_attention(q, _kc, _vc, slots, layer.scaling)
            return output.reshape(q.shape[0], -1)

        metadata = self._resolve_metadata(forward_batch)
        topk_indices = topk_indices.to(torch.int32).contiguous()
        if kernel is None and self._plan() is not None and q.is_cuda:
            # target verify / draft extend (forward_extend's speculative branch): the plan's verify kernel
            kernel = self._plan().verify
        if kernel == "rows":
            # formhp-attnsel-1029: FLLIPER_QSA_DECODE_KERNEL=rows / FLLIPER_ATTN_SAME_KERNEL=prefill -- the rows kernel
            # instead of xqa, the same route as below (graph-capturable through _rows_and_counts)
            rows, counts = self._rows_and_counts(topk_indices, metadata)
            output = self._attend_rows(q, layer, rows, counts)
            return output.reshape(q.shape[0], -1)
        trtllm_decode = _resolve_trtllm_sparse_decode() if self.dcp_size <= 1 else None
        if kernel == "xqa" and trtllm_decode is None:
            raise RuntimeError(
                "QSA plan names xqa but FlashInfer's trtllm decode is unavailable on this rank (resolved at init; "
                f"dcp_size={self.dcp_size})"
            )
        if trtllm_decode is None and _speculative_rows_route(
            self.dcp_size,
            _qsa_rows_path_armed(),
            q.is_cuda,
            _resolve_flash_attn_varlen_func_or_none() is not None,
        ):
            # WP3b rows path: the Triton rows kernel over the pool (owned rows
            # under DCP, merged across the group); also the only decode route
            # on a host without FA2/FA4 (this rig's serving venv has neither).
            # fn4o 19.09.: ARMED here like the decode path (fn5e) -- the draft
            # backend runs dcp_size 1 and the packed varlen fallback is FA4
            # cute, whose MLIR refuses sm86 ('Operation creation failed',
            # pack_gqa) in the target-verify / draft-extend capture.
            rows, counts = self._rows_and_counts(topk_indices, metadata)
            output = self._attend_rows(q, layer, rows, counts)
            return output.reshape(q.shape[0], -1)
        if trtllm_decode is not None:
            return self._forward_trtllm_sparse(
                q,
                k_buffer,
                v_buffer,
                layer,
                forward_batch,
                metadata,
                topk_indices,
                trtllm_decode,
            )
        if _kvstream.pool_streamed(pool):
            raise RuntimeError(
                "FORMHP-KVSTREAM: the packed FA varlen fallback reads the pool by token slot; a streamed pool is read by xqa (through the "
                "residency map) or the rows kernel only (formhp-xqastream-1102)"
            )

        flash_attn_varlen_func = _resolve_flash_attn_varlen_func()
        batch, topk = topk_indices.shape
        sequence_lens = metadata.sequence_lengths
        if metadata.is_cuda_graph:
            valid_counts = metadata.fa2_valid_counts
            cu_seqlens_k = metadata.fa2_cu_seqlens_k
            cu_seqlens_q = metadata.fa2_cu_seqlens_q
            if valid_counts is None or cu_seqlens_k is None or cu_seqlens_q is None:
                raise RuntimeError("QSA CUDA graph FA2 metadata is incomplete")
        else:
            valid_counts = torch.empty(batch, dtype=torch.int32, device=q.device)
            cu_seqlens_k = torch.empty(batch + 1, dtype=torch.int32, device=q.device)
            cu_seqlens_q = torch.arange(batch + 1, dtype=torch.int32, device=q.device)
        qwen_sparse_fa2_cu_seqlens_triton(
            sequence_lens,
            topk_indices,
            valid_counts,
            cu_seqlens_k,
            batch,
            topk,
        )
        scratch_capacity = (
            self._cuda_graph_max_tokens * topk
            if metadata.is_cuda_graph
            else batch * topk
        )
        _i8 = _kvi8(self)
        packed_k, packed_v = self._get_fa2_scratch(
            scratch_capacity,
            k_buffer.shape[1] if _i8 is None else int(_i8.kv_heads),
            k_buffer.shape[2] if _i8 is None else int(_i8.head_dim),
            q.dtype,
            k_buffer.device,
        )
        qwen_sparse_kv_extraction_compact_triton(
            k_buffer,
            v_buffer,
            self.req_to_token_pool.req_to_token,
            (
                metadata.row_req_pool_indices
                if metadata.row_req_pool_indices is not None
                else forward_batch.req_pool_indices
            ),
            topk_indices,
            sequence_lens,
            cu_seqlens_k,
            packed_k,
            packed_v,
            batch,
            topk,
            **({} if _i8 is None else {"kv_int8": _i8}),
        )
        output = flash_attn_varlen_func(
            q=q,
            k=packed_k,
            v=packed_v,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k,
            max_seqlen_q=1,
            max_seqlen_k=topk,
            softmax_scale=layer.scaling,
            causal=True,
        )
        return output.reshape(q.shape[0], -1)


class QwenSparseMultiStepDraftBackend:
    """Per-step QSA metadata for consecutive Qwen4-Exp MTP draft decoding."""

    needs_cpu_seq_lens: bool = False

    def __init__(self, model_runner, topk: int, speculative_num_steps: int):
        if topk != 1:
            raise NotImplementedError(
                "Qwen4-Exp QSA MTP currently supports speculative_eagle_topk=1"
            )
        self.model_runner = model_runner
        self.topk = topk
        self.speculative_num_steps = speculative_num_steps
        self.attn_backends = [
            QwenSparseAttnBackend(model_runner)
            for _ in range(speculative_num_steps - 1)
        ]

    @staticmethod
    def _as_cpu_lengths(seq_lens_cpu, seq_lens: torch.Tensor) -> torch.Tensor:
        if seq_lens_cpu is None:
            return seq_lens.detach().cpu().to(torch.int32)
        if isinstance(seq_lens_cpu, torch.Tensor):
            return seq_lens_cpu.to(dtype=torch.int32)
        return torch.tensor(seq_lens_cpu, dtype=torch.int32)

    def _step_out_cache_loc(self, forward_batch, step: int):
        """Mirror EagleDraftWorker.draft_forward's per-step out_cache_loc slice;
        a mismatch makes every QSA step write into the first ``batch_size`` slots."""

        out_cache_loc = getattr(forward_batch, "out_cache_loc", None)
        steps = self.speculative_num_steps
        batch_rows = int(
            getattr(
                forward_batch,
                "batch_size",
                forward_batch.seq_lens.numel(),
            )
        )
        if out_cache_loc is None or steps <= 1:
            return out_cache_loc
        if out_cache_loc.numel() != batch_rows * self.topk * steps:
            # Idle/zero-row and non-draft batches do not use the interleaved layout.
            return out_cache_loc
        # Same expression chain as EagleDraftWorker.draft_forward (views only).
        return (
            out_cache_loc.reshape(batch_rows, self.topk, steps)
            .permute(2, 0, 1)
            .reshape(steps, -1)[step]
        )

    def _make_step_forward_batch(self, forward_batch, step: int, num_padding: int = 0):
        step_forward_batch = copy(forward_batch)
        step_forward_batch.forward_mode = ForwardMode.DECODE
        step_forward_batch.seq_lens = (forward_batch.seq_lens + step + 1).to(
            torch.int32
        )
        if forward_batch.seq_lens_cpu is None:
            # GPU-only serving: downstream metadata paths derive host bounds
            # from batch shape; do not force a per-step D2H here.
            step_forward_batch.seq_lens_cpu = None
        else:
            step_forward_batch.seq_lens_cpu = self._as_cpu_lengths(
                forward_batch.seq_lens_cpu, forward_batch.seq_lens
            ) + (step + 1)
        num_padding = max(
            0,
            min(int(num_padding), int(step_forward_batch.seq_lens.numel())),
        )
        if num_padding:
            step_forward_batch.seq_lens = step_forward_batch.seq_lens.clone()
            step_forward_batch.seq_lens[-num_padding:] = 1
            if step_forward_batch.seq_lens_cpu is not None:
                step_forward_batch.seq_lens_cpu = (
                    step_forward_batch.seq_lens_cpu.clone()
                )
                step_forward_batch.seq_lens_cpu[-num_padding:] = 1
        step_forward_batch.batch_size = int(step_forward_batch.seq_lens.numel())
        step_forward_batch.out_cache_loc = self._step_out_cache_loc(forward_batch, step)
        return step_forward_batch

    def set_mtp_shared_sparse_indices(self, state) -> None:
        for backend in self.attn_backends:
            backend.set_mtp_shared_sparse_indices(state)

    def init_forward_metadata(self, forward_batch):
        for step, backend in enumerate(self.attn_backends):
            backend.init_forward_metadata(
                self._make_step_forward_batch(forward_batch, step)
            )

    def init_cuda_graph_state(self, max_bs: int, max_num_tokens: int):
        for backend in self.attn_backends:
            backend.init_cuda_graph_state(max_bs, max_num_tokens)

    def init_forward_metadata_out_graph(self, forward_batch, in_capture: bool = False):
        if in_capture:
            for step, backend in enumerate(self.attn_backends):
                # Warmup must not write via shared req_pool_idx 0;
                # pad every capture row to stay below the first compression boundary.
                step_batch = self._make_step_forward_batch(
                    forward_batch,
                    step,
                    num_padding=forward_batch.batch_size,
                )
                backend._capture_cuda_graph_metadata(
                    bs=step_batch.batch_size,
                    num_tokens=step_batch.batch_size,
                    req_pool_indices=step_batch.req_pool_indices,
                    seq_lens=step_batch.seq_lens,
                    forward_mode=ForwardMode.DECODE,
                    spec_info=step_batch.spec_info,
                )
            return

        num_padding = getattr(forward_batch, "num_padding", None)
        num_padding = num_padding if num_padding is not None else 0
        for step, backend in enumerate(self.attn_backends):
            step_batch = self._make_step_forward_batch(
                forward_batch, step, num_padding=num_padding
            )
            backend._replay_cuda_graph_metadata(
                bs=step_batch.batch_size,
                req_pool_indices=step_batch.req_pool_indices,
                seq_lens=step_batch.seq_lens,
                forward_mode=ForwardMode.DECODE,
                spec_info=step_batch.spec_info,
                seq_lens_cpu=step_batch.seq_lens_cpu,
                num_padding=num_padding,
            )

    def init_forward_metadata_in_graph(self, forward_batch) -> None:
        pass


__all__ = [
    "is_qwen_qsa",
    "QwenSparseAttnMetadata",
    "QwenSparseAttnBackend",
    "QwenSparseMultiStepDraftBackend",
]
