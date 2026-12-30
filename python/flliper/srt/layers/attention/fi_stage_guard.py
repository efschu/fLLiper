# SPDX-License-Identifier: Apache-2.0
"""FI-STAGE-GUARD (formb180, 29.10.): the bytes a FlashInfer prefill plan wrote are the bytes its kernels read.

The crash. TP0 (RTX 5090) died with Xid 13 "Graphics SM Warp Exception ... MMU Fault" on every SM that ran
``flashinfer::PersistentVariableLengthMergeStatesKernel<8,16,8,4,bf16,bf16,int>`` (grid 1700, block 16x8): the split-KV merge of
the DFlash2 draft's attention (32 q / 8 kv heads, head_dim 128, bs 6 x 8 block tokens = 48 rows). GPU core dump (cuda-gdb 12.9
and 13.0): errorpc = kernel+4096, the cp.async ``LDGSTS`` of ``V + ((indptr[pos] + j) * H + head) * D``; the 32 surviving CTAs
are blocks 896-927 = row 28, heads 0-31; in every one ``UR10 = indptr[29] - indptr[28] = 0xffffff8b`` (-117), i.e. the
``uint32 num_index_sets`` wrapped to 4294967179 and the merge loop walked ~61 k index sets (``UR18`` = 7641 iterations x bdy 8,
8 KiB each) past ``tmp_v`` until it hit an unmapped page. FlashInfer's planner cannot produce that: ``merge_indptr`` is a running
sum of chunk counts (scheduler.cuh ``PrefillSplitQOKVIndptr``), monotonic by construction. The device int workspace held bytes
that were not the plan's.

Where such bytes come from, and what this module closes:

* FlashInfer's ``plan()`` writes its arrays into the wrapper's PINNED staging buffer (``_pin_memory_int_workspace_buffer``) and
  enqueues ``cudaMemcpyAsync(int_workspace, staging, H2D, stream)`` -- nothing waits for that copy. Anything that changes the
  staging bytes between ``plan()`` returning and the copy executing (the next plan of the same wrapper on a host that runs
  ahead of the card -- the documented P-NOSYNC hazard, fenced there and nowhere else: the DFLASH sync-free draft plan, the
  draft chain and the early draft plan without a drain --, or any other writer of that host memory) lands in the device
  workspace. HEAL: right after ``plan()`` the used bytes are snapshotted into a private pinned ring slot and copied H2D over
  the workspace, stream-ordered behind FlashInfer's own copy. The kernels then read exactly what the plan wrote. A ring slot is
  reused only after the event of its copy completed (depth 4: in practice never a wait). Bit-identical whenever nothing went
  wrong: the heal writes the very bytes FlashInfer's copy wrote.
* HOST WATCH: at the next plan of the same wrapper the staging bytes must still equal the snapshot -- only ``plan()`` writes
  them. A difference is a foreign write into FlashInfer's staging buffer; it is logged with the field, offset and both words
  (``FI-STAGE-GUARD HOST-FOREIGN``). The heal already made it harmless for the plan it hit.
* DEVICE DRIFT: before the next plan of the wrapper the used workspace bytes are copied D2H (async, into a pinned ring slot)
  and compared on the host with the snapshot once that copy completed. A difference means the DEVICE workspace changed while
  the plan's kernels used it (a concurrent writer -- the one class the heal cannot undo); logged with field, offset and words
  (``FI-STAGE-GUARD DEVICE-DRIFT``). In the formb180 dump global memory is not captured, so this is the instrument that names
  that writer the next time without needing a crash.

Scope: the prefill updater's plans (paged + ragged wrappers, eager and CUDA-graph), the path of the crash. A wrapper whose plan
vector is not the FlashInfer 0.6.14/0.7.0 ``PrefillPlanInfo`` layout (``fi_graph_split.PLAN_FIELDS_BY_VERSION``) is left alone,
named once; so is everything while ``FLLIPER_FI_PREFILL_GRAPH_SPLIT`` is on (it writes its own region and vector) and every
plan issued under stream capture. A plan of the wrapper that did not pass through these hooks (another caller) is detected by
the identity of ``wrapper._plan_info`` and skips the watch for that pair, counted as ``unhooked``.

Switch ``FLLIPER_FI_STAGE_GUARD`` (default on; 0/false/no/off = the stock path, nothing allocated, nothing copied). Stats every
``FLLIPER_FI_STAGE_GUARD_EVERY`` guarded plans (default 4096; 0 = none).

Fremdprojekte: FlashInfer (Apache-2.0) ``PrefillPlanImpl`` / ``PrefillPlanInfo`` (the staging contract mirrored here);
vLLM/sglang keep FlashInfer's single staging buffer and rely on a blocking ``plan()`` (no fence to take over). Own code only for
the gap: no project fences or snapshots FlashInfer's staging buffer.
"""

from __future__ import annotations

from flliper.srt.formhp_capture_gate import gated_pin as _gated_pin, gated_pin_if as _gated_pin_if  # capgate-1103: capture-unsafe pinned alloc under the gate
import logging
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

logger = logging.getLogger(__name__)

ENV = "FLLIPER_FI_STAGE_GUARD"
EVERY_ENV = "FLLIPER_FI_STAGE_GUARD_EVERY"
TAG = "FI-STAGE-GUARD"
DEFAULT_EVERY = 4096
RING = 4
_ATTR = "_flliper_fi_stage_guard"
_REPORT_FIRST = 20
_REPORT_EVERY = 100
_MIN_SLOT_BYTES = 4096


def switch_on() -> bool:
    return str(os.environ.get(ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def every() -> int:
    raw = str(os.environ.get(EVERY_ENV, "") or "").strip()
    if not raw:
        return DEFAULT_EVERY
    try:
        return max(0, int(raw))
    except ValueError:
        return DEFAULT_EVERY


# ---------------------------------------------------------------------------
# plan vector -> the bytes of the int workspace the plan wrote
# ---------------------------------------------------------------------------

_FIELDS_CACHE: Dict[str, Optional[Dict[str, int]]] = {}


def plan_fields() -> Optional[Dict[str, int]]:
    """``PrefillPlanInfo`` field -> index for the INSTALLED FlashInfer, or None when this module does not know its layout."""
    key = "_installed"
    if key in _FIELDS_CACHE:
        return _FIELDS_CACHE[key]
    fields = None
    try:
        import flashinfer

        from flliper.srt.layers.attention import fi_graph_split as _fgs

        ver = _fgs.version_key(getattr(flashinfer, "__version__", ""))
        if ver is not None:
            fields = {name: i for i, name in enumerate(_fgs.PLAN_FIELDS_BY_VERSION[ver])}
    except Exception:  # noqa: BLE001 -- unknown layout: the guard stands down, the stock path stays
        fields = None
    _FIELDS_CACHE[key] = fields
    return fields


def field_spans(plan_info: Sequence[int], fields: Dict[str, int]) -> Optional[List[Tuple[str, int, int]]]:
    """The int-workspace byte spans ``(name, start, end)`` the plan wrote, in allocation order (scheduler.cuh
    ``PrefillPlanImpl``): request / qo-tile / kv-tile indices (``padded`` int32 each), o_indptr (up to kv_chunk_size_ptr),
    kv_chunk_size (one int32), total_num_rows (graph mode), merge_indptr (split: ``total_num_rows + 1`` int32),
    block_valid_mask (graph mode: ``padded`` bytes). None for a vector this layout does not describe."""
    try:
        pi = [int(x) for x in plan_info]
    except Exception:  # noqa: BLE001
        return None
    if len(pi) != len(fields):
        return None
    f = lambda name: pi[fields[name]]  # noqa: E731
    padded = f("padded_batch_size")
    rows = f("total_num_rows")
    graph = bool(f("enable_cuda_graph"))
    split = bool(f("split_kv"))
    if padded < 0 or rows < 0:
        return None
    spans = [
        ("request_indices", f("request_indices_offset"), f("request_indices_offset") + 4 * padded),
        ("qo_tile_indices", f("qo_tile_indices_offset"), f("qo_tile_indices_offset") + 4 * padded),
        ("kv_tile_indices", f("kv_tile_indices_offset"), f("kv_tile_indices_offset") + 4 * padded),
        ("o_indptr", f("o_indptr_offset"), f("kv_chunk_size_ptr_offset")),
        ("kv_chunk_size", f("kv_chunk_size_ptr_offset"), f("kv_chunk_size_ptr_offset") + 4),
    ]
    # request_indices always sits at offset 0, so an optional field that was allocated has a positive offset. The mask is
    # allocated for every graph plan by the image's 0.7.0 tree (git 2f3bc5ac) but only for a split plan by 0.6.14 / the
    # PyPI 0.7.0 wheel -- the offset, not the flags, says which.
    if graph and f("total_num_rows_offset") > 0:
        spans.append(("total_num_rows", f("total_num_rows_offset"), f("total_num_rows_offset") + 4))
    if split and f("merge_indptr_offset") > 0:
        spans.append(("merge_indptr", f("merge_indptr_offset"), f("merge_indptr_offset") + 4 * (rows + 1)))
    if (graph or split) and f("block_valid_mask_offset") > 0:
        spans.append(("block_valid_mask", f("block_valid_mask_offset"), f("block_valid_mask_offset") + padded))
    for _, s, e in spans:
        if s < 0 or e < s:
            return None
    return spans


def used_bytes(spans: Sequence[Tuple[str, int, int]]) -> int:
    """End of the last span, rounded up to 16 (FlashInfer's alignment): the prefix of the workspace the plan's copy covers."""
    end = max((e for _, _, e in spans), default=0)
    return (end + 15) // 16 * 16


def field_at(spans: Sequence[Tuple[str, int, int]], off: int) -> str:
    for name, s, e in spans:
        if s <= off < e:
            return f"{name}[{(off - s) // 4}]" if name != "block_valid_mask" else f"{name}[{off - s}]"
    return f"pad@{off}"


def first_diffs(a: torch.Tensor, b: torch.Tensor, spans, limit: int = 4) -> List[str]:
    """The first differing int32 words of two equal-length uint8 CPU tensors, as ``field off=.. now=.. plan=..``."""
    n = min(int(a.numel()), int(b.numel())) // 4 * 4
    if n <= 0:
        return []
    aw = a[:n].view(torch.int32)
    bw = b[:n].view(torch.int32)
    idx = torch.nonzero(aw != bw).flatten()[:limit].tolist()
    return [f"{field_at(spans, 4 * i)} off={4 * i} now={int(aw[i])} plan={int(bw[i])}" for i in idx]


# ---------------------------------------------------------------------------
# per-wrapper state
# ---------------------------------------------------------------------------


class _Slot:
    __slots__ = ("snap", "post", "n", "spans", "plan_ref", "copy_ev", "post_ev", "post_pending")

    def __init__(self):
        self.snap: Optional[torch.Tensor] = None
        self.post: Optional[torch.Tensor] = None
        self.n = 0
        self.spans: Optional[List[Tuple[str, int, int]]] = None
        self.plan_ref: Any = None
        self.copy_ev: Any = None
        self.post_ev: Any = None
        self.post_pending = False


class WrapperGuard:
    def __init__(self, label: str):
        self.label = label
        self.slots = [_Slot() for _ in range(RING)]
        self.idx = -1  # slot of the last guarded plan

    def last(self) -> Optional[_Slot]:
        return self.slots[self.idx] if self.idx >= 0 else None


class _Stats:
    def __init__(self):
        self.plans = 0
        self.healed = 0
        self.host_foreign = 0
        self.device_drift = 0
        self.checked = 0
        self.unhooked = 0
        self.standdown = 0
        self.waits = 0


STATS = _Stats()
_NAMED: set = set()
#: device int-workspace data_ptr -> id() of the wrapper whose guarded plan wrote it last (shared workspaces: no drift check)
_LAST_WRITER: Dict[int, int] = {}
#: set on a wrapper whose int workspace is shared or paused/zeroed by someone else (Stage-2 adaptive retagging)
SHARED_ATTR = "_flliper_fi_ws_shared"


def _name_once(key: str, msg: str, *args) -> None:
    if key in _NAMED:
        return
    _NAMED.add(key)
    logger.info(msg, *args)


def _report(kind: str, count: int, msg: str, *args) -> None:
    if count <= _REPORT_FIRST or count % _REPORT_EVERY == 0:
        logger.warning(msg, *args)


def _is_capturing() -> bool:
    try:
        return bool(torch.cuda.is_available() and torch.cuda.is_current_stream_capturing())
    except Exception:  # noqa: BLE001
        return True  # unsure = stand down


def _pin() -> bool:
    return bool(torch.cuda.is_available())


def _event(dev: torch.Tensor, ev=None):
    """Record ``ev`` (the slot's own event, reused; created on first use) on the current stream; None on a CPU workspace."""
    if not dev.is_cuda:
        return None
    if ev is None:
        ev = torch.cuda.Event()
    ev.record()
    return ev


def _done(ev) -> bool:
    return ev is None or bool(ev.query())


def _wait(ev) -> None:
    if ev is not None and not ev.query():
        STATS.waits += 1
        ev.synchronize()


def _buf(cur: Optional[torch.Tensor], n: int) -> torch.Tensor:
    if cur is not None and int(cur.numel()) >= n:
        return cur
    cap = _MIN_SLOT_BYTES
    while cap < n:
        cap *= 2
    return _gated_pin_if(_pin(), torch.empty, (cap,), dtype=torch.uint8, device="cpu", what="fi_stage_guard._buf")


def _tensors(wrapper) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    stage = getattr(wrapper, "_pin_memory_int_workspace_buffer", None)
    dev = getattr(wrapper, "_int_workspace_buffer", None)
    if not torch.is_tensor(stage) or not torch.is_tensor(dev):
        return None, None
    if stage.dtype != torch.uint8 or dev.dtype != torch.uint8:
        return None, None
    return stage, dev


def _active() -> bool:
    if not switch_on():
        return False
    try:
        from flliper.srt.layers.attention import fi_graph_split as _fgs

        if _fgs.graph_split_max_chunks() > 1:
            _name_once("graph_split", "%s stands down: FLLIPER_FI_PREFILL_GRAPH_SPLIT writes its own int region and plan vector", TAG)
            return False
    except Exception:  # noqa: BLE001
        pass
    return True


def _check_post(g: WrapperGuard, slot: _Slot, block: bool) -> None:
    """Compare a completed D2H copy of the workspace with the snapshot of the same plan (DEVICE DRIFT)."""
    if not slot.post_pending:
        return
    if not block and not _done(slot.post_ev):
        return
    _wait(slot.post_ev)
    slot.post_pending = False
    STATS.checked += 1
    n = slot.n
    if torch.equal(slot.post[:n], slot.snap[:n]):
        return
    STATS.device_drift += 1
    _report(
        "drift", STATS.device_drift,
        "%s DEVICE-DRIFT wrapper=%s n=%d: the device int workspace changed while this plan's kernels used it -- a writer "
        "that is not the plan (the heal cannot undo this class): %s",
        TAG, g.label, n, "; ".join(first_diffs(slot.post[:n], slot.snap[:n], slot.spans or [])),
    )


#: Both hooks run under ``inference_mode`` wherever the plan comes from. A start that tunes FlashInfer's kernels plans inside it, a request does
#: not, and torch refuses a write from outside into a tensor that was made inside: the ring's buffers, or the workspace of a wrapper made there.
@torch.inference_mode()
def before_plan(wrapper) -> None:
    """Called right before ``plan()`` of ``wrapper``: the HOST WATCH on the last plan's staging bytes and the async D2H
    snapshot of the device workspace the last plan's kernels used (checked once it completed)."""
    g = getattr(wrapper, _ATTR, None)
    if g is None or g.idx < 0:
        return
    for s in g.slots:  # finish whatever completed meanwhile
        _check_post(g, s, block=False)
    slot = g.last()
    if slot is None or slot.n <= 0 or slot.snap is None:
        return
    if not switch_on() or _is_capturing():
        g.idx = -1
        return
    stage, dev = _tensors(wrapper)
    if stage is None:
        g.idx = -1
        return
    if getattr(wrapper, "_plan_info", None) is not slot.plan_ref:
        STATS.unhooked += 1  # a plan that did not pass these hooks: nothing to compare against
        g.idx = -1
        return
    shared = bool(getattr(wrapper, SHARED_ATTR, False)) or _LAST_WRITER.get(int(dev.data_ptr())) != id(wrapper)
    n = slot.n
    if not torch.equal(stage[:n], slot.snap[:n]):
        STATS.host_foreign += 1
        _report(
            "host", STATS.host_foreign,
            "%s HOST-FOREIGN wrapper=%s n=%d: FlashInfer's pinned staging buffer changed between two plans -- only plan() "
            "writes it, so this is a foreign write into host memory (healed for the plan it hit): %s",
            TAG, g.label, n, "; ".join(first_diffs(stage[:n], slot.snap[:n], slot.spans or [])),
        )
    if shared:
        STATS.unhooked += 1  # another wrapper planned into this workspace since: the device bytes are legitimately not ours
        return
    if not slot.post_pending:
        slot.post = _buf(slot.post, n)
        slot.post[:n].copy_(dev[:n], non_blocking=dev.is_cuda)
        slot.post_ev = _event(dev, slot.post_ev)
        slot.post_pending = True
        if not dev.is_cuda:
            _check_post(g, slot, block=True)


@torch.inference_mode()
def after_plan(wrapper, label: str = "") -> None:
    """Called right after ``plan()`` of ``wrapper``: snapshot the used int-workspace bytes from FlashInfer's staging buffer
    into a private pinned ring slot and copy them over the device workspace (HEAL, stream-ordered behind FlashInfer's own
    copy)."""
    if not _active():
        return
    if _is_capturing():
        g = getattr(wrapper, _ATTR, None)
        if g is not None:
            g.idx = -1
        return
    fields = plan_fields()
    if fields is None:
        STATS.standdown += 1
        _name_once("layout", "%s stands down: the installed FlashInfer's plan vector layout is not mirrored (fi_graph_split.PLAN_FIELDS_BY_VERSION)", TAG)
        return
    plan_ref = getattr(wrapper, "_plan_info", None)
    spans = field_spans(plan_ref, fields) if plan_ref is not None else None
    stage, dev = _tensors(wrapper)
    if spans is None or stage is None:
        STATS.standdown += 1
        _name_once(f"shape:{type(wrapper).__name__}", "%s stands down for %s: no prefill plan vector / staging pair", TAG, type(wrapper).__name__)
        return
    n = used_bytes(spans)
    if n <= 0 or n > int(stage.numel()) or n > int(dev.numel()):
        STATS.standdown += 1
        _name_once(f"size:{type(wrapper).__name__}", "%s stands down for %s: plan uses %d bytes, staging %d, workspace %d", TAG,
                   type(wrapper).__name__, n, int(stage.numel()), int(dev.numel()))
        return
    g = getattr(wrapper, _ATTR, None)
    if g is None:
        g = WrapperGuard(label or f"{type(wrapper).__name__}@{id(wrapper):x}")
        setattr(wrapper, _ATTR, g)
    nxt = (g.idx + 1) % RING
    slot = g.slots[nxt]
    _check_post(g, slot, block=True)  # the slot's D2H check must be read before its snapshot is overwritten
    _wait(slot.copy_ev)  # ... and its heal copy must have left the slot (RING plans ago: practically never a wait)
    slot.snap = _buf(slot.snap, n)
    slot.snap[:n].copy_(stage[:n])
    dev[:n].copy_(slot.snap[:n], non_blocking=dev.is_cuda)
    slot.copy_ev = _event(dev, slot.copy_ev)
    slot.n = n
    slot.spans = spans
    slot.plan_ref = plan_ref
    g.idx = nxt
    _LAST_WRITER[int(dev.data_ptr())] = id(wrapper)
    STATS.plans += 1
    STATS.healed += 1
    ev = every()
    if ev and STATS.plans % ev == 0:
        logger.info(
            "%s stats plans=%d healed=%d host_foreign=%d device_drift=%d checked=%d unhooked=%d standdown=%d slot_waits=%d "
            "(healed = plans whose used int-workspace bytes were re-copied from a private snapshot behind FlashInfer's own "
            "staging copy; host_foreign / device_drift = writes that were not the plan's, see the WARNING lines)",
            TAG, STATS.plans, STATS.healed, STATS.host_foreign, STATS.device_drift, STATS.checked, STATS.unhooked,
            STATS.standdown, STATS.waits,
        )


def guarded_plan(wrapper, plan_fn, *args, label: str = "", **kwargs):
    """``plan_fn(*args, **kwargs)`` (a ``wrapper.begin_forward`` or a partial planning ``wrapper``) between the two hooks."""
    before_plan(wrapper)
    out = plan_fn(*args, **kwargs)
    after_plan(wrapper, label=label)
    return out
