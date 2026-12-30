# SPDX-License-Identifier: Apache-2.0
"""formhp-peeroom-1029 (Befund 1): the peer's prefill transient is HELD, not allocated at the spike.

THE SITE. formb190 (4cf36229e, boot_..._1029_114223) TP2, the first 4065-token prefill chunk after the boot:

    formhp_worker_forward.py _serve -> self.experts(layer, h, slots, weights)
    -> formhp_construct.MarlinTierExperts.__call__ -> formhp_marlin_grouped.marlin_masked_moe -> _old_chain
    -> fused_marlin_moe.py ``intermediate_cache13 = torch.empty((M * topk * max(gemm1_n, K),), ...)``
    torch.OutOfMemoryError: Tried to allocate 100.00 MiB ... 93.44 MiB is free ... 692.71 MiB is allocated by PyTorch,
    with 259.60 MiB allocated in private pools (e.g., CUDA Graphs), and 1.30 GiB is reserved by PyTorch but unallocated.

100 MiB = 2048 rows (the exchange's prefill sub-chunk) x top_k 10 x max(2 x 640, 2560) x 2 B. The PLAN books it --
``formhp_plan.peer_prefill_transient_mib`` (the "computed sub-chunk transient 155 MiB" of the peer runtime post) -- but booked
bytes were never HELD: at runtime the call asked the caching allocator for a fresh 100 MiB block at the peak of the prefill
round, after the cold ring's blobs (raw l, Marlin l, raw l + 1) had split the cached segments into pieces of other sizes and
after a stranded graph pool (Befund 2: ~214 MiB on card 2) had taken its share. 1.30 GiB cached, no 100 MiB piece of it free.

THE BOOKING. :class:`PeerPrefillScratch` allocates the two intermediate caches of ``fused_marlin_moe`` (cache13 + cache2 at the
sub-chunk's rows -- the first two terms of the plan's own post) ONCE, when the peer is built, before any capture and any
prefill. Every eager prefill window of the peer (its resident experts and its cold share's apply, one after the other on the
compute stream) carves both caches out of it. Nothing at the spike asks the allocator for them any more; the bytes the plan
booked are the bytes the card holds. A call that does not fit (other dtype / device / stream, more rows, a capture) takes the
old ``torch.empty`` and is counted, named once.

``FLLIPER_FORMHP_PEER_PF_BOOK`` (default on); 0 = no scratch (and the plan's ring post back at two blobs), the old behaviour.
"""

from __future__ import annotations

import contextlib
import logging
import os
import threading
from typing import Any, Optional, Tuple

import torch

from flliper.srt.layers.moe import marlin_call_rules as _rules

logger = logging.getLogger(__name__)

MARK = "FORMHP-PEER-PFBOOK"
_ALIGN_ELEMS = 128  # cache2 starts 256 B aligned (bf16)
_tls = threading.local()


def peer_pf_book_enabled() -> bool:
    """``FLLIPER_FORMHP_PEER_PF_BOOK`` (default on)."""
    raw = str(os.environ.get("FLLIPER_FORMHP_PEER_PF_BOOK", "1") or "").strip().lower()
    return raw not in ("0", "false", "off", "no")


def _fm():
    """The call's own module: only on a rank that holds the card asked about (it brings the kernels' library with it; the plan's rules are marlin_call_rules')."""
    import importlib

    return importlib.import_module("flliper.srt.layers.moe.fused_moe_triton.fused_marlin_moe")


def cache_numels(rows: int, top_k: int, hidden: int, moe_intermediate: int, gated: bool = True,
                 act_epilogue: bool = False) -> Tuple[int, int]:
    """(cache13, cache2) element counts of ``fused_marlin_moe`` for ``rows`` tokens -- its OWN sizing (``marlin_cache_numels``: cache13
    ``M * topk * max(gemm1_n, K)``, ``M * topk * K`` with the epilogue activation; cache2 ``M * topk * N``) and
    ``formhp_plan.peer_prefill_transient_mib``'s first two terms. ``gated`` / ``act_epilogue`` = :func:`planned_marlin_call`."""
    gemm1_n = (2 if gated else 1) * int(moe_intermediate)
    return _rules.marlin_cache_numels(int(rows), int(top_k), int(hidden), int(moe_intermediate), gemm1_n, bool(act_epilogue))


def planned_marlin_call(experts: Any = None, device: Any = None, fmt: Any = None) -> Tuple[bool, bool]:
    """nemochonk-1222: ``(gated, act_epilogue)`` of the boot's Marlin tier calls -- decided by ``fused_marlin_moe``'s OWN predicates
    (``marlin_use_atomic_add`` + ``marlin_act_epilogue``) from the boot's expert kind words (``expfmt.entry.current_kernel_words``: is_gated /
    activation / clamp_limit, the words every tier call passes) and the scale format: MXFP4 (E8M0 scales, no zero points) always takes the
    deterministic reduce branch the epilogue needs. The scale format comes from the arena's first block when ``experts`` carry one (the call's
    own test), else from the boot's expert format (``fmt`` / ``formhp_expert_format.current()``). Without a ``device`` (the plan prices a
    seat it does not hold, and asking the switch would load the kernel library) a non-MXFP4 format counts as taking atomic adds -- no
    epilogue, the larger cache13: the plan never books less than a held scratch. Before this, every peer scratch was sized for a GATED kind (Mistral Large 5, non-gated, held 2048 x 10 x 8192 x 2 B
    = 320 MiB of cache13 for 160 MiB used, 30 MiB with the epilogue)."""
    from flliper.srt.expfmt.entry import current_kernel_words

    kw = current_kernel_words()
    gated = bool(kw.get("is_gated", True))
    blk = None
    arenas = getattr(experts, "arenas", None)
    blocks = getattr(arenas, "blocks", None) or {}
    for _l, b in (sorted(blocks.items()) if isinstance(blocks, dict) else enumerate(blocks)):
        blk = b
        break
    e8m0 = getattr(torch, "float8_e8m0fnu", None)
    if blk is not None and getattr(blk, "s13", None) is not None and getattr(blk, "s2", None) is not None:
        is_mxfp4 = (e8m0 is not None and blk.s13.dtype == e8m0 and blk.s2.dtype == e8m0
                    and getattr(blk, "z13", None) is None and getattr(blk, "z2", None) is None)
    else:
        try:
            from flliper.srt import formhp_expert_format as _ef

            f = fmt if fmt is not None else _ef.current()
            is_mxfp4 = str(getattr(f, "marlin_scale_dtype", "")) == "float8_e8m0fnu"
        except Exception:  # noqa: BLE001 -- no format: not MXFP4 (the larger cache13)
            is_mxfp4 = False
    dev = torch.device(device) if device is not None else None
    on_cuda = dev is not None and dev.type == "cuda"
    if on_cuda:
        use_aa = _fm().marlin_use_atomic_add(dev, is_mxfp4, log=False)
    else:
        use_aa = not is_mxfp4
    inter = int(moe_intermediate_of(experts)) if experts is not None else 0
    # the epilogue needs gemm1_n == N: true for every non-gated kind, whatever N is (the predicate compares the two)
    n = inter if inter > 0 else 1
    act = _rules.marlin_act_epilogue(str(kw.get("activation", "silu")), gated, kw.get("clamp_limit"), on_cuda or device is None,
                                 use_aa, (2 if gated else 1) * n, n)
    return gated, bool(act)


def scratch_bytes(rows: int, top_k: int, hidden: int, moe_intermediate: int, elem_bytes: int = 2, gated: bool = True,
                  act_epilogue: bool = False) -> int:
    n13, n2 = cache_numels(rows, top_k, hidden, moe_intermediate, gated, act_epilogue)
    return (_round_up(n13) + n2) * int(elem_bytes)


def _round_up(n: int) -> int:
    return -(-int(n) // _ALIGN_ELEMS) * _ALIGN_ELEMS


def _capturing() -> bool:
    try:
        return bool(torch.cuda.is_available() and torch.cuda.is_current_stream_capturing())
    except Exception:  # noqa: BLE001 -- no CUDA: no capture
        return False


def _stream_key(device: torch.device) -> Any:
    if device.type != "cuda":
        return None
    return int(torch.cuda.current_stream(device).cuda_stream)


class PeerPrefillScratch:
    """One held buffer for ``fused_marlin_moe``'s cache13 + cache2 of a peer's prefill sub-chunk (see the module docstring)."""

    def __init__(self, rows: int, top_k: int, hidden: int, moe_intermediate: int, *, device: Any,
                 dtype: torch.dtype = torch.bfloat16, gated: bool = True, act_epilogue: bool = False):
        self.rows, self.top_k, self.hidden, self.inter = int(rows), int(top_k), int(hidden), int(moe_intermediate)
        self.device = torch.device(device)
        self.dtype = dtype
        self.gated, self.act_epilogue = bool(gated), bool(act_epilogue)
        n13, n2 = cache_numels(self.rows, self.top_k, self.hidden, self.inter, self.gated, self.act_epilogue)
        self.cap13, self.cap2 = int(n13), int(n2)
        self._off2 = _round_up(self.cap13)
        self.buf = torch.empty(self._off2 + self.cap2, dtype=dtype, device=self.device)
        self.nbytes = int(self.buf.numel()) * int(self.buf.element_size())
        self._stream: Any = None  # the compute stream of the first take: the buffer is stream-ordered on it alone
        #: formhp-pf3080-1110: set by :meth:`piece_scope` while the peer's prefill PIECES are warmed up / captured (see there)
        self._piece_ok = False
        self.stats = {"hits": 0, "misses": 0}
        self._miss_said: set = set()

    # -- the window ----------------------------------------------------------------------------------------------
    @contextlib.contextmanager
    def active(self):
        """The calling thread's ``fused_marlin_moe`` / ``lean_marlin_moe`` calls carve their caches from this scratch."""
        prev = getattr(_tls, "scratch", None)
        _tls.scratch = self
        try:
            yield self
        finally:
            _tls.scratch = prev

    @contextlib.contextmanager
    def piece_scope(self):
        """formhp-pf3080-1110: the warm-up and the CAPTURE of the peer's prefill pieces may carve this scratch. The views a captured piece bakes are always the
        same buffer, so the Marlin caches of a piece cost no graph-pool memory (they are already booked here); the capture stream and the stream the pieces
        are replayed on differ from the eager window's, so the stream pin of :meth:`take` is not applied inside the scope. This is safe because a prefill
        window is served by ONE thread, one window at a time (eager or pieces, each ended before the next begins; the window's streams wait on each other at
        its edges). Not used with lanes (pdconc): lane P would run beside lane D and the pieces are refused there by name."""
        prev = self._piece_ok
        self._piece_ok = True
        try:
            yield self
        finally:
            self._piece_ok = prev

    def take(self, numel13: int, numel2: int, dtype: torch.dtype, device: Any) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
        """Views ``(cache13 [numel13], cache2 [numel2])`` of the held buffer, or None (the caller allocates, as before)."""
        why = None
        dev = torch.device(device)
        if dtype != self.dtype:
            why = f"dtype {dtype}"
        elif dev.type != self.device.type or (dev.index or 0) != (self.device.index or 0):
            why = f"device {dev}"
        elif int(numel13) > self.cap13 or int(numel2) > self.cap2:
            # nemochonk-1222: a call of the booked rows that still does not fit wants a first cache the scratch was sized without
            # (planned_marlin_call said: the epilogue activation) -- named apart from more rows
            why = (f"rows above the booked {self.rows}" if int(numel2) > self.cap2 else
                   f"cache13 {int(numel13)} above the booked {self.cap13} (sized {'with' if self.act_epilogue else 'without'} the "
                   f"epilogue activation, gated={self.gated})")
        elif self._piece_ok:
            pass   # formhp-pf3080-1110: a prefill piece (warm-up or capture): no capture refusal, no stream pin (piece_scope)
        elif _capturing():
            why = "capture"
        else:
            key = _stream_key(dev)
            if self._stream is None:
                self._stream = key
            elif key != self._stream:
                why = "another stream"
        if why is not None:
            self.stats["misses"] += 1
            if why not in self._miss_said:
                self._miss_said.add(why)
                logger.warning("%s miss (%s): this call allocates its caches as before (misses=%d); the booked scratch holds "
                               "%d rows x top_k %d", MARK, why, self.stats["misses"], self.rows, self.top_k)
            return None
        self.stats["hits"] += 1
        return self.buf[: int(numel13)], self.buf[self._off2: self._off2 + int(numel2)]

    def describe(self) -> str:
        return (f"rows={self.rows} top_k={self.top_k} hidden={self.hidden} inter={self.inter} mib={self.nbytes / 2**20:.1f} "
                f"dtype={str(self.dtype).replace('torch.', '')} gated={int(self.gated)} act_epilogue={int(self.act_epilogue)}")


def current() -> Optional[PeerPrefillScratch]:
    return getattr(_tls, "scratch", None)


def take_caches(numel13: int, numel2: int, dtype: torch.dtype, device: Any) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """``fused_marlin_moe`` / ``lean_marlin_moe``: the active scratch's caches, or None outside a booked peer window."""
    s = getattr(_tls, "scratch", None)
    if s is None:
        return None
    return s.take(numel13, numel2, dtype, device)


def window(scratch: Optional[PeerPrefillScratch], prefill: bool):
    """The context of one peer window: the scratch for a prefill window, nothing for a decode window."""
    if scratch is None or not prefill:
        return contextlib.nullcontext()
    return scratch.active()


def moe_intermediate_of(experts: Any) -> int:
    """The tier's MoE intermediate size from its Marlin arena (``N = w2.shape[1] * 16``, as ``fused_marlin_moe`` reads it); 0
    when the experts carry no arena (tests, reference tiers) or the arena is not Marlin-packed.

    formhp-planfmt-1031 (formb218, GGUF): the rule ``w2.shape[1] * 16`` holds for an int32 Marlin ``w2`` ``[S, N/16, H * bits / 2]`` only. A
    GGUF arena's ``w2`` is the checkpoint's ggml bytes ``[S, H, row_bytes]`` -- ``shape[1]`` is the HIDDEN size, so the scratch was
    booked at an intermediate of 16 x 2560 = 40960: cache13 + cache2 = 2048 x 10 x (81920 + 40960) x 2 B = 4800 MiB instead of the
    plan's 155 MiB, and both 3080s answered "FORMHP-PEER-PFBOOK FALLBACK ... Tried to allocate 4.69 GiB" with 1.84 / 2.10 GiB free."""
    arenas = getattr(experts, "arenas", None)
    blocks = getattr(arenas, "blocks", None) or {}
    for _l, blk in sorted(blocks.items()) if isinstance(blocks, dict) else enumerate(blocks):
        w2 = getattr(blk, "w2", None)
        if w2 is not None and getattr(w2, "dim", lambda: 0)() >= 2 and _marlin_packed(blk):
            return int(w2.shape[1]) * 16
    return 0


def _marlin_packed(blk: Any) -> bool:
    """True unless a registered non-Marlin format owns ``blk`` (``expfmt.format_of_arena``: GGUF's ggml-byte arena); a block no
    format recognises (tests, reference tiers) keeps the Marlin reading."""
    try:
        from flliper.srt import formhp_expert_format as _ef

        return _ef.format_of_arena(blk).arena_kind == _ef.ARENA_MARLIN
    except Exception:  # noqa: BLE001 -- not a block any format claims: the old reading
        return True


def book_peer_scratch(peer: Any, *, device: Any, rows: int, top_k: int, hidden: int, moe_intermediate: int,
                      dtype: torch.dtype = torch.bfloat16, emit=None, marlin_arena: bool = True,
                      experts: Any = None) -> Optional[PeerPrefillScratch]:
    """Allocate the peer's held prefill scratch (``peer.pf_scratch``) -- at construction, before the peer graph capture and
    long before the first prefill. None (named) when off or when the allocation itself fails (the old path).

    ``marlin_arena`` (formhp-planfmt-1031): the scratch is the intermediate caches of the MARLIN calls (``fused_marlin_moe`` /
    ``lean_marlin_moe`` / the exprec chains -- the only ``take_caches`` consumers). An arena of another kind (GGUF: the llama mmq
    kernels) never asks for it: nothing is held for it, named once."""
    emit = emit if emit is not None else logger.info
    if not marlin_arena:
        emit(f"{MARK} skipped: the boot's arena kind is not Marlin -- no consumer of the Marlin caches (the format's own kernel "
             "allocates its intermediates); nothing is held")
        return None
    if not peer_pf_book_enabled():
        emit(f"{MARK} off (FLLIPER_FORMHP_PEER_PF_BOOK=0): the peer's prefill caches are allocated per call (old)")
        return None
    if min(int(rows), int(top_k), int(hidden), int(moe_intermediate)) <= 0:
        emit(f"{MARK} skipped: no geometry (rows={rows} top_k={top_k} hidden={hidden} inter={moe_intermediate})")
        return None
    from flliper.srt.distributed.device_communicators.barlink_abort_gate import is_poison_error

    # nemochonk-1222: sized as the call sizes its caches (planned_marlin_call: the kind's gating, the epilogue activation)
    gated, act = planned_marlin_call(experts, device=device)
    try:
        s = PeerPrefillScratch(rows, top_k, hidden, moe_intermediate, device=device, dtype=dtype, gated=gated, act_epilogue=act)
    except Exception as exc:  # noqa: BLE001 -- the old per-call allocation, by name
        if is_poison_error(exc):
            raise
        try:  # review Q1 MUSS 3: a caught OOM is no OOM step (formhp_vram_ledger.oom_caught)
            from flliper.srt import formhp_vram_ledger as _fvl

            _fvl.oom_caught("FORMHP-PEER-SCRATCH per-call caches", exc)
        except Exception:  # noqa: BLE001 -- an instrument
            pass
        emit(f"{MARK} FALLBACK per-call caches: the booked scratch did not allocate ({type(exc).__name__}: {exc})")
        return None
    peer.pf_scratch = s
    from flliper.srt import formhp_plan as _fp

    post = _fp.peer_prefill_transient_mib(int(rows), top_k=int(top_k), hidden=int(hidden), moe_intermediate=int(moe_intermediate),
                                          gated=gated, act_epilogue=act)
    emit(f"{MARK} held {s.describe()} on {s.device} (cache13 + cache2 of fused_marlin_moe at the prefill sub-chunk; part of the "
         f"plan's peer prefill transient post {post:.1f} MiB -- booked AND held, never a fresh allocation at the prefill spike; "
         f"FLLIPER_FORMHP_PEER_PF_BOOK=0 = per call)")
    return s
