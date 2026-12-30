# SPDX-License-Identifier: Apache-2.0
"""formhp-densefree-1110: the 5090 GIVES FREE the dense weights of the layers other stages run, for the episode, and takes them back after it.

The rule 10.11. (PF2b = a layer split over the cards, per episode weights VRAM -> VRAM and back, like the flip of the 27B): the layers a stage card runs during an episode
sit on THAT card; the 5090's own copy of those layers is not read until the episode is over. Until now the executor (``formhp_pf2b_swapbuild``) only COPIED -- the 5090
kept everything and the planner credited nothing (``host_dense_credit=0 why=executor_copies``). Here:

* RELEASE (``DenseFree.release``, executor phase ``go``: the place swap is committed and the V100 weight jobs have landed, i.e. every source byte has been read):
  the pages of each released tensor go back to the driver through the saver's span map (``tms_set_spans``, ready-made: d_seat_vram.TmsSpans, the mechanism of the
  expert arena rows and the VA head). The VIRTUAL ADDRESSES STAY: every captured CUDA graph of the 5090 keeps its pointers, nothing is captured at run time. Only whole
  granules inside the union of the released tensors are unmapped (a granule shared with a live neighbour stays mapped: the plan is the complement of the released
  ranges); a tensor that sits in no saver allocation is LEFT (named, its MiB counted in ``left_mib``, never credited).
* RELOAD (``DenseFree.reload``, END2 phase C3 on the scheduler thread, after every region of the episode was freed physically and BEFORE the account goes back, so nobody
  else can have taken the room; and as a guard before any forward that runs today's path): the span plan is made whole again at the same addresses, the bytes come
  back from the HOST-RAM MIRROR (pinned, made at the first release -- the dense weights are static -- and kept) or, when a live copy on a stage card is offered and the
  link is faster, VRAM -> VRAM (:func:`choose_source`; in the END2 order the stage copies are gone at C3, so today the mirror is the source).
* The household's item: ``DenseFree.posten()`` = (card, MiB owed back, episode, state). The Hauptverteiler (formhp_vram_haus, owner desk/formhp-roomoom-1110) must not
  give the released MiB to a consumer that outlives the episode: they are OWED back at C3.

Switch ``FLLIPER_FORMHP_PF2B_DENSE_FREE`` (default ON). Only under END2 (C3 owns the order). Ready-made: the saver's span map (torch_memory_saver patch 3,
vendored pdflip/tms_csrc), torch pinned memory.
"""

from __future__ import annotations

import dataclasses
import logging
import os
import threading
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

MARK = "FORMHP-PF2B-DENSEFREE"
ENV = "FLLIPER_FORMHP_PF2B_DENSE_FREE"
MIB = 1 << 20
GRANULE = 2 << 20
#: measured-order rates (GB/s) the source choice starts from; the executor can pass live ones
HOST_GBPS = 24.0
PEER_GBPS = 20.0
#: below this share of the planned MiB actually released the executor withdraws its report (the planner then credits 0, named)
MIN_SHARE = 0.5


#: formhp-pf2b-mirrorarena-1126 (286): the host mirror of the released dense weights is ONE page-locked block of exactly its size (default on;
#: 0 = one torch pinned buffer a tensor, each rounded up to a power of two, as before)
MIRROR_ARENA_ENV = "FLLIPER_FORMHP_PF2B_DENSE_MIRROR_ARENA"


#: (459) the host account's post of the mirror's page-locked block(s)
MIRROR_POST = "pf2b_dense_mirror"
MIRROR_BOOK_ENV = "FLLIPER_FORMHP_PF2B_DENSE_MIRROR_BOOK"
#: (459) tried / pinned-late counts of this process, and the block bytes booked
MIRROR_STATS: Dict[str, int] = {"booked_mib": 0, "repin_tried": 0, "repin_ok": 0}


def mirror_book_on() -> bool:
    """(459) default ON: the mirror's block is booked at the host account BEFORE it is made, and a block that could not be page-locked is
    asked again at the next release (0 = neither, as before)."""
    return str(os.environ.get(MIRROR_BOOK_ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def _konto() -> Any:
    """The host account, or None (switched off / not to be had). Never raises."""
    try:
        from flliper.srt import formhp_host_konto as _hk

        return _hk.konto() if _hk.enabled() else None
    except Exception:  # noqa: BLE001 -- the account is an attachment, never a requirement
        return None


def _book_mirror(nbytes: int, why: str) -> None:
    """formhp-pf2b-mirrorbook-1201 (459): the mirror's block as a post of the host account. ``book`` makes room FIRST when the bytes would
    cross the floor (the givers hand back: the RESERVE rows' standby copies) and books ALWAYS -- host RAM is never a refusal.

    An OOM is an allocation that did not go through the distributor. Z1E86 01.12.: 2641 MiB of page-locked host
    memory, asked from nobody, on a host with 3.7 GiB available -- the registration failed ("registered=False"), the block stayed pageable
    for the boot, and the reload of the dense weights at every episode's end took 256-6334 ms instead of 114 ms (the pages came back from
    swap). Never raises."""
    k = _konto()
    if k is None or int(nbytes) == 0:
        return
    try:
        k.book(MIRROR_POST, int(nbytes), why)
        MIRROR_STATS["booked_mib"] += int(nbytes) >> 20
    except Exception:  # noqa: BLE001
        pass


def mirror_arena_on() -> bool:
    return os.environ.get(MIRROR_ARENA_ENV, "1").strip().lower() not in ("0", "false", "off", "no")


def enabled() -> bool:
    return str(os.environ.get(ENV, "1")).strip().lower() not in ("0", "false", "no", "off")


#: formhp-densefree-wholeseg-1130 (389): an allocation the released tensors cover wholly keeps ONE granule mapped (default ON; 0 = the empty
#: plan of before, which the saver reads as "everything stays mapped")
WHOLE_KEEP_ENV = "FLLIPER_FORMHP_PF2B_DENSE_WHOLE_KEEP"


def whole_keep_on() -> bool:
    return str(os.environ.get(WHOLE_KEEP_ENV, "1")).strip().lower() not in ("0", "false", "no", "off")


#: (388) the PHYS instrument: the driver's free bytes are read around every segment's unmap (default ON: one ``mem_get_info`` a segment,
#: device-measured ~80 reads for a PF2b episode's release; 0 = off)
PHYS_ENV = "FLLIPER_FORMHP_PF2B_DENSE_PHYS"


def phys_on() -> bool:
    return str(os.environ.get(PHYS_ENV, "1")).strip().lower() not in ("0", "false", "no", "off")


def _ledger_window(why: str) -> None:
    """(392) formhp-pfpartial-1031 PEAK WINDOW, for the dense weights: right BEFORE their pages leave or return (non-torch bytes of the card change),
    the memory ledger reads the allocator's peak of the window so far with the free VRAM it really had (``formhp_vram_ledger.close_window`` -- what the
    arena rows and the KV pages do since 31.10.). Device Z1E28 30.11., after an image phase: "NEAR-OOM ... CUDA free at the peak -3763 MiB ...
    used=36370 ... delta=+17573 open scopes={chunk room lent (held) 12572, image part 384}" -- the image model's peak (it stood in the room the dense
    weights and the rows had left) charged at the free VRAM read AFTER they were back: the same bytes twice, more than the card has. An instrument:
    never raises, a no-op without an armed ledger."""
    try:
        from flliper.srt import formhp_vram_ledger as _fvl

        _fvl.close_window(why)
    except Exception:  # noqa: BLE001 -- an instrument never breaks the release
        pass


class DenseReloadFailed(RuntimeError):
    """A released weight could not be mapped back (no room / a saver refusal): LOUD, the 5090 must not run a forward over unmapped weights."""


@dataclasses.dataclass
class Report:
    episode: int
    planned_mib: float = 0.0
    released_mib: float = 0.0
    left_mib: float = 0.0
    tensors: int = 0
    segments: int = 0
    mirror_new_mib: float = 0.0
    ms: float = 0.0
    why_left: str = ""
    source: str = "-"
    spill_new_mib: float = 0.0       # (382) MiB written to the spill file by this release (no host mirror for them)

    def line(self, what: str) -> str:
        return (f"{MARK} {what} episode={self.episode} planned={self.planned_mib:.0f}MiB released={self.released_mib:.0f}MiB left={self.left_mib:.0f}MiB "
                f"tensors={self.tensors} segments={self.segments} mirror_new={self.mirror_new_mib:.0f}MiB source={self.source} ms={self.ms:.1f}"
                + (f" spill_new={self.spill_new_mib:.0f}MiB" if self.spill_new_mib else "")
                + (f" left_why={self.why_left}" if self.why_left else ""))


# ---------------------------------------------------------------------------------------------------------------------------
# pure arithmetic
# ---------------------------------------------------------------------------------------------------------------------------
def inner_ranges(extents: Sequence[Tuple[int, int]], granule: int = GRANULE) -> List[Tuple[int, int]]:
    """Byte ranges of one saver allocation that may be unmapped: the union of the tensors' [lo, hi) extents (touching ones merged), each shrunk to WHOLE granules
    (lo up, hi down). A granule only partly covered by released tensors is never in the result (a live neighbour sits in it)."""
    g = int(granule)
    iv = sorted((int(a), int(b)) for a, b in extents if int(b) > int(a))
    merged: List[List[int]] = []
    for a, b in iv:
        if merged and a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    out = []
    for a, b in merged:
        a2, b2 = -(-a // g) * g, (b // g) * g
        if b2 > a2:
            out.append((a2, b2))
    return out


def mapped_plan(size: int, released: Sequence[Tuple[int, int]]) -> List[Tuple[int, int]]:
    """The saver's span plan = the byte ranges that STAY mapped: the allocation minus the released ranges."""
    plan, pos = [], 0
    for a, b in sorted(released):
        if a > pos:
            plan.append((pos, a))
        pos = max(pos, b)
    if pos < int(size):
        plan.append((pos, int(size)))
    return plan


def choose_source(nbytes: int, *, host_gbps: float = HOST_GBPS, peer_gbps: float = PEER_GBPS, peer_alive: bool = False) -> str:
    """The source of a reload. formhp-pfgap-1110, the dense weights go VRAM -> VRAM once per episode and BACK the same way -- the stage card's
    copy is the source whenever it is alive (``peer``); the pinned host mirror (``host``) is the emergency path only (no live copy: a V100 stage, an ended swap, a
    peer read that raised). The rates are kept in the signature for the callers; they no longer decide."""
    return "peer" if peer_alive else "host"


# ---------------------------------------------------------------------------------------------------------------------------
# device ops (the real ones; tests inject a fake with the same methods)
# ---------------------------------------------------------------------------------------------------------------------------
class TmsOps:
    """The saver's span map + torch copies. ``available`` False = the hook has no span symbols (a stock wheel): nothing is ever released."""

    def __init__(self, spans: Any = None):
        self._spans = spans

    @property
    def spans(self) -> Any:
        if self._spans is None:
            from flliper.srt.pdflip import d_seat_vram as V

            self._spans = V.tms()
        return self._spans

    @property
    def available(self) -> bool:
        try:
            return bool(getattr(self.spans, "available", False))
        except Exception:  # noqa: BLE001
            return False

    def granule(self, tensor: Any) -> int:
        try:
            from flliper.srt.pdflip import d_seat_vram as V

            return int(V.granule_for(tensor.device))
        except Exception:  # noqa: BLE001
            return GRANULE

    def segments(self) -> List[Tuple[int, int]]:
        import torch

        return sorted((int(s["address"]), int(s["total_size"])) for s in torch.cuda.memory_snapshot())

    def info_size(self, base: int) -> Optional[int]:
        i = self.spans.info(int(base))
        return None if i is None else int(i.size)

    def set_spans(self, base: int, plan: Sequence[Tuple[int, int]]) -> int:
        return int(self.spans.set_spans(int(base), list(plan), now=True))

    def free_bytes(self) -> Optional[int]:
        """(388) the driver's free bytes NOW (the PHYS instrument of a release); None = not readable."""
        try:
            import torch

            return int(torch.cuda.mem_get_info()[0])
        except Exception:  # noqa: BLE001
            return None

    def backup(self, tensor: Any) -> Any:
        import torch

        src = tensor.detach().view(-1).view(torch.uint8)
        from flliper.srt.formhp_capture_gate import gated_pin  # (279) pageable where the pinned pool is exhausted

        buf = gated_pin(torch.empty, int(src.numel()), dtype=torch.uint8, device="cpu", what="pf2b.densefree.backup")
        buf.copy_(src, non_blocking=True)
        return buf

    def arena(self, nbytes: int) -> Any:
        """formhp-pf2b-mirrorarena-1126 (286): ONE page-locked block of exactly ``nbytes`` -- an anonymous mapping registered with CUDA
        (formhp_formstore.PinnedBlock, the form ring's own kind; its ``.t`` is the uint8 tensor, ``.pinned`` says whether the registration took).
        None = not to be had: the per-tensor buffers of before."""
        try:
            from flliper.srt.layers.moe.formhp_formstore import PinnedBlock

            blk = PinnedBlock(int(nbytes))
            return blk if getattr(blk, "t", None) is not None else None
        except Exception:  # noqa: BLE001 -- no mapping: the buffers of before
            return None

    def backup_into(self, tensor: Any, buf: Any) -> Any:
        """(286) The bytes of ``tensor`` into ``buf`` (a slice of the mirror's block, or the tensor's own mirror again). -> ``buf``."""
        import torch

        buf.copy_(tensor.detach().view(-1).view(torch.uint8), non_blocking=True)
        return buf

    def restore(self, tensor: Any, buf: Any) -> None:
        import torch

        tensor.detach().view(-1).view(torch.uint8).copy_(buf, non_blocking=True)

    def sync(self, tensor: Any = None) -> None:
        import torch

        torch.cuda.synchronize(tensor.device if tensor is not None else None)

    # (382) formhp-dense-spill-1130: a tensor's bytes to / from the spill file, through ONE page-aligned transfer buffer (registered with CUDA when it can be)
    def _spill_buf(self) -> Any:
        buf = getattr(self, "_spill_block", None)
        if buf is None:
            from flliper.srt import formhp_dense_spill as _sp
            from flliper.srt.layers.moe.formhp_formstore import PinnedBlock

            buf = self._spill_block = PinnedBlock(_sp.chunk_bytes())
        return buf

    def spill_out(self, tensor: Any, spill: Any, offset: int) -> int:
        import torch

        from flliper.srt import formhp_dense_spill as _sp

        blk = self._spill_buf()
        return _sp.copy_out(tensor.detach().view(-1).view(torch.uint8), spill, int(offset), blk.t, blk.mm)

    def spill_in(self, tensor: Any, spill: Any, offset: int) -> int:
        import torch

        from flliper.srt import formhp_dense_spill as _sp

        blk = self._spill_buf()
        return _sp.copy_in(tensor.detach().view(-1).view(torch.uint8), spill, int(offset), blk.t, blk.mm)

    # (51) the bytes of a saver allocation that STAY mapped by the plan, as raw byte ranges of its base (see DenseFree.release)
    class _Raw:
        def __init__(self, ptr: int, n: int):
            self.__cuda_array_interface__ = {"shape": (int(n),), "typestr": "|u1", "data": (int(ptr), False), "version": 2}

    def raw_backup(self, device: Any, base: int, ranges: Sequence[Tuple[int, int]]) -> List[Tuple[int, int, Any]]:
        """D2H of the byte ranges ``[a, b)`` of the allocation at ``base`` (they must be mapped): [(offset, bytes, pinned host buffer)]. The device view
        is torch's own zero-copy import of a CUDA Array Interface object (nothing built here)."""
        import torch

        out = []
        for a, b in ranges:
            n = int(b) - int(a)
            if n <= 0:
                continue
            src = torch.as_tensor(self._Raw(int(base) + int(a), n), device=device)
            from flliper.srt.formhp_capture_gate import gated_pin  # (279)

            buf = gated_pin(torch.empty, n, dtype=torch.uint8, device="cpu", what="pf2b.densefree.kept")
            buf.copy_(src, non_blocking=True)
            out.append((int(a), n, buf))
        return out

    def raw_restore(self, device: Any, base: int, saved: Sequence[Tuple[int, int, Any]]) -> None:
        import torch

        for a, n, buf in saved:
            torch.as_tensor(self._Raw(int(base) + int(a), int(n)), device=device).copy_(buf, non_blocking=True)

    # (47) the verification's two reads: an ops object without them (a test double of the release / reload logic) is not verified
    def readback(self, tensor: Any) -> Any:
        return self.backup(tensor)

    @staticmethod
    def differ(got: Any, want: Any) -> int:
        """Bytes that differ (-1 = another size)."""
        if int(got.numel()) != int(want.numel()):
            return -1
        return int((got != want).sum())


@dataclasses.dataclass
class _Seg:
    base: int
    size: int
    ranges: List[Tuple[int, int]]
    keys: List[str]


class DenseFree:
    """The release / reload of one process (the host). One instance per process (:func:`get`); state is touched on the scheduler thread only (the lock covers a
    test or a guard from another thread)."""

    def __init__(self, ops: Any = None):
        self.ops = ops if ops is not None else TmsOps()
        self._lock = threading.RLock()
        self._tensors: Dict[str, Any] = {}
        self._mirror: Dict[str, Tuple[Any, int, int]] = {}     # key -> (pinned buffer, tensor._version at backup, bytes)
        #: (382) formhp-dense-spill-1130: the tensors whose copy is NOT a host mirror but a range of the spill file: key -> (offset, version, bytes)
        self._fmirror: Dict[str, Tuple[int, int, int]] = {}
        self._spill: Any = None
        self._arenas: List[Any] = []                      # (286) the mirror's block(s): kept for the boot, as the mirror is
        self._segs: List[_Seg] = []
        self.state = "resident"                           # "resident" | "released"
        self.episode = -1
        self.owed_mib = 0.0
        self.last: Optional[Report] = None

    # -- formhp-pf2b-mirrorarena-1126 (286): the mirror is ONE block of exactly its size --------------------------------------------
    def _mirror_arena(self, items: Sequence[Tuple[str, Any]]) -> Dict[str, Any]:
        """-> {key: its slice of ONE page-locked block made for exactly these tensors}; {} = the per-tensor buffers of before (the switch off,
        an ops without a block, a block that cannot be had).

        Z1D71 (12af352e9e), the first pin census at the device (rank 0, after two episodes): the mirror's 138 buffers -- "16 x
        uint8[83886080]", "6 x uint8[68157440]", "88 x uint8[6553600]", "22 x uint8[31457280]", "6 x uint8[41943040]" -- hold 3120 MiB in
        4608 MiB of blocks: torch's pinned-host allocator rounds EVERY buffer up to a power of two (80 MiB -> 128, 65 -> 128, 6.25 -> 8,
        30 -> 32, 40 -> 64). 1.5 GiB of page-locked host memory for nothing, kept for the whole boot, on a host that stood at 2.1 GiB
        available ("pinned host pool exhausted" ended a stage pass and the server). One mapping of the summed size, registered once
        (the form ring's own kind), carries them all; torch reads a registered mapping as pinned (the census lists the ring)."""
        if not items or not mirror_arena_on():
            return {}
        mk = getattr(self.ops, "arena", None)
        if not callable(mk):
            return {}
        offs: List[Tuple[str, int, int]] = []
        total = 0
        for k, t in items:
            nb = self._nb(t)
            offs.append((k, total, nb))
            total += (nb + 4095) & ~4095          # every tensor on a page of its own start: a D2H / H2D never shares a page with a neighbour's
        book = mirror_book_on()
        if book:
            # (459) BEFORE the block is made: the account makes the room the pin needs (a booking after the fact frees nothing in time)
            _book_mirror(total, f"the dense mirror's ONE page-locked block for {len(offs)} tensor(s), kept for the boot")
        try:
            blk = mk(total)
        except Exception:  # noqa: BLE001 -- the buffers of before
            blk = None
        if blk is None:
            # the per-tensor buffers of before hold the same bytes (rounded up by torch's pinned allocator): the post stays
            return {}
        self._arenas.append(blk)
        self.mirror_block_mib = float(getattr(self, "mirror_block_mib", 0.0)) + total / MIB
        logger.info("%s MIRROR: one page-locked block of %.0f MiB for %d tensor(s) (exactly their %.0f MiB, each on its own page; registered=%s) "
                    "instead of one buffer each rounded up to a power of two (%s=0 = the buffers; formhp-pf2b-mirrorarena-1126)", MARK,
                    total / MIB, len(offs), sum(nb for _k, _o, nb in offs) / MIB, bool(getattr(blk, "pinned", False)), MIRROR_ARENA_ENV)
        return {k: blk.t[o: o + nb] for k, o, nb in offs}

    def _repin_mirror(self) -> int:
        """formhp-pf2b-mirrorrepin-1201 (459): a mirror block that could not be page-locked when it was made is asked again -- at a RELEASE
        (an episode's event, never a clock), after the account made the room the pin needs. -> blocks pinned by this call.

        The block is kept for the boot; without this ONE refused registration made every later episode's reload a copy out of pageable
        (swappable) memory: Z1E86 01.12., episodes 2-7 of that boot: reload ms=421.5 / 6333.9 / 1456.8 / 1181.7 / 255.9 / 270.0 (pinned,
        the boot before: 113.4-115.0)."""
        if not mirror_book_on():
            return 0
        n = 0
        for blk in self._arenas:
            fn = getattr(blk, "repin", None)
            if getattr(blk, "pinned", True) or not callable(fn):
                continue
            nb = int(getattr(blk, "nbytes", 0) or 0)
            MIRROR_STATS["repin_tried"] += 1
            freed = 0
            try:
                k = _konto()
                av = k.avail() if k is not None else None
                if k is not None and av is not None and int(av) - nb < int(k.floor_bytes):
                    freed = int(k.make_room(nb + int(k.floor_bytes) - int(av), why="the dense mirror's block is page-locked late",
                                            exclude=(MIRROR_POST,)) or 0)
                ok = bool(fn())
            except Exception as exc:  # noqa: BLE001 -- unpinned still works
                ok = False
                logger.info("%s MIRROR REPIN raised %s: %s -- the block stays pageable", MARK, type(exc).__name__, str(exc)[:120])
            if ok:
                n += 1
                MIRROR_STATS["repin_ok"] += 1
            t = MIRROR_STATS["repin_tried"]
            if ok or t <= 4 or (t & (t - 1)) == 0:
                logger.info("%s MIRROR REPIN: the block of %.0f MiB %s (try #%d of this process, %d pinned late; the account's givers handed "
                            "%.0f MiB back before it; %s=0 = never asked again; formhp-pf2b-mirrorrepin-1201)", MARK, nb / MIB,
                            "is page-locked NOW" if ok else "is still refused -- pageable copies for this episode", t,
                            int(MIRROR_STATS["repin_ok"]), freed / MIB, MIRROR_BOOK_ENV)
        return n

    # -- the household's item ---------------------------------------------------------------------------------------------------
    @property
    def resident(self) -> bool:
        return self.state == "resident"

    def posten(self, card: int = 0) -> Dict[str, Any]:
        """The item for the Hauptverteiler: MiB of ``card`` (the 5090) owed back at the episode's C3 (0 when resident)."""
        return {"card": int(card), "owed_mib": float(self.owed_mib), "episode": int(self.episode), "state": self.state,
                "name": "pf2b_dense_owed", "due": "END2 C3 (before the booking's account goes back)"}

    # -- release ---------------------------------------------------------------------------------------------------------------
    def release(self, tensors: Mapping[str, Any], episode: int, spill: Any = None) -> Report:
        """``spill`` (382, formhp-dense-spill-1130; a ``formhp_dense_spill.SpillFile``): a tensor that has NO host mirror yet gets its copy in that file
        instead of a new page-locked mirror (the image phase's release of the layers no PF2b episode ever gives: ~3.7 GiB the host does not have). A tensor
        with a host mirror keeps it. None = every new copy is a host mirror, as before (the PF2b episode's call)."""
        import time

        with self._lock:
            if not self.resident:
                raise RuntimeError(f"{MARK}: release while episode {self.episode} still holds a release (reload first)")
            t0 = time.perf_counter()
            rep = Report(episode=int(episode))
            by_seg: Dict[int, Tuple[int, List[Tuple[str, int, int, Any]]]] = {}
            try:
                segs = self.ops.segments()
            except Exception as exc:  # noqa: BLE001
                rep.left_mib = rep.planned_mib = sum(self._nb(t) for t in tensors.values()) / MIB
                rep.why_left = f"no segment map ({type(exc).__name__})"
                self.last = rep
                return rep
            starts = [a for a, _ in segs]
            import bisect

            for key, t in tensors.items():
                nb = self._nb(t)
                rep.planned_mib += nb / MIB
                why = self._unfit(t)
                ptr = int(t.data_ptr())
                i = bisect.bisect_right(starts, ptr) - 1
                if why is None and (i < 0 or ptr + nb > segs[i][0] + segs[i][1]):
                    why = "in no saver segment"
                if why is not None:
                    rep.left_mib += nb / MIB
                    rep.why_left = rep.why_left or why
                    continue
                base, size = segs[i]
                by_seg.setdefault(base, (size, []))[1].append((key, ptr - base, nb, t))
            plans: List[Tuple[_Seg, List[Tuple[str, Any]]]] = []
            for base, (size, items) in by_seg.items():
                isz = self.ops.info_size(base)
                if isz is None or int(isz) != int(size):
                    rep.left_mib += sum(nb for _k, _o, nb, _t in items) / MIB
                    rep.why_left = rep.why_left or "segment unknown to the saver"
                    continue
                g = self.ops.granule(items[0][3])
                ranges = inner_ranges([(o, o + nb) for _k, o, nb, _t in items], g)
                if not ranges:
                    rep.left_mib += sum(nb for _k, _o, nb, _t in items) / MIB
                    rep.why_left = rep.why_left or "no whole granule"
                    continue
                plans.append((_Seg(base, size, ranges, [k for k, _o, _nb, _t in items]), [(k, t) for k, _o, _nb, t in items]))
            # 1. the mirror (first release: D2H; later: only when a weight was written since) -- before ANY page goes
            todo = []
            need = []
            to_file: List[Tuple[str, Any, Optional[Tuple[int, int, int]]]] = []
            spill_out = getattr(self.ops, "spill_out", None) if spill is not None else None
            for seg, items in plans:
                for k, t in items:
                    ent = self._mirror.get(k)
                    if ent is None and callable(spill_out):
                        # (382) no host mirror and a spilling release: the file holds this tensor's copy (written once; again only when a weight was written since)
                        fent = self._fmirror.get(k)
                        if fent is None or fent[1] != int(getattr(t, "_version", 0)) or fent[2] != self._nb(t):
                            to_file.append((k, t, fent))
                        continue
                    if ent is None or ent[1] != int(getattr(t, "_version", 0)) or ent[2] != self._nb(t):
                        need.append((k, t, ent))
            if to_file:
                self._spill = spill
                for k, t, fent in to_file:
                    nb = self._nb(t)
                    off = int(fent[0]) if (fent is not None and fent[2] == nb) else int(spill.reserve(nb))
                    spill_out(t, spill, off)                # blocking: every byte is in the file before any page goes
                    self._fmirror[k] = (off, int(getattr(t, "_version", 0)), nb)
                    rep.spill_new_mib += nb / MIB
            into = getattr(self.ops, "backup_into", None)
            self._repin_mirror()     # (459) a block made unpinned (the host was short then) is asked again before this episode copies through it
            at = self._mirror_arena([(k, t) for k, t, ent in need if ent is None or ent[2] != self._nb(t)]) if callable(into) else {}
            for k, t, ent in need:
                nb = self._nb(t)
                if ent is not None and ent[2] == nb and callable(into):
                    buf = into(t, ent[0])                # (286) a weight written since: its own mirror again, no new buffer
                elif k in at:
                    buf = into(t, at[k])                 # (286) a slice of the mirror's ONE block
                else:
                    buf = self.ops.backup(t)
                self._mirror[k] = (buf, int(getattr(t, "_version", 0)), nb)
                rep.mirror_new_mib += nb / MIB
                todo.append(t)
            if todo:
                self.ops.sync(todo[0])
            _ledger_window(f"dense weights leave (episode {int(episode)})")   # (392)
            # 2. unmap (same virtual addresses stay)
            # formhp-pf2b-densekeep-1122 (51): ... and so does NOTHING ELSE of the segment. The saver keeps the bytes of an extent only when the extent lies
            # WHOLLY inside a range of the plan (tms_csrc/core.cpp set_spans: "keep every extent wholly inside the new plan (its bytes stay), unmap the rest,
            # map the uncovered ranges"); a stock torch segment is ONE extent, so the first plan with a hole unmaps the whole segment and maps the ranges
            # that stay with FRESH pages. Z1B76 (dcc9de0117), the same probe pass before / after one episode, layers 30 / 31 / 35 (given to
            # the 3080s): the shared expert's share 0.0031 / 0.0052 / 0.0039 -> 0 (exactly), the routed lanes by tier "0=382,1=67,2=43,3=1,4=25,5=2" ->
            # "0=520" (the router picks the same experts for every token), the MoE step -72 % / -36 % / -36 %; layer 27 unchanged. The routers and shared
            # experts of the stage layers -- "they stay on the 5090" -- lie in the same segments as the released tensors and came back as zeros; every
            # answer after an episode was wrong ("17 + 25" -> "17"), the reloaded tensors themselves bit-exact (VERIFY differ=0).
            # Now: the ranges that stay are read to the host before the plan goes in and written back right after it.
            done: List[_Seg] = []
            raw_b, raw_r = getattr(self.ops, "raw_backup", None), getattr(self.ops, "raw_restore", None)
            kept_bytes, t_keep, kept_segs = 0, 0.0, 0
            phys_fn = getattr(self.ops, "free_bytes", None) if phys_on() else None
            phys: List[Tuple[int, int, str]] = []          # (388) (bytes the plan unmapped, bytes the driver's free figure rose, first key) a segment
            whole_segs = 0
            for seg, items in plans:
                keep = mapped_plan(seg.size, seg.ranges)
                if not keep and whole_keep_on():
                    # formhp-densefree-wholeseg-1130 (389). The released tensors cover their allocation WHOLLY (one weight alone in its torch
                    # segment: every GDN layer's in_proj_qkvz, 80 MiB) -- the plan of what stays mapped is EMPTY, and the saver reads an empty
                    # plan as the STOCK mapping (tms_csrc/core.cpp set_spans: "One range over the whole allocation IS the stock mapping" ->
                    # plan.clear(); apply-now: "if (want.empty()) want.push_back((0, md.size))"): nothing is unmapped, rc 0, and this release
                    # counted the bytes as given. Device Z1E25 (519916b63b) 30.11., the PHYS instrument: "PHYS episode=1
                    # unmapped=2600MiB driver_free=+800MiB (31 %) | segments 80: full 45 (800 MiB) ... none 35 (1800 MiB) | ... none:
                    # model.layers.46.linear_attn/in_proj_qkvz.weight (80->+0)" -- a PF2b episode's release, credited by the planner as 2600 MiB
                    # of room on the 5090 since 10.11.; the image phase's 6294 MiB: +1924 (Z1E24). ONE granule stays mapped as the plan (its
                    # bytes go through the KEPT read / write-back like every range that stays); the rest of the allocation really goes.
                    g = int(self.ops.granule(items[0][1]))
                    if int(seg.size) <= g:
                        rep.left_mib += sum(self._nb(t) for _k, t in items) / MIB
                        rep.why_left = rep.why_left or "an allocation of one granule (nothing beside the granule that must stay)"
                        continue
                    keep = [(0, g)]
                    seg.ranges = [(g, int(seg.size))]
                    whole_segs += 1
                f0 = phys_fn() if callable(phys_fn) else None
                saved, dev = None, None
                if raw_b is not None and raw_r is not None and keep:
                    tk = time.perf_counter()
                    dev = items[0][1].device
                    saved = raw_b(dev, seg.base, keep)
                    self.ops.sync(items[0][1])
                    t_keep += time.perf_counter() - tk
                rc = self.ops.set_spans(seg.base, keep)
                if rc != 0:
                    self.ops.set_spans(seg.base, [(0, seg.size)])
                    if saved is not None:           # the refused plan may have dropped extents too: what stayed AND this segment's tensors go back in
                        raw_r(dev, seg.base, saved)
                        for k, t in items:
                            self._restore(k, t)
                        self.ops.sync(items[0][1])
                    rep.left_mib += sum(self._nb(t) for _k, t in items) / MIB
                    rep.why_left = rep.why_left or f"set_spans rc={rc}"
                    continue
                if saved is not None:
                    tk = time.perf_counter()
                    raw_r(dev, seg.base, saved)
                    self.ops.sync(items[0][1])
                    t_keep += time.perf_counter() - tk
                    kept_bytes += sum(n for _a, n, _b in saved)
                    kept_segs += 1
                done.append(seg)
                for k, t in items:
                    self._tensors[k] = t
                    rep.tensors += 1
                rep.released_mib += sum(b - a for a, b in seg.ranges) / MIB
                if f0 is not None:
                    f1 = phys_fn()
                    if f1 is not None:
                        phys.append((int(sum(b - a for a, b in seg.ranges)), int(f1) - int(f0), str(seg.keys[0]) if seg.keys else "-"))
            if phys:
                self._phys_note(int(episode), phys)
            if whole_segs:
                self.whole_segs = int(getattr(self, "whole_segs", 0)) + whole_segs
                if not getattr(self, "_whole_said", False):
                    self._whole_said = True
                    logger.info("%s WHOLE-SEGMENT episode=%d: %d of %d allocation(s) are covered wholly by the released tensors -- one granule of each stays "
                                "mapped as the plan (an empty plan is the saver's STOCK mapping: nothing would go); named once per boot "
                                "(%s=0 = the empty plan as before; formhp-densefree-wholeseg-1130)", MARK, int(episode), whole_segs, len(plans), WHOLE_KEEP_ENV)
            self._segs = done
            rep.segments = len(done)
            rep.ms = (time.perf_counter() - t0) * 1e3
            if done:
                self.state, self.episode, self.owed_mib = "released", int(episode), rep.released_mib
            self.last = rep
            logger.info("%s", rep.line("release"))
            if kept_segs:
                logger.info("%s KEPT episode=%d segments=%d kept=%.0fMiB ms=%.1f (the bytes of the released segments that stay mapped were read to the host and "
                            "written back around the plan: the saver maps them with fresh pages; formhp-pf2b-densekeep-1122)", MARK, int(episode), kept_segs,
                            kept_bytes / MIB, t_keep * 1e3)
            return rep

    # -- reload ----------------------------------------------------------------------------------------------------------------
    def reload(self, episode: Optional[int] = None, *, peer_src: Optional[Mapping[str, Callable[[Any], None]]] = None, host_gbps: float = HOST_GBPS,
               peer_gbps: float = PEER_GBPS) -> Report:
        """Map every released range back at the same addresses and refill the tensors. Raises :class:`DenseReloadFailed` after trying every segment; the state
        stays ``released`` for the segments that failed (a retry maps only those)."""
        import time

        with self._lock:
            rep = Report(episode=int(self.episode if episode is None else episode))
            if self.resident:
                return rep
            t0 = time.perf_counter()
            _ledger_window(f"dense weights return (episode {int(rep.episode)})")   # (392): the peak that stood in their room, read before they are back
            failed: List[_Seg] = []
            first = ""
            n_peer = n_host = n_failed = n_file = 0
            for seg in self._segs:
                rc = self.ops.set_spans(seg.base, [(0, seg.size)])
                if rc != 0:
                    failed.append(seg)
                    first = first or f"set_spans rc={rc} base=0x{seg.base:x} ({sum(b - a for a, b in seg.ranges) / MIB:.0f} MiB)"
                    continue
                for k in seg.keys:
                    t = self._tensors[k]
                    use = choose_source(self._nb(t), host_gbps=host_gbps, peer_gbps=peer_gbps, peer_alive=bool(peer_src and k in peer_src))
                    landed = False
                    if use == "peer":
                        try:
                            peer_src[k](t)   # type: ignore[index]
                            n_peer += 1
                            landed = True
                        except Exception as exc:  # noqa: BLE001 -- the emergency path: the host mirror (named, counted)
                            n_failed += 1
                            logger.warning("%s peer read of %s failed (%s: %s) -- the host mirror is the source for it", MARK, k, type(exc).__name__, str(exc)[:120])
                    if not landed:
                        # formhp-pf2b-densemirror-1124 (114): the restore is an in-place write -- it raises the tensor's version, and the next
                        # release then took the mirror for stale ("a weight was written since") and made it again: Z1C29 / Z1C30, EVERY
                        # episode "DENSEFREE release ... mirror_new=2371MiB ... ms=235.0" (the D2H of 2.4 GiB into a fresh pinned buffer, inside
                        # the blocking part before the READY). The tensor holds the mirror's bytes now: the mirror is that version's
                        # (:meth:`_restore` re-stamps the copy it read, host mirror or spill file).
                        if self._restore(k, t) == "file":
                            n_file += 1
                        else:
                            n_host += 1
                    rep.tensors += 1
                rep.released_mib += sum(b - a for a, b in seg.ranges) / MIB
                rep.segments += 1
            if rep.tensors:
                self.ops.sync(next(iter(self._tensors.values())))
            if not failed:
                self._verify(rep)
            rep.source = f"host={n_host}/peer={n_peer}" + (f"/file={n_file}" if n_file else "") + (f"/peer_failed={n_failed}" if n_failed else "")
            rep.ms = (time.perf_counter() - t0) * 1e3
            self._segs = failed
            if failed:
                self.owed_mib = sum(b - a for s in failed for a, b in s.ranges) / MIB
                logger.error("%s", rep.line("RELOAD FAILED") + f" first={first}")
                raise DenseReloadFailed(f"{MARK}: {len(failed)} segment(s) could not be mapped back, first: {first}")
            self.state, self.owed_mib = "resident", 0.0
            self._tensors.clear()
            self.last = rep
            logger.info("%s", rep.line("reload"))
            return rep

    def _phys_note(self, episode: int, phys: Sequence[Tuple[int, int, str]]) -> None:
        """formhp-image-phase-1129 (388), the PHYS instrument: what the release gave the DRIVER, a segment at a time. Device Z1E24 30.11.:
        "release ... released=6294MiB" five times while the card's free bytes rose by 1832-1924 MiB (``mem_get_info`` inside,
        ``nvidia-smi`` at 100 ms outside: 31355 -> 29641 MiB used) -- ``released`` counts the ranges the plan unmapped, nobody had read the
        driver. One line: the two sums and the segments by effect (full >= 90 % of their unmapped bytes arrived at the driver, none <= 10 %),
        with the first tensors of each kind -- which weights give their memory back and which do not. An instrument: it names."""
        virt = sum(v for v, _d, _k in phys)
        drv = sum(d for _v, d, _k in phys)
        full = [(v, d, k) for v, d, k in phys if v > 0 and d >= 0.9 * v]
        none = [(v, d, k) for v, d, k in phys if v > 0 and d <= 0.1 * v]
        part = [(v, d, k) for v, d, k in phys if v > 0 and 0.1 * v < d < 0.9 * v]

        def some(rows: Sequence[Tuple[int, int, str]]) -> str:
            rows = sorted(rows, key=lambda r: -r[0])[:4]
            return ", ".join(f"{k} ({v / MIB:.0f}->{d / MIB:+.0f})" for v, d, k in rows) or "-"

        self.last_phys = {"virtual_mib": virt / MIB, "driver_mib": drv / MIB, "full": len(full), "partial": len(part), "none": len(none)}
        line = (f"{MARK} PHYS episode={episode} unmapped={virt / MIB:.0f}MiB driver_free={drv / MIB:+.0f}MiB ({100.0 * drv / max(1, virt):.0f} %) | "
                f"segments {len(phys)}: full {len(full)} ({sum(v for v, _d, _k in full) / MIB:.0f} MiB) partial {len(part)} "
                f"({sum(v for v, _d, _k in part) / MIB:.0f} MiB -> {sum(d for _v, d, _k in part) / MIB:+.0f}) none {len(none)} "
                f"({sum(v for v, _d, _k in none) / MIB:.0f} MiB) | full: {some(full)} | none: {some(none)} | partial: {some(part)} "
                f"({PHYS_ENV}=0 = off; formhp-image-phase-1129)")
        (logger.warning if drv < 0.9 * virt else logger.info)("%s", line)

    def mirrored(self, k: str) -> bool:
        """Does tensor ``k`` have a page-locked host mirror (a PF2b episode gave it once)? (formhp-image-phase-1129: the image phase releases
        those first -- their way back is the cheapest -- and sends only the others to the spill file.)"""
        return k in self._mirror

    def _restore(self, k: str, t: Any) -> str:
        """The bytes of tensor ``k`` back from its copy -- the host mirror when it has one, else its range of the spill file (382) -- and the copy re-stamped
        with the tensor's version ((114): the restore itself raises it). -> "host" | "file"."""
        ent = self._mirror.get(k)
        if ent is not None:
            self.ops.restore(t, ent[0])
            self._mirror[k] = (ent[0], int(getattr(t, "_version", 0)), ent[2])
            return "host"
        fent = self._fmirror.get(k)
        if fent is None or self._spill is None:
            raise DenseReloadFailed(f"{MARK}: {k} has neither a host mirror nor a range of the spill file")
        self.ops.spill_in(t, self._spill, int(fent[0]))
        self._fmirror[k] = (fent[0], int(getattr(t, "_version", 0)), fent[2])
        return "file"

    def _verify(self, rep: Report) -> None:
        """formhp-pf2b-denseverify-1122 (47): after the reload every released tensor is read back and compared with its mirror, byte for byte. Z1B66
        (a7bc3e9899): the first episode whose end was clean on every card -- RETURN accepted, no Xid -- left a server that answers WRONG on
        today's path too ("17 + 25" -> "17", the control request empty), with finite values and bit-exact expert samples. The dense weights of the stage
        layers are the one thing of the host that leaves the card for an episode and comes back from a copy. ``FLLIPER_FORMHP_PF2B_DENSE_VERIFY`` (default
        ON while PF2b has not yet delivered a right answer; 0 = off). An instrument: it names, it never repairs, it never raises."""
        import time

        # (58) default OFF: an instrument of step 1 that sat on the request's path -- Z1B86 "DENSEFREE VERIFY episode=1 tensors=113 differ=0
        # bytes=2371MiB ms=3711.3" between the episode's end and the answer; differ=0 in every one of the 12 device runs Z1B67..Z1B86 since (47). 1 = verify.
        if os.environ.get("FLLIPER_FORMHP_PF2B_DENSE_VERIFY", "0").strip().lower() not in ("1", "true", "on", "yes"):
            return
        readback, differs = getattr(self.ops, "readback", None), getattr(self.ops, "differ", None)
        if readback is None or differs is None:
            return
        t0 = time.perf_counter()
        n = differ = 0
        nbytes = 0
        first = ""
        try:
            backs = []
            for k, t in list(self._tensors.items()):
                ent = self._mirror.get(k)
                if ent is None:
                    continue
                backs.append((k, readback(t), ent[0], int(ent[2])))
            if backs:
                self.ops.sync(next(iter(self._tensors.values())))
            for k, got, want, nb in backs:
                n += 1
                nbytes += nb
                bad = int(differs(got, want))
                if bad != 0:
                    differ += 1
                    if not first:
                        first = f"{k} ({'another size' if bad < 0 else str(bad) + ' of ' + str(nb) + ' bytes differ'})"
            (logger.error if differ else logger.info)(
                "%s VERIFY episode=%d tensors=%d differ=%d bytes=%.0fMiB ms=%.1f%s (every reloaded dense tensor read back and compared with its mirror, "
                "byte for byte; formhp-pf2b-denseverify-1122; FLLIPER_FORMHP_PF2B_DENSE_VERIFY=0 = off)", MARK, int(rep.episode), n, differ, nbytes / MIB,
                (time.perf_counter() - t0) * 1e3, f" FIRST {first}" if first else "")
        except Exception as exc:  # noqa: BLE001 -- an instrument
            logger.warning("%s VERIFY not taken (%s: %s)", MARK, type(exc).__name__, str(exc)[:160])

    # -- helpers ---------------------------------------------------------------------------------------------------------------
    @staticmethod
    def _nb(t: Any) -> int:
        return int(t.numel()) * int(t.element_size())

    @staticmethod
    def _unfit(t: Any) -> Optional[str]:
        try:
            if not t.is_cuda:
                return "not on the card"
            if not t.is_contiguous():
                return "not contiguous"
            if int(t.numel()) == 0:
                return "empty"
        except Exception as exc:  # noqa: BLE001
            return f"unreadable ({type(exc).__name__})"
        return None


# ---------------------------------------------------------------------------------------------------------------------------
# the process's instance + the planner's report
# ---------------------------------------------------------------------------------------------------------------------------
_DF: Dict[str, Optional[DenseFree]] = {"df": None}


def get() -> Optional[DenseFree]:
    return _DF["df"]


def install(df: Optional[DenseFree] = None) -> Optional[DenseFree]:
    """formhp_construct (host): the instance + the planner's capability report. Returns None (and reports False, named) when the switch is off or the hook has no span
    symbols -- the planner then credits nothing (``why=executor_copies``)."""
    from flliper.srt import formhp_pf2b_stages as PS

    if not enabled():
        PS.set_exec_releases_dense(False, "dense_free_switch_off")
        _DF["df"] = None
        return None
    df = df if df is not None else DenseFree()
    if not getattr(df.ops, "available", False):
        PS.set_exec_releases_dense(False, "no_span_map")
        _DF["df"] = None
        logger.warning("%s not installed: the saver hook has no span map -- the 5090 keeps its dense copies (planner credit 0)", MARK)
        return None
    _DF["df"] = df
    PS.set_exec_releases_dense(True)
    logger.info("%s installed: the dense copies of other stages' layers are released per episode (END2) and reloaded from the host mirror", MARK)
    return df


def sources_for_plan(plan: Any, model: Any) -> Dict[str, Any]:
    """{"<module path>/<tensor>": tensor} of the host's dense weights of every layer a NON-host stage runs -- the very tensors the place swap read
    (formhp_pf2b_swapbuild.dense_need), 3080 and V100 stages alike (the V100 jobs read the same host tensors)."""
    from flliper.srt import formhp_pf2b_program as P
    from flliper.srt import formhp_pf2b_swapbuild as SB

    by_card: Dict[int, List[int]] = {}
    for s in plan.stages:
        r = int(P.RANKS[s.card])
        if r != 0 and int(s.l1) > int(s.l0):
            by_card.setdefault(r, []).extend(range(int(s.l0), int(s.l1)))
    if not by_card:
        return {}
    # formhp-pf2b-layerbound-1121 (27): without the MoE block's routers / shared experts -- ~12 MiB a layer, read by the 5090's fused FFN read; they stay
    return dict(SB.dense_need(model, by_card, moe_dense=False)[1])


def judge(rep: Report) -> None:
    """After a release: if (almost) nothing could be released, withdraw the planner's credit (named) -- crediting room that does not exist books VRAM twice."""
    from flliper.srt import formhp_pf2b_stages as PS

    if rep.planned_mib > 0 and rep.released_mib < MIN_SHARE * rep.planned_mib:
        PS.set_exec_releases_dense(False, f"released_{rep.released_mib:.0f}_of_{rep.planned_mib:.0f}_MiB")
        logger.warning("%s credit withdrawn: only %.0f of %.0f MiB could be released (%s)", MARK, rep.released_mib, rep.planned_mib, rep.why_left or "-")


def reset_for_tests() -> None:
    _DF["df"] = None
