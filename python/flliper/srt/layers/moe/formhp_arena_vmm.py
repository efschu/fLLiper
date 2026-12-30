# SPDX-License-Identifier: Apache-2.0
"""formhp_arena_vmm -- an expert arena's big fields on a FIXED VMM reservation (card profile arena_backend = "release"; the Volta peers use it, v100lend-peer-1110; contract, variant b).

KNOWN DEVIATION (3080): the 3080's expert arena stays FULLY MAPPED (backend "pool", no demand commit, no ack ring written) -- the probe on the 3080 showed that the dma-buf export pins the pages (driver nv-dmabuf.c), so a granule cannot be released while it is exported. Way (a) (one handle + one export per granule; release order: holder, fd, keep-fds, then unmap / release) is built AFTER its device run; until then the 3080 keeps this backend.

STANDALONE like the other V100 modules: the V100 peer runs ``python -I`` under ``nvv`` where flliper cannot be imported. It loads ``mem_cache/kv_vmm_backing.py`` BY PATH
(the host's own instance when this process has one) and uses ``cuda.bindings`` (in the V100 venv).

WHY. A PF2b episode on a V100 needs VRAM the card does not have free. The experts' big fields (w13 / w2 / c13 / c2, or the per-layer banks of the other forms) are laid on
ONE reservation per field at BOOT, physically backed in granule chunks (2 MiB). An episode un-maps the chunks inside the lent tails and maps every one of them onto a
shared 0xFF replacement page (``KvVmmArena(sink=True)``): no address changes (``ptrs[L]`` and the captured decode graphs stay valid), NVML-free rises by exactly the
un-mapped chunks, a stray read hits e4m3 NaN instead of a fault. Taking the rows back maps real memory at the same address.

NOT HERE: the wire (``formhp_peer_rows``: guard / codes / yield), the slot states (``formhp_arena_1cat``), the window of the stage (the lazy branch).

No VMM on this driver (attribute 102 missing / cuMemCreate refused / the reservation does not fit): the arena stays plain ``torch.zeros`` (the old way) and the card says
``geometry.backend = none`` with the reason -- named, never a silent fallback (the ON line carries it).
"""
from __future__ import annotations

import importlib.util
import os
import sys
import threading
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import torch

MARK = "FORMHP-V100-VMM"
HERE = os.path.dirname(os.path.abspath(__file__))
KV_PY = os.path.normpath(os.path.join(HERE, "..", "..", "mem_cache", "kv_vmm_backing.py"))
ATTR_VMM = 102          # CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED
ATTR_RDMA_VMM = 110     # CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_WITH_CUDA_VMM_SUPPORTED (information only: the arena is never pinned)


class VmmUnavailable(RuntimeError):
    """The arena cannot sit on VMM here (named); the caller keeps the plain allocation and says ``geometry.backend = none`` with this text."""


_KV: Dict[str, Any] = {}


_AR: Dict[str, Any] = {}
ACKRING_PY = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "formhp_arena_ackring.py")


def load_ackring():
    """``formhp_arena_ackring`` (pure python + numpy): the host's own module object when this process has one, else the file by path (this module imports nothing of flliper)."""
    if "m" in _AR:
        return _AR["m"]
    m = sys.modules.get("flliper.srt.formhp_arena_ackring")
    if m is None:
        name = "formhp_arena_ackring_by_path"
        m = sys.modules.get(name)
        if m is None:
            spec = importlib.util.spec_from_file_location(name, os.path.normpath(ACKRING_PY))
            m = importlib.util.module_from_spec(spec)
            sys.modules[name] = m
            try:
                spec.loader.exec_module(m)
            except BaseException:
                sys.modules.pop(name, None)
                raise
    _AR["m"] = m
    return m


def load_backing():
    """``kv_vmm_backing``: the host's own module object when this process has one (``sys.modules``), else the file by path. Never an import of the flliper package."""
    if "m" in _KV:
        return _KV["m"]
    m = sys.modules.get("flliper.srt.mem_cache.kv_vmm_backing")   # the host's own instance; never an import (python -I peers)
    if m is None:
        name = "kv_vmm_backing_v100"
        m = sys.modules.get(name)
        if m is None:
            spec = importlib.util.spec_from_file_location(name, KV_PY)
            m = importlib.util.module_from_spec(spec)
            sys.modules[name] = m     # dataclasses resolves the module of a class while the file executes
            try:
                spec.loader.exec_module(m)
            except BaseException:
                sys.modules.pop(name, None)
                raise
    _KV["m"] = m
    return m


def device_attrs(dev_index: int) -> Dict[str, int]:
    """The driver's VMM attributes of device ``dev_index`` (cuda.bindings): {'vmm', 'rdma_vmm'} (-1 = the call failed)."""
    from cuda.bindings import driver as drv

    def one(attr: int) -> int:
        try:
            r = drv.cuDeviceGetAttribute(drv.CUdevice_attribute(attr), int(dev_index))
            return int(r[1]) if r[0] == drv.CUresult.CUDA_SUCCESS else -1
        except Exception:  # noqa: BLE001
            return -1

    drv.cuInit(0)
    return {"vmm": one(ATTR_VMM), "rdma_vmm": one(ATTR_RDMA_VMM)}


def _align(v: int, g: int) -> int:
    return -(-int(v) // int(g)) * int(g)


class _CAI:
    def __init__(self, ptr: int, n: int):
        self.__cuda_array_interface__ = {"shape": (n,), "typestr": "|u1", "data": (int(ptr), False), "version": 3, "strides": None}


def device_tensor(ptr: int, n: int, dev: torch.device) -> torch.Tensor:
    """A uint8 CUDA tensor over memory torch does not own (the VMM reservation)."""
    return torch.as_tensor(_CAI(ptr, n), device=dev)


class ArenaCommitRefused(RuntimeError):
    """A claim could not back its granules (the device is out of memory / a map failed): nothing of the claim stays committed or counted. ``code`` = the CUDA result name."""

    def __init__(self, msg: str, code: str = ""):
        super().__init__(msg)
        self.code = code


class ArenaReleaseRefused(ValueError):
    """formhp-xid31-1112: a release the ledger REFUSES by name -- a granule whose reference count would fall below zero (a double release). Nothing changed when this is
    raised (all-or-nothing). A ValueError subclass, so every older handler of the unnamed ValueError still catches it."""


class ChunkLedger:
    """v3 (S5b): the physical backing of an expert arena follows its OCCUPANTS. One reference count per (field, granule): ``claim`` (an expert lands in a slot / a lent tail is
    given back) counts every granule the slot's bytes touch and backs the ones that had no reference; ``release`` (the slot is emptied / lent) uncounts and, when the count
    reaches zero, covers the granule with the ONE replacement page and gives its memory back. A granule shared by two slots (a slot is smaller than a granule) stays backed
    until the last occupant leaves. Nothing here decides: the Hauptverteiler sends the LAND / the LEND, this executes it. Bytes are exact: ``committed`` = backed granules,
    ``experts`` = the bytes of the claimed slots, ``free_unused`` = committed - experts (the remainder of shared boundary granules only).

    ``arena`` needs ``commit_span(offset, lo, hi) -> bytes`` / ``decommit_span(offset, lo, hi) -> bytes`` / ``cover_sink(offset, lo, hi)`` (KvVmmArena); ``offsets`` {field: arena offset},
    ``sizes`` {field: bytes}. Not thread safe by itself: the caller (the swap / lend thread) serialises."""

    def __init__(self, arena: Any, offsets: Mapping[str, int], sizes: Mapping[str, int], granule: int, *, zero: Optional[Callable[[int, int], None]] = None,
                 settle: Optional[Callable[[], None]] = None):
        self.arena, self.offsets, self.sizes, self.g = arena, dict(offsets), dict(sizes), int(granule)
        self.ref: Dict[Tuple[str, int], int] = {}
        self.claimed: Dict[str, int] = {f: 0 for f in sizes}
        self.zero = zero                       # (device VA, bytes): zero a newly backed granule (a slot is torch.zeros at birth)
        self.settle = settle                   # wait until the granules of this claim are zero: before the claim returns, and before a neighbour in one of them may be claimed (``_lk``)
        self.owed = False                      # the card was told to zero granules and nobody has waited for it yet (:meth:`_zeroed`; only ever inside a call that holds ``_lk``)
        self.n_settle = 0                      # how often it was waited for (instrument)
        self.commits = self.decommits = 0      # granules backed / given back over the life of the ledger (instrument)
        self.runs = 0                          # decommit calls made by release_many (one per run of granules)
        #: formhp-xid31-1112: ONE re-entrant lock for every count change. The ledger was documented "not thread safe: the caller serialises", but NOBODY serialised -- the
        #: swap thread (LAND claims, end_job releases), the serve loop (COMMIT's ``release`` of outgoing experts) and the lend thread (ROWS) all reach it, and a lost
        #: read-modify-write on ``ref`` frees a granule a live neighbour (a slot is smaller than a granule) still stands on: Xid 31 FAULT_PDE read, boot hf6z.
        self._lk = threading.RLock()
        #: formhp-xid31-1112: the last call's detail [(field, granule, va_offset, ref_before, ref_after)] for the ARENA-EVENT line (instrument)
        self.last_detail: List[Tuple[str, int, int, int, int]] = []

    def _granules(self, field: str, lo: int, hi: int) -> range:
        if lo < 0 or hi > self.sizes[field] or hi < lo:
            raise ValueError(f"ledger: [{lo}, {hi}) outside field {field} ({self.sizes[field]} B)")
        return range(lo // self.g, -(-hi // self.g)) if hi > lo else range(0)

    def claim(self, field: str, lo: int, hi: int) -> int:
        _t0 = time.perf_counter()
        with self._lk:
            self.ms_lock = float(getattr(self, "ms_lock", 0.0)) + (time.perf_counter() - _t0) * 1e3
            return self._claim_u(field, lo, hi)

    def claim_many(self, spans: Sequence[Tuple[str, int, int]]) -> int:
        """Many claims as one, all or nothing (a level of the 5090's lent rows: one row of every field of every layer, 240 spans of mostly less than a granule). Every span counts as a claim of its own; the card
        zeroes their new granules one behind the other and is waited for ONCE, behind the last: until this returns nobody may use any of them. -> bytes newly backed."""
        _t0 = time.perf_counter()
        with self._lk:
            self.ms_lock = float(getattr(self, "ms_lock", 0.0)) + (time.perf_counter() - _t0) * 1e3
            done: List[Tuple[str, int, int]] = []
            new = 0
            try:
                for field, lo, hi in spans:
                    new += self._claim_u(field, lo, hi, wait=False)
                    done.append((field, lo, hi))
                self._zeroed()
            except Exception:
                try:
                    if done:
                        self._release_many_u(done)         # (waits for what the card still owes, then unmaps)
                except Exception:  # noqa: BLE001 -- the way back is best effort; the first failure is the one that is told
                    pass
                raise
            return new

    def _zeroed(self, way_back: bool = False) -> bool:
        """Every granule the card was told to zero is zero; it is not asked where it owes none. ``way_back``: a wait that fails does not keep the memory, who unmaps then waits for the whole card. -> it is."""
        if not self.owed:
            return True
        _t0 = time.perf_counter()
        try:
            self.settle()
        except Exception:
            if not way_back:
                raise
            return False
        finally:
            _t0 = (time.perf_counter() - _t0) * 1e3
            self.ms_zero = float(getattr(self, "ms_zero", 0.0)) + _t0
            self.ms_settle = float(getattr(self, "ms_settle", 0.0)) + _t0      # of it: the wait for the card
            self.n_settle += 1
        self.owed = False
        return True

    def _claim_u(self, field: str, lo: int, hi: int, wait: bool = True) -> int:
        """Count ``[lo, hi)`` of ``field`` (field-relative bytes). -> bytes newly backed. A refused backing rolls the whole claim back and raises :class:`ArenaCommitRefused`. ``wait`` False: the caller waits until
        the card has zeroed the new granules (:meth:`claim_many`)."""
        new = [c for c in self._granules(field, lo, hi) if self.ref.get((field, c), 0) == 0]
        done: List[int] = []
        try:
            for c in new:
                _t0 = time.perf_counter()
                self.arena.commit_span(self.offsets[field], c * self.g, (c + 1) * self.g)
                _t1 = time.perf_counter()
                done.append(c)
                if self.zero is not None:
                    self.owed = self.settle is not None
                    self.zero(self.offsets[field] + c * self.g, self.g)
                # formhp-pf2b-homesplit-1128 (321): the ledger's two parts of a newly backed granule (the driver's mapping / the zero fill)
                self.ms_commit = float(getattr(self, "ms_commit", 0.0)) + (_t1 - _t0) * 1e3
                self.ms_zero = float(getattr(self, "ms_zero", 0.0)) + (time.perf_counter() - _t1) * 1e3
            if wait:
                self._zeroed()
        except Exception as exc:  # noqa: BLE001 -- OOM / a failed map: nothing of this claim stays
            self._zeroed(way_back=True)
            for c in done:
                try:
                    self.arena.decommit_span(self.offsets[field], c * self.g, (c + 1) * self.g)
                except Exception:  # noqa: BLE001 -- the rollback is best effort; the refusal below names the first failure
                    pass
            raise ArenaCommitRefused(f"{MARK} claim {field} [{lo}, {hi}): {type(exc).__name__}: {str(exc)[:120]}", getattr(exc, "code", "") or type(exc).__name__) from exc
        det: List[Tuple[str, int, int, int, int]] = []
        for c in self._granules(field, lo, hi):
            r0 = self.ref.get((field, c), 0)
            self.ref[(field, c)] = r0 + 1
            det.append((field, c, self.offsets[field] + c * self.g, r0, r0 + 1))
        self.last_detail = det
        self.claimed[field] += hi - lo
        self.commits += len(new)
        return len(new) * self.g

    def release(self, field: str, lo: int, hi: int) -> int:
        with self._lk:
            return self._release_u(field, lo, hi)

    def _release_u(self, field: str, lo: int, hi: int) -> int:
        """Uncount ``[lo, hi)``. -> bytes given back (granules whose count reached zero)."""
        self._zeroed(way_back=True)
        gone: List[int] = []
        det: List[Tuple[str, int, int, int, int]] = []
        for c in self._granules(field, lo, hi):
            k = self.ref.get((field, c), 0)
            if k <= 0:
                self.last_detail = det + [(field, c, self.offsets[field] + c * self.g, k, k - 1)]
                raise ArenaReleaseRefused(f"ledger: release of {field} granule {c} that nobody claimed (a double release)")
            det.append((field, c, self.offsets[field] + c * self.g, k, k - 1))
            if k == 1:
                gone.append(c)
                del self.ref[(field, c)]
            else:
                self.ref[(field, c)] = k - 1
        self.claimed[field] -= hi - lo
        self.last_detail = det
        freed = 0
        for c in gone:
            freed += self.arena.decommit_span(self.offsets[field], c * self.g, (c + 1) * self.g)
        self.decommits += len(gone)
        return freed

    def release_many(self, spans: Sequence[Tuple[str, int, int]], fence: Any = None) -> int:
        with self._lk:
            return self._release_many_u(spans, fence)

    def _release_many_u(self, spans: Sequence[Tuple[str, int, int]], fence: Any = None) -> int:
        """Uncount many spans at once (a victim RUN: many slots of one layer) and give back the granules whose count reached zero -- ONE ``decommit_span`` per contiguous run of such
        granules (a run of slots is a run of granules), waited for by ``fence`` (an event behind the reads of the released slots) instead of a device-wide synchronize per slot.
        All-or-nothing on the counts (a double release raises before anything changes). -> bytes given back."""
        dec: Dict[Tuple[str, int], int] = {}
        for field, lo, hi in spans:
            for c in self._granules(field, lo, hi):
                dec[(field, c)] = dec.get((field, c), 0) + 1
        for key, k in dec.items():
            if self.ref.get(key, 0) < k:
                self.last_detail = [(f_, c_, self.offsets[f_] + c_ * self.g, self.ref.get((f_, c_), 0), self.ref.get((f_, c_), 0) - kk) for (f_, c_), kk in dec.items()]
                raise ArenaReleaseRefused(f"ledger: release of {key[0]} granule {key[1]} that nobody claimed (a double release)")
        self.last_detail = [(f_, c_, self.offsets[f_] + c_ * self.g, self.ref[(f_, c_)], self.ref[(f_, c_)] - kk) for (f_, c_), kk in dec.items()]
        for field, lo, hi in spans:
            self.claimed[field] -= hi - lo
        gone: Dict[str, List[int]] = {}
        for key, k in dec.items():
            left = self.ref[key] - k
            if left:
                self.ref[key] = left
            else:
                del self.ref[key]
                gone.setdefault(key[0], []).append(key[1])
        freed = 0
        kw = {"after": fence} if self._zeroed(way_back=True) and fence is not None else {}
        for field, cs in gone.items():
            cs.sort()
            i = 0
            while i < len(cs):
                j = i
                while j + 1 < len(cs) and cs[j + 1] == cs[j] + 1:
                    j += 1
                freed += self.arena.decommit_span(self.offsets[field], cs[i] * self.g, (cs[j] + 1) * self.g, **kw)
                self.decommits += j - i + 1
                self.runs += 1
                i = j + 1
        return freed

    def committed_bytes(self) -> int:
        return len(self.ref) * self.g

    def experts_bytes(self) -> int:
        return sum(self.claimed.values())

    def free_unused_bytes(self) -> int:
        return max(0, self.committed_bytes() - self.experts_bytes())

    def line(self, card: Any, reserved: int, lend_tail: int = 0) -> str:
        """The boot / event evidence line. Acceptance: free_unused_mib stays under one granule per field (the boundary granules shared by two slots)."""
        m = 1 << 20
        return (f"FORMHP-ARENA card={card} reserved_mib={reserved / m:.1f} committed_mib={self.committed_bytes() / m:.1f} experts_mib={self.experts_bytes() / m:.1f} "
                f"free_unused_mib={self.free_unused_bytes() / m:.1f} lend_tail_mib={lend_tail / m:.1f} sink_pages=1 granule_kib={self.g >> 10}")


class VmmFields:
    """The fields of one expert arena on one ``KvVmmArena`` reservation: ``sizes`` {field: bytes}, each field starts on a granule. Backed in full at construction."""

    def __init__(self, dev: torch.device, sizes: Mapping[str, int], *, log: Callable[[str], None] = print, kv: Any = None, tensor_of: Any = None,
                 demand: bool = True):
        self.dev = torch.device(dev)
        self.demand = bool(demand)
        self.log = log
        # roomoom's account contract ("arena3-Schnittstelle"): ONE gapless, monotonic ``seq`` per card. The boot line FORMHP-ARENA carries seq=1
        # (committed 0); every LAND / release_many / LEND / RETURN / NACK after it takes the next number and returns an ack dict (``event``).
        self.seq = 1
        self.last_ack: Optional[Dict[str, Any]] = None
        self._seq_lock = threading.Lock()
        self._zero_stream, self._zero_said = None, 0.0                 # :meth:`_zero_va`; the ledger's ``ms_zero`` at the last line
        self.ring: Any = None            # formhp_arena_ackring.AckRingWriter once ``attach_ring`` ran: EVERY event ack goes there, in seq order (one stream per card)
        self.sizes = {str(f): int(n) for f, n in sizes.items()}
        kv = kv or load_backing()
        self.kv = kv
        t0 = time.perf_counter()
        idx = self.dev.index if self.dev.index is not None else 0
        attrs = device_attrs(idx) if tensor_of is None else {"vmm": 1, "rdma_vmm": -1}
        self.attrs = attrs
        if attrs["vmm"] != 1:
            raise VmmUnavailable(f"CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED = {attrs['vmm']} on device {idx} (driver without VMM for this card)")
        # commit_chunk_bytes=1 -> one granule per physical handle (_align(1) = the granularity): the chunk IS the granule (contract: granule == chunk == 2 MiB)
        g = int(kv.query_granularity(idx))
        self.granule = g
        self.offsets: Dict[str, int] = {}
        o = 0
        for f, n in self.sizes.items():
            self.offsets[f] = o
            o += _align(n, g)
        self.reserve = o
        self._tensor_of = tensor_of
        try:
            self.arena = kv.KvVmmArena(idx, reserve_bytes=max(o, g), commit_chunk_bytes=1, retain_handles=False, with_pool=False, sink=True)
            self.ledger: Optional[ChunkLedger] = None
            if self.demand:
                # v3: NOTHING is committed here. Every granule of every field points at the ONE replacement page; a slot gets memory when its first occupant lands
                # (``claim``), gives it back when the last one leaves (``release``) -- the Hauptverteiler decides (LAND / LEND), this only executes
                for f, n in self.sizes.items():
                    self.arena.cover_sink(self.offsets[f], 0, n)
                self.ledger = ChunkLedger(self.arena, self.offsets, self.sizes, g, **({"zero": self._zero_va, "settle": self._zero_through} if tensor_of is None else {}))
            else:
                for f, n in self.sizes.items():     # the v2 path (kept as the named alternative the tests mutate): the whole field backed at the boot
                    self.arena.commit_range(self.offsets[f], n)
        except Exception as exc:  # noqa: BLE001 -- the reservation / the boot commit does not fit: the old way, named
            arena = getattr(self, "arena", None)
            if arena is not None:
                try:
                    arena.close()
                except Exception:  # noqa: BLE001
                    pass
            raise VmmUnavailable(f"{type(exc).__name__}: {exc}") from exc
        self.base = int(self.arena.base)
        self.t_commit_s = time.perf_counter() - t0
        self._keep: List[torch.Tensor] = []
        self.log(f"{MARK} ON device {idx} [{'demand: committed only for occupied slots' if self.demand else 'FULL boot commit (v2)'}]: {len(self.sizes)} field(s) {sum(self.sizes.values()) / 2**20:.0f} MiB on ONE reservation of {self.reserve / 2**20:.0f} MiB at 0x{self.base:x} "
                 f"(granule {g >> 10} KiB, {self.arena.backed_bytes // g} chunks backed in {self.t_commit_s:.2f} s, replacement page 0xFF; attr vmm={attrs['vmm']} rdma_with_vmm={attrs['rdma_vmm']} "
                 f"[information]) -- an episode un-maps the lent tails' chunks, no address ever changes")

    # ---------------------------------------------------------------------------------------------------------------- tensors
    def va(self, field: str, byte_off: int = 0) -> int:
        return self.base + self.offsets[field] + int(byte_off)

    def tensor(self, field: str, byte_off: int, shape: Sequence[int], dtype: torch.dtype, fill: Optional[int] = 0) -> torch.Tensor:
        """A tensor of ``shape`` / ``dtype`` on the field at ``byte_off`` -- zero (or ``fill`` as a BYTE value) at birth like ``torch.zeros``."""
        n = 1
        for d in shape:
            n *= int(d)
        nb = n * int(torch.empty((), dtype=dtype).element_size())
        if byte_off < 0 or byte_off + nb > self.sizes[field]:
            raise VmmUnavailable(f"field {field}: {nb} B at {byte_off} outside its {self.sizes[field]} B")
        if self._tensor_of is not None:          # a test's stand-in for the device (a CPU tensor)
            t = self._tensor_of(field, byte_off, nb, dtype, shape)
        else:
            flat = device_tensor(self.va(field, byte_off), nb, self.dev)
            self._keep.append(flat)
            t = flat.view(dtype).view(tuple(int(d) for d in shape))
        if fill is not None and not self.demand:        # demand mode: the bytes are the replacement page's (0xFF) until an occupant claims them; a write here would land in the shared page
            if int(fill) == 0:
                t.zero_()
            else:
                t.view(torch.uint8).fill_(int(fill))
        return t

    def _zero_va(self, arena_off: int, n: int) -> None:
        """A newly backed granule is zero (a slot is ``torch.zeros`` at birth), and it is when the claim returns (:meth:`_zero_through`).

        ``cuMemsetD8`` queues on the context's null stream and does not wait, and no stream of torch waits for that one. An expert's copy goes over a stream of its own, beside the rounds: on a card at work it could
        be through before the zeroing had its turn, and a part of the expert went with it. Nobody noticed: he was at home, his tables were in order, and he was wrong until he moved on. The stream here is made by
        the driver -- one of torch's pool may be the rounds' own, and a round armed ahead would hold it -- and goes in front of what the card computes beside it."""
        drv, check = self.kv._driver(), self.kv._check
        if self._zero_stream is None:                        # (the ledger's lock is held)
            self._zero_stream = check(drv.cuStreamCreateWithPriority(1, -1), "cuStreamCreateWithPriority(zero)")          # 1 = CU_STREAM_NON_BLOCKING
        check(drv.cuMemsetD8Async(self.base + int(arena_off), 0, int(n), self._zero_stream), "cuMemsetD8Async")

    def _zero_through(self) -> None:
        self.kv._check(self.kv._driver().cuStreamSynchronize(self._zero_stream), "cuStreamSynchronize(zero)")

    def claim(self, field: str, lo: int, hi: int) -> int:
        """An occupant arrives at ``[lo, hi)`` of ``field`` (field-relative). -> bytes newly backed (0 in the v2 path: everything is backed)."""
        return self.ledger.claim(field, lo, hi) if self.ledger is not None else 0

    def claim_many(self, spans: Sequence[Tuple[str, int, int]]) -> int:
        """:meth:`ChunkLedger.claim_many`: all of these spans or none, the card waited for once."""
        return self.ledger.claim_many(spans) if self.ledger is not None else 0

    def release(self, field: str, lo: int, hi: int) -> int:
        return self.ledger.release(field, lo, hi) if self.ledger is not None else 0

    def release_many(self, spans: Sequence[Tuple[str, int, int]], fence: Any = None) -> int:
        return self.ledger.release_many(spans, fence) if self.ledger is not None else 0

    def committed_bytes(self) -> int:
        return self.ledger.committed_bytes() if self.ledger is not None else int(self.arena.backed_bytes)

    def experts_bytes(self) -> int:
        return self.ledger.experts_bytes() if self.ledger is not None else -1

    def event(self, ev: str, layer: Optional[int] = None, slots: int = 0, delta: int = 0, nack: Optional[str] = None,
              detail: Optional[Sequence[Tuple[str, int, int, int, int]]] = None, window: Optional[Sequence[tuple]] = None) -> Dict[str, Any]:
        """One arena event = one ack for the account: ``delta_bytes`` (signed: a claim > 0, a release < 0, LEND / RETURN on a demand arena 0, a NACK 0 -- except a RETURN that
        failed half way, which carries what it did back), ``committed_mib`` / ``experts_mib`` (the arena AFTER the call: the account's cross-check), and the card's ``seq`` (gapless,
        monotonic from 2; the boot line has 1; a NACK takes one too). The measuring line FORMHP-ARENA-EVENT is the same numbers (the account never reads it). -> the ack dict."""
        m = 1 << 20
        with self._seq_lock:
            self.seq += 1
            seq = self.seq
            ack: Dict[str, Any] = {"ev": str(ev), "layer": layer, "slots": int(slots), "delta_bytes": int(delta), "committed_bytes": self.committed_bytes(),
                                   "committed_mib": round(self.committed_bytes() / m, 3), "experts_mib": round(self.experts_bytes() / m, 3) if self.ledger is not None else -1.0,
                                   "seq": seq}
            if nack:
                ack["nack"] = str(nack)
            if detail:                       # formhp-xid31-1112: the first granule's address + count before / after rides the ring (``addr``); the line carries up to 6
                _pack = load_ackring().pack_addr   # by path, like the ring itself: this module runs in the lean V100 process (no ``flliper`` import at module level)
                f0, g0, va0, r0, r1 = detail[0]
                ack["addr"] = _pack(va0, r0, r1)
            self.last_ack = ack
            if self.ring is not None:        # the SAME lock as the seq: ring order == seq order, whatever else runs between two host reads
                ack["experts_bytes"] = self.experts_bytes()
                self.ring.push(ack)
        try:
            self.log(f"FORMHP-ARENA-EVENT card={self.dev.index if self.dev.index is not None else 0} ev={ev} layer={'-' if layer is None else int(layer)} slots={int(slots)} "
                     f"delta_mib={int(delta) / m:+.2f} committed_mib={ack['committed_mib']:.2f} experts_mib={ack['experts_mib']:.2f} seq={seq}" + (f" nack={nack}" if nack else "")
                     + self._zero_str()
                     + (self._detail_str(detail) if detail else "") + (self._window_str(window) if window else ""))
        except Exception:  # noqa: BLE001 -- a log failure never costs an ack
            pass
        return ack

    def _zero_str(self) -> str:
        """`` zero_ms=<x>``: what the zeroing of new granules has cost the claiming thread since the last line that says so."""
        ms = float(getattr(self.ledger, "ms_zero", 0.0) or 0.0)
        d, self._zero_said = ms - self._zero_said, ms
        return f" zero_ms={d:.2f}" if d > 0 else ""

    @staticmethod
    def _window_str(window: Sequence[tuple]) -> str:
        """`` window=<kind>@<va MiB>+<MiB>#<thread tail> ...``: the mapping changes (un-sink / map / un-map / sink map) this ONE call made, in order, each with its VA -- a reader of that VA
        faults between an un-sink and its map (formhp-xid31-1112; the first 8, then ``+N``)."""
        parts = [f"{kind}@{va / 2**20:.0f}M+{size / 2**20:.0f}M#{tid % 10000}" for (_s, _t, kind, va, size, tid) in list(window)[:8]]
        more = len(window) - 8
        return " window=" + ",".join(parts) + (f",+{more}" if more > 0 else "")

    @staticmethod
    def _detail_str(detail: Sequence[Tuple[str, int, int, int, int]]) -> str:
        """`` detail=<field>:g<granule>@<va MiB> r<before>-><after> ...`` (the first 6 granules, then ``+N``): the evidence a fault needs (formhp-xid31-1112)."""
        parts = [f"{f}:g{g}@{va / 2**20:.0f}M r{b}->{a}" for (f, g, va, b, a) in list(detail)[:6]]
        more = len(detail) - 6
        return " detail=" + ",".join(parts) + (f",+{more}" if more > 0 else "")

    def attach_ring(self, shm_dir: str, rank: int, *, epoch: Optional[int] = None, capacity: Optional[int] = None) -> Any:
        """Open this card's ack stream (``<shm_dir>/formhp-arena-r<rank>.ring``, formhp_arena_ackring): a new EPOCH (random nonce), seq restarts at 1, the first entry is
        ``ev=boot`` with the committed bytes of NOW. Never raises: a card whose ring cannot be opened says so and goes on (the account then has no stream for it). -> the writer | None."""
        try:
            import secrets

            R = load_ackring()
            with self._seq_lock:
                self.seq = 1
                boot = {"ev": "boot", "layer": None, "slots": 0, "delta_bytes": 0, "committed_bytes": self.committed_bytes(), "experts_bytes": self.experts_bytes()}
                self.ring = R.AckRingWriter(R.ring_path(shm_dir, rank), epoch if epoch is not None else secrets.randbits(64) | 1, capacity=capacity or R.DEFAULT_CAPACITY,
                                            log=self.log, boot_ack=boot)
            self.log(f"FORMHP-ARENA-RING ON rank={int(rank)} epoch={self.ring.epoch} path={self.ring.path} cap={self.ring.cap} (ev=boot seq=1 committed_mib={boot['committed_bytes'] / 2**20:.1f})")
            return self.ring
        except Exception as exc:  # noqa: BLE001
            self.ring = None
            self.log(f"FORMHP-ARENA-RING OFF rank={int(rank)}: {type(exc).__name__}: {str(exc)[:160]} -- this card's acks stay the ROWS records' only")
            return None

    def arena_line(self, card: Any, lend_tail: int = 0) -> str:
        if self.ledger is not None:
            return self.ledger.line(card, self.reserve, lend_tail) + f" seq={self.seq}"
        m = 1 << 20
        return (f"FORMHP-ARENA card={card} reserved_mib={self.reserve / m:.1f} committed_mib={self.arena.backed_bytes / m:.1f} experts_mib=-1 free_unused_mib=-1 "
                f"lend_tail_mib={lend_tail / m:.1f} sink_pages=1 granule_kib={self.granule >> 10} seq={self.seq} (v2: full boot commit, occupancy not counted)")

    def close(self) -> None:
        self.arena.close()


def open_fields(dev: torch.device, sizes: Mapping[str, int], log: Callable[[str], None] = print, **kw) -> Tuple[Optional[VmmFields], str]:
    """-> (fields | None, why). ``None`` = the plain allocation, ``why`` names the reason (an ON / OFF line is the caller's)."""
    try:
        return VmmFields(dev, sizes, log=log, **kw), "registered"
    except VmmUnavailable as exc:
        log(f"{MARK} OFF device {dev}: {exc} -- the arena stays plain torch memory; geometry.backend=none (this card lends no room)")
        return None, str(exc)
    except Exception as exc:  # noqa: BLE001 -- cuda.bindings missing in this venv etc.: the same named fallback, never a dead peer
        log(f"{MARK} OFF device {dev}: {type(exc).__name__}: {exc} -- the arena stays plain torch memory; geometry.backend=none (this card lends no room)")
        return None, f"{type(exc).__name__}: {exc}"


def alloc_arena_fields(dev: torch.device, n_rows: int, specs: Mapping[str, Tuple[Sequence[int], torch.dtype]], log: Callable[[str], None] = print,
                       **kw) -> Tuple[Optional[VmmFields], Optional[Dict[str, torch.Tensor]], str]:
    """The one-arena forms (NVFP4 fast / grouped): ``specs`` {field: (shape of ONE row, dtype)}, every field ``[n_rows, *shape]`` on its own region, zero at birth.
    -> (fields, {field: tensor}, why); fields None = the plain ``torch.zeros`` (the caller allocates; ``why`` = the reason)."""
    sizes = {}
    for f, (shape, dtype) in specs.items():
        k = 1
        for d in shape:
            k *= int(d)
        sizes[f] = int(n_rows) * k * int(torch.empty((), dtype=dtype).element_size())
    vf, why = open_fields(dev, sizes, log, **kw)
    if vf is None:
        return None, None, why
    return vf, {f: vf.tensor(f, 0, (int(n_rows),) + tuple(int(d) for d in shape), dtype) for f, (shape, dtype) in specs.items()}, "registered"


def specs_by_layer(specs: Mapping[Any, Any], layers: Sequence[int]) -> Dict[int, Dict[str, Tuple[Any, ...]]]:
    """``{field: (shape of one slot, dtype, ..)}`` for every layer alike, or ``{layer: {field: (..)}}`` where a layer's rows have a size of their own (GGUF: the types of the layer) -> the latter, the same fields everywhere."""
    if not specs or isinstance(next(iter(specs)), str):
        return {int(l): dict(specs) for l in layers}
    out = {int(l): dict(specs[l]) for l in layers}
    if len({tuple(d) for d in out.values()}) != 1:
        raise ValueError(f"the layers have different fields: {sorted({tuple(d) for d in out.values()})}")
    return out


def slot_bytes(shape: Sequence[int], dtype: torch.dtype) -> int:
    k = 1
    for d in shape:
        k *= int(d)
    return k * int(torch.empty((), dtype=dtype).element_size())


def alloc_layer_fields(dev: torch.device, specs: Mapping[Any, Any], n: Mapping[int, int], layers: Sequence[int],
                       log: Callable[[str], None] = print, **kw) -> Tuple[Optional[VmmFields], Optional[Dict[str, Dict[int, torch.Tensor]]], str]:
    """The per-layer forms (TurboMind fp8 / mxfp4, int4): ``specs`` {field: (shape of ONE slot, dtype, fill byte)}, ``n[L]`` slots per layer. Every field is ONE region, the layers
    back to back (layer L starts at ``sum(n[l < L]) x slot bytes`` -- the same formula as the NVFP4 arena, so the host's yield function covers every form).
    -> (fields, {field: {L: tensor}}, why); fields None = the plain ``torch.zeros`` (the caller allocates; ``why`` = the reason). ``specs`` may name them layer by layer (:func:`specs_by_layer`)."""
    of = specs_by_layer(specs, layers)
    per = {L: {f: slot_bytes(shape, dtype) for f, (shape, dtype, _fill) in of[L].items()} for L in layers}
    names = list(of[layers[0]]) if layers else []
    for L in layers:
        for f, b in per[L].items():
            if b % 16:
                return None, None, f"field {f}: slot of {b} B is not 16-byte aligned (the layers would not start aligned)"
    sizes = {f: sum(per[L][f] * int(n[L]) for L in layers) for f in names}
    vf, why = open_fields(dev, sizes, log, **kw)
    if vf is None:
        return None, None, why
    out: Dict[str, Dict[int, torch.Tensor]] = {f: {} for f in names}
    off = {f: 0 for f in names}
    for L in layers:
        for f, (shape, dtype, fill) in of[L].items():
            out[f][L] = vf.tensor(f, off[f], (int(n[L]),) + tuple(int(d) for d in shape), dtype, fill=fill)
            off[f] += per[L][f] * int(n[L])
    return vf, out, "registered"


def geometry_dict(vf: Optional[VmmFields], why: str, *, nsh: int, per_sub: Mapping[str, int], vmm_fields: Sequence[str],
                  layers: Sequence[Tuple[int, int, int]], expert_bytes: int) -> Dict[str, Any]:
    """The Join answer ``vram.geometry`` (contract 5.1). ``layers`` = [(ordinal, off_sub, cap)] with ``off_sub`` in sub-rows of ``per_sub`` bytes from the FIELD start."""
    if vf is None:
        return {"v": 2, "backend": "none", "why": str(why)[:200]}
    return {"v": 2, "backend": "release", "why": "registered", "demand": 1 if getattr(vf, "demand", False) else 0,
            "granule": int(vf.granule), "chunk": int(vf.granule), "nsh": int(nsh),
            "fields": {f: {"per_sub": int(p), "vmm": 1 if f in vmm_fields else 0} for f, p in per_sub.items()},
            "layers": [[int(o), int(a), int(c)] for o, a, c in layers], "expert_bytes": int(expert_bytes)}


def rows_of(tensors: Mapping[str, Any], cap: int) -> Dict[str, Tuple[int, int, int]]:
    """``field_rows`` of a per-layer form: {field: (ptr of the layer's first slot, bytes of one slot, cap)} from the layer's tensors."""
    out = {}
    for f, t in tensors.items():
        out[f] = (int(t.data_ptr()), int(t.numel()) * int(t.element_size()) // int(t.shape[0]), int(cap))
    return out


def layer_form_rows(tensors: Mapping[str, Mapping[int, Any]], L: int, cap: int) -> Dict[str, Tuple[int, int, int]]:
    """``field_rows`` of a per-layer form: {field: (ptr of layer L's first slot, bytes of one slot, cap)} from {field: {layer: tensor}}."""
    return rows_of({f: t[L] for f, t in tensors.items()}, cap)


def layer_form_geometry(vf: Optional[VmmFields], why: str, tensors: Mapping[str, Mapping[int, Any]], layers: Sequence[int], caps: Mapping[int, int]) -> Dict[str, Any]:
    """``vram.geometry`` of a per-layer form (one slot = one expert, nsh 1): the layers lie back to back in every field, ``off_sub`` = the slots before it."""
    if vf is None or not layers:
        return geometry_dict(None, why or "no layers", nsh=1, per_sub={}, vmm_fields=(), layers=[], expert_bytes=0)
    first = rows_of({f: t[layers[0]] for f, t in tensors.items()}, 0)
    per = {f: v[1] for f, v in first.items()}
    off, o = [], 0
    for L in layers:
        off.append((L, o, int(caps[L])))
        o += int(next(iter(tensors.values()))[L].shape[0])
    return geometry_dict(vf, why, nsh=1, per_sub=per, vmm_fields=tuple(per), layers=off, expert_bytes=sum(per.values()))


def slot_spans(vm: "VmmFields", rows: Optional[Mapping[str, Tuple[int, int, int]]], slot: int) -> List[Tuple[str, int, int]]:
    """[(field, lo, hi)] (field-relative bytes) of local slot ``slot`` of a layer whose ``rows`` = {field: (VA of the layer's first row, bytes of ONE expert, cap)} (what ``field_rows``
    gives the lend): the same rows the lend un-maps, so claim / release / lend can never disagree about a slot's bytes."""
    out: List[Tuple[str, int, int]] = []
    for f, (ptr, bpe, cap) in (rows or {}).items():
        if not 0 <= int(slot) < int(cap):
            raise ValueError(f"slot {slot} outside the layer's {cap} slots")
        lo = int(ptr) - vm.va(f) + int(slot) * int(bpe)
        out.append((f, lo, lo + int(bpe)))
    return out


def _trace_mark(vm: "VmmFields") -> int:
    fn = getattr(getattr(getattr(vm, "ledger", None), "arena", None), "trace_mark", None)
    try:
        return int(fn()) if fn is not None else 0
    except Exception:  # noqa: BLE001 -- an instrument never costs a claim
        return 0


def _trace_since(vm: "VmmFields", mark: int) -> Optional[Sequence[tuple]]:
    fn = getattr(getattr(getattr(vm, "ledger", None), "arena", None), "trace_since", None)
    try:
        return fn(mark) if fn is not None else None
    except Exception:  # noqa: BLE001
        return None


def claim_slot(vm: "VmmFields", rows: Optional[Mapping[str, Tuple[int, int, int]]], slot: int, layer: Optional[int] = None) -> int:
    """Back the granules of a slot (all its VMM fields) -- all or nothing: a refused field rolls the slot's earlier fields back. -> bytes newly backed. The call is one account event:
    ``land`` (delta = the bytes newly backed) or, when the backing is refused, ``land_nack`` (delta 0) and the refusal is raised."""
    done: List[Tuple[str, int, int]] = []
    total = 0
    det: List[Tuple[str, int, int, int, int]] = []     # formhp-xid31-1112: the granules of EVERY field of this slot (the ledger's last_detail alone is the last field's)
    mark = _trace_mark(vm)
    try:
        for f, lo, hi in slot_spans(vm, rows, slot):
            total += vm.claim(f, lo, hi)
            det.extend(getattr(vm.ledger, "last_detail", None) or [])
            done.append((f, lo, hi))
    except Exception as exc:
        for f, lo, hi in done:
            vm.release(f, lo, hi)
        if isinstance(exc, ArenaCommitRefused) and vm.ledger is not None:
            vm.event("land_nack", layer, 1, 0, nack=str(exc)[:120])
        raise
    if vm.ledger is not None:
        vm.event("land", layer, 1, total, detail=det or None, window=_trace_since(vm, mark))
    return total


def release_slot(vm: "VmmFields", rows: Optional[Mapping[str, Tuple[int, int, int]]], slot: int, layer: Optional[int] = None) -> int:
    return release_slots(vm, rows, [slot], None, layer)


def release_slots(vm: "VmmFields", rows: Optional[Mapping[str, Tuple[int, int, int]]], slots: Sequence[int], fence: Any = None, layer: Optional[int] = None) -> int:
    """Give the granules of many slots of one layer back in one go (grouped into runs, one decommit per run, waited for by ``fence``). One account event ``release_many``
    (delta = minus the bytes given back); a refused release (a double release) is ``release_nack`` (delta 0) and raises."""
    spans = [sp for s in slots for sp in slot_spans(vm, rows, int(s))]
    mark = _trace_mark(vm)
    try:
        freed = vm.release_many(spans, fence)
    except Exception as exc:
        if vm.ledger is not None:
            vm.event("release_nack", layer, len(list(slots)), 0, nack=f"{type(exc).__name__}: {str(exc)[:100]}", detail=getattr(vm.ledger, "last_detail", None))
        raise
    if vm.ledger is not None:
        vm.event("release_many", layer, len(list(slots)), -int(freed), detail=getattr(vm.ledger, "last_detail", None), window=_trace_since(vm, mark))
    return freed
