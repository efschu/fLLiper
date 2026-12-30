#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""vmm_export_g0_1110 -- the 3080 EXPORT probe ("(c)", 10.11.): can single granules of a VMM range be un-mapped and mapped again while the range's dma-buf stays EXPORTED and HELD
(bound into BAR1 for the 5090) -- the precondition for a demand-committed arena on a card whose arena is exported (formhp_swap_direct born arena, formhp_peer_rows). Sibling of
``v100_vmm_g0_1110.py`` (loaded by path: pre-flight BEFORE the context, warm-up, reference taken right before the step, SIGALRM deadline per step, Xid abort, SUMMARY lines, exit codes
0/1/2/3/124 are G0's own). Own lines: ``VMM-XG0 step=.. card=.. ok|FAIL ..``, ``VMM-XG0 SUMMARY ..``, ``VMM-XG0 RESULT ..``. Nothing is written to a foreign process; the probe holds only
what it created, closes it on every exit path.

WHAT IT DOES (arena = the production ``KvVmmArena``, one 2 MiB handle per granule, ``sink=True``, handles made EXPORT-capable (POSIX fd); 32 granules, 0..15 "kept", 16..31 "lent"):
  x_attrs            VMM attr 102, DMA_BUF attr 124 (information: GeForce reports 0 -> the ioctl export path), holder module present, importer card present
  export_range       try ``cuMemGetHandleForAddressRange`` over the 16 kept granules (the ONE export over a VMM range); rc named. Not a FAIL: the answer decides how (c) is built
  export_hold        per granule handle: dma-buf export (the production path ``barlink_bar1._Cuda.dmabuf_fd``) + ``Holder.hold`` AS the importer BDF (the 5090) -> BAR1 offsets; every
                     granule contiguous (>= 2 MiB, 4 KiB aligned)
  bar1_binding       a pattern written through the OWNER's BAR1 (resource1_wc) at the held offsets is read back by the device through the arena VA (binding live before any un-map)
  unmap_held         the 16 lent granules are un-mapped (replacement page, handles released) WHILE their exports and holds stay open: no error, no Xid; NVML-free must rise by the yield
                     (+-4 MiB) -- if it does not, the export PINS the pages (nothing is given back: (c) is dead); the kept granules still take BAR1 writes; the STALE offsets of the lent
                     granules are written with a pattern (isolated: it must neither show in the replacement page nor in the memory mapped there afterwards). The step fails SOFT: it runs to its
                     end, the card continues, SUMMARY names failed=unmap_held; a cuMemRelease failure is named on its own (release_failed=<n>)
  unmap_staged       runs only after a PINNED unmap_held: releases the lent granules' references stage by stage (holder hold, dma-buf fd, keep fds) and measures the NVML-yield of each stage; names the
                     stage the yield starts at (yield_starts_at); one line ``VMM-XG0 stage=<name> bdf=.. yield_mib=.. cumulative_mib=.. of=.. t_ms=..`` per stage. Skipped when unmap_held gave the yield or failed for another reason.
  rehold_after_remap re-map the lent granules (new handles, same VA): fresh export + hold gives a working binding; the old holds are released first (their count is constant)
  unexport_control   control on the same card in the same run: of the lent granules, 8 are exported + held, 8 are NEVER exported, all 16 are un-mapped together. Expected yield with a pinning export:
                     16 MiB while the exports stay open, 32 MiB after dropping them; the verdict named on the step line is exports_pin / exports_do_not_pin / unclear
  export_cycles      steady operation of option (a): 20 cycles x 4 granules, each cycle hold -> staged drop (hold, dma-buf fd, keep fds) -> un-map -> re-map. Measures the drop time p50/p99, the
                     NVML yield per cycle, the NVML drift over the cycles and keeps the open-fd count constant; counts how BAR1 offsets are reused after a release and names the hazard of a peer
                     that kept a stale offset.
  graph_live_held    G0's graph step with the kept exports/holds OPEN: a captured graph reads the kept granules on a second stream while lent granules are un-mapped / re-mapped in a loop;
                     replay p99 during <= base + 2 ms, a TIMELINE of the longest replay overlapping an un-map (does the held export stall the graph?)
  drift_cycles_held  G0's drift step (20 cycles) with the kept holds open + the open-fd count constant
  teardown           holds released, fds closed, arena closed: NVML-free is back at the baseline (+-8 MiB) -- no exported page leaked

COMMAND LINES (in a boot gap, server DOWN, a FREE 3080, nothing else on the card; the 5090 must be present but idle for this probe):
  rig python that can import the tree (barlink_bar1 needs flliper): /srv/flliper/htsglang-gpu/.venv/bin/python  (cu13, driver 595)
  /srv/flliper/htsglang-gpu/.venv/bin/python -I <wt>/test/registered/unit/formhp/vmm_export_g0_1110.py --kv-path <wt>/python/flliper/srt/mem_cache/kv_vmm_backing.py \\
      --tree-python <wt>/python --cards 3080=<3080 BDF> --importer-bdf <5090 BDF> --profile 3080 --no-final
  (BDFs: ``nvidia-smi --query-gpu=pci.bus_id,name --format=csv``; the 3080 with no compute process and <= 200 MiB used; --importer-bdf = the 5090.)
  dry run (no GPU):  python -I vmm_export_g0_1110.py --kv-path <kv_vmm_backing.py> --tree-python <wt>/python --dry-run --profile 3080 --cards 3080=0000:00:00.0 --importer-bdf 0000:00:01.0
EXPECTED LINES (PASS):  ``VMM-XG0 step=preflight card=3080 ok PREFLIGHT used=.. MiB ..``, ``step=x_attrs .. ok vmm=1 dma_buf_attr=0 holder=.. importer=..``, ``step=export_range .. ok range_api=rc=1 (..)``
  (or ``range_api=ok sg_entries=..``), ``step=export_hold .. ok holds=32 contiguous_mib=2.0 bar1_aligned=ok t_hold_ms_p50=..``, ``step=bar1_binding .. ok``, ``step=unmap_held .. ok
  yield_mib=32.0 computed_mib=32 kept_bar1_write=ok stale_write_isolated=ok``, ``step=unmap_staged .. ok skipped (unmap_held gave the yield: nothing pinned)``, ``step=rehold_after_remap .. ok``,
  ``step=unexport_control .. ok unexported_8_returned_mib=16.0 yield_with_8_exports_open_mib=32.0 yield_after_dropping_them_mib=32.0 of 32 verdict=exports_do_not_pin``,
  ``step=export_cycles .. ok cycles=20x4 drop_ms_p50=.. p99=.. hold_ms_p50=.. p99=.. cycle_yield_mean_mib=8.0 drift_mib_max=.. fds_constant=ok (..) bar1_offset_reuse_same=.. other=..``,
  ``step=graph_live_held .. ok replays=..``, ``step=drift_cycles_held .. ok
  fds_constant=ok``, ``step=teardown .. ok``, ``VMM-XG0 SUMMARY card=3080 result=PASS ..``.  FAIL names the step and the number. A FAIL at ``unmap_held`` with ``export pins the pages`` = the
  dma-buf export keeps the physical pages alive: option (c) does not exist on this driver, option (a) (a handle + export per granule that is un-exported together with the un-map) is the way.
  ``unmap_held`` fails SOFT -- the card runs to the end, SUMMARY names ``failed=unmap_held`` -- and a failing cuMemRelease is named on its own as ``release_failed=<n>`` (leaked handles, kv_vmm_backing.py:757).
  The pin faults differ in WHICH open reference holds the page after the handle's release: ``export-pins`` the dma-buf fd, ``pin-hold`` the holder's hold, ``pin-keep`` the export's keep fds -- each
  releases the page only when its OWN reference closes; ``pin-other`` a reference this probe never holds or closes, so the page stays pinned. The other ``--xfault`` names this probe owns
  (``X_FAULTS``): ``stale-alias``, ``range-api``, ``hold-fails``, ``binding-dead``, ``fd-leak``, ``release-fails``, ``bar1-reuse``, ``export-leak``. After a pinned ``unmap_held`` the expected line
  form of ``unmap_staged`` is one line per stage -- ``VMM-XG0 stage=hold_release bdf=.. yield_mib=.. cumulative_mib=.. of=32 t_ms=..``, then ``stage=dmabuf_fd_close``, then
  ``stage=keep_fds_close`` -- and the ok line names ``yield_starts_at=<stage>`` (the first stage whose cumulative yield passes 1 MiB; ``none`` when no stage lifts it). The pinned-export run
  expected on the 3080 under driver 595 in full: ``step=unmap_held .. FAIL .. export PINS the pages ..``, the three ``VMM-XG0 stage=..`` lines, ``step=unmap_staged .. ok
  yield_starts_at=<stage> ..``, ``step=unexport_control .. ok .. verdict=exports_pin``, SUMMARY ``result=FAIL failed=unmap_held`` carrying the ``staged_*`` and ``control_*`` numbers.

NOT TESTED: (1) the writer is the OWNER card, not the 5090 -- ``writer=owner_resource1_wc``: the probe writes through the owner's BAR1 mapping, starts no kernel on the importer, and a write FROM
the 5090 through a re-bound binding is not covered; (2) ``bar1_offset_reuse_other > 0`` stays a counter with the protocol hazard hint on the cycle line -- nothing here provokes it; (3) the real
driver's pin behaviour is measurable only on the device -- the dry run knows just the fake model behind ``export-pins`` / ``pin-hold`` / ``pin-keep`` / ``pin-other``.
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import sys
import time
import types
from typing import Any, Dict, List, Optional, Tuple

HERE = os.path.dirname(os.path.abspath(__file__))
MIB = 1 << 20
TAG = "VMM-XG0"
STALE_PATTERN = 0xAB
NEW_PATTERN = 0x11
BIND_PATTERN = 0x5A
YIELD_TOL_MIB = 4.0
BACK_TOL_MIB = 8.0
G0_FAULTS = ("no-vmm", "nvml-short", "no-sink", "leak", "xid", "graph-stall", "graph-wrong", "slow-commit", "few-sink", "drift", "pin-runs2", "hang")
X_FAULTS = ("export-pins", "stale-alias", "range-api", "hold-fails", "binding-dead", "fd-leak", "pin-hold", "pin-keep", "release-fails", "pin-other", "bar1-reuse", "export-leak")
PIN_KINDS = {"export-pins": {"fd"}, "pin-hold": {"hold"}, "pin-keep": {"keep"}, "pin-other": {"other"}}       # which open reference kind keeps a released granule's page alive (fake model)


def _load_g0(path: Optional[str] = None):
    p = path or os.path.join(HERE, "v100_vmm_g0_1110.py")
    spec = importlib.util.spec_from_file_location("v100_vmm_g0_1110", p)
    m = importlib.util.module_from_spec(spec)
    sys.modules["v100_vmm_g0_1110"] = m
    spec.loader.exec_module(m)
    return m


G0 = _load_g0()
need, pct, metric = G0.need, G0.pct, G0.metric
G0_STEP_FNS = {n: f for n, _s, f in G0.STEPS}        # G0's own steps, called by the held variants (the list itself is replaced in main)
SMALL, LENT_FROM = G0.SMALL, G0.LENT_FROM

STEPS: List[Tuple[str, int, Any]] = []
OPTS: Dict[str, Any] = {"importer": "", "tree_python": "", "xfault": None, "stale_write": True}


def xstep(name: str, seconds: int = 30):
    def deco(fn):
        STEPS.append((name, seconds, fn))
        return fn
    return deco


def _granule_handles(arena) -> Dict[int, Any]:
    """{granule index: handle} of the arena's committed extents (one handle per granule: ``commit_chunk_bytes=1``)."""
    g = arena.granularity
    return {rel // g: h for rel, size, h in arena._extents_by_offset.get(0, []) if size == g}


def _leaked(arena) -> int:
    """Count of handles whose cuMemRelease failed AFTER the cover (kv_vmm_backing.py:688/760 keeps this in ``_leaked_handles``)."""
    return int(getattr(arena, "_leaked_handles", 0))


# =====================================================================================================================================
# the real export machinery (production code of the tree: barlink_bar1._Cuda.dmabuf_fd / Holder / bar1_window)
# =====================================================================================================================================
class RealExporter:
    def __init__(self, env, owner_bdf: str, importer_bdf: str, tree_python: str):
        if tree_python and tree_python not in sys.path:
            sys.path.append(tree_python)
        from flliper.srt.distributed.device_communicators import barlink_bar1 as bb

        self.bb, self.env, self.owner, self.importer = bb, env, owner_bdf, importer_bdf
        self.cuda = bb._Cuda()
        self.holder = bb.Holder()
        self.win = bb.bar1_window(owner_bdf)
        self.keep_by_gi: Dict[int, List[int]] = {}     # gi -> the keep fds of THIS granule's export (per granule, so an (a) release can close one granule's fds step by step)

    def info(self) -> Dict[str, Any]:
        d = self.env.drv
        r = d.cuDeviceGetAttribute(d.CUdevice_attribute(124), self.env.idx)       # CU_DEVICE_ATTRIBUTE_DMA_BUF_SUPPORTED
        return {"dma_buf_attr": int(r[1]) if r[0] == d.CUresult.CUDA_SUCCESS else -1, "holder": self.bb.HOLDER_PATH, "importer": self.importer,
                "holder_present": os.path.exists(self.bb.HOLDER_PATH)}

    def make_exportable(self, arena) -> None:
        d = self.env.drv
        arena._prop.requestedHandleTypes = d.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR

    def export_range(self, arena, lo: int, hi: int) -> Tuple[int, int]:
        import ctypes

        fn = getattr(self.cuda.drv, "cuMemGetHandleForAddressRange", None)
        if fn is None:
            return -1, -1
        fd = ctypes.c_int(-1)
        rc = fn(ctypes.byref(fd), ctypes.c_ulonglong(arena.base + lo), ctypes.c_size_t(hi - lo), ctypes.c_int(self.bb.CU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD),
                ctypes.c_ulonglong(self.bb.CU_MEM_RANGE_FLAG_DMA_BUF_MAPPING_TYPE_PCIE))
        return int(rc), int(fd.value)

    def export_handle(self, arena, gi: int, handle: Any) -> int:
        g = arena.granularity
        fd, keep, _how = self.cuda.dmabuf_fd(int(arena.base + gi * g), int(handle), g, self.env.idx)
        self.keep_by_gi.setdefault(int(gi), []).extend(keep)      # extend, never overwrite: an already open fd of this granule must not be lost
        return int(fd)

    def close_keep(self, gi: int) -> None:
        for f in self.keep_by_gi.pop(int(gi), []):                # this ONE granule's keep fds (missing entry: nothing to do)
            self.close_fd(f)

    def hold(self, fd: int) -> Tuple[int, int, int]:
        h, sg, _total = self.holder.hold(int(fd), self.importer)
        start, length, _n = self.bb.bar1_contiguous_prefix(sg, self.win)
        return int(h), int(start) - int(self.win.base), int(length)

    def release(self, h: int) -> None:
        self.holder.release(int(h))

    def close_fd(self, fd: int) -> None:
        try:
            os.close(int(fd))
        except OSError:
            pass

    def _mm(self, off: int, n: int):
        import mmap

        page = mmap.PAGESIZE
        o = (off // page) * page
        fd = os.open(f"/sys/bus/pci/devices/{self.owner}/resource1_wc", os.O_RDWR | os.O_SYNC)
        try:
            return mmap.mmap(fd, n + (off - o), mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE, offset=o), off - o
        finally:
            os.close(fd)

    def bar1_write(self, off: int, n: int, val: int) -> None:
        mm, lead = self._mm(off, n)
        try:
            mm[lead:lead + n] = bytes([val]) * n
            _ = mm[lead]                         # a read forces the posted writes out
        finally:
            mm.close()

    def fd_count(self) -> int:
        return len(os.listdir("/proc/self/fd"))

    def close(self) -> None:
        try:
            self.holder.close()
        except Exception:  # noqa: BLE001
            pass
        for gi in list(self.keep_by_gi):                          # whatever a per-granule release left behind: close it too
            self.close_keep(gi)


class RealX(G0.Real):
    def __init__(self, bdf: str, kv_path: str, profile: str = "3080"):
        super().__init__(bdf, kv_path, profile)
        self.xp = RealExporter(self, self.bdf, OPTS["importer"], OPTS["tree_python"])

    def new_arena(self, reserve):
        a = super().new_arena(reserve)
        self.xp.make_exportable(a)
        return a


# =====================================================================================================================================
# the fake machine (dry run): G0's fake driver + a model of the exporter with its faults
# =====================================================================================================================================
class FakeExporter:
    """Dry-run exporter model. ``fault`` (xfault): ``export-pins`` the dma-buf fd keeps the page, ``pin-hold`` the holder's hold does, ``pin-keep`` the export's keep fds do, ``pin-other`` an
    outside reference the probe never closes keeps it; the released page falls free exactly when its OWN reference closes (plus the old: stale-alias | range-api | hold-fails | binding-dead | fd-leak)."""

    def __init__(self, env, fault: Optional[str]):
        self.env, self.fault = env, fault
        self.nfd = 10
        self.fds: Dict[int, Any] = {}              # fd -> handle id
        self.holds: Dict[int, Tuple[Any, int, int]] = {}   # hold id -> (handle, bar1 offset, gi)
        self.keep_by_gi: Dict[int, Any] = {}       # gi -> handle (the export's keep fds of this granule; the real exporter holds 2 fds, modeled as one "keep" reference)
        self.ever_exported = set()                 # every handle this exporter ever made a dma-buf for: the "other" reference of pin-other was taken at export time and the probe never closes it
        self.pin = PIN_KINDS.get(fault, set())     # which reference kinds of this fault keep a released page alive
        self.nh = 0
        self.free_slots: List[int] = []           # BAR1 slots of released holds, handed out again LIFO (the fault bar1-reuse); every other fault keeps one fresh slot per hold
        self.slot_of: Dict[int, int] = {}         # hold id -> the BAR1 slot this hold occupies (the hold id itself stays unique)
        self.bar1_base = 0x2_0000_0000
        self.arena = None
        self.base_fds = 7
        self.stale: List[Tuple[int, int, int]] = []
        orig = env.drv.cuMemRelease

        def release(h):
            if self.fault == "release-fails" and getattr(env, "step_name", "") == "unmap_held":
                return (G0.BAD_,)                             # cuMemRelease fails during the un-map: the handle stays in env.drv.handles, kv_vmm_backing counts it in _leaked_handles
            if self.pin & self._ref_kinds(h) and env.drv.handles.get(h) == env.drv.G:
                env.drv.handles[-h] = env.drv.handles.pop(h)            # the export keeps the physical page alive
                env.drv.releases += 1
                return (G0.OK_,)
            return orig(h)
        env.drv.cuMemRelease = release

    def _ref_kinds(self, h):
        """The kinds of open references that hold handle ``h`` right now; the empty set for none."""
        kinds = set()
        if any(entry[0] == h for entry in self.holds.values()):
            kinds.add("hold")
        if h in self.fds.values():
            kinds.add("fd")
        if h in self.keep_by_gi.values():
            kinds.add("keep")
        if self.fault == "pin-other" and h in self.ever_exported:
            kinds.add("other")                     # an outside holder: this probe never closes it, the handle stays pinned for good
        return kinds

    def _unpin(self, h):
        """Called after EVERY removal of a reference: if no pinned kind references ``h`` anymore, the parked page is given back."""
        if h is not None and -h in self.env.drv.handles and not (self.pin & self._ref_kinds(h)):
            self.env.drv.handles.pop(-h)

    def info(self):
        return {"dma_buf_attr": 0, "holder": "fake", "importer": OPTS["importer"], "holder_present": True}

    def make_exportable(self, arena):
        self.arena = arena

    def export_range(self, arena, lo, hi):
        if self.fault == "range-api":
            self.nfd += 1
            self.fds[self.nfd] = None
            return 0, self.nfd
        return 1, -1                                      # GeForce: CUDA_ERROR_INVALID_VALUE

    def export_handle(self, arena, gi, handle):
        self.nfd += 1
        self.fds[self.nfd] = handle
        self.keep_by_gi[int(gi)] = handle                    # the export leaves keep fds behind: one "keep" reference per granule
        self.ever_exported.add(handle)                       # an outside holder saw this handle at export time (pin-other)
        return self.nfd

    def hold(self, fd):
        if self.fault == "hold-fails":
            raise RuntimeError("DMABUF_HOLDER_IOC_HOLD failed (fake)")
        self.nh += 1
        handle = self.fds[fd]
        gi = 0 if handle is None else next(i for i, h in _granule_handles(self.arena).items() if h == handle)      # None = the range export (granule 0 is its first)
        if self.fault == "bar1-reuse" and self.free_slots:
            slot = self.free_slots.pop()                       # LIFO: the BAR1 offset of the most recently released hold comes back
        else:
            slot = self.nh
        off = self.bar1_base + slot * self.env.drv.G
        self.holds[self.nh] = (handle, off, gi)
        self.slot_of[self.nh] = slot
        return self.nh, off, self.env.drv.G

    def release(self, h):
        entry = self.holds.pop(h, None)                        # the hold reference goes first (the staged (a) release)
        if entry is not None:
            self._unpin(entry[0])
            if self.fault == "bar1-reuse":
                self.free_slots.append(self.slot_of.pop(h, 0))     # its BAR1 slot is free for the next hold

    def close_fd(self, fd):
        h = self.fds.pop(fd, None)                             # the dma-buf fd itself
        self._unpin(h)

    def close_keep(self, gi):
        if self.fault == "export-leak" and getattr(self.env, "step_name", "") == "export_cycles":
            return                                             # the keep fds of this granule stay open: the export leaked in the cycles
        h = self.keep_by_gi.pop(int(gi), None)                 # this granule's keep fds (missing entry: nothing to do)
        self._unpin(h)

    def bar1_write(self, off, n, val):
        g = self.env.drv.G
        for hid, (handle, o0, gi) in self.holds.items():
            if o0 <= off < o0 + g:
                live = handle in self.env.drv.handles and self.env.drv.mapped(self.arena.base + gi * g) == handle
                if self.fault == "binding-dead" and live:
                    return
                if live:
                    self.env.fill(self.arena, gi * g + (off - o0), n, val)
                elif self.fault == "stale-alias":
                    self.env.fill(self.arena, gi * g + (off - o0), n, val)    # the stale binding aliases whatever the granule holds NOW
                return
        # an offset nobody holds: dropped

    def fd_count(self):
        if self.fault == "fd-leak" and getattr(self.env, "step_name", "") == "drift_cycles_held":
            self._leak = getattr(self, "_leak", 0) + 1          # an export leaked during the cycles: every reading finds one more
        return self.base_fds + len(self.fds) + 2 * len(self.keep_by_gi) + getattr(self, "_leak", 0)     # the real export holds 2 keep fds per export

    def close(self):
        pass


class FakeX(G0.Fake):
    def __init__(self, bdf, kv_path, fault=None, profile="3080", xfault=None, **kw):
        super().__init__(bdf, kv_path, fault, profile, **kw)
        self.xp = FakeExporter(self, xfault)

    def new_arena(self, reserve):
        a = super().new_arena(reserve)
        self.xp.make_exportable(a)
        return a


def make_env(a: argparse.Namespace, bdf: str):
    if a.dry_run:
        xf = OPTS["xfault"]
        return FakeX(bdf, a.kv_path, xf if xf in G0_FAULTS else None, a.profile, xf if xf in X_FAULTS else None,
                     reserved_mib=a.fake_reserved_mib, foreign_mib=a.fake_foreign_mib, context_mib=a.fake_context_mib, lazy_mib=a.fake_lazy_mib)
    return RealX(bdf, a.kv_path, a.profile)


# =====================================================================================================================================
# the steps
# =====================================================================================================================================
def _arena(env, st):
    arena, g = G0.small_arena(env, st)
    return arena, g


def _hold_granule(env, st, arena, gi: int) -> Tuple[int, int, int, int]:
    """export + hold of granule ``gi`` (its CURRENT handle) -> (fd, hold id, bar1 offset, length); recorded in ``st['x']``."""
    xp = env.xp
    handle = _granule_handles(arena).get(gi)
    need(handle is not None, f"granule {gi} has no handle of its own (not committed as one handle per granule)")
    fd = xp.export_handle(arena, gi, handle)
    st["x"]["fds"][gi] = fd
    hid, off, length = xp.hold(fd)
    st["x"]["holds"][gi] = (hid, off, length)
    return fd, hid, off, length


def _release_hold(env, st, gi: int) -> None:
    """Stage 1 of the per-granule release: the holder's HOLD of granule ``gi`` goes first."""
    xp = env.xp
    h = st["x"]["holds"].pop(gi, None)
    if h is not None:
        xp.release(h[0])


def _close_dma_fd(env, st, gi: int) -> None:
    """Stage 2: the granule's dma-buf fd."""
    xp = env.xp
    fd = st["x"]["fds"].pop(gi, None)
    if fd is not None:
        xp.close_fd(fd)


def _close_keep(env, st, gi: int) -> None:
    """Stage 3: the export's KEEP fds (the holder-module fds the real exporter needs while the dma-buf lives)."""
    env.xp.close_keep(gi)


def _drop_granule(env, st, gi: int) -> None:
    _release_hold(env, st, gi)                                 # exactly this order: hold, dma-buf fd, keep fds -- a staged (a) release
    _close_dma_fd(env, st, gi)
    _close_keep(env, st, gi)


STAGES = (("hold_release", _release_hold), ("dmabuf_fd_close", _close_dma_fd), ("keep_fds_close", _close_keep))       # the staged (a) release: which reference goes in which stage


@xstep("x_attrs", 20)
def s_x_attrs(env, st):
    a = env.attrs()
    need(a["vmm"] == 1, f"attribute 102 = {a['vmm']} (VMM needed)")
    env.warmup(env.granule())
    st["x_free0"], _ = env.nvml_free_total()
    st["x"] = {"fds": {}, "holds": {}, "fd0": env.xp.fd_count()}
    i = env.xp.info()
    need(i["holder_present"], f"the holder module {i['holder']} is missing: no importer can bind the dma-buf into BAR1")
    need(bool(i["importer"]), "--importer-bdf (the 5090) is not given")
    metric(st, "writer", "owner_resource1_wc")                # SUMMARY names which card actually writes through the binding
    return (f"vmm={a['vmm']} dma_buf_attr={i['dma_buf_attr']} (0 on GeForce = the ioctl export path) holder={i['holder']} importer={i['importer']} rdma_with_vmm={a['rdma_with_vmm']}"
            " writer=owner_resource1_wc (the probe writes through the OWNER card's BAR1 mapping, it starts no kernel on the importer: a write FROM the 5090 through a re-bound binding is NOT tested)")


@xstep("export_range", 30)
def s_export_range(env, st):
    arena, g = _arena(env, st)
    rc, fd = env.xp.export_range(arena, 0, LENT_FROM * g)
    if rc != 0:
        metric(st, "range_api_rc", rc)
        return f"range_api=rc={rc} (cuMemGetHandleForAddressRange over a {LENT_FROM}-granule range is not available: the export is per handle; (c) needs one export per granule handle)"
    try:
        hid, off, length = env.xp.hold(fd)
        env.xp.release(hid)
        metric(st, "range_api_rc", 0)
        return f"range_api=ok one_export_over_{LENT_FROM}_granules contiguous_mib={length / MIB:.1f}"
    finally:
        env.xp.close_fd(fd)


@xstep("export_hold", 60)
def s_export_hold(env, st):
    arena, g = _arena(env, st)
    ts = []
    for gi in range(SMALL):
        t0 = time.perf_counter()
        _fd, _hid, off, length = _hold_granule(env, st, arena, gi)
        ts.append((time.perf_counter() - t0) * 1e3)
        need(length >= g, f"granule {gi}: only {length} contiguous bytes in BAR1 (need {g})")
        need(off % 4096 == 0, f"granule {gi}: BAR1 offset {off:#x} not 4 KiB aligned")
    metric(st, "export_hold_p50_ms", round(pct(ts, 0.5), 3))
    return f"holds={len(st['x']['holds'])} contiguous_mib={g / MIB:.1f} bar1_aligned=ok t_export_hold_ms_p50={pct(ts, 0.5):.3f} p99={pct(ts, 0.99):.3f}"


@xstep("bar1_binding", 30)
def s_bar1_binding(env, st):
    arena, g = _arena(env, st)
    for gi in (0, LENT_FROM - 1, LENT_FROM, SMALL - 1):
        off = st["x"]["holds"][gi][1]
        env.xp.bar1_write(off + 4096, 4096, BIND_PATTERN)
        env.sync()
        got = env.checksum(arena, gi * g + 4096)
        need(got == BIND_PATTERN * 4096, f"granule {gi}: a BAR1 write of {BIND_PATTERN:#x} through the held binding reads back {got} (expected {BIND_PATTERN * 4096}): the binding is not live")
        env.fill(arena, gi * g, g, (gi % 250) + 1)         # back to G0's pattern (its graph step sums the kept granules)
    env.sync()
    return "binding_live=ok granules_checked=4"


@xstep("unmap_held", 60)
def s_unmap_held(env, st):
    arena, g = _arena(env, st)
    n = SMALL - LENT_FROM
    G0.rebase(env, st)
    f_ref = st["free_ref"]
    stale = {gi: st["x"]["holds"][gi][1] for gi in range(LENT_FROM, SMALL)}
    # the exports and the holds of the lent granules STAY OPEN across the un-map -- that is the question
    got = arena.decommit_span(0, LENT_FROM * g, SMALL * g)
    env.sync()
    leaked = _leaked(arena)                 # handles whose cuMemRelease failed after the cover (kv_vmm_backing.py:757)
    metric(st, "release_failed", leaked)
    f_lent = G0.settled_free(env)
    gain = (f_lent - f_ref) / MIB
    metric(st, "unmap_held_yield_mib", round(gain, 1))
    need(got == n * g, f"released {got} bytes, expected {n * g}")
    fails = []
    st["x"]["held_fail"] = None
    if leaked > 0:
        fails.append(f"cuMemRelease failed {leaked} time(s) (arena._leaked_handles, kv_vmm_backing.py:757): those handles are leaked, so no memory comes back and the yield says nothing "
                     "about the export")
        st["x"]["held_fail"] = "release_failed"
    elif abs(gain - n * g / MIB) > YIELD_TOL_MIB:
        fails.append(f"NVML-free rose by {gain:.1f} MiB, the yield is {n * g / MIB:.0f} MiB (+-{YIELD_TOL_MIB:.0f}): the dma-buf export PINS the pages (nothing is given back while the export "
                     "is open) -- option (c) does not exist on this driver (the staged release follows in unmap_staged)")
        st["x"]["held_fail"] = "pinned"
    # the kept granules still take BAR1 writes (the binding of a kept granule is untouched by the un-map of its neighbours)
    for gi in (0, LENT_FROM - 1):
        env.xp.bar1_write(st["x"]["holds"][gi][1] + 8192, 4096, NEW_PATTERN)
        env.sync()
        need(env.checksum(arena, gi * g + 8192) == NEW_PATTERN * 4096, f"granule {gi} (kept): the BAR1 write after the un-map of its neighbours did not arrive")
        env.fill(arena, gi * g, g, (gi % 250) + 1)
    env.sync()
    # the lent granules read the replacement page; a write through their STALE bar1 offsets must reach nothing that lives
    stale_ok = "skipped"
    if OPTS["stale_write"]:
        for gi, off in stale.items():
            env.xp.bar1_write(off + 12288, 4096, STALE_PATTERN)
        env.sync()
        for gi in (LENT_FROM, SMALL - 1):
            v = env.read_chunk(arena, gi * g)
            need(v == 0xFF, f"lent granule {gi} reads 0x{v:02X} through the replacement page after a stale BAR1 write (expected 0xFF): the stale binding reaches the page")
        stale_ok = "ok"
    st["x"]["stale"] = stale             # the holds / fds of the lent granules stay OPEN until the re-map step has tested them against the NEW memory
    detail = f"yield_mib={gain:.1f} computed_mib={n * g / MIB:.0f} kept_bar1_write=ok stale_write_isolated={stale_ok} (stale writes: {len(stale) if OPTS['stale_write'] else 0})"
    if fails:                                                        # SOFT: the step ran to its end, the card continues, the first SoftFail names the verdict
        raise G0.SoftFail(" ; ".join(fails) + f" [{detail}]")
    return detail


@xstep("unmap_staged", 60)
def s_unmap_staged(env, st):
    arena, g = _arena(env, st)
    n = SMALL - LENT_FROM
    full = n * g / MIB
    held = st["x"].get("held_fail")
    if held != "pinned":                                    # only a PINNED unmap_held needs the staged release; the other endings are already answered
        if held == "release_failed":
            return "skipped (unmap_held failed for another reason: release_failed)"
        return "skipped (unmap_held gave the yield: nothing pinned)"
    f_ref = G0.settled_free(env)
    cums: List[float] = []
    cum_prev = 0.0
    first: Optional[str] = None
    for sname, helper in STAGES:                            # all 16 lent granules per stage: which KIND of reference gives the memory back
        t0 = time.perf_counter()
        for gi in range(LENT_FROM, SMALL):
            helper(env, st, gi)
        ms = (time.perf_counter() - t0) * 1e3
        env.sync()
        cum = (G0.settled_free(env) - f_ref) / MIB
        step_gain = cum - cum_prev
        cum_prev = cum
        cums.append(cum)
        if first is None and cum > 1.0:
            first = sname
        print(f"{TAG} stage={sname} bdf={env.bdf} yield_mib={step_gain:.1f} cumulative_mib={cum:.1f} of={full:.0f} t_ms={ms:.1f}", flush=True)
        metric(st, f"staged_{sname}_mib", round(cum, 1))
    metric(st, "staged_yield_starts_at", first or "none")
    st["x"]["stale"] = {}                                   # after the holder release the BAR1 offsets are unbound again; a stale write there would be dangerous
    total = cum
    if abs(total - full) <= YIELD_TOL_MIB:
        return (f"yield_starts_at={first} cumulative: hold_release={cums[0]:.1f} dmabuf_fd_close={cums[1]:.1f} keep_fds_close={cums[2]:.1f} "
                f"total={total:.1f} of {full:.0f} MiB -- the staged (a) release gives the memory back")
    raise G0.SoftFail(f"after all three stages only {total:.1f} of {full:.0f} MiB came back: a reference this probe does not hold or close pins the rest (yield_starts_at={first or 'none'})")


@xstep("rehold_after_remap", 60)
def s_rehold(env, st):
    arena, g = _arena(env, st)
    back = arena.commit_span(0, LENT_FROM * g, SMALL * g)
    env.sync()
    need(back == (SMALL - LENT_FROM) * g, f"re-mapped {back} bytes")
    for gi in range(LENT_FROM, SMALL):
        env.fill(arena, gi * g, g, NEW_PATTERN)           # real memory again, writable at the same VA
    env.sync()
    # the 5090 still holds the OLD bindings of the freed granules: a write through them must not reach the NEW memory (the old pages may have been recycled into the new handles)
    stale_ok = "skipped"
    if OPTS["stale_write"] and st["x"].get("stale"):             # only with open stale offsets left (unmap_staged empties the dict); otherwise nothing to test here
        for gi, off in st["x"].get("stale", {}).items():
            env.xp.bar1_write(off + 12288, 4096, STALE_PATTERN)
        env.sync()
        for gi in range(LENT_FROM, SMALL):
            base = env.checksum(arena, gi * g + 12288)
            need(base == NEW_PATTERN * 4096, f"re-mapped granule {gi} holds {base} where {NEW_PATTERN * 4096} was written: the stale BAR1 write ({STALE_PATTERN:#x}) aliases the NEW memory")
        stale_ok = "ok"
    for gi in range(LENT_FROM, SMALL):                   # the old bindings go now (released before the fresh ones are taken)
        _drop_granule(env, st, gi)
    # the new handles: fresh export + hold, the binding works
    for gi in (LENT_FROM, SMALL - 1):
        _fd, _hid, off, length = _hold_granule(env, st, arena, gi)
        need(length >= g, f"granule {gi}: only {length} contiguous bytes after the re-map")
        env.xp.bar1_write(off + 16384, 4096, BIND_PATTERN)
        env.sync()
        need(env.checksum(arena, gi * g + 16384) == BIND_PATTERN * 4096, f"granule {gi}: the fresh binding after the re-map is not live")
    for gi in (LENT_FROM, SMALL - 1):
        _drop_granule(env, st, gi)
    for gi in range(SMALL):
        env.fill(arena, gi * g, g, (gi % 250) + 1)         # G0's pattern for its own steps
    env.sync()
    return f"stale_write_not_in_new_memory={stale_ok} old_holds_released={SMALL - LENT_FROM} fresh_export_hold_binding=ok"


@xstep("unexport_control", 60)
def s_unexport_control(env, st):
    """The control in the SAME run on the SAME card: half of the lent granules is exported + held, the other half is NEVER exported, all of them are un-mapped together. What the never-exported
    half gives back at the un-map is what a working un-map returns at all; only the EXTRA yield after dropping the exports of the other half is the answer about pinning."""
    arena, g = _arena(env, st)
    n = SMALL - LENT_FROM
    half = n // 2
    full = n * g / MIB
    exported = list(range(LENT_FROM, LENT_FROM + half))
    plain = list(range(LENT_FROM + half, SMALL))
    need(not any(gi in st["x"]["holds"] or gi in st["x"]["fds"] for gi in range(LENT_FROM, SMALL)),
         "lent granules still hold exports when the control starts")
    for gi in exported:
        _hold_granule(env, st, arena, gi)                 # the plain granules stay NEVER exported -- that is the control side
    env.sync()
    f_ref = G0.settled_free(env)
    got = arena.decommit_span(0, LENT_FROM * g, SMALL * g)
    env.sync()
    need(got == n * g, f"released {got} bytes in the control un-map, expected {n * g}")
    leaked = _leaked(arena)
    need(leaked == 0, f"cuMemRelease failed {leaked} time(s) during the control un-map (kv_vmm_backing.py:757)")
    y_open = (G0.settled_free(env) - f_ref) / MIB          # yield while the exported half's references are still OPEN
    for gi in exported:
        _drop_granule(env, st, gi)
    env.sync()
    y_drop = (G0.settled_free(env) - f_ref) / MIB         # cumulative after the FULL drop of those references
    back = arena.commit_span(0, LENT_FROM * g, SMALL * g)  # restore the state the later steps expect: real memory again, G0's pattern
    env.sync()
    need(back == n * g, f"re-mapped {back} bytes after the control, expected {n * g}")
    for gi in exported + plain:
        env.fill(arena, gi * g, g, (gi % 250) + 1)
    env.sync()
    metric(st, "control_yield_open_mib", round(y_open, 1))
    metric(st, "control_yield_after_drop_mib", round(y_drop, 1))
    if y_open < half * g / MIB - YIELD_TOL_MIB:
        raise G0.SoftFail(f"control broken: even the {half} never-exported granules gave back only {y_open:.1f} of {half * g / MIB:.0f} MiB at the un-map "
                          "(the un-map itself does not return memory on this card)")
    if y_open >= full - YIELD_TOL_MIB:
        verdict = "exports_do_not_pin"
    elif y_open <= half * g / MIB + YIELD_TOL_MIB and y_drop >= full - YIELD_TOL_MIB:
        verdict = "exports_pin"
    else:
        verdict = "unclear"
    metric(st, "control_verdict", verdict)
    return (f"unexported_{half}_returned_mib={min(y_open, half * g / MIB):.1f} yield_with_{half}_exports_open_mib={y_open:.1f} "
            f"yield_after_dropping_them_mib={y_drop:.1f} of {full:.0f} verdict={verdict}")


@xstep("export_cycles", 120)
def s_export_cycles(env, st):
    """Option (a) as STEADY operation on the SAME granules: hold -> staged drop (hold, dma-buf fd, keep fds) -> un-map -> re-map, ``G0.CYCLES`` times."""
    arena, g = _arena(env, st)
    gis = list(range(LENT_FROM, LENT_FROM + 4))
    cycles = G0.CYCLES
    need(not any(gi in st["x"]["holds"] or gi in st["x"]["fds"] for gi in gis),
         "these granules still carry exports or holds when the cycles start")
    env.sync()
    f_ref = G0.settled_free(env)
    fd0 = env.xp.fd_count()
    t_hold: List[float] = []
    t_drop: List[float] = []
    cycle_yield: List[float] = []
    released: Dict[int, int] = {}                              # BAR1 offset -> the granule that last gave this offset back
    reuse_same = reuse_other = 0
    worst = 0.0
    fails: List[str] = []
    fd_ok, fd_last = True, fd0
    for c in range(cycles):
        cur_off: Dict[int, int] = {}
        for gi in gis:                                         # export + hold of every granule of this cycle
            t0 = time.perf_counter()
            _fd, _hid, off, _len = _hold_granule(env, st, arena, gi)
            t_hold.append((time.perf_counter() - t0) * 1e3)
            cur_off[gi] = off
            if off in released:                                # an OLD offset came back: whose was it?
                if released[off] == gi:
                    reuse_same += 1
                else:
                    reuse_other += 1
        for gi in gis:                                         # the staged (a) release BEFORE the un-map: hold, dma-buf fd, keep fds
            t0 = time.perf_counter()
            _drop_granule(env, st, gi)
            t_drop.append((time.perf_counter() - t0) * 1e3)
            released[cur_off[gi]] = gi
        f_before = G0.settled_free(env)
        arena.decommit_span(0, gis[0] * g, (gis[-1] + 1) * g)
        env.sync()
        cycle_yield.append((G0.settled_free(env) - f_before) / MIB)
        arena.commit_span(0, gis[0] * g, (gis[-1] + 1) * g)
        env.sync()
        for gi in gis:
            env.fill(arena, gi * g, g, (gi % 250) + 1)         # the production pattern on the new memory
        env.sync()
        worst = max(worst, abs(G0.settled_free(env) - f_ref) / MIB)
        now = env.xp.fd_count()
        fd_last = now
        if now != fd0:
            fd_ok = False
            fails.append(f"open fds {fd0} -> {now} after cycle {c} (a leaked export)")
            break
        leaked = _leaked(arena)
        if leaked:
            fails.append(f"cuMemRelease failed {leaked} time(s) in cycle {c} (kv_vmm_backing.py:757)")
            break
    mean_y = sum(cycle_yield) / len(cycle_yield) if cycle_yield else 0.0
    want = len(gis) * g / MIB
    if cycle_yield and abs(mean_y - want) > 2.0:
        fails.append(f"the per-cycle un-map of {len(gis)} un-exported granules gave back {mean_y:.1f} of {want:.0f} MiB on average: the staged (a) release does not give the memory back in operation")
    if worst > G0.LIMITS["drift_mib"]:
        fails.append(f"NVML-free drifted {worst:.1f} MiB over {len(cycle_yield)} export/un-export cycles (limit {G0.LIMITS['drift_mib']:.0f})")
    metric(st, "export_drop_p50_ms", round(pct(t_drop, 0.5), 3))
    metric(st, "export_drop_p99_ms", round(pct(t_drop, 0.99), 3))
    metric(st, "export_hold_cycles_p50_ms", round(pct(t_hold, 0.5), 3))
    metric(st, "export_cycles_drift_mib", round(worst, 1))
    metric(st, "cycle_yield_mean_mib", round(mean_y, 1))
    metric(st, "bar1_reuse_same", reuse_same)
    metric(st, "bar1_reuse_other", reuse_other)
    detail = (f"cycles={len(cycle_yield)}x{len(gis)} drop_ms_p50={pct(t_drop, 0.5):.3f} p99={pct(t_drop, 0.99):.3f} hold_ms_p50={pct(t_hold, 0.5):.3f} p99={pct(t_hold, 0.99):.3f} "
              f"cycle_yield_mean_mib={mean_y:.1f} drift_mib_max={worst:.1f} "
              + (f"fds_constant=ok ({fd0})" if fd_ok else f"fds_constant=FAIL ({fd0}->{fd_last})")
              + f" bar1_offset_reuse_same={reuse_same} other={reuse_other}")
    if reuse_other > 0:                                        # the offsets of the recycled slots do NOT belong to the same granules
        detail += (" -- HAZARD: a peer that kept the old offset of one granule would now write into ANOTHER granule; "
                   "the peer must be quiesced before every release (protocol)")
    if fails:
        raise G0.SoftFail(" ; ".join(fails) + f" [{detail}]")
    return detail


def _g0_call(env, st, name: str):
    """Call G0's step function under G0's OWN step name: its fake driver gates its faults on that name (``graph_live``, ``drift_cycles``), while the runner here registered the held variant's name."""
    prev = getattr(env, "step_name", "")
    env.step_name = name
    try:
        return G0_STEP_FNS[name](env, st)
    finally:
        env.step_name = prev                # the fd-leak model below gates on the HELD name -- it must see it again after the call


@xstep("graph_live_held", 120)
def s_graph_live_held(env, st):
    # the kept granules' exports/holds are OPEN; G0's step cycles the lent granules (their exports are gone) under a replaying graph
    need(len(st["x"]["holds"]) == LENT_FROM, f"{len(st['x']['holds'])} holds open, expected the {LENT_FROM} kept ones")
    d = _g0_call(env, st, "graph_live")
    return "kept_holds_open=" + str(LENT_FROM) + " " + d


@xstep("drift_cycles_held", 120)
def s_drift_held(env, st):
    fd0 = env.xp.fd_count()
    d = _g0_call(env, st, "drift_cycles")
    fd1 = env.xp.fd_count()                 # reads under the HELD name again: the fd-leak model counts there
    need(fd1 == fd0, f"open fds {fd0} -> {fd1} over the cycles (a leaked export)")
    return f"{d} fds_constant=ok ({fd0})"


@xstep("teardown", 60)
def s_teardown(env, st):
    for gi in list(st["x"]["holds"]):
        _drop_granule(env, st, gi)
    for gi in list(st["x"]["fds"]):
        _drop_granule(env, st, gi)
    arena = st.pop("arena")
    arena.close()
    env.sync()
    f = G0.settled_free(env)
    d = (f - st["x_free0"]) / MIB
    metric(st, "teardown_delta_mib", round(d, 1))
    need(abs(d) <= BACK_TOL_MIB, f"NVML-free after the teardown is {d:+.1f} MiB from the baseline before the arena (+-{BACK_TOL_MIB:.0f}): an exported page leaked")
    fdn = env.xp.fd_count() - st["x"]["fd0"]
    need(fdn == 0, f"{fdn} fds still open after the teardown")
    return f"nvml_back_mib={d:+.1f} fds_back=ok"


# =====================================================================================================================================
def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--importer-bdf", default="", help="the card that will WRITE through the binding (the 5090); the holder attaches as this device")
    ap.add_argument("--tree-python", default="", help="<worktree>/python (the real run imports barlink_bar1 from it)")
    ap.add_argument("--xfault", default=None, choices=list(X_FAULTS) + list(G0_FAULTS), help="dry-run only: a fault that must turn the result into FAIL")
    ap.add_argument("--no-stale-write", action="store_true", help="skip the write through the stale BAR1 offsets (the one step that touches BAR1 pages the probe no longer owns)")
    ap.add_argument("--g0-path", default=None)
    mine, rest = ap.parse_known_args(argv)
    OPTS.update(importer=mine.importer_bdf, tree_python=mine.tree_python, xfault=mine.xfault, stale_write=not mine.no_stale_write)
    if mine.xfault and "--dry-run" not in rest:
        print(f"{TAG} RESULT FAIL --xfault needs --dry-run")
        return G0.EXIT_NOSTART
    if "--profile" not in rest:
        rest += ["--profile", "3080"]
    G0.STEPS[:] = list(STEPS)
    G0.make_env = make_env
    G0.TAG = TAG
    return G0.main(rest)


if __name__ == "__main__":
    sys.exit(main())
