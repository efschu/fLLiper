# SPDX-License-Identifier: Apache-2.0
"""Form-B CPU tier runtime: one worker pool per CCD, byte-balanced split, shrink-to-CCD0 hook.

Rule: while no guest seat runs, the LLM may use ALL cores of the 5950X without clock cap; each CCD
has only about half of the DRAM bandwidth, so the CPU tier runs ONE worker pool per CCD and splits the per-layer
miss work EVENLY BY BYTES between the pools (CCD0 = cpus 0-7,16-23, CCD1 = 8-15,24-31). With a seat running only
CCD0 is allowed (half the bandwidth) -> :meth:`CpuTier.capacity` exposes bytes/s per active CCD for the planner.

Split: for a batch of (expert) items the concatenated row space of a phase (gate+up rows, then down rows) is cut at
byte positions proportional to the capacity of each pool (equal bytes when both CCDs are active), then inside a
pool evenly over its threads. Cuts are whole rows (down: row pairs). The planner is the C++ ``plan_split`` and is
exposed as :func:`plan_byte_split` for the balance test. Placement (:meth:`CpuTier.place`): an expert's buffers
are copied into fresh memory by the pool threads with the same split, so each pool first-touches the rows it will
read. (The 5950X is one NUMA node: first-touch decides nothing physical there; it is kept because the rule asks for
it and costs nothing. Pinned CUDA memory is the production allocation; ``pin=True`` uses it when CUDA exists.)

Seat state (NOT watched here, read by the caller, then :meth:`CpuTier.set_active_ccds`):
  * the machine's other guests: a seat is taken while a guest that computes on the second CCD
    is up. (The service that says so is not reachable from the build sandbox, so
    the JSON shape is not verified here.)
  * a service of the host pins host + LLM to CCD0 and the
    guests to CCD1 at boot; with the guests' cpuset claiming CCD1 the kernel confines our threads to CCD0.
:func:`active_ccds_for_seat_state` is the pure mapping (no seat -> all usable CCDs, seat -> CCD0 only).
"""

from __future__ import annotations

from flliper.srt.formhp_capture_gate import gated_pin as _gated_pin, gated_pin_if as _gated_pin_if  # capgate-1103: capture-unsafe pinned alloc under the gate
import collections
import ctypes
import dataclasses
import glob
import logging
import mmap
import os
import re
import threading
import time
import weakref
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import torch

from flliper.srt.layers.moe import formhp_cpu_nvfp4_avx2 as k

#: Design spec section 2.5 planning value for one CCD's effective read bandwidth (a guess in the spec, DDR4 speed
#: unread). Used only when no measured value is passed; ``CpuTierCapacity.source`` says which one is in force.
DESIGN_CCD_BYTES_PER_S = 30e9
#: 5950X fallback when sysfs is unreadable: CCD0 = 0-7 + SMT 16-23, CCD1 = 8-15 + 24-31.
FALLBACK_CCDS = (tuple(range(0, 8)) + tuple(range(16, 24)), tuple(range(8, 16)) + tuple(range(24, 32)))


logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------------------------------------------------
# formhp-cpucold2-1026: cpus reserved for the CPU tier's hot threads (pool workers + door poller), and the placement of
# BACKGROUND threads (swap staging) away from them.
#
# Why: the door request waits for every worker it handed work to; a worker whose cpu is shared with another runnable
# thread waits a scheduler slice (measured 84 -> 441-592 us median per request with ONE competitor on ONE worker cpu).
# The swap cascade's staging thread (ggml<->Marlin conversion + stream syncs, formhp_swap_cascade._worker) ran ~10 s of
# every ~11 s GRAPHCLOCK line in boot ..._1026_094751, unpinned, so on any cpu -- worker cpus included. A background
# thread calls :func:`pin_background_thread` once: its affinity becomes the allowed cpus MINUS the reserved ones (in
# production the SMT siblings: the workers take one thread per physical core), its nice value goes up. Nothing else
# changes: same work, same order; on a host with no free cpu the thread stays where it was (named in the log line).
# ---------------------------------------------------------------------------------------------------------------------
# formhp-pinning-1027: the registry and the pin functions live in the stdlib-only :mod:`flliper.srt.formhp_bg_pin` (the
# instrument threads, the peer processes and the PLE workers import that, not this torch-heavy module); the names stay
# importable from here. The reservation is also PUBLISHED to the peer processes (detach board) and the PLE workers.
from flliper.srt.formhp_bg_pin import (  # noqa: E402,F401
    _RESERVED,
    _RESERVED_LOCK,
    background_cpus,
    local_reserved_cpus,
    pin_background_thread,
    process_cpus,
    release_cpus,
    reserve_cpus,
    reserved_cpus,
)


def _parse_cpulist(s: str) -> List[int]:
    out: List[int] = []
    for part in s.strip().split(","):
        if not part:
            continue
        a, _, b = part.partition("-")
        out.extend(range(int(a), int(b or a) + 1))
    return out


@dataclasses.dataclass(frozen=True)
class Ccd:
    index: int
    cpus: Tuple[int, ...]       # all hardware threads of the CCD (known from sysfs, allowed or not)
    physical: Tuple[int, ...]   # one thread per core (the lowest sibling)


def detect_ccds(sysfs: str = "/sys/devices/system/cpu") -> List[Ccd]:
    """CCDs = groups of cpus sharing an L3 (Zen3: one L3 per CCD), sorted by lowest cpu."""
    groups: Dict[Tuple[int, ...], None] = {}
    sib: Dict[int, Tuple[int, ...]] = {}
    for p in glob.glob(os.path.join(sysfs, "cpu[0-9]*")):
        cpu = int(re.search(r"cpu(\d+)$", p).group(1))
        try:
            with open(os.path.join(p, "cache", "index3", "shared_cpu_list")) as f:
                groups[tuple(sorted(_parse_cpulist(f.read())))] = None
            with open(os.path.join(p, "topology", "thread_siblings_list")) as f:
                sib[cpu] = tuple(sorted(_parse_cpulist(f.read())))
        except OSError:
            continue
    if not groups:
        groups = {tuple(sorted(c)): None for c in FALLBACK_CCDS}
        sib = {c: (c, c + 16) if c < 16 else (c - 16, c) for g in groups for c in g}
    out = []
    for i, g in enumerate(sorted(groups, key=min)):
        phys = tuple(c for c in g if min(sib.get(c, (c,))) == c)
        out.append(Ccd(i, g, phys))
    return out


def active_ccds_for_seat_state(seat_running: bool, usable: Sequence[int]) -> Tuple[int, ...]:
    """Pure policy: no guest seat -> every usable CCD; a seat running -> CCD0 only (half the bandwidth)."""
    usable = tuple(sorted(usable))
    if not seat_running or len(usable) <= 1:
        return usable
    return usable[:1]


@dataclasses.dataclass(frozen=True)
class CpuTierCapacity:
    """What the planner reads: effective expert-read bytes/s per ACTIVE CCD and in total."""

    per_ccd_bytes_per_s: Dict[int, float]
    total_bytes_per_s: float
    active_ccds: Tuple[int, ...]
    usable_ccds: Tuple[int, ...]
    threads: int
    source: str  # "design-guess" | "given" | "measured"

    def expert_layer_seconds(self, expert_bytes: float) -> float:
        """Streaming-bound time for one cold expert-layer split over all active CCDs."""
        return expert_bytes / self.total_bytes_per_s


@dataclasses.dataclass
class _Pool:
    ccd: int
    cpus: Tuple[int, ...]


def plan_byte_split(
    geometries: Sequence[Tuple[int, int]], shares: Sequence[float], phase: int
) -> List[List[Tuple[int, int, int]]]:
    """The C++ planner on items of geometry (n_embd, n_ff): per consumer a list of (item, row0, row1)."""
    L = k.lib()
    items = (k.Item * len(geometries))()
    for i, (h, f) in enumerate(geometries):
        items[i].n_embd, items[i].n_ff, items[i].nt = h, f, 1
    nc = len(shares)
    sh = (ctypes.c_double * nc)(*shares)
    counts = (ctypes.c_int * nc)()
    cap = (nc + 1) * len(geometries) * 2 + 8
    sl = (ctypes.c_int * (3 * cap))()
    n = L.formhp_plan_split(items, len(geometries), phase, sh, nc, counts, sl, cap)
    if n < 0:
        raise RuntimeError("slice buffer too small")
    out, k0 = [], 0
    for c in range(nc):
        out.append([(sl[3 * (k0 + j)], sl[3 * (k0 + j) + 1], sl[3 * (k0 + j) + 2]) for j in range(counts[c])])
        k0 += counts[c]
    return out


def split_bytes(geometries: Sequence[Tuple[int, int]], plan: Sequence[Sequence[Tuple[int, int, int]]], phase: int) -> List[int]:
    """Bytes read by each consumer under ``plan`` (gate-up rows read gate+up, down rows one row)."""
    from flliper.srt import formhp_expert_format as _ef

    out = []
    for slices in plan:
        b = 0
        for item, r0, r1 in slices:
            h, f = geometries[item]
            # formhp-expfmt-more-1030: the boot format's CPU row block (ggml 64 / 36; grouped-blk 64 / B)
            _n, _f, bv, bb, _w = _ef.current().cpu_row_geometry(h, f)
            rb = 2 * (h // bv) * bb if phase == 0 else (f // bv) * bb
            b += (r1 - r0) * rb
        out.append(b)
    return out


#: formhp-peercold-1026: where ``CpuTier.place`` takes its arena from while set (``alloc(nbytes) -> writable buffer | None``): the
#: shared cold file of ``formhp_peer_cold`` during the host's construction; None = a private mapping per batch (as before)
_ARENA_SOURCE = None


def set_arena_source(source) -> None:
    global _ARENA_SOURCE
    _ARENA_SOURCE = source


class CpuTier:
    """Per-CCD worker pools running Basalt's AVX2 NVFP4 expert kernel on batches of experts.

    ``ccds``: topology (default: detected, restricted to the cpus this process may run on; a CCD with no allowed
    cpu is not usable and is reported in ``unusable_ccds``). ``pools_per_ccd`` defaults to 1 (the rule); more is
    only for experiments. ``smt``: use both hardware threads of a core (default one per core -- the work is
    bandwidth-bound). ``ccd_bytes_per_s``: capacity per CCD for the planner (default: design value, flagged).
    """

    def __init__(
        self,
        ccds: Optional[Sequence[Ccd]] = None,
        pools_per_ccd: int = 1,
        smt: bool = False,
        active_ccds: Optional[Iterable[int]] = None,
        ccd_bytes_per_s: Optional[Dict[int, float] | float] = None,
        threads_per_ccd: Optional[int] = None,
        knobs: Optional[Dict[str, int]] = None,
    ):
        # formhp-schedcore-1104 (H4): the scheduler's own core (formhp_sched_core) is not the tier's: it gives exactly that core
        # (process_cpus = this thread's affinity minus the core; no claim -> the affinity unchanged)
        allowed = set(process_cpus())
        topo = list(ccds) if ccds is not None else detect_ccds()
        self.pools: List[_Pool] = []
        self.unusable_ccds: List[int] = []
        for c in topo:
            cpus = [x for x in (c.cpus if smt else c.physical) if x in allowed]
            if not cpus and not smt:
                # formhp-swaplfu-1026b: an affinity that holds only the SMT siblings of a CCD (e.g. taskset onto the
                # second hardware threads, the live CPU tier owning the first ones) still runs, on those threads
                cpus = [x for x in c.cpus if x in allowed]
            if threads_per_ccd:
                cpus = cpus[:threads_per_ccd]
            if not cpus:
                self.unusable_ccds.append(c.index)
                continue
            n = min(pools_per_ccd, len(cpus))
            per = [cpus[i * len(cpus) // n : (i + 1) * len(cpus) // n] for i in range(n)]
            self.pools.extend(_Pool(c.index, tuple(p)) for p in per)
        if not self.pools:
            raise RuntimeError("no usable cpu for the CPU tier (affinity excludes every CCD)")
        self.usable_ccds = tuple(sorted({p.ccd for p in self.pools}))
        if isinstance(ccd_bytes_per_s, dict):
            self._bw = {c: float(ccd_bytes_per_s.get(c, DESIGN_CCD_BYTES_PER_S)) for c in self.usable_ccds}
            self._bw_source = "given"
        elif ccd_bytes_per_s is not None:
            self._bw = {c: float(ccd_bytes_per_s) for c in self.usable_ccds}
            self._bw_source = "given"
        else:
            self._bw = {c: DESIGN_CCD_BYTES_PER_S for c in self.usable_ccds}
            self._bw_source = "design-guess"
        L = k.lib()
        flat = [c for p in self.pools for c in p.cpus]
        offs = [0]
        for p in self.pools:
            offs.append(offs[-1] + len(p.cpus))
        self._h = L.formhp_group_create(len(self.pools), (ctypes.c_int * len(offs))(*offs), (ctypes.c_int * len(flat))(*flat))
        # formhp-cputuer-1027: a caller on any cpu of a pool's CCD (the door poller: an SMT sibling of a worker core) claims that
        # pool's rows first in the stealing run (the worker cpus are mapped by the C++ side itself)
        self.ccds = topo
        home = [-1] * (max([c for cc in topo for c in cc.cpus] + flat + [0]) + 1)
        for i, p in enumerate(self.pools):
            for cc in topo:
                if cc.index == p.ccd:
                    for c in cc.cpus:
                        if home[c] < 0:
                            home[c] = i
        L.formhp_group_set_cpu_home(self._h, (ctypes.c_int * len(home))(*home), len(home))
        self._reserved = tuple(flat)
        reserve_cpus(self._reserved)
        self._active: Tuple[int, ...] = ()
        self.set_active_ccds(self.usable_ccds if active_ccds is None else active_ccds)
        self._knobs: Dict[str, int] = {}
        self.set_knobs(**(knobs or {}))
        _TIERS.add(self)

    # -- lifecycle -----------------------------------------------------------------------------------------------
    def close(self) -> None:
        if self._h:
            k.lib().formhp_group_destroy(self._h)
            self._h = None
            release_cpus(getattr(self, "_reserved", ()))
            self._reserved = ()

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    # -- dispatch / kernel knobs (formhp-r) ------------------------------------------------------------------------
    @staticmethod
    def default_knobs() -> Dict[str, int]:
        """The knob values in force without an explicit override: the FLLIPER_FORMHP_CPU_* environment (defaults = tuned)."""
        from flliper.srt.environ import envs

        return dict(
            spin_us=envs.FLLIPER_FORMHP_CPU_SPIN_US.get(),
            fuse=envs.FLLIPER_FORMHP_CPU_FUSE.get(),
            kernel=k.tier_kernel(),   # formhp-cpuw4a16-1029: W4A16 unless FLLIPER_FORMHP_CPU_W4A16=0 / a failed self-test
            prefetch_bytes=envs.FLLIPER_FORMHP_CPU_PREFETCH_BYTES.get(),
            r1_min_nt=envs.FLLIPER_FORMHP_CPU_R1_MIN_NT.get(),
            hugepages=envs.FLLIPER_FORMHP_CPU_HUGEPAGES.get(),
            steal=envs.FLLIPER_FORMHP_CPU_STEAL.get(),
            steal_chunk_bytes=envs.FLLIPER_FORMHP_CPU_STEAL_CHUNK_BYTES.get(),
            rt_prio=envs.FLLIPER_FORMHP_CPU_RT_PRIO.get(),
            falling=int(big_pieces_on()),
            along=int(along_input_on()),
        )

    def set_knobs(self, **kw: int) -> Dict[str, int]:
        """A/B switches: spin_us (worker spin window, 0 = sleep at once), fuse (1 launch per call), kernel (2 = W4A16, the
        default; 1 = fast Q8_0 path, 0 = Basalt Q8_0; 3 = W4A16 on ggml-i4 blocks, the ONLY kernel of an int4g128 boot --
        formhp-minachist-1029: a kernel that does not read the boot's block layout is refused by name), prefetch_bytes, r1_min_nt, hugepages (place()), steal (formhp-cpucold2: stealing run, the caller computes
        too), steal_chunk_bytes (0 = 48 KiB) and rt_prio (formhp-cpucost: SCHED_FIFO priority of a pinned worker while it
        computes chunks of a run, 0 = off). Unset ones keep the current / default value."""
        unknown = set(kw) - {"spin_us", "fuse", "kernel", "prefetch_bytes", "r1_min_nt", "hugepages", "steal", "steal_chunk_bytes",
                             "rt_prio", "falling", "along"}
        if unknown:
            raise ValueError(f"unknown CPU tier knob(s): {sorted(unknown)}")
        merged = {**self.default_knobs(), **self._knobs, **{a: int(b) for a, b in kw.items()}}
        # formhp-minachist-1029: the kernel must decode the blocks this boot's CPU tier holds (ggml NVFP4 vs ggml-i4)
        fmt_kernel = k.kernel_for_format()
        if fmt_kernel == k.KERNEL_W4A16_I4 and merged["kernel"] != k.KERNEL_W4A16_I4:
            raise k.FormhpCpuInt4Unavailable(
                f"CPU tier kernel {merged['kernel']} under expert format int4g128: only kernel {k.KERNEL_W4A16_I4} (W4A16 on ggml-i4) "
                "reads these blocks; Q8_0 / the NVFP4 decode would compute wrong values (and int8 activations are below the "
                "precision rule)")
        if (fmt_kernel == k.KERNEL_EXT) != (merged["kernel"] == k.KERNEL_EXT):  # formhp-expfmt-gguf-1030
            raise ValueError(f"CPU tier kernel {merged['kernel']} does not read the boot format's rows (kernel {fmt_kernel})")
        if fmt_kernel != k.KERNEL_W4A16_I4 and merged["kernel"] == k.KERNEL_W4A16_I4:
            raise ValueError(f"CPU tier kernel {k.KERNEL_W4A16_I4} (ggml-i4 decode) under expert format nvfp4: wrong block layout")
        self._knobs = merged
        k.lib().formhp_group_set_knobs(self._h, merged["spin_us"], merged["fuse"], merged["kernel"],
                                       merged["prefetch_bytes"], merged["r1_min_nt"])
        k.lib().formhp_group_set_steal(self._h, merged["steal"], merged["steal_chunk_bytes"])
        k.lib().formhp_group_set_cuts(self._h, merged["falling"], merged["along"])
        if merged["rt_prio"] != getattr(self, "_rt_set", None):
            k.lib().formhp_group_set_rt(self._h, merged["rt_prio"])
            self._rt_set = merged["rt_prio"]
            self.rt_status = self.rt_selftest()
        return dict(merged)

    def set_cuts(self, falling: Optional[bool] = None, along: Optional[bool] = None) -> None:
        """How the runs of an external kernel are cut from the next one on (a run under way ends as it began)."""
        self._knobs.update({n: int(v) for n, v in (("falling", falling), ("along", along)) if v is not None})
        k.lib().formhp_group_set_cuts(self._h, self._knobs["falling"], self._knobs["along"])

    def rt_selftest(self) -> Dict[str, object]:
        """formhp-cpucost-1026 boot self-test of the RT-in-run path: every pool thread tries SCHED_FIFO once and drops back.
        Logs ONE ``FORMHP-CPU-RT`` line; with no thread raised the group stays SCHED_OTHER (named fallback, runs unchanged)."""
        import errno as _errno

        prio = int(self._knobs.get("rt_prio", 0))
        n = sum(len(p.cpus) for p in self.pools)
        buf = (ctypes.c_int * max(1, n))()
        got = k.lib().formhp_group_rt_selftest(self._h, prio, buf, n)
        res = list(buf)[:got]
        ok = sum(1 for r in res if r == 1)
        unpinned = sum(1 for r in res if r == 0)
        errs = sorted({-r for r in res if r < 0})
        if prio <= 0:
            line = f"FORMHP-CPU-RT off (FLLIPER_FORMHP_CPU_RT_PRIO=0): workers stay SCHED_OTHER inside runs, threads={n}"
            mode = "off"
        elif ok == 0:
            why = ",".join(_errno.errorcode.get(e, str(e)) for e in errs) or "no pinned worker"
            line = (f"FORMHP-CPU-RT fallback=cfs prio={prio} threads={n} raised=0 unpinned={unpinned} refused={why} "
                    f"(no CAP_SYS_NICE / RLIMIT_RTPRIO: workers stay SCHED_OTHER inside runs)")
            mode = "fallback"
        else:
            line = (f"FORMHP-CPU-RT on policy=fifo prio={prio} threads={n} raised={ok} unpinned={unpinned} "
                    f"refused={len(res) - ok - unpinned} (SCHED_FIFO from a worker's first chunk of a door run, held across the "
                    f"runs of a decode window, given back before it sleeps and at 8 ms per 10 ms)")
            mode = "on"
        logger.info(line)
        return {"mode": mode, "prio": prio, "threads": n, "raised": ok, "unpinned": unpinned, "errnos": errs, "line": line}

    def steal_stats(self) -> Dict[str, int]:
        """formhp-cpucold2: counters of the stealing run (runs, ns, chunks by the caller vs the pool workers, phase-1 wait,
        protocol errors; formhp-cpucost: worker visits that held SCHED_FIFO, errno of an RT refusal; formhp-doorspin-1027:
        rt_switches = pthread_setschedparam calls of the workers, a few per window now that FIFO is held across its runs)."""
        buf = (ctypes.c_uint64 * 12)()
        k.lib().formhp_group_steal_stats(self._h, buf, 12)
        names = ("runs", "run_ns", "run_ns_max", "prep_ns", "chunks_caller", "chunks_workers", "wait_ns", "protocol_errors",
                 "rt_visits", "rt_refused_errno", "rt_duty_skips", "rt_switches")
        return {**{n: int(v) for n, v in zip(names, buf)}, "along_runs": int(k.lib().formhp_group_along_runs(self._h))}

    @property
    def knobs(self) -> Dict[str, int]:
        return dict(self._knobs)

    # -- capacity / seat hook ------------------------------------------------------------------------------------
    @property
    def active_ccds(self) -> Tuple[int, ...]:
        return self._active

    @property
    def group_handle(self) -> int:
        """The C++ pool-group handle (what the door adapter binds to); valid until :meth:`close`."""
        if not self._h:
            raise RuntimeError("CpuTier is closed")
        return self._h

    @property
    def pool_cpus(self) -> List[Tuple[int, Tuple[int, ...]]]:
        return [(p.ccd, p.cpus) for p in self.pools]

    def pool_weights(self) -> List[float]:
        """Relative bytes/s share per pool: CCD capacity split over its pools, 0 for parked CCDs."""
        w = []
        for p in self.pools:
            n = sum(1 for q in self.pools if q.ccd == p.ccd)
            w.append(self._bw[p.ccd] / n if p.ccd in self._active else 0.0)
        return w

    def set_active_ccds(self, ccds: Iterable[int]) -> Tuple[int, ...]:
        """Shrink/grow hook (seat started -> ``(0,)``; seat gone -> all usable). Takes effect on the next call; the
        parked pools' threads stay alive and idle. At least one usable CCD must stay active."""
        want = tuple(sorted(c for c in set(ccds) if c in self.usable_ccds))
        if not want:
            raise ValueError(f"no usable CCD in {list(ccds)}; usable={self.usable_ccds}")
        self._active = want
        w = self.pool_weights()
        k.lib().formhp_group_set_capacity(self._h, (ctypes.c_double * len(w))(*w))
        return want

    def set_seat_state(self, seat_running: bool) -> Tuple[int, ...]:
        return self.set_active_ccds(active_ccds_for_seat_state(seat_running, self.usable_ccds))

    def capacity(self) -> CpuTierCapacity:
        per = {c: self._bw[c] for c in self._active}
        return CpuTierCapacity(per, sum(per.values()), self._active, self.usable_ccds,
                               sum(len(p.cpus) for p in self.pools if p.ccd in self._active), self._bw_source)

    def set_measured_bandwidth(self, ccd_bytes_per_s: Dict[int, float]) -> None:
        self._bw.update({c: float(v) for c, v in ccd_bytes_per_s.items() if c in self._bw})
        self._bw_source = "measured"
        self.set_active_ccds(self._active)

    def probe_pinning(self) -> List[List[int]]:
        """cpu each worker thread actually runs on (sched_getcpu in the worker), per pool; compare with pool_cpus."""
        out = []
        for i, p in enumerate(self.pools):
            buf = (ctypes.c_int * len(p.cpus))(*([-1] * len(p.cpus)))
            n = k.lib().formhp_group_probe_cpus(self._h, i, buf)
            out.append(list(buf)[:n])
        return out

    # -- work ----------------------------------------------------------------------------------------------------
    def place(self, experts: Sequence[k.ExpertGGML], pin: bool = False) -> List[k.ExpertGGML]:
        """Copy experts into new buffers; each pool thread first-touches the rows it will read (see module doc).
        formhp-swapbw-1026: experts the boot store already placed (``_placed``: read straight into their hugepage-advised
        arena by ``formhp_cpu_store``) come back as they are -- formb22 copied 28 GiB a second time here (~90 s)."""
        if experts and all(getattr(e, "_placed", False) for e in experts):
            return list(experts)
        pin = pin and torch.cuda.is_available()
        placed, cps = [], (k.CopyItem * len(experts))()
        arena = None
        src = _ARENA_SOURCE
        if src is not None and not pin and experts:
            # formhp-peercold-1026: the arena lives in the shared file every rank maps (formhp_peer_cold.ColdShare), so the 3080s
            # stream their share of a prefill window's cold experts out of the SAME bytes over their own links
            sizes = [(e.gu.numel() + 63) // 64 * 64 + (e.down.numel() + 63) // 64 * 64 for e in experts]
            arena = src.alloc(sum(sizes))
            if arena is not None:
                flat, off = torch.frombuffer(arena, dtype=torch.uint8), 0
        if arena is None and self._knobs.get("hugepages") and not pin:
            # one anonymous mapping for the whole batch, advised for 2 MiB pages (THP=madvise on this host): a 2.6 MiB
            # expert is then ~1.3 TLB entries instead of 675 and the HW prefetcher is not restarted at every 4K edge
            sizes = [(e.gu.numel() + 63) // 64 * 64 + (e.down.numel() + 63) // 64 * 64 for e in experts]
            total = (sum(sizes) + (2 << 20) - 1) // (2 << 20) * (2 << 20)
            arena = mmap.mmap(-1, total, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)   # NOT the default MAP_SHARED (= shmem, no THP)
            try:
                arena.madvise(mmap.MADV_HUGEPAGE)
            except (OSError, AttributeError):
                pass
            try:  # formhp-hostmem-1027: FORMHP-HOSTMEM names this mapping's resident bytes (cpu_arena)
                from flliper.srt.formhp_hostmem import register_region

                register_region("cpu_arena", arena, total)
            except Exception:  # noqa: BLE001 -- an instrument never fails the placement
                pass
            flat, off = torch.frombuffer(arena, dtype=torch.uint8), 0
        for i, e in enumerate(experts):
            if arena is not None:
                gu = flat[off : off + e.gu.numel()].view(e.gu.shape)
                off += (e.gu.numel() + 63) // 64 * 64
                dn = flat[off : off + e.down.numel()].view(e.down.shape)
                off += (e.down.numel() + 63) // 64 * 64
            else:
                gu = _gated_pin_if(pin, torch.empty, e.gu.shape, dtype=torch.uint8, what="formhp_cpu_tier.place")
                dn = _gated_pin_if(pin, torch.empty, e.down.shape, dtype=torch.uint8, what="formhp_cpu_tier.place")
            cps[i].dst_gu, cps[i].src_gu = gu.data_ptr(), e.gu.data_ptr()
            cps[i].dst_down, cps[i].src_down = dn.data_ptr(), e.down.data_ptr()
            cps[i].n_embd, cps[i].n_ff = e.n_embd, e.n_ff
            cps[i].fmt = k.fmt_word(e)  # formhp-expfmt-gguf-1030: row geometry of the format
            pe = k.rebind_rows(e, gu, dn)
            pe._arena = arena  # keeps the mapping alive as long as any placed expert lives
            placed.append(pe)
        if k.lib().formhp_group_place(self._h, cps, len(experts)) != 0:
            raise ValueError("geometry not supported by the kernel (columns % 64, <= 16384)")
        return placed

    def copy_rows(self, pairs: Sequence[Tuple[k.ExpertGGML, k.ExpertGGML]]) -> None:
        """formhp-cpuswap-1026: ``(dst, src)`` experts of one geometry -> ``dst``'s bytes become ``src``'s, as ONE parallel
        copy on this tier's pools (``formhp_group_place``: the byte-balanced split of the compute, plain memcpy per slice;
        it takes the pools' run lock and halts a warm-up like every run). The swap cascade's commit writes its CPU rows
        this way at the round boundary instead of one torch copy per row on the scheduler thread (formb63: commit_cpu_rows
        82.6 ms for ~240 rows of job 6). Scales are the caller's."""
        if not pairs:
            return
        cps = (k.CopyItem * len(pairs))()
        for i, (dst, src) in enumerate(pairs):
            if tuple(dst.gu.shape) != tuple(src.gu.shape) or tuple(dst.down.shape) != tuple(src.down.shape):
                raise ValueError(f"copy_rows: geometry {tuple(src.gu.shape)} does not fit {tuple(dst.gu.shape)}")
            for t in (dst.gu, dst.down, src.gu, src.down):
                if not t.is_contiguous() or t.device.type != "cpu":
                    raise ValueError("copy_rows: experts must be contiguous CPU tensors")
            cps[i].dst_gu, cps[i].src_gu = dst.gu.data_ptr(), src.gu.data_ptr()
            cps[i].dst_down, cps[i].src_down = dst.down.data_ptr(), src.down.data_ptr()
            cps[i].n_embd, cps[i].n_ff = dst.n_embd, dst.n_ff
            cps[i].fmt = k.fmt_word(dst)  # formhp-expfmt-gguf-1030
        if k.lib().formhp_group_place(self._h, cps, len(pairs)) != 0:
            raise ValueError("copy_rows: geometry not supported by the kernel (columns % 64, <= 16384)")

    def run(self, calls: Sequence[Tuple[k.ExpertGGML, torch.Tensor]], prompt: bool = False) -> List[torch.Tensor]:
        """Batch of (expert, x[nt, n_embd] fp32) -> list of fp32 [nt, n_embd]. Both phases are split over all active
        pools by bytes; routing weights and the cross-expert sum stay with the caller. ``prompt``: as the experts of a
        prompt (``formhp_tier_run_prompt``), for which a format's own kernel may have a finer arithmetic."""
        if not calls:
            return []
        from flliper.srt.expfmt import counters as _fxc   # formhp-expfmt-1030 4/n: CPU-stage kernel runs of the boot format

        _fxc.count("cpu", None, len(calls))
        items = (k.Item * len(calls))()
        keep, outs = [], []
        for i, (e, x) in enumerate(calls):
            x = x.to(torch.float32).contiguous()
            if x.shape[1] != e.n_embd or x.shape[0] > 64:
                raise ValueError(f"bad activation shape {tuple(x.shape)} for n_embd={e.n_embd}")
            out = torch.empty(x.shape[0], e.n_embd, dtype=torch.float32)
            items[i].gu, items[i].down, items[i].x, items[i].out = e.gu.data_ptr(), e.down.data_ptr(), x.data_ptr(), out.data_ptr()
            items[i].sg, items[i].su, items[i].sd = e.sg, e.su, e.sd
            items[i].n_embd, items[i].n_ff, items[i].nt = e.n_embd, e.n_ff, x.shape[0]
            items[i].pad = k.fmt_word(e)  # formhp-expfmt-gguf-1030: the format word rides in Item.pad
            if prompt and items[i].pad & k.FMT_EXT:
                items[i].pad |= k.FMT_PROMPT
            keep.append(x)
            outs.append(out)
        if k.lib().formhp_group_run(self._h, items, len(calls)) != 0:
            raise ValueError("geometry not supported by the kernel")
        return outs


#: the tiers of this process, for a switch that is turned while they run
_TIERS: "weakref.WeakSet[CpuTier]" = weakref.WeakSet()
ENV_BIG, ENV_ALONG = "FLLIPER_FORMHP_CPU_BIG_PIECES", "FLLIPER_FORMHP_CPU_ALONG_INPUT"


def big_pieces_on() -> bool:
    """cpu-input-1228: large pieces first (formhp_nvfp4_avx2.cpp steal_cut_falling)."""
    from flliper.srt.environ import envs

    return bool(envs.FLLIPER_FORMHP_CPU_BIG_PIECES.get())


def along_input_on() -> bool:
    """cpu-input-1228: a decode round's experts are cut along their input (formhp_nvfp4_avx2.cpp run_along)."""
    from flliper.srt.environ import envs

    return bool(envs.FLLIPER_FORMHP_CPU_ALONG_INPUT.get())


def on_switches(changed: Dict[str, Optional[str]]) -> None:
    """The switch file turned something (formhp_pf2b_switches, its own thread): the tiers follow with their next run."""
    if ENV_BIG not in changed and ENV_ALONG not in changed:
        return
    for t in list(_TIERS):
        if t._h:
            t.set_cuts(falling=big_pieces_on(), along=along_input_on())
    logger.info("FORMHP-CPU-CUTS big_pieces=%d along_input=%d", int(big_pieces_on()), int(along_input_on()))


def _grouped_boot() -> bool:
    from flliper.srt import formhp_expert_format as _ef

    return _ef.current().name == "grouped"


def _q4way_boot() -> bool:
    """formhp-awqway-1031: the boot's group format runs on the NVFP4 way (q4w16 rows, the W4A16 driver)."""
    from flliper.srt import formhp_expert_format as _ef
    from flliper.srt.expfmt.kernel_impl import grouped_cpu as gcpu

    return _ef.current().name == "grouped" and gcpu.q4way_active(_ef.current().descriptor)


def _gguf_boot() -> bool:
    from flliper.srt import formhp_expert_format as _ef

    return _ef.current().name == "gguf"


def _exl3_boot() -> bool:
    from flliper.srt import formhp_expert_format as _ef

    return _ef.current().name == "exl3"


def _gguf_block_values(t: int) -> int:
    from flliper.srt.expfmt.kernel_impl import gguf_cpu as gg

    for bv in (32, 256):
        try:
            if gg.row_bytes(int(t), bv) > 0:
                return bv
        except ValueError:
            continue
    raise ValueError(f"ggml type {t}: no 32- or 256-value block")


def _gguf_rows(t: int, rows: int, cols: int, g: torch.Generator) -> torch.Tensor:
    """Random block rows of ggml type ``t`` whose fp16 scale fields are finite: every block's first two bytes (d of the types that
    lead with it) and last four (d / dmin of the k-quants that end with them) are set to 0.02 -- in any other type those bytes are
    quant / scale codes, any value is valid there. Checked through ggml's own to_float."""
    from flliper.srt.expfmt.kernel_impl import gguf_cpu as gg

    bv = _gguf_block_values(t)
    bb = gg.row_bytes(int(t), bv)
    b = torch.randint(0, 256, (rows, cols // bv, bb), dtype=torch.uint8, generator=g)
    h = torch.full((rows, cols // bv, 1), 0.02, dtype=torch.float16).view(torch.uint8)
    b[..., 0:2] = h
    if bb >= 8:
        b[..., bb - 4:bb - 2] = h
        b[..., bb - 2:bb] = h
    b = b.reshape(rows, -1).contiguous()
    if not bool(torch.isfinite(gg.to_float(int(t), b, cols)).all()):
        raise ValueError(f"ggml type {t}: the synthetic rows decode to a non-finite weight")
    return b


def _gguf_selftest_experts(g: torch.Generator):
    """formhp-ggufpool-1031: one synthetic GGUF expert per distinct (gate, up, down) type triple of the boot (types per layer),
    at a production-like geometry whose dimensions every ggml block divides (2560 x 1024)."""
    from flliper.srt.expfmt.formats import gguf as fg
    from flliper.srt.expfmt.kernel_impl import gguf_cpu as gg

    triples = sorted(set(fg.boot_types().values()))
    if not triples:
        raise ValueError("GGUF boot without a type table (set_boot_checkpoint not called)")
    n_embd, n_ff = 2560, 1024
    out = []
    for tg, tu, td in triples:
        gate, up, down = _gguf_rows(tg, n_ff, n_embd, g), _gguf_rows(tu, n_ff, n_embd, g), _gguf_rows(td, n_embd, n_ff, g)
        gu = torch.cat([gate.reshape(-1), up.reshape(-1)])
        if int(tg) == int(tu):
            gu = gu.view(2 * n_ff, -1)
        out.append(gg.GgufCpuRows(gu.contiguous(), down, int(tg), int(tu), int(td), n_embd, n_ff))
    return out


#: how far a GGUF expert may be from the exact product: int8 activations and ggml's blocks are 1 to 3 % off; one that lacks the activation limit is off by more than its own size
GGUF_BOUND = 0.05
#: ... and from what a card makes of the same input, where the processor rounds the activations as the cards do (ggml's rounding is 0.02 from it)
GGUF_CARD_BOUND = 0.01


def _gguf_beyond_limit(tier: CpuTier, experts: Sequence[Any], lim: float, g: torch.Generator) -> Tuple[bool, str]:
    """gguf-cpu-1229: every expert through the pool against its definition in fp64 (``gguf_cpu.exact_forward``), with inputs so large that gate x and up x go far beyond the model's activation limit. The check beside this one compares
    the pool with the same kernel, on inputs that stay within: an expert computed without the limit would pass it, and be wrong in silence from the first large value on."""
    from flliper.srt.expfmt.kernel_impl import gguf_cpu as gg

    worst, least, card = 0.0, float("inf"), 0.0
    for e in experts:
        x = (torch.randn(2, e.n_embd, generator=g) * 0.6).to(torch.bfloat16).float()
        if lim > 0.0:
            _y, a, b = gg.exact_forward(e, x)
            x = (x * (6.0 * lim / float(min(a.max(), b.max(), -b.min())))).to(torch.bfloat16).float()
        want = gg.exact_forward(e, x, lim)[0]
        far = lambda y: float(((y.double() - want).norm(dim=1) / want.norm(dim=1).clamp_min(1e-30)).max())  # noqa: E731
        got = tier.run([(tier.place([e])[0], x)])[0]
        off = far(got)
        if lim > 0.0:
            least = min(least, far(gg.exact_forward(e, x)[0]))
        if not off <= GGUF_BOUND:
            return False, f"types {e.types}: {off:.2g} from the exact product (bound {GGUF_BOUND:g}){f' with values beyond the activation limit {lim:g}' if lim > 0.0 else ''}"
        worst = max(worst, off)
        if gg.arith_from_env() == gg.ARITH_CARD and all(gg.lib().fgguf_rows_kind(t, gg.ARITH_CARD) == 3 for t in e.types):
            want = gg.card_forward(e, x, lim)
            off = far(got)
            if not off <= GGUF_CARD_BOUND:
                return False, f"types {e.types}: {off:.2g} from what a card makes of the same input (bound {GGUF_CARD_BOUND:g})"
            card = max(card, off)
    if lim > 0.0 and not least > 3 * GGUF_BOUND:
        return False, f"the check of the activation limit {lim:g} says nothing: without it the experts are {least:.2g} off"
    return True, f"within {worst:.1e} of the exact product" + (f" and {card:.1e} of a card's" if card > 0.0 else "") + (f" with values beyond the activation limit {lim:g} ({least:.2g} without it)" if lim > 0.0 else "")


#: gguf-cpu16-1229: a prompt's experts with activations of 15 bits. How far they may be from the exact result: 8 bits (1e-2) would not pass; rows of an expert the start asks with
MARK_FINE, FINE_BOUND, FINE_ROWS = "GGUF-CPU16", 3e-3, (1, 6, 40)


def prompt_selftest(tier: CpuTier, *, seed: int = 37) -> Optional[bool]:
    """At the start, in the pool itself: a made-up expert of every triple of types the boot's layers have, computed as a prompt's, with values beyond the activation limit, against its definition in fp64. Is one not within
    :data:`FINE_BOUND`, prompts go on with the arithmetic of an answer's rounds, and a line says why (a start does not end for it). None = nothing to ask: another format."""
    if int(tier.knobs.get("kernel", k.tier_kernel())) != k.KERNEL_EXT or not _gguf_boot():
        return None
    from flliper.srt.expfmt.kernel_impl import gguf_cpu as gg

    try:
        why = _prompt_not_right(tier, torch.Generator().manual_seed(int(seed)))
    except Exception as exc:  # noqa: BLE001 -- named; the rounds' arithmetic is right, only coarser
        why = f"its question failed ({type(exc).__name__}: {str(exc).strip()[:300]})"
    if why:
        k.lib().formhp_set_ext_prompt(int(gg.arith_from_env()))
        logger.warning("%s NOT IN USE: %s. A prompt's experts in host RAM are computed with 8-bit activations, as in an answer's rounds", MARK_FINE, why)
    return not why


def _prompt_not_right(tier: CpuTier, g: torch.Generator) -> str:
    from flliper.srt.expfmt.entry import current_kind
    from flliper.srt.expfmt.kernel_impl import gguf_cpu as gg

    if gg.prompt_arith() != gg.ARITH_FINE:
        return f"{gg.ENV_PROMPT}={os.environ.get(gg.ENV_PROMPT, '')}" if gg.arith_from_env() == gg.ARITH_CARD else "another arithmetic is asked for (FLLIPER_FORMHP_GGUF_ARITH, FLLIPER_FORMHP_GGUF_CPU_ROUND)"
    lim, wrong = float(current_kind().clamp), ""
    for e in _gguf_selftest_experts(g):
        coarse = sorted({int(t) for t in e.types if int(gg.lib().fgguf_rows_kind(int(t), gg.ARITH_FINE)) != 4})
        if coarse:
            return f"there are no such rows for ggml types {coarse}"
        placed, said, right = tier.place([e])[0], [], True
        for n in FINE_ROWS:
            x = (torch.randn(n, e.n_embd, generator=g) * 0.6).to(torch.bfloat16).float()
            if lim > 0.0:
                _y, a, b = gg.exact_forward(e, x)
                x = (x * (6.0 * lim / float(min(a.max(), b.max(), -b.min())))).to(torch.bfloat16).float()
            want = gg.exact_forward(e, x, lim)[0]
            far = [float((tier.run([(placed, x)], prompt=p)[0].double() - want).norm() / want.norm().clamp_min(1e-30)) for p in (True, False)]
            said.append(f"{n} rows {far[0]:.1e} ({far[1]:.1e} as in a round)")
            right = right and far[0] <= FINE_BOUND
        (logger.info if right else logger.error)("%s %s on the processor, types %s / %d; from the exact result: %s", MARK_FINE, "right" if right else "WRONG", " + ".join(str(t) for t in dict.fromkeys(e.types[:2])), e.types[2],
                                                 ", ".join(said))
        if not right:
            wrong = f"its answers to made-up experts are not within {FINE_BOUND:g} of the exact ones"
    return wrong


def arith_selftest(tier: CpuTier, *, seed: int = 31, tokens: Sequence[int] = (1, 3, 7, 12)) -> Tuple[bool, str]:
    """formhp-cpuw4a16-1029 boot self-test in the REAL path: the tier's pool run (its knobs in force: the stealing split, fuse,
    prefetch, all its threads) on a production-shaped synthetic expert (2560 x 640, one random block per row) against the
    single-thread kernel of the same arithmetic -- bit-equal for every token count (the W4A16 order does not depend on the split).

    formhp-minachist-1029: under kernel 3 (expert format int4g128) the expert is a ggml-i4 one (fp32 group scales in bytes 0..3,
    built through int4_expert_layouts.native_to_ggml_i4, sg = su = sd = 1) -- UE4M3 scale bytes would be no i4 block at all."""
    kern = int(tier.knobs.get("kernel", k.tier_kernel()))
    g = torch.Generator().manual_seed(int(seed))
    n_embd, n_ff = 2560, 640
    if kern == k.KERNEL_EXT and _gguf_boot():
        # formhp-ggufpool-1031 (formb222: "kernel 4 T=1: pool run differs ... max 4.89e+06"): under GGUF the self-test built an NVFP4
        # ExpertGGML (format word 0) -- the pool then fed fp32 records to the NVFP4 Q8 rows (kernel 4 is W*A16) while the reference
        # ran Q8_0: two different arithmetics, not a pool defect. The GGUF test: the boot's own type triples (types per layer) in
        # GgufCpuRows through the pool vs ggml's single-thread driver of the same external kernel (gguf_cpu.expert_forward).
        from flliper.srt.expfmt.kernel_impl import gguf_cpu as gg

        from flliper.srt.expfmt.entry import current_kind

        experts, lim = _gguf_selftest_experts(g), float(current_kind().clamp)
        if float(gg.lib().fgguf_limit()) != lim:
            return False, f"kernel {kern} computes an activation limit of {float(gg.lib().fgguf_limit()):g}, the boot's experts have {lim:g}"
        ok, beyond = _gguf_beyond_limit(tier, experts, lim, g)
        if not ok:
            return False, f"kernel {kern} {beyond}"
        for nt in tokens:
            x = (torch.randn(int(nt), experts[0].n_embd, generator=g) * 0.6).to(torch.bfloat16).float()
            placed = tier.place(experts)
            got = tier.run([(e, x) for e in placed])
            for e, y in zip(experts, got):
                want = gg.expert_forward(e, x)
                if not torch.equal(y.view(torch.int32), want.view(torch.int32)):
                    return False, (f"kernel {kern} T={nt} types {e.types}: pool run differs from the single-thread kernel "
                                   f"(max {float((y - want).abs().max()):.3g})")
        return True, (f"kernel {kern} (ext gguf) pool run bit-equal to the single-thread kernel at T={'/'.join(str(t) for t in tokens)} "
                      f"for types {[e.types for e in experts]}, {beyond}")
    if kern == k.KERNEL_EXT and _exl3_boot():
        # formhp-exl3-1121: the boot's geometry and bit rates in EXL3 rows through the pool vs the single-thread driver of the same row
        # functions (kernel_impl/exl3_cpu.expert_forward) -- bit-equal: a row range computes whole 128-blocks in one fixed order. cpu-input-1228:
        # cut along the input the threads' sums are added in the order they come: within the kernel's own spread (X3_SPREAD).
        # Both ways are held to it: up to eight rows go along the input, twelve in row blocks, as the experts of a prompt with many rows do
        from flliper.srt.expfmt.formats import exl3 as _fx
        from flliper.srt.expfmt.kernel_impl import exl3_cpu as xc

        h, i = _fx.cpu_geometry()
        rates = sorted({_fx.layer_bits(l) for l in _fx.boot_layers()}) or [_fx.layer_bits(None)]
        was, worst, ways = tier.steal_stats()["along_runs"], 0.0, {True: [], False: []}
        for k13, k2 in rates:
            e = xc.synthetic_rows(h, i, k13, k2, g, _fx.boot_codebook())
            for nt in tokens:
                x = (torch.randn(int(nt), h, generator=g) * 0.6).to(torch.bfloat16).float()
                got = tier.run([(tier.place([e])[0], x)])[0]
                want = xc.expert_forward(e, x)
                now = tier.steal_stats()["along_runs"]
                far = float(((got.double() - want.double()).norm(dim=1) / want.double().norm(dim=1).clamp_min(1e-30)).max())
                worst = max(worst, far)
                if not torch.equal(got.view(torch.int32), want.view(torch.int32)) if now == was else not far <= xc.X3_SPREAD:
                    return False, (f"kernel {kern} T={nt} EXL3 K {k13}/{k2}: pool run differs from the single-thread kernel "
                                   f"(max {float((got - want).abs().max()):.3g}, {far:.1e} of a row)")
                if nt not in ways[now != was]:
                    ways[now != was].append(nt)
                was = now
        at = lambda ts: "/".join(str(t) for t in ts)  # noqa: E731
        said = [f"within {worst:.1e} of the single-thread kernel at T={at(ways[True])} (cut along the input, bound {xc.X3_SPREAD:.0e})"] * bool(ways[True])
        said += [f"bit-equal to the single-thread kernel at T={at(ways[False])} (row blocks)"] * bool(ways[False])
        return True, f"kernel {kern} (ext exl3) pool run {', '.join(said)} for K {rates}"
    if kern == k.KERNEL_W4A16_I4:
        e = k.synthetic_i4_expert(n_embd, n_ff, g)
    elif kern == k.KERNEL_W4A16 and _grouped_boot() and _q4way_boot():
        # formhp-awqway-1031: the group format's q4w16 rows (the NVFP4 way) through the pool vs the single-thread W4A16 driver
        from flliper.srt import formhp_expert_format as _ef
        from flliper.srt.expfmt.kernel_impl import grouped_cpu as gcpu

        d = _ef.current().descriptor
        e = gcpu.q4_cpu_rows(d, *(gcpu.synthetic_record(d, r, c, g) for r, c in ((n_ff, n_embd), (n_ff, n_embd), (n_embd, n_ff))))
    elif kern == k.KERNEL_EXT and _grouped_boot():   # formhp-expfmt-more-1030: the boot's group descriptor in grouped-blk rows
        from flliper.srt import formhp_expert_format as _ef
        from flliper.srt.expfmt.kernel_impl import grouped_cpu as gcpu

        d = _ef.current().descriptor
        if _ef.current_kind().gated:
            e = gcpu.cpu_rows(d, *(gcpu.synthetic_record(d, r, c, g) for r, c in ((n_ff, n_embd), (n_ff, n_embd), (n_embd, n_ff))))
        else:   # nemochonk-1219 (e1): the boot's ONE-MATRIX kind -- the up rows alone (format word FMT_WORD_1) through the pool
            e = gcpu.cpu_rows(d, None, *(gcpu.synthetic_record(d, r, c, g) for r, c in ((n_ff, n_embd), (n_embd, n_ff))))
    else:
        gu = torch.randint(0, 256, (2 * n_ff, n_embd // 64, 36), dtype=torch.uint8, generator=g)
        dn = torch.randint(0, 256, (n_embd, n_ff // 64, 36), dtype=torch.uint8, generator=g)
        for t in (gu, dn):
            t[..., :4] = torch.randint(40, 72, t[..., :4].shape, dtype=torch.uint8, generator=g)
        e = k.ExpertGGML(gu.contiguous(), dn.contiguous(), 0.011, 0.017, 0.023)
    for nt in tokens:
        x = (torch.randn(int(nt), n_embd, generator=g) * 0.6).to(torch.bfloat16).float()
        got = tier.run([(e, x)])[0]
        if kern == k.KERNEL_EXT and _grouped_boot():   # the single-thread reference of the external rows: the grouped standalone build
            from flliper.srt.expfmt.kernel_impl import grouped_cpu as gcpu

            want = gcpu.expert_forward(e, x)
        else:
            want = k.expert_forward_single(e, x, kern)
        if not torch.equal(got.view(torch.int32), want.view(torch.int32)):
            return False, f"kernel {kern} T={nt}: pool run differs from the single-thread kernel (max {float((got - want).abs().max()):.3g})"
    name = {k.KERNEL_W4A16: "w4a16", k.KERNEL_W4A16_I4: "w4a16_i4", k.KERNEL_EXT: "ext"}.get(kern, "q8_0")
    return True, (f"kernel {kern} ({name}) pool run bit-equal to the single-thread kernel "
                  f"at T={'/'.join(str(t) for t in tokens)}")


def measure_stream_bandwidth(
    tier: CpuTier, expert: k.ExpertGGML, copies: int = 160, rounds: int = 3, nt: int = 1, seed: int = 0
) -> Tuple[float, float]:
    """(bytes/s, seconds per expert-layer) streaming ``copies`` distinct placed copies of one expert (> L3, so DRAM),
    best of ``rounds``. Host RAM: copies * expert bytes (160 x 2.64 MiB = 422 MiB)."""
    placed = tier.place([expert] * copies)
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(nt, expert.n_embd, generator=g)
    best = float("inf")
    for _ in range(rounds):
        t0 = time.perf_counter()
        for e in placed:
            tier.run([(e, x)])
        best = min(best, time.perf_counter() - t0)
    per = best / copies
    return expert.nbytes() / per, per
