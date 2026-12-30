# SPDX-License-Identifier: Apache-2.0
"""formhp-plancpp-1027: the Form B swap cascade's per-layer plan (``plan_lfu_layer``) in C++ (csrc/formhp_plan.cpp).

Why. py-spy of formb124 TP0 (27.10., 25 s, GIL holders): 40 % of the scheduler thread's samples were the swap PLAN
(plan_programs -> plan_lfu -> plan_lfu_layer / take / ladder_pairs), run at every idle round boundary inside the
pre-replay stretch where the card waits for the host (FORMHP-DSTEP cpu_ms 38-60 per bs6 round). The per-layer rule is
Basalt's adaptation (MIT, rank_swaps / PeerExperts::adapt) -- pure over (usage, tier row) -- so it moves to C++ whole and
bit-exact; the cross-layer ordering, caps and program building stay in Python for now (next step).

Build/load like formhp_cpu_nvfp4_avx2 (g++ once per source hash, ctypes, no torch headers). ``FLLIPER_FORMHP_PLAN_CPP``
(default on; 0 = the Python rule): any build/load failure is named once and the Python rule runs.
"""

from __future__ import annotations

import ctypes
import hashlib
import logging
import os
import shutil
import subprocess
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from flliper.srt import formhp_cpu_lib_cache as _libs

import numpy as np

logger = logging.getLogger(__name__)

_MOE_DIR = os.path.dirname(os.path.abspath(__file__))
CSRC = os.path.join(_MOE_DIR, "csrc", "formhp_plan.cpp")
CXXFLAGS = ["-O2", "-std=c++17", "-shared", "-fPIC"]
_LIB: Optional[ctypes.CDLL] = None
_BROKEN: Optional[str] = None


class PlanItem(ctypes.Structure):
    """Mirror of ``struct PlanItem`` in csrc/formhp_plan.cpp (checked against formhp_plan_item_size())."""

    _fields_ = [("kind", ctypes.c_int32), ("c", ctypes.c_int32), ("v", ctypes.c_int32), ("cf", ctypes.c_int32),
                ("vf", ctypes.c_int32), ("w", ctypes.c_int32), ("t", ctypes.c_int32), ("pad", ctypes.c_int32),
                ("gain", ctypes.c_double), ("gain2", ctypes.c_double)]


def build_library(force: bool = False) -> str:
    cxx = os.environ.get("CXX") or shutil.which("g++")
    if cxx is None:
        raise RuntimeError("g++ not found")
    with open(CSRC, "rb") as f:
        src = f.read()
    tag = hashlib.sha256(src + " ".join(CXXFLAGS).encode()).hexdigest()[:16]
    so = os.path.join(_libs.lib_dir(cxx), f"libformhp_plan_{tag}.so")
    if not _libs.ready(so, force):
        tmp = so + f".{os.getpid()}.tmp"
        subprocess.run([cxx, *CXXFLAGS, CSRC, "-o", tmp], check=True, capture_output=True, text=True)
        _libs.publish(tmp, so)
    return so


def lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is not None:
        return _LIB
    L = _libs.load(build_library)
    vp, ci, cd = ctypes.c_void_p, ctypes.c_int, ctypes.c_double
    L.formhp_plan_item_size.restype = ci
    assert L.formhp_plan_item_size() == ctypes.sizeof(PlanItem), "PlanItem ABI drift"
    L.formhp_plan_lfu_layer.restype = ci
    # u, tier_row, E, tier_class, n_tc, allowed, keep, touched, peers, n_peers, bw, load, rev_up, rev_dn, boost,
    # gap_boost, gap, margin, umin, step, out, out_cap, counters
    L.formhp_plan_lfu_layer.argtypes = [vp, vp, ci, vp, ci, ci, vp, vp, vp, ci, vp, vp, vp, vp, ci, cd, cd, cd, cd,
                                        ci, vp, ci, vp]
    # L, busy, U, TR, E, tier_class, n_tc, allowed, KEEP, TOUCHED, peer_tiers, n_pt, bw_pt, LOADP, REV_UP, REV_DN, boost, gap_boost, gap,
    # margin, umin, step, out, out_cap, counters, margin_tier (formhp-v100-bpfix-1106; NULL = the scalar margin), n_mt
    L.formhp_plan_lfu_layers.restype = ci
    L.formhp_plan_lfu_layers.argtypes = [ci, vp, vp, vp, ci, vp, ci, ci, vp, vp, vp, ci, vp, vp, vp, vp, ci, cd, cd, cd, cd, ci,
                                         vp, ci, vp, vp, ci]
    # formhp-obscpp-1028: L, n, E, R, tiers(u8), K, heat, block, since_move, heat_fresh, heat_fresh_dec, fac, tl
    L.formhp_observe_rows.restype = None
    L.formhp_observe_rows.argtypes = [ci, ci, ci, vp, vp, ci, vp, vp, vp, vp, vp, vp, vp]
    _LIB = L
    return L


def enabled() -> bool:
    """The switch is on and the library loads (built once; a failure is named once and the Python rule runs)."""
    global _BROKEN
    try:
        from flliper.srt.environ import envs

        if not bool(envs.FLLIPER_FORMHP_PLAN_CPP.get()):
            return False
    except Exception:  # noqa: BLE001
        pass
    if _BROKEN is not None:
        return False
    try:
        lib()
        return True
    except Exception as exc:  # noqa: BLE001 -- the Python rule is exact; C++ is the fast path
        _BROKEN = f"{type(exc).__name__}: {exc}"
        logger.warning("FORMHP-PLAN-CPP OFF: %s -- the Python plan rule runs (named once)", _BROKEN)
        return False


_STEP = {"all": 0, "host": 1, "peers": 2}


def step_code(step: Any) -> int:
    """formhp-peertier-1110: the C++ ``step``: 0 all / 1 host / 2 peers as before; ``("pp", k)`` or ``"pp:k"`` = ONLY the partner<->partner exchange of the pair of classes
    (k, k+1) -> 16 + k."""
    if isinstance(step, str) and step.startswith("pp:"):
        step = ("pp", int(step[3:]))
    if isinstance(step, tuple):
        return 16 + int(step[1])
    return _STEP[step]


def allowed_bits(class_pairs: Sequence[Tuple[int, int]], tier_class: Sequence[int]) -> int:
    """formhp-peertier-1110: the C++ ``allowed`` mask of ``class_pairs`` in the table ``tier_class`` -- 1 = (0, 1), 2 = (0, cpu class), 4 = (last partner class, cpu class),
    8 = any partner<->partner boundary (k, k+1). In the v2 table (partners class 1, CPU 2) this is the old mask bit for bit."""
    from flliper.srt.layers.moe.expert_heat_migration import cpu_class, peer_classes

    allowed = {(int(a), int(b)) for a, b in class_pairs}
    cc = cpu_class(tier_class)
    pcs = peer_classes(tier_class)
    last = pcs[-1] if pcs else 1
    pp = any(a >= 1 and b == a + 1 and b <= last for a, b in allowed)
    return ((1 if (0, 1) in allowed else 0) | (2 if (0, cc) in allowed else 0) | (4 if (last, cc) in allowed else 0) | (8 if pp else 0))


def last_class_tiers(tier_class: Sequence[int], tiers: Sequence[int]) -> Tuple[int, ...]:
    """formhp-peertier-1110: ``tiers`` restricted to those of the LAST partner class (all of them in the v2 table, where every swapping partner is class 1)."""
    from flliper.srt.layers.moe.expert_heat_migration import peer_classes

    pcs = peer_classes(tier_class)
    last = pcs[-1] if pcs else 1
    tc = [int(c) for c in tier_class]
    return tuple(int(t) for t in tiers if 0 <= int(t) < len(tc) and tc[int(t)] == last)


def partner_tiers_of(tier_class: Sequence[int]) -> Tuple[int, ...]:
    """formhp-v100-1106: the partner tiers the batched plan walks -- every partner code (formhp_placement.peer_seat) whose class is the swapping partner class 1, in seat
    order: (1, 2) for the v2 table (0, 1, 1, 2); a partner of another class (a static card) is left out.
    formhp-peertier-1110: with several partner classes (5090 0, 3080 1, v100a 2, v100b 3, CPU 4) the tiers of the LAST partner class -- the CPU's neighbour, the 'peers' step's
    victims (in the v2 table class 1 is the last: every swapping partner, as before)."""
    from flliper.srt.formhp_placement import peer_seat
    from flliper.srt.layers.moe.expert_heat_migration import peer_classes

    tc = [int(c) for c in tier_class]
    pcs = peer_classes(tc)
    last = pcs[-1] if pcs else 1
    return tuple(sorted((t for t, c in enumerate(tc) if c == last and peer_seat(t) is not None), key=lambda t: int(peer_seat(t))))


def margin_by_tier(tier_class: Sequence[int], margin: float, margin_scale: Optional[Mapping[int, float]],
                   margin_abs: Optional[Mapping[int, float]] = None) -> Optional[np.ndarray]:
    """formhp-v100-bpfix-1106: the host step's peer margin per tier code, exactly as ``plan_lfu_layer`` builds ``mar`` per expert --
    ``margin`` on class 1, 0.0 elsewhere, then ``margin * float(f)`` on every tier of ``margin_scale`` (same Python float products, so
    the C++ ``u - margin_tier[tier]`` is bit for bit ``u - mar``). formhp-tiercost-class-1107: ``margin_abs`` = a tier's OWN margin (the host_peer
    gap of its card class minus the host_cpu gap), applied after the scale, replacing it for that tier. None when both are None / empty
    (the scalar rule)."""
    if not margin_scale and not margin_abs:
        return None
    tc = [int(c) for c in tier_class]
    mt = np.asarray([float(margin) if c == 1 else 0.0 for c in tc], dtype=np.float64)
    for t_, f_ in (margin_scale or {}).items():
        if 0 <= int(t_) < mt.size:
            mt[int(t_)] = float(margin) * float(f_)
    for t_, m_ in (margin_abs or {}).items():
        if 0 <= int(t_) < mt.size:
            mt[int(t_)] = float(m_)
    return np.ascontiguousarray(mt)


def plan_lfu_layer_cpp(
    usage: np.ndarray,
    tier_row: Sequence[int],
    settings: Any,
    *,
    tier_class: Sequence[int],
    class_pairs: Sequence[Tuple[int, int]],
    pinned: Optional[frozenset] = None,
    reversing: Optional[Callable[[int, int], bool]] = None,
    rev_dn: Optional[np.ndarray] = None,
    rev_up: Optional[np.ndarray] = None,
    gap_boost: float = 1.0,
    gated: Optional[Dict[str, int]] = None,
    peer_tiers: Sequence[int] = (1, 2),
    peer_bw: Optional[Mapping[int, float]] = None,
    step: str = "all",
    exclude: Optional[Any] = None,
) -> List[Any]:
    """``formhp_swap_cascade.plan_lfu_layer`` with the same arguments and the same result objects, run in C++.
    ``reversing`` may be given as arrays (``rev_dn`` / ``rev_up``: ``reversing(e, -1)`` / ``reversing(e, +1)``) -- the
    executor computes them vectorised; a callable is evaluated per expert here."""
    from flliper.srt.layers.moe.expert_heat_migration import TieredSwap
    from flliper.srt.layers.moe.formhp_swap_cascade import SwapChain

    u = np.ascontiguousarray(np.asarray(usage, dtype=np.float64).reshape(-1))
    E = int(u.size)
    tr = np.ascontiguousarray(np.asarray(tier_row).astype(np.int64).reshape(-1))
    tc = np.ascontiguousarray(np.asarray(tier_class, dtype=np.int64))
    abits = allowed_bits(class_pairs, tier_class)
    keep = np.ones(E, dtype=np.uint8)
    if pinned:
        keep[np.asarray(sorted(pinned), dtype=np.int64)] = 0
    touched = np.zeros(E, dtype=np.uint8)
    if exclude is not None:
        ex = np.asarray(sorted(exclude) if isinstance(exclude, (set, frozenset)) else exclude)
        if ex.dtype == bool:
            touched |= ex.reshape(-1)[:E].astype(np.uint8)
        elif ex.size:
            touched[ex.astype(np.int64)] = 1
    peers = np.asarray([int(t) for t in last_class_tiers(tier_class, peer_tiers) if np.any(tr == int(t))], dtype=np.int64)
    bw = np.asarray([max(float((peer_bw or {}).get(int(t), 1.0)), 1e-12) for t in peers], dtype=np.float64)
    load = np.asarray([float(u[tr == int(t)].sum()) for t in peers], dtype=np.float64)  # numpy sum, as the Python rule
    boost = bool(gap_boost > 1.0 and (reversing is not None or rev_dn is not None))
    if boost and rev_dn is None:
        rev_dn = np.fromiter((bool(reversing(e, -1)) for e in range(E)), dtype=np.uint8, count=E)
        rev_up = np.fromiter((bool(reversing(e, +1)) for e in range(E)), dtype=np.uint8, count=E)
    rdn = np.ascontiguousarray(rev_dn if rev_dn is not None else np.zeros(E), dtype=np.uint8)
    rup = np.ascontiguousarray(rev_up if rev_up is not None else np.zeros(E), dtype=np.uint8)
    cap = E + 8
    out = (PlanItem * cap)()
    counters = np.zeros(3, dtype=np.int64)
    p = lambda a: a.ctypes.data_as(ctypes.c_void_p)  # noqa: E731
    n = lib().formhp_plan_lfu_layer(
        p(u), p(tr), E, p(tc), int(tc.size), abits, p(keep), p(touched), p(peers), int(peers.size), p(bw), p(load),
        p(rup), p(rdn), int(boost), float(gap_boost), float(settings.min_gap), float(settings.peer_margin),
        float(settings.min_usage), step_code(step), out, cap, p(counters))
    if n < 0:
        raise RuntimeError("formhp_plan_lfu_layer: output capacity exceeded")
    g = gated if gated is not None else {}
    for k, cnt in zip(("gap", "pingpong", "chain"), counters.tolist()):
        if cnt:
            g[k] = g.get(k, 0) + int(cnt)
    res: List[Any] = []
    for i in range(n):
        it = out[i]
        h0 = TieredSwap(promote=int(it.c), demote=int(it.v), promote_from=int(it.cf), demote_from=int(it.vf),
                        gain=float(it.gain))
        if it.kind == 1:
            h1 = TieredSwap(promote=int(it.v), demote=int(it.w), promote_from=3, demote_from=int(it.t),
                            gain=float(it.gain2))
            res.append(SwapChain((h0, h1), float(it.gain)))
        else:
            res.append(h0)
    return res


class PlanBatch:
    """formhp-plancpp-1027 (2/2): the items of every busy layer from ONE C++ call, as arrays; ``item(i)`` builds the
    ``TieredSwap`` / ``SwapChain`` of item i only when the executor takes it (most candidates are never taken)."""

    __slots__ = ("raw", "n", "layer", "gain", "promote", "_cache", "_arr", "cpp_ms")

    def __init__(self, raw: Any, n: int) -> None:
        self.raw, self.n = raw, int(n)
        arr = np.ctypeslib.as_array(raw, shape=(len(raw),))[: self.n] if self.n else None
        self._arr = arr
        if arr is not None:
            self.layer = arr["pad"].astype(np.int64)
            self.gain = arr["gain"].astype(np.float64)
            self.promote = arr["c"].astype(np.int64)
        else:
            self.layer = np.zeros(0, np.int64)
            self.gain = np.zeros(0, np.float64)
            self.promote = np.zeros(0, np.int64)
        self._cache: Dict[int, Any] = {}
        self.cpp_ms = 0.0  # formhp-v100-bpfix-1106: the library call's wall ms (the GIL is released for it)

    def fields(self) -> Tuple[List[int], List[int], List[int], List[int], List[int]]:
        """formhp-schedcpu-1028: ``(kind, c, v, w, vf)`` of every item as Python int lists (one numpy ``tolist`` per field)
        -- the executor's take loop reads its reject tests from these instead of one ctypes struct per candidate (formb141
        py-spy TP0: ``take_fast`` 5.3 % of the scheduler thread, 10k candidates per 48 x 512 plan, ~300 taken)."""
        a = self._arr
        if a is None:
            return [], [], [], [], []
        return (a["kind"].tolist(), a["c"].tolist(), a["v"].tolist(), a["w"].tolist(), a["vf"].tolist())

    def order(self) -> np.ndarray:
        """Best gain first, then layer, then promoted expert -- the Python rule's ``(-gain, layer, promote)`` sort."""
        return np.lexsort((self.promote, self.layer, -self.gain))

    def item(self, i: int) -> Any:
        it = self._cache.get(i)
        if it is not None:
            return it
        from flliper.srt.layers.moe.expert_heat_migration import TieredSwap
        from flliper.srt.layers.moe.formhp_swap_cascade import SwapChain

        r = self.raw[i]
        h0 = TieredSwap(promote=int(r.c), demote=int(r.v), promote_from=int(r.cf), demote_from=int(r.vf),
                        gain=float(r.gain))
        if r.kind == 1:
            h1 = TieredSwap(promote=int(r.v), demote=int(r.w), promote_from=3, demote_from=int(r.t), gain=float(r.gain2))
            it = SwapChain((h0, h1), float(r.gain))
        else:
            it = h0
        self._cache[i] = it
        return it


def plan_layers_cpp(H: np.ndarray, rows: np.ndarray, settings: Any, *, busy: np.ndarray, keep: np.ndarray,
                    touched: np.ndarray, rev_up: np.ndarray, rev_dn: np.ndarray, tier_class: Sequence[int],
                    class_pairs: Sequence[Tuple[int, int]], gap_boost: float, gated: Optional[Dict[str, int]],
                    peer_bw: Optional[Mapping[int, float]], step: str,
                    margin_scale: Optional[Mapping[int, float]] = None,
                    margin_abs: Optional[Mapping[int, float]] = None) -> PlanBatch:
    """Every busy layer's ``plan_lfu_layer`` (step host or peers) in one C++ call. ``H``/``rows``/``keep``/``touched``/
    ``rev_*`` are [L, E]; ``busy`` [L]. Bit-exact to calling ``plan_lfu_layer`` per busy layer in layer order.

    formhp-v100-bpfix-1106: ``margin_scale`` = ``plan_lfu_layer(margin_scale=)`` (the S7 per-partner margin x relative link rate of the
    external V100 seats) -- handed over as the host step's margin per tier code (:func:`margin_by_tier`); None / empty = the scalar
    margin as before. Before, a swapping partner beyond tiers 1 / 2 kept the whole plan on the Python rule (230v5i: 61 ms per plan on
    the scheduler thread with the GIL held, at every idle round boundary)."""
    L, E = int(H.shape[0]), int(H.shape[1])
    U = np.ascontiguousarray(H, dtype=np.float64)
    TR = np.ascontiguousarray(rows, dtype=np.int64)
    tc = np.ascontiguousarray(np.asarray(tier_class, dtype=np.int64))
    abits = allowed_bits(class_pairs, tier_class)
    pts = partner_tiers_of(tier_class)
    ptv = np.ascontiguousarray(np.asarray(pts if pts else (0,), dtype=np.int64))
    bw2 = np.asarray([max(float((peer_bw or {}).get(t, 1.0)), 1e-12) for t in pts] or [1.0], dtype=np.float64)
    load2 = np.zeros((L, max(1, len(pts))), dtype=np.float64)
    for l in np.nonzero(busy)[0].tolist():  # numpy sums per tier, as the Python rule (pairwise summation order)
        for j, t in enumerate(pts):
            m = TR[l] == t
            if m.any():
                load2[l, j] = float(U[l][m].sum())
    boost = bool(gap_boost > 1.0)
    cap = int(np.count_nonzero(busy)) * (E + 8) + 8
    out = (PlanItem * cap)()
    counters = np.zeros(3, dtype=np.int64)
    p = lambda a: a.ctypes.data_as(ctypes.c_void_p)  # noqa: E731
    bz = np.ascontiguousarray(busy, dtype=np.uint8)
    kp = np.ascontiguousarray(keep, dtype=np.uint8)
    tu = np.ascontiguousarray(touched, dtype=np.uint8)
    ru = np.ascontiguousarray(rev_up, dtype=np.uint8)
    rd = np.ascontiguousarray(rev_dn, dtype=np.uint8)
    mt = margin_by_tier(tier_class, float(settings.peer_margin), margin_scale, margin_abs)
    t_cpp = time.perf_counter()
    n = lib().formhp_plan_lfu_layers(
        L, p(bz), p(U), p(TR), E, p(tc), int(tc.size), abits, p(kp), p(tu), p(ptv), len(pts), p(bw2), p(load2), p(ru), p(rd), int(boost),
        float(gap_boost), float(settings.min_gap), float(settings.peer_margin), float(settings.min_usage), step_code(step),
        out, cap, p(counters), (p(mt) if mt is not None else None), (int(mt.size) if mt is not None else 0))
    if n < 0:
        raise RuntimeError("formhp_plan_lfu_layers: output capacity exceeded")
    g = gated if gated is not None else {}
    cpp_ms = (time.perf_counter() - t_cpp) * 1e3
    for k, cnt in zip(("gap", "pingpong", "chain"), counters.tolist()):
        if cnt:
            g[k] = g.get(k, 0) + int(cnt)
    b = PlanBatch(out, n)
    b.cpp_ms = cpp_ms
    return b
