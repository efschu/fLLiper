# SPDX-License-Identifier: Apache-2.0
"""FORMHP-GRAPHCLOCK host split (formhp-moewin-1029, commit 1): where ``host_tier`` of the captured verify window goes.

Why. formb178d (FORMHP-GRAPHCLOCK): ``host_tier_ms`` 11.03 at bs6 (230 us per layer) / 5.01 at bs1 (104 us per layer). ``host_tier`` is ONE
term, ``X.WAIT_ENTER - D.REQ_STORED`` (the put / door kernels' %globaltimer stamps), and holds four things the 5090 does while the peers and
the CPU compute: the shared expert (late order, formhp_graph_window.py "shared"), the host tier's Marlin chain (align, workspace memset,
GEMM1, silu, zero, GEMM2, sum-reduce), the fp32 cast + add with the shared expert, and the zero-copy CPU share (ZC). A lever on the Marlin
chain's ~10 trivial graph nodes (~3.7 us each) cannot be priced without the split.

What it stamps. Three %globaltimer stamps per STAMPED layer, written by a one-thread Triton kernel into a VRAM table ``[L, 4] int64``:
slot 0 after the shared expert, slot 1 after the host Marlin call, slot 2 after the cast + add (the ZC share runs after slot 2 and ends
at the exchange wait kernel's ``WAIT_ENTER`` stamp). The stamps exist only in the CAPTURED graph (the window launches them only while a
capture runs; warm-up and eager windows launch nothing) and only in every ``stride``-th layer (default 8: layers 4, 12, .., 44 of 48 =
6 layers x 3 nodes = 18 graph nodes of ~2 us per replay, the cost class of the DENSECLOCK-FINE marks). The table is copied with the
GRAPHCLOCK trace tables (same async copy point, same sampled replays) and read by ``hostsplit_from_trace``:

* per stamped layer, with ``S`` = the end of the window's request stores (``D.REQ_STORED``; the fused put+door launch: its end) and
  ``W`` = ``X.WAIT_ENTER``: ``shared = h0 - S``, ``marlin = h1 - h0``, ``add = h2 - h1``, ``zc = W - h2`` (serial order); with the shared
  expert on a side stream (``side``, commit 2) ``shared = h0 - S`` overlaps ``marlin = h1 - S``, and ``add = h2 - h1`` holds the join;
* the four sums over the stamped layers are scaled to the replay's exact ``host_tier`` (all layers): ``host_x = host_tier * x / (W - S
  summed over the stamped layers)`` -- in the serial order the four parts add up to ``host_tier``; in the side order ``marlin + add + zc``
  do and ``shared`` is the overlapped side-stream time.

With the one-call host tier (``MarlinTierExperts.call_add``, FORMHP-MOE-LEAN, commit 2) slot 1 is stamped right after GEMM2, so ``marlin``
is align + GEMM1 + silu + GEMM2 and ``add`` is the epilog (masked sum-reduce + fp32 widen + shared add; on the old chain: sum-reduce +
widen + add) plus, in the side order, the wait for the side-stream shared expert. Where the window's tail adds the shared expert
(FORMHP-TAIL-SHARED, v100-1224) ``add`` is no more than a stamp's own launch and the wait for the side stream lies in ``zc``.

Switch: ``FLLIPER_FORMHP_HOSTSPLIT_CLOCK`` (default on; off = no table, no stamp node, the GRAPHCLOCK line without the four fields),
``FLLIPER_FORMHP_HOSTSPLIT_STRIDE`` (default 8; 1 = every layer). Bit-identical by construction: the stamp kernel writes only its table.

Fremdprojekte: none adopted -- the stamp is the in-tree %globaltimer pattern of the door / exchange kernels (formhp_door_protocol.h trace
slots) and of FORMHP-HCCLOCK (``hc_read_fused._hc_now``); Nsight Systems / CUPTI cannot run inside a serving boot (see formhp_graphclock).
"""

from __future__ import annotations

import os
import time
from typing import Any, Dict, Optional, Sequence

import torch

from flliper.srt.formhp_window_fork import BEGUN_NS

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # noqa: BLE001 -- CPU-only images: the CPU stand-in below
    _HAS_TRITON = False

__all__ = ["SLOTS", "SHARED_END", "MARLIN_END", "ADD_END", "SEQ", "HOST_TERMS", "HostSplit", "hostsplit_from_env", "hostsplit_from_trace",
           "launch_stamp", "stamped_layers"]

SLOTS = 4
SHARED_END, MARLIN_END, ADD_END = 0, 1, 2
#: slot 3 of row 0: the interpreter's sequence counter (no %globaltimer under TRITON_INTERPRET); unused on a card
SEQ = 3
#: the GRAPHCLOCK fields, in the order the commission names them (host_<term>_ms)
HOST_TERMS = ("marlin", "zc", "shared", "add")


if _HAS_TRITON:

    # formhp-p2b-1107 (review R2, lesson of 230v6a): OFF / SEQ_OFF are plain ints; Triton would compile a SEPARATE variant for an argument divisible by 16 (and one
    # for 1), and only the warm-up's offset was compiled before the capture -- the chain's slots 0 / 16 / 32 / 48 would JIT INSIDE the verify recording. One variant:
    @triton.jit(do_not_specialize=["OFF", "SEQ_OFF"])
    def _stamp_kernel(P, OFF, SEQ_OFF, GT: tl.constexpr):
        # one thread, one VRAM store: %globaltimer (ns) on the card; the interpreter has no timer -> a sequence number (order only)
        if GT:
            t = tl.extra.cuda.globaltimer().to(tl.int64)
        else:
            t = tl.atomic_add(P + SEQ_OFF, 1).to(tl.int64) + 1
        tl.store(P + OFF, t)


def _interpreting() -> bool:
    return os.environ.get("TRITON_INTERPRET", "0") == "1"


def launch_stamp(trace: torch.Tensor, off: int, *, gt: Optional[bool] = None) -> None:
    """One stamp kernel launch writing ``trace.view(-1)[off]`` (a graph node under capture). ``gt`` None = %globaltimer unless the
    interpreter runs."""
    if gt is None:
        gt = not _interpreting()
    _stamp_kernel[(1,)](trace, int(off), SEQ, GT=bool(gt))


def stamped_layers(layers: int, stride: int) -> Sequence[int]:
    """Layers that carry the three stamps: every ``stride``-th, offset by ``stride // 2`` (layer 0 carries the first window's head effects)."""
    s = max(1, int(stride))
    off = s // 2 if s > 1 else 0
    return tuple(range(off, int(layers), s))


class HostSplit:
    """Owner of the host-split stamp table. ``device`` cpu = tests (a ``perf_counter_ns`` stand-in written in a kernel scope)."""

    def __init__(self, layers: int, device: Any, *, stride: int = 8):
        self.layers = int(layers)
        self.device = torch.device(device)
        self.stride = max(1, int(stride))
        self.layer_set = frozenset(stamped_layers(self.layers, self.stride))
        self.trace = torch.zeros((self.layers, SLOTS), dtype=torch.int64, device=self.device)
        #: set by the window that stamps: True = the shared expert ran on a side stream (commit 2), the split reads the side order
        self.side = False
        self.stamps_launched = 0
        if self.trace.is_cuda and _HAS_TRITON:
            # the window launches stamps ONLY inside the capture: compile + load the kernel now (a first Triton launch inside a capture
            # would JIT and load a module mid-capture); the warm stamp lands in the unused slot SEQ of row 0
            launch_stamp(self.trace, SEQ)

    def stamped(self, layer: int) -> bool:
        return int(layer) in self.layer_set

    def stamp(self, layer: int, slot: int) -> None:
        if int(layer) not in self.layer_set:
            return
        off = int(layer) * SLOTS + int(slot)
        if self.trace.is_cuda and _HAS_TRITON:
            launch_stamp(self.trace, off)
        else:
            from flliper.srt.formhp_graph_guard import kernel_scope

            with kernel_scope():  # device code on a card: the stand-in is not a host read of the window
                self.trace.view(-1)[off] = time.perf_counter_ns()
        self.stamps_launched += 1


def hostsplit_from_env(layers: int, device: Any) -> Optional[HostSplit]:
    try:
        from flliper.srt.environ import envs

        if not bool(envs.FLLIPER_FORMHP_HOSTSPLIT_CLOCK.get()):
            return None
        stride = int(envs.FLLIPER_FORMHP_HOSTSPLIT_STRIDE.get())
    except Exception:  # noqa: BLE001 -- default ON (formhp-moewin-1029)
        stride = 8
    if stride <= 0:
        return None
    from flliper.srt import formhp_window_fork as _fork

    if _fork.two_sets():
        stride = 1   # nemochonk-1223: both orders are recorded to be compared -- every window's mixer, experts and overlap (two more stamps a window, in both orders)
    return HostSplit(layers, device, stride=stride)


def hostsplit_from_trace(xchg: Any, door: Any, host: Any, layers: int, stamped: Sequence[int], host_tier_ns: float, *,
                         put_door_fused: bool = False, side: bool = False) -> Optional[Dict[str, float]]:
    """The four host terms (ns, scaled to ``host_tier_ns`` of the replay) from the three stamp tables, or ``None`` when a stamped layer is
    torn / out of order (a zero stamp or a stamp of another replay) or no layer is stamped."""
    X = xchg.tolist() if hasattr(xchg, "tolist") else xchg
    D = door.tolist() if hasattr(door, "tolist") else door
    Hs = host.tolist() if hasattr(host, "tolist") else host
    acc = dict.fromkeys(HOST_TERMS, 0)
    tot = 0
    n = 0
    for l in stamped:
        if not 0 <= l < layers or l >= len(X) or l >= len(D) or l >= len(Hs):
            return None
        x, d, hh = X[l], D[l], Hs[l]
        if put_door_fused:
            s = max(int(x[1]), int(d[1]))
        else:
            s = int(d[1])
        w = int(x[2])
        h0, h1, h2 = int(hh[SHARED_END]), int(hh[MARLIN_END]), int(hh[ADD_END])
        if min(s, w, h0, h1, h2) <= 0:
            return None
        if side:
            if not (s <= h1 <= h2 <= w and s - BEGUN_NS <= h0 <= h2):
                return None
            sh, ma = max(0, h0 - s), h1 - s         # (ds41-1229: what began in front of the router may be through before the request is out)
        else:
            if not (s <= h0 <= h1 <= h2 <= w):
                return None
            sh, ma = h0 - s, h1 - h0
        acc["shared"] += sh
        acc["marlin"] += ma
        acc["add"] += h2 - h1
        acc["zc"] += w - h2
        tot += w - s
        n += 1
    if n == 0 or tot <= 0:
        return None
    k = float(host_tier_ns) / float(tot)
    out = {t: acc[t] * k for t in HOST_TERMS}
    out["layers"] = float(n)
    return out
