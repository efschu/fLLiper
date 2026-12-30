# SPDX-License-Identifier: Apache-2.0
"""FORMHP-PEERGRAPH peer split (formhp-peerchain-1029, P2.6 step 1): where the 3080 peer's ``compute_layer_us`` goes, kernel by kernel.

Why. formb187b (boot_..._1029_081222.D.log FORMHP-PEERGRAPH, bs1, rows 8): ``turn_layer_us`` 69.6 = copy 1.0 + compute 63.5 + put
5.1 per layer; the plan's own cost model (FORMHP-TIER-COST) prices a peer request at 63.66 us fixed + 7.49 us per expert against
34.74 + 2.40 on the 5090, and the peers are the last lane in 15 of 48 layers at bs1 (S5-peers-tuer.md U1). ``compute`` is ONE term
(``STORE_ENTER - COPY_END`` of the put / wait kernels' %globaltimer stamps): classify (Triton), the weight mask (``torch.where``), the
expert chain (MOE-LEAN: align pair, GEMM1, silu, cache3 zero, GEMM2, epilog) and the ZC share all sit in it. A lean peer chain (target
~25 us fixed) cannot be planned without knowing which of these ~10 graph nodes carry the 63.5 us.

What it stamps. Up to seven %globaltimer stamps per STAMPED layer of the CAPTURED peer round graph, written by the one-thread Triton stamp
kernel of ``layers/moe/formhp_hostsplit.py`` into a VRAM table ``[L, 8] int64``:

    slot 0 CLS    after classify (``classify_lookups`` / ``classify_all``)
    slot 1 WHERE  after the weight mask (``torch.where(slots >= 0, w, 0)``)
    slot 2 ALIGN  after ``moe_align_block_size`` (the sgl-kernel align + count_and_sort pair)       -- inside FORMHP-MOE-LEAN only
    slot 3 GEMM1  after the first Marlin GEMM (gate/up)                                             -- inside FORMHP-MOE-LEAN only
    slot 4 ACT    after silu_and_mul + the cache3 zero                                               -- inside FORMHP-MOE-LEAN only
    slot 5 GEMM2  after the second Marlin GEMM (down, topk weights)                                  -- inside FORMHP-MOE-LEAN only
    slot 6 EPI    after the epilog (masked sum-reduce, bf16 partial)                                 -- inside FORMHP-MOE-LEAN only
    slot 7        the interpreter's sequence counter (CPU tests); unused on a card

Terms per stamped layer (us), with the peer trace's ``COPY_END`` (wait kernel) and ``STORE_ENTER`` (put kernel):
``classify = CLS - COPY_END``, ``where = WHERE - CLS``, ``align = ALIGN - WHERE``, ``gemm1 = GEMM1 - ALIGN``, ``act = ACT - GEMM1``,
``gemm2 = GEMM2 - ACT``, ``epilog = EPI - GEMM2``, ``tail = STORE_ENTER - EPI`` (contiguous no-op, the ZC join / add, the put launch).
With the old chain (MOE-LEAN off or its self-test failed) slots 2..6 stay 0 and the expert chain is one term ``chain = STORE_ENTER - WHERE``.
With FORMHP-PEERCLS (classify + weight mask folded into the wait kernel, formhp-peerchain-1029 step 2a) the classify runs after COPY_END
inside the wait kernel: ``classify`` is then the in-kernel classify + the CLS stamp node, ``where`` the WHERE stamp node alone.
Each term includes ONE stamp node's own launch gap; ``stamp_us`` prices that directly: median compute of the stamped layers minus median
compute of the unstamped layers of the same samples, divided by the stamps per layer.

The stamps exist only in the CAPTURED graph (the program installs them only while a capture runs; the eager DRY warm-up -- which also runs
MOE-LEAN's boot self-test -- launches none) and only in every ``stride``-th layer (default 12: layers 6, 18, 30, 42 of 48 = 4 x 7 = 28
graph nodes per round). The table is zeroed with the PEERGRAPH trace before a sampled round and read with it after the round's event.
Bit-identical by construction: the stamp kernel writes only its table.

Switch ``FLLIPER_FORMHP_PEERSPLIT_CLOCK`` (default on; off = no table, no stamp node, the PEERGRAPH line without the ``split_*`` fields),
``FLLIPER_FORMHP_PEERSPLIT_STRIDE`` (default 12; 1 = every layer, 0 = off).

Fremdprojekte: none adopted -- the stamp kernel and the stride / scaling pattern are the in-tree FORMHP-GRAPHCLOCK host split
(formhp_hostsplit.py) and the door / exchange kernels' trace slots; Nsight Systems / CUPTI cannot run inside a serving boot
(formhp_graphclock.py docstring), Basalt has no per-kernel peer clock.
"""

from __future__ import annotations

import time
from typing import Any, Callable, Dict, List, Optional, Sequence

import torch

__all__ = ["SLOTS", "CLS", "WHERE", "ALIGN", "GEMM1", "ACT", "GEMM2", "EPI", "SEQ", "INNER", "TERMS", "PeerSplit", "peersplit_from_env",
           "peersplit_from_trace", "split_fields"]

SLOTS = 8
CLS, WHERE, ALIGN, GEMM1, ACT, GEMM2, EPI, SEQ = range(8)
#: the MOE-LEAN stage names -> slot (formhp_moe_lean.lean_marlin_moe calls the hook with these names)
INNER: Dict[str, int] = {"align": ALIGN, "gemm1": GEMM1, "act": ACT, "gemm2": GEMM2, "epilog": EPI}
#: the line's terms in chain order
TERMS = ("classify", "where", "align", "gemm1", "act", "gemm2", "epilog", "tail", "chain")


def _stamped_layers(layers: int, stride: int) -> Sequence[int]:
    from flliper.srt.layers.moe.formhp_hostsplit import stamped_layers

    return stamped_layers(layers, stride)


class PeerSplit:
    """Owner of the peer-split stamp table. ``device`` cpu = tests (``time.monotonic_ns`` -- the host simulation's steady_clock -- written in
    a kernel scope); ``capturing`` = the predicate that gates the stamps on a card (tests inject one)."""

    def __init__(self, layers: int, device: Any, *, stride: int = 12, capturing: Optional[Callable[[], bool]] = None):
        self.layers = int(layers)
        self.device = torch.device(device)
        self.stride = max(1, int(stride))
        self.layer_set = frozenset(_stamped_layers(self.layers, self.stride))
        self.trace = torch.zeros((self.layers, SLOTS), dtype=torch.int64, device=self.device)
        self._capturing = capturing
        self.stamps_launched = 0
        self._cuda = False
        if self.trace.is_cuda:
            from flliper.srt.layers.moe import formhp_hostsplit as _hs

            self._cuda = bool(_hs._HAS_TRITON)
            if self._cuda:
                # compile + load the stamp kernel now (a first Triton launch inside the capture would JIT mid-capture); slot SEQ of row 0
                _hs.launch_stamp(self.trace, SEQ)

    def active(self) -> bool:
        """The round program installs the stamps for this run: on a card only while a capture runs (the eager DRY warm-up, which also runs
        MOE-LEAN's boot self-test with its own captured graphs, gets none); on the CPU (tests) always."""
        if not self.trace.is_cuda:
            return True
        cap = self._capturing
        if cap is None:
            try:
                return bool(torch.cuda.is_current_stream_capturing())
            except Exception:  # noqa: BLE001 -- an instrument never breaks a round
                return False
        try:
            return bool(cap())
        except Exception:  # noqa: BLE001
            return False

    def stamped(self, layer: int) -> bool:
        return int(layer) in self.layer_set

    def stamp(self, layer: int, slot: int) -> None:
        off = int(layer) * SLOTS + int(slot)
        if self._cuda:
            from flliper.srt.layers.moe.formhp_hostsplit import launch_stamp

            launch_stamp(self.trace, off)
        else:
            from flliper.srt.formhp_graph_guard import kernel_scope

            with kernel_scope():  # device code on a card: the stand-in is not a host read of the round
                self.trace.view(-1)[off] = time.monotonic_ns()
        self.stamps_launched += 1

    def hook(self, layer: int) -> Callable[[str], None]:
        """The MOE-LEAN stage hook of one stamped layer (``formhp_moe_lean.stamp_scope``)."""

        def _h(name: str, _l: int = int(layer)) -> None:
            slot = INNER.get(name)
            if slot is not None:
                self.stamp(_l, slot)

        return _h


def peersplit_from_env(layers: int, device: Any) -> Optional[PeerSplit]:
    try:
        from flliper.srt.environ import envs

        if not bool(envs.FLLIPER_FORMHP_PEERSPLIT_CLOCK.get()):
            return None
        stride = int(envs.FLLIPER_FORMHP_PEERSPLIT_STRIDE.get())
    except Exception:  # noqa: BLE001 -- default ON (formhp-peerchain-1029)
        stride = 12
    if stride <= 0:
        return None
    return PeerSplit(layers, device, stride=stride)


def peersplit_from_trace(peer_trace: Any, split_trace: Any, layers: int, layer_set: Sequence[int], *, t_copy_end: int,
                         t_store_enter: int) -> Optional[Dict[str, Any]]:
    """Per stamped layer the terms of the module docstring (us), plus ``compute_stamped`` / ``compute_plain`` (us, the peer trace's
    ``STORE_ENTER - COPY_END`` of the stamped / the other layers) and ``chain_form`` ('lean' / 'old'). A stamped layer whose stamps are not
    complete and ordered is skipped (``torn`` counts it); None when no stamped layer survives."""
    P = peer_trace.tolist() if hasattr(peer_trace, "tolist") else peer_trace
    S = split_trace.tolist() if hasattr(split_trace, "tolist") else split_trace
    out: Dict[str, Any] = {k: [] for k in TERMS}
    out.update(compute_stamped=[], compute_plain=[], torn=0, lean=0, old=0)
    stamped = set(int(l) for l in layer_set)
    for l in range(int(layers)):
        ce, se = int(P[l][t_copy_end]), int(P[l][t_store_enter])
        if ce <= 0 or se < ce:
            if l in stamped:
                out["torn"] += 1
            continue
        if l not in stamped:
            out["compute_plain"].append((se - ce) / 1e3)
            continue
        row = [int(v) for v in S[l]]
        cls, whe = row[CLS], row[WHERE]
        if not (ce <= cls <= whe <= se) or cls <= 0:
            out["torn"] += 1
            continue
        inner = [row[ALIGN], row[GEMM1], row[ACT], row[GEMM2], row[EPI]]
        if all(v > 0 for v in inner):
            chain = [whe] + inner + [se]
            if any(b < a for a, b in zip(chain, chain[1:])):
                out["torn"] += 1
                continue
            for name, a, b in zip(("align", "gemm1", "act", "gemm2", "epilog", "tail"), chain, chain[1:]):
                out[name].append((b - a) / 1e3)
            out["lean"] += 1
        elif any(v > 0 for v in inner):
            out["torn"] += 1  # some inner stamps but not all: a partial chain is never priced
            continue
        else:
            out["old"] += 1
        out["classify"].append((cls - ce) / 1e3)
        out["where"].append((whe - cls) / 1e3)
        out["chain"].append((se - whe) / 1e3)
        out["compute_stamped"].append((se - ce) / 1e3)
    if not out["compute_stamped"]:
        return None
    out["chain_form"] = "lean" if out["lean"] and not out["old"] else ("old" if out["old"] and not out["lean"] else "mixed")
    return out


def _med(xs: Sequence[float]) -> Optional[float]:
    if not xs:
        return None
    s = sorted(xs)
    return float(s[len(s) // 2])


def _mm(xs: Sequence[float]) -> str:
    if not xs:
        return "-"
    s = sorted(xs)
    return f"{s[len(s) // 2]:.1f}/{s[-1]:.1f}"


def split_fields(recs: List[Dict[str, Any]], split: PeerSplit) -> str:
    """The ``split_*`` fields of one FORMHP-PEERGRAPH line from the per-sample results of :func:`peersplit_from_trace` (None entries =
    samples without a usable split). ``split_stamp_us`` = (median stamped compute - median plain compute) / stamps per layer."""
    good = [r for r in recs if r is not None]
    flat = lambda k: [v for r in good for v in r[k]]  # noqa: E731
    forms = sorted({r["chain_form"] for r in good})
    form = forms[0] if len(forms) == 1 else ("mixed" if forms else "-")
    lean_n = sum(r["lean"] for r in good)
    per_layer = 7 if lean_n else 2
    ms, mp = _med(flat("compute_stamped")), _med(flat("compute_plain"))
    stamp = "-" if ms is None or mp is None else f"{(ms - mp) / per_layer:.1f}"
    fields = [f"split_layers={len(split.layer_set)}/{split.layers}", f"split_chain={form}", f"split_samples={len(good)}/{len(recs)}",
              f"split_torn={sum(r['torn'] for r in good)}"]
    fields += [f"split_{k}_us={_mm(flat(k))}" for k in TERMS]
    fields += [f"split_compute_stamped_us={_mm(flat('compute_stamped'))}", f"split_compute_plain_us={_mm(flat('compute_plain'))}",
               f"split_stamp_us={stamp}"]
    return " ".join(fields)
