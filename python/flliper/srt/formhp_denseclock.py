# SPDX-License-Identifier: Apache-2.0
"""FORMHP-DENSECLOCK (formhp-dense-1026, step 4): where the ``dense`` term of FORMHP-GRAPHCLOCK goes, per sub-block, from captured events.

Why. FORMHP-GRAPHCLOCK's ``dense_ms`` is one number (formb21: 9.6 ms at 8 rows, 28.2 at 48; ~122 us per layer independent of the rows):
everything between two MoE windows. Levers on it (kernel fusion, GEMV configs) need the split -- mixer / GDN or attention block / mixer /
router / shared expert / the window's preamble -- and the kernel stamps of the put / door kernels cannot give it.

What it reads. ``dense_mark(label)`` call sites in the decoder layer (qwen4_exp.py) and the host MoE entry (formhp_worker_forward.py,
formhp_graph_window.py) record an ``external`` CUDA event as a NODE OF THE VERIFY GRAPH (the same device-side mechanism as the
GRAPHCLOCK head/tail marks), but only while the target verify graph is being captured (armed between its ``start`` and ``end`` marks)
and only in a few sampled layers -- by default the first ``per_kind`` layers (>= 2: layer 0 carries the first window's head effects,
layer 1 the PLE) of EACH block kind, so one GDN and one attention layer are always priced; a node costs ~1 us of device time, 9 nodes
per sampled layer = ~40 us in a window of ~200 ms. Marks telescope within a layer; the segment is named by the mark that ENDS it::

    in -> hc_attn   : attention hyper-connection mix (input norm, mixers, PLE on its layer)
    -> block        : the GDN block (in_proj, conv window, recurrent core, gated norm, out_proj) or the full-attention block (qkv, norm+rope,
                      QSA indexer, attention, gate, o_proj), by the layer's kind
    -> hc_mlp       : attention combine + MLP hyper-connection mix
    -> route        : router GEMM + top-k
    -> shared       : shared expert (+ its gate)
    -> prep         : the window preamble (casts, classify, tier inputs, stats) up to the put kernel
    -> moe          : the window itself (put, door, host tier, collect, cast_out) -- NOT dense, kept so the layer telescopes
    -> hc_comb      : the MLP combine (layer end)

Per layer kind: ``<kind>_total_us`` = the sum of the segments, ``<kind>_dense_us`` = total - moe (what GRAPHCLOCK's ``dense`` is made of, plus
the window's cast tail). A sampled replay is read one replay late (``poll`` of FormhpGraphClock, same ``done`` event + replay-count
staleness rule as its marks), never synchronised. One line next to each GRAPHCLOCK line::

    FORMHP-DENSECLOCK rank=0 samples=<n> invalid=<i> stale=<s> layers=<csv> kinds=<csv>
        <kind>_<segment>_us=<med>/<max> ... <kind>_dense_us=<med>/<max> <kind>_total_us=<med>/<max> (legend)

(med / max over samples x layers of that kind, microseconds.)

FINE marks (formhp-densefine-1026, ``FLLIPER_FORMHP_DENSECLOCK_FINE``, default ON): call sites inside a segment fire ``dense_mark("~<name>")``
(kernel boundaries: hc norm / down GEMV in a mix, the attention combine, GDN in_proj / split / core / gated norm, attention qkv / indexer /
core / gate, router GEMM, put / door / shared MLP). They split the segment they lie in WITHOUT changing it: the coarse ``<kind>_<segment>_us``
is still the sum of its pieces (each extra mark adds its own ~1 us node to the segment it lies in). The pieces go to a second line::

    FORMHP-DENSECLOCK-FINE rank=0 samples=<n> <kind>_<segment>.<name>_us=<med>/<max> ... <kind>_<segment>.end_us=<med>/<max>

``<segment>.<name>`` = from the previous mark to the fine mark ``~<name>``; ``<segment>.end`` = from the last fine mark to the segment's own
mark. Same samples, same staleness rule. Each fine mark is one more event node per sampled layer (~12 per layer, 4 sampled layers: ~50 us
per replayed window).

STAMP mode (formhp-p0-1107; on a card it is the ONLY mode -- the event nodes are gone, no switch): inside the C++ RUN (64+ engine replays back to back, no Python
between them) the external event nodes above are re-recorded by every replay and a sample read later is always "stale" (230v5l: ``samples=0 stale=8``).
In stamp mode a mark is not an event node but a one-thread Triton kernel node (``formhp_hostsplit.launch_stamp``, the in-tree ``%globaltimer`` pattern
of the MoE-window traces) writing its timestamp into a slot of a VRAM table; the table rides the RUN ring (D2H into slot
``round % RUN_RING`` of a pinned ring, stream-ordered behind the replay) or the replay sample's post-copy, and ``read_sample`` takes the segments from
the COPIED stamps -- a copy that belongs to its own replay is never stale. Same telescoping chain, same lines. (Without a card -- the unit tests' stand-in --
the chain is timed with ``perf_counter``.)

SEVERAL RECORDINGS (v100-1225). One verify graph is recorded per width, and they need not pass the same marks: the wide round (formhp_wide_round, 64 rows of
one request) norms the recurrent layers' output in a kernel of its own (``~gnorm``), the round of 8 rows does it inside the core kernel. The slot used to be the
position in the chain and the chain that of the LAST recording, so from the wide round on every sample of the other widths was read with foreign labels and a
slot nobody had written: all of them invalid (or, where the lengths happen to agree, a time under the wrong name). Now a mark has ONE slot in every recording, the
chains are kept, and the stamps say themselves which recording ran: in a replay every mark it passes is newer than all that stood in the table, so a chain with a
mark it did not pass does not run forward. Of the chains that do, the longest is the one (a shorter one is part of it). The line is about the recording most of its
samples are of; ``other=`` counts the rest.

Fremdprojekte: none adopted -- Nsight Systems / CUPTI would show per-kernel times but cannot run inside a serving boot (needs a relaunch under
``nsys`` and perturbs the spin kernels); torch.profiler inside a graph replay sees one launch. The mechanism is the in-tree captured event
mark of formhp_graphclock.py.
"""

from __future__ import annotations

import logging
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch

logger = logging.getLogger(__name__)

__all__ = ["SEGMENTS", "LABELS", "FINE", "DenseClock", "dense_mark", "paused", "parse_layers_spec", "denseclock_from_env", "format_line",
           "format_fine_line"]

#: segment names in layer order; a segment is named by the mark that ends it ("block" is the GDN / attention block by kind)
SEGMENTS: Tuple[str, ...] = ("hc_attn", "block", "hc_mlp", "route", "shared", "prep", "moe", "hc_comb")
#: every label a call site may pass ("in" opens the layer and carries the kind)
LABELS: Tuple[str, ...] = ("in",) + SEGMENTS
#: the dense part of a layer = every segment but the window itself
_NOT_DENSE = ("moe",)
#: prefix of a FINE label (a kernel boundary inside a segment)
FINE = "~"

_ARMED: Optional["DenseClock"] = None


def dense_mark(label: str, layer: Optional[int] = None, kind: Optional[str] = None) -> None:
    """Call-site hook: a no-op (one global read) unless a DenseClock is armed, i.e. the target verify graph is being captured."""
    c = _ARMED
    if c is not None:
        c.mark(label, layer, kind)


class paused:
    """formhp-moewin-1029: no dense marks inside (a side-stream section of the captured window -- an event recorded on another stream would
    break the telescoping chain, ``read_sample`` refuses a negative segment as "a mark of another replay"). Re-entrant, restores the armed
    clock on exit."""

    def __enter__(self):
        global _ARMED
        self._prev = _ARMED
        _ARMED = None
        return self

    def __exit__(self, *exc):
        global _ARMED
        _ARMED = self._prev
        return False


def parse_layers_spec(spec: str) -> Tuple[str, Tuple[int, ...]]:
    """``"auto"`` / ``"all"`` / ``"off"`` / ``"2,3,6,7"`` -> (mode, explicit layers)."""
    s = str(spec or "auto").strip().lower()
    if s in ("0", "off", "false", "none", ""):
        return "off", ()
    if s in ("auto", "1", "on", "true"):
        return "auto", ()
    if s == "all":
        return "all", ()
    try:
        return "list", tuple(int(x) for x in s.split(",") if x.strip())
    except ValueError:
        return "auto", ()


def _med_of(xs: Sequence[float]) -> float:
    s = sorted(xs)
    return float(s[len(s) // 2]) if s else float("nan")


def _med_max(xs: Sequence[float]) -> str:
    if not xs:
        return "-"
    s = sorted(xs)
    return f"{s[len(s) // 2]:.1f}/{s[-1]:.1f}"


class DenseClock:
    """Owner of the sampled-layer events of the captured verify graph and their per-kind statistics. ``cuda`` False = tests (a
    ``perf_counter`` stand-in, no events)."""

    def __init__(self, *, cuda: bool, spec: str = "auto", per_kind: int = 2, min_layer: int = 2, rank: int = 0,
                 emit: Optional[Callable[[str], None]] = None, fine: bool = True,
                 stamp_fn: Optional[Callable[[int], None]] = None):
        self.cuda = bool(cuda)
        #: formhp-p0-1107: stamp mode (see the module docstring); ``stamp_fn(slot)`` writes one timestamp (tests inject a fake clock)
        self.stamp = bool(stamp_fn is not None or self.cuda)
        self.table: Optional[torch.Tensor] = None   # device (or test) table: slot i = the stamp of chain position i
        self.host: Optional[torch.Tensor] = None    # its host mirror, filled by the clock's post-replay copy / RUN ring slot
        self._stamp_fn = stamp_fn
        self.stamp_overflow = 0
        self.stamp_reads = 0
        self.fine = bool(fine)
        self._subn: Dict[Tuple[int, str], int] = {}  # (layer, fine label) -> occurrences in the current capture
        self.mode, self.explicit = parse_layers_spec(spec)
        self.per_kind = max(1, int(per_kind))
        self.min_layer = int(min_layer)
        self.rank = int(rank)
        self.emit = emit if emit is not None else logger.info
        self._events: Dict[Tuple[int, str], Any] = {}
        self._chain: List[Tuple[int, str]] = []      # capture order of the CURRENT capture
        self._slots: Dict[Tuple[int, str], int] = {}  # mark -> its place in the stamp table, the same in every recording
        self._chains: List[Tuple[Tuple[int, str], ...]] = []  # the recordings' chains, each different one once
        self._of: List[int] = []                     # per sample: the chain (index) it was read with
        self._kind: Dict[int, str] = {}              # layer -> kind ("gdn" / "attn"), sampled layers only
        self._chosen: Dict[str, int] = {}            # kind -> layers chosen in the current capture
        self._current: Optional[int] = None
        self._recs: List[Dict[str, List[float]]] = []  # per sample: "<kind>_<segment>" -> per-layer values (us)
        self._invalid = 0
        self._stale = 0
        self.lines_written = 0
        self.sampled_layers: Tuple[int, ...] = ()
        if self.stamp:
            self._init_stamp()

    # -- stamp mode ---------------------------------------------------------------------------------------------------
    def _init_stamp(self) -> None:
        """The stamp table (+ its pinned host mirror) and, on a card, the one-time compile of the stamp kernel (a first Triton launch inside a
        capture would JIT and load a module mid-capture; the warm stamp lands in the LAST slot, which no chain position reaches)."""
        if self._stamp_fn is None:
            from flliper.srt.layers.moe.formhp_hostsplit import _HAS_TRITON, launch_stamp

            if not _HAS_TRITON:   # a card without Triton cannot stamp: the clock is off (named), no second mechanism
                self.stamp = False
                self.mode = "off"
                logger.warning("FORMHP-DENSECLOCK off: no Triton on this card, the stamp kernel cannot be built")
                return
            self.table = torch.zeros(STAMP_SLOTS, dtype=torch.int64, device="cuda")
            # formhp-pinsites-1108: a cudaHostAlloc on a cache miss must not run beside another thread's graph recording (the capture gate; boot-time normally, but a clock
            # built after the first capture started is exactly the invalidation class of formhp-capgate-pinsites-1103)
            from flliper.srt.formhp_capture_gate import gated_pin

            self.host = gated_pin(torch.zeros, STAMP_SLOTS, dtype=torch.int64, what="formhp_denseclock._init_stamp")
            launch_stamp(self.table, STAMP_SLOTS - 1)
            self._stamp_fn = lambda slot: launch_stamp(self.table, int(slot))
        else:
            self.table = torch.zeros(STAMP_SLOTS, dtype=torch.int64)
            self.host = self.table

    def stamp_nbytes(self) -> int:
        return 0 if self.table is None else int(self.table.numel()) * int(self.table.element_size())

    # -- capture side -------------------------------------------------------------------------------------------------
    @property
    def enabled(self) -> bool:
        return self.mode != "off"

    def arm(self) -> None:
        """Target verify capture begins (its ``start`` mark): marks are recorded from now on."""
        global _ARMED
        if not self.enabled:
            return
        self._chain, self._kind, self._chosen, self._current = [], {}, {}, None
        self._subn = {}
        _ARMED = self

    def disarm(self) -> None:
        """Its ``end`` mark."""
        global _ARMED
        if _ARMED is self:
            _ARMED = None
            self.sampled_layers = tuple(sorted(self._kind))
            chain = tuple(self._chain)
            if chain and chain not in self._chains:
                self._chains.append(chain)

    def _select(self, layer: int, kind: Optional[str]) -> bool:
        if self.mode == "all":
            return True
        if self.mode == "list":
            return layer in self.explicit
        k = kind or "?"
        if layer < self.min_layer or self._chosen.get(k, 0) >= self.per_kind:
            return False
        self._chosen[k] = self._chosen.get(k, 0) + 1
        return True

    def mark(self, label: str, layer: Optional[int] = None, kind: Optional[str] = None) -> None:
        if label.startswith(FINE) and len(label) > 1:
            if not self.fine or self._current is None:
                return
            n = self._subn.get((self._current, label), 0)
            self._subn[(self._current, label)] = n + 1
            label = f"{label}#{n}"  # a fine label may recur in a layer (two mixes): one event per occurrence
        elif label not in LABELS:
            raise ValueError(f"unknown FORMHP-DENSECLOCK label {label!r} (known: {LABELS})")
        if label == "in":
            if layer is None:
                return
            if not self._select(int(layer), kind):
                self._current = None
                return
            self._current = int(layer)
            self._kind[self._current] = kind or "layer"
        elif layer is not None and int(layer) != self._current:
            return
        if self._current is None:
            return
        key = (self._current, label)
        if self.stamp:
            slot = self._slots.get(key, len(self._slots))
            if slot >= STAMP_SLOTS - 1:   # more marks than the table has places: the rest is not marked (counted, named in the line)
                self.stamp_overflow += 1
                return
            try:
                self._stamp_fn(slot)
                self._slots[key] = slot
                self._chain.append(key)
            except Exception:  # noqa: BLE001 -- an instrument never breaks a capture
                pass
            return
        try:   # no card (the unit tests' stand-in): the chain is timed with perf_counter -- on a card every mark is a stamp, above
            self._events[key] = time.perf_counter()
            self._chain.append(key)
        except Exception:  # noqa: BLE001 -- an instrument never breaks a capture
            self._events.pop(key, None)

    # -- read side (called by FormhpGraphClock.poll for a completed sample) ------------------------------------------
    def _replayed(self, stamps: Sequence[int]) -> Optional[int]:
        """Which recording wrote these stamps last (index into ``_chains``): the longest chain whose marks were all written and run forward; None = no one."""
        best: Optional[int] = None
        for i, chain in enumerate(self._chains):
            at = [stamps[self._slots[key]] for key in chain]
            if at[0] > 0 and all(a <= b for a, b in zip(at, at[1:])) and (best is None or len(chain) > len(self._chains[best])):
                best = i
        return best

    def read_sample(self, valid: bool) -> bool:
        """The sampled replay's chain -> per-kind, per-segment values. ``valid`` False (a later replay re-recorded the events) counts a
        stale sample. True when a record was kept."""
        if not self.enabled or not (self._chain or self._chains):
            return False
        if self.stamp:
            valid = True   # the stamps were COPIED behind their own replay (post-copy / RUN ring slot): never re-recorded under the reader
            if self.host is None:
                return False
            self.stamp_reads += 1
        if not valid:
            self._stale += 1
            return False
        rec: Dict[str, List[float]] = {}
        try:
            pos, stamps, of = self._slots, (self.host.tolist() if self.stamp else None), 0
            chain: Sequence[Tuple[int, str]] = self._chain
            if self.stamp and self._chains:
                got = self._replayed(stamps)
                if got is None:
                    raise ValueError("stamps of no recording: one was never written, or they do not run forward")
                of, chain = got, self._chains[got]
            by_layer: Dict[int, List[Tuple[int, str]]] = {}
            for key in chain:
                by_layer.setdefault(key[0], []).append(key)
            for layer, keys in by_layer.items():
                kind = self._kind.get(layer, "layer")
                total = dense = 0.0
                pieces: List[Tuple[str, float]] = []  # fine pieces of the segment not closed yet
                for a, b in zip(keys, keys[1:]):
                    if self.stamp:
                        ta, tb = stamps[pos[a]], stamps[pos[b]]
                        if ta <= 0 or tb <= 0:
                            raise ValueError("a stamp that was never written")
                        ms = (tb - ta) / 1e6   # %globaltimer ns
                    else:
                        ms = (self._events[b] - self._events[a]) * 1000.0
                    if ms < 0.0:
                        raise ValueError("a mark of another replay")
                    us = ms * 1000.0
                    if b[1].startswith(FINE):
                        pieces.append((b[1][len(FINE):].split("#", 1)[0], us))
                        continue
                    seg_us = us + sum(p for _, p in pieces)
                    if pieces:
                        for name, p in pieces:
                            rec.setdefault(f"~{kind}_{b[1]}.{name}", []).append(p)
                        rec.setdefault(f"~{kind}_{b[1]}.end", []).append(us)
                        pieces = []
                    rec.setdefault(f"{kind}_{b[1]}", []).append(seg_us)
                    total += seg_us
                    if b[1] not in _NOT_DENSE:
                        dense += seg_us
                rec.setdefault(f"{kind}_total", []).append(total)
                rec.setdefault(f"{kind}_dense", []).append(dense)
        except Exception:  # noqa: BLE001 -- an unrecorded / foreign event: no sample, never a raise on the replay path
            self._invalid += 1
            return False
        self._recs.append(rec)
        self._of.append(of)
        return True

    def flush(self) -> Optional[str]:
        """One FORMHP-DENSECLOCK line over the samples since the last one (None when there is nothing to say)."""
        if not self.enabled or not (self._recs or self._invalid or self._stale):
            return None
        recs, self._recs = self._recs, []
        of, self._of = self._of, []
        other = 0
        if len(set(of)) > 1:
            most = max(sorted(set(of)), key=of.count)
            recs, other = [r for r, i in zip(recs, of) if i == most], sum(i != most for i in of)
        invalid, self._invalid = self._invalid, 0
        stale, self._stale = self._stale, 0
        line = format_line(self.rank, recs, invalid, stale, self.sampled_layers, self._kinds_in_order(),
                           src=("stamp" if self.stamp else "event"), overflow=self.stamp_overflow, other=other)
        self.lines_written += 1
        fine = format_fine_line(self.rank, recs)
        for out in (line, fine):
            if out is None:
                continue
            try:
                self.emit(out)
            except Exception:  # noqa: BLE001
                pass
        return line

    def _kinds_in_order(self) -> List[str]:
        seen: List[str] = []
        for layer in sorted(self._kind):
            if self._kind[layer] not in seen:
                seen.append(self._kind[layer])
        return seen


def _pdl_state() -> str:
    """formhp-pdldense-1029: on / off / unvalidated of the dense kernels' programmatic launch (formhp_pdl.py). NOTE for the A/B: every dense mark
    is a CUDA event NODE of the graph, and a programmatic edge cannot cross an event node -- the sampled layers price the dense chain WITH
    the marks as barriers; the unsampled layers (GRAPHCLOCK ``dense_ms`` of the whole window) carry the PDL effect."""
    try:
        from flliper.srt.layers import formhp_pdl

        return formhp_pdl.state()
    except Exception:  # noqa: BLE001
        return "-"


def format_line(rank: int, recs: List[Dict[str, List[float]]], invalid: int, stale: int, layers: Sequence[int],
                kinds: Sequence[str], src: str = "event", overflow: int = 0, other: int = 0) -> str:
    parts = [f"FORMHP-DENSECLOCK rank={rank} samples={len(recs)} invalid={invalid} stale={stale} "
             f"layers={','.join(str(l) for l in layers) or '-'} kinds={','.join(kinds) or '-'} pdl={_pdl_state()} src={src} stamp_overflow={overflow} other={other}"]
    for kind in kinds:
        for seg in SEGMENTS + ("dense", "total"):
            vals = [v for r in recs for v in r.get(f"{kind}_{seg}", [])]
            parts.append(f"{kind}_{seg}_us={_med_max(vals)}")
    parts.append("(med/max over samples x sampled layers of the kind, microseconds, from CUDA event nodes captured into the verify graph; "
                 "a segment is named by the mark that ends it: hc_attn = attention mixer, block = GDN or attention block, hc_mlp = attention "
                 "combine + MLP mixer, route = router + top-k, shared = shared expert, prep = window preamble up to the put kernel, "
                 "moe = the window itself (not dense), hc_comb = MLP combine; dense = total - moe; the 'in' mark opens the layer)")
    return " ".join(parts)


def format_fine_line(rank: int, recs: List[Dict[str, List[float]]]) -> Optional[str]:
    """The FINE pieces (``~<kind>_<segment>.<name>`` keys of the records) in order of first appearance, or None without any."""
    order: List[str] = []
    for r in recs:
        for k in r:
            if k.startswith("~") and k not in order:
                order.append(k)
    if not order:
        return None
    parts = [f"FORMHP-DENSECLOCK-FINE rank={rank} samples={len(recs)}"]
    for k in order:
        parts.append(f"{k[1:]}_us={_med_max([v for r in recs for v in r.get(k, [])])}")
    try:   # formhp-hcphases-1101: the first live windows name the effect of the HC read's timed verdict on the neighbouring kernels
        from flliper.srt.layers import hc_read_fused as _hr

        _hr.phases_live_note(rank, {k[1:]: _med_of([v for r in recs for v in r.get(k, [])]) for k in order})
    except Exception:  # noqa: BLE001
        pass
    try:   # D2a (plan v8): FEATURE-EFFECT qsa-indexer from the attention block's qkv / indexer_join pieces of this window
        from flliper.srt.layers.attention.qsa import indexer_effect as _ie

        _ie.observe_fine({k[1:]: _med_of([v for r in recs for v in r.get(k, [])]) for k in order})
    except Exception:  # noqa: BLE001
        pass
    try:   # P2a (plan-5k-alle-bs-1107): FEATURE-EFFECT qsa-verify-direct from the attention block's `attn` piece (the verify's attention call alone)
        from flliper.srt.layers.attention.qsa import verify_direct as _vd

        _vd.observe_fine({k[1:]: _med_of([v for r in recs for v in r.get(k, [])]) for k in order})
    except Exception:  # noqa: BLE001
        pass
    parts.append("(kernel boundaries inside the FORMHP-DENSECLOCK segments: <segment>.<name> = previous mark -> fine mark ~<name>, "
                 "<segment>.end = last fine mark -> the segment's own mark; the pieces of a segment sum to its value in the "
                 "FORMHP-DENSECLOCK line; each mark is one ~1 us event node)")
    return " ".join(parts)


#: the stamp table's slots: one per mark (4 sampled layers x ~20 marks = ~80 in the default spec, 2 KiB per RUN round; ``all`` can exceed it: the overflow is counted and named in the line)
STAMP_SLOTS = 256


def denseclock_from_env(*, cuda: bool, rank: int = 0) -> Optional[DenseClock]:
    """``FLLIPER_FORMHP_DENSECLOCK`` ("auto" default: first 2 layers >= 2 of each block kind; "all"; "2,3,6,7"; "off")."""
    spec, fine = "auto", True
    try:
        from flliper.srt.environ import envs

        spec = str(envs.FLLIPER_FORMHP_DENSECLOCK.get())
        fine = bool(envs.FLLIPER_FORMHP_DENSECLOCK_FINE.get())
    except Exception:  # noqa: BLE001 -- the registry is not importable (bare unit test): the default
        pass
    clock = DenseClock(cuda=cuda, spec=spec, rank=rank, fine=fine)
    return clock if clock.enabled else None
