# SPDX-License-Identifier: Apache-2.0
"""formhp-pf2b-v100fixed-1125 (190): a V100 stage card holds the experts of ITS stage layers WHOLE and FOR GOOD.


What ran on the device before (formhp_pf2b_v100pool, (144)/(145), 24.11.): at EVERY episode the stage layers' experts landed in the rows of
other layers' residents and went back at its end -- Z1C69: "placed in 2185 ms" / "4619 ms" a card, Z1C71: "BACK: 1477 resident(s) ... in 5846
ms", "layer 33 is not at rest" (the arena stood in a heat swap: ARM refused), the scheduler ended on the 10 s the way back did not keep. And it
displaced the heat placement for the episode.

This module instead: per stage layer ONE block of plain device memory in the arena's own field shapes (``V100Ingest.alloc_stage_view``), cut
into windows of 512 sub-slots (what one call of the 1Cat library computes), filled ONCE from the layer's form records (``ingest_form``'s bytes:
"they are this arena's own bytes" -- copied, no conversion) and kept until the process ends. The arena -- owner / state / g2l, every resident,
the heat mover's rows -- is not touched; nothing is placed or taken back at an episode; the layer's expert pass is the sum of
``V100Experts.prefill_window`` over the block's windows. A layer = E x ``stage_bytes_per_expert`` (512 x 2.64 MiB = 1.35 GiB on the device).

Switch ``FLLIPER_FORMHP_PF2B_V100_FIXED`` (default ON; 0 = the pool of (144)). A card without the bytes refuses the ARM by name: the gate
plans the episode again without it (never an episode refused for lack of room)."""

from __future__ import annotations

import dataclasses
import logging
import os
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch

logger = logging.getLogger(__name__)

MARK = "FORMHP-PF2B-V100FIXED"
ENV = "FLLIPER_FORMHP_PF2B_V100_FIXED"
#: sub-slots ONE call of the 1Cat library computes (``V100Experts.view``: a layer's window; a stand-in library names its own)
WINDOW_SUBSLOTS = 512
#: records read per ``get_many`` (their ring slots go back once the copies ran)
BATCH = 64
#: the card's bytes that stay free beside a new block (the hard line of the runtime), MiB
FLOOR_MIB = 400

_SETS: Dict[int, Dict[int, "FixedLayer"]] = {}        # id(library) -> {layer: block}
STATS: Dict[str, Any] = {"layers": 0, "bytes": 0, "fill_ms": 0.0, "reused": 0, "refused": 0}


class FixedRefused(RuntimeError):
    """The block of a stage layer cannot stand on this card (named); nothing of the arena was touched."""


@dataclasses.dataclass
class FixedLayer:
    layer: int
    views: List[Dict[str, torch.Tensor]]          # per window: the arena's fields, 512 sub-slots
    g2l: torch.Tensor                             # [windows, E] int32: expert -> slot in that window, -1 = not there
    ptrs: List[Tuple[Any, Any]]                   # per window: the library's pointer tables
    nbytes: int
    fill_ms: float


def on() -> bool:
    return str(os.environ.get(ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def held(lib: Any) -> Dict[int, FixedLayer]:
    """The stage layers this card's library holds whole (layer -> block)."""
    return _SETS.setdefault(id(lib), {})


def layer_bytes(ing: Any) -> int:
    """Device bytes of ONE whole layer's block."""
    return int(ing.E) * int(ing.stage_bytes_per_expert())


#: (314) default ON: the layers' records are read ahead of the group being copied, the ring slots go back behind the copies' event
AHEAD_ENV = "FLLIPER_FORMHP_PF2B_V100_FIXED_AHEAD"
#: (314) groups (of BATCH records) read ahead of the group being copied
AHEAD = 3


def ahead_on() -> bool:
    return str(os.environ.get(AHEAD_ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def _event(dev: Any, stream: Any = None) -> Any:
    """(314) an event behind what the copies' stream carries now, or None off a card."""
    try:
        if getattr(dev, "type", "cpu") == "cuda":
            ev = torch.cuda.Event()
            ev.record(stream if stream is not None else torch.cuda.current_stream(dev))
            return ev
    except Exception:  # noqa: BLE001 -- no event: the caller waits for the card, as before
        pass
    return None


def ahead_keys(layers: Sequence[int], n_experts: int, limit: int) -> List[Tuple[int, int]]:
    """(314) the first ``limit`` record keys of ``layers`` in the order :func:`ensure` reads them (layer by layer, expert by expert)."""
    out: List[Tuple[int, int]] = []
    for L in layers:
        for e in range(int(n_experts)):
            if len(out) >= int(limit):
                return out
            out.append((int(L), int(e)))
    return out


def _sync(dev: Any, stream: Any = None) -> None:
    if getattr(dev, "type", "cpu") != "cuda":
        return
    if stream is not None:
        stream.synchronize()            # the member's OWN landing stream: never the device (the round stream stands in its armed wait)
    else:
        torch.cuda.current_stream(dev).synchronize()


def booked_where() -> str:
    """Where the blocks' bytes are booked: inside the card's STAGE post of the V100 expert plan (``formhp_plan.v100_stage_mib`` = the stage's
    seed + ``V100_FIXED_LAYER_MIB`` a layer of the cut). No hold of its own: Z1C92, a second booking on top of the post was refused
    ("hold 'pf2b v100 fixed stage layers' asks 2700 MiB over the card's available 2129 MiB") while the bytes stood inside the post."""
    return "inside the card's stage post (formhp_plan.v100_stage_mib)"


def ensure(ing: Any, form: Any, layers: Sequence[int], dev: Any, stream: Any = None, *, card: str = "?", episode: int = 0,
           free_fn: Optional[Callable[[], int]] = None) -> Dict[int, FixedLayer]:
    """Every layer of ``layers`` stands whole on this card afterwards (built now where it did not). -> {layer: block} of ``layers``.

    Raises :class:`FixedRefused` (nothing half-kept: a layer whose fill fails is dropped) when the card has not the bytes, the form store
    lacks a record, or the arena cannot give its field shapes."""
    lib = ing.x
    have = held(lib)
    todo = [int(L) for L in layers if int(L) not in have]
    if not todo:
        STATS["reused"] += 1
        return {int(L): have[int(L)] for L in layers}
    for need in ("alloc_stage_view", "stage_bytes_per_expert"):
        if not callable(getattr(ing, need, None)):
            raise FixedRefused(f"{MARK}: this card's arena has no {need} (the grouped form): no block in its field shapes")
    for need in ("window_ptrs", "prefill_window"):
        if not callable(getattr(lib, need, None)):
            raise FixedRefused(f"{MARK}: this card's library has no {need}")
    E, nsh = int(ing.E), int(ing.X.NSH)
    win = int(getattr(lib, "WINDOW_SUBSLOTS", WINDOW_SUBSLOTS))
    per = win // nsh                                 # experts a window
    if per <= 0 or E % per:
        raise FixedRefused(f"{MARK}: {E} experts do not fill whole windows of {per} ({win} sub-slots / {nsh})")
    n_win = E // per
    one = layer_bytes(ing)
    fields = tuple(getattr(ing, "FORM_FIELD_ORDER", ()) or ())
    # formhp-pf2b-v100fixed-ahead-1128 (314): the records of the next groups are read while a group is copied, a group's ring slots go back
    # behind its copies' event, the card is waited for once a layer. Z1D81 (a12e156008), v100b, the three layers of an episode:
    # "ARM steps ms (sum 8836): stage compute 4406 | stage: experts whole 2613 | stage: acquire 1782" -- 871 ms a layer of 1.32 GiB (read a
    # group of 64 from the form file, copy it, WAIT, the next), the host "armwait 3733" for it in every episode. The order of (313).
    over = ahead_on()
    pre_fn = getattr(form, "prefetch", None) if over else None
    rel_after = getattr(form, "release_after", None) if over else None
    set_keep = getattr(form, "set_keep", None) if callable(pre_fn) else None
    keep0 = frozenset(getattr(form, "keep", frozenset()) or ()) if callable(set_keep) else frozenset()
    groups = [(L_, list(range(i_, min(E, i_ + BATCH)))) for L_ in todo for i_ in range(0, E, BATCH)]
    gi = -1
    for L in todo:
        free = int(free_fn()) if free_fn is not None else (int(torch.cuda.mem_get_info(dev)[0]) if getattr(dev, "type", "cpu") == "cuda" else 1 << 62)
        if free < one + (FLOOR_MIB << 20):
            STATS["refused"] += 1
            raise FixedRefused(f"{MARK}: layer {L} whole is {one >> 20} MiB, the card has {free >> 20} MiB free (and keeps {FLOOR_MIB}); "
                               f"{len(have)} stage layer(s) stand already ({sorted(have)})")
        t0 = time.perf_counter()
        views = [ing.alloc_stage_view(per) for _ in range(n_win)]
        rd = cp = 0.0
        try:
            for i in range(0, E, BATCH):
                es = list(range(i, min(E, i + BATCH)))
                gi += 1
                if callable(pre_fn):
                    try:      # what is still to come stays in the ring; the next groups (of this layer and the next) are read meanwhile
                        if callable(set_keep):
                            set_keep(keep0 | frozenset((l_, e_) for l_, es_ in groups[gi:] for e_ in es_))
                        nxt = [(l_, e_) for l_, es_ in groups[gi + 1: gi + 1 + AHEAD] for e_ in es_]
                        if nxt:
                            STATS["ahead"] = int(STATS.get("ahead", 0)) + int(pre_fn(nxt, limit=len(nxt)) or 0)
                    except Exception as exc:  # noqa: BLE001 -- an optimisation: the group's own read serves what is not there
                        pre_fn = None
                        logger.info("%s card=%s: the layers' records are read group by group from here (the read ahead failed: %s: %s)", MARK, card,
                                    type(exc).__name__, str(exc)[:120])
                t1 = time.perf_counter()
                recs = form.get_many([(L, e) for e in es])
                t2 = time.perf_counter()
                rd += t2 - t1
                ok = False
                try:
                    for e, rec in zip(es, recs):
                        if rec is None:
                            raise FixedRefused(f"{MARK}: the form store has no record of layer {L} expert {e}")
                        rv = form.views(rec)
                        v, slot = views[e // per], e % per
                        a, b = slot * nsh, (slot + 1) * nsh
                        if stream is not None and getattr(dev, "type", "cpu") == "cuda":
                            with torch.cuda.stream(stream):
                                for k in fields:
                                    v[k][a:b].copy_(rv[k], non_blocking=True)
                        else:
                            for k in fields:
                                v[k][a:b].copy_(rv[k])
                    ok = True
                finally:
                    ev = _event(dev, stream) if (ok and callable(rel_after)) else None
                    if ev is None:
                        _sync(dev, stream)           # the copies out of the ring slots ran: the slots go back
                    for e, rec in zip(es, recs):
                        if rec is None:
                            continue
                        if ev is not None:
                            rel_after(L, e, ev)      # (314) the slot goes back when the group's copies have read it
                        else:
                            form.release_now(L, e)
                    cp += time.perf_counter() - t2
            t3 = time.perf_counter()
            _sync(dev, stream)                       # (314) every copy of the layer is through before it is called standing
            cp += time.perf_counter() - t3
        except BaseException:
            try:
                _sync(dev, stream)                   # nothing of a group still reads a ring slot or writes a view that goes
            except Exception:  # noqa: BLE001
                pass
            if callable(set_keep):
                set_keep(keep0)
            del views                                # nothing half-kept
            raise
        g2l = torch.full((n_win, E), -1, dtype=torch.int32, device=dev)
        ar = torch.arange(E, device=dev, dtype=torch.int32)
        for w in range(n_win):
            g2l[w, w * per:(w + 1) * per] = ar[:per]
        ptrs = [lib.window_ptrs(v) for v in views]
        ms = (time.perf_counter() - t0) * 1e3
        have[L] = FixedLayer(L, views, g2l, ptrs, one, ms)
        STATS["layers"] += 1
        STATS["bytes"] += one
        STATS["fill_ms"] += ms
        total = sum(int(x.nbytes) for x in have.values())
        logger.info("%s card=%s episode=%d: layer %d stands WHOLE on this card -- %d expert(s) in %d window(s) of %d, %.2f GiB of plain device "
                    "memory beside the arena (no row of the arena touched, nothing comes back at an episode's end), filled in %.0f ms (records "
                    "read %.0f | copies + wait %.0f) = %.2f GiB/s; %d stage layer(s) %s = %.2f GiB held for good, booked %s (%s=0 = the pool of "
                    "the episode; formhp-pf2b-v100fixed-1125)", MARK, card, int(episode), L, E, n_win, per, one / float(1 << 30), ms, rd * 1e3,
                    cp * 1e3, one / float(1 << 30) / max(1e-9, ms / 1e3), len(have), sorted(have), total / float(1 << 30), booked_where(), ENV)
    if callable(set_keep):
        set_keep(keep0)                              # (314) the keep of before
    return {int(L): have[int(L)] for L in layers}


def whole(lib: Any, fx: FixedLayer, h: torch.Tensor, ids: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """The layer's expert pass on this card alone: the library's call over the block's windows, summed (fp32 [T, H])."""
    acc = lib.prefill_window(fx.views[0], fx.g2l[0], fx.ptrs[0], h, ids, w).clone()
    for i in range(1, len(fx.views)):
        acc += lib.prefill_window(fx.views[i], fx.g2l[i], fx.ptrs[i], h, ids, w)
    return acc


EPISODIC_ENV = "FLLIPER_FORMHP_PF2B_V100_FIXED_EPISODIC"


def episodic_on() -> bool:
    """formhp-pf2b-v100fixed-episodic-1126 (248), default ON: a stage layer OUTSIDE the boot spec's cut stands for ITS episode only (built at the ARM
    from the form ring, dropped at the END) -- 0 = every layer an ARM names stays for good, as before."""
    return str(os.environ.get(EPISODIC_ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def episodic_layers(lib: Any, layers: Sequence[int], boot_layers: Any) -> List[int]:
    """The layers of ``layers`` that are neither in the boot spec's cut (``boot_layers``: (l0, l1) or None) nor standing already -- the ones an ARM
    builds for its episode. Empty with the switch off or without a boot cut (nothing says which layers were planned to stand for good)."""
    if not episodic_on() or not boot_layers or len(boot_layers) != 2:
        return []
    l0, l1 = int(boot_layers[0]), int(boot_layers[1])
    have = held(lib)
    return [int(L) for L in layers if not (l0 <= int(L) < l1) and int(L) not in have]


def drop_layers(lib: Any, layers: Sequence[int], dev: Any = None) -> int:
    """The blocks of ``layers`` go (the END of the episode that built them); the others stand. On a CUDA device the freed blocks go back to the DRIVER
    (``empty_cache``, as the stage's ``drop_pools`` does at the same END): the arena backs its slots with driver memory -- the residents that yielded
    for the episode (formhp_pf2b_v100yield) come home into exactly these bytes. -> bytes dropped (0: none of them stood)."""
    have = _SETS.get(id(lib)) or {}
    n = 0
    for L in [int(x) for x in layers]:
        fx = have.pop(L, None)
        if fx is not None:
            n += int(fx.nbytes)
            fx.views.clear()
            fx.ptrs.clear()
            STATS["dropped"] = int(STATS.get("dropped", 0)) + 1
    if n and getattr(dev, "type", "cpu") == "cuda":
        import gc

        gc.collect()
        _empty_cache_guarded(dev)
    return n


def _empty_cache_guarded(dev: Any) -> Dict[str, Any]:
    """(366) formhp-pf2b-v100fixed-dropguard-1129: ``torch.cuda.empty_cache()`` behind the drop, MEASURED and never raised.

    Z1E12 (7b9307e2de, chain g25zr38k = the layers stand for their episode only) 29.11., every one of 9 episodes on both V100:
    "FORMHP-PF2B-STAGE card=v100a episode=4 why=break ... teardown_errors=1 first=AcceleratorError: CUDA error: invalid argument" and NO line
    "END: the episode's own stage layer(s) ... are dropped" (boot with the layers standing for good: teardown_errors=0). The driver
    refuses one cached block (the stage's own give-back meets the same refusal and names it: "GIVE-BACK empty_cache REFUSED ... 1054 MiB stay
    cached", formhp_pf2b_compute_1cat ``_empty_cache_measured`` (275)); raised from here it ended the drop before its line and counted as a
    teardown error of the stage. The blocks themselves were released above -- only the hand-back to the driver is refused. Here, as there:
    reserved before / after, the refusal counted (``STATS['ec_refused']``) and kept for the END line (:func:`last_drop_note`), nothing raised."""
    out: Dict[str, Any] = {"freed_mib": 0.0, "left_mib": 0.0, "why": ""}
    try:
        r0 = int(torch.cuda.memory_reserved(dev))
    except Exception:  # noqa: BLE001 -- an instrument
        r0 = -1
    try:
        torch.cuda.empty_cache()
    except Exception as exc:  # noqa: BLE001 -- named in the END line; the layers are gone from the allocator's live set all the same
        out["why"] = f"{type(exc).__name__}: {str(exc).splitlines()[0][:120] if str(exc) else ''}"
        STATS["ec_refused"] = int(STATS.get("ec_refused", 0)) + 1
    try:
        r1 = int(torch.cuda.memory_reserved(dev))
        a1 = int(torch.cuda.memory_allocated(dev))
    except Exception:  # noqa: BLE001
        r1, a1 = -1, -1
    if r0 >= 0 and r1 >= 0:
        out["freed_mib"] = max(0, r0 - r1) / float(1 << 20)
    if r1 >= 0 and a1 >= 0:
        out["left_mib"] = max(0, r1 - a1) / float(1 << 20)
    STATS["ec_calls"] = int(STATS.get("ec_calls", 0)) + 1
    STATS["ec_last"] = out
    return out


def last_drop_note() -> str:
    """What the last drop's ``empty_cache`` did, for the END line: "" on a CPU device / before any drop."""
    ec = STATS.get("ec_last")
    if not isinstance(ec, dict):
        return ""
    if ec.get("why"):
        return (f"; empty_cache REFUSED ({ec['why']}): {float(ec.get('freed_mib', 0.0)):.0f} MiB went back to the driver before the refused block, "
                f"{float(ec.get('left_mib', 0.0)):.0f} MiB stay cached on the card (refused {int(STATS.get('ec_refused', 0))} of "
                f"{int(STATS.get('ec_calls', 0))} drop(s))")
    return f"; empty_cache handed {float(ec.get('freed_mib', 0.0)):.0f} MiB to the driver, {float(ec.get('left_mib', 0.0)):.0f} MiB stay cached"


def drop(lib: Any) -> int:
    """Every block of this library goes (tests; a member that ends). -> bytes dropped."""
    got = _SETS.pop(id(lib), {})
    n = sum(int(x.nbytes) for x in got.values())
    got.clear()
    return n


def reset_for_tests() -> None:
    _SETS.clear()
    STATS.update(layers=0, bytes=0, fill_ms=0.0, reused=0, refused=0)
    for k in ("ec_refused", "ec_calls", "ec_last"):
        STATS.pop(k, None)
