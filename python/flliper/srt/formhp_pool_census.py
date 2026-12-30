# SPDX-License-Identifier: Apache-2.0
"""§85 FORMHP-POOLS / FORMHP-OOM-POOLS: who holds the allocator's "reserved but unallocated" bytes (crash 230eh).

230eh died of ``torch.OutOfMemoryError: Tried to allocate 128.00 MiB ... 39.06 MiB is free ... 30.50 GiB allocated by PyTorch, 2.97 GiB
allocated in private pools, 4.22 GiB reserved but unallocated`` in the QSA indexer's logits (``formhp_pfpool.context_buffer``, inside the kept
pass pool). The 4.22 GiB was only ever a SUM: torch's message does not say which pool the free bytes sit in, and a free byte of a private pool
(CUDA graph pool, the kept prefill pass pool) serves nobody but its own pool and stream -- ``empty_cache`` does not return it, and a failed
cudaMalloc while a pool routes does not flush the general cache (formhp_pfpool module note).

This module names the split, per POOL, from the segment list the allocator already hands out:

* ``rows`` -- one row per pool id: ``general`` (pool (0, 0)), ``kept`` (the Form B prefill pass pool, ``formhp_pfpool.kept_pool_ids``) and every other
  private pool (``graph`` = CUDA graph pools and tag pools): segments, reserved, allocated, pending-free (freed, held by a stream event), free bytes
  in WHOLLY free segments (``whole``: a failed cudaMalloc / empty_cache can return them -- general only) and in segments that also hold a live block
  (``split``), and the LARGEST free block (what a request of that size can be served from at all).
* :func:`sample` -- ``FORMHP-POOLS`` line, at most every ``PERIOD_S`` (20 s), on the segment list FORMHP-CHUNK-FIT's stream census has just read (no
  new snapshot: against per-minute snapshots mid-decode, ``cache-pins-aus-1106``, stands; this is NOT CACHE_PINS).
* :func:`holes` -- ``FORMHP-HOLES`` (qwen-1224), on the same list: what the general pool's ``split`` bytes are made of, by segment size, by stream and the
  largest ones with what holds them (the 5090 of the Qwen: 547 MiB beside live blocks in 99 segments of 34 streams, four expert levels).
* :func:`on_oom` -- the allocator's OOM observer (``formhp_vram_ledger.CardLedger.install_oom_observer``): ONE snapshot at the OOM itself (the allocator
  documents ``torch._C._cuda_attach_out_of_memory_observer`` + ``torch.cuda.memory._snapshot()`` for exactly this), a ``FORMHP-OOM-POOLS`` line that
  says for the failed request size per pool whether ANY free block could have served it, and the snapshot pickle in
  ``$FLLIPER_PDFLIP_EVIDENCE_DIR`` (``devtools memsnapshot_analyze`` reads it). At most ``OOM_MAX_DUMPS`` pickles per boot, a line for the first
  ``OOM_MAX_LINES`` OOMs, never raises, never allocates device memory (a Python-side walk of the segment list).

Read-only. Fremdprojekte: ``torch.cuda.memory_snapshot`` / ``torch.cuda.memory._dump_snapshot`` / ``_cuda_attach_out_of_memory_observer`` (BSD-3,
PyTorch; the documented OOM-snapshot recipe), ``formhp_chunk_fit.stream_census`` (our own, the same segment walk)."""
from __future__ import annotations

import logging
import os
import time
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

MARK = "FORMHP-POOLS"
MARK_OOM = "FORMHP-OOM-POOLS"
MIB = 1 << 20
#: a FORMHP-POOLS line at most this often (the segment list it reads is the stream census's, taken every 5 s during prefill decisions)
PERIOD_S = 20.0
#: pools named on a line beyond the general / kept rows (largest reserved first)
TOP_PRIVATE = 5
#: OOM census: a line for the first this many OOMs of the process; a snapshot pickle for the first this many
OOM_MAX_LINES = 4
OOM_MAX_DUMPS = 2

#: qwen-1224: a FORMHP-HOLES line at most this often, and only if the bytes moved by so much since the last one; the streams and the segments it names
HOLES_PERIOD_S, HOLES_MOVE_MIB, HOLES_STREAMS, HOLES_SEGS = 60.0, 24, 12, 8
#: what torch cuts for a request of up to 1 MiB, and the smallest segment ``large_segment_size_mb`` allows for one of up to 10 MiB (more than 10, in steps of 2; its size here: formhp_expandable.pack_mib)
SMALL_SEG, PACK_SEG_LEAST = 2 * MIB, 12 * MIB

STATE: Dict[str, Any] = {"t": -1e18, "lines": 0, "oom_lines": 0, "oom_dumps": 0, "last": None, "last_oom": None, "base": None, "first_seen": {}, "growth": None}
#: §88: pools named on a FORMHP-POOLS line as NEW since the first census (largest reserved first)
TOP_NEW = 8


#: §101-V2 (V2): pool id -> the CALLER that made the pool (graph_pool_handle / MemPool / the first capture_begin without a pool). The stream creator
#: of §88 ("st:barlink_abort_gate.py:448 make_private_poll_stream") names the stream's owner, which for a graph pool is the capture's side stream, not the pool's: misleading.
ORIGINS: Dict[Tuple[int, ...], str] = {}
_HOOKED = [False]
ORIGIN_FRAMES = 3


def _caller() -> str:
    """The first ORIGIN_FRAMES frames outside torch / contextlib / this module: ``file:line func < file:line func``."""
    import sys

    f = sys._getframe(2)
    out = []
    while f is not None and len(out) < ORIGIN_FRAMES:
        fn = f.f_code.co_filename
        if "/torch/" not in fn and "contextlib" not in fn and not fn.endswith("formhp_pool_census.py"):
            out.append(f"{os.path.basename(fn)}:{f.f_lineno} {f.f_code.co_name}")
        f = f.f_back
    return " < ".join(out) or "?"


def note_origin(pool_id: Any, caller: Optional[str] = None) -> None:
    try:
        key = tuple(int(x) for x in pool_id)
    except (TypeError, ValueError):
        return
    if key not in ORIGINS and len(ORIGINS) < 256:
        ORIGINS[key] = caller or _caller()


def install_origin_hooks(torch_mod: Any = None) -> bool:
    """Once per process (the ledger arms it before the loads, so the pools of the boot are named): ``torch.cuda.graph_pool_handle``, ``torch.cuda.MemPool.__init__`` and
    ``CUDAGraph.capture_begin`` register the caller of the pool they create / first use. One dict write per POOL (never per allocation). ``FLLIPER_FORMHP_POOL_ORIGIN=0`` = off."""
    if _HOOKED[0] or str(os.environ.get("FLLIPER_FORMHP_POOL_ORIGIN", "1")).strip().lower() in ("0", "false", "no", "off"):
        return False
    _HOOKED[0] = True
    try:
        import functools

        torch = torch_mod
        if torch is None:
            import torch  # noqa: PLC0415

        cuda = torch.cuda
        orig_h = cuda.graph_pool_handle

        @functools.wraps(orig_h)
        def graph_pool_handle(*a, **k):
            h = orig_h(*a, **k)
            note_origin(h)
            return h

        cuda.graph_pool_handle = graph_pool_handle
        mp = getattr(cuda, "MemPool", None)
        if mp is not None:
            orig_i = mp.__init__

            @functools.wraps(orig_i)
            def mp_init(self, *a, **k):
                orig_i(self, *a, **k)
                note_origin(getattr(self, "id", None))

            mp.__init__ = mp_init
        g = getattr(cuda, "CUDAGraph", None)
        if g is not None and hasattr(g, "capture_begin"):
            orig_c = g.capture_begin

            @functools.wraps(orig_c)
            def capture_begin(self, *a, **k):
                r = orig_c(self, *a, **k)
                try:
                    note_origin(self.pool())
                except Exception:  # noqa: BLE001 -- an instrument
                    pass
                return r

            g.capture_begin = capture_begin
        return True
    except Exception as exc:  # noqa: BLE001 -- an instrument
        logger.info("%s pool origin hooks not installed (%s: %s)", MARK, type(exc).__name__, exc)
        return False


def _pid(seg: Dict[str, Any]) -> Tuple[int, ...]:
    raw = seg.get("segment_pool_id", (0, 0)) or (0, 0)
    try:
        return tuple(int(x) for x in raw)
    except (TypeError, ValueError):
        return (0, 0)


def _kept_set(kept_ids: Optional[Iterable[Any]]) -> set:
    out = set()
    for k in kept_ids or ():
        try:
            out.add(tuple(int(x) for x in k))
        except (TypeError, ValueError):
            continue
    return out


def pool_rows(segments: Optional[Sequence[Any]], device: Optional[int] = None, kept_ids: Optional[Iterable[Any]] = None) -> List[Dict[str, Any]]:
    """Pure: one row per pool id of ``device`` (all devices when None), largest reserved first. Row keys: ``label`` (general | kept | graph), ``id``,
    ``segs``, ``reserved``, ``allocated``, ``pending`` (active - allocated: freed blocks a stream event still holds), ``whole`` (free bytes in segments
    without a live block), ``split`` (free bytes in segments with one), ``empty_segs``, ``max_free_block`` and ``max_free_seg`` (the largest wholly free
    segment), ``streams`` (distinct streams that cut a segment). Bytes. O(segments + blocks)."""
    kept = _kept_set(kept_ids)
    rows: Dict[Tuple[int, ...], Dict[str, Any]] = {}
    streams: Dict[Tuple[int, ...], set] = {}
    for seg in segments or ():
        if not isinstance(seg, dict) or "total_size" not in seg:
            continue
        try:
            if device is not None and int(seg.get("device", device)) != int(device):
                continue
            total = int(seg.get("total_size", 0) or 0)
            active = int(seg.get("active_size", seg.get("allocated_size", 0)) or 0)
            allocated = int(seg.get("allocated_size", active) or 0)
        except (TypeError, ValueError):
            continue
        pid = _pid(seg)
        r = rows.get(pid)
        if r is None:
            label = "general" if pid == (0, 0) else ("kept" if pid in kept else "graph")
            r = rows[pid] = {"label": label, "id": ".".join(str(x) for x in pid), "segs": 0, "reserved": 0, "allocated": 0, "pending": 0,
                             "whole": 0, "split": 0, "empty_segs": 0, "max_free_block": 0, "max_free_seg": 0, "streams": 0, "stream_ids": []}
            streams[pid] = set()
        r["segs"] += 1
        r["reserved"] += total
        r["allocated"] += allocated
        r["pending"] += max(0, active - allocated)
        free = max(0, total - active)
        if active <= 0:
            r["whole"] += free
            r["empty_segs"] += 1
            r["max_free_seg"] = max(r["max_free_seg"], total)
        elif seg.get("is_expandable") and free > 0:
            # §100: the free pages of an EXPANDABLE segment are returnable by empty_cache whether or not a live block sits in it (it unmaps pages, not segments)
            r["whole"] += free
            r["max_free_seg"] = max(r["max_free_seg"], free)
            r["expandable_free"] = r.get("expandable_free", 0) + free
        else:
            r["split"] += free
        streams[pid].add(int(seg.get("stream", 0) or 0))
        blocks = seg.get("blocks")
        if blocks:
            for b in blocks:
                try:
                    if b.get("state") == "inactive":
                        r["max_free_block"] = max(r["max_free_block"], int(b.get("size", 0) or 0))
                except AttributeError:
                    continue
        elif active <= 0:  # a snapshot without blocks: a wholly free segment is one free block
            r["max_free_block"] = max(r["max_free_block"], total)
    for pid, r in rows.items():
        r["origin"] = ORIGINS.get(pid, "")
        r["streams"] = len(streams[pid])
        r["stream_ids"] = sorted(streams[pid])[:4]   # §88: the creator of a stream names the owner of a pool (formhp_pfpool.stream_label)
    return sorted(rows.values(), key=lambda r: -r["reserved"])


def rows_text(rows: Sequence[Dict[str, Any]], top_private: int = TOP_PRIVATE) -> str:
    """The rows as one line (MiB): ``label[id]=reserved/allocated(+pending) free whole+split maxblk segs``. General and kept first, then the largest
    graph pools, then a sum of the rest. ``free`` = whole + split = reserved - allocated - pending."""
    def one(r: Dict[str, Any]) -> str:
        return (f"{r['label']}[{r['id']}]={r['reserved'] // MIB}/{r['allocated'] // MIB}"
                f"{('+' + str(r['pending'] // MIB) + 'p') if r['pending'] >= MIB else ''} free {(r['whole'] + r['split']) // MIB}"
                f"(whole {r['whole'] // MIB} split {r['split'] // MIB}) maxblk {r['max_free_block'] // MIB} segs {r['segs']}"
                f"/{r['empty_segs']}empty st{r['streams']}")
    first = [r for r in rows if r["label"] in ("general", "kept")]
    graph = [r for r in rows if r["label"] == "graph"]
    parts = [one(r) for r in first] + [one(r) for r in graph[:max(0, int(top_private))]]
    rest = graph[max(0, int(top_private)):]
    if rest:
        parts.append(f"graph[+{len(rest)} more]={sum(r['reserved'] for r in rest) // MIB}/{sum(r['allocated'] for r in rest) // MIB} "
                     f"free {sum(r['whole'] + r['split'] for r in rest) // MIB}")
    big_free = sorted([r for r in graph if (r["whole"] + r["split"]) >= 32 * MIB], key=lambda r: -(r["whole"] + r["split"]))[:8]
    if big_free:   # §101-V2: who MADE the pools that hold the free bytes (the caller of graph_pool_handle / MemPool / the first capture_begin)
        parts.append("origins(free >= 32 MiB): " + "; ".join(f"graph[{r['id']}] free {(r['whole'] + r['split']) // MIB} by {r.get('origin') or 'unknown (made before the hooks)'}" for r in big_free))
    return " | ".join(parts) if parts else "-"


def kind_of(row: Dict[str, Any]) -> str:
    """Who OWNS a private pool, from the caller that made it (``ORIGINS``): ``tag`` = a torch_memory_saver tag pool (``tag_mem_pool``: weights band / weights
    region / KV / cuda-graph scratch) or the one the saver makes for a region of its own ("entrypoint.py:85 __init__ < entrypoint.py:76 _ensure_initialized < entrypoint.py:24 region":
    the K/V ring and the states, 2,540 MiB at the Qwen's start of 24.12. -- it read "graph pools 910 booked, 3286 used" although the recordings held 746), ``graph`` = any other recorded maker (``graph_pool_handle`` / ``MemPool`` / ``capture_begin``), ``early`` = made before the hooks
    (the boot's weight chunk pools -- the PDFLIP-TAG-POOL occupancy lines name those per tag). The general / kept rows are not private."""
    if row.get("label") in ("general", "kept"):
        return str(row.get("label"))
    origin = str(row.get("origin") or "")
    if not origin:
        return "early"
    return "tag" if any(n in origin for n in ("tag_mem_pool", "tag_pool_scope", "_ensure_initialized")) else "graph"


def private_by_kind(rows: Sequence[Dict[str, Any]]) -> Dict[str, Dict[str, int]]:
    """Free bytes of the PRIVATE pools by owner kind (:func:`kind_of`): ``{kind: {pools, reserved, free}}`` -- the bytes ``empty_cache`` cannot return
    and nobody but the pool's own graph / tag can use (the ledger's DECOMP names them next to the booking that covers each kind)."""
    out: Dict[str, Dict[str, int]] = {}
    for r in rows:
        if r.get("label") != "graph":
            continue
        e = out.setdefault(kind_of(r), {"pools": 0, "reserved": 0, "free": 0})
        e["pools"] += 1
        e["reserved"] += int(r["reserved"])
        e["free"] += int(r["whole"]) + int(r["split"])
    return out


def kinds_text(rows: Sequence[Dict[str, Any]]) -> str:
    """``private free X MiB = tag a (n pools) + graph b (n) + early c (n)`` (MiB), '-' without private pools."""
    k = private_by_kind(rows)
    if not k:
        return "-"
    tot = sum(v["free"] for v in k.values())
    return f"private free {tot // MIB} MiB = " + " + ".join(
        f"{n} {k[n]['free'] // MIB} ({k[n]['pools']} pools, {k[n]['reserved'] // MIB} reserved)" for n in ("tag", "graph", "early") if n in k)


def totals(rows: Sequence[Dict[str, Any]]) -> Dict[str, int]:
    """Bytes by label: reserved / free (whole + split) of general, kept, graph, and the sum -- the split of 'reserved but unallocated'."""
    out = {"unalloc": 0}
    for lab in ("general", "kept", "graph"):
        sel = [r for r in rows if r["label"] == lab]
        out[lab + "_free"] = sum(r["whole"] + r["split"] for r in sel)
        out[lab + "_whole"] = sum(r["whole"] for r in sel)
        out[lab + "_maxblk"] = max([r["max_free_block"] for r in sel] or [0])
        out["unalloc"] += out[lab + "_free"]
    return out


def growth_since_first(rows: Sequence[Dict[str, Any]], now: float) -> Optional[Dict[str, Any]]:
    """§88 (L1: the graph/tag pools' free bytes grew by 1.07 GiB after the capture, allocated flat, nobody named the pools): the first call fixes the
    BASELINE (pool id -> reserved); later calls return the pools that are NEW since (id, label, reserved / allocated / free MiB, first-seen age, the streams'
    creators) and the growth of the old ones. Pure but for STATE['base'] / STATE['first_seen']. None until a baseline exists."""
    # review 88-1: the kept pass pool is its own row on the line, never a "new pool" -- it comes and goes with every lend and would dilute the graph/tag attribution
    cur = {r["id"]: r for r in rows if r["label"] == "graph"}
    kept = [r for r in rows if r["label"] == "kept"]
    base = STATE.get("base")
    if base is None:
        STATE["base"] = {k: int(v["reserved"]) for k, v in cur.items()}
        STATE["first_seen"] = {}
        return None
    fs: Dict[str, float] = STATE["first_seen"]
    new = []
    for k, r in cur.items():
        if k in base:
            continue
        fs.setdefault(k, float(now))
        free = int(r["whole"]) + int(r["split"])
        new.append({"id": k, "label": r["label"], "reserved": int(r["reserved"]), "allocated": int(r["allocated"]), "free": free,
                    "age_s": float(now) - fs[k], "streams": list(r.get("stream_ids", ())), "origin": r.get("origin", "")})
    new.sort(key=lambda e: -e["reserved"])
    grown = sum(max(0, int(cur[k]["reserved"]) - int(base[k])) for k in base if k in cur)
    out = {"pools": len(new), "reserved_mib": sum(e["reserved"] for e in new) / MIB, "free_mib": sum(e["free"] for e in new) / MIB, "alloc_mib": sum(e["allocated"] for e in new) / MIB,
           "grown_existing_mib": grown / MIB, "new": new,
           "kept_pools": len(kept), "kept_reserved_mib": sum(int(r["reserved"]) for r in kept) / MIB,
           "kept_free_mib": sum(int(r["whole"]) + int(r["split"]) for r in kept) / MIB}
    return out


def growth_text(g: Optional[Dict[str, Any]], top: int = TOP_NEW) -> str:
    if g is None:
        return "since first census: baseline taken"
    names = []
    try:
        from flliper.srt import formhp_pfpool as _pp

        lab = _pp.stream_label
    except Exception:  # noqa: BLE001 -- no module: the raw handle
        lab = lambda h: hex(int(h))   # noqa: E731
    for e in g["new"][:max(0, int(top))]:
        sts = ",".join(str(lab(h)) for h in e["streams"]) or "-"
        names.append(f"{e['label']}[{e['id']}]={e['reserved'] // MIB}/{e['allocated'] // MIB} free {e['free'] // MIB} age {e['age_s']:.0f}s "
                     f"{('by:' + e['origin'] + ' ') if e.get('origin') else ''}st:{sts}")
    return (f"since first census: {g['pools']} NEW private pool(s) reserved {g['reserved_mib']:.0f} MiB free {g['free_mib']:.0f} MiB (allocated {g['alloc_mib']:.0f}), "
            f"old pools grew {g['grown_existing_mib']:.0f} MiB"
            + (f" | kept pass pool(s) apart: {g['kept_pools']} reserved {g['kept_reserved_mib']:.0f} MiB free {g['kept_free_mib']:.0f} MiB" if g.get("kept_pools") else "")
            + (" | new: " + "; ".join(names) if names else ""))


def sample(segments: Optional[Sequence[Any]], device: Optional[int], kept_ids: Optional[Iterable[Any]] = None, now: Optional[float] = None,
           log: bool = True) -> Optional[List[Dict[str, Any]]]:
    """``FORMHP-POOLS`` on a segment list somebody else just read (no snapshot of its own). At most one per ``PERIOD_S``; returns the rows when a
    line was due, else None. Never raises."""
    t = time.monotonic() if now is None else float(now)
    if t - float(STATE["t"]) < PERIOD_S:
        return None
    try:
        t0 = time.perf_counter()
        rows = pool_rows(segments, device, kept_ids)
        us = (time.perf_counter() - t0) * 1e6
        tot = totals(rows)
    except Exception as exc:  # noqa: BLE001 -- an instrument
        logger.debug("%s census failed: %s", MARK, exc)
        return None
    STATE["t"] = t
    STATE["lines"] = int(STATE["lines"]) + 1
    STATE["last"] = {"rows": rows, "totals": tot, "t": t}
    gtxt = ""
    try:   # §88: the NEW pools since the first census named, and the slots-vs-plan feature fed
        g = growth_since_first(rows, t)
        STATE["growth"] = g
        gtxt = " | " + growth_text(g)
        from flliper.srt import formhp_slots_budget as _sb

        _sb.sample(g, tot["general_free"] / MIB)
    except Exception as exc:  # noqa: BLE001 -- an instrument
        logger.debug("%s growth failed: %s", MARK, exc)
    if log:
        logger.info("%s unallocated %d MiB = general %d (whole %d, largest block %d) + kept pass pool %d (largest block %d) + graph/tag pools %d | %s "
                    "(reserved/allocated per pool id, MiB; whole = wholly free segments empty_cache can return, only general; split = free beside a live "
                    "block; walk %.0f us on the stream census's segment list; n=%d; §85)%s | by owner (formhp-vram-1107): %s", MARK, tot["unalloc"] // MIB, tot["general_free"] // MIB,
                    tot["general_whole"] // MIB, tot["general_maxblk"] // MIB, tot["kept_free"] // MIB, tot["kept_maxblk"] // MIB,
                    tot["graph_free"] // MIB, rows_text(rows), us, STATE["lines"], gtxt, kinds_text(rows))
        say_holes(segments, device, t)
    return rows


def _packed(blocks: Sequence[int], seg: int) -> int:
    """How many segments of ``seg`` bytes these blocks fill, the largest first, each into the first one with room."""
    left: List[int] = []
    for b in sorted(blocks, reverse=True):
        i = next((i for i, r in enumerate(left) if r >= b), None)
        if i is None:
            left.append(seg)
            i = len(left) - 1
        left[i] -= b
    return len(left)


def holes(segments: Optional[Sequence[Any]], device: Optional[int] = None) -> Dict[str, Any]:
    """Pure: the general pool's free bytes in fixed segments that hold a live block -- nobody gets them back: ``empty_cache`` returns whole segments, and the bytes serve their own stream only. ``free`` /
    ``segs``; ``kinds``: {"small" (2 MiB) | "pack" (``pack`` bytes, torch's 20 MiB or what the start asked for: requests of 1 to 10) | "own" (one request's): [segments, live, free]}; ``streams``:
    {handle: [segments, live, free]}; ``top``: the largest holes [(free, total, live blocks, largest live block, stream)]; ``less``: how many bytes the packed segments would need less at
    :data:`PACK_SEG_LEAST` each (their live blocks packed anew, stream by stream; 0 where they have that size)."""
    from flliper.srt import formhp_expandable as _fx

    size = _fx.pack_mib() * MIB
    out: Dict[str, Any] = {"free": 0, "segs": 0, "kinds": {}, "streams": {}, "top": [], "less": 0, "pack": size}
    pack: Dict[int, List[int]] = {}
    n_pack: Dict[int, int] = {}
    for seg in segments or ():
        if not isinstance(seg, dict) or "total_size" not in seg or _pid(seg) != (0, 0) or seg.get("is_expandable"):
            continue
        if device is not None and int(seg.get("device", device)) != int(device):
            continue
        total, active, st = int(seg["total_size"]), int(seg.get("active_size", 0) or 0), int(seg.get("stream", 0) or 0)
        if active <= 0:
            continue                                                            # (a whole one: empty_cache's)
        live = [int(b.get("size", 0) or 0) for b in seg.get("blocks") or () if b.get("state") != "inactive"]
        free, kind = total - active, "small" if total <= SMALL_SEG else "pack" if total == size else "own"
        out["free"] += free
        out["segs"] += 1
        for d, k in ((out["kinds"], kind), (out["streams"], st)):
            r = d.setdefault(k, [0, 0, 0])
            r[0], r[1], r[2] = r[0] + 1, r[1] + active, r[2] + free
        if free:
            out["top"].append((free, total, len(live), max(live, default=active), st))
        if kind == "pack":
            pack.setdefault(st, []).extend(live)
            n_pack[st] = n_pack.get(st, 0) + 1
    out["top"] = sorted(out["top"], reverse=True)[:HOLES_SEGS]
    out["less"] = sum(max(0, n_pack[st] * size - _packed(b, PACK_SEG_LEAST) * PACK_SEG_LEAST) for st, b in pack.items()) if size > PACK_SEG_LEAST else 0
    return out


def holes_text(h: Dict[str, Any], label: Any = hex) -> str:
    m = lambda b: round(b / MIB)  # noqa: E731
    size = m(h["pack"])
    kinds = {"small": "of 2 MiB", "pack": f"of {size} MiB (requests of 1 to 10)", "own": "of one request's size"}
    streams = sorted(h["streams"].items(), key=lambda x: -x[1][2])
    rest = streams[HOLES_STREAMS:]
    return (f"{m(h['free'])} MiB free beside live blocks in {h['segs']} segments of the general pool | "
            + ", ".join(f"{kinds[k]}: {h['kinds'][k][0]} with {m(h['kinds'][k][1])} live and {m(h['kinds'][k][2])} free" for k in kinds if k in h["kinds"])
            + (f"; at {PACK_SEG_LEAST // MIB} instead of {size} MiB the packed ones would take {m(h['less'])} less" if h["pack"] > PACK_SEG_LEAST else "") + " | by stream: "
            + ", ".join(f"{label(st)} {m(f)} in {n}" for st, (n, _l, f) in streams[:HOLES_STREAMS]) + (f", {len(rest)} more {m(sum(r[2] for _s, r in rest))}" if rest else "")
            + " | the largest: " + ", ".join(f"{m(f)} of {m(t)} ({n} live, up to {m(b)}; {label(st)})" for f, t, n, b, st in h["top"]))


def say_holes(segments: Optional[Sequence[Any]], device: Optional[int], t: float) -> Optional[Dict[str, Any]]:
    """``FORMHP-HOLES`` beside a ``FORMHP-POOLS`` line. Never raises."""
    last = STATE.get("holes") or (-1e18, -1 << 40)
    if t - last[0] < HOLES_PERIOD_S:
        return None
    try:
        t0 = time.perf_counter()
        h = holes(segments, device)
        if abs(h["free"] - last[1]) < HOLES_MOVE_MIB * MIB:
            return None
        STATE["holes"] = (t, h["free"])
        try:
            from flliper.srt.formhp_pfpool import stream_label as label
        except Exception:  # noqa: BLE001 -- without the names of the streams' makers
            label = hex
        logger.info("FORMHP-HOLES %s (walk %.0f us, no snapshot of its own; a line a minute at the most, and only when %d MiB have moved)", holes_text(h, label), (time.perf_counter() - t0) * 1e6, HOLES_MOVE_MIB)
        return h
    except Exception as exc:  # noqa: BLE001 -- an instrument
        logger.debug("FORMHP-HOLES failed: %s", exc)
        return None


def oom_verdicts(rows: Sequence[Dict[str, Any]], need: int) -> Dict[str, Any]:
    """Pure: for a failed request of ``need`` bytes, per label whether ANY free block of that pool is large enough (``serves``), and the bytes
    ``empty_cache`` could hand back (wholly free segments of the general pool). ``verdict`` names the one-line reading."""
    need = int(need)
    tot = totals(rows)
    serves = {lab: tot[lab + "_maxblk"] >= need for lab in ("general", "kept", "graph")}
    releasable = tot["general_whole"]
    if serves["kept"]:
        verdict = "a free block of the kept pass pool was large enough -- the request went to the driver for another reason (stream / pending free)"
    elif serves["general"]:
        verdict = "only the general pool had a block large enough: a pass routed into the kept pool cannot use it (other pool), the failed cudaMalloc does not flush it"
    elif releasable >= need:
        verdict = "no free block anywhere is large enough, but empty_cache could return the wholly free general segments"
    else:
        verdict = "no free block anywhere is large enough and the cache holds nothing to return: the free bytes are fragments or sit in graph pools"
    return {"serves": serves, "releasable": releasable, "verdict": verdict, "totals": tot}


def _dump_path(n: int) -> str:
    base = str(os.environ.get("FLLIPER_PDFLIP_EVIDENCE_DIR", "") or "").strip() or "/tmp"
    return os.path.join(base, f"formhp-oom-pools-{os.getpid()}-{n}.pickle")


def on_oom(device: Any = None, alloc: int = 0, kept_ids: Optional[Iterable[Any]] = None, torch_mod: Any = None) -> Optional[Dict[str, Any]]:
    """The OOM observer's census (see the module note): the segment list now, the pools' split of the unallocated bytes, the verdict for the failed
    request, and -- for the first OOM_MAX_DUMPS OOMs of the process -- the snapshot pickle. Returns the verdict dict (None when not taken). Never raises."""
    if int(STATE["oom_lines"]) >= OOM_MAX_LINES:
        return None
    try:
        torch = torch_mod
        if torch is None:
            import torch  # noqa: F811
        if kept_ids is None:
            try:
                from flliper.srt import formhp_pfpool as _pp

                kept_ids = _pp.kept_pool_ids()
            except Exception:  # noqa: BLE001 -- no kept pools: none named
                kept_ids = ()
        dev = device if (device is None or isinstance(device, int)) else getattr(device, "index", None)
        t0 = time.perf_counter()
        try:   # §87-D: the line needs segments and blocks only; the allocation traces (history, stacks) are the pickle's business and cost hundreds of ms here
            segs = torch.cuda.memory_snapshot(include_traces=False)
        except TypeError:   # an older torch: no argument
            segs = torch.cuda.memory_snapshot()
        rows = pool_rows(segs, dev, kept_ids)
        v = oom_verdicts(rows, int(alloc))
        path = "-"
        if int(STATE["oom_dumps"]) < OOM_MAX_DUMPS:
            STATE["oom_dumps"] = int(STATE["oom_dumps"]) + 1
            path = _dump_path(int(STATE["oom_dumps"]))
            try:
                torch.cuda.memory._dump_snapshot(path)
            except Exception as exc:  # noqa: BLE001 -- the census line stands
                path = f"- (dump failed: {type(exc).__name__}: {exc})"
        ms = (time.perf_counter() - t0) * 1e3
        STATE["oom_lines"] = int(STATE["oom_lines"]) + 1
        STATE["last_oom"] = v
        tot = v["totals"]
        logger.error("%s need=%d MiB: unallocated %d MiB = general %d (whole %d, largest block %d) + kept pass pool %d (largest block %d) + graph/tag pools "
                     "%d | serves general=%s kept=%s graph=%s, empty_cache could return %d MiB | %s | %s | snapshot %s (%.0f ms; one census at the OOM, "
                     "not CACHE_PINS; n=%d; §85)", MARK_OOM, int(alloc) // MIB, tot["unalloc"] // MIB, tot["general_free"] // MIB, tot["general_whole"] // MIB,
                     tot["general_maxblk"] // MIB, tot["kept_free"] // MIB, tot["kept_maxblk"] // MIB, tot["graph_free"] // MIB,
                     v["serves"]["general"], v["serves"]["kept"], v["serves"]["graph"], v["releasable"] // MIB, v["verdict"], rows_text(rows), path, ms,
                     STATE["oom_lines"])
        return v
    except Exception as exc:  # noqa: BLE001 -- an instrument at an OOM never adds a second failure
        try:
            logger.debug("%s census failed: %s", MARK_OOM, exc)
        except Exception:  # noqa: BLE001
            pass
        return None


def reset_for_tests() -> None:
    STATE.update(t=-1e18, lines=0, oom_lines=0, oom_dumps=0, last=None, last_oom=None, base=None, first_seen={}, growth=None, holes=None)
    ORIGINS.clear()
    _HOOKED[0] = False
