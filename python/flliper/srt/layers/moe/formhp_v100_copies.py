# SPDX-License-Identifier: Apache-2.0
"""qwen-1224 / nemochonk-422b-1224: the copies a V100's lane loader puts into its arena, from the claim of their row to the switch that makes them a home. One file for every tree and every kind of loader.

A card hears from the host on two ways: the control records (what the tables change; taken over at its next round boundary, one outstanding) and the lane (loads; served at once by the lane's thread). Device,
24.12.2026 (Qwen, start 15): the V100b refused a switch because its own loader had given the fresh copy back. Start 13 and 14 have the same place without the check: their switch went through, the row was
empty and the expert's share was missing in every sum, without a word. The rules:

  1. WHO LIES WHERE SAYS THE ARENA. The book (``PeerSwapData._shadow``) says which copies are whole, no more: its word about a row an expert once lived in is no reason to give back the copy he has in another one.
  2. A COPY IS THE LOADER'S until the tables make it a home. A record releases who LIVED here, never a copy -- whatever card it names for the expert, however late it is read. The loader itself gives a copy back
     when its row or its expert is loaded anew (the group it came for was dropped).
  3. The book has no word about a home, none about who left, none of a load that was refused.
  4. What the tables give this card must lie in the rows they name (:func:`gap`): asked for every expert a record brings, for its layers behind every switch, and once a minute for all of them, idle or not
     (:func:`look`, the line ``FORMHP-V100-HOLDS``).
  5. Who is missing is read again, from the card's own form file into the row the tables name (:func:`mend`, at the next round boundary; :func:`bring`, for a record whose bytes did not come). It is a defect every
     time and named as one -- survived instead of silent (start 14) or the server's end (start 15). Each card proves it once, when its lane is attached: a home is taken out, found missing and read back bit for bit.
  6. What stands in the card's two tables (expert -> row, row -> expert) is what this process wrote into them (v100-1224): the same look reads both back. Until 24.12.2026 every record wrote every layer it named
     anew, which put a wrong entry right within a second and said nothing; now only what changes is written, so a wrong entry is looked for, named and written again (:func:`on_card`, :func:`rewrite`).
  7. What lies in a row is his own bytes (v100-1225): one home at a time is held against its record (formhp_v100_bytes); who is found otherwise gives his row up and is read again as in 5. And a record makes a home
     only of a copy that is whole: where one names a copy whose bytes are on their way, the rounds wait for them on the card and the log names it (:func:`behind_its_bytes`).

The host does not let the two ways cross in the first place: ``HostControl.late_experts_open`` (no load of an expert while a V100 has not taken over the record that moved him), beside ``vacated_unsettled`` for the
rows. Loads and records never run at the same time on the card (``formhp_bufswap_peer._PEER_LOCK``)."""

from __future__ import annotations

import contextlib
import logging
import os
import sys
import time
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

import numpy as np

from flliper.srt.layers.moe import formhp_peer_ram as PR

logger = logging.getLogger(__name__)
MARK = "FORMHP-V100-HOLDS"
#: seconds between two looks at the whole card (0 = none)
LOOK_ENV, LOOK_S = "FLLIPER_FORMHP_V100_LOOK_S", 60.0
#: an entry of the card's tables that differs is looked at again after this many seconds before it counts
AGAIN_S = 1.0
#: who is missing is read again (default); 0 = named only, and a record without its bytes is refused
MEND_ENV = "FLLIPER_FORMHP_V100_MEND"
FREE, LENT = 0, 3             # (formhp_arena_1cat: FREE, LANDED, LIVE, LENT)


def coming(data: Any) -> Dict[Tuple[int, int], int]:
    """(layer, expert) -> row of the copies the loader has begun and not booked yet: claimed in the arena, their bytes on the way. A copy is in here BEFORE its row is claimed and leaves AFTER it is booked: whoever
    asks this first and the book then finds it in one of them."""
    c = getattr(data, "_coming", None)
    if c is None:
        c = data._coming = {}
    return c


def is_copy(data: Any, layer: int, expert: int, row: int) -> bool:
    """What lies in that row is the loader's copy of the expert: on its way, or whole and waiting for its switch."""
    k, r = (int(layer), int(expert)), int(row)
    return coming(data).get(k) == r or (getattr(data, "_shadow", None) or {}).get(k) == r


def strike(data: Any, layer: int, expert: int, row: Optional[int] = None) -> None:
    """The book has no word about that expert any more (with ``row``: none that he lies in that row)."""
    l, e = int(layer), int(expert)
    sh, at = getattr(data, "_shadow", None), getattr(data, "_shadow_at", None)
    r = sh.get((l, e)) if sh is not None else None
    if r is not None and (row is None or int(r) == int(row)):
        del sh[(l, e)]
    for x in {r, row} - {None}:
        if at is not None and (row is None or int(x) == int(row)) and at.get((l, int(x))) == e:
            del at[(l, int(x))]


def _give_back(ld: Any, layer: int, expert: int) -> None:
    """An orphan: the copy of a group the host dropped. A home is never given back (``discard`` says no), an expert the arena does not hold neither."""
    PR.through(ld.data, ((layer, expert),))
    disc = getattr(ld.data, "discard", None)
    if disc is not None and disc(layer, expert):
        ld.orphans_dropped += 1
    coming(ld.data).pop((layer, expert), None)


def claim(ld: Any, layer: int, expert: int, row: int, put: Callable[[], Any], note: Callable[..., None]) -> Any:
    """The loader ``ld`` puts a copy of the expert into the row: ``put()`` claims it in the arena and issues the bytes. Before: orphans in that row and of that expert go back (rules 1 and 2), the book notes the row
    (``note`` = shadow_claim). A load the arena refuses leaves no word behind."""
    d, l, e, r = ld.data, int(layer), int(expert), int(row)
    if d is None:                                             # a loader without the card's book (nothing of it can be switched without a copy)
        return put()
    at, where = getattr(d, "_shadow_at", None), getattr(ld.ing, "local_of", None)
    k = at.get((l, r)) if at is not None else None
    if k is not None and int(k) != e:
        if where is None or where(l, int(k)) == r:
            _give_back(ld, l, int(k))
        strike(d, l, int(k), r)
    if (l, e) in coming(d) or (l, e) in (getattr(d, "_shadow", None) or ()):
        _give_back(ld, l, e)
        strike(d, l, e)
    note(d, l, e, r)
    way = coming(d)
    way[(l, e)] = r
    try:
        return put()
    except BaseException:
        way.pop((l, e), None)
        strike(d, l, e, r)
        raise


def booked(ld: Any, cmd: Any, book: Callable[[Any, Any], None]) -> None:
    """The bytes are there: the copy is whole, the switch may name it (``book`` = shadow_book). One that was given back on its way is no copy: the loader answers FAIL."""
    k, way = (int(cmd.layer), int(cmd.expert)), coming(ld.data)
    if way.get(k) == int(cmd.dst_row) and k in (getattr(ld.data, "_early", None) or ()):
        ld.data._early.discard(k)                             # (a record has made him at home here before his bytes were whole: no word about a home, rule 3)
        del way[k]
        return
    if way.get(k) != int(cmd.dst_row):
        raise RuntimeError(f"layer {k[0]} expert {k[1]}: the copy in row {int(cmd.dst_row)} was given back on its way (its row or its expert was loaded anew)")
    book(ld.data, cmd)
    del way[k]


def broke(ld: Any, cmd: Any) -> None:
    """The bytes did not come, and that is known only now (the engine's lane, formhp_peer_ram): the arena has had the copy in the row since the load began. The row is free again, no word about the expert is left."""
    k = (int(cmd.layer), int(cmd.expert))
    if coming(ld.data).get(k) == int(cmd.dst_row):
        _give_back(ld, *k)
        strike(ld.data, *k)


def behind_its_bytes(hooks: Any, who: List[Tuple[int, int]], seq: int) -> None:
    """Record ``seq`` makes homes of copies whose bytes are still on their way. The host names a copy only after this card has answered that it is whole, so this is a defect every time: named, and the rounds' stream
    waits for the one the bytes come on."""
    st, w = _stream(hooks.ing), _writes_on(hooks.data)
    if st is not None and w is not None:
        st.wait_stream(w)
    hooks.data.__dict__.setdefault("_early", set()).update(who)
    hooks.stats["early"] = hooks.stats.get("early", 0) + len(who)
    logger.error("%s DEFECT survived: record %d makes %d expert(s) at home here whose bytes are still on their way (%s); the next round waits for them on the card (%d since the boot)", MARK, int(seq), len(who),
                 ", ".join(f"({l}, {e})" for l, e in who[:6]), hooks.stats["early"])


def came_to_nothing(hooks: Any, layer: int, expert: int) -> bool:
    """A record names the copy of the expert, and its bytes are on their way. One that comes out of the RAM is on no stream of this card but the engine's (formhp_peer_ram): it is waited for here, before the record
    changes anything. True = it broke. Half an expert is nobody: his row is given back, and the record needs his bytes another way (:func:`bring`) or is refused."""
    if not PR.through(hooks.data, ((layer, expert),)):
        return False
    _out(hooks, layer, expert, _stream(hooks.ing))
    return True


def make_way(data: Any, ing: Any, layer: int, expert: int, row: int) -> None:
    """Another writer of this card's rows (the cascade's LAND) brings the expert into that row: whoever lies there without being at home (a copy, a dropped job's landing) goes back, and so does the expert's own copy in
    another row. A home stays (``discard`` says no) and the LAND is refused by name."""
    l, e, r = int(layer), int(expert), int(row)
    own, at = ing.owner[l], ing.local_of(l, e)
    k = int(own[r]) if 0 <= r < own.size and int(ing.state[l][r]) != FREE else -1
    PR.through(data, ((l, e), (l, k)))
    for x in {e if at is not None and int(at) != r else -1, k if k != e else -1} - {-1}:
        if data.discard(l, x):
            coming(data).pop((l, x), None)
            strike(data, l, x)


def places(ing: Any, layers: Iterable[int], n_experts: int) -> np.ndarray:
    """[layers, experts]: the row every expert lies in on this card, -1 = in none. (All layers in one look: a table record asks twice, and the round waits.)"""
    ls = [int(l) for l in layers]
    out = np.full((len(ls), int(n_experts)), -1, np.int32)
    held = [(i, ing.owner[l], ing.state[l]) for i, l in enumerate(ls) if ing.owner.get(l) is not None]
    if held:
        n = np.array([own.size for _i, own, _st in held])
        own = np.concatenate([own for _i, own, _st in held])
        k = np.flatnonzero((own >= 0) & (np.concatenate([st for _i, _own, st in held]) != FREE))
        out[np.repeat([i for i, _own, _st in held], n)[k], own[k]] = (np.arange(own.size) - np.repeat(np.cumsum(n) - n, n))[k]
    return out


def onto_card(to: Any, rows: np.ndarray) -> None:
    """``rows`` over this stretch of a table on the card, on the current stream, in one copy that nobody waits for: out of page-locked memory (``formhp_pin_fallback.pinned``; where the driver registers no more it is
    waited for)."""
    import torch

    from flliper.srt.formhp_pin_fallback import pinned

    t, behind = torch.from_numpy(rows), False
    if to.is_cuda:
        t, behind = pinned(t, "v100.tables")
    to.copy_(t, non_blocking=behind)


def gap(ing: Any, tier_of: np.ndarray, slot_of: np.ndarray, tier: int, layers: Iterable[int], at: Optional[np.ndarray] = None) -> List[Tuple[int, int, int, Optional[int]]]:
    """(layer, expert, the row the tables name, the row he lies in or None) of every expert the tables give this card and who does not lie where they say. The windows' lookups come by ROW: an empty one, or somebody
    else's, adds nothing to the sum of anybody who asked for him. A row that is LENT (an image phase, a stage of PF2b: no round asks this card, its residents come home into the same rows) is nobody's loss."""
    ls = np.fromiter((int(l) for l in layers), np.int64)
    if not ls.size:
        return []
    if at is None:
        at = places(ing, ls, tier_of.shape[1])
    i, e = np.nonzero(tier_of[ls] == int(tier))
    r = slot_of[ls[i], e].astype(np.int64)
    out: List[Tuple[int, int, int, Optional[int]]] = []
    for k in np.flatnonzero(at[i, e] != r).tolist():
        l, st = int(ls[i[k]]), ing.state.get(int(ls[i[k]]))
        if st is not None and 0 <= r[k] < st.size and int(st[r[k]]) == LENT:
            continue
        out.append((l, int(e[k]), int(r[k]), int(at[i[k], e[k]]) if at[i[k], e[k]] >= 0 else None))
    return out


def tables(tier_map: Any) -> Tuple[np.ndarray, np.ndarray]:
    """(tier_of, slot_of) in host memory: the map's own host copy (kept current by ``apply_cells``, no word to the card), or what a stand-in has."""
    fn = getattr(tier_map, "host_tables", None)
    t, s = fn()[:2] if callable(fn) else (tier_map.tier_of, tier_map.slot_of)
    return t.detach().cpu().numpy(), s.detach().cpu().numpy()


def clock(data: Any, ms: float, what: str) -> None:
    """What a record costs this card: the last 512 of each part, told by the minute's line."""
    t = data.__dict__.setdefault("_v100_ms", {}).setdefault(what, [])
    t.append(float(ms))
    if len(t) > 512:
        del t[:256]


#: a boundary that got the lane's lock within so many milliseconds did not stand there
STOOD_MS = 0.05


def stood(data: Any, ms: float) -> None:
    """How long the thread of the rounds stood at the lane's lock (``formhp_bufswap_peer._PEER_LOCK``) at a boundary: told, and counted anew, by the minute's line."""
    if ms > STOOD_MS:
        s = data.__dict__.setdefault("_stood", [0, 0.0, 0.0])
        s[0], s[1], s[2] = s[0] + 1, s[1] + float(ms), max(s[2], float(ms))


def names(miss: List[Tuple[int, int, int, Optional[int]]], n: int = 6) -> str:
    return ", ".join(f"({l}, {e}) -> row {r}, lies in {'none' if at is None else at}" for l, e, r, at in miss[:n]) + (f" and {len(miss) - n} more" if len(miss) > n else "")


def on_card(ld: Any) -> Dict[Tuple[str, int, int], Tuple[int, int]]:
    """{(table, layer, entry): (what the card says, what was written)} of every entry of the two tables on the card that says something else than this process last wrote there. Read on the loader's own stream."""
    import torch

    ing, hooks, st = ld.ing, getattr(ld.data, "_hooks", None), getattr(ld, "stream", None)
    host, names_ = getattr(ing, "_g2l_host", None), getattr(getattr(hooks, "adapter", None), "_id_host", None)
    if host is None or names_ is None:
        return {}
    with torch.cuda.stream(st) if st is not None else contextlib.nullcontext():
        rows, ids = ing.x.g2l.cpu().numpy(), {l: t.cpu().numpy() for l, t in hooks.adapter._id_table.items()}
    out = {("expert", l, int(e)): (int(rows[i, e]), int(host[i, e])) for l, i in ing.x.li.items() for e in np.flatnonzero(rows[i] != host[i])}
    out.update({("row", l, int(r)): (int(v[r]), int(names_[l][r])) for l, v in ids.items() for r in np.flatnonzero(v != names_[l])})
    return out


def rewrite(hooks: Any) -> None:
    """Both tables onto the card, every layer, whatever was written there before."""
    ing, ad, t = hooks.ing, hooks.adapter, tables(hooks.tier_map)[0]
    ing._g2l_host[:] = -2                                     # (nothing a row can say: every one of them differs)
    for l in ad._id_host:
        ad._id_host[l] = np.full_like(ad._id_host[l], -2)
    ing.sync_g2l(sorted(ing.owner), t, int(hooks.tier), stream=_stream(ing))
    ad.refresh_ids(sorted(ad._id_host), ing.owner)


def look(ld: Any, now: Optional[float] = None) -> Optional[Dict[str, int]]:
    """Once every ``LOOK_S`` seconds on the lane's thread, idle or under load: what the tables give this card against what it holds, one line; a difference is an ERROR line with the names. None = not due."""
    now = time.monotonic() if now is None else float(now)
    if now < float(ld.__dict__.get("_look_at", 0.0)):
        return None
    try:
        every = float(os.environ.get(LOOK_ENV, "") or LOOK_S)
    except ValueError:
        every = LOOK_S
    ld._look_at = now + every if every > 0 else float("inf")
    d = ld.data
    tm, ing = getattr(d, "tier_map", None), ld.ing
    if every <= 0 or tm is None or not isinstance(getattr(ing, "owner", None), dict):
        return None
    differs, first = on_card(ld), ld.__dict__.pop("_differs", None)
    if differs and first is None:                             # what a record has just written may still be on its way: the same entries, once more
        ld._differs, ld._look_at = differs, now + AGAIN_S
        return None
    differs = {k: v for k, v in differs.items() if (first or {}).get(k) == v}
    tier = int(d.my_tier)
    t, s = tables(tm)
    miss = gap(ing, t, s, tier, range(t.shape[0]))
    by_table = int((t == tier).sum())
    book, way, copies, nobody = getattr(d, "_shadow", None) or {}, coming(d), 0, 0
    lent = sum(int((st == LENT).sum()) for st in ing.state.values())
    for l, own in ing.owner.items():
        r = np.flatnonzero((ing.state[l] != FREE) & (own >= 0))
        r = r[t[l][own[r]] != tier]                           # what lies here and lives elsewhere
        mine = sum(is_copy(d, l, own[q], q) for q in r.tolist())
        copies, nobody = copies + mine, nobody + int(r.size) - mine
    got = dict(tables=by_table, missing=len(miss), copies=copies, coming=len(way), book=len(book), nobody=nobody, orphans=int(ld.orphans_dropped), lent=lent)
    ld._looks = int(ld.__dict__.get("_looks", 0)) + 1
    ms = {k: sorted(v) for k, v in (d.__dict__.get("_v100_ms") or {}).items() if v}
    at_lock = d.__dict__.pop("_stood", None)
    cost = "; ".join(f"{k} {v[len(v) // 2]:.2f} ms, p90 {v[int(0.9 * (len(v) - 1))]:.2f} ({len(v)})" for k, v in ms.items())
    line = (f"{MARK} seat={getattr(d, 'seat', '?')} tier={tier}: the tables give this card {by_table} experts, {by_table - len(miss)} lie in the row they name, {len(miss)} do not; beside them {copies} copies "
            f"({len(way)} on their way, book {len(book)}), {nobody} rows of nobody; given back as orphans {got['orphans']}{f"; {lent} rows lent" if lent else ""}{f"; a record: {cost}" if cost else ""}{f"; {at_lock[0]} boundaries stood behind the lane's loads, {at_lock[1]:.1f} ms in all, {at_lock[2]:.1f} the longest" if at_lock else ""} (look {ld._looks}, every {every:.0f} s: {LOOK_ENV}); its tables on the card: {f'{len(differs)} entries differ' if differs else 'as written'}")
    lk = d.__dict__.get("_bytes")
    line += lk.told() if lk is not None else ""
    got["differs"] = len(differs)
    if differs:
        d._to_rewrite = True                                  # (the next round boundary writes them again: at_boundary)
        logger.error("%s TABLES ON THE CARD: %d entries say something else than was written there, both tables are written again: %s", MARK, len(differs),
                     ", ".join(f"layer {l}, {what} {k}: {v} instead of {w}" for (what, l, k), (v, w) in list(differs.items())[:6]))
    if miss:
        d._to_mend = True                                     # (the next round boundary reads them again: at_boundary)
        logger.error("%s -- MISSING, their share is in no sum: %s", line, names(miss))
    else:
        logger.info("%s", line)
    return got


# ---- who is missing is read again --------------------------------------------------------------------------------------------------------------------------------------------------------------------
def _file(data: Any) -> Any:
    """The card's own form file (1Cat records, checked on a V100 when it was built), or None: a form without one, switched off, or a card that did not pass its proof."""
    if getattr(data, "_no_mend", False) or str(os.environ.get(MEND_ENV, "1")).strip().lower() in ("0", "false", "off", "no"):
        return None
    return getattr(getattr(data, "io", None), "form", None)


def _stream(ing: Any) -> Any:
    import torch

    return torch.cuda.current_stream(ing.dev) if torch.device(ing.dev).type == "cuda" else None


def _land(ing: Any, form: Any, items: List[Tuple[int, int, int]], stream: Any) -> List[Tuple[int, int]]:
    """``items`` (layer, expert, row) from the form file into those rows, on ``stream``: the bytes only, the card's maps are the caller's. -> who is there now"""
    done: List[Tuple[int, int]] = []
    n = max(1, int(getattr(form, "n_slots", 2)) // 2)
    for i in range(0, len(items), n):
        part = [x for x in items[i:i + n] if form.has(x[0], x[1])]
        for (l, e, r), rec in zip(part, form.get_many([(l, e) for l, e, _r in part])):
            if rec is None:
                continue
            try:
                ing.ingest_form(l, e, form.views(rec), slot=r, stream=stream)
                done.append((l, e))
            except Exception as exc:  # noqa: BLE001 -- this one stays missing, by name
                logger.error("%s layer %d expert %d could not be read into row %d: %s: %s", MARK, l, e, r, type(exc).__name__, str(exc)[:240])
            finally:
                if stream is None:
                    form.release_now(l, e)
                else:
                    import torch

                    ev = torch.cuda.Event()
                    ev.record(stream)
                    form.release_after(l, e, ev)
    return done


def _writes_on(data: Any) -> Any:
    """The stream this card's loader writes its copies on (None: a card without one)."""
    st = getattr(getattr(data, "io", None), "stream", None)
    if st is None:
        bp = sys.modules.get(__name__.rsplit(".", 1)[0] + ".formhp_bufswap_peer")
        st = getattr((getattr(bp, "_PEER", None) or {}).get(id(data)), "stream", None)
    return st


def _out(hooks: Any, layer: int, expert: int, stream: Any) -> None:
    """Whoever lies there without being at home there: his row is free, nobody's book names him. A former resident goes on the round's stream, where he was read. The loader's copy goes on the LOADER's, where its bytes
    were written and may still be on their way: the row's event then stands behind the copy's last byte, and what is read into the row next waits for it. On the round's stream it stood in
    front of it: the old copy could land over the expert just read again, or in a row whose memory was gone."""
    data = hooks.data
    at = hooks.ing.local_of(layer, expert)
    copy = at is not None and is_copy(data, layer, expert, int(at))
    PR.through(data, ((layer, expert),))
    hooks.ing.release(layer, expert, stream=(_writes_on(data) or stream) if copy else stream)
    coming(data).pop((layer, expert), None)
    strike(data, layer, expert)


def bring(hooks: Any, rows: Any, why: str) -> bool:
    """A record gives this card experts whose bytes no way has brought (``rows`` = its cells of them): from the form file into the rows it names, before the tables change. All of them -- or none, and the refusal stands."""
    form, ing, t0 = _file(hooks.data), hooks.ing, time.perf_counter()
    items = [(int(c[0]), int(c[1]), int(c[3])) for c in rows if ing.local_of(int(c[0]), int(c[1])) != int(c[3])]
    if form is None or not items or len({(l, r) for l, _e, r in items}) < len(items):
        return False
    if not all(l in ing.owner and 0 <= r < ing.owner[l].size and int(ing.state[l][r]) == FREE and form.has(l, e) for l, e, r in items):
        return False                                          # (somebody still lives there: his leave is in the same record, its bytes had to come another way)
    st = _stream(ing)
    for l, e, _r in items:
        if ing.local_of(l, e) is not None:                    # he lies in another row
            _out(hooks, l, e, st)
    done = _land(ing, form, items, st)
    if len(done) < len(items):
        for l, e in done:
            ing.release(l, e, stream=st)
        return False
    hooks.stats["read_again"] = hooks.stats.get("read_again", 0) + len(done)
    logger.error("%s DEFECT survived: %d expert(s) entered this card without their bytes and were read from its form file in %.1f ms (%s; %d since the boot) -- %s", MARK, len(done),
                 (time.perf_counter() - t0) * 1e3, ", ".join(f"({l}, {e}) -> row {r}" for l, e, r in items[:6]), hooks.stats["read_again"], why[:300])
    return True


def mend(hooks: Any, why: str, say: Callable[..., None] = logger.error) -> Optional[Dict[str, Any]]:
    """Everybody the tables give this card and who does not lie in his row is read from the form file into it: at a round boundary, on the round's stream. The rounds so far went without him, the next one has him.
    None = nobody is missing."""
    ing, data, tier, t0 = hooks.ing, hooks.data, int(hooks.tier), time.perf_counter()
    data._to_mend = False
    t, s = tables(hooks.tier_map)
    miss = gap(ing, t, s, tier, range(t.shape[0]))
    if not miss:
        return None
    form, st, items, taken = _file(data), _stream(ing), [], set()
    for l, e, r, at in miss if form is not None else ():
        own = ing.owner.get(l)
        if own is None or not 0 <= r < own.size or (l, r) in taken or not form.has(l, e):
            continue
        k = int(own[r]) if int(ing.state[l][r]) != FREE else -1
        if k >= 0 and int(t[l, k]) == tier and int(s[l, k]) == r:
            continue                                          # the tables give the row to two: nothing to mend here
        for x in {e if at is not None else -1, k} - {-1}:     # himself in another row, a stranger or a copy in his
            _out(hooks, l, x, st)
        taken.add((l, r))
        items.append((l, e, r))
    done = _land(ing, form, items, st) if items else []
    layers = sorted({m[0] for m in miss if m[0] in ing.owner})
    ing.sync_g2l(layers, t, tier, stream=st)
    hooks.adapter.refresh_ids(layers, ing.owner)
    left = gap(ing, t, s, tier, layers) + [m for m in miss if m[0] not in ing.owner]
    hooks.stats["read_again"] = hooks.stats.get("read_again", 0) + len(done)
    got = dict(missing=len(miss), read=len(done), left=len(left), ms=(time.perf_counter() - t0) * 1e3)
    say("%s MENDED (%s): %d expert(s) of the tables did not lie in their rows (%s); %d read again from the form file in %.1f ms, %d still missing%s; %d since the boot", MARK, why, got["missing"],
                 names(miss), got["read"], got["ms"], got["left"], f": {names(left)}" if left else "", hooks.stats["read_again"])
    return got


def at_boundary(data: Any) -> None:
    """The card's round boundary (its main thread, records and loads held off): what the last look found missing is read again, what it found wrong in the card's tables written again, and who lay in his row with
    other bytes than his record's (formhp_v100_bytes) gives it up and is read again."""
    hooks = getattr(data, "_hooks", None)
    if hooks is not None and data.__dict__.pop("_to_rewrite", False):
        rewrite(hooks)
    wrong = data.__dict__.pop("_wrong", None) or ()
    if hooks is not None and _file(data) is not None:         # (a card that cannot read him again keeps what it has: named every time it is looked at)
        for l, e, r in wrong:
            if hooks.ing.local_of(l, e) == r and _file(data).has(l, e):
                _out(hooks, l, e, _stream(hooks.ing))
    if hooks is not None and getattr(data, "_to_mend", False):
        mend(hooks, "wrong bytes" if wrong else "the last look")


def prove(hooks: Any) -> Optional[bool]:
    """Once, when the lane is attached and before it serves: a home is taken out of its row, the comparison must name him and only him, and he must come back bit for bit. A card that cannot says so and goes without
    (:func:`_file`: None). None = no form file, or nobody lives here."""
    import torch

    ing, data, tier = hooks.ing, hooks.data, int(hooks.tier)
    t, s = tables(hooks.tier_map)
    if _file(data) is None or gap(ing, t, s, tier, range(t.shape[0])):
        return None
    l = next((l for l in sorted(ing.owner) if (t[l] == tier).any()), None)
    if l is None:
        return None
    e = int(np.flatnonzero(t[l] == tier)[-1])
    r, n, st, t0 = int(s[l, e]), int(ing.X.NSH), _stream(ing), time.perf_counter()
    row = lambda: {k: v[r * n:(r + 1) * n] for k, v in ing.x.view(l).items()}  # noqa: E731
    kept, why = {k: v.clone() for k, v in row().items()}, ""
    try:
        ing.release(l, e, stream=st)
        miss = gap(ing, t, s, tier, range(t.shape[0]))
        if [m[:3] for m in miss] != [(l, e, r)]:
            why = f"taken out: ({l}, {e}) of row {r}, found missing: {names(miss) or 'nobody'}"
        else:
            got = mend(hooks, "proof", say=lambda *a: None)
            if got is None or got["left"] or not all(torch.equal(a, kept[k]) for k, a in row().items()):
                why = f"({l}, {e}) did not come back as he was: {got}"
    except Exception as exc:  # noqa: BLE001 -- the card goes without; what it held it holds again below
        why = f"{type(exc).__name__}: {str(exc)[:240]}"
    hooks.stats["read_again"] = 0
    if why:
        data._no_mend = True
        if ing.local_of(l, e) is not None:
            ing.release(l, e, stream=st)
        ing.ingest_form(l, e, kept, slot=r, stream=st)
        ing.sync_g2l([l], t, tier, stream=st)
        hooks.adapter.refresh_ids([l], ing.owner)
        logger.error("%s proof FAILED on this card: %s -- a missing expert is only named here, never read again", MARK, why)
        return False
    logger.info("%s proof passed: expert (%d, %d) taken out of row %d, found missing, read back from the card's form file bit for bit in %.1f ms: from here on a missing expert is read again (%s=0 = named only)",
                MARK, l, e, r, (time.perf_counter() - t0) * 1e3, MEND_ENV)
    return True
