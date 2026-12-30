# SPDX-License-Identifier: Apache-2.0
"""Who lives in the 5090's lent rows goes by heat as well (``FLLIPER_FORMHP_LENT_HEAT``, default ON).

WHY. The rows a prompt's pass needs are lent to experts while the server decodes (formhp_lend_rows): on DeepSeek-V4.1 17 of some 42 a layer. An expert in one has a standby, a row that holds his bytes, so that the
pass gets its room back with one switch and without a copy; and because of that standby the exchange took him for nobody's victim. The rows were filled once, behind a long prompt, and as long as only short prompts
followed nobody left them: 640 experts lay on the fastest card through ten topics, whoever was asked for.

HOW. The lent rows change places with the RAM, where their standbys are. Where one in RAM is hotter than the coldest in the layer's lent rows, by the margin of the exchange with the RAM, the cold one goes back onto
his standby, a switch without a copy, and the next scan fills the row; the row the new one leaves is his standby (:func:`step`). One a layer and scan, every layer's in ONE group, beside the exchange through the
buffer row.

THE 5090'S OWN ROWS COME FIRST, for a prompt leaves them where they are and takes the lent ones back: the hottest in RAM takes the own buffer row, the next one a lent row; from a 3080 one comes into an own row alone
(:func:`own_rows_only`). With the hot ones in any of the 5090's rows every prompt sent two fifths of them to the processor: replayed, 189 instead of 144 experts a round there in the first five rounds of an answer.

WHAT KEEPS IT SAFE is what was there:
  * A load into a row a switch has emptied stands behind the round that may still read it (``CardIn.land``); the scan sees the row as free only once the table names nobody in it.
  * The cold one leaves only for a standby that holds HIS bytes: the book of the RAM rows says so now (:func:`backed`) and the switch asks again (``bufswap_flip``).
  * While a prompt takes the rows back nothing begins here. What is under way then: a load into a row that is unmapped is dropped before its switch (``lost_since``), its expert is still at home; a switch the
    give-back has overtaken finds its expert gone and is dropped; who has just come has his standby from the commit that brought him (``LendRows.note_moves``): the row he left.

Third-party projects: Basalt keeps every expert's home in RAM and copies on the card as a cache; its victims are any of them. Here an expert has one home, the lent rows' experts have that copy, and this uses it."""

from __future__ import annotations

import os
import sys
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

import numpy as np

from flliper.srt.layers.moe import formhp_buffer_swap as BS
from flliper.srt.layers.moe import formhp_promo as PM
from flliper.srt.layers.moe import formhp_ram_rule as RR
from flliper.srt.layers.moe.formhp_later_rows import passing

ENV = "FLLIPER_FORMHP_LENT_HEAT"
TIER_HOST, TIER_CPU = 0, 3
#: the lent rows as a card of their own in the verdict of the exchange with the RAM
LENT = 100


def on() -> bool:
    return str(os.environ.get(ENV, "1") or "1").strip().lower() not in ("0", "false", "off", "no")


def lend_now() -> Any:
    """The lend whose rows stand and stay; None = none, or a prompt is taking them back."""
    lr = sys.modules.get("flliper.srt.formhp_lend_rows")
    x = lr.installed() if lr is not None else None
    if x is None or not hasattr(x, "bound_gen") or x.lent_levels() <= 0 or x.draining or x.back_job is not None or x.disabled:
        return None
    return x


_ROWS: Dict[str, Any] = {"key": None}


def rows_of(lend: Any, L: int) -> Tuple[np.ndarray, np.ndarray]:
    """([L] the first lent row, [L] how many there are), kept until the levels change."""
    key = (id(lend), int(L), *lend.bound_gen())
    if _ROWS["key"] != key:
        first = np.array([lend.boot_rows(l) for l in range(L)], np.int64)
        _ROWS.update(key=key, first=first, n=np.array([lend.bound(l) for l in range(L)], np.int64) - first)
    return _ROWS["first"], _ROWS["n"]


def free_rows(T: np.ndarray, SL: np.ndarray, res: Dict[Tuple[int, int], Set[int]], bx: Any = None) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """([L] the first lent row, [L] the 5090's own rows, [L] its lent ones that nobody lives in and nothing is on its way to); None = nothing is lent, or not now. ``bx``: the executor, whose look at all
    rows answers it (``BufSwapHost._rows_now``)."""
    lend, L = lend_now() if on() else None, int(T.shape[0])
    if lend is None:
        return None
    first, n = rows_of(lend, L)
    now = bx._rows_now(T, SL, [TIER_HOST]) if bx is not None else None
    if now is not None:
        look, (u,) = now
        own = look[PM.RowsNow.OWN][:, u].astype(np.int64)
        return first, own, look[PM.RowsNow.FREE][:, u] - own
    here = T == TIER_HOST
    up = np.count_nonzero(here & (SL >= first[:, None]), axis=1)
    own, lent = first - (np.count_nonzero(here, axis=1) - up), n - up
    f = first.tolist()
    for l in range(L):
        rows = res.get((TIER_HOST, l))
        if rows:
            k = sum(r >= f[l] for r in rows)
            lent[l] -= k
            own[l] -= len(rows) - k
    return first, own, lent


def backed(bx: Any, l: int, e: int, row: int) -> bool:
    """Does RAM row ``row`` hold the bytes of ``e``? (What the switch asks: ``bufswap_flip``.)"""
    drv = bx.drv
    return int((getattr(drv, "holder", None) or {}).get(int(l), {}).get(int(row), -1)) == int(e) and bool(drv._row_backed(int(l), int(row)))


def step(bx: Any, score: np.ndarray, margin: float, T: np.ndarray, SL: np.ndarray, cr: np.ndarray, movable: np.ndarray, lent: Optional[np.ndarray], *, host: int, tiers: List[int], res: Dict[Tuple[int, int], Set[int]],
         launch: Callable[..., Any], most: int, STATS: Dict[str, Any]) -> int:
    """The lent rows and the RAM, one scan's part. ``lent`` [L, E] = the experts in lent rows whose standby is in RAM and who are not under way; ``host`` = the 5090's index in ``tiers``; ``most`` = loads at the
    most. -> groups launched."""
    now = free_rows(T, SL, res, bx)
    if now is None:
        return 0
    lend, (first, own, free) = lend_now(), now
    gone = passing(getattr(bx, "drv", None), T, cr, TIER_CPU)
    can = movable if gone is None else movable & ~gone                            # (a card is out of the running server: a standby is a row that stays)
    fill = np.minimum(free, own + free - BS.BUFFER_ROWS)                          # (one row of the 5090 stays free, whichever it is)
    n, out = 0, []
    look = bx._rows_now(T, SL, [TIER_HOST])
    one = None if look is None else look[0][PM.RowsNow.LENT][:, look[1][0]].tolist()          # (a layer has one free lent row at a time, as a rule: the one it lost a scan ago)
    ram = {l: np.flatnonzero(can[l] & (T[l] == TIER_CPU) & (cr[l] >= 0)) for l in np.flatnonzero(fill > 0).tolist()}
    for l in sorted((l for l in ram if ram[l].size), key=lambda l: -float(score[l][ram[l]].max())):
        rows = [one[l]] if one is not None and fill[l] == 1 and one[l] < int(bx.drv._cap(l, TIER_HOST)) else [int(r) for r in bx._spare_rows(l, TIER_HOST, T, SL, res, keep_buffer=False) if int(r) >= first[l]][: int(fill[l])]
        for r, e in zip(rows, ram[l][np.argsort(-score[l][ram[l]], kind="stable")].tolist()):
            if n >= most or bx._round_over(n, bx.LEAST_RAM):
                break
            if bx._pending([(l, e)]):
                continue
            f = launch(BS.Group(layer=l, moves=[BS.Move(l, e, -1, BS.NO_ROW, host, r)], heat=float(score[l, e])), tiers, cr)
            if f is None:
                STATS["lent_launch_waits"] = STATS.get("lent_launch_waits", 0) + 1
                break
            f.xchg = f.own = True
            bx.flights.append(f)
            for t_, l_, r_ in f.rows:
                res.setdefault((int(t_), int(l_)), set()).add(int(r_))
            movable[l, e] = can[l, e] = False
            n += 1
    STATS["lent_fills"] = STATS.get("lent_fills", 0) + n
    if lent is not None and lent.any():
        them = T.copy()
        them[lent] = LENT
        hot, cold = RR.verdict(score, score, them, can | lent, [LENT], (fill <= 0)[:, None], float(margin), TIER_CPU)
        for l in np.flatnonzero(hot[:, 0] >= 0).tolist():
            v = int(cold[l, 0])
            to = lend.standby.get(l, {}).get(v)
            if to is None or int(to[0]) != TIER_CPU or not backed(bx, l, v, int(to[1])):
                STATS["lent_no_standby"] = STATS.get("lent_no_standby", 0) + 1
                continue
            out.append((l, v, TIER_HOST, int(SL[l, v]), TIER_CPU, int(to[1])))
    if out:
        bx.flights.append(bx._leave(out))
        STATS["lent_outs"] = STATS.get("lent_outs", 0) + len(out)
    return n + bool(out)


def own_rows_only(pk: Any, T: np.ndarray, SL: np.ndarray, res: Dict[Tuple[int, int], Set[int]], bx: Any = None) -> None:
    """The verdict of the 5090's exchange with the 3080s (``pk``, edited here) where the layer's free row is a lent one: it waits for an own row. The one who came would leave his standby on the 3080, in the row the
    3080 needs for its next exchange. A layer with nobody in RAM fills its lent rows from the 3080s, as before."""
    now = free_rows(T, SL, res, bx)
    if now is not None:
        ok = np.array(pk.ok, bool)
        ok[: len(now[0])] &= ~((now[1] <= 0) & (now[2] > 0) & (T == TIER_CPU).any(axis=1))
        pk.ok[:] = ok
