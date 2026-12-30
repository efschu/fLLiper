# SPDX-License-Identifier: Apache-2.0
"""FORMHP-CARDS in a server nobody asks to let a card go: it does what a server does that could not. Two lives of each, one with everything a start attaches and one without; the same moves in every round, the same tables,
the same counters, and everything the host sends to a card in the same order. Among the counters is how many scans the exchange's one call has decided: if it left them to the steps, the moves would be the same, and the server
slower without a word.

Whether the comparison sees anything at all: one row that will be gone, and one card that is left out, make both of them differ."""
from __future__ import annotations

import os
import sys
from types import SimpleNamespace as NS

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pytest
import test_formhp_card_out_1229 as CG
import test_formhp_cards_group_1229 as GG
import test_formhp_xchg_cheaper_1229 as XC
import test_formhp_xchg_plan_1229 as XT
from test_formhp_card_out_1229 import _nobody_is_parked  # noqa: F401
from test_formhp_xchg_plan_1229 import _clean, _library  # noqa: F401

from flliper.srt import formhp_cards as FC
from flliper.srt import formhp_lend_rows as LEND
from flliper.srt.layers.moe import formhp_bufswap_exec as BX
from flliper.srt.layers.moe import formhp_card_empty as CE
from flliper.srt.layers.moe import formhp_later_rows as LR
from flliper.srt.layers.moe import formhp_peer_cold as PC
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=120, suite="base-a-test-cpu")

#: they count something the machine's own clock has a part in (the interpreter's collections, waking up, a scan that took long): two lives of one server differ in them
BY_THE_CLOCK = ("gc", "self_wakes", "xchg_slow_scans")
AREA = 8


def _attach(w, mp):
    """What the start gives the exchange of a server whose cards can leave: the file in RAM has more rows on its board, without bytes; nobody lives in a row that goes; and somebody may ask."""
    sh, d = PC.SHARE["share"], w.d
    (L, R, _two), tiers = sh.offs.shape, (XT.P1, XT.P2, XT.V1, XT.V2)
    end = int(sh.flat.numel())
    layout = {"size": end, "map_size": end + (1 << 20), "later": {t: {l: (end + (i * L + l) * 4096, AREA) for l in range(L)} for i, t in enumerate(tiers)}}
    offs = np.concatenate([sh.offs, np.full((L, AREA * len(tiers), 2), -1, sh.offs.dtype)], axis=1)
    mp.setitem(PC.SHARE, "share", NS(**{**vars(sh), "offs": offs, "R": R + AREA * len(tiers), "layout": layout}))
    d.pinned_cpu_rows = {}
    later = LR.LaterRows(PC.SHARE["share"], d.store.cpu, d.pinned_cpu_rows, free=lambda: 1 << 40)
    d.cpu_rows_passing = later.passing
    work = FC.Work(drv=d, seats=NS(gone=lambda mask: None), later=later, orders=None, paths=None, leave=NS(why_not=lambda p, s: ""), rows=LR, empty=CE.CardEmpty)
    cards = FC.Cards(work, [FC.Card(0, "5090")] + [FC.Card(i + 1, f"card {i + 1}", tier=t) for i, t in enumerate(tiers)])
    mp.setattr(FC, "_HERE", {"cards": cards, "off": ""})
    return later


def _boundary(_w, _i):
    assert not FC.due()
    FC.tick()


def _life(monkeypatch, make, able, beside, seed=3, touch=None):
    before = dict(BX.STATS)
    BX.STATS["xchg_one_call"] = 0
    with monkeypatch.context() as mp:
        mp.setitem(LEND._INSTALLED, "lend", None)
        mp.setattr(LEND.LendRows, "_book", lambda self: None)

        def world(mp):
            w = make(mp)
            if able:
                later = _attach(w, mp)
                if touch is not None:
                    touch(w, later)
            return w

        rounds, tables, one, w = XT._life(mp, world, rounds=40, seed=seed, beside=beside, kv=_boundary if able else None)
        counts = {k: v for k, v in BX.STATS.items() if isinstance(v, int) and "ms" not in k.split("_") and not k.startswith(BY_THE_CLOCK)}
        words = XC._words(w.board)
    XC._reset(before)
    return {"rounds": rounds, "tables": tables, "the lanes' words": words, "scans of the one call": one, "counters": counts}


def _differ(a, b):
    """In what, by name."""
    out = [k for k in ("scans of the one call",) if a[k] != b[k]]
    out += [f"round {i}" for i, (x, y) in enumerate(zip(a["rounds"], b["rounds"])) if x != y][:1]
    out += ["tables"] * (not all(np.array_equal(x, y) for x, y in zip(a["tables"], b["tables"]))) + ["the lanes' words"] * (not np.array_equal(a["the lanes' words"], b["the lanes' words"]))
    return out + [f"{k}: {a['counters'].get(k)} | {b['counters'].get(k)}" for k in sorted(set(a["counters"]) | set(b["counters"])) if a["counters"].get(k) != b["counters"].get(k)]


@pytest.mark.parametrize("make", [XT.Crossing, XT.Lending], ids=["card to card", "rows lent"])
@pytest.mark.parametrize("beside", [True, False], ids=["the tick beside the round", ""])
def test_the_exchange_does_the_same(monkeypatch, make, beside):
    able, never = (_life(monkeypatch, make, x, beside) for x in (True, False))
    assert _differ(able, never) == []
    assert able["scans of the one call"] > 40 and sum(map(len, able["rounds"])) > 150 and len(able["counters"]) > 30


def test_one_row_that_goes_would_be_seen(monkeypatch):
    able, never = (_life(monkeypatch, XT.Lending, x, True, touch=lambda w, later: later.passing.note(0, [1], True)) for x in (True, False))
    got = _differ(able, never)
    assert got[0] == "scans of the one call" and able["scans of the one call"] == 0 < never["scans of the one call"], got


# ---- the rounds and the tables' records ------------------------------------------------------------------------------------------------------------------
def _rounds(tmp_path, able, touch=None):
    """Rounds of all widths and changes of the table between them. -> everything the host has sent, card by card, in its order, and what it has counted. (Which card is served first goes by whose answer is there first, and
    that by the threads: two lives of one server differ in it.)"""
    tmp_path.mkdir()
    g = CG.Group(tmp_path, able=able)
    x = GG.Whole(g, tmp_path) if able else None
    try:
        g.rounds(1, 3, 4, 20)
        g.empty(3)
        if touch is not None:
            CG.until(g.ctl.acked)
            touch(g)
        for i, widths in enumerate(((2, 9), (20, 1), (3,), (4, 4, 2), (20, 20), (1, 2, 3, 9))):
            if able:
                assert not x.cards.due() and all(h.open is None for h in x.hands.values())
                x.cards.tick()
            (g.give, g.empty)[i % 2](1 + i // 2 % 2)          # (into the card, out of all of it, the next one)
            g.rounds(*widths)
        CG.until(g.ctl.acked)
        g.ctl.verify(block=False)
        return {"sent": {r: [p[2:] for p in list(g.fabric.puts) if p[:2] == (0, r)] for r in CG.CARDS}, "records": g.ctl.n_sent, "tables by round": dict(g.ctl.table_rounds), "asked": dict(g.asked), "word": g.words}
    finally:
        if x is not None:
            x.close()
        g.close()


def test_the_rounds_and_their_records_are_the_same(tmp_path):
    """Every sum is compared with the dense reference's on the way (``Group.rounds``)."""
    able, never = (_rounds(tmp_path / str(x), x) for x in (True, False))
    assert min(map(len, able["sent"].values())) > 100 and able["records"] > 10 and able["tables by round"]["same"] > 30
    for r in CG.CARDS:
        first = next((i for i, (a, b) in enumerate(zip(able["sent"][r], never["sent"][r])) if a != b), None)
        assert first is None, (r, first, able["sent"][r][first], never["sent"][r][first])
    assert able == never and able["word"] == []


def test_a_card_that_is_left_out_would_be_seen(tmp_path):
    able, never = (_rounds(tmp_path / str(x), x, touch=(lambda g: setattr(g.ctl, "away", frozenset({2}))) if x else None) for x in (True, False))
    assert {r: len(x) for r, x in able["sent"].items() if x != never["sent"][r]} == {3: len(able["sent"][3])} and len(able["sent"][3]) < len(never["sent"][3])


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
