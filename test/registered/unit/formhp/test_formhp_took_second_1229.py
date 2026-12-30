# SPDX-License-Identifier: Apache-2.0
"""FORMHP-TOOK-PRICE and the second group that goes ahead of a window (ds41-1229, FLLIPER_FORMHP_HEAT_AHEAD_TWICE): what passes took is written down without that group, by what each pass's ring REALLY had of it, and a pass
that will have it pays it. So the figures of starts that knew one group are right for passes with two, and where there is no second group a price is to the byte what it was.

The ring is the real one over a made-up card's experts; the passes are told to the real ``ChunkFit``. An expert is one byte here where nothing else is said: 14 of them are some 115 MiB of DeepSeek-V4.1, and the room over a
price is 64. CPU only."""
from __future__ import annotations

import os
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest
import torch

import test_formhp_routed_ring_1228 as rt
from flliper.srt import formhp_chunk_fit as CF
from flliper.srt import formhp_construct as FC
from flliper.srt import formhp_model_switches as MS
from flliper.srt import formhp_pfpool as PP
from flliper.srt import formhp_plan as P
from flliper.srt import formhp_room_va as VA
from flliper.srt import formhp_worker_forward as WF
from flliper.srt.expfmt import entry
from flliper.srt.expfmt.formats import exl3 as EXL3
from flliper.srt.layers.moe import formhp_cold_stream as CS
from flliper.srt.layers.moe import formhp_heat_ahead as HA
from flliper.srt.layers.moe import formhp_pflevel as LV
from flliper.srt.layers.moe import formhp_routed_ring as RR
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=15, suite="base-a-test-cpu")
MIB = 1 << 20


class Server:
    """Prompt passes one behind the other, each in a pass pool: the ring is made at the first window, the pass ends (and has its number then), and is written down."""

    def __init__(self):
        self.cs, self.fit, self.per, self.inside, self.id = rt._stream(32), CF.ChunkFit(16384, 64), 1, False, 0

    def size(self, n):
        """A group holds ``n`` experts from now on: so many had the calls of these widths."""
        for t in CF.TOOK_EDGES:
            CS.ROUTED_MEASURED[CS._bucket(t)] = [CS.ROUTED_MIN_CALLS, [n / CS.ROUTED_MARGIN], n / CS.ROUTED_MARGIN]

    def begin(self, rows, first=None, ring=True):
        self.inside = True
        if ring:
            self.cs.routed.begin(0, [0, 1, 2], first or rows)

    def end(self, rows, pool, beside=0, cold=True, kept=False, told=True):
        """``told`` = it is written down before the next one runs."""
        self.cs.end_round()
        self.inside, self.id = False, self.id + 1
        self.cs.stats["experts"] += 3 * int(cold)
        top = 1 + (0 if kept else pool) + beside
        if told:
            self.fit._note_took_pool(dict(id=self.id, rows=rows, pool_start=pool if kept else 0, pool_after=pool, res_start=1, own_peak=top, emptied=0, returned=0), top)

    def one(self, rows, pool, beside=0, first=None, ring=True, **k):
        self.begin(rows, first, ring)
        self.end(rows, pool, beside, **k)

    def pool(self, rows):
        return CF.took_parts(rows)["pool"]


@pytest.fixture()
def srv(monkeypatch):
    kept = {k: list(v) for k, v in CS.ROUTED_MEASURED.items()}, dict(CF.TOOK), dict(CF.TOOK_SEED)
    for n in (RR.ENV, LV.ENV, LV.ENV_WAVE, HA.ENV, HA.TWICE_ENV, CF.TOOK_ENV, CF.SMALL_PASS_ROWS_ENV):
        monkeypatch.delenv(n, raising=False)
    monkeypatch.setattr(LV, "_expert_bytes", lambda: 1)
    monkeypatch.setattr(CF, "_took_context", lambda rows: 0)
    monkeypatch.setattr(CF, "small_measured_bytes", lambda rows: None)
    monkeypatch.setattr(CF, "ring_bytes_geometry", lambda rows: 1 << 50)
    monkeypatch.setattr(CS, "mode_for_rows", lambda rows: "routed")
    monkeypatch.setattr(VA, "note_beside", lambda *a: None)
    s = Server()
    monkeypatch.setattr(P, "expert_layer_bytes", lambda *a, **k: s.per)
    monkeypatch.setattr(WF, "get_formhp_host_runtime", lambda: types.SimpleNamespace(cold_stream=s.cs))
    monkeypatch.setattr(PP, "active", lambda: s.inside)
    monkeypatch.setattr(PP, "last_pass", lambda: {"id": s.id})
    CF.TOOK_SEED.clear(), CS.ROUTED_MEASURED.clear()
    yield s
    for d, k in zip((CS.ROUTED_MEASURED, CF.TOOK, CF.TOOK_SEED), kept):
        d.clear(), d.update(k)


def test_what_the_ring_had_is_taken_off_and_not_what_the_rule_says_when_the_pass_is_over(srv):
    """Passes of 3 553 to 3 756 rows ran in two parts, and their rings had groups of 8 and, later that day, of 14. MUTANT (the rule is asked when the pass is written down): 14 go off, the next pass is 6 experts short."""
    srv.size(8)
    srv.begin(3600, first=2048)
    assert srv.cs.routed.second == 8 and RR.groups(3600, 32)[:2] == (3, 8)
    srv.size(14)
    srv.end(3600, 400, 5)
    assert CF.TOOK[4096] == [1, 392, 0, 5, 397], "neither its pool nor what it took in all has the group"
    srv.one(3600, 400), srv.one(3600, 380)
    assert CF.TOOK[4096][:2] == [3, 392] and srv.pool(3600) == 392 + 14 and CF.took_parts(3600)["low"] == 397 + 14


def test_a_pass_without_room_for_its_ring_is_written_down_whole(srv, monkeypatch):
    srv.size(14)
    srv.one(2000, 400)

    def oom(*a, **k):
        raise torch.OutOfMemoryError("no room")

    with monkeypatch.context() as m:
        m.setattr(CS, "_slot_buf", oom)
        srv.one(3000, 300)
    assert srv.cs.routed.stats["no_room"] == 1 and CF.TOOK[2048][1] == 386 and CF.TOOK[3072][1] == 300
    srv.begin(2000)                                                              # it breaks off, and has no number: the next one gets it, and has no room
    srv.cs.end_round()
    with monkeypatch.context() as m:
        m.setattr(CS, "_slot_buf", oom)
        srv.one(3500, 300)
    assert CF.TOOK[3584][1] == 300


def test_a_kept_pool_says_nothing_and_no_figure_is_negative(srv):
    """``took_table`` leaves a whole start out for one negative figure."""
    srv.size(14)
    srv.one(2000, 400, 3, kept=True)
    assert CF.TOOK[2048] == [0, 0, 0, 3, 3]
    srv.one(2000, 10)                                                            # (a pool smaller than the group its ring is said to have had: nothing is left of it)
    assert CF.TOOK[2048] == [1, 0, 0, 3, 3]


def test_a_pass_without_a_ring_behind_one_with_it(srv):
    """MUTANT (it is asked whether a ring was made since the last pass that was written down): two passes without a decision between them, the last one is told, and the ring of the first is taken off it."""
    srv.size(14)
    srv.one(2000, 400), srv.one(3000, 300, ring=False)
    assert CF.TOOK[2048][1] == 386 and CF.TOOK[3072][1] == 300
    srv.one(2000, 400, told=False), srv.one(3500, 300, ring=False)
    assert CF.TOOK[3584][1] == 300
    srv.one(4000, 300, told=False), srv.one(2500, 300)
    assert CF.TOOK[2560][1] == 286


def test_a_ring_that_was_made_in_no_pool_pass(srv):
    """MUTANT (the number of the next pool pass is written down all the same): it is that one's then."""
    srv.size(14)
    srv.cs.routed.begin(0, [0, 1, 2], 2000)
    srv.cs.end_round()
    assert (srv.cs.routed.second, srv.cs.routed.made_in) == (14, 0)
    srv.one(2000, 300, ring=False)
    assert CF.TOOK[2048][1] == 300 and CF.ring_second_made(0) == 0


def test_who_cannot_say_what_was_there_takes_nothing_off(srv, monkeypatch):
    srv.size(14)
    monkeypatch.setattr(WF, "get_formhp_host_runtime", lambda: None)
    srv.one(2000, 400)
    assert CF.TOOK[2048][1] == 400
    monkeypatch.setattr(CS, "mode_for_rows", lambda rows: "stream_all")
    assert CF.ring_second_bytes(2000) == 0


def test_figures_of_passes_with_one_group_price_passes_with_two_and_the_other_way_round(srv, monkeypatch):
    """The last starts' too, which are written down as they were: ten in a hundred more, and the group."""
    srv.size(14)
    monkeypatch.setenv(HA.TWICE_ENV, "0")
    for _ in range(3):
        srv.one(2000, 400)
    assert CF.TOOK[2048][1] == 400 == srv.pool(2000)
    monkeypatch.setenv(HA.TWICE_ENV, "1")
    assert srv.pool(2000) == 414 and srv.pool(1025) == 414 and srv.pool(1024) == 400
    seed = {k: list(v) for k, v in CF.TOOK.items()}
    CF.TOOK.clear()
    for _ in range(3):
        srv.one(2000, 414)
    assert CF.TOOK[2048][1] == 400 and srv.pool(2000) == 414
    monkeypatch.setenv(HA.TWICE_ENV, "0")
    assert srv.pool(2000) == 400
    CF.TOOK.clear(), CF.TOOK_SEED.update(seed)
    assert srv.pool(2000) == 440
    monkeypatch.setenv(HA.TWICE_ENV, "1")
    assert srv.pool(2000) == 454


def test_a_price_from_the_table_of_earlier_starts_has_the_group_once(srv, monkeypatch):
    """DeepSeek-V4.1's prices up to 4 096 rows are the most that such passes took (``measured_price_bytes``), in starts that knew one group. MUTANTS: the group is left out, and the first pass with two takes more than its price;
    what a pass took is written down with it, and the next one pays it twice."""
    srv.per, room = MIB, CF.TOOK_ROOM // MIB
    monkeypatch.setattr(CF._rest, "seen", lambda: {"took": ((1024, 900.0), (4096, 1500.0)), "streamed": ((4096, 1650.0),)})
    monkeypatch.setattr(CF._PASS_PRICE, "streams_all", lambda rows: CS.mode_for_rows(rows) == "stream_all")
    price = lambda rows: CF.measured_price_bytes(rows) / MIB  # noqa: E731
    srv.size(14)
    assert (price(1024), price(1025), price(4096)) == (900 + room, 1500 + room + 14, 1500 + room + 14)
    for _ in range(3):                                                           # a pass that takes more than any before it, its group with it
        srv.one(2000, 1700 * MIB, 100 * MIB)
    assert CF.TOOK[2048] == [3, 1686 * MIB, 0, 100 * MIB, 1786 * MIB]
    assert price(2000) == price(4096) == 1800 + room and price(1024) == 900 + room
    assert CF.short_rest_bytes(2000) == (1800 + room) * MIB                      # what a question may start with beside a decode
    assert CF.took_pool_bytes(2000) == 1700 * MIB                                # a kept pool pays what that pass's pool was, and leaves what it took beside it
    assert CF._as_measured(6000, 0) == (1786 + room) * MIB + CF.ring_second_bytes(6000) and CF._as_measured(6000, 1 << 40) == 1 << 40      # (a wider one: its own group on the floor below it)
    with monkeypatch.context() as m:
        m.setenv(HA.TWICE_ENV, "0")                                              # one group again
        assert price(2000) == 1786 + room and CF.took_pool_bytes(2000) == 1686 * MIB
    monkeypatch.setattr(CS, "mode_for_rows", lambda rows: "stream_all")          # such a pass has no ring of groups, but its windows may have it ask after all
    assert CF.ring_second_bytes(2000) == 0 and price(2000) == 1800 + room and price(1024) == 1650 + room
    CF.TOOK.clear()
    assert price(2000) == 1650 + room


def _walk_before(r, table):
    """``formhp_chunk_fit._took_walk`` as it was."""
    low, cold, bare, beside, n, upto = 0, 0, 0, 0, 0, 0
    for e in CF.TOOK_EDGES:
        mine = e < r or upto == 0
        if not mine and n >= CF.TOOK_SURE:
            break
        t = table.get(e)
        if t is not None:
            cold, bare, beside = max(cold, t[1]), max(bare, t[2]), max(beside, t[3])
            low = max(low, t[4]) if mine else low
            n += t[0] if e >= r else 0
        if e >= r:
            upto = e
    return {"low": low, "pool": max(cold, bare + int(CF.ring_bytes(r)) if bare > 0 else 0), "beside": beside, "n": n, "upto": upto, "sure": int(n >= CF.TOOK_SURE)}


#: rows, MiB of its pool, MiB beside it, did it stream experts
PASSES = ((2112, 898, 106, 1), (2048, 914, 364, 1), (2028, 502, 322, 1), (996, 700, 340, 1), (2277, 816, 198, 0), (1246, 474, 82, 1), (1730, 404, 252, 1), (1120, 338, 158, 0), (2221, 514, 276, 1), (1041, 268, 162, 1),
          (1922, 540, 320, 1), (320, 210, 0, 1), (300, 190, 40, 0), (700, 380, 60, 1), (90, 120, 9, 1), (3045, 1124, 476, 1), (3900, 1300, 400, 1), (3700, 1210, 310, 1), (4096, 1290, 300, 1), (1010, 610, 20, 1))


@pytest.mark.parametrize("name, family, ahead", [("nvfp4", MS.QWEN, 0), ("nvfp4", MS.ML5, 2), ("exl3", MS.ML5_EXL3, 2)])
def test_where_there_is_no_second_group_a_price_is_to_the_byte_what_it_was(srv, monkeypatch, name, family, ahead):
    """Two servers, the same passes: one as it was, one whose passes above 1 024 rows have the group more. A width without a second group costs what it did -- on Qwen3.8-Flash-Next, whose windows send nothing ahead, every
    one -- and no other costs less, nor more than the group beyond it."""
    for k, v in MS.DEFAULTS[family].items():
        monkeypatch.setenv(k, v)
    monkeypatch.setenv(CF.TOOK_ENV, "1")                                         # (two of them have these prices off so far: they are looked at as they will be)
    monkeypatch.setitem(EXL3._BOOT, "bits", {0: (4, 4)})                          # (that format's rows are as large as the checkpoint says)
    entry.set_current(entry.FORMATS[name])
    try:
        per = int(entry.FORMATS[name].plan_layer_bytes(2560, 640, None))
        srv.per = per
        assert per > MIB and RR.front(2000) == ahead and RR.front(1024) == min(ahead, 1)
        srv.size(14)
        old = lambda r: int((1368.0 + 0.1676 * r) * MIB) if r >= 1024 else int((478.0 + 0.70 * r) * MIB)  # noqa: E731
        with monkeypatch.context() as m:
            m.setenv(HA.TWICE_ENV, "0")
            m.setattr(CF, "_took_walk", _walk_before)
            for rows, pool, beside, cold in PASSES:
                srv.one(rows, pool * MIB, beside * MIB, cold=bool(cold), ring=bool(cold))
            before = {r: CF.took_price_bytes(r, old(r)) for r in range(65, 4097)}
        CF.TOOK.clear()
        for rows, pool, beside, cold in PASSES:
            srv.begin(rows, ring=bool(cold))
            more = srv.cs.routed.second if cold else 0                           # (the pool has it)
            assert more == (14 if cold and ahead and rows > 1024 else 0)
            srv.end(rows, pool * MIB + more * per, beside * MIB, cold=bool(cold))
        now = {r: CF.took_price_bytes(r, old(r)) for r in range(65, 4097)}
        same = [r for r in now if RR.front(r) < 2]
        assert len(same) == (4032 if not ahead else 960) and all(now[r] == before[r] for r in same)
        assert all(0 <= now[r] - before[r] <= 14 * per for r in now) and now[2000] - before[2000] == (14 * per if ahead else 0)
    finally:
        entry.set_current(None)


TABLES = {"NemoChonk 422B": (FC.ML5_EXL3_PASSES_TOOK["took"], FC.ML5_EXL3_PASSES_TOOK["streamed"]), "DeepSeek GGUF": (FC.DS41_GGUF_PASSES_TOOK, FC.DS41_GGUF_STREAMED_TOOK),
          "DeepSeek EXL3": (FC.DS41_EXL3_TOOK["took"], FC.DS41_EXL3_TOOK["streamed"])}


@pytest.mark.parametrize("model", list(TABLES))
@pytest.mark.parametrize("edge", (576, 1000, 1025, 1088, 1728, 2816, 3000, 3600, 6144))
@pytest.mark.parametrize("dear", (0, 2600), ids=("the table alone", "a pass of this run above it"))
@pytest.mark.parametrize("group", ((14, 14, 14), (8, 14, 14), (14, 8, 11)), ids=("groups alike", "a wider one has more", "a wider one has fewer"))
def test_a_pass_that_streams_them_all_costs_no_less_than_a_narrower_one_with_two_groups(srv, monkeypatch, model, edge, dear, group):
    """It has no second group, so its price fell by one where the server begins to stream every cold expert. The width decided there was booked at that price, and stayed so when the pass launched with fewer rows (a hold only ever
    goes down for that) or asked for its experts after all: a group was in no book. MUTANTS: the floor is missing (3 000 rows of the 422B are booked at 2 166 MiB, 2 999 need 2 250); the group is asked for by the way of 1 025
    rows (behind a threshold of 1 000 there is no floor), or by its size at that width (a wider class has more)."""
    took, streamed = TABLES[model]
    srv.per = MIB
    srv.size(14)
    for top, n in zip((2048, 4096, 8192), group):
        CS.ROUTED_MEASURED[CS._bucket(top)] = [CS.ROUTED_MIN_CALLS, [n / CS.ROUTED_MARGIN], n / CS.ROUTED_MARGIN]
    monkeypatch.setattr(CF._rest, "seen", lambda: {"took": took, "streamed": streamed})
    monkeypatch.setattr(CS, "mode_for_rows", lambda rows: "stream_all" if int(rows) >= edge else "routed")
    monkeypatch.setattr(CF._PASS_PRICE, "streams_all", lambda rows: int(rows) >= edge)
    if dear:
        CF.TOOK[128] = [1, dear * MIB, 0, 0, dear * MIB]
    rows = sorted({*range(65, 8193, 61), *(e + d for e in (*CF.TOOK_EDGES, CF.SECOND_FROM, edge) for d in (-1, 0, 1))})
    at = [CF._as_measured(n, 0) // MIB for n in rows]
    assert at == sorted(at), [(n, a, m, b) for n, a, m, b in zip(rows, at, rows[1:], at[1:]) if b < a][:6]
    room, most = CF.TOOK_ROOM // MIB, lambda table, n: next((m for e, m in table if n <= e), table[-1][1])
    for n, mib in zip(rows, at):                                                 # .. and no more than the dearer of the two ways
        second = 0 if n <= 1024 else max(g for g, begin in zip(group, (1024, 2048, 4096)) if n > begin)
        assert mib == int(max(max(most(took, n), dear) + second, most(streamed, n) if n >= edge else 0)) + room, n
