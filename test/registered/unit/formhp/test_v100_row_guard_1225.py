# SPDX-License-Identifier: Apache-2.0
"""v100-1225 FORMHP-MAP-BOUND / FORMHP-MAP-READGUARD on a server that lends rows of the 5090 without the K/V ladder: the number the kernels and the writers of the table go by follows the memory in the one order that is
right, an entry that outlived its row never becomes readable again with the row, and a switch that was dropped for it leaves every expert, row and book as they were. The arena, the map, the lend, the guard, the
exchange and its driver are the real ones; the cards are stand-ins. CPU only."""
from __future__ import annotations

import contextlib
import importlib.util
import logging
import os
import types
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt import formhp_construct as FC  # noqa: E402
from flliper.srt import formhp_lend_rows as LR  # noqa: E402
from flliper.srt import formhp_lend_vmm as LV  # noqa: E402
from flliper.srt import formhp_row_guard as RG  # noqa: E402
from flliper.srt.layers.moe import formhp_bufswap_exec as BX  # noqa: E402
from flliper.srt.layers.moe import formhp_control as fc  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_cascade as SC  # noqa: E402
from flliper.srt.layers.moe import formhp_tier_map as tm  # noqa: E402
from flliper.srt.layers.moe import formhp_window_prep as wp  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=40, suite="base-a-test-cpu")

HOST, PEER, CPU = 0, 1, 3
L, E, BOOT, VA = 2, 24, (10, 8), 6


class _Fields:
    """The arena's memory: who has some, and what the kernels' number said at the moment it came or went."""

    def __init__(self, seen):
        self.seen, self.on = seen, set()

    def claim(self, f, lo, hi):
        self.seen("claim")
        self.on.update((f, b) for b in range(lo, hi))
        return hi - lo

    def release_many(self, spans, fence=None):
        self.seen("release")
        for f, lo, hi in spans:
            self.on.difference_update((f, b) for b in range(lo, hi))
        return 0


@pytest.fixture
def card(monkeypatch):
    """Two layers with 10 and 8 rows of the start and six more each; expert e of a layer lives in row e, the rest in the RAM."""
    monkeypatch.setenv("FLLIPER_FORMHP_LEND_GROW_ASYNC", "0")
    for name in ("_kept_pool_mib", "_kv_index_idle_mib"):
        monkeypatch.setattr(LR, name, lambda: 0.0)
    w = types.SimpleNamespace(log=[])
    T, S, C = np.full((L, E), CPU, np.uint8), np.full((L, E), -1, np.int16), np.tile(np.arange(E, dtype=np.int32), (L, 1))
    for l in range(L):
        T[l, :BOOT[l]], S[l, :BOOT[l]], C[l, :BOOT[l]] = HOST, np.arange(BOOT[l]), -1
    w.map = tm.ExpertTierMap(torch.from_numpy(T.copy()), torch.from_numpy(S.copy()), torch.from_numpy(C.copy()), device="cpu")
    w.now = lambda: w.map.host_slot_rows.tolist()
    fields = _Fields(lambda what: w.log.append((what, w.now(), w.arena.rows_on)))
    off = {"w13": {0: 0, 1: 16 * 4}, "s13": {0: 0, 1: 16 * 2}}
    w.arena = LV.VmmLendArena(fields, [0, 1], {0: BOOT[0], 1: BOOT[1]}, {0: VA, 1: VA}, {"w13": 4, "s13": 2}, off)
    w.fields = fields
    w.tables = types.SimpleNamespace(tier_of=T, slot_of=S, cpu_row=C)
    w.drv = types.SimpleNamespace(IDLE="idle", state="idle", job=None, live_map=w.map, executor=types.SimpleNamespace(tables=w.tables), next_job=1)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    parts = types.SimpleNamespace(host=types.SimpleNamespace(driver=w.drv))
    block = types.SimpleNamespace(experts=types.SimpleNamespace(w13_trellis=torch.zeros(16, 1), _formhp_va_rows=VA))
    monkeypatch.setitem(LR._INSTALLED, "lend", None)
    FC._lend_rows_wire(parts, [(0, block), (1, block)], w.arena)
    w.lend = LR.installed()
    yield w
    fc.register_row_bound(w.map, None)


def _put(w, l, e, row, tier=HOST, both=True):
    w.tables.tier_of[l, e], w.tables.slot_of[l, e], w.tables.cpu_row[l, e] = tier, row if tier != CPU else -1, -1 if tier != CPU else e
    if both:
        fc.apply_cells(w.map, np.array([[l, e, tier, row if tier != CPU else -1, -1 if tier != CPU else e]], np.int32))


def _asks(w, l, e):
    """What the kernels make of one lookup of expert ``e`` (their own torch chain): the row it is read from, -1 = left out."""
    slot = w.map.slot_of[l, e].reshape(1, 1).to(torch.int32)
    return int(wp.readguard_slots(w.map, l, slot, torch.ones(1, 1))[0][0, 0])


def test_the_servers_wiring_tells_the_kernels_and_the_writers_what_has_memory(card):
    w = card
    assert isinstance(w.lend.guard, RG.RowGuard) and w.now() == [10, 8]
    assert w.lend.grow(3) == 0 and w.now() == [13, 11]
    assert fc.bound_violations(w.map, [[0, 20, HOST, 12, -1], [1, 20, HOST, 11, -1], [1, 21, PEER, 40, -1]]) == [(1, 20, 11, 11)]
    _put(w, 0, 20, 12)
    assert _asks(w, 0, 20) == 12 and w.map.readguard_hits.tolist() == [0, 0]
    _put(w, 0, 20, 0, tier=CPU)
    w.lend.keep_target = 1
    assert w.lend._unmap_to(1, "a prefill waits") == 0 and w.now() == [11, 9]
    with pytest.raises(fc.FormhpControlError, match="FORMHP-MAP-BOUND"):
        fc.apply_cells(w.map, np.array([[0, 20, HOST, 12, -1]], np.int32))


def test_the_number_goes_down_behind_the_last_reader_and_before_the_memory_goes(card, monkeypatch):
    """MUTANTS: told behind the unmap -> the kernels may read what is gone; told in front of the fence -> a round that still runs leaves out an expert whose row is there."""
    w = card
    w.lend.grow(4)
    w.log.clear()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a: w.log.append(("fence", w.now(), w.arena.rows_on)))
    assert w.arena.set_rows(12) == 0
    assert [(x, n) for x, n, _on in w.log] == [("fence", [14, 12]), ("release", [12, 10])]


def test_the_number_goes_up_behind_the_memory_and_before_the_exchange_may_use_the_rows(card):
    w = card
    told, tell = [], w.arena.on_rows
    w.arena.on_rows = lambda rows: (told.append((dict(rows), w.arena.rows_on)), tell(rows))
    assert w.arena.set_rows(12) == 0                                               # mapped in this step
    assert {tuple(n) for x, n, _on in w.log if x == "claim"} == {(10, 8)} and told == [({0: 12, 1: 10}, 10)] and w.now() == [12, 10]
    w.arena.backed_to = 14                                                         # mapped before, by the page thread
    assert w.arena.set_rows(14) == 0 and told[-1] == ({0: 14, 1: 12}, 12) and w.now() == [14, 12] and w.arena.rows_on == 14


def test_a_card_that_could_not_be_told_keeps_the_memory(card):
    w = card
    w.lend.grow(4)
    w.log.clear()

    def no(rows):
        raise RuntimeError("the card is lost")

    w.arena.on_rows = no
    w.lend.keep_target = 0
    assert w.lend._unmap_to(0, "a prefill waits") == -1 and w.lend.disabled and not [x for x in w.log if x[0] == "release"] and w.arena.rows_on == 14


@pytest.mark.parametrize("who", ["both", "the exchange's table", "the kernels' map"])
def test_an_entry_that_outlived_its_row_is_not_readable_again_with_the_row(card, caplog, who):
    """The row goes with an entry still on it (whatever let it pass), and comes back empty. MUTANT (nobody looks): the expert is read out of zeros and the count stays 0."""
    w = card
    w.lend.grow(5)
    _put(w, 1, 20, 12)
    assert _asks(w, 1, 20) == 12
    w.arena.set_rows(10)                                                           # past every check of the give-back
    assert _asks(w, 1, 20) == -1 and w.map.readguard_hits.tolist() == [0, 1]
    if who == "the kernels' map":
        w.tables.tier_of[1, 20] = CPU
    elif who == "the exchange's table":
        fc.apply_cells(w.map, np.array([[1, 20, CPU, -1, 20]], np.int32))
        w.map.slot_of[1, 20] = 12                                                  # (what the kernels would read, had they seen the entry)
    with caplog.at_level(logging.ERROR):
        assert w.lend.grow(5) == 4
    assert w.arena.rows_on == 10 and w.now() == [10, 8] and _asks(w, 1, 20) == -1
    assert "FORMHP-MAP-BOUND NO MORE ROWS" in caplog.text and "layer 1 expert 20 row 12" in caplog.text and (who == "both" or who in caplog.text)
    _put(w, 1, 20, 0, tier=CPU)                                                    # it went home: now the rows may come
    assert w.lend.grow(5) == 0 and w.now() == [15, 13]


def test_the_first_row_behind_the_memory_counts_and_the_last_one_in_it_does_not(card):
    w = card
    w.lend.grow(2)
    _put(w, 0, 20, 10)
    w.arena.set_rows(10)                                                           # ten rows: 0 to 9, and expert 9 lies in the last of them
    assert w.lend.guard.still_named() == [(0, 20, 10, "the exchange's table"), (0, 20, 10, "the kernels' map")]


def test_a_switch_on_its_way_onto_such_a_row_holds_the_rows_back_too(card):
    w = card
    w.drv.job = types.SimpleNamespace(id=7, moves=[(0, 20, CPU, 20, HOST, 10)])
    assert w.lend.guard.still_named() == [(0, 20, 10, "switch job 7")]
    assert w.lend.grow(2) == 4 and w.arena.rows_on == 10
    w.drv.job.moves = [(0, 20, CPU, 20, HOST, 9), (0, 3, HOST, 3, CPU, 30)]         # rows of the start, and one that leaves
    assert w.lend.guard.still_named() == [] and w.lend.grow(2) == 0


def test_the_card_is_told_on_a_stream_of_its_own_and_waited_for(card, monkeypatch):
    """What is waited for is this one write. On the compute stream it would stand behind the rounds, and the decode with it."""
    g, log = card.lend.guard, []

    class _Stream:
        def synchronize(self):
            log.append(("waited", card.now()))

    @contextlib.contextmanager
    def on(stream):
        log.append(("on", stream is g._stream))
        yield
        log.append(("off", card.now()))

    g._stream, g._pinned = _Stream(), torch.zeros(L, dtype=torch.int32)
    monkeypatch.setattr(torch.cuda, "stream", on)
    g.set({0: 13, 1: 9})
    assert log == [("on", True), ("waited", [13, 9]), ("off", [13, 9])] and g.rows.tolist() == [13, 9]


def test_a_record_against_the_array_says_what_it_says_layer_by_layer():
    rng = np.random.default_rng(1)
    m = tm.ExpertTierMap(torch.zeros((5, 64), dtype=torch.uint8), torch.zeros((5, 64), dtype=torch.int16), torch.full((5, 64), -1, dtype=torch.int32), device="cpu")
    rows = np.array([12, 7, 31, 1, 64], np.int32)
    cells = np.stack([rng.integers(0, 5, 200), rng.integers(0, 64, 200), rng.integers(0, 4, 200), rng.integers(0, 64, 200), np.full(200, -1)], 1)
    try:
        fc.register_row_bound(m, lambda l: int(rows[l]))
        slow = fc.bound_violations(m, cells)
        fc.register_row_bound(m, None, None)
        fc.register_row_bound(m, lambda l: 1 / 0, rows)
        assert slow and sorted(fc.bound_violations(m, cells)) == sorted(slow) and fc.bound_violations(m, cells[cells[:, 2] != 0]) == []
    finally:
        fc.register_row_bound(m, None)


# -- the exchange -----------------------------------------------------------------------------------------------------------------------------
_spec = importlib.util.spec_from_file_location("_row_guard_rig", Path(__file__).with_name("test_formhp_bufswap_integration_1120.py"))
INT = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(INT)


@pytest.fixture
def rig(monkeypatch):
    INT.ke.set_boot_tokens(None)
    INT.ke.install(None)
    monkeypatch.setattr(BX, "STATS", {k: type(v)() if isinstance(v, (int, float)) else v for k, v in BX.STATS.items()})

    class _Rig(INT.Rig):
        """The commit entry as the driver has it: the look at the rows stands in front of the first edit."""

        def commit(self):
            if self.d.job is not None and SC.CascadeSwapDriver._map_bound_drop(self.d, self.d.job):
                return
            super().commit()

    r = _Rig(monkeypatch, plan_thread=False, xchg=True)
    r.d._stage_claim_clear = lambda why="": None
    r.rows = np.full(r.L, int(r.ex.k), np.int32)
    fc.register_row_bound(r.w.live, lambda l: int(r.rows[l]), r.rows)
    yield r
    fc.register_row_bound(r.w.live, None)
    INT.ke.install(None)


def _homes(rig):
    """Every expert's home, each named once: (layer, card, row) -> expert."""
    T, SL, CR = (np.asarray(x) for x in (rig.w.mirror.tier_of, rig.w.mirror.slot_of, rig.w.mirror.cpu_row))
    out = {}
    for l in range(rig.L):
        for e in range(rig.E):
            at = (l, int(T[l, e]), int(CR[l, e]) if int(T[l, e]) == CPU else int(SL[l, e]))
            assert at not in out, f"two experts in {at}: {out[at]} and {e}"
            out[at] = e
    assert len(out) == rig.L * rig.E
    return out


def test_a_dropped_switch_leaves_source_destination_and_books_as_they_were(rig):
    """A switch with 5090 rows has begun, its row has no memory any more when it is to be made. It is dropped as a whole: every expert stays at home, once; its rows are free for the next one; and with the memory back
    the exchange reaches what it wanted from the start."""
    rig.settle()
    rig.heat[:, 7] = 20.0
    rig.heat[:, 8] = 15.0
    for _ in range(80):
        rig.boundary()
        if rig.d.job is not None and any(int(m[4]) == HOST for m in rig.d.job.moves):
            break
    job = rig.d.job
    to_host = [m for m in job.moves if int(m[4]) == HOST]
    assert to_host, "no switch onto a 5090 row ever began"
    before, flips = _homes(rig), rig.flips
    booked = {(int(m[4]), int(m[0]), int(m[5])) for m in job.moves}
    assert booked <= {(t, l, r) for (t, l), rows in rig.bx.reserved().items() for r in rows}
    l0, row = int(to_host[0][0]), int(to_host[0][5])
    rig.rows[l0] = row                                                             # its memory went
    rig.commit()
    assert rig.d.job is None and rig.d.state == rig.d.IDLE and rig.d.skips["map_bound_drop"] == 1 and rig.d.disabled is None
    assert _homes(rig) == before and rig.flips == flips and len(rig.records) == flips
    rig.rows[l0] = int(rig.ex.k)                                                   # and is there again
    rig.boundary()
    assert not (booked & {(t, l, r) for f in rig.bx.switched for t, l, r in f.rows}), "the dropped switch still holds its rows"
    rig.settle()
    T = np.asarray(rig.w.mirror.tier_of)
    assert all(int(T[l, e]) == HOST for l in range(rig.L) for e in (7, 8)), "the hot experts never came up"
    assert not rig.bx.reserved() and not rig.bx.flights and not rig.bx.switched
    _homes(rig)
    rig.finish()


def test_a_batch_onto_a_row_without_memory_is_dropped_and_the_exchange_goes_on(card, monkeypatch, caplog):
    """Refused inside the edit, as before, it stopped the exchange for the rest of the run."""
    w = card
    monkeypatch.setattr(SC.CascadeSwapDriver, "_flip_preflight", lambda self, n, job=None: True)
    monkeypatch.setattr(SC.CascadeSwapDriver, "_flip_local_and_send", lambda self, job: pytest.fail("a record went out"))
    d = types.SimpleNamespace(**w.drv.__dict__, disabled=None, skips={}, ticks=0, _dev_busy=False, _cancel=False, _nan_incident_busy=False, _audit_busy=False, _run_hold_commit=False)
    before = [x.copy() for x in (w.tables.tier_of, w.tables.slot_of, w.tables.cpu_row)]
    m = np.array([[0, 20, PEER, 5, HOST, 10], [0, 3, HOST, 3, PEER, 6]], np.int64)
    with caplog.at_level(logging.ERROR):
        assert SC.CascadeSwapDriver.flip_batch(d, m, [tuple(x) for x in m.tolist()]) is False
    assert d.disabled is None and d.job is None and d.state == "idle" and d.skips == {"map_bound_batch": 1} and "DEFERRED by FORMHP-MAP-BOUND" in caplog.text and "L0/e20->row10>=10" in caplog.text
    assert all(np.array_equal(a, b) for a, b in zip(before, (w.tables.tier_of, w.tables.slot_of, w.tables.cpu_row)))
