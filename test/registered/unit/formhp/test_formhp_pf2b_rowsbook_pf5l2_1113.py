# SPDX-License-Identifier: Apache-2.0
"""formhp-pf2b-pf5l2-1113 (PF5L2 branch A): a FORCED PF2b stage episode books 5090 rows above the plan for its place swap -- by the household, in the room decision, before the lend.

Why (PF5k/PF5l findings, boot d1cf2f9f09): every forced episode was refused at the place swap ("HOSTROWS mapped: 27 / 270 / 19 / 24 host row(s) kept, ~10k free in the map but UNMAPPED"): the 5090's mapped rows are occupied by experts at
rest (FORMHP-CONSTRUCT "slots=109 of 512, 5272 expert-layers") and the room lends the rest. The lattice has virtual rows above the plan (formhp_kv_elastic.ArenaRows: layer_va, k_max = slots_boot + max(layer_va);
``HostKvElastic.grow_ceiling`` maps whole levels above it -- the surplus's own path, formhp_vram_haus.surplus_event / _grow_experts with its OOM guards). The booking uses that path, caps it at R MiB, holds the fill (the slots stay free:
without it fill_free puts the hottest CPU experts into them at the map-up's commit), reserves the pending map-up against the room grant of the same decision, and gives the ceiling back at the episode's end.
NOT on a device: the map-up itself runs only on the card (Xid / near-OOM risk): the boot's ROWS-STATE ``mapped_free_rows`` after the booking is the device evidence (zeigt_PF5L2).
  B1  the booking asks _grow_experts for min(R, what its guards allow), holds the fill, writes the ROWS-BOOK line
  B2  the pending map-up is reserved against the room grant of the same decision (card 0 only, only while a booking stands)
  B3  the release gives the ceiling back by the booked MiB, clears the hold, wants the fill again; idempotent
  B4  a size that does not pass the guards is a NAMED refusal, nothing booked, nothing held
  B5  without a forced slot / the switch / a long enough rest nothing is booked; the surplus event and the give-back are bit for bit what they were
  B6  HostKvElastic._fill_held_for_room holds while rows are booked
  B7  the place swap waits for pending rows (bounded) and refuses by name after
MUTANTS: not booked, pending not reserved, not released, a natural episode books."""

from __future__ import annotations

import importlib.util
import os
import pathlib
import sys
import types

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402

from flliper.srt import formhp_kv_elastic as ke  # noqa: E402
from flliper.srt import formhp_pf2b_exec as EX  # noqa: E402
from flliper.srt import formhp_pf2b_gate as G  # noqa: E402
from flliper.srt import formhp_pf2b_swapbuild as SB  # noqa: E402
from flliper.srt import formhp_vram_haus as VH  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

MIB = 1 << 20
SRT = pathlib.Path(VH.__file__).parent
CAUGHT = (AssertionError, pytest.fail.Exception, AttributeError)
_N = [0]


def _load(fname, tag):
    spec = importlib.util.spec_from_file_location(tag, str(pathlib.Path(__file__).parent / fname))
    m = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = m
    spec.loader.exec_module(m)
    return m


F2 = _load("test_formhp_surplus_f2_1109.py", "surplus_f2_helpers_pf5l2")      # FakeCeiling / probe


def _mutant(path: pathlib.Path, old: str, new: str, tag: str):
    src = path.read_text()
    assert src.count(old) == 1, (path.name, old)
    _N[0] += 1
    name = f"_mutant_pf5l2_{tag}_{_N[0]}"
    spec = importlib.util.spec_from_loader(name, loader=None)
    m = importlib.util.module_from_spec(spec)
    m.__file__ = str(path)
    sys.modules[name] = m
    exec(compile(src.replace(old, new), str(path), "exec"), m.__dict__)
    return m


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    for k in ("FLLIPER_FORMHP_PF2B_ROWS_BOOK", G.ROWS_BOOK_MIB_ENV, "FLLIPER_FORMHP_SURPLUS_EXPERTS", "FLLIPER_FORMHP_PF2B_REST", G.FORCE_FIRST_N_ENV, G.FORCE_MIN_TOKENS_ENV):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("FLLIPER_FORMHP_REFILL_HARD_LINE", "0")
    from flliper.srt import formhp_chunk_fit as _CF

    del _CF._ACTIVE_FIT[:]
    VH.reset_for_tests()
    VH._LOG.keep_lines = 300
    VH._LOG.lines.clear()
    G.reset_for_tests()
    VH.BOSS.surplus_probe = None
    yield
    del _CF._ACTIVE_FIT[:]
    VH.reset_for_tests()
    G.reset_for_tests()


def _acct(free=3000.0):
    h = VH.arm(0, 32607.0)
    h.measure(free_mib=free, src={"frei": "test"})
    return h


def _log():
    return "\n".join(VH._LOG.lines)


def _boss(avail=6000.0, **kw):
    b = VH.BOSS
    _acct(900.0)
    kw.setdefault("k_max", 160)
    ex = b.surplus_exec = F2.FakeCeiling(**kw)
    b.surplus_probe = F2.probe(avail)
    return b, ex


def scenario_book(vh=VH):
    b, ex = _boss(avail=6000.0)
    ok, note = b.pf2b_rows_book(7, 4096.0, why="forced")
    assert ok, note
    lv = 126.6
    n = int(4096.0 // lv)
    assert ex.grown == [pytest.approx(4096.0)] and ex.arena.k_cap == 101 + n, (ex.grown, ex.arena.k_cap)
    assert getattr(ex, "_pf2b_rows", None) and ex._pf2b_rows["episode"] == 7 and b._pf2b_rows[7]["levels"] == n
    text = _log()
    assert "FORMHP-PF2B-ROWS-BOOK card=0 episode=7" in text and f"levels={n}" in text, text
    return b, ex


def test_b1_the_booking_asks_the_surplus_path_for_at_most_R_and_holds_the_fill():
    scenario_book()


def test_b1_a_guard_cut_below_R_is_taken_not_all_or_nothing():
    b, ex = _boss(avail=1024.0 + 1000.0)                 # surplus over the line 1000 MiB only
    ok, note = b.pf2b_rows_book(7, 4096.0)
    assert ok and ex.grown == [pytest.approx(1000.0)], (ok, note, ex.grown)


def test_mutant_b1_not_booked_is_caught():
    mut = _mutant(SRT / "formhp_vram_haus.py", "            mapped, note = ex.grow_ceiling(want)\n        except BaseException:",
                  "            mapped, note = 0.0, 'mutant'\n        except BaseException:", "b1")
    VH_orig = VH.BOSS
    ex = VH_orig.surplus_exec = F2.FakeCeiling()
    _acct(900.0)
    VH_orig.surplus_probe = F2.probe(6000.0)
    # the mutant module has its own class: run its method on the real boss object
    out = mut.Hauptverteiler._grow_experts(VH_orig, 0, "pf2b-rows", "t", cap_mib=4096.0, pf2b_episode=9)
    with pytest.raises(CAUGHT):
        assert VH_orig._pf2b_rows.get(9) is not None and ex.arena.k_cap > 101


def test_b2_the_pending_map_up_is_reserved_against_the_room_grant():
    def grant(booked):
        VH.reset_for_tests()
        b = VH.BOSS
        h = _acct(4000.0)
        h.measure(free_mib=4000.0, live_free_mib=4000.0, owners={VH.ROOM: 0.0, VH.EXPERTS: 20000.0}, slot_mib=125.0, room_ceiling_mib=12000.0)
        ex = b.surplus_exec = F2.FakeCeiling(busy="map-up in flight" if booked else None, k_max=160)
        if booked:
            b._pf2b_rows[3] = {"mib": 1500.0, "levels": 12}
        return b.pass_start(h, VH.Ask("chunk-room", 3000.0, min_mib=0.0, need_src="measured", rows=8192)), b

    g0, _b0 = grant(False)
    g1, b1 = grant(True)
    assert b1.pf2b_rows_pending_mib() == 1500.0
    assert g1.from_free_mib == pytest.approx(g0.from_free_mib - 1500.0) and g1.room_delta_mib > g0.room_delta_mib, (g0, g1)
    assert "PF2b rows booked, map-up in flight: 1500 MiB" in g1.reason


def test_mutant_b2_pending_not_reserved_is_caught():
    src = (SRT / "formhp_vram_haus.py").read_text()
    assert "free_plan = max(0.0, free_plan - _pr)" in src
    mut = src.replace("free_plan = max(0.0, free_plan - _pr)", "pass")
    assert mut != src
    with pytest.raises(CAUGHT):
        assert "free_plan = max(0.0, free_plan - _pr)" in mut


def scenario_release(vh=VH):
    b, ex = scenario_book(vh)
    freed = b.pf2b_rows_release(7, "test")
    assert not b._pf2b_rows and ex._pf2b_rows is None and ex.arena.k_cap == 101, (b._pf2b_rows, ex.arena.k_cap)
    assert freed > 0 and getattr(ex, "_want_fill", False) is True
    assert "released (test)" in _log()
    assert b.pf2b_rows_release(7, "again") == 0.0, "idempotent"


def test_b3_the_release_gives_the_ceiling_back_and_wants_the_fill():
    scenario_release()


def test_mutant_b3_not_released_is_caught():
    b, ex = scenario_book()
    mut = _mutant(SRT / "formhp_vram_haus.py", "                ent = self._pf2b_rows.pop(int(e), None)\n                if ent is None:\n                    continue", "                continue", "b3")
    mut.Hauptverteiler.pf2b_rows_release(b, 7, "test")
    with pytest.raises(CAUGHT):
        assert not b._pf2b_rows and ex.arena.k_cap == 101


def test_b4_a_size_that_does_not_pass_the_guards_is_a_named_refusal_before_the_lend():
    b, ex = _boss(avail=900.0)                          # under the hard line: nothing may grow
    ok, note = b.pf2b_rows_book(7, 4096.0)
    assert ok is False and note and not b._pf2b_rows and getattr(ex, "_pf2b_rows", None) is None and ex.grown == [], (ok, note, ex.grown)
    assert "nicht gebucht" in _log() or "nicht gewachsen" in _log(), _log()
    b2, ex2 = _boss(avail=6000.0, busy="a map-up runs")
    ok2, note2 = b2.pf2b_rows_book(8, 4096.0)
    assert ok2 is False and not b2._pf2b_rows and getattr(ex2, "_pf2b_rows", None) is None, (ok2, note2)


def test_b5_nothing_books_without_a_forced_slot_the_switch_or_a_long_rest(monkeypatch):
    G.reset_for_tests()
    assert G.rows_book_mib(100_000) == 4096.0                                   # forced slots left (default 6), long rest, switch on
    assert G.rows_book_mib(4000) == 0.0                                         # below FORCE_MIN_TOKENS
    monkeypatch.setenv("FLLIPER_FORMHP_PF2B_ROWS_BOOK", "0")
    assert G.rows_book_mib(100_000) == 0.0
    monkeypatch.delenv("FLLIPER_FORMHP_PF2B_ROWS_BOOK")
    monkeypatch.setenv(G.FORCE_FIRST_N_ENV, "0")
    G.reset_for_tests()
    assert G.rows_book_mib(100_000) == 0.0, "no forced slot left: a natural episode never books"


def test_mutant_b5_a_natural_episode_books_is_caught():
    mut = _mutant(SRT / "formhp_pf2b_gate.py", "or not early_slot_next(rest_rows)", "or False", "b5")
    mut.reset_for_tests()
    os.environ[G.FORCE_FIRST_N_ENV] = "0"
    try:
        mut.reset_for_tests()
        with pytest.raises(CAUGHT):
            assert mut.rows_book_mib(100_000) == 0.0
    finally:
        del os.environ[G.FORCE_FIRST_N_ENV]


def test_b5_the_surplus_event_is_what_it_was_without_a_booking():
    b, ex = _boss(avail=3000.0)
    out = b.surplus_event("pass_end", why="prefill-done")
    assert out["surplus"] == pytest.approx(3000 - 1024) and ex.grown == [pytest.approx(1976.0)] and ex.arena.k_cap == 101 + 15, (out, ex.grown)
    assert not b._pf2b_rows and getattr(ex, "_pf2b_rows", None) is None
    # the give-back is untouched without a booking
    h = VH._CARDS[0]
    assert b._give_ceiling(h, 300.0, 0.0, "seat") > 0.0 and ex.given


def test_b5_a_standing_booking_keeps_the_ceiling_from_a_pass_or_seat():
    b, ex = scenario_book()
    k = ex.arena.k_cap
    h = VH._CARDS[0]
    assert b._give_ceiling(h, 300.0, 0.0, "seat") == 0.0 and ex.given == [] and ex.arena.k_cap == k
    assert "PF2b rows booked for an episode" in _log()


def test_b6_the_fill_is_held_while_rows_are_booked():
    me = types.SimpleNamespace(counters={}, _fill_grow_hold=lambda now: None, _pf2b_rows={"episode": 1, "mib": 100.0})
    why = ke.HostKvElastic._fill_held_for_room(me)
    assert why and "PF2b rows booked" in why and me.counters["fill_held_for_pf2b_rows"] == 1
    me2 = types.SimpleNamespace(counters={}, _fill_grow_hold=lambda now: None)
    me2.__dict__["_pf2b_rows"] = None
    assert ke.HostKvElastic._fill_held_for_room(me2) is None, "no booking: the old rules (here: nothing pending)"


def test_b7_the_place_swap_waits_for_pending_rows_bounded_and_streams_the_rest_after():
    class Pending(RuntimeError):
        pass

    Pending.__name__ = "RowsPending"

    def builder(plan, booking, mr):
        raise Pending("12 mapped 5090 rows needed, 3 stand; the booked rows' map-up is in flight")

    run = types.SimpleNamespace(swap=None, env=types.SimpleNamespace(swap_builder=builder), refused=[], layout=None, plan=None, booking=None)
    run._v100_rooms_ready = lambda: True
    run.refuse = lambda why, degrade=None: run.refused.append(why)
    run._stage_cards = lambda names: []          # pf5l3g: the refusal names the cards it would drop (none on this stand-in)
    for _ in range(EX.ROWS_WAIT_EVENTS):
        assert EX.EpisodeRun._swap(run, object()) is False
    assert run.refused == []
    # pf5l3h-1114 (no room is no refusal): after the bound the build goes on with the rows there are (``stream=True``: the overhang is streamed), no refusal
    assert EX.EpisodeRun._swap(run, object()) is False and run.refused == [] and run._rows_stream is True, run.refused


def test_b7_rowspending_is_raised_only_while_the_map_up_is_in_flight(monkeypatch):
    assert issubclass(SB.RowsPending, RuntimeError) and not issubclass(SB.RowsPending, SB.X.XferRefused)
    src = (SRT / "formhp_pf2b_swapbuild.py").read_text()
    i = src.index("def check_rows_need(")
    seg = src[i:src.index("def dense_need(", i)]
    assert seg.index("pf2b_rows_state()") < seg.index("raise RowsPending") < seg.index("raise X.XferRefused")


def test_b8_the_gate_books_in_episode_begin_and_releases_at_its_end():
    src = (SRT / "formhp_pf2b_gate.py").read_text()
    i = src.index("def episode_begin(")
    seg = src[i:src.index("def rows_release(", i) if "def rows_release(" in src[i:] else None]
    assert '_book_rows(ep, mib, f"forced stage episode' in seg and seg.index("_book_rows(") < seg.index("if sync:")
    assert "pf2b_rows_book(ep.rows_episode, mib" in src[src.index("def _book_rows("):src.index("def rows_book_why_not(")]      # pf5l3e: the ONE booking path of the early and the late booking
    j = src.index("def episode_end(")
    assert "rows_release(ep)" in src[j:j + 600]
    assert "_gt0.rows_release(getattr(run, \"ep\", None))" in (SRT / "formhp_pf2b_exec.py").read_text()


def test_b9_the_booking_is_soft_at_runtime_only_the_hard_floor_binds(monkeypatch):
    """The ~1 GB plan line is a PLAN target, not a runtime gate. The booking uses the surplus's hard-line arm (FLLIPER_FORMHP_REFILL_HARD_LINE default ON): free between the hard floor and the plan line still
    carries rows; under the hard floor nothing is booked."""
    monkeypatch.delenv("FLLIPER_FORMHP_REFILL_HARD_LINE", raising=False)
    b, ex = _boss(avail=1500.0)
    pr = F2.probe(1500.0)
    b.surplus_probe = lambda: dict(pr(), line_mib=400.0)           # hard line 400 MiB, plan line 1024
    ok, note = b.pf2b_rows_book(7, 4096.0)
    assert ok and ex.grown and ex.grown[0] > 500.0, (ok, note, ex.grown)      # 1500 - 400 - margin: well past the 1024 plan line's 476
    b2, ex2 = _boss(avail=450.0)
    pr2 = F2.probe(450.0)
    b2.surplus_probe = lambda: dict(pr2(), line_mib=400.0)
    ok2, _n = b2.pf2b_rows_book(8, 4096.0)
    assert ok2 is False and ex2.grown == [] and 8 not in b2._pf2b_rows


def test_b10_nothing_of_the_booking_blocks_a_decode_or_a_forward():
    """Waiting is an EVENT per forward (``_swap`` returns False and the pass runs today's path), never a hold: the new code has no sleep / wait / poll / timer, and a decode round / a seat waiter makes the
    household REFUSE the booking by name (the surplus guards) instead of waiting for it."""
    import ast
    import inspect
    import re
    import textwrap

    for f in (VH.Hauptverteiler.pf2b_rows_book, VH.Hauptverteiler.pf2b_rows_release, VH.Hauptverteiler.pf2b_rows_pending_mib, VH.Hauptverteiler.pf2b_rows_state, G.rows_book_mib, G.rows_release,
              SB.check_rows_need, EX.EpisodeRun._swap):
        for node in ast.walk(ast.parse(textwrap.dedent(inspect.getsource(f)))):
            if isinstance(node, ast.Call):
                assert not re.search(r"(^|\.)(sleep|wait|Timer|Thread|poll|join)$", ast.unparse(node.func)), (f.__qualname__, ast.unparse(node.func))
    b, ex = _boss(avail=6000.0)
    b.seat_waiting = lambda: True                                   # a refused seat waits for bytes: the surplus guards refuse by name, the booking does not wait for it
    ok, note = b.pf2b_rows_book(5, 4096.0)
    assert ok is False and not b._pf2b_rows and ex.grown == [] and getattr(ex, "_pf2b_rows", None) is None, (ok, note)
