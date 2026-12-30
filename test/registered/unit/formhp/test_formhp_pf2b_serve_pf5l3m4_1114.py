# SPDX-License-Identifier: Apache-2.0
"""pf5l3m4-1114: the place swap's rows are an episode posten at the Hauptverteiler -- served AT the swap build, and a swap with no row at all is refused as a BOOKING, before the plan.

PF5L3m3 boot 40bc0d7071 (D log boot_weg2_..._40bc0d7071_1114_135622.D.log): Z.16190 ``ROWS-BOOK episode=1 QUEUED wanted=4096 MiB: kein Ueberschuss ... reserviert 9120 = -2661 MiB``; Z.16239/16240 PF5L3m dropped the
queued want ("rows not awaited"); Z.16248-16252 ``mapped_level_k=11/20/40 occupied=9/19/39``, ``HOSTROWS bounded: 26 ... 0 row(s) remain``, ``ROWS-STATE mapped_free_rows=0 ... need_rows>=839``; Z.16260
``XferRefused: card 1: no layer can free 83886080 contiguous bytes ... (rows per layer: {})`` -> DEGRADED (episodes 2 and 3 the same: Z.31921).
  S1  the household serves the queued want AT THE EVENT of the swap build (``pf2b_rows_serve_now``) from the bytes the room gave back; booked -> state mapped / pending (in flight), the want is gone
  S2  not servable at that event: the want stays, ONE named line says what the Hauptverteiler measured (the swap's rows are a booking it could not pay), nothing grows
  S3  ``_net_rows`` asks the Hauptverteiler to serve first: served -> the netting path; not served -> the swap waits bounded, the want stays (the PF5L3m 'NOT waited for' / drop is gone)
  S4  ``check_rows_need``: with no mapped 5090 row anywhere the stream path refuses AS A BOOKING (``the swap's rows were not booked``), before the plan -- the FAKE case ``rows per layer {}``; with rows it streams as before
MUTANTS: no serve at the event, the serve call dropped from ``_net_rows``, the zero-row check removed."""

from __future__ import annotations

import importlib.util
import os
import pathlib
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from test_formhp_pf2b_rowsbook_pf5l2_1113 import F2, _env  # noqa: E402,F401  (_env: autouse, the household's log capture + clean singletons)
from test_formhp_pf2b_rowsorder_pf5l3b_1113 import _unpatch_boss  # noqa: E402,F401
from test_formhp_pf2b_rowsneed_pf5k_1113 import _arena  # noqa: E402

from flliper.srt import formhp_pf2b_exec as EX  # noqa: E402
from flliper.srt import formhp_pf2b_swapbuild as SB  # noqa: E402
from flliper.srt import formhp_pf2b_xfer as X  # noqa: E402
from flliper.srt import formhp_vram_haus as VH  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

SRT = pathlib.Path(VH.__file__).parent
CAUGHT = (AssertionError, pytest.fail.Exception, AttributeError)
MB = 1 << 20
_N = [0]


def _mutant(fname, old, new, tag):
    path = SRT / fname
    src = path.read_text()
    assert src.count(old) == 1, (fname, old)
    _N[0] += 1
    name = f"_mutant_pf5l3m4_{tag}_{_N[0]}"
    spec = importlib.util.spec_from_loader(name, loader=None)
    m = importlib.util.module_from_spec(spec)
    m.__file__ = str(path)
    sys.modules[name] = m
    exec(compile(src.replace(old, new), str(path), "exec"), m.__dict__)
    return m


@pytest.fixture(autouse=True)
def _rowsneed_env(monkeypatch):
    monkeypatch.delenv(SB.ROWSNEED_ENV, raising=False)


def _full_card(vh, avail, state):
    vh.reset_for_tests()
    b = vh.BOSS
    h = vh.arm(0, 32607.0)
    h.measure(free_mib=615.0, src={"frei": "test"})
    ex = b.surplus_exec = F2.FakeCeiling(k_max=160)
    b.surplus_probe = F2.probe(avail)
    h.state = state
    return b, ex, h


# ---------------------------------------------------------------------------------------------------------------------------------------------- S1 / S2
def scenario_serve_now(vh=VH):
    from flliper.srt import formhp_chunk_fit as _cf

    _cf._ACTIVE_FIT[:] = []
    b, ex, h = _full_card(vh, 0.0, vh.IN_USE)                  # the card is full: the booking is queued (state reason)
    ok, note = b.pf2b_rows_book(7, 2048.0, why="stage episode")
    assert ok is False and note.startswith("queued") and b.pf2b_rows_wanted(7)
    # S2: no surplus at the swap's event -> the want stays, one named line, nothing grows
    st, _n = b.pf2b_rows_serve_now(7, "pf2b-swap")
    assert st == "pending" and b.pf2b_rows_wanted(7) and not b._pf2b_rows and ex.grown == [], (st, ex.grown)
    txt = "\n".join(vh._LOG.lines)
    assert "episode=7 NOT served at the swap build (pf2b-swap)" in txt and "could not pay at this event" in txt, txt[-600:]
    # S1: the room gave the MiB back (the probe now reads a surplus): the SAME call serves the want at the event
    b.surplus_probe = F2.probe(6000.0)
    st, _n = b.pf2b_rows_serve_now(7, "pf2b-swap")
    ent = b._pf2b_rows.get(7)
    assert ent is not None and ent["mib"] > 0.0 and not b.pf2b_rows_wanted(7), (st, b._pf2b_want, ex.grown, b._last_refusal, b._surplus_busy, "\n".join(vh._LOG.lines)[-900:])
    assert st in ("mapped", "pending") and ex.grown and ex.grown[0] == pytest.approx(2048.0)
    assert "served at the pf2b-swap event" in "\n".join(vh._LOG.lines)
    # a second call with a booking standing changes nothing
    assert b.pf2b_rows_serve_now(7, "pf2b-swap")[0] in ("mapped", "pending") and len(ex.grown) == 1


def test_s1_s2_the_queued_want_is_served_at_the_swap_build_or_the_refusal_is_named(_unpatch_boss, monkeypatch):
    from flliper.srt import formhp_chunk_fit as _cf

    monkeypatch.setattr(_cf, "pend_price_floor_mib", lambda: 0.0)       # module state of other test files must not reserve bytes here (order independence)
    monkeypatch.setattr(VH.BOSS, "seat_waiting", lambda: False, raising=False)   # seat state left by other test files (singleton) must not refuse here (order independence)
    monkeypatch.setattr(VH.BOSS, "seat_serving", lambda: False, raising=False)
    scenario_serve_now()


def test_mutant_s1_no_serve_at_the_event_is_caught(_unpatch_boss):
    mut = _mutant("formhp_vram_haus.py", "                self._serve_rows_wants(str(source))\n            finally:\n                self._surplus_busy = False\n            served = ep in self._pf2b_rows",
                  "                pass\n            finally:\n                self._surplus_busy = False\n            served = ep in self._pf2b_rows", "s1")
    with pytest.raises(CAUGHT):
        scenario_serve_now(mut)


# ---------------------------------------------------------------------------------------------------------------------------------------------- S3
def _net(monkeypatch, serve_to, mod=EX):
    """_net_rows on the stream path; the household's want is queued; ``serve_to`` = what serve_now leaves behind: 'mapped' (booked) or 'pending' (still queued)."""
    VH.reset_for_tests()
    b = VH.BOSS
    calls, released = [], []
    state = {"v": "pending"}
    b._pf2b_want[7] = {"mib": 4096.0, "why": "x", "note": "kein Ueberschuss", "t": 0.0}
    monkeypatch.setattr(mod, "_can_stream", lambda: True)
    monkeypatch.setattr(b, "pf2b_rows_state", lambda: (state["v"], "n"), raising=False)

    def serve(ep, source="x"):
        calls.append((ep, source))
        if serve_to == "mapped":
            b._pf2b_want.pop(ep, None)
            b._pf2b_rows[ep] = {"mib": 500.0, "levels": 4}
            state["v"] = "mapped"
        return state["v"], "n"

    monkeypatch.setattr(b, "pf2b_rows_serve_now", serve, raising=False)
    monkeypatch.setattr(b, "pf2b_rows_release", lambda e, why="x": released.append(why) or 0.0, raising=False)
    monkeypatch.setattr(SB, "planned_rows_mib", lambda plan, mr=None: 300.0)
    run = types.SimpleNamespace(ep=types.SimpleNamespace(rows_episode=7), rows_book_wait=0, wait_note="", episode=4, plan=None)
    out = mod.EpisodeRun._net_rows(run, 900.0, None)
    return out, run, calls, released


def scenario_net(monkeypatch, mod=EX):
    out, run, calls, released = _net(monkeypatch, "mapped", mod)
    assert calls == [(7, "pf2b-swap")] and released == [], "served at the event: nothing is dropped"
    assert out == (600.0, False) and run.rows_netted == 300.0, (out, run.__dict__)   # the netting path: 900 - min(900, booked 500, planned 300)
    out, run, calls, released = _net(monkeypatch, "pending", mod)
    assert calls == [(7, "pf2b-swap")] and released == [], (calls, released)
    assert out == (900.0, True), "not served: the swap WAITS bounded for its booking (no going around by stream), the want stays"
    VH.reset_for_tests()


def test_s3_net_rows_serves_before_it_drops(monkeypatch):
    scenario_net(monkeypatch)


def test_mutant_s3_the_serve_call_removed_from_net_rows_is_caught(monkeypatch):
    mut = _mutant("formhp_pf2b_exec.py", '                st, _note = _vh.BOSS.pf2b_rows_serve_now(int(rid), "pf2b-swap")\n', "                pass\n", "s3")
    with pytest.raises(CAUGHT):
        scenario_net(monkeypatch, mut)


# ---------------------------------------------------------------------------------------------------------------------------------------------- S4
def scenario_zero_rows(mod=SB):
    ar = _arena()
    need = {1: [("model.layers.0.linear_attn/in_proj_qkvz.weight", 80 * MB)]}
    # the FAKE of the PF5L3m3 boot: no mapped 5090 row in ANY layer ("rows per layer: {}"): the plan itself refuses on the scratch -- the build refuses BEFORE it, as a booking
    with pytest.raises(X.XferRefused) as e0:
        X.plan_xfer([ar], np.zeros((2, 8)), need, {}, cpu_rows_base={0: 0, 1: 0}, cpu_rows_free={0: [], 1: []})
    assert "rows per layer: {}" in str(e0.value), str(e0.value)
    with pytest.raises(X.XferRefused) as e1:
        mod.check_rows_need([ar], need, {}, n_unmapped=10582, can_stream=True, stream_now=True)
    m = str(e1.value)
    assert "the swap's rows were not booked at the Hauptverteiler" in m and "10582 more are free in the map but UNMAPPED" in m, m
    # with rows the overhang streams as before (no refusal): one row per layer is enough for the check
    assert mod.check_rows_need([ar], need, {0: [0], 1: [0]}, n_unmapped=0, can_stream=True, stream_now=True) > 0
    # a non-stream path is not touched (the RowsPending / XferRefused of PF5k)
    with pytest.raises(X.XferRefused) as e2:
        mod.check_rows_need([ar], need, {}, n_unmapped=3, can_stream=False)
    assert "need at least" in str(e2.value)


def test_s4_no_mapped_row_anywhere_is_refused_as_a_booking_before_the_plan():
    scenario_zero_rows()


def test_mutant_s4_the_zero_row_check_removed_is_caught():
    src = (SRT / "formhp_pf2b_swapbuild.py").read_text()
    old = "        if have <= 0:\n"
    assert src.count(old) == 1
    _N[0] += 1
    name = f"_mutant_pf5l3m4_s4_{_N[0]}"
    spec = importlib.util.spec_from_loader(name, loader=None)
    m = importlib.util.module_from_spec(spec)
    m.__file__ = str(SRT / "formhp_pf2b_swapbuild.py")
    sys.modules[name] = m
    exec(compile(src.replace(old, "        if False:\n"), m.__file__, "exec"), m.__dict__)
    with pytest.raises(CAUGHT):
        scenario_zero_rows(m)
