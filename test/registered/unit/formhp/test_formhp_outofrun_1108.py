"""formhp-outofrun-1108: Python work of a turn end released INSIDE a C++ RUN, and the hand-back / room instruments.

230v7m (c44d2fa27): 91 % of the 1380 RUN rounds with >= 140 ms wall and >= 100 ms engine spin sat <= 60 log lines behind an in-RUN
S108 TURN-END-L2 (median 14 lines; base rate 20 %); the turn end released by ``formhp_decodeown.ReleaseList.due`` (the consumer, the engine
decodes the other rows on) walked the whole tree for an anchor victim (dump t16: ``_s108_anchor_spill -> _pdflip_flush_spill_room ->
_pdflip_last_resort_victim -> tree_anchors``). Fixed: inside the RUN the spill / prime are deferred by name (the existing anchor defer
path); the RUN's end flush (not in-RUN) takes them. The "0-row chunk" room lines were the give-back's ``room(cap, 0)`` (586 shrinks, 0
grows): a 0-row chunk never lends (guard + counters).
"""

from __future__ import annotations

import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

from flliper.srt import formhp_chunk_fit as cf  # noqa: E402
from flliper.srt import formhp_scheduler_hooks as hh  # noqa: E402
from flliper.srt.mem_cache import unified_radix_cache as urc_mod  # noqa: E402
from flliper.srt.mem_cache.unified_radix_cache import UnifiedRadixCache as URC  # noqa: E402
from flliper.srt.speculative import formhp_decodeown as do  # noqa: E402
from flliper.srt.speculative import formhp_round_run_sched as rs  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

MiB = 1 << 20


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.delenv(do.TURNEND_OUTOFRUN_ENV, raising=False)
    do.reset_for_tests()
    cf.ZERO_ROW.update(skips=0, grow_refused=0)
    hh.OUTOFRUN.update(handback_at_prefill_end_n=0, handback_closed_in_run_n=0)
    yield
    do.reset_for_tests()


# ---- the in-RUN release flag ------------------------------------------------------------------------------------------------------

def _seen_list():
    seen = []
    rl = do.ReleaseList()
    for i in range(2):
        rl.add(types.SimpleNamespace(origin_input_ids=[i]), lambda: seen.append((do.in_run_release_active(), urc_mod._turnend_in_run())))
    return rl, seen


def test_due_is_in_run_flush_is_not():
    rl, seen = _seen_list()
    rl.seal(5)
    assert rl.due(5) == 2
    assert seen == [(True, "defer"), (True, "defer")]
    assert not do.in_run_release_active() and urc_mod._turnend_in_run() == ""
    assert do.IN_RUN["n"] == 2
    rl2, seen2 = _seen_list()
    rl2.flush_all()          # the RUN's end: the drain is over -- the spill may walk there
    assert seen2 == [(False, ""), (False, "")]


def test_switch_off_walks_in_run(monkeypatch):
    monkeypatch.setenv(do.TURNEND_OUTOFRUN_ENV, "0")
    rl, seen = _seen_list()
    rl.seal(1)
    rl.due(1)
    assert seen[0] == (True, "walk")


def test_flag_cleared_when_release_raises():
    rl = do.ReleaseList()
    rl.add(types.SimpleNamespace(origin_input_ids=[1]), lambda: 1 / 0)
    rl.seal(0)
    with pytest.raises(ZeroDivisionError):
        rl.due(0)
    assert not do.in_run_release_active()


# ---- the turn end's anchor spill: no whole-tree walk inside the RUN -----------------------------------------------------------------

def _spill_tree(monkeypatch, calls):
    t = types.SimpleNamespace(pp_size=1, tp_world_size=1, _s108_spill_left={"mamba": 2})

    def _flush(self, node, mp, why=None, info=None):
        calls.append(why)   # stands for _pdflip_last_resort_victim -> tree_anchors (the walk)
        return False

    monkeypatch.setattr(URC, "_pdflip_flush_spill_room", _flush)
    return t


def _in_run(fn):
    out = []
    rl = do.ReleaseList()
    rl.add(types.SimpleNamespace(origin_input_ids=[7]), lambda: out.append(fn()))
    rl.seal(0)
    rl.due(0)
    return out[0]


def test_spill_deferred_inside_run(monkeypatch):
    calls = []
    t = _spill_tree(monkeypatch, calls)
    node = types.SimpleNamespace(id=3)
    assert _in_run(lambda: URC._s108_anchor_spill(t, node, object())) is False
    assert calls == [], "the whole-tree walk ran inside the RUN"
    assert do.IN_RUN["spill_deferred"] == 1 and do.IN_RUN["walks"] == 0
    assert t._s108_spill_left["mamba"] == 2      # the demand stays for the next turn end outside the RUN


def test_spill_walks_outside_run(monkeypatch):
    calls = []
    t = _spill_tree(monkeypatch, calls)
    URC._s108_anchor_spill(t, types.SimpleNamespace(id=3), object())
    assert calls == ["turn_end_spill"]
    assert do.IN_RUN["spill_deferred"] == 0


def test_spill_switch_off_walks_and_counts(monkeypatch):
    monkeypatch.setenv(do.TURNEND_OUTOFRUN_ENV, "0")
    calls = []
    t = _spill_tree(monkeypatch, calls)
    _in_run(lambda: URC._s108_anchor_spill(t, types.SimpleNamespace(id=3), object()))
    assert calls == ["turn_end_spill"]
    assert do.IN_RUN["walks"] == 1     # the instrument's Soll-0 figure sees it
    assert "walks=1/" in do.in_run_str()


def test_mutant_without_gate_is_red(monkeypatch):
    """Mutant: the gate answers "" (as before the fix) -- the walk runs inside the RUN, the main assertion of the fix fails."""
    monkeypatch.setattr(urc_mod, "_turnend_in_run", lambda: "")
    calls = []
    t = _spill_tree(monkeypatch, calls)
    _in_run(lambda: URC._s108_anchor_spill(t, types.SimpleNamespace(id=3), object()))
    assert calls == ["turn_end_spill"]   # == the defect the fix removes


# ---- room(): a 0-row chunk never lends ---------------------------------------------------------------------------------------------

def _ex(monkeypatch, transient=0):
    calls = []

    class Ex:
        k = 124
        arena = types.SimpleNamespace(mapped=lambda k: 40000 * MiB, slots_boot=132)

        def set_transient(self, n):
            calls.append(n)
            self.transient = n

    ex = Ex()
    ex.transient = transient
    from flliper.srt import formhp_kv_elastic as KE

    monkeypatch.setattr(KE, "installed", lambda: ex)
    return ex, calls


def test_zero_row_room_with_nothing_lent_is_skipped(monkeypatch):
    ex, calls = _ex(monkeypatch)
    fit = cf.ChunkFit(16384, 64)
    fit._avail = 3000 * MiB
    fit.room(fit.cap, 0, decode_live=True, long_queued=False)
    assert all(c == 0 for c in calls) and cf.ZERO_ROW["skips"] == 1   # nothing lent, nothing grows


def test_zero_row_room_never_grows(monkeypatch):
    ex, calls = _ex(monkeypatch, transient=500 * MiB)
    fit = cf.ChunkFit(16384, 64)
    fit._avail = 100 * MiB
    fit.room(fit.cap, 0, decode_live=False, long_queued=False)   # the give-back's call: the room goes back (prefill-done), never up
    assert all(c <= 500 * MiB for c in calls)
    assert ex.transient <= 500 * MiB


# ---- instruments --------------------------------------------------------------------------------------------------------------------

def test_in_run_pause_reasons_and_line():
    st = types.SimpleNamespace()
    st.__dict__["_hb_ask"] = True
    rs._note_in_run_pause(st, 0.0, 0.010, 0.012)
    rs._note_in_run_pause(st, 1.0, 1.020, 1.020)
    d = st._pauses
    assert d["handback"][0] == 1 and d["swap"][0] == 1
    assert abs(d["handback"][1] - 12.0) < 1e-6 and abs(d["hb_serve_ms"] - 2.0) < 1e-6
    s = rs._outofrun_str(st)
    for k in ("in_run_pauses=handback:1/12ms,swap:1/20ms", "handback_at_prefill_end_n=0", "room_zero_row_skips=0", "turn_end_in_run=rel=0"):
        assert k in s, (k, s)


def test_handback_closed_at_prefill_end_counted(monkeypatch):
    from flliper.srt import formhp_kv_elastic as KE

    ex = types.SimpleNamespace(_handback={"t0": 0})
    monkeypatch.setattr(KE, "installed", lambda: ex)

    def _close(self, batch):
        ex.__dict__["_handback"] = None   # every lent row back at this safe point
        return "closed"

    monkeypatch.setattr(hh, "_handback_gate_body", _close)
    assert hh.handback_gate(object(), object()) == "closed"
    assert hh.OUTOFRUN["handback_at_prefill_end_n"] == 1
    monkeypatch.setattr(hh, "_handback_gate_body", lambda self, b: None)   # nothing open / nothing closed
    hh.handback_gate(object(), object())
    assert hh.OUTOFRUN["handback_at_prefill_end_n"] == 1
