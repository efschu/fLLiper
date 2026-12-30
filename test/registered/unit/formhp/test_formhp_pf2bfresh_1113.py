"""formhp-pf2bfresh-1113: the BOOKING takes a FRESH V100 measurement.

E4 7e0ea0eb40_1112_224249.D.log: episodes 3 / 4 REFUSED, "the V100 reading is v100a=21505,v100b=21499 ms old at the booking (limit 2500 ms)" (Z. 37164) / 4216 ms (Z. 38304): the passes
between the end of the planning and the booking (FORMHP-PFPAUSE queue_ms=17197) aged the planning event's reading. The fix (formhp_pf2b_exec phase plan ->
formhp_pf2b_book.fresh_v100_at_booking -> formhp_vram_haus.v100_booking_ask): the booking sends ITS OWN ask and awaits THIS ask's answer (20 ms deadline of the client); the limit is NOT raised;
a failed fresh ask is a named line (peer, wait, why) and the V100 stage drops out like an old reading (or the episode is refused by name).

MUTANTS (the scenario must fail on each): the booking does not ask (the old reading stands), the household does not ask at the booking, the deadline is ignored (the booking thread waits for
the peer), a failed ask is not returned (silent go-on), a failed ask is not named, the gate worker's old event stays standing after a failed booking ask.
"""

from __future__ import annotations

import importlib.util
import logging
import pathlib
import shutil
import sys
import tempfile
import time
import types

import pytest

from flliper.srt import feature_effect as fe
from flliper.srt import formhp_peer_vramask as nv
from flliper.srt import formhp_pf2b_book as B
from flliper.srt import formhp_pf2b_stages as S
from flliper.srt import formhp_vram_haus as vh
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

HERE = pathlib.Path(__file__).parent
SRT = pathlib.Path(B.__file__).parent
BDF = "0000:14:00.0"


def _load(fname: str, tag: str):
    spec = importlib.util.spec_from_file_location(tag, str(HERE / fname))
    m = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = m
    spec.loader.exec_module(m)
    return m


#: Peer / _Word / _bind / _load_mutant / _exec_harness: the peer's real asker over a controllable figure, from the M1 VRAM-ASK test module
V = _load("test_formhp_v100_vramask_1110.py", "vramask_helpers_pf2bfresh")
CAUGHT = V.CAUGHT + (AttributeError,)


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    V._DIR["d"] = tempfile.mkdtemp(prefix="vk", dir="/tmp")
    monkeypatch.setenv("FLLIPER_FORMHP_VRAMHAUS", "1")
    monkeypatch.delenv("FLLIPER_FORMHP_VRAMHAUS_V100", raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_V100_VRAMASK", raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_PF2B_FRESH_BOOKING_ASK", raising=False)
    for f in (vh.reset_for_tests, nv.reset_for_tests, fe.reset_for_tests, S.reset_for_tests, nv.close_client_sockets):
        f()
    yield
    for f in (vh.reset_for_tests, nv.reset_for_tests, fe.reset_for_tests, S.reset_for_tests, nv.close_client_sockets):
        f()
    shutil.rmtree(V._DIR["d"], ignore_errors=True)       # the test's own mkdtemp directory (exact path)


def _events(m=vh, n=2):
    """The gate worker's planning events on the PENDING-EVENT form (E4 line, decision D): event 1 sends its ask and plans without a figure, event 2 takes the answer of event 1 (the
    seat answers in 0.15 ms: a short sleep lets it arrive) and sends its own. After ``_events`` the card has a reading and ``n`` asks went out."""
    for _ in range(n):
        m.v100_event_ask()
        time.sleep(0.05)


def _stages(*names):
    return [types.SimpleNamespace(card=n, layers=4) for n in names]


# ---------------------------------------------------------------------------------------------------------------------------------------------
# 1. the household: the booking's ask is ITS OWN answer, not the planning event's reading
# ---------------------------------------------------------------------------------------------------------------------------------------------
HAUS_ASK = "            _v100_refresh(card, ask=True, booking=True)   # pf2brun-b5-1113: ask_now = the booking's own ask, ITS answer awaited (the pending-event form of the planning event does not wait)\n        except Exception as exc:  # noqa: BLE001 -- named in the result"
HAUS_POP = "        (_V100.get(card) or {}).pop(\"event\", None)   # no answer to THIS ask"


def scenario_booking_ask_is_its_own_answer(m=vh):
    """``m`` = the real household module, or a mutant copy of its source (own state; the peer client of ``formhp_peer_vramask`` is shared)."""
    with V.Peer(free_mib=9000.0) as p:
        m.register_v100(3, V._Word(free=5000), total_mib=16144.0, bdf=BDF, label="v100a")
        nv.register_ask_socks({BDF: p.path}, {BDF: "580.test"})
        assert nv.connect() is True
        _events(m)                                                                 # the gate worker's planning events (pending form: the second one holds the figure)
        assert m.v100_free_now(3) == (9000.0, "nvml") and p.state["n"] == 2
        m._V100[3]["event"]["mono_ns"] -= int(21e9)                                # E4 episode 3: the passes between planning and booking made it 21 s old
        assert m.v100_reading_age_ms(3) > 20000.0
        p.state["free"] = 3000.0                                                   # a foreign allocation since the planning event
        r = m.v100_booking_ask([3])
        assert r[3].ok and r[3].bdf == BDF and r[3].label == "v100a" and r[3].why == "" and r[3].ms < 500.0
        assert p.state["n"] == 3, "the booking SENT an ask of its own"
        assert m.v100_free_now(3) == (3000.0, "nvml"), "the figure is THIS ask's answer (3000), not the old reading (9000) nor the word (5000)"
        assert m.v100_reading_age_ms(3) < 2000.0 and r[3].age_ms < 20.0
        assert m.get(3).snapshot.free_mib == 3000.0, "the household the booking decides on is measured with it"
    return r


def test_the_booking_ask_takes_its_own_answer_not_the_planning_events_old_reading():
    scenario_booking_ask_is_its_own_answer()


def test_the_scenario_is_green_on_an_unmutated_copy_of_the_household_source():
    scenario_booking_ask_is_its_own_answer(V._load_mutant(SRT / "formhp_vram_haus.py", HAUS_ASK, HAUS_ASK))


def test_mutant_the_household_does_not_ask_at_the_booking_is_caught():
    mut = V._load_mutant(SRT / "formhp_vram_haus.py", HAUS_ASK, HAUS_ASK.replace("ask=True", "ask=False"))
    with pytest.raises(CAUGHT):
        scenario_booking_ask_is_its_own_answer(mut)


def scenario_failed_booking_ask():
    with V.Peer(free_mib=9000.0) as p:
        vh.register_v100(3, V._Word(free=5000), total_mib=16144.0, bdf=BDF, label="v100a")
        V._bind(p, BDF)
        nv._S["client"].breaker_s = 0.0                                              # (the breaker is not what is tested here)
        _events()
        assert "event" in vh._V100[3]
        p.state["delay"] = 0.3                                                       # the peer does not answer within the deadline
        t0 = time.perf_counter()
        r = vh.v100_booking_ask([3])
        waited = (time.perf_counter() - t0) * 1e3
    assert not r[3].ok and "AskDeadline" in r[3].why and "within 20 ms" in r[3].why and r[3].bdf == BDF
    assert r[3].ms < 200.0 and waited < 200.0, f"the booking's thread waits the 20 ms deadline, not the peer's 300 ms (waited {waited:.0f} ms)"
    assert "event" not in vh._V100[3], "the gate worker's earlier reading must not stand in for a booking whose own ask failed"
    return r


def test_a_failed_booking_ask_waits_only_the_deadline_names_the_reason_and_drops_the_old_reading():
    scenario_failed_booking_ask()


def test_mutant_the_deadline_is_ignored_at_the_booking_is_caught(monkeypatch):
    mut = V._load_mutant(SRT / "formhp_peer_vramask.py", "        end = t0 + self.deadline_s\n", "        end = t0 + 10.0\n")
    monkeypatch.setattr(nv, "AskClient", mut.AskClient)
    with pytest.raises(CAUGHT):
        scenario_failed_booking_ask()


def scenario_unpublished_word_after_an_event(m=vh):
    """The seat's word is not published any more (``_v100_refresh`` returns before it asks): the planning event's reading must not stand in for the booking."""
    with V.Peer(free_mib=9000.0) as p:
        word = V._Word(free=5000)
        m.register_v100(3, word, total_mib=16144.0, bdf=BDF, label="v100a")
        nv.register_ask_socks({BDF: p.path}, {BDF: "580.test"})
        assert nv.connect() is True
        _events(m)
        assert "event" in m._V100[3]
        word.word = 0
        r = m.v100_booking_ask([3])
        assert not r[3].ok and "event" not in m._V100[3], "the old reading must not stand in"


def test_an_unpublished_word_does_not_let_the_old_event_stand_in_for_the_booking():
    scenario_unpublished_word_after_an_event()


def test_mutant_the_old_event_stays_after_a_failed_booking_ask_is_caught():
    mut = V._load_mutant(SRT / "formhp_vram_haus.py", HAUS_POP, "        pass   # no answer to THIS ask")
    with pytest.raises(CAUGHT):
        scenario_unpublished_word_after_an_event(mut)


# ---------------------------------------------------------------------------------------------------------------------------------------------
# 2. formhp_pf2b_book.fresh_v100_at_booking: one line per card, named failures
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_fresh_v100_at_booking_names_the_peer_the_wait_and_the_reason_at_every_failure(caplog):
    with V.Peer(free_mib=9000.0) as p:
        vh.register_v100(3, V._Word(free=5000), total_mib=16144.0, bdf=BDF, label="v100a")
        V._bind(p, BDF)
        nv._S["client"].breaker_s = 0.0
        p.state["delay"] = 0.3
        with caplog.at_level(logging.INFO):
            out1 = B.fresh_v100_at_booking(_stages("5090", "v100a"), episode=7)
            out2 = B.fresh_v100_at_booking(_stages("5090", "v100a"), episode=8)     # EVERY failure is named (not every 64th)
    assert set(out1) == {"v100a"} and "AskDeadline" in out1["v100a"] and set(out2) == {"v100a"}
    lines = [r for r in caplog.records if r.levelno == logging.WARNING and "FORMHP-PF2B-FRESH" in r.getMessage()]
    assert len(lines) == 2, [r.getMessage() for r in caplog.records]
    m = lines[0].getMessage()
    assert "episode=7" in m and "card=v100a" in m and f"peer={BDF}" in m and "(v100a)" in m and "FAILED after" in m and "deadline 20 ms" in m and "AskDeadline" in m, m


def test_fresh_v100_at_booking_answered_line_and_nothing_to_ask_cases(caplog):
    with V.Peer(free_mib=9000.0) as p:
        vh.register_v100(3, V._Word(free=5000), total_mib=16144.0, bdf=BDF, label="v100a")
        V._bind(p, BDF)
        with caplog.at_level(logging.INFO):
            assert B.fresh_v100_at_booking(_stages("5090", "v100a"), episode=3) == {}
            assert p.state["n"] == 1
            assert B.fresh_v100_at_booking(_stages("5090", "3080a"), episode=3) == {} and p.state["n"] == 1, "a plan without a V100 stage asks nobody"
            assert B.fresh_v100_at_booking(_stages("v100b"), episode=3) == {} and p.state["n"] == 1, "a V100 that is not registered is not asked"
            assert B.fresh_v100_at_booking([types.SimpleNamespace(card="v100a", layers=0)], episode=3) == {} and p.state["n"] == 1, "a V100 without layers holds no stage"
    ok = [r.getMessage() for r in caplog.records if "FORMHP-PF2B-FRESH" in r.getMessage() and "answered" in r.getMessage()]
    assert len(ok) == 1 and "episode=3" in ok[0] and f"peer={BDF}" in ok[0] and "card=v100a" in ok[0], ok


def test_the_age_limit_is_not_raised_and_the_deadline_stays_in_the_millisecond_range():
    assert B.V100_READING_MAX_AGE_MS == 250.0 and B.V100_READING_PLAN_FACTOR == 2.0
    assert B.v100_age_limit_ms(0.0) == 250.0 and B.v100_age_limit_ms(400.0) == 800.0 and B.v100_age_limit_ms(60000.0) == 2500.0 == vh.V100_EVENT_READING_MAX_S * 1e3
    assert nv.BOOKING_DEADLINE_S == 0.020 and nv.BOOKING_BREAKER_S == 0.5


def test_the_switch_off_keeps_the_old_behaviour_and_asks_nobody(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_PF2B_FRESH_BOOKING_ASK", "0")
    with V.Peer(free_mib=9000.0) as p:
        vh.register_v100(3, V._Word(free=5000), total_mib=16144.0, bdf=BDF, label="v100a")
        V._bind(p, BDF)
        assert B.fresh_booking_on() is False and B.fresh_v100_at_booking(_stages("v100a"), episode=1) == {} and p.state["n"] == 0


def test_the_switch_is_registered_default_on():
    from flliper.srt.environ import envs

    assert envs.FLLIPER_FORMHP_PF2B_FRESH_BOOKING_ASK.get() is True and B.fresh_booking_on() is True


# ---------------------------------------------------------------------------------------------------------------------------------------------
# 3. the executor (phase plan): the E4 case end to end through the real household and a real peer socket
# ---------------------------------------------------------------------------------------------------------------------------------------------
def scenario_e4_old_reading_at_the_booking(monkeypatch, caplog, *, delay=0.0, alt=True, xmod=None, expect_fresh=True):
    H = V._exec_harness()
    if xmod is not None:
        monkeypatch.setattr(H, "X", xmod)
    H.X.reset_for_tests()
    H.B._HOST_EXTRA["mib"] = 0.0
    monkeypatch.setattr(H.FC, "tier_map_digest", lambda m, prefer_host=False: b"fp000000")
    monkeypatch.setattr(H.RG, "plan_regions", lambda ms, segs, ho, **kw: types.SimpleNamespace(routes=H._all_routes(segs), regions={}))
    monkeypatch.setattr(H.BT, "fits", lambda rp, specs: None)
    with V.Peer(free_mib=9000.0) as p:
        vh.register_v100(3, V._Word(free=5000), total_mib=16144.0, bdf=BDF, label="v100a")
        V._bind(p, BDF)
        nv._S["client"].breaker_s = 0.0
        ex, ep, ctl, holder, finals, haus = H.make([("5090", 0, 4), ("v100a", 4, 8)], swap=H.FakeSwap(), haus={c: H.FakeHaus() for c in range(5)}, replies=H.V100R)
        ep.plan_ms = 6600.0                                                          # E4 episode 3: plan_ms=6600 -> the limit is the cap 2500 ms
        with_v100 = ep.plan
        ep.plan_no_v100 = H.plan_of([("5090", 0, 4), ("3080a", 4, 8)]) if alt else None
        _events()                                                                    # the gate worker's planning events (pending form) ...
        vh._V100[3]["event"]["mono_ns"] -= int(21.5e9)                               # ... 21.5 s before the booking (Z. 37164: v100a=21505 ms)
        assert vh.v100_reading_age_ms(3) > 21000.0 and p.state["n"] == 2
        p.state["delay"] = delay
        with caplog.at_level(logging.INFO):
            ex.on_forward(H.MR, H.batch([8]))
        n_asks = p.state["n"]
    H.X.reset_for_tests()
    if expect_fresh:
        assert not getattr(ep, "v100_dropped", None), f"the V100 stage must NOT drop out: {getattr(ep, 'v100_dropped', None)} / {getattr(ex.run, 'reason', '')}"
        assert ep.plan is with_v100, "the episode keeps its plan WITH the V100 stage"
        assert n_asks == 3, "the booking asked the peer itself"
        assert any("FORMHP-PF2B-FRESH" in r.getMessage() and "answered" in r.getMessage() and "card=v100a" in r.getMessage() and f"peer={BDF}" in r.getMessage()
                   for r in caplog.records)
        assert not any("reading is" in r.getMessage() and "old at the booking" in r.getMessage() for r in caplog.records)
        assert "V100 reading too old" not in str(getattr(ex.run, "reason", ""))
        assert haus[3].asks and haus[3].asks[0].consumer == "pf2b-stage", "the V100 stage went on to the BOOKING (its household was asked to book): " + str(getattr(ex.run, "reason", ""))
    return ex, ep, with_v100, haus, n_asks


def test_e4_an_old_reading_at_the_booking_is_replaced_by_a_fresh_ask_and_the_v100_stage_stays(monkeypatch, caplog):
    scenario_e4_old_reading_at_the_booking(monkeypatch, caplog)


def test_mutant_the_booking_does_not_ask_the_old_reading_stands_is_caught(monkeypatch, caplog):
    mut = V._load_mutant(SRT / "formhp_pf2b_exec.py",
                         "                _failed = {} if getattr(ep, \"v100_dropped\", None) else _pbk.fresh_v100_at_booking(self.plan.stages, episode=self.episode)\n",
                         "                _failed = {}\n")
    with pytest.raises(CAUGHT):
        scenario_e4_old_reading_at_the_booking(monkeypatch, caplog, xmod=mut)


def scenario_e4_failed_fresh_ask(monkeypatch, caplog):
    ex, ep, with_v100, haus, n_asks = scenario_e4_old_reading_at_the_booking(monkeypatch, caplog, delay=0.3, expect_fresh=False)
    msgs = [r.getMessage() for r in caplog.records]
    fail = [m for m in msgs if "FORMHP-PF2B-FRESH" in m and "FAILED after" in m]
    assert len(fail) == 1 and "card=v100a" in fail[0] and f"peer={BDF}" in fail[0] and "AskDeadline" in fail[0], msgs
    assert set(ep.v100_dropped) == {"v100a"} and ep.plan is ep.plan_no_v100 and ep.plan is not with_v100
    assert any("the booking's fresh V100 ask failed" in m and "v100a" in m and "the V100 STAGE of this episode is dropped" in m for m in msgs), msgs
    assert not haus[3].asks and not haus[4].asks, "nothing booked on the V100 whose fresh ask failed"
    assert haus[1].asks, "the other stages are booked"


def test_e4_a_failed_fresh_ask_names_the_peer_and_the_v100_stage_drops_out_with_the_gates_plan(monkeypatch, caplog):
    scenario_e4_failed_fresh_ask(monkeypatch, caplog)


def test_e4_a_failed_fresh_ask_without_a_plan_without_v100_is_refused_by_name(monkeypatch, caplog):
    ex, ep, with_v100, haus, n_asks = scenario_e4_old_reading_at_the_booking(monkeypatch, caplog, delay=0.3, alt=False, expect_fresh=False)
    assert ex.run.phase == "ended" and "V100 fresh ask at the booking failed (v100a) and no plan without a V100 stage" in ex.run.reason, ex.run.reason
    assert not any(h.asks for h in haus.values())


def test_mutant_a_failed_fresh_ask_is_not_returned_silent_go_on_is_caught(monkeypatch, caplog):
    mut = V._load_mutant(SRT / "formhp_pf2b_book.py", "                out[name] = ba.why\n", "                pass\n")
    monkeypatch.setattr(B, "fresh_v100_at_booking", mut.fresh_v100_at_booking)
    with pytest.raises(CAUGHT):
        scenario_e4_failed_fresh_ask(monkeypatch, caplog)


def test_mutant_a_failed_fresh_ask_is_not_named_is_caught(monkeypatch, caplog):
    mut = V._load_mutant(SRT / "formhp_pf2b_book.py", "                logger.warning(\"%s episode=%d card=%s peer=%s%s: the booking's own ask FAILED",
                         "                logger.debug(\"%s episode=%d card=%s peer=%s%s: the booking's own ask FAILED")
    monkeypatch.setattr(B, "fresh_v100_at_booking", mut.fresh_v100_at_booking)
    with pytest.raises(CAUGHT):
        scenario_e4_failed_fresh_ask(monkeypatch, caplog)


def test_the_fresh_ask_is_wired_before_the_age_judgement_in_the_source():
    src = (SRT / "formhp_pf2b_exec.py").read_text()
    body = src[src.index("if ph == \"plan\":"):src.index("elif ph == \"book\":")]
    assert "_pbk.fresh_v100_at_booking(" in body and body.index("fresh_v100_at_booking") < body.index("stale_v100_stage_cards(self.plan.stages, _lim)"), "the fresh ask comes BEFORE the age judgement"
    assert "v100_age_limit_ms(getattr(ep, \"plan_ms\", 0.0))" in body, "the limit is the same function (not raised)"
