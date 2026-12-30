"""SCHEDULER_RULES v2 (/srv/flliper/gpu-arb/SCHEDULER_RULES.md, VALID since 17.10.): one test per rule R1-R9 against the
binding interface §4 (``phase_policy.set_verdict`` / ``classify_arrival``, pure functions, no clock).

This file is the net for that: it binds the rules to
the call interface, not to helper functions. On a state WITHOUT ``set_verdict`` it is RED (intended, AttributeError);
with the core (S1) it turns green. Changed only together with the rules -- a test is never
adapted so that it fits the code, but the code to the SOLL.

Numbers: X = 6000, halbX = 3000 (half_frac 0,5), T_halb = 4,5 s, as RULES §5.
R10 (flag + instrument) and R11 (front decides alone) are not a property of the pure policy function and are
bound in the front/rig tests (S1/S2).
"""
import os
import unittest

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from flliper.srt.pdflip import phase_policy as pp
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="stage-a-pdflip-unit")

X, HALF, T_HALF = 6000, 0.5, 4.5


def M(rid, u, t=0.0, p_only=False):
    return pp.SetMember(rid=rid, uncached=u, t_arrive=t, p_only=p_only)


def V(members, *, now=1.0, t_open=0.0, d_decoding=True, seats_free=8, running=0, new_since_last=0):
    return pp.set_verdict(
        members, x_tokens=X, half_frac=HALF, t_half_s=T_HALF, now=now, t_open=t_open, d_decoding=d_decoding,
        seats_free=seats_free, d_prefill_running_uncached=running, new_since_last=new_since_last,
    )


class SpecR1toR9(unittest.TestCase):
    def test_r1_set_sum_decides_never_a_single_request(self):
        """R1: Flip or not falls over S against X. One half request alone never flips, two halves together do."""
        one = V([M("a", 3500)], now=2.0)
        two = V([M("a", 3500), M("b", 3200, 1.0)], now=2.0)
        self.assertEqual(one.s_tokens, 3500)
        self.assertNotEqual(one.verdict, "FLIP_P")
        self.assertEqual(two.s_tokens, 6700)
        self.assertEqual(two.verdict, "FLIP_P")
        self.assertEqual(two.half_x, 3000)

    def test_r2_short_goes_to_d_at_once(self):
        """R2: u < halbX = short, immediate D, never part of a set (EXPECTED §5 ex. 1 and 4)."""
        self.assertEqual(pp.classify_arrival(300, X, HALF, False), "kurz")
        self.assertEqual(pp.classify_arrival(2999, X, HALF, False), "kurz")
        self.assertEqual(pp.classify_arrival(3000, X, HALF, False), "halb")
        # Example 4: 3500, then 300 (short, not in the set), then 2800 -> S = 6300, not 6600
        v = V([M("a", 3500), M("c", 2800, 2.0)], now=2.5)
        self.assertEqual(v.s_tokens, 6300)
        self.assertEqual(v.verdict, "FLIP_P")

    def test_r3_half_collects_until_t_half(self):
        """R3: half collects until T_halb; S >= X within -> Flip; expiry with S < X -> D, no Flip (ex. 2 and 3)."""
        early = V([M("a", 3500)], now=2.0, t_open=0.0)
        self.assertEqual(early.verdict, "COLLECT")
        self.assertAlmostEqual(early.left_s, T_HALF - 2.0, places=3)
        late = V([M("a", 3500)], now=4.6, t_open=0.0)
        self.assertEqual(late.verdict, "D_AFTER_TIMER")
        self.assertEqual(V([M("a", 3500), M("b", 3200, 2.0)], now=2.0).verdict, "FLIP_P")

    def test_r4_large_waits_for_company_when_d_decodes(self):
        """R4: u >= X while D decodes: T_halb for riders; rider or timeout -> flip; without decode immediately (ex. 5)."""
        self.assertEqual(V([M("g", 9000)], now=1.0).verdict, "COLLECT")
        self.assertEqual(V([M("g", 9000), M("b", 3100, 1.0)], now=1.0).verdict, "FLIP_P")
        self.assertEqual(V([M("g", 9000)], now=4.6).verdict, "FLIP_P")
        self.assertEqual(V([M("g", 9000)], now=0.0, d_decoding=False).verdict, "FLIP_P")

    def test_r5_no_seat_means_prefill_and_park(self):
        """R5: Flip only with decode slots for the set; without slot, prefill and park (example 8)."""
        v = V([M("a", 3500), M("b", 3200, 1.0)], now=2.0, seats_free=0)
        self.assertEqual(v.verdict, "PARK_NO_SEAT")

    def test_r6_running_d_prefill_is_rerouted(self):
        """R6: growing S incl. rest of the running D-prefill over X -> redirect to P (example 7)."""
        v = V([M("n", 5000, 3.0)], now=3.0, running=4000, new_since_last=1)
        self.assertEqual(v.s_tokens, 9000)
        self.assertEqual(v.verdict, "REROUTE_P")
        self.assertNotEqual(V([M("n", 5000, 3.0)], now=3.0, running=0).verdict, "REROUTE_P")

    def test_r6_only_a_really_running_d_prefill_counts(self):
        """R6: R6 counts only one
        D-Prefill that already computes; assigned-but-not-started does not count, a large request waits out its
        T_halb (R4) to the end. Evidence case rc13 (S46): p_only 8793 at X=7543 waited 1,4 s, shortly 1426 assigned,
        D had not yet begun the Extend -> no REROUTE_P, COLLECT; only with D's Extend-Evidence -> REROUTE_P."""
        import time as _time
        from unittest import mock
        from test_pdflip_arrival_seat_rule_0929 import _front, _pending
        from flliper.srt.pdflip import d_extend_beacon as dxb

        env = {"FLLIPER_PDFLIP_HALF_FLIP_S": str(T_HALF), "FLLIPER_PDFLIP_HALF_X_FRAC": str(HALF),
               "FLLIPER_PDFLIP_ENABLE_ARRIVAL_SEAT_RULE": "1"}
        with mock.patch.dict(os.environ, env):
            self._r6_only_really_running(_time, _front, _pending, dxb)

    def _r6_only_really_running(self, _time, _front, _pending, dxb):
        f = _front(running=["dec"], n=6, kv={"available": 400000, "evictable": 0})   # D decodes (R4 waits)
        f.tp_prefill_max_tokens = 7543
        now = _time.time()
        f.t_awake = now - 60.0
        g = _pending("g", 8793, now - 1.4)
        g.p_only = True
        f.queue = [g]
        f._d_pf_book().grant(rid="k", tokens=1426, now=now - 0.136)
        f._d_pf_book().enter_leg2(rid="k")
        f.groups["D"].outstanding["k"] = now - 0.1    # D holds the POST, its extend has not begun
        f._d_ext_reading = lambda: {}                 # D's beacon: no extend of "k" yet
        self.assertEqual(f._dc_carried_running(), 0)
        self.assertEqual(f._d_carried_tokens(), 1426, "the X-SUM price of the kurz path is unchanged")
        self.assertEqual(f._decode_collect(now), "hold", "R4: the big member waits its T_halb")
        self.assertEqual(f.counters["set_reroute_p"], 0)
        # D began the extend of "k" and reports its REAL rest (S56); the leg can move to P (lookahead open)
        f._rvp_state()
        f.__dict__.setdefault("_d_prefill_legs", {})["k"] = now
        f._leg2_lookahead.add("k")
        f._d_ext_reading = lambda: {dxb.rid_key("k"): (_time.time_ns(), 1426)}
        self.assertEqual(f._dc_carried_running(), 1426)
        self.assertEqual(f._decode_collect(_time.time()), "P")
        self.assertEqual(f.counters["set_reroute_p"], 1)

    def test_r7_never_a_flip_below_x(self):
        """R7: no flip, no reroute for S < X -- in no state (decode yes/no, seats, time)."""
        for members in ([M("a", 5900)], [M("a", 3200), M("b", 2700, 1.0)]):
            for decoding in (True, False):
                for seats in (0, 8):
                    for now in (0.5, 4.6, 20.0):
                        v = V(members, now=now, d_decoding=decoding, seats_free=seats)
                        self.assertLess(v.s_tokens, X)
                        self.assertNotIn(v.verdict, ("FLIP_P", "REROUTE_P"), (decoding, seats, now))

    def test_r8_timers_are_soft_without_decode(self):
        """R8: decide immediately without decode on D: D for S < X, P for S >= X (example 6)."""
        small = V([M("a", 3500)], now=0.0, t_open=0.0, d_decoding=False)
        self.assertEqual(small.verdict, "D_AFTER_TIMER")
        self.assertEqual(small.left_s, 0.0)
        self.assertEqual(V([M("g", 9000)], now=0.0, d_decoding=False).verdict, "FLIP_P")

    def test_r9_p_only_counts_as_large(self):
        """R9: p_only (Vision) counts as large -- even with 100 Tokens."""
        self.assertEqual(pp.classify_arrival(100, X, HALF, True), "p_only")
        self.assertEqual(V([M("v", 100, p_only=True)], now=1.0).verdict, "COLLECT")
        self.assertEqual(V([M("v", 100, p_only=True)], now=0.0, d_decoding=False).verdict, "FLIP_P")


if __name__ == "__main__":
    unittest.main()


def test_r6_s56_the_running_rest_is_ds_real_number_and_only_if_it_moves(monkeypatch):
    """R6 (S56, NF rc15 19.10.): the rest of
    the running D prefill in S is D's REAL rest (D-EXTEND-BEACON v2), not the front's arrival price, and it counts only
    when the REROUTE really moves it to P. rc15: 4492 + D's 977 = 5469 < X=6216 -> no flip (R7); with a real big
    rest (3000) R6 still reroutes and the prefill is handed to P."""
    import time as _time

    from test_pdflip_s56_r6_phantom_dprefill_1019 import _fx, _grant_611, _half_612
    from test_pdflip_set_scheduler_1017 import _on

    _on(monkeypatch)
    now = _time.time()
    f = _fx(now)
    _grant_611(f, now, rest=977)
    _half_612(f, now)
    assert f._decode_collect(now) == "hold" and f.counters["set_reroute_p"] == 0
    f = _fx(now)
    _grant_611(f, now, rest=3000)
    _half_612(f, now)
    assert f._decode_collect(now) == "P" and f.counters["set_reroute_p"] == 1 and f.counters["r6_redirected"] == 1
    f = _fx(now)
    _grant_611(f, now, rest=3000, redirectable=False)
    _half_612(f, now)
    assert f._decode_collect(now) == "hold" and f.counters["set_reroute_p"] == 0


def test_r9_s56_an_image_in_the_uncached_tail_is_p_only():
    """R9 (S56): D's probe finds an image past the covered prefix (D has no tower, W123) -> P-only, at P's number."""
    import numpy as _np

    from flliper.srt.pdflip import d_match_probe as _dmp

    a = _dmp.ProbeAnswer(ids=_np.arange(85590, dtype=_np.int32), device_tokens=83712, host_tokens=0,
                         key_match_depth=83712, mm_spans=((84000, 84882),))
    p = _dmp.exact_price(a, 79872)
    assert p.image_in_tail and _dmp.class_uncached(p) == 5718
    assert pp.classify_arrival(_dmp.class_uncached(p), X, HALF, p.image_in_tail) == pp.CLASS_P_ONLY


# ---------------------------------------------------------------------------------------------------------------- R6k (20.10.)
# EXPECTED R6k: a running SHORT D-Prefill (on arrival u < halbX, R2)
# is NOT redirected to P, computes through to the end on D, its remainder does NOT count in S, resolves no flip and does not pull anything forward.
# R6 applies only to running half- and full-prefills. R1a stays (waiting short ones ride along). Front edge, live numbers rc28
# pdflip-12-274 (gross, u=9875) / pdflip-12-275 (kurz, u=1394), X=7016, halbX=3508, T_halb=4,5 s.
def _r6k_front(monkeypatch, tmp_path, *, member_u, klass, waited=3.9, ended=True, rest_start=1394, ext_len=768):
    import time as _time

    from test_nf_r6_rest_exact_1020 import _front_live
    from test_pdflip_set_scheduler_1017 import _on

    _on(monkeypatch)
    now = _time.time()
    return now, _front_live(now, tmp_path, member_u=member_u, ended=ended, rest_start=rest_start, ext_len=ext_len,
                            klass=klass, waited=waited)


def _r6k_lines(caplog, token):
    return [m for m in caplog.messages if token in m]


def test_r6k_short_running_and_a_big_set_flip_without_the_short_it_stays_on_d(monkeypatch, caplog, tmp_path):
    """R6k + R4: short running (12-275) + big set. Before T_halb: no flip (the short one pulls nothing forward). After T_halb: flip
    to P WITHOUT the short one -- S = 9875 (only the member), verdict no REROUTE_P, no R6-REDIRECT / PARK-HANDBACK of the short one."""
    import logging as _lg

    from flliper.srt.environ import envs

    now, f = _r6k_front(monkeypatch, tmp_path, member_u=9875, klass="kurz", waited=3.9)
    with envs.FLLIPER_PDFLIP_DECIDER.override(True), caplog.at_level(_lg.INFO, logger="pdflip.front"):
        assert f._dc_carried_running() == 0
        assert f._decode_collect(now) == "hold"                       # R4 waits; the kurz rest pulls nothing forward
    caplog.clear()
    tp = tmp_path / "late"
    tp.mkdir()
    now, f = _r6k_front(monkeypatch, tp, member_u=9875, klass="kurz", waited=4.6)
    with envs.FLLIPER_PDFLIP_DECIDER.override(True), caplog.at_level(_lg.INFO, logger="pdflip.front"):
        # FLIPTIME-1023 EXPECTED R2: the D-granted short prefills on D to its END before D quiesces --
        # the flip verdict waits at the verdict (before: committed, and the park's R6k hold waited at most T_halb)
        assert f._decode_collect(now) == "hold"
        assert _r6k_lines(caplog, "R2-KURZ-BEFORE-FLIP outcome=hold")
        f._d_pf_book().done(rid="pdflip-12-275")                      # its first content: the kurz prefill ended on D
        assert f._decode_collect(now) == "P"                          # T_halb over: the big set flips
    sv = _r6k_lines(caplog, "PDFLIP SET-VERDICT")
    assert sv and all("verdict=REROUTE_P" not in m for m in sv), sv
    assert any("S=9875 " in m for m in sv), sv                        # the kurz rest is not in S
    assert not _r6k_lines(caplog, "R6-REDIRECT") and not _r6k_lines(caplog, "PARK-HANDBACK")
    assert f.counters["r6_redirected"] == 0 and "pdflip-12-275" not in f._rvp_requeue


def test_r6k_short_running_and_a_half_set_under_x_no_flip(monkeypatch, caplog, tmp_path):
    """R6k + R3/R7: short running one (rest 3400, forward still running) + half set u=4000: S = 4000 < X -> no flip. (Before R6k:
    S = 7400 > X -> REROUTE_P.)"""
    import logging as _lg

    from flliper.srt.environ import envs

    now, f = _r6k_front(monkeypatch, tmp_path, member_u=4000, klass="kurz", ended=False, rest_start=3400, ext_len=2048)
    with envs.FLLIPER_PDFLIP_DECIDER.override(True), caplog.at_level(_lg.INFO, logger="pdflip.front"):
        assert f._dc_carried_running() == 0
        assert f._decode_collect(now) == "hold"
    assert all("verdict=REROUTE_P" not in m for m in _r6k_lines(caplog, "PDFLIP SET-VERDICT"))
    assert f.counters["set_reroute_p"] == 0 and f.counters["r6_redirected"] == 0


def test_r6k_half_running_r6_as_before(monkeypatch, caplog, tmp_path):
    """R6 stays for running half-prefills: half running (remainder 6000, chunk 2048 in forward) + half set u=3600: S = 3600 +
    3952 = 7552 > X -> REROUTE_P why=R6, the half is redirected to P (R6-REDIRECT). NF-RC30-R6STALE (R6 + R7): S counts
    only what goes to P -- the part for which D has not yet started a forward (the running chunk ends on D)."""
    import logging as _lg

    from flliper.srt.environ import envs

    now, f = _r6k_front(monkeypatch, tmp_path, member_u=3600, klass="halb", ended=False, rest_start=6000, ext_len=2048)
    with envs.FLLIPER_PDFLIP_DECIDER.override(True), caplog.at_level(_lg.INFO, logger="pdflip.front"):
        assert f._dc_carried_running() == 3952
        assert f._decode_collect(now) == "P"
    assert any("verdict=REROUTE_P" in m and "why=R6" in m for m in _r6k_lines(caplog, "PDFLIP SET-VERDICT"))
    assert f.counters["r6_redirected"] == 1


def test_r6k_half_and_short_running_r6_moves_only_the_half(monkeypatch, caplog, tmp_path):
    """R6k + R6 together: one half and one short run. S counts only the half remainder; REROUTE_P only reroutes the half,
    the short one computes through to completion on D."""
    import logging as _lg

    from test_nf_r6_rest_exact_1020 import add_running
    from flliper.srt.environ import envs

    now, f = _r6k_front(monkeypatch, tmp_path, member_u=3600, klass="halb", ended=False, rest_start=6000, ext_len=2048)
    add_running(f, now, tmp_path, "pdflip-12-276", rest_start=900, ext_len=900, ended=False, klass="kurz", key=37870)
    with envs.FLLIPER_PDFLIP_DECIDER.override(True), caplog.at_level(_lg.INFO, logger="pdflip.front"):
        assert f._dc_carried_running() == 3952      # NF-RC30-R6STALE: the half's unlaunched 6000-2048, the short not at all
        # FLIPTIME-1023 EXPECTED R2: the running short one prefills on D to its end before D quiesces for the flip
        assert f._decode_collect(now) == "hold"
        assert _r6k_lines(caplog, "R2-KURZ-BEFORE-FLIP outcome=hold rids=pdflip-12-276")
        f._d_pf_book().done(rid="pdflip-12-276")      # its first content: the kurz prefill ended on D
        assert f._decode_collect(now) == "P"
    red = _r6k_lines(caplog, "R6-REDIRECT")
    assert red and "pdflip-12-275" in red[0] and "pdflip-12-276" not in red[0], red
    assert f.counters["r6_redirected"] == 1


def test_r6k_class_comes_from_the_arrival_classification():
    """R6k: the class is that of the arrival classification (``_dec_arrival`` CLASSIFY / D's measurement), not an estimate."""
    import inspect

    from flliper.srt.pdflip import front as F

    src = inspect.getsource(F.Front._dec_arrival)
    assert "phase_policy.classify_arrival(int(remainder), _x6, _f6, bool(p_only)))" in src
    assert src.index("Front._r6k_note_class(self, rid, _k6") < src.index("now = time.monotonic()")   # review K2
    mr = inspect.getsource(F.Front._measure_return)
    assert "Front._r6k_note_class(self, rid, klass, _dn.SRC_D_EXTENT, hx)" in mr
    assert mr.index("Front._r6k_clear_class(self, rid)") < mr.index("sent = ")                     # review K1


def test_r6k_the_short_rest_ends_on_d_before_the_flip_not_parked_at_a_chunk_boundary(monkeypatch, tmp_path):
    """R6k "runs after R2 on D to the end" (decision 20.10.): the D->P park waits until the running short prefill on D
    is done (R6K_HOLD, no park RPC, attempt not consumed); then the park goes out. Limited (T_halb / measured
    remaining time), without sync: the front asks again at its own clock."""
    import asyncio as _a

    from flliper.srt.pdflip import front as F
    from test_nf_r6_rest_exact_1020 import REST_AFTER, RID_K, _park_rpc, end_forward

    now, f = _r6k_front(monkeypatch, tmp_path, member_u=9875, klass="kurz", waited=4.6, ended=False)
    calls = []
    _park_rpc(f, calls)
    loop = _a.new_event_loop()
    try:
        assert loop.run_until_complete(f._wait_bound_park(None, immediate=f.queue[0], cause="before-flip")) == F.R6K_HOLD
        assert calls == []
        ws, _ev = f._test_running[RID_K]
        for w in ws:
            w.note_extend(rids=[RID_K], rests=[REST_AFTER], extend_lens=[REST_AFTER])
        end_forward(f, RID_K)
        for w in ws:
            w.note_extend_done(rids=[RID_K])
        assert loop.run_until_complete(f._wait_bound_park(None, immediate=f.queue[0], cause="before-flip")) != F.R6K_HOLD
    finally:
        loop.close()
    assert calls


# ------------------------------------------------------------------------------------------------- R6 + R7 (NF-RC31-R6REST, 21.10.)
# EXPECTED R6 ("If a D prefill is running and S (incl. the running remainder) grows over X, it is flipped to P") + R7 ("No flip below X")
# + R11. Live chain NF boot ..._82784e1138_1021_202608 (front/D log, /srv/flliper/docker-acceptance/nf/evidence): pdflip-6-401 (half,
# u=6550) prefills on D, chunk 1 (2240) ended -> free 4310. pdflip-6-403 (halb, u=3786) collects. 36,982: REROUTE_P
# why=R6 S=8096 > X=7370. D's next recv step came before the abort (37,114): chunk 2 (2300)
# launched, the abort applied after it (40,07), D-PARK RETAINED tail 2069 -> real S = 3786 + 2010(+page) < X: a flip under X.
# The R6 verdict must stand on the rest that REALLY reaches P: the running prefill is stopped first, the verdict follows on D's
# halt record (the free at the applied abort).
_R6R_RUN, _R6R_SET, _R6R_X, _R6R_HX = "pdflip-6-401", "pdflip-6-403", 7370, 3685


def _r6rest_chain(monkeypatch, tmp_path):
    import time as _time

    from test_nf_r6_rest_exact_1020 import _front_live
    from test_pdflip_set_scheduler_1017 import _on

    _on(monkeypatch)
    now = _time.time()
    f = _front_live(now, tmp_path, member_u=3786, ended=True, rest_start=6550, ext_len=2240, x=_R6R_X, klass="halb",
                    waited=0.1, rid_run=_R6R_RUN, half_x=_R6R_HX)
    f._set_st()["shorts"][_R6R_SET] = f._set_st()["shorts"].pop("pdflip-12-274")
    ws, _ev = f._test_running[_R6R_RUN]
    for w in ws:
        w.announce_halt()          # the D scheduler wires note_halt (``d_extend_beacon.build``)
    return now, f, ws


def _r6rest_d_applies_the_stop(ws, *, chunk2):
    """D's side after the verdict: ``chunk2`` > 0 = its next recv step came before the abort and launched chunk 2 (live 2300);
    then the abort is applied (``process_pending_chunked_abort``) on every rank: the halt record."""
    for w in ws:
        if chunk2:
            w.note_extend(rids=[_R6R_RUN], rests=[4310], extend_lens=[chunk2])
        assert w.note_halt(rid=_R6R_RUN)


def test_r6_r7_rc31_6401_the_verdict_stands_on_the_rest_that_reaches_p_not_on_the_free_read_before_the_abort(
        monkeypatch, caplog, tmp_path):
    """R6 + R7 (live pdflip-6-401/-403): the verdict on S = 3786 + 4310 = 8096 > X stops the running prefill FIRST
    (no flip yet). D launched chunk 2 (2300) before the abort landed -> 2010 reach P -> S = 5796 < X: NO flip (R7), the stopped
    prefill goes back to D, the set (half, T_halb running) keeps collecting. Before the fix: REROUTE_P on 8096 at once."""
    import logging as _lg

    from flliper.srt.environ import envs

    now, f, ws = _r6rest_chain(monkeypatch, tmp_path)
    with envs.FLLIPER_PDFLIP_DECIDER.override(True), caplog.at_level(_lg.INFO, logger="pdflip.front"):
        assert f._dc_carried_running() == 4310                         # the free D left at the read (exact at the read)
        assert f._decode_collect(now) == "hold"                         # stopped first, no flip on the read
        assert f.counters["set_reroute_p"] == 0 and f.counters["r6_halt_sent"] == 1
        assert _R6R_RUN in f._rvp_requeue                               # the leg is handed back (stream stays open)
        assert f._decode_collect(now + 0.05) == "hold"                  # D has not applied the stop yet: the verdict waits
        assert f.counters["set_reroute_p"] == 0
        _r6rest_d_applies_the_stop(ws, chunk2=2300)
        assert f._decode_collect(now + 0.1) == "hold"                   # S = 3786 + 2010 = 5796 < 7370: R3 collects on
    msgs = caplog.messages
    assert any("R6-HALT-CONFIRMED rid=%s counted=4310 halted_free=2010 launched_after=2300" % _R6R_RUN in m for m in msgs), msgs
    assert any("R6-HALT-STAYS-ON-D rid=%s halted_free=2010" % _R6R_RUN in m for m in msgs), msgs
    assert not any("verdict=REROUTE_P" in m for m in msgs if "SET-VERDICT" in m)
    assert f.counters["set_reroute_p"] == 0 and f.counters["r6_halt_to_d"] == 1 and f.counters["r6_halt_to_p"] == 0
    assert _R6R_RUN not in f._set_st()["go_p"]
    assert f._dc_carried_running() == 0                                 # released: no second count of the old leg


def test_r6_rc31_6401_without_a_chunk_after_the_verdict_the_halted_rest_flips_r6(monkeypatch, caplog, tmp_path):
    """R6 stays R6: D applied the stop before its next chunk -> 4310 reach P, S = 8096 > X -> REROUTE_P, the stopped prefill
    rides the flip to P."""
    import logging as _lg

    from flliper.srt.environ import envs

    now, f, ws = _r6rest_chain(monkeypatch, tmp_path)
    with envs.FLLIPER_PDFLIP_DECIDER.override(True), caplog.at_level(_lg.INFO, logger="pdflip.front"):
        assert f._decode_collect(now) == "hold"
        _r6rest_d_applies_the_stop(ws, chunk2=0)
        assert f._decode_collect(now + 0.1) == "P"
    assert any("verdict=REROUTE_P" in m and "S=8096" in m for m in caplog.messages if "SET-VERDICT" in m), caplog.messages
    assert f.counters["set_reroute_p"] == 1 and f.counters["r6_halt_to_p"] == 1
    assert {_R6R_RUN, _R6R_SET} <= f._set_st()["go_p"]


# -- R4OVER-1024: R4 "flip only when ... T_halb runs out" -- a kurz grant opened AFTER the verdict never delays the flip ----
def _r4over_scene(now, *, waited=4.6):
    """Boot int4ar 1023_223241 epoch 12 (27B, X=4096, halbX=2048, T_halb=4,5 s): pdflip-12-113 (gross, u=4476) COLLECT (R4),
    D decodes; at T_halb over the kurz pdflip-12-115 (u=181) is D-granted and prefilling -- the R2 hold
    (FLIPTIME-1023) waits for it. Then pdflip-12-116 (u=1222) arrives 1,0 s after the verdict."""
    from test_pdflip_arrival_seat_rule_0929 import _front, _pending

    f = _front(running=["dec", "k1"], n=6, kv={"available": 400000, "evictable": 0})   # "dec" decodes on D (R4 waits)
    f.tp_prefill_max_tokens = 4096
    f.t_awake = now - 60.0
    g = _pending("pdflip-12-113", 4476, now - waited)
    f.queue = [g]
    f._d_pf_book().grant(rid="k1", tokens=181, now=now - 0.2)
    f._d_pf_book().enter_leg2(rid="k1")
    f.groups["D"].outstanding["k1"] = now - 0.2
    f._r6k_mark_short("k1")
    f._d_ext_reading = lambda: {}
    return f, g


def _r4over_grant_late(f, now, rid="k2", tokens=1222):
    f._d_pf_book().grant(rid=rid, tokens=tokens, now=now)
    f._d_pf_book().enter_leg2(rid=rid)
    f.groups["D"].outstanding[rid] = now
    f._r6k_mark_short(rid)


def test_r4_t_half_over_a_kurz_grant_after_the_verdict_never_delays_the_flip():
    """R4 (EXPECTED v2: "If D is decoding right now: flip only when another half/big request arrives or T_halb runs out") +
    R1a ("If a flip is decided per R3/R4/R6, P prefills ALL pending prefills, even short ones") + R5 ("or rides along with
    a decided flip"). Defect (boot 1023_223241, epochs 2/12): the R2 hold turned the decided FLIP_P into
    COLLECT, a new kurz arrival saw no decided flip, was granted D_NOW and was APPENDED to the hold -- pdflip-12-116 kept the
    R4 flip of pdflip-12-113 back 3,9 s (waited_s=9.2 instead of 4,6 + the rest of pdflip-12-115).
    EXPECTED: T_halb over = the flip is decided; it waits only for the kurz grant open at the verdict (R2/R6k), a later kurz
    arrival rides it; the flip stands at T_halb + that grant's rest + one tick."""
    import time as _time
    from unittest import mock

    from flliper.srt.environ import envs

    env = {"FLLIPER_PDFLIP_HALF_FLIP_S": str(T_HALF), "FLLIPER_PDFLIP_HALF_X_FRAC": str(HALF),
           "FLLIPER_PDFLIP_ENABLE_ARRIVAL_SEAT_RULE": "1"}
    for decider in (True, False):
        with mock.patch.dict(os.environ, env), envs.FLLIPER_PDFLIP_DECIDER.override(decider):
            now = _time.time()
            # before T_halb: R4 COLLECT, nothing decided -- a kurz arrival is D's (R2)
            f, _g = _r4over_scene(now, waited=4.0)
            assert f._decode_collect(now) == "hold", decider
            assert f.counters["r2_kurz_grant_hold"] == 0
            assert not f._flip_decided()
            # T_halb over (4,6 s): FLIP_P, held for the kurz granted BEFORE it (R2/R6k)
            f, _g = _r4over_scene(now)
            assert f._decode_collect(now) == "hold", decider
            assert f.counters["r2_kurz_grant_hold"] == 1 and f.counters["set_flip_p"] == 0
            # the flip is DECIDED while held: a new kurz arrival rides it (R1a), even with a free D seat
            assert f._flip_decided(), decider
            assert f._set_flip_foreseeable(now + 0.05), decider
            assert f._d_direct_yields("pdflip-12-116", uncached=1222), decider
            # a grant that slipped through anyway (race) is named, never waited on
            _r4over_grant_late(f, now + 0.1)
            assert f._decode_collect(now + 0.15) == "hold"            # k1 still prefills on D (R6k: it ends on D)
            assert f.counters["r2_kurz_grant_hold_late"] == 1
            f._d_pf_book().done(rid="k1")                               # k1's first content: its D prefill is over
            assert f._decode_collect(now + 0.2) == "P", decider         # T_halb + k1's rest + one tick; k2 still open
            assert f.counters["set_flip_p"] == 1
            st = f.__dict__["_r2_kurz_hold"]
            assert st["rids"] == ["k1"] and st["late"] == ["k2"] and st["closed"]


def test_r4_held_flip_is_decided_only_while_its_set_stands():
    """Danger direction of R4OVER-1024: "decided" must not outlive the held flip -- else a kurz arrival rides a flip that
    never comes (R2 "immediately on D"). The big member left the queue, or the epoch moved: no decided flip, R2 again."""
    import time as _time
    from unittest import mock

    from flliper.srt.environ import envs

    env = {"FLLIPER_PDFLIP_HALF_FLIP_S": str(T_HALF), "FLLIPER_PDFLIP_HALF_X_FRAC": str(HALF),
           "FLLIPER_PDFLIP_ENABLE_ARRIVAL_SEAT_RULE": "1"}
    with mock.patch.dict(os.environ, env), envs.FLLIPER_PDFLIP_DECIDER.override(True):
        now = _time.time()
        f, g = _r4over_scene(now)
        assert f._decode_collect(now) == "hold" and f._flip_decided()
        g.fut._d = True                                                 # the big request is gone (client closed)
        assert not f._flip_decided() and not f._r2_flip_held()
        f, g = _r4over_scene(now)
        assert f._decode_collect(now) == "hold" and f._flip_decided()
        f.epoch += 1                                                    # the phase moved
        assert not f._r2_flip_held()
        # switch off: the old hold (FLIPTIME-1023) as before -- no decided flip while held
        with envs.FLLIPER_PDFLIP_R2_SHORT_GRANT_HOLD.override(False):
            f, g = _r4over_scene(now)
            assert f._decode_collect(now) == "P"


def test_r4_arrival_seat_pbound_flip_waits_only_for_grants_open_at_its_start():
    """R4OVER-1024 on the ARRIVAL-SEAT P-bound site (FLIPTIME-1023 hold outside a set): the same frozen wait."""
    import time as _time
    from unittest import mock

    from flliper.srt.environ import envs

    env = {"FLLIPER_PDFLIP_HALF_FLIP_S": str(T_HALF), "FLLIPER_PDFLIP_HALF_X_FRAC": str(HALF),
           "FLLIPER_PDFLIP_ENABLE_ARRIVAL_SEAT_RULE": "1"}
    with mock.patch.dict(os.environ, env), envs.FLLIPER_PDFLIP_DECIDER.override(True):
        now = _time.time()
        f, g = _r4over_scene(now)
        assert f._r2_pbound_wait(["k1"], [g]) == ["k1"]
        assert f._r2_flip_held() and f._flip_decided()
        assert f._r2_pbound_wait(["k1", "k2"], [g]) == ["k1"]          # k2 opened after: named, not waited on
        assert f.counters["r2_kurz_grant_hold_late"] == 1
        assert f._r2_pbound_wait(["k2"], [g]) == []                     # k1 over: the P-bound flip goes
        assert not f._r2_flip_held()


def test_r4_an_r6_commit_tick_does_not_void_the_held_flip():
    """R4OVER-1024 review A3: the one-tick R6 commit hold sits BEHIND the R2 hold -- it can only add to S, never turn a flip
    into a non-flip, so it never voids a held flip: in that tick the flip stays decided and a kurz arrival rides it (R1a)."""
    import time as _time
    from unittest import mock

    from flliper.srt.environ import envs
    from flliper.srt.pdflip import front as front_mod
    from flliper.srt.pdflip import phase_policy as _pp

    env = {"FLLIPER_PDFLIP_HALF_FLIP_S": str(T_HALF), "FLLIPER_PDFLIP_HALF_X_FRAC": str(HALF),
           "FLLIPER_PDFLIP_ENABLE_ARRIVAL_SEAT_RULE": "1"}
    with mock.patch.dict(os.environ, env), envs.FLLIPER_PDFLIP_DECIDER.override(True):
        now = _time.time()
        f, _g = _r4over_scene(now)
        assert f._decode_collect(now) == "hold" and f._flip_decided()
        with mock.patch.object(front_mod.Front, "_r6_commit_hold",
                               lambda self, sv: _pp.SetVerdict(_pp.V_COLLECT, "test: R6 commit tick", 0.0, sv.s_tokens,
                                                               sv.half_x)):
            assert f._decode_collect(now + 0.05) == "hold"
            assert f._flip_decided()                                   # still decided in the commit tick
            assert f._d_direct_yields("pdflip-12-117", uncached=300)   # the kurz arrival rides
            assert f.counters["r2_kurz_grant_hold_void"] == 0
        f._d_pf_book().done(rid="k1")
        assert f._decode_collect(now + 0.1) == "P"
        assert f.counters["r2_kurz_grant_hold"] == 1                   # one hold piece, not restarted


# -- R4OVER-1024 review probes P1-P3 (adopted from review/r4probe-1024, test_review_r4probe_1024.py) -------------------------
def test_probe_p1_stale_hold_after_client_gone_is_not_reused_by_the_next_flip():
    """Review A1 (RULES R2/R6k): the held flip's member left (CLIENT-GONE) -> the set empties, the hold ends (void); a kurz
    granted while NO flip stood is R2's and the NEXT flip of the same epoch waits for it -- never "late"."""
    import time as _time
    from unittest import mock

    from test_pdflip_arrival_seat_rule_0929 import _pending

    from flliper.srt.environ import envs

    env = {"FLLIPER_PDFLIP_HALF_FLIP_S": str(T_HALF), "FLLIPER_PDFLIP_HALF_X_FRAC": str(HALF),
           "FLLIPER_PDFLIP_ENABLE_ARRIVAL_SEAT_RULE": "1"}
    with mock.patch.dict(os.environ, env), envs.FLLIPER_PDFLIP_DECIDER.override(True):
        now = _time.time()
        f, g = _r4over_scene(now)
        assert f._decode_collect(now) == "hold" and f._flip_decided()
        g.fut._d = True
        assert f._decode_collect(now + 0.05) is None
        assert not f._flip_decided()
        assert f.counters["r2_kurz_grant_hold_void"] == 1 and f.counters["r2_held_flip_no_flip"] == 1
        f._d_pf_book().done(rid="k1")
        _r4over_grant_late(f, now + 0.1, rid="k3", tokens=300)
        f.queue = [_pending("pdflip-12-200", 4476, now + 0.1 - 4.6)]
        got = f._decode_collect(now + 0.2)
        assert f.counters["r2_kurz_grant_hold_late"] == 0, (got, f.__dict__["_r2_kurz_hold"])
        assert got == "hold"
        assert f.__dict__["_r2_kurz_hold"]["rids"] == ["k3"]


def test_probe_p2_held_park_no_seat_is_never_a_decided_flip():
    """Review A4 (RULES R5): a held PARK_NO_SEAT is no flip begin -- never a decided flip (kills mutant M1)."""
    import time as _time
    from unittest import mock

    from flliper.srt.environ import envs
    from flliper.srt.pdflip import phase_policy as _pp

    env = {"FLLIPER_PDFLIP_HALF_FLIP_S": str(T_HALF), "FLLIPER_PDFLIP_HALF_X_FRAC": str(HALF),
           "FLLIPER_PDFLIP_ENABLE_ARRIVAL_SEAT_RULE": "1"}
    with mock.patch.dict(os.environ, env), envs.FLLIPER_PDFLIP_DECIDER.override(True):
        now = _time.time()
        f, g = _r4over_scene(now)
        st = {"epoch": f.epoch, "t0": now, "t0_wall": now, "rids": ["k1"], "late": [],
              "last_verdict": _pp.V_PARK_NO_SEAT, "members": [g.rid]}
        f.__dict__["_r2_kurz_hold"] = st
        assert not f._r2_flip_held()
        assert not f._flip_decided()
        st["last_verdict"] = _pp.V_FLIP_P
        assert f._r2_flip_held() and f._flip_decided()


def test_probe_p3_member_reprobed_to_kurz_ends_the_decided_state():
    """Review A1: SET-REPROBE moves the held big member under halbX (d_eligible kurz, no set member) -- the flip can never
    come, "decided" ends (else every kurz arrival yields to a flip that never comes, R2)."""
    import time as _time
    from unittest import mock

    from flliper.srt.environ import envs

    env = {"FLLIPER_PDFLIP_HALF_FLIP_S": str(T_HALF), "FLLIPER_PDFLIP_HALF_X_FRAC": str(HALF),
           "FLLIPER_PDFLIP_ENABLE_ARRIVAL_SEAT_RULE": "1"}
    with mock.patch.dict(os.environ, env), envs.FLLIPER_PDFLIP_DECIDER.override(True):
        now = _time.time()
        f, g = _r4over_scene(now)
        assert f._decode_collect(now) == "hold" and f._flip_decided()
        g.est_uncached = 300
        g.d_eligible = True
        assert not f._flip_decided()                                    # the member alone ends it (A1, _r2_flip_held)
        f._decode_collect(now + 0.05)
        assert not f._flip_decided(), f.__dict__["_r2_kurz_hold"]


def test_r4_held_flip_is_not_decided_while_its_members_are_reprobed():
    """Review A5 (S63 F1): while a SET-REPROBE runs, the held flip is not decided on D's current numbers -- no rider."""
    import time as _time
    import types as _types
    from unittest import mock

    from flliper.srt.environ import envs

    env = {"FLLIPER_PDFLIP_HALF_FLIP_S": str(T_HALF), "FLLIPER_PDFLIP_HALF_X_FRAC": str(HALF),
           "FLLIPER_PDFLIP_ENABLE_ARRIVAL_SEAT_RULE": "1"}
    with mock.patch.dict(os.environ, env), envs.FLLIPER_PDFLIP_DECIDER.override(True):
        now = _time.time()
        f, g = _r4over_scene(now)
        assert f._decode_collect(now) == "hold" and f._flip_decided()
        task = _types.SimpleNamespace(done=lambda: False)
        f._set_st()["reprobe"] = _types.SimpleNamespace(task=task, rids=(g.rid,), t0=now, site="set-verdict")
        assert not f._flip_decided()
        task.done = lambda: True
        assert f._flip_decided()


def test_r4_a_running_late_grant_is_held_by_the_r6k_park_hold(monkeypatch, tmp_path):
    """Review A4 (EXPECTED R6k "computes through to the end on D"): a late kurz grant that RUNS when the held flip goes is not waited on
    by the R2 hold -- the park's R6k finish hold holds it (R6K_HOLD, no park RPC); the control is the frozen grant alone."""
    import asyncio as _a

    from flliper.srt.environ import envs
    from flliper.srt.pdflip import front as F
    from test_nf_r6_rest_exact_1020 import REST_AFTER, RID_K, _park_rpc, add_running, end_forward

    now, f = _r6k_front(monkeypatch, tmp_path, member_u=9875, klass="kurz", waited=4.6, ended=False)
    calls = []
    _park_rpc(f, calls)
    with envs.FLLIPER_PDFLIP_DECIDER.override(True):
        assert f._decode_collect(now) == "hold"                       # held for RID_K (open at the verdict)
        add_running(f, now, tmp_path, "pdflip-12-279", rest_start=900, ext_len=512, ended=False, klass="kurz", key=37877)
        ws, _ev = f._test_running[RID_K]
        for w in ws:
            w.note_extend(rids=[RID_K], rests=[REST_AFTER], extend_lens=[REST_AFTER])
        end_forward(f, RID_K)
        for w in ws:
            w.note_extend_done(rids=[RID_K])
        f._d_pf_book().done(rid=RID_K)
        assert f._decode_collect(now + 0.1) == "P"                    # the late running grant is not waited on ...
        assert f.counters["r2_kurz_grant_hold_late"] == 1
    loop = _a.new_event_loop()
    try:
        # ... but the park holds it to its end on D (R6k), no park RPC
        assert loop.run_until_complete(f._wait_bound_park(None, immediate=f.queue[0], cause="before-flip")) == F.R6K_HOLD
        assert calls == []
    finally:
        loop.close()


def test_r4_a_request_at_the_seat_semaphore_when_the_flip_is_decided_rides_without_a_grant():
    """Review A2 (RULES R1a/R6k): a kurz arrival passed both yield checks (no flip yet) and waited at D's seat semaphore; the
    R4 flip became decided (held) meanwhile -> it releases the permit and rides (None), no D grant (an UNBEGUN late grant
    the R6k finish hold could not see)."""
    import asyncio as _a
    import time as _time
    from unittest import mock

    from flliper.srt.environ import envs
    from flliper.srt.pdflip import front as front_mod

    env = {"FLLIPER_PDFLIP_HALF_FLIP_S": str(T_HALF), "FLLIPER_PDFLIP_HALF_X_FRAC": str(HALF),
           "FLLIPER_PDFLIP_ENABLE_ARRIVAL_SEAT_RULE": "0"}
    with mock.patch.dict(os.environ, env), envs.FLLIPER_PDFLIP_DECIDER.override(True):
        now = _time.time()
        f, g = _r4over_scene(now, waited=4.0)                          # R4 still collecting: nothing decided

        class _Sem:
            released = 0

            async def acquire(self):
                g.t_arrive = now - 4.6                                 # T_halb runs out while it waits
                assert f._decode_collect(time.time()) == "hold"        # FLIP_P held for k1: decided
                return True

            def release(self):
                _Sem.released += 1

        import time
        f._d_seat = _Sem()

        async def _no_reading(self, rid):
            return None

        with mock.patch.object(front_mod.Front, "_d_reading_short", _no_reading):
            loop = _a.new_event_loop()
            try:
                got = loop.run_until_complete(f._acquire_short_seat_core(
                    "pdflip-12-116", 110278, [], 64000, 1222, 4096, now))
            finally:
                loop.close()
        assert got is None
        assert _Sem.released == 1 and f.counters["short_seat_yield_after_sem"] == 1
        assert "pdflip-12-116" not in f._d_pf_book().open_rids(now=time.time(), live=f.groups["D"].outstanding,
                                                               idle=lambda r: False)
