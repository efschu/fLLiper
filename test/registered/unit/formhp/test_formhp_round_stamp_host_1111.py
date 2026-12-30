# SPDX-License-Identifier: Apache-2.0
"""formhp-round-stamp-1111 step 2 (host): the POST carries ``at_round`` -- the round head whose issue belongs to it. 0 = no stamp (today's way:
the next head issues). With a stamp > 0 the engine gives the post out ONLY at the head of exactly that round (ENGINE units, the round_plus1
marker of ``rl_post_issue``): earlier heads leave it pending and count ``deferred``, a later head counts ``late`` -- the status word
``RunDriver.post_late()`` reads -- and the post stays pending for the Python fallback (``post_flush`` at the next pause / RUN end, named
"late"). Fields ``at_round`` / ``late`` / ``deferred`` stand before ``item[]`` on BOTH sides (the ABI list grows to 11 words with the offsets of
``at_round`` and ``late``; an ABI drift raises RoundLoopUnavailable, never silent). Python: ``RunDriver.post_submit(items, at_round=0)`` writes the
stamp BEFORE the seq store (same release order as items/n); ``post_stamp_horizon(margin)`` = the ``request_pause`` horizon
(``_first_unfinished_round`` -- one helper for both) plus margin, without a running RUN the consumed word plus margin; ``engine_to_cursor(r, plan_base)``
is df_run's existing offset, nothing second. The switch ``FLLIPER_FORMHP_ROUND_STAMP`` (registered by step 1; read here through ``stamp_on()``):
off -> a passed stamp is refused with counter ``stamp_fallback`` and the named line (first three, then every 32nd), the post rides the next head.
CPU only; the C++ table mirrors :func:`formhp_round_run.post_issue_rule` one by one (pins below).
"""

from __future__ import annotations

import ctypes
import os
import time
import types

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

from flliper.srt.speculative import formhp_round_loop as rl  # noqa: E402
from flliper.srt.speculative import formhp_round_run as rr  # noqa: E402


def _drv():
    """A bare RunDriver with the post block on: the submit path reads nothing else."""
    d = object.__new__(rr.RunDriver)
    d.post = rl.PostC()
    d._post_query = None
    d.stamp_fallback = 0
    d.engine = types.SimpleNamespace(next_round=lambda: 5)
    d.running = (1, 3)
    d.consumed = ctypes.c_uint64(4)
    d.pause = rl.PauseC()
    return d


# --------------------------------------------------------------------------------- the stamp on the post word
def test_post_submit_writes_the_stamp_before_the_seq_and_zero_stays_the_old_way(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_ROUND_STAMP", raising=False)
    d = _drv()
    assert d.post_submit([(1000, 2000, 64, 0)], at_round=9) == 1
    p = d.post
    assert int(p.at_round) == 9 and int(p.n) == 1 and int(p.seq) == 1      # stamp set BEFORE the seq store (items/n/seq one sight)
    assert d.stamp_fallback == 0
    d.post.done = int(d.post.seq)                                          # landed: the next submit is open again
    assert d.post_submit([(1000, 2000, 64, 0)]) == 2                       # plain submit: the stamp field goes back to 0
    assert int(d.post.at_round) == 0


def test_the_stamp_switch_off_refuses_the_stamp_by_name(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_ROUND_STAMP", "0")
    d = _drv()
    assert d.post_submit([(1000, 2000, 64, 0)], at_round=9) == 1
    assert int(d.post.at_round) == 0 and d.stamp_fallback == 1             # off: the post rides the next head, counted + named (never silent)
    d.post.done = int(d.post.seq)                                          # landed: the next submit is open again
    assert d.post_submit([(1000, 2000, 64, 0)]) == 2 and d.stamp_fallback == 1   # a stamp-less submit needs no fallback


def test_post_late_reads_the_status_word():
    d = _drv()
    assert d.post_late() is False
    d.post.late = 2
    assert d.post_late() is True                                           # the boundary names the flush "late" with this word


# --------------------------------------------------------------------------------- the decision table (mirrors rl_post_issue)
def test_the_issue_rule_table_defers_before_counts_late_after_and_issues_unstamped():
    rule = rr.post_issue_rule
    assert rule(7, 9, 3, 1) == "defer"                                     # head before the stamp: pending, nothing else happens
    assert rule(9, 9, 3, 1) == "issue"                                     # the stamped head
    assert rule(10, 9, 3, 1) == "issue_late"                               # review B1: unstRICT past the head -- issued, counted late only
    assert rule(10, 9 | (1 << 63), 3, 1) == "late"                         # STRICT past the head: held for the Python fallback, counted
    assert rule(9, 9 | (1 << 63), 3, 1) == "issue"                         # the strict head itself issues as usual
    assert rule(4, 0, 3, 1) == "issue"                                     # no stamp: today's way, any head
    assert rule(0, 9, 3, 1) == "issue"                                     # Python's own apply (pause / RUN end): no stamp rule
    assert rule(9, 9, 5, 5) == "idle"                                      # nothing pending


def test_the_horizon_and_the_cursor_translation():
    d = _drv()
    assert rr.RunDriver.post_stamp_horizon(d, 2) == 7                      # max(next_round 5, running-first 3) + margin 2 -- ENGINE units
    assert rr.RunDriver.request_pause(d) == 5 and int(d.pause.req) == 5    # ONE helper for pause and stamp (the §14 formula)
    d.running = None
    assert rr.RunDriver.post_stamp_horizon(d, 1) == 5                      # no RUN in flight: consumed (4) + margin
    assert rr.RunDriver.request_pause(d) is None                           # the pause rule stands: nothing to pause without a RUN
    assert rr.engine_to_cursor(7, 3) == 10                                 # the df_run offset: cursor = engine round + plan_base
    assert rr.engine_to_cursor(7, 0) == 7


# --------------------------------------------------------------------------------- the mirror + the ABI
def test_the_handback_margin_meets_the_next_head_and_misses_are_only_counted():
    """B1' : the hand-back stamps horizon(1) -- the head AFTER the next. Healthy: the head meets the stamp, late stays 0.
    Missed head (GIL, engine elsewhere): the unstRICT post is issued AT THAT head anyway and only counted late."""
    try:
        L = rl.lib()
    except rl.RoundLoopUnavailable as exc:
        pytest.skip(f"round loop library unavailable: {exc}")
    sim = rl.HostSimDriver(delay_s=0.0)
    drv = object.__new__(rr.RunDriver)
    drv.engine = types.SimpleNamespace(next_round=lambda: 11)
    drv.running = (1, 10)
    drv.consumed = ctypes.c_uint64(11)
    drv.post_flushes = {}
    drv.stamp_fallback = 0
    drv.late_at_submit = 0
    ah_sim = sim
    drv.engine = types.SimpleNamespace(driver=ah_sim, cfg=types.SimpleNamespace(stream=ah_sim.stream), next_round=lambda: 11)
    rr.RunDriver._post_init(drv, drv.engine)
    p = drv.post
    ah, sh = ctypes.addressof(p), ctypes.c_void_p(int(p.stream))

    def head(r: int) -> Tuple[int, int, int]:
        rc = int(L.formhp_rl_native_post(ah, 0, r, sh))
        sim.drain()
        return rc, int(p.done), int(p.late)

    dst = (ctypes.c_char * 64)()
    src = (ctypes.c_char * 64)()
    h = rr.RunDriver.post_stamp_horizon(drv, 1)
    assert h == 12                                                          # max(next_round 11, running-first 10) + 1 -- the head AFTER the next
    s1 = drv.post_submit([(ctypes.addressof(dst), ctypes.addressof(src), 64, 0)], at_round=h)
    rc, done, late = head(11)                                               # healthy: round 11's head marker 12 == stamp
    assert (done, late) == (int(s1), 0)                                     # late stays 0 -- a healthy post is NOT counted late
    s2 = drv.post_submit([(ctypes.addressof(dst), ctypes.addressof(src), 64, 0)], at_round=rr.RunDriver.post_stamp_horizon(drv, 1))
    rc, done, late = head(13)                                               # the engine skipped a head (GIL): marker 14 > stamp 13
    assert (done, late) == (int(s2), 1)                                     # issued anyway (unstRICT), counted late once
    src2 = drv.post_submit([(ctypes.addressof(dst), ctypes.addressof(src), 64, 0)], at_round=rr.RunDriver.post_stamp_horizon(drv, 1))
    assert drv.post_late() is False                                         # basis at THIS submit: the earlier late is not this post's


def test_the_mirror_lays_the_stamp_fields_before_the_items():
    P = rl.PostC
    assert P.at_round.offset == P.ns_sum.offset + 8                        # one uint64 after ns_sum ...
    assert P.late.offset == P.at_round.offset + 8                          # ... the late word next to it ...
    assert P.deferred.offset == P.late.offset + 8                          # ... and the defer count, all BEFORE item[]
    assert P.item.offset == P.deferred.offset + 8
    w = rl.post_abi_expected()
    assert len(w) == 11 and w[9] == P.at_round.offset and w[10] == P.late.offset   # the ABI list: 11 words, the two new offsets at [9] / [10]


def test_an_abi_drift_never_stays_silent():
    try:
        path = rl.build_library()
    except rl.RoundLoopUnavailable as exc:                                 # no g++ here: the named fallback is itself the behavior under test
        assert "g++" in str(exc)
        return
    rl.lib(path)                                                           # the honest mirror passes
    real = rl.post_abi_expected
    try:
        rl.post_abi_expected = lambda: (0,) * len(real())                  # the mirror with a deliberately wrong layout
        with pytest.raises(rl.RoundLoopUnavailable) as e:
            rl.lib(path)
        assert "post ABI drift" in str(e.value)                            # drift = named, the caller falls back to the pause way
    finally:
        rl.post_abi_expected = real


# --------------------------------------------------------------------------------- the engine half (real library when present)
def test_the_engine_head_follows_the_stamp_table():
    try:
        L = rl.lib()
    except rl.RoundLoopUnavailable as exc:                     # no g++ here: the table is still pinned through the Python mirror
        pytest.skip(f"round loop library unavailable: {exc}")
    sim = rl.HostSimDriver(delay_s=0.0)
    drv = object.__new__(rr.RunDriver)
    drv.engine = types.SimpleNamespace(driver=sim, cfg=types.SimpleNamespace(stream=sim.stream))
    drv.post_flushes = {}
    drv.stamp_fallback = 0
    rr.RunDriver._post_init(drv, drv.engine)                   # the real post words over the host-sim stream (PDrv's way)
    p = drv.post
    assert p is not None, "the post words are on with the handback-nopause default"
    dst = (ctypes.c_char * 64)()
    src = (ctypes.c_char * 64)()
    ah, sh = ctypes.addressof(p), ctypes.c_void_p(int(p.stream))

    def head(r: int) -> Tuple[int, int, int, int]:
        rc = int(L.formhp_rl_native_post(ah, 0, r, sh))
        sim.drain()                                            # JOIN before the next look: the worker must not touch the buffers later
        return rc, int(p.done), int(p.posts), int(p.late)

    s1 = drv.post_submit([(ctypes.addressof(dst), ctypes.addressof(src), 64, 0)], at_round=6)      # stamp 6, unstRICT
    rc, done, posts, late = head(4)                                                               # head marker 5 < stamp: DEFER
    assert (rc, done, posts, late) == (0, 0, 0, 0)
    assert int(p.deferred) == 1
    rc, done, posts, late = head(5)                                                               # head marker 6 == stamp: ISSUE
    assert (rc, done, posts, late) == (0, int(s1), 1, 0)
    s2 = drv.post_submit([(ctypes.addressof(dst), ctypes.addressof(src), 64, 0)], at_round=7)      # landed -> next post, unstRICT
    assert s2 == s1 + 1 and drv.post_late() is False                                              # basis taken at THIS submit (review B3)
    rc, done, posts, late = head(8)                                                               # marker 9 > stamp, unstRICT
    assert (done, posts, late) == (int(s2), 2, 1) and drv.post_late() is True                     # review B1: issued anyway, late counted only
    s3 = drv.post_submit([(ctypes.addressof(dst), ctypes.addressof(src), 64, 0)], at_round=12, strict=True)
    assert int(p.at_round) == 12 | (1 << 63)                                                      # the strict bit rides the stamp word
    assert drv.post_late() is False                                                               # B3: the earlier late is NOT this post's
    rc, done, posts, late = head(8)                                                               # marker 9 < 12: DEFER again
    assert (done, posts, late) == (int(s2), 2, 1)
    rc, done, posts, late = head(12)                                                              # marker 13 > 12, STRICT: held
    assert (done, posts, late) == (int(s2), 2, 2) and drv.post_late() is True
    rc2 = int(rl.post_apply(p, L))
    sim.drain()
    assert rc2 == 1 and int(p.done) == int(s3)                                                    # Python's boundary apply: no stamp rule there


# --------------------------------------------------------------------------------- the source pins
def test_the_c_side_mirrors_the_table_and_guards_the_abi():
    base = os.path.normpath(os.path.join(os.path.dirname(rl.__file__), "..", "layers", "moe", "formhp_csrc"))
    h = open(os.path.join(base, "formhp_round_loop.h"), encoding="utf-8").read()
    assert h.count("uint64_t at_round;") == 1 and h.count("uint64_t late;") == 1 and h.count("offsetof at_round") == 1     # fields before item[], both offsets listed
    cpp = open(os.path.join(base, "formhp_round_loop.cpp"), encoding="utf-8").read()
    assert cpp.count("round_plus1 != 0 && at != 0 && round_plus1 != at") == 1               # the filter: same table as post_issue_rule
    assert cpp.count("if (round_plus1 < at) {") == 1                                        # defer before the head ...
    assert cpp.count("p->late += 1;") == 1                                                  # ... past it counted either way ...
    assert cpp.count("if (w >> 63) return 0;") == 1                                         # ... strict HELD for the fallback, unstRICT falls through to the issue
    assert cpp.count("offsetof(FormhpRlPost, at_round)") == 1                               # the ABI list grew with the stamp word
    assert cpp.count("if (out == nullptr || n < 11) return -1;") >= 1                       # too few words: the guard answers -1 (drift, named)
    cas = open(rr.__file__, encoding="utf-8").read()
    hb = open(os.path.join(os.path.dirname(rr.__file__), "..", "formhp_handback_nopause.py"), encoding="utf-8").read()
    assert hb.count("hp(1) if callable(hp) else 0") == 1 and hb.count("hp(0)") == 0        # B1': the margin rides the hand-back call
    assert cas.count("p.at_round = int(at_round)") == 1                                     # stamp before the seq store, on the Python side too
    assert cas.count("self._first_unfinished_round()") == 2                                 # pause + horizon read the ONE helper


# --------------------------------------------------------------------------------- formhp-nohalt-1120: the HELD post
# (a table flip coupled to a stamped peer record goes out at
# the head of round R without a pause of the RUN; the engine waits at that head only while Python has not released it)
def test_the_issue_rule_table_knows_the_held_and_the_void_post():
    rule = rr.post_issue_rule
    held = 9 | rl.POST_STRICT | rl.POST_HELD
    assert rule(7, held, 3, 1) == "defer"                                   # before the head: pending, as every stamped post
    assert rule(9, held, 3, 1) == "wait"                                    # AT the head: the engine waits for the release ...
    assert rule(9, held & ~rl.POST_HELD, 3, 1) == "issue"                   # ... released: the strict head issues
    assert rule(0, held, 3, 1) == "held"                                    # Python's own apply never issues an unreleased post
    assert rule(10, held, 3, 1) == "late"                                   # published behind its head: strict, held for the caller's void
    for rh in (0, 7, 9, 10):
        assert rule(rh, held | rl.POST_VOID, 3, 1) == "void"                # withdrawn: dropped at any look
    assert rule(9, held | rl.POST_VOID, 5, 5) == "idle"


def _held_rig():
    L = rl.lib()
    sim = rl.HostSimDriver(delay_s=0.0)
    drv = object.__new__(rr.RunDriver)
    drv.engine = types.SimpleNamespace(driver=sim, cfg=types.SimpleNamespace(stream=sim.stream), next_round=lambda: 4)
    drv.post_flushes = {}
    drv.stamp_fallback = 0
    drv.late_at_submit = 0
    drv.L = L
    drv.running = (1, 0)
    drv.pause = rl.PauseC()
    rr.RunDriver._post_init(drv, drv.engine)
    p = drv.post
    ah, sh = ctypes.addressof(p), ctypes.c_void_p(int(p.stream))
    bufs = ((ctypes.c_char * 64)(), (ctypes.c_char * 64)())
    item = [(ctypes.addressof(bufs[0]), ctypes.addressof(bufs[1]), 64, 0)]

    def head(r: int) -> int:
        rc = int(L.formhp_rl_native_post(ah, 0, r, sh))
        sim.drain()
        return rc

    return L, sim, drv, p, head, item, bufs


def test_a_held_post_released_before_its_head_is_issued_there_without_any_wait(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_ROUND_STAMP", raising=False)
    try:
        L, sim, drv, p, head, item, _keep = _held_rig()
    except rl.RoundLoopUnavailable as exc:
        pytest.skip(f"round loop library unavailable: {exc}")
    assert head(3) == 0 and int(p.head) == 4                               # the engine's head word: round 3's marker
    seq, seen = drv.post_submit_held(item, at_round=6)
    assert seen == 4 and seen < 6                                          # the publish reads the head behind its seq store: the engine is before R
    assert int(p.at_round) == 6 | rl.POST_STRICT | rl.POST_HELD and drv.post_held()
    assert head(4) == 0 and int(p.done) == 0 and int(p.deferred) == 1      # marker 5 < 6: deferred, held or not
    drv.post_release()                                                     # the peer record is out
    assert not drv.post_held() and int(p.at_round) == 6 | rl.POST_STRICT
    assert head(5) == 0                                                    # marker 6 == stamp: issued AT the head ...
    assert int(p.done) == seq and int(p.posts) == 1 and int(p.round) == 6
    assert (int(p.holds), int(p.hold_ns), int(p.late)) == (0, 0, 0)        # ... and the engine never waited


def test_the_engine_waits_at_the_head_for_the_release_and_then_issues():
    try:
        L, sim, drv, p, head, item, _keep = _held_rig()
    except rl.RoundLoopUnavailable as exc:
        pytest.skip(f"round loop library unavailable: {exc}")
    import threading

    seq, seen = drv.post_submit_held(item, at_round=6)
    t = threading.Timer(0.05, drv.post_release)                            # the scheduler thread is slow: the record goes out 50 ms later
    t.start()
    t0 = time.perf_counter()
    assert head(5) == 0                                                    # the head R: the engine WAITS inside this call ...
    waited = time.perf_counter() - t0
    t.join()
    assert waited >= 0.04 and int(p.done) == seq and int(p.posts) == 1     # ... and issues the post the moment it is released -- on round R, not later
    assert int(p.holds) == 1 and int(p.hold_ns) >= 40_000_000 and int(p.hold_ns_max) == int(p.hold_ns)


def test_a_void_drops_the_post_before_its_head_at_its_head_and_from_python():
    try:
        L, sim, drv, p, head, item, _keep = _held_rig()
    except rl.RoundLoopUnavailable as exc:
        pytest.skip(f"round loop library unavailable: {exc}")
    import threading

    seq, _seen = drv.post_submit_held(item, at_round=6)                    # (a) voided before the head
    drv.post_void()
    assert head(3) == 0 and int(p.done) == seq and int(p.posts) == 0 and int(p.voided) == 1
    assert drv.post_landed()                                               # the post words are free again
    seq2, _seen = drv.post_submit_held(item, at_round=8)                   # (b) voided while the engine waits at the head
    t = threading.Timer(0.03, drv.post_void)
    t.start()
    assert head(7) == 0
    t.join()
    assert int(p.done) == seq2 and int(p.posts) == 0 and int(p.voided) == 2 and int(p.holds) == 1
    seq3, _seen = drv.post_submit_held(item, at_round=10)                  # (c) no RUN: Python takes the void itself
    drv.running = None
    drv.post_void()
    sim.drain()
    assert int(p.done) == seq3 and int(p.posts) == 0 and int(p.voided) == 3


def test_a_post_published_behind_its_head_reads_the_head_and_is_never_issued_unreleased():
    try:
        L, sim, drv, p, head, item, _keep = _held_rig()
    except rl.RoundLoopUnavailable as exc:
        pytest.skip(f"round loop library unavailable: {exc}")
    assert head(8) == 0                                                    # the engine is at round 8 (marker 9) ...
    seq, seen = drv.post_submit_held(item, at_round=6)                     # ... and the scheduler thread publishes for the head 6 it read long ago
    assert seen == 9 and seen >= 6                                         # the caller's rule: head >= R -> void, nothing goes to the peers
    assert head(9) == 0 and int(p.done) == 0 and int(p.late) == 1          # strict past its head: never issued by the engine
    assert int(rl.post_apply(p, L)) == 0 and int(p.done) == 0              # ... and never by Python's own apply while it is held
    drv.post_void()
    assert head(10) == 0 and int(p.done) == seq and int(p.posts) == 0


def test_a_release_that_never_comes_ends_the_run_by_name_and_flips_nothing():
    try:
        L, sim, drv, p, head, item, _keep = _held_rig()
    except rl.RoundLoopUnavailable as exc:
        pytest.skip(f"round loop library unavailable: {exc}")
    p.hold_limit_ns = 5_000_000                                            # 5 ms instead of the 5 s default
    seq, _seen = drv.post_submit_held(item, at_round=6)
    assert head(5) == -1019                                                # the named error: the RUN ends, the host map did NOT flip alone
    assert int(p.done) == 0 and int(p.posts) == 0 and int(p.errors) == 1 and int(p.last_rc) == -1019


def test_the_held_words_sit_behind_the_items_and_a_refusal_writes_nothing(monkeypatch):
    P = rl.PostC
    assert P.head.offset == P.item.offset + ctypes.sizeof(rl.PostItemC) * rl.POST_ITEMS
    assert [P.holds.offset, P.hold_ns.offset, P.hold_ns_max.offset, P.hold_limit_ns.offset, P.voided.offset] == [P.head.offset + 8 * i for i in range(1, 6)]
    d = _drv()
    d.L = types.SimpleNamespace(formhp_rl_post_publish=lambda a, s: 0)
    monkeypatch.setenv("FLLIPER_FORMHP_ROUND_STAMP", "0")
    assert d.post_submit_held([(1000, 2000, 64, 0)], at_round=9) is None and int(d.post.seq) == 0     # stamps off: no held post (the pause way stays)
    monkeypatch.delenv("FLLIPER_FORMHP_ROUND_STAMP")
    assert d.post_submit_held([(1000, 2000, 64, 0)], at_round=0) is None and int(d.post.n) == 0       # a held post needs its head
    d.L = types.SimpleNamespace()                                                                      # an old library without the entry
    assert d.post_submit_held([(1000, 2000, 64, 0)], at_round=9) is None
    base = os.path.normpath(os.path.join(os.path.dirname(rl.__file__), "..", "layers", "moe", "formhp_csrc"))
    cpp = open(os.path.join(base, "formhp_round_loop.cpp"), encoding="utf-8").read()
    assert cpp.count("__atomic_store_n(&p->head, round + 1, __ATOMIC_SEQ_CST);") == 1                  # the head store before the seq load ...
    assert cpp.count("__atomic_store_n(&p->seq, seq, __ATOMIC_SEQ_CST);") == 1                         # ... the publish's seq store before its head read
    assert cpp.count("if (round_plus1 == 0) return 0;            // Python's own apply never issues a post it has not released") == 1
