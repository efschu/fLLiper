# SPDX-License-Identifier: Apache-2.0
"""formhp-longctx-1109: the chunk room is not lent for a request the starvation guard holds, nor for a short turn the gate never asked.

230v7w2 (image da9a7761c, boot_weg2_dkrnfnvfp4bbar1sw311090750_da9a7761c7_1109_075059.D.log, 6 agents with 150k-370k context, KV 1048576):
  * 341 ``FORMHP-KVELASTIC grow`` (slots_per_layer 131->117 class, arena -1.2..-2.6 GiB, unmap 58-82 ms), 330 ``FORMHP-KV-WAIT kind=chunk why=room``
    = 28443.5 ms on the scheduler thread (mean 86.2 ms), but only 118 prefill passes (FORMHP-PFGAP);
  * ``FORMHP-ROOM-PAIR`` / ``FORMHP-DSTALL boot_empty_lends`` 109 -> 368: 259 of the 341 grows were given back with NO prefill forward;
  * the lends were for "a 960-row chunk (fits 64, remaining 958)" -- the 930-row turn a678cccd on a 128000-row context, which the adder then refused:
    ``D-ADMIT-REFUSED rid=a678cccd ... gate=starve_hold head=bbb32570 price=133026 running=897653 head_need=111593 pool=1048576 uncached=930``;
  * FORMHP-HOSTIDLE bs 3-5: card 31-43 ms per round, rungap 130-215 ms per round, 34-56 RUN switches per 64 rounds -- the decode idles between RUNs
    while the scheduler thread lends and returns the room for a request that never runs.
Cause: ``chunk_fit_width`` asked the room gate only for requests >= ROOM_MIN_ROWS (1024), and the gate did not know the starvation guard.

Pinned (CPU only):
  (1) the 230v7w2 shape (128k and 300k context): no room is asked for the held short turn; the control (both switches off) asks it (the 960er lend);
  (2) the 10-pass loop: fix = 0 grows / 0 ms KV-WAIT, control = 10 grows / 862 ms (86.2 ms each, the boot's mean); mutants red;
  (3) no false hold: tiny, co-fitting, head gone, head expired, guard off -> the room is asked;
  (4) ``would_hold`` is the admission's ``verdict`` without side effects (same rule, no counters);
  (5) a short turn whose room went back without a forward is a pair-memo subject;
  (6) defaults ON, the gate's ON line names the switches.
"""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import types  # noqa: E402

import pytest  # noqa: E402

from flliper.srt import formhp_chunk_fit as cf  # noqa: E402
from flliper.srt import formhp_kv_elastic as KE  # noqa: E402
from flliper.srt import formhp_room_gate as RG  # noqa: E402
from flliper.srt import formhp_scheduler_hooks as H  # noqa: E402
from flliper.srt.managers import admission_starvation as AS  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

PAGE = 64
POOL = 1048576
#: 230v7w2: 330 KV-WAITs summing 28443.5 ms on the scheduler thread
KV_WAIT_MEAN_MS = 28443.5 / 330
#: D-ADMIT-REFUSED rid=a678cccd ... price=133026 running=897653 head_need=111593 pool=1048576 uncached=930
SHORT_FOOT, RUNNING, HEAD_NEED, UNCACHED = 133026, 897653, 111593, 930
CLIP = 4096


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    for k in ("FLLIPER_FORMHP_ROOM_ADMIT_GATE", "FLLIPER_FORMHP_ROOM_REFUSAL_MEMO", "FLLIPER_FORMHP_ROOM_SEATED",
              "FLLIPER_FORMHP_ROOM_GATE_ALL_ROWS", "FLLIPER_FORMHP_ROOM_STARVE_GATE", "FLLIPER_ADMIT_STARVE_GUARD",
              "FLLIPER_ADMIT_STARVE_MAX_S", "FLLIPER_ADMIT_STARVE_TINY_ROWS", "FLLIPER_CLIP_MAX_NEW_TOKENS_ESTIMATION"):
        monkeypatch.delenv(k, raising=False)
    from flliper.srt import formhp_pdconc as _P

    _P.reset_serial_rounds_for_tests()
    KE.install(None)
    yield
    KE.install(None)
    _P.reset_serial_rounds_for_tests()


class _Fit:
    """ChunkFit's surface for the hook: every ask with rows is a grow that costs the boot's mean KV-WAIT on the scheduler thread."""

    cap, page = 16384, PAGE

    def __init__(self):
        self.asked = []
        self.grows = 0
        self.kv_wait_ms = 0.0
        self.held = False
        self.last_room_grow = False
        self.last_room_pair = False

    def decide(self, forward_ct: int, first_rem=None, more_waiting=False) -> int:
        return 64  # 230v7w2: "fits 64" without the room

    def room(self, rows_fit: int, remaining: int, decoding: bool = False, **_facts) -> None:
        # the hook asks again in the same pass (formhp-roomconverge-1102 top-up): a held room is not a second grow
        self.asked.append(int(remaining))
        self.last_room_grow = int(remaining) > 0
        if self.last_room_grow and not self.held:
            self.held = True
            self.grows += 1
            self.kv_wait_ms += KV_WAIT_MEAN_MS
        elif int(remaining) <= 0:
            self.held = False  # prefill-done: given back

    def release_refused(self, why: str) -> bool:
        self.held = False  # formhp-overbook-1107: the admission refused, the room goes back at this event (an empty lend)
        return False


class _Req:
    def __init__(self, rid, n, dev=0, host=0, max_new=CLIP, out=0):
        self.rid = rid
        self.origin_input_ids = list(range(n))
        self.output_ids = list(range(out))
        self.prefix_indices = list(range(dev))
        self.host_hit_length = host
        self.sampling_params = types.SimpleNamespace(max_new_tokens=max_new)

    def finished(self):
        return False


class _Alloc:
    def __init__(self, avail, size=POOL):
        self.avail, self.size = avail, size

    def available_size(self):
        return self.avail


class _Tree:
    def __init__(self, evictable):
        self.ev = evictable

    def evictable_size(self):
        return self.ev


def _running(total_foot=RUNNING, n=4):
    """n running sessions whose footprints (context + min(max_new, CLIP)) sum to ``total_foot`` (the refusal line's ``running``)."""
    ctx = total_foot - n * CLIP
    sizes = [ctx // n] * n
    sizes[0] += ctx - sum(sizes)
    return [_Req(f"run{i}", c, dev=c) for i, c in enumerate(sizes)]


def _short(ctx=SHORT_FOOT - CLIP):
    return _Req("a678cccd", ctx, dev=ctx - UNCACHED)  # 930 uncached rows on a 128000-row (or 300000-row) device prefix


def _head():
    return _Req("bbb32570", HEAD_NEED - CLIP, dev=HEAD_NEED - CLIP - 14569)  # REPREFILL prompt=107497 computed=14569; footprint 111593


def _sched(queue, seats=1, running=None, avail=2880, evictable=44096):
    run = _running() if running is None else running
    s = types.SimpleNamespace(_formhp_chunk_fit=_Fit(), forward_ct=7, chunked_req=None, waiting_queue=list(queue), page_size=PAGE,
                              running_batch=types.SimpleNamespace(reqs=run, is_empty=lambda: not run),
                              token_to_kv_pool_allocator=_Alloc(avail), tree_cache=_Tree(evictable),
                              new_token_ratio_tracker=types.SimpleNamespace(current=0.098),
                              admission_limiter=types.SimpleNamespace(current=6), last_batch=None)
    s.get_num_allocatable_reqs = lambda bs: seats
    return s


def _engage(s, head="bbb32570", head_foot=HEAD_NEED, age_s=2.2):
    """The guard's state as STARVE-GUARD ENGAGE left it (head=bbb32570 footprint=111593 pool=1048576; the refusal line says head_waited_s=2.2)."""
    st = AS.state_of(s)
    st.head, st.head_foot, st.pool = head, int(head_foot), POOL
    st.t_engaged = AS._now() - float(age_s)
    return st


def _repro(ctx=SHORT_FOOT - CLIP):
    short = _short(ctx)
    s = _sched([short, _head()], seats=1)  # the free seat goes to the short turn (the head waits behind the queue order of this pass)
    _engage(s)
    return s, short


# ---------------------------------------------------------------------------------------------------------------------------
# (1) the 230v7w2 shape
# ---------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("ctx", [SHORT_FOOT - CLIP, 300000])
def test_repro_230v7w2_the_held_short_turn_lends_no_room(ctx):
    s, short = _repro(ctx)
    held = AS.would_hold(s, short)
    from flliper.srt.managers import admission_budget as AB

    foot = AB.footprint_rows(short)[1]
    assert held == dict(head="bbb32570", price=foot, running=RUNNING, head_need=HEAD_NEED, pool=POOL)
    assert HEAD_NEED + RUNNING + foot > POOL  # 111593 + 897653 + 133026 = 1142272 > 1048576: the guard holds it
    assert cf.uncached_rows(short) == UNCACHED < cf.ROOM_MIN_ROWS  # below the old gate's floor: before 1109 never asked
    H.chunk_fit_width(s, 16384)
    assert s._formhp_chunk_fit.asked == [0]  # no grow, nothing to hand back
    assert s._formhp_chunk_fit.kv_wait_ms == 0.0
    g = s._formhp_room_gate
    assert g.n_starve == 1 and g.n_short == 1


def test_control_both_switches_off_is_the_960_row_lend(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_ROOM_GATE_ALL_ROWS", "0")
    monkeypatch.setenv("FLLIPER_FORMHP_ROOM_STARVE_GATE", "0")
    s, _ = _repro()
    H.chunk_fit_width(s, 16384)
    assert s._formhp_chunk_fit.asked[0] == UNCACHED  # the lend for the 930-row turn ("give ... for a 960-row chunk (fits 64, remaining 958)": CHUNK-FIT page-ceils the rest)
    assert s._formhp_chunk_fit.kv_wait_ms == pytest.approx(KV_WAIT_MEAN_MS)


# ---------------------------------------------------------------------------------------------------------------------------
# (2) the loop: lend -> starve_hold -> hand back -> lend ...
# ---------------------------------------------------------------------------------------------------------------------------
def _stamped(rid, gate):
    from flliper.srt.pdflip import d_admit_refusal as DAR

    return types.SimpleNamespace(can_run_list=[], **{DAR.STAMP_ATTR: (rid, gate, "OTHER", {})})


def _loop(s, short, passes=10):
    for _ in range(passes):
        H.chunk_fit_width(s, 16384)
        H.note_admit_refused(s, short, "OTHER", adder=_stamped(short.rid, AS.GATE))
        s.running_batch.reqs = list(s.running_batch.reqs)  # the composition stays (the four sessions decode on)
    f = s._formhp_chunk_fit
    return f.grows, f.kv_wait_ms


def test_loop_fix_no_grow_no_kv_wait():
    s, short = _repro()
    grows, ms = _loop(s, short)
    assert (grows, ms) == (0, 0.0)


def test_loop_control_one_grow_and_one_kv_wait_per_pass(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_ROOM_GATE_ALL_ROWS", "0")
    monkeypatch.setenv("FLLIPER_FORMHP_ROOM_STARVE_GATE", "0")
    s, short = _repro()
    grows, ms = _loop(s, short)
    assert grows == 10 and ms == pytest.approx(10 * KV_WAIT_MEAN_MS)  # 862 ms of scheduler thread per 10 passes, the decode idles between RUNs


def test_mutant_gate_only_for_long_rows_is_red(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_ROOM_GATE_ALL_ROWS", "0")  # the starve gate is there, but the short turn never reaches it
    s, short = _repro()
    with pytest.raises(AssertionError):
        assert _loop(s, short) == (0, 0.0)


def test_mutant_no_starve_gate_is_red(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_ROOM_STARVE_GATE", "0")  # all rows gated: the memo alone catches it only AFTER the first empty lend
    s, short = _repro()
    grows, ms = _loop(s, short)
    assert grows == 1  # one empty lend per state change (the running set changes with every finished turn in the boot)
    with pytest.raises(AssertionError):
        assert (grows, ms) == (0, 0.0)


def test_mutant_would_hold_blind_is_red(monkeypatch):
    monkeypatch.setattr(AS, "would_hold", lambda *a, **k: None)
    s, short = _repro()
    H.chunk_fit_width(s, 16384)
    with pytest.raises(AssertionError):
        assert s._formhp_chunk_fit.asked == [0]


# ---------------------------------------------------------------------------------------------------------------------------
# (3) no false hold: the guard admits it -> the room is asked as before
# ---------------------------------------------------------------------------------------------------------------------------
def test_a_tiny_turn_is_not_held():
    short = _Req("tiny", 9000, dev=9000 - UNCACHED)  # footprint 13096 <= 16384
    s = _sched([short, _head()])
    _engage(s)
    H.chunk_fit_width(s, 16384)
    assert s._formhp_chunk_fit.asked[0] == UNCACHED


def test_a_cofitting_turn_is_not_held():
    s, short = _repro()
    s.running_batch.reqs = _running(RUNNING - 200000)  # head 111593 + running 697653 + 133026 <= 1048576
    H.chunk_fit_width(s, 16384)
    assert s._formhp_chunk_fit.asked[0] == UNCACHED


def test_head_gone_or_expired_or_guard_off_holds_nothing(monkeypatch):
    s, short = _repro()
    s.waiting_queue = [short]  # the head was admitted / aborted: the admission's pass_begin releases it -- no hold before that
    H.chunk_fit_width(s, 16384)
    assert s._formhp_chunk_fit.asked[0] == UNCACHED
    s, short = _repro()
    _engage(s, age_s=301.0)  # past FLLIPER_ADMIT_STARVE_MAX_S (300 s): the guard expires it this pass
    H.chunk_fit_width(s, 16384)
    assert s._formhp_chunk_fit.asked[0] == UNCACHED
    monkeypatch.setenv("FLLIPER_ADMIT_STARVE_GUARD", "0")
    s, short = _repro()
    H.chunk_fit_width(s, 16384)
    assert s._formhp_chunk_fit.asked[0] == UNCACHED


def test_the_head_itself_is_not_held_by_the_starve_gate():
    s, _ = _repro()
    assert AS.would_hold(s, s.waiting_queue[1]) is None


# ---------------------------------------------------------------------------------------------------------------------------
# (4) one rule, no side effects
# ---------------------------------------------------------------------------------------------------------------------------
def test_would_hold_is_verdict_without_side_effects():
    s, short = _repro()
    st = AS.state_of(s)
    before = (dict(AS.STATS), st.held, st.held_total, dict(st.holds_by_rid))
    w = AS.would_hold(s, short)
    assert (dict(AS.STATS), st.held, st.held_total, dict(st.holds_by_rid)) == before
    v = AS.verdict(s, None, short, s.running_batch)
    assert v is not None and v[0] == AS.GATE
    assert {k: v[1][k] for k in ("head", "price", "running", "head_need", "pool")} == w
    assert st.held == before[1] + 1  # the admission's verdict still counts its hold


def test_verdict_unchanged_for_tiny_and_cofit():
    s, _ = _repro()
    t0, c0 = AS.STATS["tiny_pass"], AS.STATS["cofit_pass"]
    assert AS.verdict(s, None, _Req("tiny", 9000), s.running_batch) is None
    assert AS.STATS["tiny_pass"] == t0 + 1
    s.running_batch.reqs = _running(RUNNING - 200000)
    assert AS.verdict(s, None, _short(), s.running_batch) is None
    assert AS.STATS["cofit_pass"] == c0 + 1


# ---------------------------------------------------------------------------------------------------------------------------
# (5) the pair memo covers the short turns
# ---------------------------------------------------------------------------------------------------------------------------
def test_a_short_turn_whose_room_went_back_without_a_forward_is_memoized(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_ROOM_STARVE_GATE", "0")
    short = _short()
    s = _sched([short])  # no head: no starve hold, the room is lent
    H.chunk_fit_width(s, 16384)
    assert s._formhp_chunk_fit.asked[0] == UNCACHED
    s._formhp_chunk_fit.last_room_pair = True  # ChunkFit.room: the grow went back with no extend forward (FORMHP-ROOM-PAIR)
    H.chunk_fit_width(s, 16384)
    assert short.rid in s._formhp_room_gate.refused
    H.chunk_fit_width(s, 16384)
    assert s._formhp_chunk_fit.asked[-1] == 0


# ---------------------------------------------------------------------------------------------------------------------------
# (6) defaults
# ---------------------------------------------------------------------------------------------------------------------------
def test_defaults_on_and_named():
    from flliper.srt.environ import envs

    assert envs.FLLIPER_FORMHP_ROOM_GATE_ALL_ROWS.get() is True
    assert envs.FLLIPER_FORMHP_ROOM_STARVE_GATE.get() is True
    assert RG.all_rows_on() and RG.starve_gate_on()
    line = RG.on_line()
    assert "starve_gate=on" in line and "all_rows=on" in line
