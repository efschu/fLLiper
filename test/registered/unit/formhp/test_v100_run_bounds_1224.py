# SPDX-License-Identifier: Apache-2.0
"""v100-1224 (FORMHP-CXXRUN-BOUNDS): a RUN goes on over a row's second checkpoint.

A checkpoint of the linear states goes into one of two rows a request has; the host names the next one when it has seen the last. The card is told the row at the RUN's start only, so a RUN may cross ONE checkpoint a
row and ended before the second: 136 of the 372 ends of Qwen start 16f, with one session every 23 to 50 rounds, 15 to 35 ms each until the next RUN went on. A switch to the same rows (the way a session leaves or
joins inside a RUN) gives the card the row of now, and the bound that belongs to it.

The real composer, engine, gate and event loop over the simulated card of test_formhp_cxxrun_s2b2_1105: every token is the reference's, every checkpoint lies in the row the host hands on."""
from __future__ import annotations

import logging
import os
import sys
import threading
import time
import traceback
import types

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

import test_formhp_decodeown_s2_switch_1107 as S2  # noqa: E402
from flliper.srt.speculative import formhp_df_run as dfr  # noqa: E402
from flliper.srt.speculative import formhp_df_switch as sw  # noqa: E402
from flliper.srt.speculative import formhp_rope_event as rope  # noqa: E402
from flliper.srt.speculative import formhp_round_run as rr  # noqa: E402
from flliper.srt.speculative import formhp_round_run_sched as rs  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=90, suite="base-a-test-cpu")
W, BLOCK, ENV = S2.W, S2.BLOCK, "FLLIPER_FORMHP_CXXRUN_BOUNDS"
L, _fresh = S2.L, S2._fresh


class World(S2.SwitchWorld):
    """The simulated card with the two questions of the scheduler; it runs at most ``hold_ahead`` rounds ahead of the consumer, as a card does whose rounds take 14 ms."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.w.cxxrun_bounds_due = self.run.bounds_due

    def _hold(self):
        t_end = time.monotonic() + 30.0
        while self.consumed_fn is not None and time.monotonic() < t_end and len(self.rows_seen) - len(self.py_rounds) - int(self.consumed_fn()) > self.hold_ahead:
            time.sleep(0.0002)


def _go(L, monkeypatch, on="1", max_tokens=500, starts=(100, 200), interval=128, before=None, first=None, join_at=10 ** 9):
    """``first`` = the tokens of request 0 (default: as many as the other); ``join_at`` = its tokens at which request 2 stands ready to join."""
    from flliper.srt.managers.scheduler import Scheduler

    monkeypatch.setenv(ENV, on)
    monkeypatch.setenv("FLLIPER_FORMHP_CXXRUN_LEAVE", "1")
    monkeypatch.setattr(rs, "_leave_unsafe", lambda sched: "")        # (it reads the process's server arguments: another file's, when they run in one process)
    w = World(L, max_tokens=max_tokens, track=True, interval=interval, starts=starts)
    w.reqs[0].max_tokens = first or max_tokens
    w.hold_ahead = 3        # the consumer is two rounds behind a real card (DfRun.lag), not the six of the switch tests: with those a loaded machine asked too late at 119 + 300 tokens, and the RUN ended as it did
    c = W.Req(2, 7, 150, max_tokens)
    c.first_bonus, c.track_slots, c.next_track = 13, [20, 21], 0
    w.fm.new_seq_lens_buf[7], w.fm.output_tokens_buf[7] = 150, 13
    s = S2.SwitchStub(w, S2.SBatch([c]), join_at)
    w.consumed_fn = lambda: len(s.log)
    s.batch = w.batch = S2.SBatch(w.reqs)
    s.reqs, w.joins = w.reqs, c
    if before is not None:
        before(w, s)
    died = []

    def loop():
        try:
            Scheduler.event_loop_overlap(s)
        except BaseException:  # noqa: BLE001 -- a loop that dies in its thread looks like one that is through
            died.append(traceback.format_exc())

    th = threading.Thread(target=loop, daemon=True)
    th.start()
    th.join(120.0)
    assert not th.is_alive(), "event_loop_overlap did not finish"
    assert not died, died[0]
    w.close()
    os.close(w.pipe_r)
    w.pipe_w.close()
    return s, w


def _right(s, w, least=3):
    """Every token the reference's; every checkpoint the host saw lies in the row it names, and nothing the card wrote later lies in the row a finished request hands on."""
    S2._replay(s.log, {0: (5, w.starts[0]), 1: (9, w.starts[1]), 2: (13, 150)}, pre_rounds=len(w.py_rounds))
    assert not w.mismatch, w.mismatch[:3]
    seen = {r for rids, _t, _c in s.log for r in rids}
    for r in [*w.reqs_all[:2], w.joins]:
        if r.rid not in seen:
            continue
        card, host = ([x[1:] for x in xs if x[1] in r.track_slots] for xs in (w.track_writes, w.host_crossings))      # (a slot is one request's, a row of the batch is not)
        assert len(host) >= least and card[: len(host)] == host, (r.rid, card, host)
        handed = r.track_slots[1 - r.next_track]
        assert host[-1][0] == handed and all(slot != handed for slot, _at in card[len(host):]), (r.rid, card, host)


STARTS = [(100, 200), (128 * 2 - 1, 128 * 3 + 1), (127 - BLOCK, 300), (129, 130)]
ONE_ROW = {"switch_keys"}        # the finished row at the very end: the simulated card has recordings for two rows only


def _names(s):
    return set(k.split(":")[0] for k in s.__dict__["_cxxrun"].leave_refused)


@pytest.mark.parametrize("starts", STARTS)
@pytest.mark.parametrize("interval", [128, 256])
def test_one_run_over_every_checkpoint(L, monkeypatch, caplog, interval, starts):
    caplog.set_level(logging.INFO)
    s, w = _go(L, monkeypatch, starts=starts, interval=interval, max_tokens=500 if interval == 128 else 900)
    st, n = s.__dict__["_cxxrun"], w.run.counts
    print(f"interval {interval} starts {starts}: {len(w.runs)} run(s), {len(s.log)} rounds, {n.get('switch_activated', 0)} switches to the same rows, crossings {len(w.host_crossings)}, refused {st.leave_refused}")
    _right(s, w)
    assert len(w.runs) == 1 and "length" not in str(w.runs[0].why), [(r.status, r.why) for r in w.runs]
    assert n.get("switch_activated", 0) >= 2 and _names(s) <= ONE_ROW and st.leaves == st.joins == 0
    assert "leave" not in st.seat_events and len(set(w.rows_seen)) == 1


@pytest.mark.parametrize("starts", STARTS)
@pytest.mark.parametrize("interval", [32, 64])
def test_checkpoints_that_come_faster_than_a_switch_still_lie_right(L, monkeypatch, interval, starts):
    """Four to eight rounds a checkpoint: a switch that comes too late does no harm, the RUN ends before the second checkpoint as it did."""
    s, w = _go(L, monkeypatch, starts=starts, interval=interval, max_tokens=300)
    print(f"interval {interval} starts {starts}: {len(w.runs)} run(s), {len(s.log)} rounds, {w.run.counts.get('switch_activated', 0)} switches, crossings {len(w.host_crossings)}")
    _right(s, w)


def test_switched_off_the_run_ends_before_the_second_checkpoint(L, monkeypatch, caplog):
    caplog.set_level(logging.INFO)
    s, w = _go(L, monkeypatch, on="0")
    _right(s, w)
    assert len(w.runs) >= 3 and not w.run.counts.get("switch_composed"), [(r.status, r.why) for r in w.runs]


def test_a_row_that_may_go_no_further_ends_the_run_as_before_and_is_asked_once(L, monkeypatch, caplog):
    """No K/V beyond the old bound: the refusal has a name, nobody ends the RUN for it, the RUN ends where it would have."""
    caplog.set_level(logging.INFO)
    asked = []

    def before(w, s):
        w.run.fresh_limits = lambda *a, **k: None
        real = w.run.switch
        w.w.cxxrun_switch = lambda *a, **k: (asked.append(1), real(*a, **k))[1]

    s, w = _go(L, monkeypatch, before=before)
    _right(s, w)
    st = s.__dict__["_cxxrun"]
    assert len(w.runs) >= 3 and _names(s) - ONE_ROW == {"switch_length"}, (st.leave_refused, len(w.runs))
    assert len(asked) <= len(w.runs) and all(r.why != "finish" for r in w.runs[:-1]), (len(asked), [(r.status, r.why) for r in w.runs])


def test_the_rope_rows_of_the_longer_reach_are_there_first(L, monkeypatch):
    """The offer filled the cos/sin rows up to the old bound; what the switch adds is filled before the engine waits for this stream. A reach that cannot be filled is the refusal, the old bound stays."""
    seen = []
    real = rope.fill_for_run

    def fill(w, batch, reqs=None, where="offer", row_ends=None):
        if where == "bounds":
            seen.append([(r.rid, e) for r, e in zip(reqs, row_ends)])
        return real(w, batch, reqs=reqs, where=where, row_ends=row_ends)

    monkeypatch.setattr(rope, "fill_for_run", fill)
    s, w = _go(L, monkeypatch)
    _right(s, w)
    assert seen and all(e % 128 == 127 or e > 0 for xs in seen for _r, e in xs)
    ends = {}
    for xs in seen:
        for r, e in xs:
            assert e > ends.get(r, 0)
            ends[r] = e
    monkeypatch.setattr(rope, "fill_for_run", lambda w, batch, reqs=None, where="offer", row_ends=None: "no room" if where == "bounds" else None)
    s, w = _go(L, monkeypatch)
    _right(s, w)
    assert len(w.runs) >= 3 and _names(s) - ONE_ROW == {"switch_rope_fill"}


def _run_at(c, end, interval=256, block=8, lag=2, dead=(), key=None):
    r = types.SimpleNamespace(kv_committed_len=c)
    b = types.SimpleNamespace(reqs=[r])
    gate = types.SimpleNamespace(max_phys=[end], max_len=[end])
    d = types.SimpleNamespace(cur=types.SimpleNamespace(batch=b, block=block, tkey=(1, True, interval) if key is None else key, ent=types.SimpleNamespace(driver=types.SimpleNamespace(gate=gate))), lag=lag)
    return dfr.DfRun.bounds_due(d, b, dead)


def test_when_a_fresh_bound_is_due(monkeypatch):
    monkeypatch.setenv(ENV, "1")
    near = 8 * (2 + dfr.BOUNDS_NEAR_ROUNDS)
    assert not _run_at(250, 511)                                 # the first checkpoint is not behind the host yet: a switch would name the same row and the same bound
    assert not _run_at(511 - near - 1, 511) and _run_at(511 - near, 511) and _run_at(500, 511)
    assert not _run_at(500, 511, dead={0}) and not _run_at(500, 510)      # a row that has finished; a bound that is no checkpoint (K/V, the answer's end)
    assert not _run_at(500, 511, key=(1, False, 256)) and not _run_at(500, 511, key=(1,)) and not _run_at(500, 511, key=(1, True, 0))
    assert not _run_at(60, 127, interval=64) and _run_at(64, 127, interval=64)      # near its bound, and the host has not turned to the other row yet
    monkeypatch.setenv(ENV, "0")
    assert not _run_at(500, 511)


def test_a_fresh_bound_stays_inside_the_kv_the_row_holds():
    class Lens(list):
        phys = None

    def limits(have, end, phys):
        lens = Lens([None, None, [end]])
        lens.phys = None if phys is None else [phys]
        d = types.SimpleNamespace(lag=2, _lengths=lambda one, bs, block, lag, tkey, off_static: lens)
        return dfr.DfRun.fresh_limits(d, types.SimpleNamespace(kv_allocated_len=have), types.SimpleNamespace(), 8, (1, True, 256), False)

    assert limits(2000, 1023, 1100) == (1023, 1100) and limits(2000, 1023, None) == (1023, 1023)
    assert limits(1050, 1023, 1100) == (1023, 1050) and limits(900, 1023, 1100) == (900, 900)
    d = types.SimpleNamespace(lag=2, _lengths=lambda *a, **k: "yarn_stage")
    assert dfr.DfRun.fresh_limits(d, types.SimpleNamespace(kv_allocated_len=900), types.SimpleNamespace(), 8, (1, True, 256), False) is None


def test_another_batch_or_no_run_is_never_due(monkeypatch):
    monkeypatch.setenv(ENV, "1")
    assert not dfr.DfRun.bounds_due(types.SimpleNamespace(cur=None), object())
    assert not dfr.DfRun.bounds_due(types.SimpleNamespace(cur=types.SimpleNamespace(batch=object())), object())
    assert dfr.bounds_due(types.SimpleNamespace(), object()) is False


def test_a_session_leaves_another_joins_and_nobody_ends_the_run(L, monkeypatch, caplog):
    """Every switch names the checkpoint rows of now, so every switch brings the bounds of now: who stays is carried over its next checkpoint by the others' coming and going, too."""
    caplog.set_level(logging.INFO)
    got, real = [], sw._fresh_bounds

    def spy(d, new, block, tkey, off, len_s, phys_s, needed):
        was = list(phys_s)
        real(d, new, block, tkey, off, len_s, phys_s, needed)
        got.append((needed, was, list(phys_s), [int(r.rid) for r in new.reqs]))

    monkeypatch.setattr(sw, "_fresh_bounds", spy)
    s, w = _go(L, monkeypatch, first=300, join_at=280, max_tokens=700)
    st = s.__dict__["_cxxrun"]
    print(f"{len(w.runs)} run(s), {len(s.log)} rounds, joins {st.joins} leaves {st.leaves}, bounds {got}")
    _right(s, w, least=2)
    assert len(w.runs) == 1 and st.joins == 1 and st.leaves >= 1, ([(r.status, r.why) for r in w.runs], st.leave_refused)
    # the RoPE rows of a longer reach cannot be filled: who stays keeps the bound he had, the coming and going goes on
    seen, got[:] = list(got), []
    monkeypatch.setattr(rope, "fill_for_run", lambda w, batch, reqs=None, where="offer", row_ends=None: "no room" if where == "bounds" else None)
    s, w = _go(L, monkeypatch, first=300, join_at=280, max_tokens=700)
    _right(s, w, least=2)
    assert any(n == "" for n, *_x in got) and all(was == now for n, was, now, _r in got if n == "")
    got[:] = seen
    came = [g for g in got if g[0] == ""]
    assert came and came[0][3][0] == 1 and all(b >= a for _n, was, now, _r in got for a, b in zip(was, now))
    assert any(b > a for _n, was, now, _r in got for a, b in zip(was, now))
