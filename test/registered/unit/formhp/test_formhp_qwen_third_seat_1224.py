# SPDX-License-Identifier: Apache-2.0
"""qwen-1224: two sessions write, the warm-up's hold is over, a third one comes -- it gets its seat, and no expert answers from the CPU for it.

Start 16f (fa662c7c2a), 24.12.2026: 66 new tokens, the first one after 52.7 s. Four things stood one behind the other:
  * the last of the warm phases' seats went: ALL of their 1 837 MiB went to the experts (125 to 139 levels), 516 MiB were left on the card;
  * the third asked for 702 MiB although 249 were missing (its pages and the smallest pass behind them, over the hard line): 288 experts were to move where 96 do;
  * not one of them moved: whoever had no record in the V100's ring (387 records) lost his turn to the next expert for every free row, 45 617 records were read in a minute and 697 used; the order died after
    2.5 s without a question, the seat asked after 3;
  * then the room: 249 MiB asked of the arena, one level went, 148 came -- the rest of the hold was paid out of what the level before had given too much --, "249 MiB made free", refused, given back; and so on.

The real seat runtime, Hauptverteiler, arena and tables (test_formhp_qwen_seat_room_1223's world), the real exchange of five cards that moves the experts (test_formhp_move_first_1223's rig), the form store's rules
for the V100's ring: a read takes its slot when it is asked for, the oldest landed record goes, the disk reads so many a round."""
from __future__ import annotations

import collections
import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

import test_formhp_move_first_1223 as MV  # noqa: E402
import test_formhp_qwen_seat_room_1223 as SR  # noqa: E402
from flliper.srt import formhp_chunk_fit as CF  # noqa: E402
from flliper.srt import formhp_kv_elastic as KE  # noqa: E402
from flliper.srt import formhp_pfpool as PP  # noqa: E402
from flliper.srt import formhp_scheduler_hooks as HK  # noqa: E402
from flliper.srt import formhp_seats as FS  # noqa: E402
from flliper.srt.layers.moe import formhp_bufswap_lanes as LN  # noqa: E402
from flliper.srt.layers.moe import formhp_move_first as MF  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=90, suite="base-a-test-cpu")
_rig, _clean = MV._world, SR._clean
F5, H, CPU, VB, L = MV.F5, MV.H, MV.CPU, MV.VB, MV.L
MIB, FLOOR, PAIR = SR.MIB, SR.FLOOR, SR.PAIR
LEVEL, PAGE, SMALL = 148.0, 466.0, 1200.0                                       # MiB: what one level gave, the smallest pass's price, the item for the next small pass
BOOKS = 449.0                                                                   # what the measurement takes off the card's free bytes (fill, copies ahead, state check, swap staging)


class SlowRing(F5.Ring):
    """The V100's ring under the form store's rules."""

    def __init__(self, w, slots, rate):
        super().__init__(w, slots)
        self.n_slots, self.rate, self.queue, self.read, self.lost = slots, rate, collections.deque(), 0, 0

    def ready_or_prefetch(self, keys):
        miss = [k for k in keys if k not in self.here]
        for k in miss:
            if k in self.reading:
                continue
            if len(self.here) + len(self.reading) >= self.n_slots:
                if not self.here:
                    continue                                                    # every slot is being read
                self.here.popitem(last=False)
                self.lost += 1
            self.reading[k] = None
            self.queue.append(k)
        return not miss

    def pump(self):
        for _ in range(min(self.rate, len(self.queue))):
            k = self.queue.popleft()
            del self.reading[k]
            self.here[k] = 1
            self.read += 1
            for f in self.cb.pop(k, ()):
                f(k)

    def lease(self, keys):
        out = super().lease(keys)
        for k in keys:
            self.here.pop(k, None)                                              # its slot is the next read's as soon as the copy has it
        return out


#: the device by six, but for its layers' rows: 8 layers for 48; a layer has 160 experts for 512, 100 of them on the 5090 for 130, 60 free rows on the x2 V100; that card's ring 65 records for 387; the disk reads one
#: a round for 4.6 (0.86 GB/s). A record for every free row = 480 at a boundary, 7.4 rings
HELD = {F5.H: 100, F5.P1: 20, F5.P2: 20, F5.VA: 12, F5.VB: 8}
FREE_VB, SLOTS, RATE = 60, 65, 1


def _slow_rig(monkeypatch, free=FREE_VB, slots=SLOTS, rate=RATE):
    monkeypatch.setattr(F5, "E", sum(HELD.values()))
    for t, n in HELD.items():
        monkeypatch.setitem(F5.HELD, t, n)
        monkeypatch.setitem(F5.CAP, t, n + (1 + free if t == VB else 1))
    rig = MV.Rig(monkeypatch, seed=3, places=10 ** 6)
    ring = SlowRing(rig, slots, rate)
    rig.rings[LN.RING_ONECAT] = rig.bx.rings[LN.RING_ONECAT] = ring
    return rig, ring


# ---------------------------------------------------------------------------------------------------------------------
# the whole way
# ---------------------------------------------------------------------------------------------------------------------
class Both:
    """Two sessions write on the 5090 (``rig``: the rounds and the exchange); ``w``: its seats, its arena, its card."""

    def __init__(self, monkeypatch, over, held=0.0, small=SMALL, level=LEVEL, grown=0):
        w = self.w = SR._World(monkeypatch, over=over, grown=grown, level=level)
        rt = w.rt
        rt.mapped_pairs = rt._cap_pairs = 0
        w.rest -= 2 * PAIR                                                      # (the world began with two pairs on the card)
        assert rt.granted == 2 and abs(w.free() - FLOOR - over) < 1e-6
        monkeypatch.setattr(FS.SeatRuntime, "_next_page_mib", staticmethod(lambda: PAGE))
        monkeypatch.setattr(CF, "small_pass_room_mib", lambda: small)
        monkeypatch.setattr(w.boss, "surplus_probe", lambda: {"avail_mib": w.free() - BOOKS, "line_mib": FLOOR, "prefill_waits": False, "note": "test"})
        monkeypatch.setattr(FS, "warm_pending", lambda: False)
        monkeypatch.setattr(MF.time, "monotonic", lambda: w.t)                  # one clock for the seat, the order and the rounds
        rig, self.ring = _slow_rig(monkeypatch)
        self.rig = rig
        for _ in range(30):
            w.t += 0.0143
            rig.round(rig.counts(0))
        if held:
            w.ex.set_seat_hold(int(held * MIB))
            rt._hold_mib, rt._hold_pair_mib = held, PAIR
        self.said, self.cpu, self.asks, self.demoted = [], 0, [], 0
        self.top = [int(w.ex.arena.rows_of(l, int(w.ex.k))) for l in range(w.w.L)]
        real = MF.ask

        def ask(bx, rows, key):
            assert bx is rig.bx
            self.asks.append(self.gone(rows) - self.gone())
            self.said.append(real(bx, np.full(L, F5.CAP[H] - self.gone(rows)), key))
            return self.said[-1]

        monkeypatch.setattr(MF, "ask", ask)
        w.ex.v100_room = MV.NS(_bufswap=rig.bx, room_places_by_layer=lambda lend: {})

    def gone(self, rows=None):
        """Levels the arena has given since the beginning (or: will have, with ``rows`` a layer) -> as many rows of every layer of the rig's 5090."""
        ar, k = self.w.ex.arena, int(self.w.ex.k)
        return max(t - int(r) for t, r in zip(self.top, [ar.rows_of(l, k) for l in range(self.w.w.L)] if rows is None else rows))

    def third(self, n=3):
        rt, was = self.w.rt, self.gone()
        rt.live = int(rt.granted)
        rt.want(n)
        rt.tick(rt.live, need=n)
        if self.gone() > was and (not self.said or self.said[-1][0] == "moving"):
            self.demoted += self.gone() - was                                   # rows went although somebody stood in them, or nobody asked who does: their experts answer from the CPU
        self.rig.bound[:] = [F5.CAP[H] - self.gone()] * L                       # the rig's 5090 has these rows no more
        return rt.granted

    def rounds(self, n=1):
        for _ in range(n):
            self.w.t += 0.0143
            self.rig.round(self.rig.counts(0))
            self.rig.check()
            self.cpu += int(MV.on(self.rig, CPU).sum())

    def until_seated(self, seconds, n=3):
        t0 = self.w.t
        if self.third(n) >= n:
            return 0.0
        while self.w.t - t0 < seconds:
            self.rounds()
            if FS.waiter_due() and self.third(n) >= n:
                return self.w.t - t0
        raise AssertionError(f"no seat after {seconds} s: {self.said[-1:]}, free {self.w.free():.0f}, {len(self.said)} questions, {self.ring.read} records read")


def test_two_write_the_hold_is_over_and_the_third_comes(monkeypatch, caplog):
    """The device's minute."""
    monkeypatch.setattr(SR.vh._LOG, "keep_lines", 500)                          # (the Hauptverteiler's lines go out on a thread of their own)
    b = Both(monkeypatch, over=0.0, held=1200.0, level=300.0)                   # without the hold the card stands at its hard line
    w = b.w
    assert w.free() == pytest.approx(FLOOR + 1200.0)
    w.rt._hold_release_step("warm_end")                                         # the last of the warm phases' seats is gone
    s = b.until_seated(2.0)
    assert b.cpu == b.demoted == 0, f"{b.demoted} level(s) went with their experts in them"
    assert s == 0.0 and w.rt.mapped_pairs == 1 and w.free() == pytest.approx(FLOOR + 1200.0 - PAIR) and not b.asks
    assert w.rt._hold_mib == pytest.approx(1200.0) and any("entscheidung=bleibt" in ln for ln in SR.vh._LOG.lines)


def test_the_place_is_a_post_with_a_name(monkeypatch, caplog):
    """The place is a post with a name."""
    monkeypatch.setenv("FLLIPER_FORMHP_SEAT_AHEAD", "1")
    caplog.set_level("INFO")
    monkeypatch.setattr(SR.vh._LOG, "keep_lines", 500)
    b = Both(monkeypatch, over=1200.0, held=600.0, level=300.0)
    b.w.rt._hold_release_step("warm_end")
    post = b.w.boss.konten()[0]["posten"]
    assert post["naechstes_sitzpaar"] == pytest.approx(PAIR) and post["kleiner_durchgang"] == pytest.approx(SMALL - PAIR)
    said = SR.vh._LOG.lines
    line = [ln for ln in said if "KONTO card=0 Platz des" in ln][-1]
    assert "naechstes_sitzpaar:702" in line and "kleiner_durchgang:498" in line and any("davon_naechstes_sitzpaar=702" in ln for ln in said)
    b.w.rt._cap_pairs = b.w.rt.zp.pairs                                         # every pair is on the card: nothing is kept for a next one
    b.w.boss.seat_hold_stays(600.0)
    post = b.w.boss.konten()[0]["posten"]
    assert "naechstes_sitzpaar" not in post and post["kleiner_durchgang"] == pytest.approx(SMALL)


@pytest.mark.parametrize("hold, levels", [(47.0, 2), (0.0, 2), (147.0, 2)])
def test_and_without_a_place_kept_for_him_he_waits_a_moment(monkeypatch, hold, levels):
    """The experts stand everywhere: they move, the rows go, the seat opens. 919 MiB over the line, 1 168 wanted -- and (47) the level before had given 101 MiB too much, which are among the 919."""
    b = Both(monkeypatch, over=0.0, held=hold)
    b.w.rest += FLOOR + 919.0 - b.w.free()
    s = b.until_seated(2.0)
    assert b.cpu == b.demoted == 0 and b.w.free() >= FLOOR + PAGE - 1e-6, f"{b.demoted} level(s) went with their experts in them after {s:.1f} s"
    assert s > 0.0 and set(b.asks) <= {levels, 0} and b.gone() == levels, (s, b.asks)      # 249 MiB: two levels, not the five of 702


@pytest.mark.parametrize("n", [5, 7])
def test_and_the_sessions_after_him(monkeypatch, n):
    b = Both(monkeypatch, over=600.0, held=1200.0, level=300.0, grown=3)
    b.w.rt._hold_release_step("warm_end")
    b.top = [int(b.w.ex.arena.rows_of(l, int(b.w.ex.k))) for l in range(b.w.w.L)]
    for k in range(3, n + 1, 2):
        s = b.until_seated(3.0, k)
        assert b.cpu == b.demoted == 0 and b.w.free() >= FLOOR + PAGE - 1e-6, f"session {k}: {b.demoted} level(s) went with their experts in them after {s:.1f} s"
    assert b.w.rt.granted == n + 1


# ---------------------------------------------------------------------------------------------------------------------
# behind a wide prompt
# ---------------------------------------------------------------------------------------------------------------------
class PassPool:
    """torch.cuda.MemPool of a prompt's passes as formhp_pfpool keeps it: ``mib`` reserved, all of it free between two passes."""

    def __init__(self, mib):
        self.id, self.mib = (0, 9300), mib

    def snapshot(self, include_traces=False):
        return [{"total_size": int(self.mib * MIB), "is_expandable": True, "blocks": [{"state": "inactive", "size": int(self.mib * MIB)}]}]


def _prompt(monkeypatch, b, pool, passes=3, company=True):
    """A long prompt is read in ``passes`` passes beside the two who write (``company``: the third is there from the last one on). No room is lent to it: its pool takes ``pool`` MiB of the place kept for the next
    pair. Its last pass still runs. -> the scheduler the seats see"""
    w, sched = b.w, MV.NS(chunked_req="long", waiting_queue=["third"], running_batch=None)
    w.rt._warm_sched = sched
    dropped = []
    real = PP.release

    def release(why="give-back"):
        n = real(why)
        dropped.append(n / MIB)
        return n

    def empty_cache():
        w.rest += sum(dropped)                                                  # the dropped pool's segments go to the driver, not before
        dropped.clear()

    monkeypatch.setattr(PP, "release", release)
    monkeypatch.setattr(torch.cuda, "empty_cache", empty_cache)
    monkeypatch.setitem(PP._KEPT, "pass", PassPool(pool))
    monkeypatch.setitem(PP._PASS, "active", True)
    w.rest -= pool
    for i in range(passes):
        PP._PASS["active"] = True
        b.rounds(3)
        if i < passes - 1:
            PP._PASS["active"] = False
            FS.pass_ended()
            assert "pass" in PP._KEPT, "nobody waits: the pool is the next pass's"
    if company:
        assert b.third() == 2                                                   # the last pass runs, its pool is its own
    return sched


def test_the_third_comes_right_behind_the_last_wide_pass(monkeypatch, caplog):
    """His place lies in the prompt's pool: it goes to the driver, no expert is
    asked to move, and the pass's end opens the seat, not the next second."""
    caplog.set_level("INFO")
    b = Both(monkeypatch, over=1200.0)
    sched = _prompt(monkeypatch, b, 900.0)
    sched.chunked_req = None
    assert b.w.free() == pytest.approx(FLOOR + 300.0) and b.third() == 2 and "pass" in PP._KEPT      # the last pass runs
    assert caplog.text.count("the place lies in the pool of the prompt pass that runs") == 1
    PP._PASS["active"] = False
    t = b.w.t
    FS.pass_ended()
    assert "is over: rung" in caplog.text and b.third() == 4 and b.w.t == t and "pass" not in PP._KEPT
    assert b.w.free() == pytest.approx(FLOOR + 1200.0 - PAIR) and b.gone() == b.cpu == b.demoted == 0
    assert b.asks == [], "experts were asked to move for bytes the prompt's pool holds"
    assert "SEAT-POOL the last prompt's pass pool went to the driver for a waiting seat: 900 MiB" in caplog.text
    b.rounds(20)


def test_and_when_he_comes_behind_it_he_is_seated_at_once(monkeypatch):
    b = Both(monkeypatch, over=1200.0)
    sched = _prompt(monkeypatch, b, 900.0, company=False)
    sched.chunked_req, PP._PASS["active"] = None, False
    FS.pass_ended()
    b.rounds(100)                                                               # the two write on, the pool stands: nobody needs it
    assert "pass" in PP._KEPT and b.third() == 4 and "pass" not in PP._KEPT and b.asks == []


def test_a_short_question_in_the_middle_of_a_long_prompt_does_not_wait_for_its_end(monkeypatch):
    """SCHEDULER_RULES R2: it is read between two passes of the prompt (formhp_short_first), so its seat opens there; the prompt's next pass cuts its pool anew."""
    b = Both(monkeypatch, over=1200.0)
    sched = _prompt(monkeypatch, b, 900.0)
    PP._PASS["active"] = False
    FS.pass_ended()
    assert sched.chunked_req == "long" and b.third() == 4 and "pass" not in PP._KEPT and b.asks == []


@pytest.mark.parametrize("who, waits", [("half read", True), ("somebody with a seat", True), ("nobody but him", False)])
def test_no_pool_goes_home_under_a_pass_that_was_decided_with_it(monkeypatch, who, waits):
    """The admission asks for the seat BEHIND the width decision: the pass's price counted on the kept pool, and it runs in this iteration -- 700 MiB would be missing under it. Where nobody but him waits, the
    decided pass is his own and does not run without the seat."""
    b = Both(monkeypatch, over=1200.0)
    sched = _prompt(monkeypatch, b, 900.0, company=False)
    sched.chunked_req, PP._PASS["active"] = "long" if who == "half read" else None, False
    sched.running_batch = MV.NS(reqs=["one"] if who == "somebody with a seat" else ["one", "two"])   # two seats are open, only one of them writes: the other one's pass was decided
    FS.pass_ended()
    decided = [True]
    monkeypatch.setattr(CF, "_ACTIVE_FIT", [MV.NS(_pend_price_floor=lambda *a, **k: 0, pend_live=lambda: decided[0])])
    if waits:
        assert b.third() == 2 and "pass" in PP._KEPT
        decided[0] = False                                                      # it ran
        FS.pass_ended()
    assert b.third() == 4 and "pass" not in PP._KEPT and b.asks == []


def test_and_when_the_pool_is_not_enough_the_experts_pay_the_rest_only(monkeypatch):
    b = Both(monkeypatch, over=919.0)
    sched = _prompt(monkeypatch, b, 700.0)
    sched.chunked_req, PP._PASS["active"] = None, False
    FS.pass_ended()
    s = b.until_seated(2.0)
    assert "pass" not in PP._KEPT and set(b.asks) <= {2, 0} and b.gone() == 2 and b.cpu == b.demoted == 0, (s, b.asks)      # 249 MiB, two levels; without the pool's it would have been seven


def test_the_pass_that_runs_is_no_wait_for_a_seat(monkeypatch, caplog):
    b = Both(monkeypatch, over=1200.0)
    _prompt(monkeypatch, b, 900.0)
    with caplog.at_level("WARNING"):
        for _ in range(8):
            b.w.t += 1.0
            assert b.third() == 2
        assert "SEAT-WAIT" not in caplog.text
    assert b.asks == []


def _looked(monkeypatch, caplog, b, late=0.0, **ex):
    caplog.clear()
    FS.pass_ended()
    assert FS.place_due()
    b.w.t += late
    FS.place_look(MV.NS(chunked_req=None), MV.NS(**{"transient": 0, "_handback": None, **ex}))
    return [r.getMessage() for r in caplog.records if "SEAT-PLACE" in r.getMessage()]


def test_a_place_that_is_missing_behind_a_prompt_is_said(monkeypatch, caplog):
    monkeypatch.setenv("FLLIPER_FORMHP_SEAT_AHEAD", "1")
    caplog.set_level("INFO")
    monkeypatch.setattr(SR.vh._LOG, "keep_lines", 500)
    b = Both(monkeypatch, over=1200.0)
    there = _looked(monkeypatch, caplog, b)
    assert len(there) == 1 and "there after the first prompt: 32 MiB more" in there[0] and not FS.place_due()
    monkeypatch.setitem(PP._KEPT, "pass", PassPool(900.0))
    b.w.rest -= 900.0
    assert _looked(monkeypatch, caplog, b) == []                                # a waiting seat takes the pool's by itself
    b.w.rest -= 200.0                                                           # .. and 200 MiB nobody gives back
    (line,) = _looked(monkeypatch, caplog, b)
    assert "SEAT-PLACE 168 MiB short 0.0 s after a prompt" in line and "free 500 + the prompt's pool 900" in line and "(1 of 3 prompts)" in line
    assert [r.levelname for r in caplog.records if "short" in r.getMessage()] == ["WARNING"]
    assert any("KONTO card=0 Platz des nächsten Sitzpaars fehlt nach einem Prompt" in ln for ln in SR.vh._LOG.lines)
    assert _looked(monkeypatch, caplog, b, transient=300 * MIB) == [] and FS.place_due()      # the room is on its way back: looked at when it is there ..
    b.w.t += FS.WAIT_NAMED_S
    caplog.clear()
    FS.place_look(MV.NS(chunked_req="next chunk"), MV.NS(transient=0, _handback=None))
    assert FS.place_due() and "SEAT-PLACE" not in caplog.text                   # (a prompt goes on: nothing yet)
    FS.place_look(MV.NS(chunked_req=None), MV.NS(transient=300 * MIB, _handback=object()))
    assert not FS.place_due() and "168 MiB short 3.0 s after a prompt" in caplog.text and "room still lent 300" in caplog.text      # .. or three seconds later
    b.w.rt._cap_pairs = b.w.rt.zp.pairs                                         # every pair is mapped: there is no next one
    assert _looked(monkeypatch, caplog, b) == []


def test_the_round_tick_looks_once_behind_a_prompt(monkeypatch):
    b = Both(monkeypatch, over=1200.0)
    seen = []
    monkeypatch.setattr(FS, "place_look", lambda sched, ex: (seen.append(sched), FS._PLACE_DUE.__setitem__(0, 0.0)))
    sched = MV.NS(chunked_req=None, waiting_queue=[], last_batch=None, running_batch=None, _formhp_chunk_fit=MV.NS(cap=1, room=lambda *a, **k: None))
    HK.handback_tick(sched, b.w.ex)
    assert seen == []
    FS.pass_ended()
    HK.handback_tick(sched, b.w.ex)
    HK.handback_tick(sched, b.w.ex)
    assert seen == [sched]


# ---------------------------------------------------------------------------------------------------------------------
# what of the hold stays
# ---------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("over, held, small, stays", [(1171.0, 1837.0, 1200.0, 1837.0), (3000.0, 1837.0, 1200.0, 37.0), (4000.0, 1837.0, 1200.0, 0.0), (1171.0, 1837.0, 0.0, 0.0), (1100.0, 500.0, 300.0, 500.0),
                                                      (1300.0, 500.0, 300.0, 368.0)])
def test_the_place_of_the_next_pair_and_the_next_small_pass_stays(monkeypatch, over, held, small, stays):
    """(over the hard line with the hold standing, the hold, the small pass's price) -> 1 168 = a pair and the smallest pass behind it is the least; a switched off item gives everything back, as before."""
    monkeypatch.setenv("FLLIPER_FORMHP_SEAT_AHEAD", "1")
    b = Both(monkeypatch, over=over + BOOKS, small=small)
    assert b.w.boss.seat_hold_stays(held) == pytest.approx(stays)
    b.w.rt._cap_pairs = b.w.rt.zp.pairs                                         # every pair is on the card: only the small pass counts
    assert b.w.boss.seat_hold_stays(held) == pytest.approx(min(held, max(0.0, held - max(0.0, over - min(over, small)))) if small else 0.0)


def test_nobody_waits_nothing_is_kept_for_him(monkeypatch):
    """qwen-1228: only the next small pass keeps its bytes, the next question of whoever writes needs them. From the moment a seat was refused on they are kept for the seat as well, until it is open."""
    monkeypatch.setattr(SR.vh._LOG, "keep_lines", 500)
    b = Both(monkeypatch, over=300.0 + BOOKS, held=600.0, small=300.0)
    boss, rt = b.w.boss, b.w.rt
    assert FS.next_pair_mib() == (0.0, 0.0) and boss.seat_hold_stays(600.0) == pytest.approx(600.0 - (900.0 - 300.0))
    assert "naechstes_sitzpaar" not in boss.konten()[0]["posten"] and boss.konten()[0]["posten"]["kleiner_durchgang"] == pytest.approx(300.0)
    rt._note_block(3, {0: PAIR})
    assert FS.next_pair_mib() == (PAIR, PAGE) and boss.seat_hold_stays(600.0) == pytest.approx(600.0), "900 over the line, the seat and the pass behind it take 1 168"
    rt.want(1)
    assert FS.next_pair_mib() == (0.0, 0.0) and boss.seat_hold_stays(600.0) == pytest.approx(0.0), "he went away"


# ---------------------------------------------------------------------------------------------------------------------
# the room is what was asked
# ---------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("hold", [0.0, 1.0, 47.0, 147.0, 148.0, 149.0, 300.0])
@pytest.mark.parametrize("lack", [1.0, 101.0, 148.0, 249.0, 296.0, 297.0])
def test_the_arena_gives_at_least_what_is_asked_and_says_what_it_gave(monkeypatch, hold, lack):
    if -(-hold // LEVEL) + -(-lack // LEVEL) > 4:
        pytest.skip("the small arena has five planned levels to give")
    w = SR._World(monkeypatch, over=0.0, grown=0, level=LEVEL)
    ex, rt = w.ex, w.rt
    if hold:
        ex.set_seat_hold(int(hold * MIB))
        rt._hold_mib = hold
    before, k = ex.arena.mapped(ex.k) / MIB, ex.k
    leaves = ex.level_that_frees(int(lack * MIB))
    got, note = rt.make_graph_room(lack)
    gone = before - ex.arena.mapped(ex.k) / MIB
    assert got == pytest.approx(gone) and lack <= gone < lack + LEVEL, note
    assert ex.k == leaves == k - round(gone / LEVEL) and rt._hold_mib * MIB == pytest.approx(ex.seat_hold, abs=1)
    more, _n = rt.make_graph_room(100.0)                                        # what came stays when the rest is asked for
    assert more >= 100.0 and before - ex.arena.mapped(ex.k) / MIB == pytest.approx(gone + more)


def test_the_experts_move_out_of_the_very_rows_that_go(monkeypatch):
    """clear_rows_for and the seats' hold speak of the same level, whatever the level before had given too much."""
    for hold in (0.0, 47.0, 147.0):
        w = SR._World(monkeypatch, over=0.0, grown=0, level=LEVEL)
        if hold:
            w.ex.set_seat_hold(int(hold * MIB))
        asked = []
        monkeypatch.setattr(MF, "ask", lambda bx, rows, key: asked.append(rows.tolist()) or ("moving", "x"))
        w.ex.v100_room = MV.NS(_bufswap="bx", room_places_by_layer=lambda lend: {})
        assert w.ex.clear_rows_for(249.0) == ("moving", "x")
        w.rt._hold_mib = hold
        w.rt.make_graph_room(249.0)
        assert asked[-1] == [w.ex.arena.rows_of(l, w.ex.k) for l in range(w.w.L)]


# ---------------------------------------------------------------------------------------------------------------------
# the moves
# ---------------------------------------------------------------------------------------------------------------------
def _order(monkeypatch, clock, slots, rate, rows=7, most=400, asks=True):
    w, ring = _slow_rig(monkeypatch, slots=slots, rate=rate)
    for _ in range(30):
        w.round(w.counts(0))
    want, had, read = np.full(L, F5.CAP[H] - rows), MV.on(w, H).copy(), ring.read
    st, _t = MF.ask(w.bx, want, "seat")
    for i in range(1, most):
        clock[0] += 0.0143
        w.round(w.counts(0))
        w.check()
        assert not MV.on(w, CPU).any()
        o = w.bx.__dict__.get("_move_first")
        if asks and i % 60 == 0 or o is None or o.told:                          # (beside a RUN the seat asks about every second)
            st, _t = MF.ask(w.bx, want, "seat")
        if st == "ready":
            return i, ring.read - read, int((had - MV.on(w, H)).sum()), ring
    raise AssertionError(f"after {most} rounds {MF.ask(w.bx, want, 'seat')}, {ring.read - read} records read, {ring.lost} lost before they were used")


clock, rung = MV.clock, MV.rung


@pytest.mark.parametrize("slots, rate", [(SLOTS, RATE), (24, 1), (SLOTS, 4), (300, 4)])
def test_an_order_reads_the_records_of_those_who_go(monkeypatch, clock, rung, slots, rate):
    """Six a layer have to go, 48 (the device's 288). For every free row of the V100 a record was asked for, at every boundary, whatever was on its way: nobody's was there when his turn came again. (The exchange
    reads its own through the same ring meanwhile.)"""
    n, read, moved, ring = _order(monkeypatch, clock, slots, rate)
    print(f"slots {slots} rate {rate}: {n} rounds, {read} records read, {moved} moved, {ring.lost} lost")
    assert moved >= 5 * L and n <= 200 / rate + 20 and read <= 6 * 48, (n, read, moved)       # (150 to 202 on a loaded machine: the rig's exchange has threads of its own; before, the order never ended)


def test_the_order_outlives_the_seats_second_and_dies_when_nobody_wants_it(monkeypatch, clock, rung):
    w, _ring = _slow_rig(monkeypatch)
    for _ in range(30):
        w.round(w.counts(0))
    assert MF.ask(w.bx, np.full(L, F5.CAP[H] - 3), "seat")[0] == "moving"
    monkeypatch.setattr(w.bx, "_launch", lambda *a, **k: setattr(w.bx, "_launch_miss", "ring"))       # the disk does not answer: reads are under way, nobody moves
    t0, seen = clock[0], []
    for _ in range(1200):
        clock[0] += 0.0143
        MF.step(w.bx)
        seen.append(MF.standing(w.bx) is not None)
    alive = sum(seen) * 0.0143
    assert MF.EXPIRE_S + 1.0 < alive <= MF.LIFE_S + 0.1 and not seen[-1]


# ---------------------------------------------------------------------------------------------------------------------
# the question and the line
# ---------------------------------------------------------------------------------------------------------------------
def test_beside_a_decode_the_card_s_lack_is_asked_for_and_without_one_the_plan_line_s(monkeypatch):
    b = Both(monkeypatch, over=919.0)
    said, given = [], []
    monkeypatch.setattr(b.w.boss, "_experts_move_first", lambda lack, ask: said.append(lack) or "x")
    ask = b.w.rt._ask(3, {0: PAIR}, "t", False)
    assert ask.short == pytest.approx(PAIR + PAGE - 919.0) and b.w.rt._ask(3, {0: PAIR}, "t", True).short == 0.0
    b.w.boss.seat_book(ask)
    assert said[-1] == pytest.approx(249.0 + 32.0)
    monkeypatch.setattr(b.w.boss, "_experts_move_first", lambda lack, ask: said.append(lack) or "")
    monkeypatch.setattr(b.w.boss, "_give_ceiling", lambda a, lack, free_over, who: given.append(lack) or free_over)
    b.w.t += MF.QUIET_S + 0.1                                                   # nothing decodes any more
    b.w.boss.seat_book(ask)
    assert said[-1] == given[-1] + 32.0 and given[-1] >= 249.0


def test_a_pair_that_fits_moves_nobody(monkeypatch):
    b = Both(monkeypatch, over=PAIR + PAGE)
    assert b.third() == 4 and not b.asks and b.w.free() == pytest.approx(FLOOR + PAGE)


def test_a_wait_that_does_not_end_is_said(monkeypatch, caplog):
    b = Both(monkeypatch, over=100.0)
    b.w.busy = "FORMHP-KVELASTIC: a map-up to 101 rows runs on the map thread"
    monkeypatch.setattr(b.w.boss, "_experts_move_first", lambda lack, ask: "x")
    with caplog.at_level("WARNING"):
        for i in range(9):
            assert b.third() == 2
            assert ("SEAT-WAIT" in caplog.text) == (i >= 3), i
            b.w.t += 1.01
    assert caplog.text.count("SEAT-WAIT") == 2 and "3 seats wanted, 2 granted" in caplog.text
