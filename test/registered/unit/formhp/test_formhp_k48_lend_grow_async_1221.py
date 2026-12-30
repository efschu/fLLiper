# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1221 (k48 (i) d, CPU only): the lend's GROW maps its rows beside the rounds -- the round tick never claims.

9f22f5027f "FORMHP-LEND-ROWS GROW 0 -> 12 lent levels ... in 1080.4 ms (decode, no prefill waiting)", a8a55e3a10 "GROW 0 -> 10 ... in 184.4 ms":
18-90 ms a level of cuMemCreate / Map / SetAccess / memset on the scheduler thread in a decode (DEC_GATE host_other_ms max
< 30 ms, the same class as the K/V index cap's 430 ms). formhp_hostkv's principle -- the
page thread (HostKvWorker) backs the levels, the tick switches on what is backed.
"""

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

import threading
import types

import pytest

from flliper.srt import formhp_lend_rows as LR
from flliper.srt import formhp_lend_vmm as LV

MIB = 1 << 20


class _VF:
    """A VmmFields stand-in that names the THREAD of every claim; refuses above ``cap_bytes`` backed."""

    def __init__(self, cap_bytes=None):
        self.claims, self.releases, self.cap, self.backed = [], [], cap_bytes, 0
        self.gate = None                                               # a test can hold the page thread inside a level

    def claim(self, f, lo, hi):
        if self.gate is not None:
            self.gate.wait(timeout=5.0)
        if self.cap is not None and self.backed + (hi - lo) > self.cap:
            raise RuntimeError("ArenaCommitRefused: CUDA_ERROR_OUT_OF_MEMORY")
        self.claims.append((threading.get_ident(), f, lo, hi))
        self.backed += hi - lo
        return hi - lo

    def release_many(self, spans, fence=None):
        self.releases.append(list(spans))
        self.backed -= sum(hi - lo for _f, lo, hi in spans)
        return 0

    def committed_bytes(self):
        return self.backed

    def experts_bytes(self):
        return self.backed


class _Queue:
    """A page thread the test drives: ``run`` queues, ``drain`` runs the queued jobs on a REAL other thread."""

    def __init__(self):
        self.jobs = []

    def run(self, job):
        self.jobs.append(job)

    def drain(self):
        jobs, self.jobs = self.jobs, []
        for j in jobs:
            th = threading.Thread(target=j)
            th.start()
            th.join(timeout=10.0)


def _lend(monkeypatch, cap=None, levels=8):
    monkeypatch.setattr(LR, "_kept_pool_mib", lambda: 0.0)
    monkeypatch.setattr(LR, "GROW_QUIET_S", 0.0)
    vf = _VF(cap)
    off = {"w13": {0: 0, 1: 64 * 4}, "s13": {0: 0, 1: 64 * 2}}
    a = LV.VmmLendArena(vf, [0, 1], {0: 10, 1: 8}, {0: 40, 1: 40}, {"w13": MIB // 2, "s13": MIB // 2}, off, ptrs={"w13": {0: 1000, 1: 2000}})
    a._worker = _Queue()
    z = LR.LendRows(a, pass_post_mib=2.0 * levels)                     # a level = 2 layers x (0.5 + 0.5) MiB = 2 MiB
    return vf, a, z


def test_a_grow_claims_nothing_on_the_round_tick_and_switches_on_what_the_page_thread_backed(monkeypatch):
    """MUTANT (FLLIPER_FORMHP_LEND_GROW_ASYNC=0, the GROW as booted in 9f22f5027f / a8a55e3a10): the tick itself claims every level."""
    vf, a, z = _lend(monkeypatch)
    me = threading.get_ident()
    assert z.levels_lendable() == 8
    assert z.grow(8, "test") == 0 and z.lent_levels() == 0             # the page thread was asked; nothing switched on yet
    assert vf.claims == [] and len(a._worker.jobs) == 1                # ... and the tick claimed nothing
    a._worker.drain()                                                  # the page thread backs the 8 levels
    assert a.backed_to == a.slots_boot + 8 and vf.claims and all(t != me for t, *_ in vf.claims)
    n = len(vf.claims)
    assert z.grow(8, "test") == 0 and z.lent_levels() == 8 and len(vf.claims) == n      # switched on: an assignment, no claim
    # the mutant: the same grow with the switch off claims on this thread
    monkeypatch.setenv(LR.GROW_ASYNC_ENV, "0")
    vf2, a2, z2 = _lend(monkeypatch)
    assert z2.grow(8, "test") == 0 and z2.lent_levels() == 8 and vf2.claims and all(t == me for t, *_ in vf2.claims)


def test_the_tick_switches_on_the_levels_backed_so_far(monkeypatch):
    vf, a, z = _lend(monkeypatch)
    z.grow(8, "test")
    job = a._worker.jobs[0]
    a._worker.jobs = []
    gate = threading.Event()
    vf.gate = gate
    th = threading.Thread(target=job)
    th.start()
    gate.set()
    th.join(timeout=10.0)
    vf.gate = None
    assert z.grow(8, "test") == 0 and z.lent_levels() == 8


def test_the_last_level_of_an_order_is_switched_on_as_well(monkeypatch):
    """The page thread backs level by level, the ticks switch on what is there. MUTANT (the bound GROW_MIN_LEVELS asked alone): seven of eight stand, the last one lies on the card and nobody uses it."""
    vf, a, z = _lend(monkeypatch)
    monkeypatch.setitem(LR._INSTALLED, "lend", z)
    for name, v in (("driver_free_mib", lambda: None), ("_running_pass_mib", lambda: 0.0), ("held", lambda now=None: False)):
        monkeypatch.setattr(LR, name, v)
    assert LR.GROW_MIN_LEVELS == 2 and LR.tick(object(), prefill_waits=False) == "grow" and z.lent_levels() == 0
    a._worker.jobs.clear()                                             # (played here: a level more at every look)
    for n in range(1, 9):
        for f, lo, hi in a._spans(a.backed_to, a.backed_to + 1):
            vf.claim(f, lo, hi)
        a.backed_to += 1
        if n == 8:
            a._job["done"].set()
        LR.tick(object(), prefill_waits=False)
        assert z.lent_levels() == n
    assert z.lent_levels() == a.backed_to - a.slots_boot == 8 and z.booked_levels == 8
    assert LR.tick(object(), prefill_waits=False) is None and not a._worker.jobs, "all there: nothing more to ask for"


def test_the_page_thread_is_not_sent_for_a_single_level(monkeypatch):
    vf, a, z = _lend(monkeypatch)
    monkeypatch.setitem(LR._INSTALLED, "lend", z)
    for name, v in (("driver_free_mib", lambda: None), ("_running_pass_mib", lambda: 0.0), ("held", lambda now=None: False)):
        monkeypatch.setattr(LR, name, v)
    z.grow(7, "test"), a._worker.drain(), z.grow(7, "test")
    assert z.lent_levels() == 7 and z.keep_levels(0.0) == 8
    assert LR.tick(object(), prefill_waits=False) is None and z.lent_levels() == 7 and not a._worker.jobs


def test_a_give_back_stops_the_page_thread_and_returns_the_prepared_levels_too(monkeypatch):
    """A shrink while levels are backed but not switched on: every level above the cut goes back (the prepared ones included)."""
    vf, a, z = _lend(monkeypatch)
    z.grow(8, "test")
    a._worker.drain()
    assert a.backed_to == a.slots_boot + 8 and a.rows_on == a.slots_boot       # backed, not switched on
    assert a.set_rows(a.slots_boot + 2) == 0 and a.rows_on == a.slots_boot + 2  # switch on 2 (an assignment)
    assert a.set_rows(a.slots_boot + 1) == 0                                    # a give-back to 1 level
    assert a.backed_to == a.slots_boot + 1 and a.rows_on == a.slots_boot + 1
    released = {(f, lo, hi) for spans in vf.releases for f, lo, hi in spans}
    claimed = {(f, lo, hi) for _t, f, lo, hi in vf.claims}
    kept = {sp for sp in claimed if sp not in released}
    assert len(released) == len(claimed) - len(kept) and len(kept) == 4         # level 1 stays: 2 layers x 2 fields
    assert vf.backed == sum(hi - lo for f, lo, hi in kept)


def test_a_level_the_card_cannot_back_ends_the_job_named_and_the_backed_ones_stand(monkeypatch):
    vf, a, z = _lend(monkeypatch, cap=3 * 2 * MIB)                    # room for 3 levels
    z.grow(8, "test")
    a._worker.drain()
    assert a.backed_to == a.slots_boot + 3 and a._job["error"] and "OUT_OF_MEMORY" in a._job["error"]
    assert vf.backed == 3 * 2 * MIB                                     # the refused level's claims went back
    assert z.grow(8, "test") == 0 and z.lent_levels() == 3 and z.stats["refused"] == 1


def test_a_pass_that_keeps_every_lent_level_still_stops_the_page_thread(monkeypatch):
    """nacht20 (23.12.): 2 of 15 levels switched on, the pass left room for 2: nothing to give back -- and the page thread filled the card beside it (OOM)."""
    vf, a, z = _lend(monkeypatch)
    z.grow(8, "test")
    a._worker.drain()                                                           # 8 levels backed ...
    assert a.set_rows(a.slots_boot + 2) == 0 and z.lent_levels() == 2             # ... 2 switched on
    assert LR._before_prefill(z, object(), 0.1, None, 12.0) is None               # post 16 - need 12 = room for 2 levels
    assert a.backed_to == a.rows_on == a.slots_boot + 2 and vf.backed == 2 * 2 * MIB and a.stats["trimmed"] == 6
    n = len(vf.releases)
    assert LR._before_prefill(z, object(), 0.1, None, 12.0) is None and len(vf.releases) == n     # nothing prepared: nothing done
    gate = vf.gate = threading.Event()                                           # the page thread INSIDE a level when the pass comes
    z.grow(8, "test")
    th = threading.Thread(target=a._worker.jobs.pop())
    th.start()
    threading.Timer(0.1, gate.set).start()
    assert LR._before_prefill(z, object(), 0.1, None, 12.0) is None
    th.join(timeout=5.0)
    assert not th.is_alive() and a.backed_to == a.slots_boot + 2 and vf.backed == 2 * 2 * MIB


def _extend_launches(monkeypatch, z, need):
    """What the scheduler does right before an extend batch: ``_lend_before_prefill`` with the decided need in the ledger."""
    from flliper.srt import formhp_chunk_fit as CF
    from flliper.srt import formhp_scheduler_hooks as SH
    from flliper.srt import formhp_vram_ledger as VL

    monkeypatch.setattr(VL, "held_mib", lambda name: need if name == CF.CHUNK_HOLD_NAME else None)
    monkeypatch.setattr(SH, "_armed_exchange_driver", lambda: None)
    monkeypatch.setitem(LR._INSTALLED, "lend", z)
    SH._lend_before_prefill()


def test_a_page_thread_under_way_is_stopped_although_no_level_is_switched_on(monkeypatch):
    """MUTANT (nacht42 24.12.): no level switched on, so nobody asked -- the page thread with an order for 17 levels backed 4 840 MiB beside a pass booked at 3 883 MiB: OOM."""
    import flliper.srt.formhp_scheduler_hooks  # noqa: F401  (loaded now: the first time takes longer than the gate stays shut)

    vf, a, z = _lend(monkeypatch)
    z.grow(8, "test")
    gate = vf.gate = threading.Event()                                            # the page thread INSIDE its first level when the pass comes
    th = threading.Thread(target=a._worker.jobs.pop())
    th.start()
    assert z.lent_levels() == 0 and z.claimed_levels() == 8
    threading.Timer(0.1, gate.set).start()
    _extend_launches(monkeypatch, z, 12.0)                                         # post 16 - need 12 = room for 2 levels
    th.join(timeout=5.0)
    assert not th.is_alive() and a._job["cancel"] and a.backed_to <= a.slots_boot + 2 and vf.backed <= 2 * 2 * MIB
    assert z.lent_levels() == 0 and z.booked_levels == z.claimed_levels() <= 2     # the book follows: no order of 8 levels in it any more
    assert LR._mono() - z.prefill_t < 5.0                                          # the regrow counts its decode from this pass on


def test_the_page_thread_stands_still_before_the_card_is_read(monkeypatch):
    """The free bytes are read first, then the levels backed. MUTANT (the thread runs on between the two): a level that ends there is in both, and one more stays beside the pass than it leaves."""
    vf, a, z = _lend(monkeypatch)
    monkeypatch.setenv(LR.REST_ENV, "0")
    monkeypatch.setattr(LR, "PLAN_LINE_MIB", 4.0)
    z.grow(8, "test")
    gate = vf.gate = threading.Event()
    th = threading.Thread(target=a._worker.jobs.pop())
    th.start()

    def free():                                                                    # 18 MiB; a thread still under way ends its level right behind the reading
        got = 18.0 - vf.backed / MIB
        if not a._job["cancel"]:
            gate.set()
            th.join(timeout=5.0)
        return got

    monkeypatch.setattr(LR, "driver_free_mib", free)
    threading.Timer(0.1, lambda: a._job["cancel"] and gate.set()).start()
    monkeypatch.setitem(LR._INSTALLED, "lend", z)
    LR.before_prefill(None, need_mib=12.0)
    th.join(timeout=5.0)
    assert a.backed_to == a.slots_boot + 1 and 18.0 - vf.backed / MIB - 12.0 >= 4.0  # one level beside the pass, and the line


def test_prepared_levels_nobody_switched_on_go_back_to_what_the_pass_leaves(monkeypatch):
    vf, a, z = _lend(monkeypatch)
    z.grow(8, "test")
    a._worker.drain()
    assert z.lent_levels() == 0 and a.backed_to == a.slots_boot + 8                # backed, the tick has not switched them on yet
    _extend_launches(monkeypatch, z, 12.0)
    assert a.backed_to == a.slots_boot + 2 and vf.backed == 2 * 2 * MIB
    n = len(vf.releases)
    _extend_launches(monkeypatch, z, 12.0)
    assert len(vf.releases) == n                                                   # they fit: nothing more goes


def test_the_released_index_rows_are_counted_once(monkeypatch):
    """nacht21 (23.12.): the driver's free bytes hold the K/V index rows the cap released; ``keep_levels`` adds them on top of the post."""
    _vf, a, z = _lend(monkeypatch, levels=1)
    monkeypatch.setattr(LR, "PLAN_LINE_MIB", 4.0)
    monkeypatch.setattr(LR, "STAGING_MIB", 2.0)
    monkeypatch.setattr(LR, "_kv_index_idle_mib", lambda: 10.0)
    assert z.measure_room(46.0) == 30.0 and z.levels_lendable() == 20            # 46 free - 6 kept clear = 40 MiB = 20 levels of 2 MiB, not 25
    assert z.keep_levels(30.0) == 5                                              # beside a pass of 30: 10 MiB
    monkeypatch.setattr(LR, "_kv_index_idle_mib", lambda: 0.0)                   # the K/V took its rows back: 10 MiB less for the lend
    assert z.keep_levels(30.0) == 0 and z.levels_lendable() == 15


@pytest.mark.parametrize("measured", [False, True])
def test_the_levels_beside_a_pass_follow_what_the_card_has_now(monkeypatch, measured):
    """nacht24 (23.12.) in small: the post measured at the start says every lent level may stay, the card has less by now. 10 MiB stay free: the plan line, or by the measured rest (main-1224)."""
    _vf, a, z = _lend(monkeypatch, levels=20)                                    # post 40 MiB, a level 2 MiB
    monkeypatch.setenv(LR.REST_ENV, str(int(measured)))
    monkeypatch.setattr(LR, "PLAN_LINE_MIB", 500.0 if measured else 10.0)
    monkeypatch.setattr(LR._rest, "pass_rest_mib", lambda: 7.0)
    monkeypatch.setattr(LR._rest, "user_reserve_mib", lambda: 1.0)
    monkeypatch.setattr(LR, "_beside_a_pass_mib", lambda: 2.0)
    z.grow(9, "test"), a._worker.drain(), z.grow(9, "test")
    assert z.lent_levels() == 9
    monkeypatch.setattr(LR, "driver_free_mib", lambda: None)
    assert z.keep_levels(19.0) == 10                                             # off a card: the post alone
    monkeypatch.setattr(LR, "driver_free_mib", lambda: 22.0)
    assert z.keep_levels(19.0) == 5                                              # 22 free + 18 lent - 10 line - 19 pass = 11 MiB = 5 levels: at the peak 22 + 8 - 19 = 11 >= the line
    monkeypatch.setattr(LR, "driver_free_mib", lambda: 60.0)
    assert z.keep_levels(19.0) == 10                                             # room enough: the post stays the bound
    monkeypatch.setattr(LR, "driver_free_mib", lambda: 3.0)
    assert z.keep_levels(19.0) == 0
    monkeypatch.setenv(LR.NOW_BOUND_ENV, "0")
    assert z.keep_levels(19.0) == 10


def test_levels_are_booked_before_the_page_thread_claims_them(monkeypatch):
    """nacht29 (23.12.): 12 levels on the card, 9 in the book (booked at the switch-on): 944 MiB unbooked, 9 MiB left at a pass's peak. MUTANT (r10): the
    first assertion reads 0."""
    from flliper.srt import formhp_vram_ledger as VL

    book = []
    there = []
    monkeypatch.setattr(VL, "hold", lambda name, mib, lent=False, reserved=False: (book.append(float(mib)), there.append(reserved)) if name == LR.LEDGER_NAME else None)
    vf, a, z = _lend(monkeypatch, cap=3 * 2 * MIB)                                # room for 3 of the 6 levels it wants
    z.grow(6, "test")
    assert vf.backed == 0 and book[-1] == pytest.approx(12.0)                     # nothing claimed yet, all of it booked
    assert there[-1] is False                                                      # on their way: still in the driver's free bytes
    a._worker.drain()
    assert vf.backed == 6 * MIB and z.claimed_levels() == 3                       # it ended short
    z.grow(6, "test")
    assert book[-1] * MIB == pytest.approx(vf.backed)                              # the book is what stands
    assert there[-1] is True
    assert LR._before_prefill(z, object(), 0.1, None, 14.0) in (None, "back_done")   # the pass leaves room for 1 level
    assert book[-1] * MIB == pytest.approx(vf.backed) and vf.backed == 2 * MIB
