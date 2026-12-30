# SPDX-License-Identifier: Apache-2.0
"""formhp-roomgate-1028: the chunk room is lent only for a request the admission takes; no grow/shrink pair without a forward.

formb135 (boot_weg2_dkrnfnvfp4bbar1sw310280752_9b9a0a1849_1028_075310.D.log, 6 agents 130-196k context, KV 524288, ~3 fit):
``FORMHP-KVELASTIC grow ... slots_per_layer=80->58 arena_mib=-2496`` / ``CHUNK-ROOM give 3940 MiB ... remaining
19050``, no prefill batch, ``shrink 58->80 +2496`` + ``FORMHP-ROOM-HANDBACK ... INTERRUPTED by a new chunk-room lend``, four
times in one second; ``PDFLIP D-ADMIT-REFUSED rid=840eaf0b ... gate=lifetime extend=181014 prefix=18368 uncached=57942`` with
``available=20160 evictable=0 offset=2007``. 121 grow, 124 shrink, 126 refused, 140 hand-backs.

Pinned (CPU only, plain pytest):
  (1) a seated long request whose lifetime KV price does not fit lends no room -- the gate runs BEFORE ChunkFit.room
      (the control: gate off -> the room is asked for it, the formb135 shape);
  (2) a request that fits lends the room; cap-blind waiver / prefill-spill / no allocator -> no verdict;
  (3) a refusal memoizes the request until a running request ends, the KV stage, the seat limit or its match changes;
  (4) FORMHP-ROOM-PAIR: a real ChunkFit grow then shrink with no extend forward is counted and memoizes the grow's requests;
      with a forward in between it is not a pair;
  (5) the round tick's hand-back: a refused / seatless long request holds no room before a decode round; an admissible
      seated one keeps it for the next (prefill-first) pass;
  (6) the scheduler notes every admission refusal of the Form B host; defaults on.
"""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import inspect  # noqa: E402
import types  # noqa: E402

import pytest  # noqa: E402

from flliper.srt import formhp_chunk_fit as cf  # noqa: E402
from flliper.srt import formhp_kv_elastic as KE  # noqa: E402
from flliper.srt import formhp_room_gate as RG  # noqa: E402
from flliper.srt import formhp_scheduler_hooks as H  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


@pytest.fixture(autouse=True)
def _k4_serial_line_hermetic():
    """formhp-k4-deadline-1102: these stand-in schedulers have decoding seats, so the decode deadline bounds the pass width (the fit's
    cap, which the room converge targets). Its serial prefill line is process-global (fed by every FORMHP-PREFILLCLOCK): a line left
    by an earlier test moved the cap (a=51 ms b=1.30 ms/row -> 704 rows). Each test starts from no serial round (the seed line)."""
    from flliper.srt import formhp_pdconc as _P

    _P.reset_serial_rounds_for_tests()
    yield
    _P.reset_serial_rounds_for_tests()

MIB = 1 << 20
PAGE = 64


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    for k in ("FLLIPER_FORMHP_ROOM_ADMIT_GATE", "FLLIPER_FORMHP_ROOM_REFUSAL_MEMO", "FLLIPER_FORMHP_ROOM_SEATED",
              "FLLIPER_CLIP_MAX_NEW_TOKENS_ESTIMATION"):
        monkeypatch.delenv(k, raising=False)
    KE.install(None)
    yield
    KE.install(None)


class _Fit:
    cap, page = 16384, PAGE

    def __init__(self):
        self.asked = []
        self.last_room_grow = False
        self.last_room_pair = False

    def decide(self, forward_ct: int, first_rem=None, more_waiting=False) -> int:
        return 960

    def room(self, rows_fit: int, remaining: int, decoding: bool = False, **_facts) -> None:
        self.asked.append(remaining)
        self.last_room_grow = remaining >= cf.ROOM_MIN_ROWS


class _Req:
    def __init__(self, rid, n, dev=0, host=0, max_new=4096, out=0, done=False):
        self.rid = rid
        self.origin_input_ids = list(range(n))
        self.output_ids = list(range(out))
        self.prefix_indices = list(range(dev))
        self.host_hit_length = host
        self.sampling_params = types.SimpleNamespace(max_new_tokens=max_new)
        self._done = done

    def finished(self):
        return self._done


def _formb135_req():
    # 840eaf0b: extend=181014 prefix=18368 uncached=57942 -> prompt 199382; price 181014 + 4096 + 64. formhp-roomflap-1028: the
    # logged uncached is the X-gate's (d_admit_refusal.py <- pdflip_uncached_extent = prompt - device prefix - host hit), so the
    # host hit was 199382 - 18368 - 57942 = 123072 (was 141440 here, read as prompt - host under the old max() count)
    return _Req("840eaf0b", 199382, dev=18368, host=123072)


class _Alloc:
    def __init__(self, avail):
        self.avail = avail

    def available_size(self):
        return self.avail


class _Tree:
    def __init__(self, evictable):
        self.ev = evictable

    def evictable_size(self):
        return self.ev


def _sched(queue, seats=1, running=5, avail=20160, evictable=0, limiter=6):
    run = [_Req(f"run{i}", 30000, dev=30000) for i in range(running)]
    s = types.SimpleNamespace(_formhp_chunk_fit=_Fit(), forward_ct=7, chunked_req=None, waiting_queue=list(queue),
                              page_size=PAGE, running_batch=types.SimpleNamespace(reqs=run, is_empty=lambda: not run),
                              token_to_kv_pool_allocator=_Alloc(avail), tree_cache=_Tree(evictable),
                              new_token_ratio_tracker=types.SimpleNamespace(current=0.098),
                              admission_limiter=types.SimpleNamespace(current=limiter), last_batch=None)
    s.get_num_allocatable_reqs = lambda bs: seats
    return s


# ---------------------------------------------------------------------------------------------------------------------------
# (1) the KV price before the room
# ---------------------------------------------------------------------------------------------------------------------------
def test_formb135_a_request_the_lifetime_gate_refuses_lends_no_room():
    s = _sched([_formb135_req()])
    price, born = RG.lifetime_price(s, s.waiting_queue[0])
    assert (price, born) == (181014 + 4096 + PAGE, 181014 + PAGE)  # the D-ADMIT-REFUSED line's price / born
    budget, gap = RG.kv_budget(s)
    assert abs(budget - 18152.96) < 1e-6 and gap == 0  # the D-ADMIT-REFUSED line's budget=18152.96 (20160 - 5 x 4096 x 0.098)
    H.chunk_fit_width(s, 16384)
    assert s._formhp_chunk_fit.asked == [0]  # no room for it: no grow, nothing to hand back
    assert s._formhp_room_gate.n_precheck == 1


def test_control_gate_off_the_room_is_lent_for_it_the_formb135_shape(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_ROOM_ADMIT_GATE", "0")
    monkeypatch.setenv("FLLIPER_FORMHP_ROOM_REFUSAL_MEMO", "0")
    s = _sched([_formb135_req()])
    H.chunk_fit_width(s, 16384)
    assert s._formhp_chunk_fit.asked == [57942, 57942]  # formhp-roomconverge-1102 (eb09ff84c): the converge step tops the lend up for the same rest once


def test_mutant_grow_before_admission_is_red(monkeypatch):
    """The mutant: the gate's verdict is not asked before the room (blocks() always None) -> the room is lent again."""
    monkeypatch.setattr(RG, "blocks", lambda *a, **k: None)
    s = _sched([_formb135_req()])
    H.chunk_fit_width(s, 16384)
    with pytest.raises(AssertionError):
        assert s._formhp_chunk_fit.asked == [0]


# ---------------------------------------------------------------------------------------------------------------------------
# (2) no false refusal
# ---------------------------------------------------------------------------------------------------------------------------
def test_a_request_that_fits_lends_the_room():
    r = _Req("fits", 30000, dev=0)  # price 30000 + 4096 + 64 against 200000 - 2010
    s = _sched([r], avail=200000)
    H.chunk_fit_width(s, 16384)
    assert s._formhp_chunk_fit.asked == [30000, 30000]  # formhp-roomconverge-1102 (eb09ff84c): the converge step tops the lend up for the same rest once
    assert s._formhp_room_gate.n_precheck == 0


def test_cap_blind_waiver_spill_and_unreadable_budget_give_no_verdict(monkeypatch):
    r = _Req("w", 30000)  # born 30064, price 34160
    s = _sched([r], avail=32000, running=0)
    from flliper.srt.mem_cache import common as MC

    monkeypatch.setattr(MC, "cap_blind_gap_published", lambda tree: 4000)
    H.chunk_fit_width(s, 16384)
    assert s._formhp_chunk_fit.asked == [30000, 30000]  # born < budget and price < budget + gap: the adder waives it
    monkeypatch.setattr(MC, "cap_blind_gap_published", lambda tree: 0)
    s = _sched([r], avail=32000, running=0)
    s.kv_session_offload = types.SimpleNamespace(prefill_spill_free_regions=lambda: 2)
    H.chunk_fit_width(s, 16384)
    assert s._formhp_chunk_fit.asked == [30000, 30000]  # prefill-spill may take it above the lifetime budget
    s = _sched([r], avail=32000, running=0)
    del s.token_to_kv_pool_allocator
    H.chunk_fit_width(s, 16384)
    assert s._formhp_chunk_fit.asked == [30000, 30000]  # no allocator: no verdict


# ---------------------------------------------------------------------------------------------------------------------------
# (3) the refusal memo, event driven
# ---------------------------------------------------------------------------------------------------------------------------
def test_a_refused_request_lends_no_room_until_the_state_changes(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_ROOM_ADMIT_GATE", "0")  # the memo alone (a refusal the pre-check did not foresee)
    r = _Req("late", 40000)
    s = _sched([r], avail=10 ** 7)
    H.chunk_fit_width(s, 16384)
    assert s._formhp_chunk_fit.asked == [40000, 40000]  # formhp-roomconverge-1102 (eb09ff84c): the converge step tops the lend up for the same rest once
    H.note_admit_refused(s, r, "NO_TOKEN")
    for _ in range(3):  # pass after pass: no spin, no regrow
        H.chunk_fit_width(s, 16384)
    assert s._formhp_chunk_fit.asked == [40000, 40000, 0, 0, 0] and s._formhp_room_gate.n_memo == 3  # roomconverge (eb09ff84c): the first pass tops up once; memo passes ask 0
    s.running_batch.reqs.pop()  # a running request ended (a seat freed)
    H.chunk_fit_width(s, 16384)
    assert s._formhp_chunk_fit.asked[-1] == 40000
    H.note_admit_refused(s, r)
    H.chunk_fit_width(s, 16384)
    assert s._formhp_chunk_fit.asked[-1] == 0
    s.admission_limiter.current = 7  # the seat limit moved
    H.chunk_fit_width(s, 16384)
    assert s._formhp_chunk_fit.asked[-1] == 40000
    H.note_admit_refused(s, r)
    r.prefix_indices = list(range(2048))  # its own match changed (a load-back landed)
    H.chunk_fit_width(s, 16384)
    assert s._formhp_chunk_fit.asked[-1] == 40000 - 2048
    H.note_admit_refused(s, r)
    ex = types.SimpleNamespace(tokens=393216)
    monkeypatch.setattr(KE, "installed", lambda: ex)
    H.chunk_fit_width(s, 16384)  # the KV stage is part of the key: a new executor reading = a changed state
    assert s._formhp_chunk_fit.asked[-1] == 40000 - 2048
    H.note_admit_refused(s, r)
    H.chunk_fit_width(s, 16384)
    assert s._formhp_chunk_fit.asked[-1] == 0
    ex.tokens = 524288  # the KV elastic grew a stage
    H.chunk_fit_width(s, 16384)
    assert s._formhp_chunk_fit.asked[-1] == 40000 - 2048
    s.waiting_queue = []  # it left the queue: the memo ends with it
    H.chunk_fit_width(s, 16384)
    assert "late" not in s._formhp_room_gate.refused


def _stamped_adder(rid, gate):
    from flliper.srt.pdflip import d_admit_refusal as DAR

    return types.SimpleNamespace(**{DAR.STAMP_ATTR: (rid, gate, "NO_TOKEN", {})})


def test_loadback_no_room_holds_the_room_until_free_plus_eviction_budget_reach_the_extent(monkeypatch):
    """formhp-roomgate-lb-1107 (230v7d: giants refused gate=loadback_no_room for 145 s+, 202 of 283 room episodes ran 0 passes): the
    running-set key lifted the memo whenever a small request came and went; the load-back hold lifts only when the allocator's FREE rows
    plus the rows the eviction walks freed in the last pass (L1: the adder's load-back evicts in the SAME pass the room is decided
    before) reach the load-back extent."""
    monkeypatch.setenv("FLLIPER_FORMHP_ROOM_ADMIT_GATE", "0")
    r = _Req("giant", 40000, dev=2048, host=30000)
    s = _sched([r], avail=10688, running=2)
    H.chunk_fit_width(s, 16384)
    H.note_admit_refused(s, r, "NO_TOKEN", adder=_stamped_adder("giant", "loadback_no_room"))
    assert s._formhp_room_gate.loadback["giant"]["need"] == 30000
    s._formhp_chunk_fit.asked.clear()
    s.running_batch.reqs.pop()  # a small request ended: the key alone would lift the memo
    H.chunk_fit_width(s, 16384)
    assert s._formhp_chunk_fit.asked[-1] == 0 and s._formhp_room_gate.n_loadback == 1
    s.token_to_kv_pool_allocator.avail = 20000  # the walks freed 9312 rows in this pass: 20000 + 9312 < 30000
    H.chunk_fit_width(s, 16384)
    assert s._formhp_chunk_fit.asked[-1] == 0
    s.token_to_kv_pool_allocator.avail = 25000  # +5000 in the pass: 25000 + 5000 >= 30000 -- the adder pays the rest in its own pass: the room is lent
    H.chunk_fit_width(s, 16384)
    assert s._formhp_chunk_fit.asked[-1] > 0 and "giant" not in s._formhp_room_gate.loadback


def test_loadback_hold_need_is_capped_at_the_pool_size(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_ROOM_ADMIT_GATE", "0")
    r = _Req("huge", 1000000, dev=2048, host=900000)  # a load-back larger than the whole pool
    s = _sched([r], avail=10688, running=2)
    s.token_to_kv_pool_allocator.size = 20000
    H.chunk_fit_width(s, 16384)
    H.note_admit_refused(s, r, "NO_TOKEN", adder=_stamped_adder("huge", "loadback_no_room"))
    s.running_batch.reqs.pop()
    H.chunk_fit_width(s, 16384)
    assert s._formhp_chunk_fit.asked[-1] == 0
    s.token_to_kv_pool_allocator.avail = 20000  # the whole pool free: never more than that can be asked of the walks
    H.chunk_fit_width(s, 16384)
    assert s._formhp_chunk_fit.asked[-1] > 0


def test_a_lifetime_refusal_is_not_a_loadback_hold(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_ROOM_ADMIT_GATE", "0")
    r = _Req("lt", 40000, host=30000)
    s = _sched([r], avail=10 ** 7)
    H.chunk_fit_width(s, 16384)
    H.note_admit_refused(s, r, "NO_TOKEN", adder=_stamped_adder("lt", "lifetime"))
    assert s._formhp_room_gate.loadback == {}


def test_mutant_loadback_hold_removed_is_red(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_ROOM_ADMIT_GATE", "0")
    monkeypatch.setattr(RG, "_loadback_blocks", lambda *a, **k: None)
    r = _Req("giant", 40000, dev=2048, host=30000)
    s = _sched([r], avail=10688, running=2)
    H.chunk_fit_width(s, 16384)
    H.note_admit_refused(s, r, "NO_TOKEN", adder=_stamped_adder("giant", "loadback_no_room"))
    s.running_batch.reqs.pop()
    H.chunk_fit_width(s, 16384)
    with pytest.raises(AssertionError):
        assert s._formhp_chunk_fit.asked[-1] == 0


class _PayTree:
    """A tree with the census reading (the class defines payable_evictable_size -- the unified radix cache does)."""

    def __init__(self, reported, paid):
        self.rep, self.pay = reported, paid

    def evictable_size(self):
        return self.rep

    def payable_evictable_size(self):
        return self.pay


def test_wand_no_measured_wall_payable_is_no_means_and_the_keeper_aims_at_the_need(monkeypatch):
    """formhp-qmadmit-1111 (review f9396fcb83): without a MEASURED wall (payable == reported) the evictable count is no means
    for the hold (the 230v7d error: evictable read as room while no row was payable); the keeper aims at the head's Bedarf as the
    gate's own entry, and the lift takes it back to the base."""
    from flliper.srt import formhp_kvfree as KF

    monkeypatch.setenv("FLLIPER_FORMHP_ROOM_ADMIT_GATE", "0")
    r = _Req("giant", 40000, dev=2048, host=30000)
    s = _sched([r], avail=10688, running=2)
    s.tree_cache = _PayTree(25000, 25000)            # no wall measured: payable == reported
    H.chunk_fit_width(s, 16384)
    H.note_admit_refused(s, r, "NO_TOKEN", adder=_stamped_adder("giant", "loadback_no_room"))
    assert s._formhp_room_gate.loadback["giant"]["need"] == 30000
    assert s.__dict__[KF.NEEDS_ATTR] == {"gate:giant": 30000}   # Bedarf je Besitzer
    assert KF.target_tokens(s) == 30000              # the keeper aims at the head's Bedarf now
    s._formhp_chunk_fit.asked.clear()
    s.running_batch.reqs.pop()                       # a small request ended: the refusal MEMO lifts (its key), the hold stays
    H.chunk_fit_width(s, 16384)                      # free 10688 + 0 (no wall -> no payable means): still held
    assert s._formhp_chunk_fit.asked[-1] == 0
    s.token_to_kv_pool_allocator.avail = 30000       # the keeper made the room: free covers the need
    H.chunk_fit_width(s, 16384)
    assert s._formhp_chunk_fit.asked[-1] > 0 and "giant" not in s._formhp_room_gate.loadback
    assert KF.need_max(s) == 0 and KF.target_tokens(s) == 8192   # the lift takes the keeper target back to the base


def test_wand_a_giant_admitted_takes_its_keeper_target_back_to_base(monkeypatch):
    """Riese zugelassen -> Ziel zurueck auf base: the head leaves the waiting queue (admitted / aborted) while its hold still
    stands -- its ask of the keeper ends with it (pass_begin), the preload's own ask is not touched."""
    from flliper.srt import formhp_kvfree as KF

    monkeypatch.setenv("FLLIPER_FORMHP_ROOM_ADMIT_GATE", "0")
    r = _Req("giant", 40000, dev=2048, host=30000)
    s = _sched([r], avail=10688, running=2)
    s.tree_cache = _PayTree(25000, 25000)
    H.chunk_fit_width(s, 16384)
    H.note_admit_refused(s, r, "NO_TOKEN", adder=_stamped_adder("giant", "loadback_no_room"))
    KF.need_set(s, "preload", 12000)                 # another owner's ask
    assert KF.target_tokens(s) == 30000
    s.waiting_queue.clear()                          # the giant was admitted
    H.chunk_fit_width(s, 16384)
    assert "giant" not in s._formhp_room_gate.loadback
    assert KF.need_max(s) == 12000 and KF.target_tokens(s) == 12000   # only the preload's ask stands
    KF.need_drop(s, "preload")
    assert KF.target_tokens(s) == 8192               # back on base


def test_wand_the_lift_is_capped_an_unreachable_need_is_not_lifted(monkeypatch):
    """Gedeckelt heben: a Bedarf the keeper can never meet (free + payable evictable < ask) is not lifted -- walking the whole
    prefix cache out for room that still would not exist (Keeper raeumt Praefix-Cache leer)."""
    from flliper.srt import formhp_kvfree as KF

    monkeypatch.setenv("FLLIPER_FORMHP_ROOM_ADMIT_GATE", "0")
    r = _Req("giant", 40000, dev=2048, host=30000)
    s = _sched([r], avail=10688, running=2)
    s.tree_cache = _PayTree(5000, 5000)              # free 10688 + 5000 = 15688 < 30000
    H.chunk_fit_width(s, 16384)
    H.note_admit_refused(s, r, "NO_TOKEN", adder=_stamped_adder("giant", "loadback_no_room"))
    assert "giant" in s._formhp_room_gate.loadback   # the hold stands ...
    assert KF.need_max(s) == 0 and KF.target_tokens(s) == 8192   # ... but the keeper is not sent after it
    s.token_to_kv_pool_allocator.size = 12000        # the pool size caps what is asked at all (12000 <= reach 15688)
    assert KF.need_set(s, "x", 900_000) == 12000
    s.token_to_kv_pool_allocator.size = 20000        # capped at 20000 > reach 15688: unreachable, not lifted
    assert KF.need_set(s, "x", 900_000) == 0 and KF.need_max(s) == 0


def test_mutant_keeper_need_overwrite_is_red(monkeypatch):
    """The mutant: the keeper's ask is one scalar again (a later owner overwrites / drops another's) -> two owners collide."""
    from flliper.srt import formhp_kvfree as KF

    s = _sched([], avail=10688, running=0)
    s.tree_cache = _PayTree(10 ** 6, 10 ** 6)
    KF.need_set(s, "a", 30000)
    KF.need_set(s, "b", 20000)
    KF.need_drop(s, "b")
    assert KF.need_max(s) == 30000


def test_wand_full_arena_keeps_the_hold_honest(monkeypatch):
    """Host-Arena voll: the census discounts the reported evictable to what the backup still pays -- the hold waits
    for what actually frees a device row; a big REPORTED count beside a small PAYABLE one lends nothing."""
    monkeypatch.setenv("FLLIPER_FORMHP_ROOM_ADMIT_GATE", "0")
    r = _Req("giant", 40000, dev=2048, host=30000)
    s = _sched([r], avail=10688, running=2)
    s.tree_cache = _PayTree(60000, 4000)             # wall: 60000 reported, 4000 payable
    H.chunk_fit_width(s, 16384)
    H.note_admit_refused(s, r, "NO_TOKEN", adder=_stamped_adder("giant", "loadback_no_room"))
    s._formhp_chunk_fit.asked.clear()
    s.running_batch.reqs.pop()                       # lift the refusal memo (key change): the load-back hold decides now
    s.token_to_kv_pool_allocator.avail = 12000       # free 12000 + max(rise 1312, payable 4000) = 13312 < 30000
    H.chunk_fit_width(s, 16384)
    assert s._formhp_chunk_fit.asked[-1] == 0        # reported 60000 would have lent -- payable 4000 does not


def _price_stamp(rid, gate, price, budget):
    from flliper.srt.pdflip import d_admit_refusal as DAR

    return types.SimpleNamespace(**{DAR.STAMP_ATTR: (rid, gate, "NO_TOKEN", {"price": price, "budget": budget})})


def test_a_price_refusal_is_lifted_by_the_funds_not_by_the_running_set(monkeypatch):
    """Follow-up 1 (224 of 310 episodes empty, the last refusal lifetime_locked 122 / lifetime 28): a lifetime refusal carries
    margin = price - the adder's budget; a small request that comes and goes (the running-set key) lifts nothing, the funds do."""
    monkeypatch.setenv("FLLIPER_FORMHP_ROOM_ADMIT_GATE", "0")
    r = _Req("giant", 40000)
    s = _sched([r], avail=10 ** 6, running=2)
    H.chunk_fit_width(s, 16384)
    price, _born = RG.lifetime_price(s, r)
    H.note_admit_refused(s, r, "NO_TOKEN", adder=_price_stamp("giant", "lifetime_locked", price, price - 5000))
    s._formhp_chunk_fit.asked.clear()
    s.running_batch.reqs.pop()  # a small request left: the funds rose only by its 4096 x 0.098 decode reserve
    s.admission_limiter.current = 9
    H.chunk_fit_width(s, 16384)
    assert s._formhp_chunk_fit.asked[-1] == 0 and s._formhp_room_gate.refused  # still held: the margin 5000 is not reached
    s.token_to_kv_pool_allocator.avail += 5001  # the funds rose by the margin
    H.chunk_fit_width(s, 16384)
    assert s._formhp_chunk_fit.asked[-1] > 0


def test_a_price_refusal_is_lifted_by_the_requests_own_match(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_ROOM_ADMIT_GATE", "0")
    r = _Req("giant", 40000)
    s = _sched([r], avail=10 ** 6, running=2)
    H.chunk_fit_width(s, 16384)
    price, _ = RG.lifetime_price(s, r)
    H.note_admit_refused(s, r, "NO_TOKEN", adder=_price_stamp("giant", "lifetime", price, price - 5000))
    r.prefix_indices = list(range(2048))  # a load-back landed
    H.chunk_fit_width(s, 16384)
    assert s._formhp_chunk_fit.asked[-1] > 0


def test_memo_off_regrows_after_a_refusal(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_ROOM_ADMIT_GATE", "0")
    monkeypatch.setenv("FLLIPER_FORMHP_ROOM_REFUSAL_MEMO", "0")
    r = _Req("late", 40000)
    s = _sched([r], avail=10 ** 7)
    H.note_admit_refused(s, r)
    H.chunk_fit_width(s, 16384)
    assert s._formhp_chunk_fit.asked == [40000, 40000]  # formhp-roomconverge-1102 (eb09ff84c): the converge step tops the lend up for the same rest once


# ---------------------------------------------------------------------------------------------------------------------------
# (4) FORMHP-ROOM-PAIR on the real ChunkFit.room
# ---------------------------------------------------------------------------------------------------------------------------
class _Ex:
    k = 81
    tokens = 524288
    room_owed = False

    def __init__(self):
        self.transient = 0
        self.calls = []
        self.arena = types.SimpleNamespace(mapped=lambda k: 40000 * MIB, slots_boot=132)

    def set_transient(self, n):
        self.calls.append(n // MIB)
        self.transient = n


def _real_fit(monkeypatch):
    ex = _Ex()
    monkeypatch.setattr(KE, "installed", lambda: ex)
    monkeypatch.setattr(cf, "plan_need_bytes", lambda rows: int((900 + 0.25 * rows) * MIB))
    monkeypatch.setattr(cf, "room_linger_s", lambda: 0.0)
    fit = cf.ChunkFit(16384, PAGE)
    fit._avail = 1500 * MIB
    return fit, ex


def test_a_grow_then_shrink_without_a_forward_is_a_counted_pair(monkeypatch, caplog):
    fit, ex = _real_fit(monkeypatch)
    fit._decide_ct = 41
    fit.room(960, 57942)
    assert fit.last_room_grow and ex.transient > 0 and fit._grow_ct == 41
    with caplog.at_level("WARNING", logger=cf.logger.name):
        fit.room(fit.cap, 0)  # the round tick's give-back, no extend forward since the grow
    assert ex.transient == 0 and fit.room_pairs == 1 and fit.last_room_pair
    assert any("FORMHP-ROOM-PAIR" in r.getMessage() and "pairs=1" in r.getMessage() for r in caplog.records)
    # the scheduler side: the queued request the grow was lent for is memoized
    r = _Req("840eaf0b", 60000)
    s = _sched([r], avail=10 ** 7)
    g = RG.pass_begin(s)
    RG.note_grow(g, ["840eaf0b"])
    RG.after_room(s, fit)
    assert not fit.last_room_pair and "840eaf0b" in g.refused and g.n_pair_memo == 1
    assert RG.blocks(RG.pass_begin(s), s, r) == "memo"


def test_a_grow_used_by_a_forward_is_not_a_pair(monkeypatch):
    fit, ex = _real_fit(monkeypatch)
    fit._decide_ct = 41
    fit.room(960, 57942)
    fit.note_forward(42, 9664)  # the chunk ran
    fit.room(fit.cap, 0)
    assert ex.transient == 0 and fit.room_pairs == 0 and not fit.last_room_pair
    # a decode forward is not reported (note_forward is extend-only): a grow, decode rounds, then the give-back IS a pair
    fit._decide_ct = 50
    fit.room(960, 57942)
    fit.room(fit.cap, 0)
    assert fit.room_pairs == 1


# ---------------------------------------------------------------------------------------------------------------------------
# (5) the round tick's hand-back
# ---------------------------------------------------------------------------------------------------------------------------
class _HbEx:
    def __init__(self):
        self.transient = 3940 * MIB
        self._handback = None

    def handback_start(self, why):
        self._handback = {"t_end": None}

    def handback_mark_end(self):
        self._handback["t_end"] = 1.0

    def handback_check(self):
        return None


class _Mode:
    def __init__(self, extend):
        self._e = extend

    def is_extend(self):
        return self._e

    def is_decode(self):
        return not self._e


def _tick_sched(queue, seats, avail=10 ** 7):
    s = _sched(queue, seats=seats, avail=avail)
    calls = []
    s._formhp_chunk_fit = types.SimpleNamespace(cap=16384, room=lambda *a, **k: calls.append((a, k)))
    # the last pass prefilled the last chunk of A: A joins the running batch in this round and decodes
    s.last_batch = types.SimpleNamespace(forward_mode=_Mode(True), reqs=[_Req("A", 9000)])
    return s, calls


def test_a_refused_long_request_holds_no_room_before_the_decode_round():
    # (a) formb135: the refused 180k-context request in the queue kept the room through the next decode round
    s, calls = _tick_sched([_formb135_req()], seats=3, avail=20160)
    assert H.handback_tick(s, _HbEx()) == "give-back" and calls[0][1]["long_queued"] is False


def test_a_long_request_without_a_seat_holds_no_room():
    # (b) one free seat before the merge, A takes it: the waiting 30k prompt cannot be seated, decode rounds come next
    s, calls = _tick_sched([_Req("B", 30000)], seats=1)
    assert H.handback_tick(s, _HbEx()) == "give-back"


def test_an_admissible_seated_long_request_keeps_the_room_for_the_next_pass():
    # Form B is prefill-first: B is admitted in this very get_next_batch_to_run, no decode round runs on the lent slots
    s, calls = _tick_sched([_Req("B", 30000)], seats=2)
    assert H.handback_tick(s, _HbEx()).startswith("held") and calls == []


def test_mutant_the_tick_counts_a_refused_request_as_long_is_red(monkeypatch):
    monkeypatch.setattr(RG, "blocks", lambda *a, **k: None)
    s, calls = _tick_sched([_formb135_req()], seats=3, avail=20160)
    with pytest.raises(AssertionError):
        assert H.handback_tick(s, _HbEx()) == "give-back"


# ---------------------------------------------------------------------------------------------------------------------------
# (6) the scheduler's hook, defaults
# ---------------------------------------------------------------------------------------------------------------------------
def test_the_scheduler_notes_every_refusal_of_the_form_b_host():
    from flliper.srt.managers import scheduler as S

    src = inspect.getsource(S.Scheduler._get_new_batch_prefill_raw)
    i = src.index('site="admission_revert"')
    j = src.index("_formhp_hooks.note_admit_refused(self, req, res")  # K4: + adder=adder (the refusal margin)
    # P1-B (a2f7b96581) widened the guard to "is True and not _lbinflight" -- the pin reads the guard WITHOUT its colon
    # so both shapes hold: the room hold stays inside the solo guard either way.
    assert 0 < j - i < 900 and "if self._formhp_solo is True" in src[i:j]
    # and the room is decided BEFORE the adder exists -- the reason the gate has to be a pre-check
    assert src.index("_formhp_hooks.chunk_fit_width(self") < src.index("adder = PrefillAdder(")


def test_defaults_on():
    from flliper.srt.environ import envs

    assert envs.FLLIPER_FORMHP_ROOM_ADMIT_GATE.get() and envs.FLLIPER_FORMHP_ROOM_REFUSAL_MEMO.get()
