# SPDX-License-Identifier: Apache-2.0
"""formhp-pfpartial-1031 FLOOR ROOM: the CUDA OOM of formb213 (8cefa4279) in the first chunk after a PARTIAL chunk-room lend.

Log boot_weg2_dkrnfnvfp4bbar1sw310302344_8cefa42793_1030_234416.D.log, TP0 (5090, Form B host), 58k-token probe, FRESH:

* request 1, l.13005: "FORMHP-CHUNK-FIT rows=10240 need=2953 MiB avail=3441 MiB (free 2929 + cache 9047 - graph-private 1099)
  ... pool-booked 364 MiB ... pool-kept-free 6699 MiB" -> 10240 rows ran; the GOOD floor recorded (10240 rows, avail 3441 MiB).
  The price was the pool need 9652 MiB less the kept shared pass pool's credit 6699 MiB.
* the prefill-done hand-back released that pool (l.13165 FORMHP-PFPOOL OWED ... pool 6758 MiB).
* request 2, l.13355: partial lend 5188 MiB; l.13356: "FORMHP-CHUNK-FIT rows=10240 need=9652 MiB avail=5713 MiB (free 5783 + cache
  1944 - graph-private 1099) ... pool-booked 542 MiB" (no kept pool, no credit) -- the floor lifted the width (5713 >= 3441 - 256)
  -> l.13357 CHUNK-EVEN width 8960 -> l.13412 torch.OutOfMemoryError at the wavefront's torch.cat, 141 MiB free.

The rows of the floor ran with avail + credit = 10140 MiB of room. The fix compares that ROOM with avail + the credit the lifted
width gets now. CPU only, one file, plain pytest, never -n.
"""

from __future__ import annotations

import sys

import pytest

from flliper.srt import formhp_chunk_fit as cf
from flliper.srt import formhp_pfpool as PP
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

MIB = 1 << 20

#: the pool price of formb213 at 10240 rows: 9652 MiB = 0.6155 MiB/row x 10240 + 3350 MiB measured outside the pool
POOL_PER_ROW_MIB = 0.6155
POOL_OUTSIDE_MIB = 3350


def pool_need(rows: int) -> int:
    return int((POOL_PER_ROW_MIB * int(rows) + POOL_OUTSIDE_MIB) * MIB)


class _Torch:
    class cuda:
        free = 0
        alloc = 34159 * MIB
        reserved = alloc
        peak = alloc

        @staticmethod
        def mem_get_info():
            return _Torch.cuda.free, 32111 * MIB

        @staticmethod
        def memory_reserved():
            return _Torch.cuda.reserved

        @staticmethod
        def memory_allocated():
            return _Torch.cuda.alloc

        @staticmethod
        def max_memory_reserved():
            return max(_Torch.cuda.peak, _Torch.cuda.reserved)

        @staticmethod
        def max_memory_allocated():
            return _Torch.cuda.peak

        @staticmethod
        def reset_peak_memory_stats():
            _Torch.cuda.peak = _Torch.cuda.alloc


def _card(free_mib: int, cache_mib: int) -> None:
    _Torch.cuda.free = free_mib * MIB
    _Torch.cuda.reserved = _Torch.cuda.alloc + cache_mib * MIB
    _Torch.cuda.peak = _Torch.cuda.alloc


@pytest.fixture
def fit(monkeypatch):
    """A ChunkFit over the formb213 card: graph-private 1099, fill 84, side 31 + 256, the kept shared pass pool switchable."""
    state = {"kept": 0, "pinned": 0}
    monkeypatch.setitem(sys.modules, "torch", _Torch)
    monkeypatch.setattr(cf, "graph_private_free_bytes", lambda: 1099 * MIB)
    monkeypatch.setattr(cf, "fill_transient_bytes", lambda: 84 * MIB)
    monkeypatch.setattr(cf, "side_transient_bytes", lambda: (31 * MIB, 256 * MIB))
    monkeypatch.setattr(cf, "user_reserve_bytes", lambda: 0)
    monkeypatch.setattr(cf, "_PLAN_DEFAULT", lambda r: int(0.3 * int(r) * MIB))  # below the pool price: the pool price decides
    monkeypatch.setattr(cf, "ring_bytes", lambda r: 0)
    monkeypatch.setattr(cf, "_pool_need", pool_need)
    monkeypatch.setattr(cf, "_pool_sig", lambda: None)
    # kept_credit: the kept shared pool's free bytes serve a pass up to the lend's widest one (10368 rows here)
    monkeypatch.setattr(cf, "_pool_credit", lambda r: state["kept"] if 0 < int(r) <= 10368 else 0)
    monkeypatch.setattr(PP, "on", lambda: True)
    monkeypatch.setattr(PP, "kept_free_bytes", lambda: state["kept"])
    monkeypatch.setattr(PP, "pinned_general_bytes", lambda torch_mod: state["pinned"])
    monkeypatch.setattr(PP, "request_empty", lambda want: None)
    monkeypatch.setattr(PP, "pool_pass_rows", lambda rows: True)
    monkeypatch.setattr(PP, "last_pass", lambda: {"id": 0})
    f = cf.ChunkFit(16384, 64)
    # formhp-k4-overbook-1102 (review 56): the default path -- a measured sample exists (here exactly the plan's price: need_bytes scales the plan
    # by sample / plan(sample rows) = 1), so the unmeasured anchor does not apply and the floor / price guard below run as in the boot; the
    # first real pass replaces it (wider and higher)
    f.sample = (64, int(0.3 * 64 * MIB))
    f._state = state  # the test drives the kept pool through it
    yield f
    _card(0, 0)


def _need(f, rows: int) -> int:
    return f._need_fn(f.demand_fit())(rows)


def _request_one(f) -> None:
    """l.13005: 10240 rows decided at avail 3441 MiB with 6699 MiB kept-pool credit, then run (note_forward), then collected."""
    f._state.update(kept=6699 * MIB, pinned=364 * MIB)
    _card(2929, 9047)
    w = f.decide(forward_ct=26, first_rem=20445)
    assert f._avail // MIB in (3441, 3442, 3443), f._avail // MIB  # the logged avail (MiB rounding of the log's inputs)
    assert w == 10240  # even 20445 over the fit -> 10240 x 2 (l.13006)
    assert _need(f, 10240) // MIB == 2953  # the logged price: 9652 - 6699
    f.note_forward(27, 10240)
    _card(2929, 9047)
    f.decide(forward_ct=27, first_rem=10205)  # collects the 10240-row pass: the floor
    assert f._good is not None and f._good[0] == 10240


def test_repro_formb213_floor_does_not_lift_past_a_released_pool_credit(fit):
    _request_one(fit)
    # hand-back: the kept pool goes (l.13165); request 2 after the partial lend of 5188 MiB (l.13356)
    fit._state.update(kept=0, pinned=542 * MIB)
    fit.note_forward(28, 10205)
    _card(1073, 1918)
    fit.decide(forward_ct=28, first_rem=53726)  # l.13349: rows=256 before the room (collects the 10205-row pass)
    _card(5783, 1944)
    width = fit.decide(forward_ct=28, first_rem=53726)  # l.13356: the refit after the partial lend (pending decide)
    avail = fit._avail
    assert avail // MIB in (5713, 5714, 5715), avail // MIB
    budget = avail - cf.NEAR_OOM_MIB * MIB
    # before the fix: the floor lifted to 10240 rows (need 9652 MiB on 5713) -> CHUNK-EVEN 8960 -> CUDA OOM
    assert width < 8960, width
    assert _need(fit, width) <= budget, (width, _need(fit, width) // MIB, budget // MIB)
    # ... and still the largest width the room pays (exact, not a small flat chunk): one page more does not fit the price,
    # or the even split of the rest took a narrower equal part
    fit_rows = cf.fit_rows(fit.cap, avail, fit.page, fit.sample, need=fit._need_fn(fit.demand_fit()))
    assert _need(fit, fit_rows + fit.page) > budget
    assert fit_rows >= width >= fit_rows * 0.9, (fit_rows, width)
    said = fit._said[1]
    assert "not lifted" in said and "kept pass pool credit 6699" in said and "credit 0 MiB" in said, said


def test_floor_lifts_on_the_room_when_the_kept_pool_credit_grew(fit):
    """Positive control: within the lend the kept pool grew (credit 6699 -> 7000 MiB) and avail fell to ~3114 MiB -- below the old
    avail-only floor (3442 - 256), yet the room 3114 + 7000 >= 10141 - 256 is the room the 10240 rows ran with: the floor lifts."""
    _request_one(fit)
    fit._state.update(kept=7000 * MIB, pinned=364 * MIB)
    fit.note_forward(28, 10240)
    _card(2600, 9348)  # cache 9348 - graph-private 1099 - kept 7000 = the same general 1249 MiB
    orig = cf.fit_rows
    try:
        cf.fit_rows = lambda *a, **k: 9600  # the price alone would take fewer rows than the floor
        w = fit.decide(forward_ct=28, first_rem=10240)
    finally:
        cf.fit_rows = orig
    assert fit._avail < (3441 - cf.GOOD_SLACK_MIB) * MIB, fit._avail // MIB
    assert w == 10240, w


def test_without_a_kept_pool_the_floor_is_unchanged(fit, monkeypatch):
    """No pool on either side: room == avail, the floor is exactly the pre-fix (rows, avail) floor."""
    monkeypatch.setattr(cf, "_pool_need", lambda r: int(0.5 * int(r) * MIB))
    fit._state.update(kept=0, pinned=0)
    _card(4000, 0)
    fit.decide(forward_ct=1)
    fit.note_forward(2, 4096)
    _card(4000, 0)
    fit.decide(forward_ct=2)
    assert fit._good == (4096, (4000 - 84 - 31 - 256) * MIB), fit._good
    assert fit._decided_room == fit._decided_avail and fit._good_credit == 0
