# SPDX-License-Identifier: Apache-2.0
"""formhp-sitze2k-1111 (review 'Klein'): the boot's warm hold and the plan check count ONE line, and the plan check sees the cache the map thread hands back.

(K1) ``SeatRuntime._hold_try_body`` held its own, weaker line (the floor alone) while ``_phys_fits`` -- since sitze2a -- counts floor + the open prefill chunk need beyond
the room (the map thread's line, ``_room_line_bytes``). Both now read ONE shared line through ``_phys_line_mib()`` (= floor + beyond): beyond 300 makes BOTH checks demand
floor + 300. At the boot's hold no chunk is open -- ``open_need_beyond_room_mib`` reads 0 there -- so the hold keeps the floor alone in its own situation without a second rule.
(K2) boot (``FORMHP-DRVROOM a 2284 MiB mapping beside 3000 MiB driver-free: torch's unused cache handed back first (now ... MiB free)``): the map thread trims
torch's unused cache (``d_seat_vram._ensure_room`` -> ``_trim_cache``) BEFORE its floor verdict and re-reads the free, while the plan check only saw the plain driver-free and
refused maps that pass after the trim. The plan check now adds ``returnable`` -- torch's unused, without the kept private pool returnable cache (reserved - allocated - kept
pool's free bytes; host counters, never a device read): ``free + returnable - need >= line``. A cache that cannot be read counts 0 (conservative), and the map thread keeps
its hard line at what it really trimmed."""

from __future__ import annotations

import logging
import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402

from flliper.srt import formhp_seats as FS  # noqa: E402
from flliper.srt import formhp_vram_ledger as VL  # noqa: E402
from test_formhp_seathold_1110 import FakeEx  # noqa: E402
from test_formhp_seats_dyn_1109 import FakeBoss, FakeOps, Fence, SyncExecutor, _alloc, _zp  # noqa: E402

MIB = 1 << 20


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    FS._WARM.update(pending=False, over=False, peak=0)
    yield
    FS._WARM.update(pending=False, over=False, peak=0)
    FS.install(None)


def _world(free_mib, *, floor=912.0, beyond=300.0, monkeypatch):
    """The boot's geometry (as sitze2a's): cap 8 seats = 3 pairs of 704 MiB = 2112 MiB of seats; the driver's free is fixed; the seat line is patched to
    ``floor + beyond`` on BOTH sides of the seam (``_phys_floor_mib``, ``open_need_beyond_room_mib``); the engage during the warm phases runs the hold."""
    zp = _zp(cap=8)
    log = []
    a = _alloc(size=40, hot=zp.a_cap)
    ex_thread = SyncExecutor()
    ops = FakeOps(log)
    ops.alloc, ops.zp = a, zp
    mapper = FS.SeatMapper(ops, lambda: ex_thread, notify=lambda k: log.append(("wake", k)))
    boss = FakeBoss()
    rt = FS.SeatRuntime(zp, a, mapper, per_pair_mib={0: 704.0}, boss=boss, fence=lambda: Fence(log))
    rt.hold_ex = FakeEx(log)
    rt.driver_free = lambda: float(free_mib)
    FS.install(rt)
    FS._WARM["pending"] = True
    monkeypatch.setattr(FS.SeatRuntime, "_phys_floor_mib", staticmethod(lambda: float(floor)))
    monkeypatch.setattr(VL, "open_need_beyond_room_mib", lambda: float(beyond))
    rt.engage(0)
    rt.tick(0)
    return rt, log, boss


# ---------------------------------------------------------------------------------------------------------------------------------------------
# (K1) warm hold and plan check count the SAME line: beyond 300 -> both demand floor + 300
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_k1_the_warm_hold_and_the_plan_check_hold_at_the_same_line(monkeypatch, caplog):
    rt, log, boss = _world(3324.0, monkeypatch=monkeypatch)      # free 3324 - seats 2112 = 1212 = floor 912 + beyond 300: JUST the shared line
    assert rt._hold_mib == pytest.approx(2112.0), "the warm hold passes at exactly floor + beyond (the hold sees the ONE line)"
    ok, why = rt._phys_fits(2112.0)
    assert ok and "= 1212 MiB" in why, why                       # the plan check demands the same 1212


def test_k1_a_gap_under_the_shared_line_refuses_both_checks(monkeypatch, caplog):
    rt, log, boss = _world(3112.0, monkeypatch=monkeypatch)      # free 3112 - seats 2112 = 1000: over the floor 912 alone, UNDER the line 912 + 300
    assert rt._hold_mib == 0, "the warm hold now refuses what only the floor alone would pass: both sides count beyond too"
    ok, why = rt._phys_fits(2112.0)
    assert not ok and "= 1212 MiB" in why, why
    # formhp-bs32-hf7d5-1112 (review K1 review): the gap is ONLY the open chunk's share -- no final loss of the hold, the question stays OPEN for the chunk's end (see sitze2k3_1112)
    assert rt._hold_ask is True and FS.warm_pending() is True


# ---------------------------------------------------------------------------------------------------------------------------------------------
# (K2) the plan check counts the cache the map thread hands back first; unreadable counts 0
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_k2_the_returnable_cache_lets_a_map_pass_that_the_plain_driver_free_refuses(monkeypatch):
    rt, log, boss = _world(3000.0, beyond=350.0, monkeypatch=monkeypatch)        # the boot: line = floor 912 + beyond 350 = 1262
    rt.torch_cache_returnable = lambda: None                                     # unreadable cache: counts 0 (conservative)
    ok, why = rt._phys_fits(2284.0)
    assert not ok and "returnable torch cache" not in why, why                   # 3000 - 2284 = 716 < 1262
    rt.torch_cache_returnable = lambda: 600.0
    ok, why = rt._phys_fits(2284.0)
    assert ok, why                                                               # 3000 + 600 - 2284 = 1316 >= 1262
    assert "+ returnable torch cache 600 MiB" in why, why


def test_k2_a_cache_that_raises_counts_zero_and_never_breaks_the_check(monkeypatch):
    rt, log, boss = _world(3000.0, beyond=350.0, monkeypatch=monkeypatch)

    def boom():
        raise RuntimeError("no stats on this card")

    rt.torch_cache_returnable = boom
    ok, why = rt._phys_fits(2284.0)                                              # must not raise
    assert not ok and "= 1262 MiB" in why, why                                   # the plain driver-free line decides: 716 < 1262


def test_k2_the_real_torch_read_without_a_cuda_context_counts_zero(monkeypatch):
    # the file's own header keeps CUDA_VISIBLE_DEVICES="" -- torch sees no card, nothing runs initialized: the real read (no seam) must give 0, never a device read
    rt, log, boss = _world(3000.0, beyond=350.0, monkeypatch=monkeypatch)        # NO ``torch_cache_returnable`` seam: the production branch reads through
    assert rt._torch_cache_returnable_mib() == 0.0, "without an initialized CUDA context the real torch read counts 0 (nothing to hand back)"
    ok, why = rt._phys_fits(2284.0)
    assert not ok and "+ returnable torch cache" not in why, why                 # 716 < 1262 on the plain driver-free, text byte-exact to the old one
