# SPDX-License-Identifier: Apache-2.0
"""anker-stall-3a-1104 F1 v2: the STATE-FINITE pair ring per pool -- settled (buffer, event) pairs are REUSED by the next
check (BEST FIT on the BASE buffer: a wide check never shrinks the ring to the narrowest view, review SOLL F1-a), and the
effect is NAMED (hit/miss counters + a rate-limited ring line, review SOLL F1-b). Host RAM is never refused: the cap bounds
only the freelist; misses allocate exactly as before; the ring is booked once per pool in the host ledger (shmem class).
CPU only: torch CPU tensors stand in for the device state, events are host doubles.

DANGER DIRECTION (bit loss): a pair borrowed while values were unread, or a base replaced by a narrow view, would poison or
shrink later checks. The tests pin: release AFTER reading, base capacity kept, two open checks never share a buffer, counts
exact per column. Mutants: release before reading, return the VIEW instead of the BASE, first-fit instead of best-fit on
the shrink case.
"""
from __future__ import annotations

import logging
import os
import threading
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt import formhp_plan as fp  # noqa: E402
from flliper.srt.mem_cache import state_finite as sf  # noqa: E402

L, ROWS = 6, 8


class Ev:
    def __init__(self, *a, **k):
        self.done = threading.Event()

    def record(self, *a):
        self.done.set()

    def query(self):
        return self.done.is_set()

    def synchronize(self):
        self.done.wait(5)


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.setattr(sf, "_event_factory", lambda: Ev)
    monkeypatch.setattr(sf, "_REG", {})
    monkeypatch.setattr(sf, "_SAID", {})
    monkeypatch.setattr(sf, "_OPS", {"checks": 0, "groups": 0, "hit": 0, "miss": 0})
    monkeypatch.delenv("FLLIPER_FORMHP_L3_STATE_FINITE", raising=False)
    monkeypatch.delenv(sf._RING_ENV, raising=False)
    monkeypatch.delenv(sf._GROUP_ENV, raising=False)


def _pool():
    arena = types.SimpleNamespace(slots=16)
    pool = types.SimpleNamespace(arena=arena, arena_slots=16)
    sf.register(arena, pool)
    return arena, pool


def _state():
    torch.manual_seed(7)
    return torch.randn(L, ROWS, 3, 4), torch.randn(L, ROWS, 5, 2)


def test_settled_pair_is_reused_and_base_capacity_never_shrinks():
    arena, pool = _pool()
    temporal, conv = _state()
    assert sf.check_before_d2h(pool, temporal, conv, torch.tensor([2]), torch.tensor([5]))
    assert sf.verdict(arena, 2) == (sf.FINITE, -1, 0)          # verdict settles: values READ, then the pair returns
    st = pool.__dict__["_finite_state"]
    assert len(st["pending"]) == 0 and len(st["free"]) == 1
    base = st["free"][0][0]
    cap0 = int(base.numel())
    assert sf.check_before_d2h(pool, temporal, conv, torch.tensor([3]), torch.tensor([6]))   # narrow next check
    assert sf.verdict(arena, 3) == (sf.FINITE, -1, 0)
    base2 = st["free"][0][0]
    assert int(base2.numel()) == cap0                          # SOLL F1-a: the BASE rides back, not the narrow view
    assert sf._OPS["hit"] >= 1 and sf._OPS["miss"] >= 1        # first borrow missed, the reuse hit -- both named (F1-b)


def test_bigger_check_after_small_ones_misses_then_widens_the_ring():
    arena, pool = _pool()
    temporal, conv = _state()
    assert sf.check_before_d2h(pool, temporal, conv, torch.tensor([2]), torch.tensor([5]))       # [L,1]
    sf.settle(pool)
    assert sf.check_before_d2h(pool, temporal, conv, torch.tensor([2, 3, 4]), torch.tensor([5, 6, 7]))  # [L,3]: no fit
    st = pool.__dict__["_finite_state"]
    assert len(st["pending"]) == 1
    assert sf.verdict(arena, 2) == (sf.FINITE, -1, 0) and sf.verdict(arena, 3) == (sf.FINITE, -1, 0)
    assert len(st["free"]) == 2 and max(int(b.numel()) for b, _e in st["free"]) == L * 3   # the wider base joins the ring
    assert sf._OPS["miss"] >= 2                                 # narrow-first and widen both missed (no fit yet)
    assert sf.check_before_d2h(pool, temporal, conv, torch.tensor([9]), torch.tensor([2]))  # narrow: best fit now fits
    assert sf.verdict(arena, 9) == (sf.FINITE, -1, 0)
    assert sf._OPS["hit"] >= 1                                  # reuse from the widened ring is named


def test_two_open_checks_never_share_a_buffer_and_columns_stay_exact():
    arena, pool = _pool()
    temporal, conv = _state()
    conv[3, 1, 4, 1] = float("nan")                            # row 1 bad; row 5 clean
    assert sf.check_before_d2h(pool, temporal, conv, torch.tensor([2]), torch.tensor([5]))
    assert sf.check_before_d2h(pool, temporal, conv, torch.tensor([7]), torch.tensor([1]))
    st = pool.__dict__["_finite_state"]
    assert len(st["pending"]) == 2 and len(st["free"]) == 0
    assert int(st["pending"][0][1].data_ptr()) != int(st["pending"][1][1].data_ptr())
    assert sf.verdict(arena, 2) == (sf.FINITE, -1, 0)          # merged-check exactness across two arming forms:
    assert sf.verdict(arena, 7) == (sf.NONFINITE, 3, 1)        # per-column sums, no bleed


def test_merged_check_equals_the_per_save_checks_on_the_same_rows():
    """The NaN gate must not pass anything: one merged check over both slots marks exactly the poisoned column."""
    arena_a, pool_a = _pool()
    temporal, conv = _state()
    conv[2, 3, 0, 0] = float("inf")
    sf.check_before_d2h(pool_a, temporal, conv, torch.tensor([2]), torch.tensor([2]))
    sf.check_before_d2h(pool_a, temporal, conv, torch.tensor([6]), torch.tensor([3]))
    assert sf.verdict(arena_a, 2) == (sf.FINITE, -1, 0)
    assert sf.verdict(arena_a, 6) == (sf.NONFINITE, 2, 1)
    arena_b, pool_b = _pool()
    assert sf.check_before_d2h(pool_b, temporal, conv, torch.tensor([2, 6]), torch.tensor([2, 3]))
    st = pool_b.__dict__["_finite_state"]
    assert len(st["pending"]) == 1                             # ONE merged entry, two columns
    assert sf.verdict(arena_b, 2) == sf.verdict(arena_a, 2)
    assert sf.verdict(arena_b, 6) == sf.verdict(arena_a, 6)


def test_ring_line_and_ops_are_deltas(caplog):
    caplog.set_level(logging.INFO, logger="flliper.srt.mem_cache.state_finite")
    arena, pool = _pool()
    temporal, conv = _state()
    c0, g0 = sf._OPS["checks"], sf._OPS["groups"]
    sf.check_before_d2h(pool, temporal, conv, torch.tensor([2]), torch.tensor([5]))
    sf.check_before_d2h(pool, temporal, conv, torch.tensor([7]), torch.tensor([1]))
    assert sf._OPS["checks"] - c0 == 2 and sf._OPS["groups"] - g0 >= 2
    lines = [r.getMessage() for r in caplog.records if "STATE-FINITE-RING checks=" in r.getMessage()]
    assert lines and "hit=" in lines[0] and "miss=" in lines[0]
    on = [r.getMessage() for r in caplog.records if "STATE-FINITE-RING ON" in r.getMessage()]
    assert len(on) == 1


def test_ring_ledger_price_exact_and_classed_shmem():
    gib = sf.ring_host_gib(ring=32, cols=8, layers=36)
    assert gib == 32 * 8 * 36 * 4 / (1 << 30)
    assert sf.ring_host_gib() == gib
    assert fp.ledger_class("state_finite_ring_gib") == "shmem"
