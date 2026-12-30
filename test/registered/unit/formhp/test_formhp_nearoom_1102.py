# SPDX-License-Identifier: Apache-2.0
"""formhp-nearoom-1102: the 6 host NEAR-OOM lines of 230t (CUDA free at the peak 205/371/371/249/125/1 MiB).

Two causes, one booked wrongly, one never handed back:
 (1) a REFUSED chunk-room grow ("give 9803 MiB (was 0) ... -> ElasticRefused") was booked as a held lend of the ASKED amount, so the
     ledger's booked fell by ~9 GiB and its NEAR-OOM / UNBOOKED lines blamed a +10267 MiB room that never existed (true unbooked
     delta +852..+1056 MiB);
 (2) CHUNK-FIT counts the whole-free general allocator cache as available (free + cache - graph-private), a sum that stays constant
     while the allocator's reserved set creeps (+119 MiB steps, allocated flat): driver-free fell from 945 to 1 MiB with avail 1796
     MiB all along. Under the hard line + headroom the whole-free cache now goes back to the driver."""

from __future__ import annotations

import os
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest

from flliper.srt import formhp_chunk_fit as cf
from flliper.srt import formhp_kv_elastic as ke
from flliper.srt import formhp_vram_ledger as fvl
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

MIB = 1 << 20


class _Arena:
    slots_boot = 175

    def mapped(self, k):
        return int(k) * 127 * MIB


class _Ex:
    def __init__(self, transient_mib=0, refuse=True):
        self.transient = transient_mib * MIB
        self.k = 42
        self.arena = _Arena()
        self.room_owed = False
        self.sets = []
        self.refuse = refuse
        self.last_handback = None

    def set_transient(self, n):
        self.sets.append(int(n))
        if self.refuse and int(n) > self.transient:
            raise ke.ElasticRefused(f"no host slot count frees {int(n) // MIB} MiB beside the KV stage")
        self.transient = int(n)
        return types.SimpleNamespace(ms=100.0)

    def give_back_fit(self, want, budget):
        return max(int(want), int(self.transient) - max(0, int(budget)))


def _torch_stub(free_mib):
    cuda = types.SimpleNamespace(is_available=lambda: True, synchronize=lambda: None, empty_cache=lambda: None,
                                 mem_get_info=lambda *a, **k: (free_mib * MIB, 32111 * MIB), current_device=lambda: 0,
                                 current_stream=lambda: types.SimpleNamespace(cuda_stream=0))
    return types.SimpleNamespace(cuda=cuda, device=lambda *a, **k: None)


@pytest.fixture
def _ledger(monkeypatch):
    held = []
    monkeypatch.setattr(fvl, "hold", lambda name, mib, **kw: held.append((name, float(mib))))
    return held


def _rounds(fixed=394.0, per_tok=0.168, toks=(64, 64, 200, 500, 900, 1500, 2500, 4000, 9000, 16384)):
    return [(t, fixed + per_tok * t) for t in toks]


def _fit(monkeypatch, ex, avail_mib=146):
    monkeypatch.setattr(cf, "PREFILL_ROUNDS", _rounds())
    monkeypatch.setattr(cf, "room_min_saved_chunks", lambda: 2)
    monkeypatch.setattr(ke, "installed", lambda: ex)
    f = cf.ChunkFit(16384, 64)
    f._avail = avail_mib * MIB
    return f


def test_a_refused_grow_books_the_unchanged_room_not_the_asked_amount(monkeypatch, _ledger):
    ex = _Ex(transient_mib=0, refuse=True)
    f = _fit(monkeypatch, ex)
    f.room(64, 34635, decode_live=True, long_queued=False)
    assert ex.sets, "the grow was asked for"
    assert _ledger, "the room is booked"
    assert all(mib == 0.0 for name, mib in _ledger), _ledger  # 230t: 9803 (the asked amount) was booked here


def test_a_landed_grow_books_what_it_took(monkeypatch, _ledger):
    ex = _Ex(transient_mib=0, refuse=False)
    f = _fit(monkeypatch, ex)
    f.room(64, 34635, decode_live=True, long_queued=False)
    assert ex.transient > 0 and _ledger[-1][1] == pytest.approx(ex.transient / MIB)


def test_a_partial_grow_after_a_refusal_books_the_partial_room(monkeypatch, _ledger):
    class Partial(_Ex):
        def set_transient(self, n):
            self.sets.append(int(n))
            if int(n) > 600 * MIB:
                raise ke.ElasticRefused("no host slot count frees more beside the KV stage")
            self.transient = int(n)
            return types.SimpleNamespace(ms=100.0)

    ex = Partial()
    f = _fit(monkeypatch, ex)
    f.room(64, 34635, decode_live=True, long_queued=False)
    assert 0 < ex.transient <= 600 * MIB and _ledger[-1][1] == pytest.approx(ex.transient / MIB)


# ---------------------------------------------------------------------------------------------------------------------------
# cache trim
# ---------------------------------------------------------------------------------------------------------------------------
class _Cuda:
    def __init__(self, free_mib, reserved_mib, allocated_mib, returns_mib):
        self.free, self.reserved, self.allocated = free_mib * MIB, reserved_mib * MIB, allocated_mib * MIB
        self.returns = returns_mib * MIB
        self.empties = 0

    def empty_cache(self):
        self.empties += 1
        self.free += self.returns
        self.reserved -= self.returns

    def mem_get_info(self):
        return self.free, 32111 * MIB

    def memory_reserved(self):
        return self.reserved

    def memory_allocated(self):
        return self.allocated


def _t(cuda):
    return types.SimpleNamespace(cuda=cuda)


@pytest.fixture(autouse=True)
def _trim_state(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_CHUNK_CACHE_TRIM", raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_CHUNK_CACHE_TRIM_HEADROOM_MIB", raising=False)
    monkeypatch.setitem(cf.CACHE_TRIM, "t", -1e9)
    monkeypatch.setitem(cf.CACHE_TRIM, "n", 0)
    monkeypatch.setitem(cf.CACHE_TRIM, "mib", 0)


def test_the_230t_state_hands_the_whole_free_cache_back():
    """Free 1 MiB, reserved 42676, allocated 39110 (cache 3566), graph-private 968 -> the rest is returnable"""
    cu = _Cuda(free_mib=1, reserved_mib=42676, allocated_mib=39110, returns_mib=2500)
    free, cache = cf.trim_general_cache(_t(cu), 1 * MIB, 3566 * MIB, 2500 * MIB, now=100.0)
    assert cu.empties == 1 and free == (1 + 2500) * MIB and cache == (3566 - 2500) * MIB
    assert cf.CACHE_TRIM["n"] == 1 and cf.CACHE_TRIM["mib"] == 2500


def test_no_trim_while_a_kernel_on_the_card_waits_for_a_word_of_ours(monkeypatch):
    """It would wait for that kernel. The period does not begin with it: the next one who asks may trim."""
    from flliper.srt import formhp_blocking_sync as BS

    cu = _Cuda(free_mib=1, reserved_mib=42676, allocated_mib=39110, returns_mib=2500)
    monkeypatch.setattr(BS, "OWED_WAIT_S", 0.01)
    BS.owe(lambda: False)
    try:
        assert cf.trim_general_cache(_t(cu), 1 * MIB, 3566 * MIB, 2500 * MIB, now=100.0) == (1 * MIB, 3566 * MIB) and cu.empties == 0
    finally:
        BS.owe(None)
    assert cf.trim_general_cache(_t(cu), 1 * MIB, 3566 * MIB, 2500 * MIB, now=100.1)[0] == 2501 * MIB and cu.empties == 1


def test_no_trim_while_free_is_above_the_line_or_little_is_returnable_or_inside_the_period():
    cu = _Cuda(3000, 42000, 39110, 2000)
    assert cf.trim_general_cache(_t(cu), 3000 * MIB, 2890 * MIB, 2000 * MIB, now=1.0)[0] == 3000 * MIB  # above 912 MiB
    assert cf.trim_general_cache(_t(cu), 500 * MIB, 2890 * MIB, 100 * MIB, now=1.0)[0] == 500 * MIB  # < 256 MiB returnable
    assert cu.empties == 0
    cu2 = _Cuda(500, 42000, 39110, 2000)
    cf.trim_general_cache(_t(cu2), 500 * MIB, 2890 * MIB, 2000 * MIB, now=10.0)
    cf.trim_general_cache(_t(cu2), 500 * MIB, 2890 * MIB, 2000 * MIB, now=12.0)  # 2 s later: the period (5 s) holds
    assert cu2.empties == 1


def test_the_line_is_near_oom_plus_user_reserve_plus_headroom(monkeypatch):
    assert cf.cache_trim_line_bytes() == (400 + 512) * MIB + cf.user_reserve_bytes()
    monkeypatch.setenv("FLLIPER_FORMHP_CHUNK_CACHE_TRIM_HEADROOM_MIB", "1024")
    assert cf.cache_trim_line_bytes() == (400 + 1024) * MIB + cf.user_reserve_bytes()


def test_switch_off_and_a_failing_empty_cache(monkeypatch):
    cu = _Cuda(200, 42000, 39110, 2000)
    monkeypatch.setenv("FLLIPER_FORMHP_CHUNK_CACHE_TRIM", "0")
    assert cf.trim_general_cache(_t(cu), 200 * MIB, 2890 * MIB, 2000 * MIB, now=1.0) == (200 * MIB, 2890 * MIB)
    monkeypatch.delenv("FLLIPER_FORMHP_CHUNK_CACHE_TRIM")

    def boom():
        raise RuntimeError("driver")

    cu.empty_cache = boom
    assert cf.trim_general_cache(_t(cu), 200 * MIB, 2890 * MIB, 2000 * MIB, now=1.0) == (200 * MIB, 2890 * MIB)


def test_no_trim_while_a_side_read_runs(monkeypatch):
    from flliper.srt import formhp_pdconc as pdc

    monkeypatch.setattr(pdc, "side_read_active", lambda: True)
    cu = _Cuda(100, 42000, 39110, 2000)
    assert cf.trim_general_cache(_t(cu), 100 * MIB, 2890 * MIB, 2000 * MIB, now=1.0) == (100 * MIB, 2890 * MIB)
    assert cu.empties == 0 and cf.CACHE_TRIM["skipped_side"] == 1


def test_the_switches_default_on():
    from flliper.srt.environ import envs

    assert envs.FLLIPER_FORMHP_CHUNK_CACHE_TRIM.get() is True
    assert envs.FLLIPER_FORMHP_CHUNK_CACHE_TRIM_HEADROOM_MIB.get() == 512
