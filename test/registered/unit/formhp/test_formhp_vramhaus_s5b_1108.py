# SPDX-License-Identifier: Apache-2.0
"""formhp-vramhaus-1108 S5b-P: a 3080's emptied field tails as its stage pool (formhp_peer_rows), the acked ROWS record, the cascade bound.

(S5b-P agreed): no unmap -- the born arena is BAR1-exported into the 5090 (formhp_swap_direct); the tails stay mapped and PF2b's
stage allocates into them through a MemPool over a pluggable allocator. Conditions: (1) never beyond the lent tails, no fallback (an overflow is an OOM
inside the pool / a named refusal); (2) RETURN only with an empty pool, nothing waits; (3) an effect line. Pinned (CPU only):
  * the C allocator (compiled with gcc where present): first fit over the registered ranges, NULL on overflow (fails counted), live / peak, a reset only
    without live blocks;
  * the field-tail arithmetic from the born layout;
  * LEND: NACK when a live expert of the tier sits in a lent row; the tails registered; other tiers' cells untouched; no arena -> NACK;
  * RETURN: NACK while the pool holds tensors (never waits), applied once empty;
  * stage_pool: no lent rows -> StageRefused; with lent rows the pool's context;
  * host: the bound is set BEFORE a LEND goes out; a refused LEND lifts it and marks the card not lendable; an applied RETURN lifts it; pending = None;
  * the cascade's _cap of a peer tier follows the bound; the household lends on a peer only with a measured ceiling and an unrefused card;
  * the V100 peer knows KIND_ROWS (same constant; it NACKs its own tier, acks other tiers unchanged).
"""

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

import ctypes
import importlib.util
import os
import shutil
import sys
import types

import numpy as np
import pytest

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from flliper.srt import formhp_peer_rows as pr  # noqa: E402
from flliper.srt import formhp_vram_haus as vh  # noqa: E402
from flliper.srt.layers.moe import formhp_control as fc  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_cascade as sc  # noqa: E402

VRAMHAUS_ON = True
MIB = 1 << 20
T = 1   # tier of peer1


class _Layout:
    def __init__(self, fields):
        self.fields = fields


class _FakeLib:
    """The allocator's ctypes surface without a compiler (a dict of live blocks)."""

    def __init__(self):
        self.ranges, self.live_b = [], {}

    def fhpr_reset(self):
        if self.live_b:
            return 0
        self.ranges = []
        return 1

    def fhpr_add(self, b, n):
        self.ranges.append((b, n))
        return 1

    def fhpr_live(self):
        return sum(self.live_b.values())

    def fhpr_peak(self):
        return self.fhpr_live()

    def fhpr_fails(self):
        return 0

    def fhpr_total(self):
        return sum(n for _b, n in self.ranges)

    def fhpr_blocks(self):
        return len(self.live_b)


class _TierMap:
    def __init__(self, tier_of, slot_of):
        self._t = (np.asarray(tier_of), np.asarray(slot_of), None)

    def host_tables(self):
        return self._t


GEO = {0: (1 << 32, _Layout({"w13": (0, 100, 10), "w2": (4096, 50, 10)})), 1: (2 << 32, _Layout({"w13": (0, 100, 10)}))}


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_VRAMHAUS", "1")
    pr.reset_for_tests()
    vh.reset_for_tests()
    yield
    pr.reset_for_tests()
    vh.reset_for_tests()


def _tmap(slots_layer0=(0, 1, 2), slots_layer1=(0, 1)):
    tier_of = np.full((2, 16), 0)
    slot_of = np.full((2, 16), -1)
    for e, s in enumerate(slots_layer0):
        tier_of[0, e], slot_of[0, e] = T, s
    for e, s in enumerate(slots_layer1):
        tier_of[1, e], slot_of[1, e] = T, s
    return _TierMap(tier_of, slot_of)


def _cells(tier, rows):
    return pr.rows_cells(tier, rows)


# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_allocator_first_fit_overflow_null_and_reset_only_when_empty(tmp_path):
    if shutil.which("gcc") is None:
        pytest.skip("no gcc on this test host")
    path, how = pr.build_allocator(str(tmp_path))
    assert path is not None, how
    lib = pr._load(path)
    lib.fhpr_malloc.restype = ctypes.c_void_p
    lib.fhpr_malloc.argtypes = [ctypes.c_ssize_t, ctypes.c_int, ctypes.c_void_p]
    lib.fhpr_free.argtypes = [ctypes.c_void_p, ctypes.c_ssize_t, ctypes.c_int, ctypes.c_void_p]
    base = 1 << 30                                  # fake device addresses: the allocator only does arithmetic
    assert lib.fhpr_add(base, 4096) and lib.fhpr_add(base + (1 << 20), 8192)
    a = lib.fhpr_malloc(3000, 0, None)
    b = lib.fhpr_malloc(3000, 0, None)              # does not fit after a in range 1 -> range 2
    assert a == base and b == base + (1 << 20)
    c = lib.fhpr_malloc(9000, 0, None)              # larger than every range: NULL (condition 1: no fallback)
    assert c is None and lib.fhpr_fails() == 1
    assert lib.fhpr_live() == 2 * 3072 and lib.fhpr_peak() == 2 * 3072
    assert lib.fhpr_reset() == 0                    # live blocks: the ranges stay
    lib.fhpr_free(a, 3000, 0, None)
    lib.fhpr_free(b, 3000, 0, None)
    assert lib.fhpr_live() == 0 and lib.fhpr_reset() == 1 and lib.fhpr_total() == 0


def test_tail_ranges_from_the_born_layout():
    r = pr.tail_ranges(GEO, {0: 7, 1: 10})
    assert r == [(GEO[0][0] + 0 + 7 * 100, 3 * 100), (GEO[0][0] + 4096 + 7 * 50, 3 * 50)]   # layer 1 keeps all 10 rows: no tail


def test_dense_rows_stay_out_of_the_pool_and_travel_in_cell_word_four():
    """PF2b (08.11.): its dense views sit at the TOP of the tail (bump-allocated from the end, written by the 5090 over BAR1) -- the pool range per field is
    [rows_kept, slots - dense_rows)."""
    r = pr.tail_ranges(GEO, {0: (3, 2)})
    assert r == [(GEO[0][0] + 0 + 3 * 100, (10 - 2 - 3) * 100), (GEO[0][0] + 4096 + 3 * 50, (10 - 2 - 3) * 50)]
    c = pr.rows_cells(T, {0: 3}, {0: 2})
    assert c.tolist() == [[0, -1, T, 3, 2]]
    lib = _FakeLib()
    pr.register_geometry(GEO, T, lib=lib, path="/x.so")
    assert pr.apply(c, fc.ROWS_LEND, _tmap(), T).nack is None and pr._ST["lent"] == {0: (3, 2)} and lib.ranges == r


def test_lend_guards_live_experts_registers_tails_and_ignores_other_tiers():
    lib = _FakeLib()
    pr.register_geometry(GEO, T, lib=lib, path="/x.so")
    res = pr.apply(_cells(T, {0: 2}), fc.ROWS_LEND | 4, _tmap(), T)     # expert 2 lives in slot 2 >= 2 rows kept
    assert res.nack and "lives in slot 2" in res.nack and res.detail[:2] == (0, 2)
    res = pr.apply(_cells(T, {0: 3}), fc.ROWS_LEND | 8, _tmap(), T)
    assert res.nack is None and pr._ST["lent"] == {0: (3, 0)}
    assert lib.ranges == pr.tail_ranges(GEO, {0: 3})
    assert pr.apply(_cells(2, {0: 0}), fc.ROWS_LEND | 12, _tmap(), T).cells == 0   # peer2's cells: acked unchanged here


def test_no_arena_or_unknown_layer_is_a_nack():
    assert pr.apply(_cells(T, {0: 3}), fc.ROWS_LEND, _tmap(), T).nack.startswith("no stage pool")
    pr.register_geometry(GEO, T, lib=_FakeLib(), path="/x.so")
    assert "no born arena" in pr.apply(_cells(T, {5: 3}), fc.ROWS_LEND, _tmap(), T).nack


def test_return_refused_while_the_pool_holds_tensors_then_applied():
    lib = _FakeLib()
    pr.register_geometry(GEO, T, lib=lib, path="/x.so")
    assert pr.apply(_cells(T, {0: 3}), fc.ROWS_LEND, _tmap(), T).nack is None
    lib.live_b[123] = 5 * MIB                                            # a stage tensor still lives
    res = pr.apply(_cells(T, {0: 3}), fc.ROWS_RETURN, _tmap(), T, drop_pool=lambda: None)
    assert res.nack and "still holds 5 MiB" in res.nack and pr._ST["return_nacks"] == 1 and pr._ST["lent"] == {0: (3, 0)}
    lib.live_b.clear()
    res = pr.apply(_cells(T, {0: 3}), fc.ROWS_RETURN, _tmap(), T, drop_pool=lambda: None)
    assert res.nack is None and pr._ST["lent"] == {} and lib.ranges == []


def test_stage_pool_refuses_without_lent_rows_and_never_falls_back():
    with pytest.raises(pr.StageRefused):
        pr.stage_pool(mempool_factory=object, use_pool=lambda p: ("pool", p))
    pr.register_geometry(GEO, T, lib=_FakeLib(), path="/x.so")
    pr.apply(_cells(T, {0: 3}), fc.ROWS_LEND, _tmap(), T)
    sentinel = object()
    assert pr.stage_pool(mempool_factory=lambda: sentinel, use_pool=lambda p: ("pool", p)) == ("pool", sentinel)


# ---------------------------------------------------------------------------------------------------------------------------------------------
class _Ctl:
    def __init__(self, acked=True, nacks=()):
        self.sent, self._acked, self._nacks = [], acked, list(nacks)

    def preflight(self, n):
        return None

    def send(self, cells, fp, *, kind, job):
        self.sent.append((cells.copy(), kind, job))

    def verify(self, block=True):
        return self._acked

    def take_nacks(self, job):
        return list(self._nacks)


class _Drv:
    def __init__(self):
        self.calls = []

    def set_peer_row_bound(self, tier, rows):
        self.calls.append((tier, rows))


def test_host_sets_the_bound_before_the_lend_and_handles_the_outcome(monkeypatch):
    monkeypatch.setattr(fc, "tier_map_digest", lambda m, prefer_host=False: b"\0" * 8)   # (s4d P3: host_send digests prefer_host=True)
    ctl, drv = _Ctl(), _Drv()
    why, job = pr.host_send(ctl, object(), T, {0: 3}, pr.OP_LEND, driver=drv)
    assert why is None and drv.calls == [(T, {0: 3})] and ctl.sent[0][1] == fc.KIND_ROWS and job & 3 == pr.OP_LEND
    assert pr.host_result(_Ctl(acked=False), job, T, pr.OP_LEND, driver=drv) is None          # pending: never waits
    assert pr.host_result(_Ctl(nacks=[{"seat": 0, "expert": 7}]), job, T, pr.OP_LEND, driver=drv, card=1) is False      # pf2bfix2-1110: a live expert in the tail = THIS episode
    assert drv.calls[-1] == (T, None) and 1 not in pr.HOST_NOT_LENDABLE
    assert pr.host_result(_Ctl(nacks=[{"seat": 0, "expert": pr.NACK_NO_BACKEND}]), job, T, pr.OP_LEND, driver=drv, card=1) is False   # a permanent code bans the boot
    assert drv.calls[-1] == (T, None) and 1 in pr.HOST_NOT_LENDABLE
    drv2 = _Drv()
    assert pr.host_result(_Ctl(nacks=[{"seat": 0}]), job, T, pr.OP_RETURN, driver=drv2) is False and drv2.calls == []   # bound stays
    assert pr.host_result(_Ctl(), job, T, pr.OP_RETURN, driver=drv2) is True and drv2.calls == [(T, None)]


def test_cascade_cap_of_a_peer_tier_follows_the_bound():
    d = types.SimpleNamespace(_caps={(0, T): 12, (1, T): 12}, store=None, slot_bound=None)
    assert sc.CascadeSwapDriver._cap(d, 0, T) == 12
    sc.CascadeSwapDriver.set_peer_row_bound(d, T, {0: 7})
    assert sc.CascadeSwapDriver._cap(d, 0, T) == 7 and sc.CascadeSwapDriver._cap(d, 1, T) == 12 and d._spare_gen == 1
    sc.CascadeSwapDriver.set_peer_row_bound(d, T, None)
    assert sc.CascadeSwapDriver._cap(d, 0, T) == 12


def test_household_lends_on_a_peer_only_with_a_measured_ceiling_and_an_unrefused_card(monkeypatch):
    monkeypatch.setitem(sys.modules, "flliper.srt.formhp_peer_vram", types.SimpleNamespace(view=lambda c: {"free": 1500.0, "ret": 0.0}, nvml_free_mib=lambda c: 1500.0))   # roomoom-1110: the live NVML reading of the planning event
    monkeypatch.delitem(sys.modules, "flliper.srt.formhp_vram_ledger", raising=False)
    h = vh.get(1)
    assert h.snapshot.lend_ok
    g = h.pass_start(vh.Ask("pf2b-stage", 2000.0, min_mib=2000.0))
    assert not g.ok and "Decke" in g.reason                              # no ceiling measured by PF2b: nothing to lend
    h.measure(room_ceiling_mib=3000.0, slot_mib=0.0)
    g = h.pass_start(vh.Ask("pf2b-stage", 2000.0, min_mib=2000.0))
    assert g.ok and g.room_delta_mib == pytest.approx(2000.0 - (1500.0 - vh.PLAN_FREE_MIB))
    h.pass_end(False, why="test")
    pr.HOST_NOT_LENDABLE[1] = "refused"
    h = vh.get(1)
    assert not h.snapshot.lend_ok
    assert not h.pass_start(vh.Ask("pf2b-stage", 2000.0, min_mib=2000.0)).ok


def test_v100_peer_knows_kind_rows():
    spec = importlib.util.spec_from_file_location("formhp_v100_peer_s5b", os.path.join(os.path.dirname(fc.__file__), "formhp_v100_peer.py"))
    m = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = m
    spec.loader.exec_module(m)
    assert m.KIND_ROWS == fc.KIND_ROWS == 3 and m.kind_holds_rounds(m.KIND_ROWS) and fc.kind_holds_rounds(fc.KIND_ROWS)
