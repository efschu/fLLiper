# SPDX-License-Identifier: Apache-2.0
"""formhp-surplus-1109: the VRAM above the plan line goes to expert rows.

F3 (this block): the two sources of a card's unused VRAM that the plan itself created at boot are gone on this line --
  * the PF2b stage regions are NOT booked into the plan's expert space (episode-only lease, ``pf2b_regions_mib`` 0 on the host AND the peers),
  * the 3080 households are measured in the host mirror without a cold share (board-only share, ``FLLIPER_FORMHP_PEER_VRAM_BOARD`` default ON).
F1 / F2 blocks follow below. CPU only; one file, plain pytest, never -n.
"""

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

import pytest

from flliper.srt import formhp_pf2b_boot as B
from flliper.srt import formhp_plan as FP
from flliper.srt.layers.moe import formhp_peer_cold as FPC


@pytest.fixture(autouse=True)
def _defaults(monkeypatch):
    for k in ("FLLIPER_FORMHP_PF2B_EPISODE_REGIONS", "FLLIPER_FORMHP_PF2B_REGIONS_BOOK", "FLLIPER_FORMHP_PF2B_REGIONS",
              "FLLIPER_FORMHP_PF2B_DEVICE_SMOKE", "FLLIPER_FORMHP_PEER_VRAM_BOARD"):
        monkeypatch.delenv(k, raising=False)


# ---------------------------------------------------------------- F3
def test_f3_pf2b_boot_booking_is_zero_by_default_on_host_and_peer():
    assert B.episode_regions_on()
    assert FP.pf2b_regions_mib(True) == 0
    assert FP.pf2b_regions_mib(False) == 0


def test_f3_pf2b_boot_booking_returns_only_in_the_emergency_form(monkeypatch):
    """Mutant guard: the booking is not the default again -- only FLLIPER_FORMHP_PF2B_EPISODE_REGIONS=0 may bring the boot regions back."""
    monkeypatch.setenv("FLLIPER_FORMHP_PF2B_EPISODE_REGIONS", "0")
    assert not B.episode_regions_on()


def test_f3_3080_board_only_share_is_on_by_default(monkeypatch):
    assert FPC.vram_board_enabled()
    monkeypatch.setenv("FLLIPER_FORMHP_PEER_VRAM_BOARD", "0")
    assert not FPC.vram_board_enabled()


# ================================================================ F1 / F2: the arena's ceiling and the Hauptverteiler's event
import os
import random
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import torch

import test_formhp_kv_elastic_1026 as kt
from flliper.srt import formhp_kv_elastic as ke
from flliper.srt import formhp_vram_haus as VH
from flliper.srt import formhp_va_head as VAH
from flliper.srt.layers.moe.formhp_swaps import TierTables
from flliper.srt.layers.moe.formhp_tier_map import ExpertTierMap
from flliper.srt.pdflip import d_seat_vram as V

MIB = 1 << 20
H_, C_ = ke.TIER_HOST, ke.TIER_CPU
G = 100
RB = 100          # bytes of one row of the one elastic field per layer
BOOT, VA = 6, 3   # planned rows per layer / virtual rows behind them


def _arena(L=2, va=VA, rows=BOOT):
    spans = kt.FakeSpans()
    ar = ke.ArenaRows([ke._RowTensor(l, "w13", 0x1000 * (l + 1), V.RowTensorGeom(f"L{l}.w13", rows, rows + va, RB, (rows + va) * RB), True) for l in range(L)],
                      rows, G, spans)
    return ar, spans


class _Kv:
    def __init__(self):
        self.mapped_at = []

    def need(self, tokens, boot):
        return (tokens - boot) // 10

    def mapped(self, tokens):
        return tokens // 10

    def map(self, tokens):
        self.mapped_at.append(tokens)
        return 0


def _world(L=2, E=12, va=VA):
    tier = np.zeros((L, E), np.uint8)
    slot = np.full((L, E), -1, np.int16)
    row = np.full((L, E), -1, np.int32)
    store = kt.FakeStore(L, BOOT + va, 9)
    holder = {}
    for l in range(L):
        t, s, r, h = kt._layer(E)
        tier[l], slot[l], row[l] = t, s, r
        holder[l] = dict(h)
        for e in range(BOOT):
            store.put_host(l, e, e)
        for rr, e in [(0, 9), (1, 10), (2, 11)] + [(3 + e, e) for e in range(6)]:
            store.cpu[l][rr].v = float(e)
    live = ExpertTierMap(torch.from_numpy(tier.copy()), torch.from_numpy(slot.copy()), torch.from_numpy(row.copy()))
    mirror = TierTables(tier.copy(), slot.copy(), row.copy())
    arena, spans = _arena(L, va)
    heat = np.array([[9, 1, 8, 2, 7, 3, 0, 0, 0, 5, 6, 4]] * L, np.float64)
    pub, state = [], {"busy": None}
    ex = ke.HostKvElastic(live_map=live, mirror=mirror, heat=lambda: heat, store=store, publish=lambda cells: pub.append(np.array(cells)),
                          ready=lambda: state["busy"], arena=arena, kv=_Kv(), boot_tokens=1000, holder=holder, background=False)
    return types.SimpleNamespace(ex=ex, live=live, mirror=mirror, store=store, spans=spans, pub=pub, state=state, L=L, arena=arena, heat=heat)


# ---- F1: the arena -------------------------------------------------------------------------------------------------------------------------
def test_f1_arena_is_born_with_virtual_rows_the_plan_level_unchanged():
    ar, _sp = _arena()
    assert ar.slots_boot == BOOT and ar.rows_on == BOOT and ar.k_cap == BOOT == ar.k_top and ar.k_max == BOOT + VA
    assert ar.layer_rows == {0: BOOT, 1: BOOT} and ar.layer_va == {0: VA, 1: VA}
    assert ar.freed(BOOT) == 0 and ar.freed(BOOT - 2) == 2 * RB * 2          # the stage arithmetic at the plan level is the old one
    assert ar.rows_of(0, BOOT) == BOOT and ar.rows_of(0, BOOT + VA) == BOOT + VA and ar.rows_of(0, BOOT + 9) == BOOT + VA   # capped at the virtual rows
    assert ar.mapped(BOOT + VA) - ar.mapped(BOOT) == VA * RB * 2 and ar.level_bytes() == RB * 2
    # the tail is NOT in the plan of the boot level: the lattice keeps it unmapped
    from flliper.srt.formhp_kv_elastic import _alloc_spans

    plan = _alloc_spans(ar.tensors[0].geom.alloc_bytes, [(ar.tensors[0].geom, 0, 0, BOOT)], G)
    assert plan[-1][1] <= BOOT * RB


def test_f1_ceiling_stays_between_the_plan_and_the_virtual_rows_M1():
    ar, _sp = _arena()
    assert ar.set_k_cap(BOOT + 2) == BOOT + 2
    assert ar.set_k_cap(BOOT + 99) == BOOT + VA == ar.k_max            # never above the virtual rows (M1: k_cap over rows_va)
    assert ar.set_k_cap(0) == BOOT                                      # never below the plan
    assert ar.freed(BOOT) == 0


def test_f1_without_virtual_rows_nothing_changes_and_the_ceiling_cannot_move():
    ar, _sp = _arena(va=0)
    assert ar.k_max == BOOT and ar.set_k_cap(BOOT + 5) == BOOT and ar.level_bytes() == 0 and ar.layer_va == {0: 0, 1: 0}


def test_f1_a_layer_with_a_whole_field_cannot_grow_but_never_breaks_the_others():
    ar, _sp = _arena()
    ar.tensors.append(ke._RowTensor(1, "s2", 0x9000, V.RowTensorGeom("L1.s2", BOOT, BOOT + VA, 10, (BOOT + VA) * 10), False, "small"))
    ar2 = ke.ArenaRows(ar.tensors, BOOT, G, ar.spans)
    assert ar2.layer_va[1] == 0 and ar2.layer_va[0] == VA and ar2.rows_of(1, BOOT + VA) == BOOT and ar2.rows_of(0, BOOT + VA) == BOOT + VA


def test_f1_stage_arithmetic_pays_down_from_the_ceiling_and_the_bisection_equals_the_walk():
    ar, _sp = _arena(L=3)
    rng = random.Random(7)
    for cap in range(BOOT, BOOT + VA + 1):
        ar.set_k_cap(cap)
        assert ar.k_top == cap
        for need in [0] + [rng.randrange(1, 2000) for _ in range(30)]:
            got = ke.slots_for_stage(need, ar.freed, ar.k_top)
            walk = None if need > 0 else cap
            if need > 0:
                for k in range(cap, ke.MIN_HOST_SLOTS - 1, -1):
                    if ar.freed(k) >= need:
                        walk = k
                        break
            assert got == walk, (cap, need)
    ar.set_k_cap(BOOT + 2)
    assert ke.slots_for_stage(0, ar.freed, ar.k_top) == BOOT + 2        # no need: the arena stands at the ceiling
    assert ke.slots_for_stage(3 * RB, ar.freed, ar.k_top) == BOOT + 2 - 1   # one level of 3 layers x RB pays 3 RB


def test_f1_k_at_pays_the_plans_kv_top_booking_only_once_double_pay_removed():
    w = _world()
    ex = w.ex
    ex._k_cache.clear()
    k_double = ex.k_for(7000)                          # need = (7000 - 1000) // 10 = 600 B
    ex.plan_kv_top_bytes = 250
    ex._k_cache.clear()
    k_once = ex.k_for(7000)                            # the plan paid 250 B outside the arena: 350 B left for the arena
    ex.plan_kv_top_bytes = 10 ** 6
    ex._k_cache.clear()
    k_none = ex.k_for(7000)                            # the whole stage is the plan's: no row is demoted for it
    assert k_double == 3 and k_once > k_double and k_none == BOOT == ex.arena.slots_boot


# ---- F1: the executor ----------------------------------------------------------------------------------------------------------------------
def test_f1_grow_ceiling_maps_rows_above_the_boot_rows_and_the_hottest_cpu_experts_fill_them():
    w = _world()
    ex = w.ex
    ex.hold = lambda on: None
    lv_mib = ex.level_mib()
    mib, note = ex.grow_ceiling(0.5 * lv_mib)                    # half a level: nothing grows, named
    assert mib == 0.0 and "under one level" in note and ex.arena.k_cap == BOOT
    got, note = ex.grow_ceiling(2 * lv_mib)                       # two levels
    assert got > 0 and ex.arena.k_cap == BOOT + 2, note
    assert ex.k == BOOT + 2 and ex.arena.rows_on == BOOT + 2
    assert w.spans.calls[-1][1][-1][1] == (BOOT + 2) * RB          # rows [0, 8) have pages now
    landed = ex.land()
    assert landed is not None and landed.promoted == 4             # 2 new slots x 2 layers took the hottest CPU experts
    for l in range(w.L):
        hosts = sorted(np.nonzero(w.live.tier_of[l].numpy() == H_)[0].tolist())
        assert len(hosts) == BOOT + 2 and int(w.live.slot_of[l][w.live.tier_of[l] == H_].max()) < BOOT + 2
    assert ex.surplus["grows"] == 2 and ex.surplus["grown_mib"] > 0


def test_f1_grow_ceiling_is_refused_by_name_without_headroom_busy_map_or_less_than_a_level():
    w = _world(va=0)
    assert w.ex.grow_ceiling(10.0)[0] == 0.0 and "no virtual rows" in w.ex.grow_ceiling(10.0)[1]
    w = _world()
    w.ex._mapup = {"k_to": BOOT + 1}
    got, note = w.ex.grow_ceiling(w.ex.level_mib() * 2)
    assert got == 0.0 and "ElasticRefused" in note and w.ex.arena.k_cap == BOOT   # the ceiling did not move
    w = _world()
    w.state["busy"] = None
    w.ex.shrink = lambda tokens: (_ for _ in ()).throw(ke.ElasticRefused("the swap cascade is staging_down"))
    got, note = w.ex.grow_ceiling(w.ex.level_mib() * 2)
    assert got == 0.0 and "staging_down" in note and w.ex.arena.k_cap == BOOT and w.ex.surplus["refused"] == 1   # rolled back, counted, no retry loop


def test_f1_shrink_ceiling_demotes_the_grown_rows_back_through_the_grow_path():
    w = _world()
    ex = w.ex
    ex.grow_ceiling(2 * ex.level_mib())
    ex.land()
    assert ex.arena.k_cap == BOOT + 2 and ex.k == BOOT + 2
    got, note = ex.shrink_ceiling(ex.level_mib())
    assert got > 0 and ex.arena.k_cap == BOOT + 1 and ex.k == BOOT + 1, note
    assert ex.surplus["shrinks"] == 1
    nothing, note = _world().ex.shrink_ceiling(10.0)
    assert nothing == 0.0 and "nothing above it" in note


def test_f1_readguard_bound_rises_only_after_the_map_up_commit_M5():
    w = _world()
    seen = []
    w.arena.on_rows = lambda rows: seen.append(("bound", dict(rows)))
    orig = w.spans.set_spans
    w.spans.set_spans = lambda ptr, sp, now: (seen.append(("span", sp[-1][1])), orig(ptr, sp, now))[1]
    w.ex.grow_ceiling(w.ex.level_mib())
    kinds = [k for k, _ in seen]
    assert "span" in kinds and kinds.index("span") < max(i for i, k in enumerate(kinds) if k == "bound")
    first_bound_above = min(i for i, (k, v) in enumerate(seen) if k == "bound" and max(v.values()) > BOOT)
    assert max(i for i, k in enumerate(kinds) if k == "span") < first_bound_above     # every page mapped BEFORE a reader may route above the boot rows



# ---- the birth seam ------------------------------------------------------------------------------------------------------------------------
def test_f1_va_head_unmaps_the_tail_rows_at_birth_through_the_saver_and_is_fail_closed():
    rowb = 1 << 20

    class Spans(kt.FakeSpans):
        def info(self, ptr):
            return types.SimpleNamespace(size=12 * rowb)

    sp = Spans()
    t = torch.zeros(12, rowb, dtype=torch.uint8)     # [slots 9 + H 3, 1 MiB a row] = 12 MiB in one allocation
    assert VAH.unmap_tail(t, 3, spans=sp) is True
    _ptr, plan = sp.calls[-1]
    geom = V.RowTensorGeom("x", 9, 12, rowb, 12 * rowb)
    assert tuple(plan) == tuple(ke._alloc_spans(12 * rowb, [(geom, 0, 0, 9)], V.GRANULE_DEFAULT))   # the plan relattice builds; the tail's whole granules go back, its addresses stay
    assert plan[-1][1] <= V.align_up(9 * rowb, V.GRANULE_DEFAULT)
    n = len(sp.calls)
    assert VAH.unmap_tail(t, 0, spans=sp) is True and len(sp.calls) == n              # nothing to give: no call
    assert VAH.unmap_tail(t, 3, spans=kt.FakeSpans()) is False                        # an allocation the saver does not know: the tail stays (relattice re-plans it)

    class Rc(Spans):
        def set_spans(self, ptr, spans, now):
            return -7

    assert VAH.unmap_tail(t, 3, spans=Rc()) is False


def test_f1_va_head_rows_follow_the_plans_top_kv_booking_and_the_experts_a_layer_has():
    posts = types.SimpleNamespace(kv_top_booked_bytes=765 * MIB)
    geo = types.SimpleNamespace(bytes_of=lambda l: int(2.6 * MIB))
    boot = types.SimpleNamespace(plan=types.SimpleNamespace(posts=posts), inputs=types.SimpleNamespace(geometry=geo), num_layers=48, num_experts=512,
                                 slots_of=lambda role, layer=None: 100)
    h = VAH._plan_rows(boot, 3)
    assert h == -(-(765 + VAH.extra_mib()) * MIB // int(48 * int(2.6 * MIB))) and 1 <= h <= VAH.max_rows()
    boot.slots_of = lambda role, layer=None: 511
    assert VAH._plan_rows(boot, 3) == 1                                                # a layer cannot hold more experts than the model has


def test_f1_relattice_builds_the_lattice_from_the_modules_claim():
    assert ke._va_claim(types.SimpleNamespace(_formhp_va_rows=3), 12) == 3
    assert ke._va_claim(types.SimpleNamespace(_formhp_va_rows=12), 12) == 0           # a claim that eats the boot rows is no claim
    assert ke._va_claim(types.SimpleNamespace(), 12) == 0 and ke._va_claim(types.SimpleNamespace(_formhp_va_rows=-1), 12) == 0




# ================================================================ review fixes (Reviewer review 09.11.)
import concurrent.futures
import logging


class _InfoSpans(kt.FakeSpans):
    """``info`` answers like the saver for the START of an allocation of ``sizes[ptr]`` bytes."""

    def __init__(self, sizes):
        super().__init__()
        self.sizes = sizes

    def info(self, ptr):
        n = self.sizes.get(int(ptr))
        return None if n is None else V.AllocInfo(size=n, mapped=n, planned=n, active=True)


def _va_modules(rows=8, va=2, layers=2):
    mods, sizes = [], {}
    for l in range(layers):
        m = types.SimpleNamespace(
            w13_weight=torch.nn.Parameter(torch.arange(rows * 2048, dtype=torch.int32).view(rows, 2048) + l, requires_grad=False),
            w2_weight=torch.nn.Parameter(torch.arange(rows * 1024, dtype=torch.int32).view(rows, 1024) - l, requires_grad=False),
            w13_weight_scale=torch.nn.Parameter(torch.ones(rows, 8), requires_grad=False),
            w2_weight_scale=torch.nn.Parameter(torch.ones(rows, 8), requires_grad=False))
        m._formhp_va_rows = va
        mods.append(m)
        sizes[int(m.w13_weight.data_ptr())] = rows * 8192
    return mods, sizes


def test_review_r1_relattice_stages_writes_back_and_checks_only_the_boot_rows_never_the_unmapped_tail(monkeypatch):
    """The H tail rows have NO pages (create_weights unmapped them): a D2H copy, a write-back or the verify window over them is an MMU fault (rank dead). Every access of the re-map goes through
    the boot-rows view -- the staging buffer, the write-back and the verified windows are the PREFIX only."""
    mods, sizes = _va_modules(rows=8, va=2)
    tails = [m.w13_weight.data[6:].clone() for m in mods]
    seen = {"pin": [], "verify": []}
    orig_pin, orig_verify = ke._gated_pin_if, ke._verify_back

    def pin(cuda, fn, *a, **kw):
        seen["pin"].append(tuple(a[0]) if a and not isinstance(a[0], int) else a)
        return orig_pin(cuda, fn, *a, **kw)

    def verify(items):
        seen["verify"].extend((name, int(live.numel()), int(ref.numel())) for name, live, ref in items)
        return orig_verify(items)

    monkeypatch.setattr(ke, "_gated_pin_if", pin)
    monkeypatch.setattr(ke, "_verify_back", verify)
    spans = _InfoSpans(sizes)
    arena = ke.ArenaRows.relattice(list(enumerate(mods)), spans=spans, granule=4096)
    assert arena.slots_boot == 6      # the planned rows, not slots + H (the small fields stay whole: those layers cannot grow)
    boot_w13 = (6, 2048)
    assert boot_w13 in seen["pin"], seen["pin"]
    assert (8, 2048) not in seen["pin"] and (8, 1024) not in seen["pin"], "a staging buffer over the whole [slots + H] tensor reads the unmapped tail"
    assert all(live == ref and live <= 6 * 2048 * 4 for name, live, ref in seen["verify"] if "w13_weight of" in name), seen["verify"]
    for m, tail in zip(mods, tails):
        assert torch.equal(m.w13_weight.data[6:], tail), "the tail was written"


def test_review_r1_mutant_the_whole_tensor_instead_of_the_prefix_is_caught(monkeypatch):
    mods, sizes = _va_modules(rows=8, va=2)
    monkeypatch.setattr(ke._Cand, "tv", property(lambda self: self.t))      # the mutant: c.t instead of c.t[:c.rows]
    seen = []
    orig_pin = ke._gated_pin_if
    monkeypatch.setattr(ke, "_gated_pin_if", lambda cuda, fn, *a, **kw: (seen.append(tuple(a[0]) if a and not isinstance(a[0], int) else a), orig_pin(cuda, fn, *a, **kw))[1])
    ke.ArenaRows.relattice(list(enumerate(mods)), spans=_InfoSpans(sizes), granule=4096)
    assert (8, 2048) in seen            # exactly what the test above forbids: the mutant is red there


def test_review_r2a_unmap_tail_uses_the_relattice_plan_and_keeps_the_allocators_slack_mapped():
    rowb = 1 << 20
    size = 12 * rowb + 3 * rowb                   # the tensor + 3 MiB of allocator slack behind it

    class Spans(kt.FakeSpans):
        def info(self, ptr):
            return types.SimpleNamespace(size=size)

    sp = Spans()
    t = torch.zeros(12, rowb, dtype=torch.uint8)
    assert VAH.unmap_tail(t, 3, spans=sp) is True
    _p, plan = sp.calls[-1]
    geom = V.RowTensorGeom("x", 9, 12, rowb, size)
    assert tuple(plan) == tuple(ke._alloc_spans(size, [(geom, 0, 0, 9)], V.GRANULE_DEFAULT)), "not the plan relattice builds"
    covered = lambda a, b: any(lo <= a and b <= hi for lo, hi in plan)
    assert covered(12 * rowb, size), "the allocator's slack behind the tensor was unmapped (a later block of the caching allocator would fault)"
    assert not covered(10 * rowb, 12 * rowb), "the tail's whole granules stay mapped"


def test_review_r2b_one_gate_the_first_failed_tail_disarms_the_headroom_for_the_layers_still_to_come(monkeypatch, caplog):
    VAH.reset_for_tests()
    assert VAH.unmap_gate(types.SimpleNamespace(_formhp_va_rows=0), born=object(), moe_dev="cpu", skip_swizzled=False) is True     # no headroom: nothing to unmap
    L = types.SimpleNamespace(_formhp_va_rows=3)
    assert VAH.unmap_gate(L, born=None, moe_dev=None, skip_swizzled=True) is True
    assert VAH.unmap_gate(L, born=object(), moe_dev=None, skip_swizzled=True) is False
    assert VAH.unmap_gate(L, born=None, moe_dev="cpu", skip_swizzled=True) is False
    assert VAH.unmap_gate(L, born=None, moe_dev=None, skip_swizzled=False) is False

    class Boot:
        num_layers, num_experts = 48, 512
        plan = types.SimpleNamespace(posts=types.SimpleNamespace(kv_top_booked_bytes=765 * MIB))
        inputs = types.SimpleNamespace(geometry=types.SimpleNamespace(bytes_of=lambda l: int(2.6 * MIB)))

        @staticmethod
        def slots_of(role, layer=None):
            return 100

    import flliper.srt.formhp_construct as fc

    monkeypatch.setattr(fc, "get_process_boot", lambda: (Boot, "host"))
    monkeypatch.setattr(ke, "armed", lambda env=None: True)
    monkeypatch.setattr(ke, "host_process", lambda: True)
    monkeypatch.setattr(V, "tms", lambda: types.SimpleNamespace(available=True))
    VAH._ROWS_CACHE.clear()
    assert VAH.rows_for(5, None) > 0
    t = torch.zeros(12, 1 << 20, dtype=torch.uint8)

    class NoInfo(kt.FakeSpans):
        pass

    with caplog.at_level(logging.ERROR):
        assert VAH.unmap_module_tails(L, [t, t], 3, spans=NoInfo()) is False
    assert VAH.disarmed() and any("DISARMED" in r.getMessage() for r in caplog.records)
    VAH._ROWS_CACHE.clear()
    assert VAH.rows_for(6, None) == 0, "the layers built after the first failure must be born as booked"
    VAH.reset_for_tests()


def test_review_r2c_mapped_slots_of_a_whole_layer_stops_before_the_unmapped_tail(monkeypatch):
    from flliper.srt.layers.moe import formhp_exprec as XP

    VAH.reset_for_tests()
    w13 = types.SimpleNamespace(is_cuda=True, data_ptr=lambda: 0xABC000)
    block = types.SimpleNamespace(num_experts=102, w13=w13)
    ar, _sp = _arena()
    ex = types.SimpleNamespace(arena=ar)
    monkeypatch.setattr(ke, "installed", lambda: ex)
    assert XP.mapped_slots(block) == 102                       # no tail registered: whole, as before
    VAH._TAIL_BY_PTR[0xABC000] = 2
    assert XP.mapped_slots(block) == 100                        # the layer stays whole, its tail has no pages: a read past slot 100 is a fault
    VAH.reset_for_tests()


def test_review_r6_the_plans_kv_top_not_yet_used_is_held_back_from_the_surplus():
    w = _world()
    ex = w.ex
    ex.plan_kv_top_bytes = 250
    ex.tokens = 1000
    assert ex.kv_top_unmapped_bytes() == 250                    # below the top stage: the booked bytes are driver-free but spoken for
    ex.tokens = 2000
    assert ex.kv_top_unmapped_bytes() == 150
    ex.tokens = 7000
    assert ex.kv_top_unmapped_bytes() == 0
    ex.plan_kv_top_bytes = 0
    assert ex.kv_top_unmapped_bytes() == 0


def test_review_r7_a_ceiling_map_up_refused_on_the_map_thread_puts_the_ceiling_back_and_owes_no_room():
    w = _world()
    ex = w.ex
    ex.arena.set_k_cap(BOOT + 2)
    ch = ke.Change("shrink", ex.tokens, ex.tokens, ex.k, ex.k)
    ch.arena_mib = 5.0
    fut = concurrent.futures.Future()
    fut.set_result((V.ROOM_REFUSED_RC, 1.0, 1.0))
    ex._mapup = {"k_to": BOOT + 2, "tokens_to": ex.tokens, "fut": fut, "t_submit": 0.0, "ch": ch, "a0": 0, "pipe": None, "ceiling_from": BOOT}
    t0, owed0 = ex.transient, ex.room_owed
    assert ex.mapup_finish() is None
    assert ex.arena.k_cap == BOOT and ex.transient == t0 and ex.room_owed == owed0, "a phantom room was booked for rows nobody lent"
    assert ex.surplus["refused_on_map"] == 1
    # the give-back's own map-up (no ceiling mark) keeps the old rule: its rows stay lent and owed
    ch2 = ke.Change("shrink", ex.tokens, ex.tokens, ex.k, ex.k)
    ch2.arena_mib = 5.0
    fut2 = concurrent.futures.Future()
    fut2.set_result((V.ROOM_REFUSED_RC, 1.0, 1.0))
    ex._mapup = {"k_to": BOOT, "tokens_to": ex.tokens, "fut": fut2, "t_submit": 0.0, "ch": ch2, "a0": 0, "pipe": None}
    assert ex.mapup_finish() is None and ex.room_owed is True and ex.transient == t0 + 5 * MIB


def test_review_r7_grow_ceiling_marks_its_own_async_map_up():
    w = _world()
    ex = w.ex
    called = []

    def shrink(tokens):
        ex._mapup = {"k_to": BOOT + 1, "fut": None}
        called.append(tokens)

    ex.shrink = shrink
    got, note = ex.grow_ceiling(ex.level_mib() * 1.2)
    assert called and ex._mapup["ceiling_from"] == BOOT


def test_review_r8_a_committed_give_back_map_up_is_an_event_of_the_household(monkeypatch):
    w = _world()
    ex = w.ex
    seen = []
    import flliper.srt.formhp_vram_haus as vh

    monkeypatch.setattr(vh.BOSS, "surplus_event", lambda source, why="": seen.append(source), raising=False)
    ch = ke.Change("shrink", ex.tokens, ex.tokens, ex.k, ex.k)
    ch.arena_mib, ch.parts = 0.0, {}
    fut = concurrent.futures.Future()
    fut.set_result((0, 1.0, 1.0))
    ex._mapup = {"k_to": ex.k, "tokens_to": ex.tokens, "fut": fut, "t_submit": 0.0, "ch": ch, "a0": int(ex.arena.mapped(ex.k)), "pipe": None}
    ex.mapup_finish()
    assert seen == ["mapup-commit"]
    ex._mapup = {"k_to": ex.k, "tokens_to": ex.tokens, "fut": fut, "t_submit": 0.0, "ch": ch, "a0": int(ex.arena.mapped(ex.k)), "pipe": None}
    ex.mapup_finish(fill=False)           # a room grow takes these rows at once: no event between them
    assert seen == ["mapup-commit"]


def test_delta_a2_a_close_of_the_hand_back_is_the_event_a_commit_inside_an_open_return_is_not(monkeypatch):
    w = _world()
    ex = w.ex
    seen = []
    import flliper.srt.formhp_vram_haus as vh

    monkeypatch.setattr(vh.BOSS, "surplus_event", lambda source, why="": seen.append(source), raising=False)

    def commit():
        ch = ke.Change("shrink", ex.tokens, ex.tokens, ex.k, ex.k)
        ch.arena_mib, ch.parts = 0.0, {}
        fut = concurrent.futures.Future()
        fut.set_result((0, 1.0, 1.0))
        ex._mapup = {"k_to": ex.k, "tokens_to": ex.tokens, "fut": fut, "t_submit": 0.0, "ch": ch, "a0": int(ex.arena.mapped(ex.k)), "pipe": None}
        ex.mapup_finish()

    ex._handback = {"t0": 0.0, "t_end": 0.0}
    commit()
    assert seen == [], "the commit inside an open return fired the event: the gate would wait for a ceiling map-up as one of the return's stages"
    ex._handback = None
    ex._fill_job = {"x": 1}
    commit()
    assert seen == []
    ex._fill_job = None
    commit()
    assert seen == ["mapup-commit"]
    seen.clear()
    ex._handback_log_body = lambda t, **kw: {"ms": 1.0}
    assert ex._handback_log(0.0) == {"ms": 1.0} and seen == ["handback-closed"]
    seen.clear()
    ex._handback_log(0.0, interrupted="a new lend")
    assert seen == [], "an interrupted close is no end of the return"


def test_delta_a6_the_relattice_restore_does_not_map_the_birth_unmapped_tail():
    mods, sizes = _va_modules(rows=8, va=2, layers=1)

    class Spans(_InfoSpans):
        def set_spans(self, ptr, spans, now):
            self.calls.append((int(ptr), tuple(spans)))
            return -9 if len(self.calls) == 1 else 0   # the re-map is refused, the restore goes through

    sp = Spans(sizes)
    mods[0].w13_weight_scale = torch.nn.Parameter(torch.ones(8, 8), requires_grad=False)
    ke.ArenaRows.relattice(list(enumerate(mods)), spans=sp, granule=4096)
    ptr = int(mods[0].w13_weight.data_ptr())
    first, restore = [c for c in sp.calls if c[0] == ptr][:2]
    size = 8 * 8192
    assert restore[1][-1][1] < size, "the restore mapped the whole allocation, tail included"
    assert max(b for _a, b in restore[1]) <= 6 * 8192 + 4096


def test_delta_a7_a_whole_field_does_not_count_its_unmapped_tail_as_mapped():
    ar, _sp = _arena()
    t = ke._RowTensor(0, "s2", 0x9000, V.RowTensorGeom("L0.s2", BOOT, BOOT + VA, 10, (BOOT + VA) * 10), False, "small")
    ar2 = ke.ArenaRows(list(ar.tensors) + [t], BOOT, G, ar.spans)
    ar3 = ke.ArenaRows(list(ar.tensors), BOOT, G, ar.spans)
    assert ar2.mapped(BOOT) - ar3.mapped(BOOT) == BOOT * 10


def test_delta_r2c_rest_w13_tail_is_known_even_when_a_later_field_fails():
    VAH.reset_for_tests()
    t = torch.zeros(12, 1 << 20, dtype=torch.uint8)
    u = torch.zeros(12, 1 << 20, dtype=torch.uint8)

    class Spans(kt.FakeSpans):
        def info(self, ptr):
            return types.SimpleNamespace(size=12 * (1 << 20)) if int(ptr) == int(t.data_ptr()) else None

    assert VAH.unmap_module_tails(types.SimpleNamespace(), [t, u], 3, spans=Spans()) is False
    assert VAH.tail_rows_at(int(t.data_ptr())) == 3
    VAH.reset_for_tests()


# ---- delta 2 (Nachreview 10.11.): D1 nothing of the household's Python inside the serve (the decode RUN), D2 a blocked event is remembered once and delivered at the KV tick -------------
def _surplus_seen(monkeypatch):
    import flliper.srt.formhp_vram_haus as vh

    seen = []
    monkeypatch.setattr(vh.BOSS, "surplus_event", lambda source, why="": seen.append(source), raising=False)
    return seen


@pytest.mark.parametrize("serve", ["handback_serve", "handback_serve_nopause"])
def test_delta_d1_a_close_inside_the_serve_never_reaches_the_household_synchronously(monkeypatch, serve):
    """handback_serve = the RUN's pause boundary, handback_serve_nopause = beside the running RUN: the hand-back's close happens INSIDE them. The household's Python (measure, grow_ceiling, shrink,
    the map-up submit) must not hang on the decode RUN: the close only remembers (``_surplus_due``); the KV tick delivers it."""
    w = _world()
    ex = w.ex
    seen = _surplus_seen(monkeypatch)
    ex._handback_log_body = lambda t, **kw: {"ms": 1.0}
    inside = {}

    def body(*a, **kw):
        inside["flag"] = int(ex._in_serve)
        ex._handback_log(0.0)
        inside["seen_inside"] = list(seen)
        return "ok"

    setattr(ex, "_handback_serve_body" if serve == "handback_serve" else "_handback_serve_nopause_body", body)
    assert getattr(ex, serve)() == "ok"
    assert inside["flag"] == 1 and inside["seen_inside"] == [], "the household ran inside the serve (the decode RUN)"
    assert ex._in_serve == 0 and ex._surplus_due == "handback-closed"
    ex.surplus_deliver()
    assert seen == ["nachgeholt:handback-closed"] and ex._surplus_due is None
    ex.surplus_deliver()
    assert seen == ["nachgeholt:handback-closed"], "delivered more than once"
    ex._handback_log(0.0)                                # between the RUNs (the gate path): straight to the household
    assert seen[-1] == "handback-closed"


def test_delta_d1_the_serve_flag_survives_an_exception_and_nests(monkeypatch):
    w = _world()
    ex = w.ex

    def boom(*a, **kw):
        raise RuntimeError("x")

    ex._handback_serve_body = boom
    with pytest.raises(RuntimeError):
        ex.handback_serve()
    assert ex._in_serve == 0
    ex._in_serve = 1
    ex._handback_serve_body = lambda *a, **kw: None
    ex.handback_serve()
    assert ex._in_serve == 1


def test_delta_d2_an_event_that_meets_a_fill_is_remembered_and_the_end_of_the_blocker_delivers_it_exactly_once(monkeypatch):
    w = _world()
    ex = w.ex
    seen = _surplus_seen(monkeypatch)
    ex._fill_job = {"x": 1}
    ch = ke.Change("shrink", ex.tokens, ex.tokens, ex.k, ex.k)
    ch.arena_mib, ch.parts = 0.0, {}
    fut = concurrent.futures.Future()
    fut.set_result((0, 1.0, 1.0))
    ex._mapup = {"k_to": ex.k, "tokens_to": ex.tokens, "fut": fut, "t_submit": 0.0, "ch": ch, "a0": int(ex.arena.mapped(ex.k)), "pipe": None}
    ex.mapup_finish()
    assert seen == [] and ex._surplus_due == "mapup-commit", "the commit's event was dropped while the fill runs (idle, nobody asked again)"
    ex.surplus_deliver()
    assert seen == [], "delivered while the fill still runs"
    ex._fill_job = None                                  # the fill landed / stopped
    ex.surplus_deliver()
    assert seen == ["nachgeholt:mapup-commit"] and ex._surplus_due is None
    ex.surplus_deliver()
    assert seen == ["nachgeholt:mapup-commit"]


def test_delta_d2_the_kv_tick_delivers_right_after_the_fill_step_with_one_attribute_read():
    import inspect

    src = inspect.getsource(ke)
    i = src.index("ex.mapup_finish()  # formhp-roundside-B3b-1105 H6")
    j = src.index('_sdel = getattr(ex, "surplus_deliver", None)', i)
    assert 0 < j - i < 4000 and "fill_free()" in src[i:j], "the delivery is not in the KV tick after mapup_finish / fill_free"
    assert "_sdel()" in src[j:src.index("release_tick(ex)", j)], "the tick fetches surplus_deliver but never calls it"      # (qwen-1223: in front of it the tick asks whether a pass was let past)


# ================================================================ qwen-1224: two steps of the soft line on the REAL one, not on a stand-in with its functions (test_formhp_soft_line_1224)
def _above_the_plan_with_a_loan(lent_levels, held_levels=0):
    """The real HostKvElastic of a boot whose experts grew VA levels above the plan and lent ``lent_levels`` of what they have to a prompt's room; ``held_levels`` of the loan stay mapped for the pass pool
    (FORMHP-KVELASTIC ROOM-ALIAS: on the device nearly the whole loan)."""
    w = _world()
    lv = w.arena.level_bytes()
    w.ex._alias_budget_bytes = lambda: int(held_levels * lv)      # (the pass pool's own measure on the device)
    got, _why = w.ex.grow_ceiling(VA * lv / MIB)
    assert got > 0 and w.ex.k == w.arena.k_cap == BOOT + VA
    w.ex.set_transient(int(lent_levels * lv))
    assert w.ex.transient == lent_levels * lv and w.ex.k == BOOT + VA - lent_levels and w.arena.alias_held_bytes() == min(held_levels, lent_levels) * lv
    return w, lv


def _every_expert_stands_where_the_map_says(w):
    kt._host_bytes_match(w)
    for l in range(w.L):
        on = np.nonzero(w.live.tier_of[l].numpy() == H_)[0]
        slots = sorted(int(w.live.slot_of[l][e]) for e in on)
        assert len(set(slots)) == len(slots) and (not slots or slots[-1] < w.ex.k), (l, slots, w.ex.k)


@pytest.mark.parametrize("held", [0, 1])
@pytest.mark.parametrize("lent", [2, 3, 4])
@pytest.mark.parametrize("keep", [1, 2])
def test_a_loan_that_goes_back_can_leave_whole_levels_free_and_no_page_moves_for_it(lent, keep, held, monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_KV_ROOM_HOLD_S", "0")                             # (a room is given back at the earliest 10 s behind its lend: not waited for here)
    w, lv = _above_the_plan_with_a_loan(lent, held)
    before, spans, pub = w.ex.k, len(w.spans.calls), len(w.pub)
    assert w.ex.room_rows_mib() == pytest.approx(lent * lv / MIB)                       # what mapping the arena back would take
    kept = w.ex.keep_lent(keep)
    n = max(0, min(keep, lent - held - 1))                                              # (what is held for the pass pool has no pages to give, and something of the loan is always left to go back)
    assert kept == pytest.approx(n * lv / MIB) and w.arena.k_cap == BOOT + VA - n and w.ex.transient == (lent - n) * lv
    assert w.ex.k == before and len(w.spans.calls) == spans and len(w.pub) == pub       # no page moved, nobody was demoted, no table went out
    assert w.ex.room_rows_mib() == pytest.approx((lent - n) * lv / MIB)
    w.ex.set_transient(0)                                                               # the loan's end: the experts come back up to the lowered ceiling, not beyond
    assert w.ex.k == BOOT + VA - n and w.ex.room_rows_mib() == 0.0 and w.arena.alias_held_bytes() == 0
    _every_expert_stands_where_the_map_says(w)
    if n:
        back, _why = w.ex.grow_ceiling(n * lv / MIB)                                    # ... and later the household may give the levels to them again
        assert back > 0 and w.ex.k == BOOT + VA
        _every_expert_stands_where_the_map_says(w)


def test_nothing_is_kept_where_it_cannot_be(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_KV_ROOM_HOLD_S", "0")
    w, lv = _above_the_plan_with_a_loan(1)
    assert w.ex.keep_lent(1) == 0.0 and w.arena.k_cap == BOOT + VA and w.ex.transient == lv                             # one level lent: it goes back whole
    w = _world()                                                                                                       # at the plan's own ceiling nothing can come down
    w.ex._alias_budget_bytes = lambda: 0
    w.ex.set_transient(2 * w.arena.level_bytes())
    assert w.ex.keep_lent(1) == 0.0 and w.arena.k_cap == BOOT and w.ex.room_rows_mib() == pytest.approx(2 * w.arena.level_bytes() / MIB)
    w, _lv = _above_the_plan_with_a_loan(3)
    w.ex.mapup_busy = lambda: True                                                                                     # rows are on their way back
    assert w.ex.keep_lent(1) == 0.0 and w.arena.k_cap == BOOT + VA
    w, lv = _above_the_plan_with_a_loan(3, held_levels=3)                                                              # the whole loan is held for the pass pool: it goes back as it came
    assert w.ex.keep_lent(2) == 0.0 and w.arena.k_cap == BOOT + VA and w.ex.transient == 3 * lv
