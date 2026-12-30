# SPDX-License-Identifier: Apache-2.0
"""formhp-ankerzone-1130 (431): the anchor / checkpoint ids' pinned host RAM follows the demand. Measured Z1E59 (30.11.): 11 232 MiB pinned at the
birth for 104 ids, the boot's peak used 75 of the 128 host ids; a 524k prefill pressed the host to 0 MiB available. No GPU: the CUDA driver is a fake."""

from __future__ import annotations

import inspect

import pytest
import torch

from flliper.srt import formhp_seats as FS
from flliper.srt import formhp_statecache as S
from flliper.srt.mem_cache.allocator.mamba import MambaSlotAllocator
from test_formhp_statecache_1029 import FakeDriver

MIB = 1 << 20
KIB = 1 << 10
G = 32 * KIB           # the fake driver's granule
SHAPE = (3, 64, 64)    # fp32: 48 KiB per slot and layer -- the 3 : 2 ratio of the real pool (3 MiB slots, 2 MiB granules)
SB = 48 * KIB
ENVS = (S.ENV_ANCHOR_ELASTIC, S.ENV_ANCHOR_GROUP, S.ENV_ANCHOR_BOOT, S.ENV_ANCHOR_HEADROOM)


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for k in ENVS:
        monkeypatch.delenv(k, raising=False)
    S._STATE.clear()
    S._DECLARED.clear()
    yield
    S._STATE.clear()
    S._DECLARED.clear()


def _born(monkeypatch, slots=62, hot=9, floor=3, track=12, layers=2, **kw):
    booked = []
    monkeypatch.setattr(S, "konto_host", lambda post, n, why: booked.append((post, int(n))))
    drv = FakeDriver(gran=G)
    t = S.born_temporal(layers, slots, SHAPE, torch.float32, "cuda:0", hot, driver=drv, as_tensor=drv.as_tensor, planned_granule=G,
                        zone_floor=floor, track_ids=track, **kw)
    return drv, t, booked


def _engaged(monkeypatch, **kw):
    drv, t, booked = _born(monkeypatch, **kw)
    ap = S._STATE["anchor"]["plan"]
    a = MambaSlotAllocator(61, "cpu")
    a.set_hot_limit(9)
    a.set_seat_lowest(True)
    S.declare_zones(a, 3, 9, 12, anchor=ap)
    a.set_cold_low_first(True)
    a.set_cold_grow(lambda n: S.anchor_grow(n, driver=drv, zero=lambda p, nb: None), S.anchor_headroom())
    S._STATE["allocator"] = a
    monkeypatch.setattr(S, "ANCHOR_GROW_HOLD_S", 0.0)   # (437) the hold after a GROW has its own test; the others give at once
    return drv, a, ap, booked


def test_the_plan_of_the_real_pool_is_13_groups_of_8_ids_and_two_at_the_birth():
    ap = S.anchor_plan(138, 9, 24, 3 * MIB, 2 * MIB, env={})
    assert (ap.first, ap.ids, ap.group, ap.groups, ap.boot, ap.cap) == (34, 104, 8, 13, 2, 137)
    assert ap.limit_for(2) == 49 and ap.limit_for(13) == 137 and ap.limit_for(99) == 137 and ap.limit_for(0) == 33
    assert ap.group * 36 * 3 == 864   # MiB per group of the 36-layer pool


def test_the_plan_is_none_when_off_without_the_seats_track_zone_or_off_the_granule():
    assert S.anchor_plan(138, 9, 24, 3 * MIB, 2 * MIB, env={S.ENV_ANCHOR_ELASTIC: "0"}) is None
    assert S.anchor_plan(138, 9, 0, 3 * MIB, 2 * MIB, env={}) is None          # no track zone: no lowest-first order
    assert S.anchor_plan(137, 9, 24, 3 * MIB, 2 * MIB, env={}) is None         # the pool's top is not on a granule
    assert S.anchor_plan(48, 9, 24, 3 * MIB, 2 * MIB, env={}) is None          # one group only: nothing to follow
    ap = S.anchor_plan(138, 9, 24, 3 * MIB, 2 * MIB, env={S.ENV_ANCHOR_GROUP: "3", S.ENV_ANCHOR_BOOT: "999"})
    assert ap.group == 4 and ap.groups == 26 and ap.boot == 26 and ap.first == 34   # the group is whole granules, the birth never above the zone


def test_the_birth_pins_only_the_first_groups_and_books_exactly_them(monkeypatch):
    drv, t, booked = _born(monkeypatch)
    zn = S.zone_state()["zones"]["anchor"]
    a = S._STATE["anchor"]
    assert zn["first"] == 22 and zn["ids"] == 40 and zn["mapped"] == [True, True, False, False, False] and zn["elastic"] and zn["kind"] == "host"
    per = 2 * 8 * SB
    assert a["group_bytes"] == per and a["plan"].boot == 2
    assert booked[-1] == ("gdn_statecache", a["host_fixed"] + 2 * per)
    lo = min(off for off, _ln in zn["pairs"][2])   # no page behind an id above the birth's groups, in any layer
    for call in drv.calls:
        if call[0] == "map":
            for g in (2, 3, 4):
                for off, ln in zn["pairs"][g]:
                    assert not (call[1] < off + ln and off < call[1] + call[2]), (call, g)
    assert lo > 0 and S.anchor_mapped_groups() == 2
    assert S.selftest_ids(S._STATE)[1:] == (23, 22, "")   # the self-test copies between pinned ids, never the pool's top


def test_off_is_the_old_birth_every_anchor_id_pinned(monkeypatch):
    monkeypatch.setenv(S.ENV_ANCHOR_ELASTIC, "0")
    _drv, _t, _b = _born(monkeypatch)
    assert "anchor" not in S.zone_state()["zones"] and S.anchor_state() is None
    assert S.selftest_ids(S._STATE)[1:3] == (61, 60)


def test_a_draw_pins_the_next_group_before_the_ids_run_out_and_never_hands_out_an_id_without_pages(monkeypatch):
    drv, a, ap, booked = _engaged(monkeypatch)
    assert a.zone_limit("anchor") == ap.limit_for(2) == 37
    got = []
    for _ in range(30):
        ids = a.alloc(1)
        assert ids is not None
        i = int(ids[0])
        assert 22 <= i <= ap.limit_for(S.anchor_mapped_groups()), (i, S.anchor_mapped_groups())
        got.append(i)
    assert len(set(got)) == 30 and S.anchor_mapped_groups() == 5 and S._STATE["anchor"]["grows"] == 3
    assert a.zone_limit("anchor") is None   # every group has its pages: the zone is whole
    assert booked[-1] == ("gdn_statecache", S._STATE["anchor"]["host_fixed"] + 5 * S._STATE["anchor"]["group_bytes"])
    assert max(got[:8]) <= 37   # the first draws stay inside the birth's groups (lowest ids first)


def test_free_top_groups_go_back_and_the_birth_s_groups_stay(monkeypatch):
    drv, a, ap, booked = _engaged(monkeypatch)
    held = [a.alloc(1) for _ in range(30)]
    for ids in held:
        a.free(ids)
    n0 = sum(1 for c in drv.calls if c[0] == "unmap")
    freed = S.anchor_shrink(9, cause="test", driver=drv, synchronize=lambda: None)
    assert freed == 3 * S._STATE["anchor"]["group_bytes"] and S.anchor_mapped_groups() == 2 and a.zone_limit("anchor") == 37
    assert sum(1 for c in drv.calls if c[0] == "unmap") - n0 == 3 * 2   # one range per layer and group
    assert booked[-1] == ("gdn_statecache", S._STATE["anchor"]["host_fixed"] + 2 * S._STATE["anchor"]["group_bytes"])
    for _ in range(20):   # and the zone grows again from there
        assert int(a.alloc(1)[0]) <= ap.limit_for(S.anchor_mapped_groups())


def test_a_group_a_live_state_holds_is_not_given_and_nothing_is_unmapped(monkeypatch):
    drv, a, ap, _b = _engaged(monkeypatch)
    held = [a.alloc(1) for _ in range(30)]
    top = [h for h in held if int(h[0]) > ap.limit_for(4)]
    assert top
    for h in held:
        if h is not top[0]:
            a.free(h)
    n0 = sum(1 for c in drv.calls if c[0] == "unmap")
    assert S.anchor_shrink(3, cause="test", driver=drv, synchronize=lambda: None) == 0
    assert S._STATE["anchor"]["stranded"] == 1 and S.anchor_mapped_groups() == 5 and sum(1 for c in drv.calls if c[0] == "unmap") == n0


def test_a_group_the_draws_need_is_kept(monkeypatch):
    drv, a, ap, _b = _engaged(monkeypatch)
    held = [a.alloc(1) for _ in range(12)]   # 3 groups pinned, 12 of 24 ids free: below headroom + one group after the give
    assert S.anchor_mapped_groups() == 3
    assert S.anchor_shrink(1, cause="test", driver=drv, synchronize=lambda: None) == 0 and S._STATE["anchor"]["kept"] == 1
    assert held


def test_the_host_konto_s_request_is_served_in_an_idle_tick_only(monkeypatch):
    drv, a, ap, _b = _engaged(monkeypatch)
    for ids in [a.alloc(1) for _ in range(30)]:
        a.free(ids)
    monkeypatch.setattr(S, "_driver", lambda: drv)
    monkeypatch.setattr(S, "_anchor_sync_all", lambda: None)
    assert S.anchor_host_give(1) == 0 and S.anchor_give_pending()
    monkeypatch.setattr(S, "_idle", lambda sched: False)
    S._anchor_serve_give(object())
    assert S.anchor_give_pending() and S.anchor_mapped_groups() == 5       # a round runs: the request stands
    monkeypatch.setattr(S, "_idle", lambda sched: True)
    S._anchor_serve_give(object())
    assert not S.anchor_give_pending() and S.anchor_mapped_groups() == 4   # 1 byte asked: one group
    S.anchor_shrink(9, cause="test", driver=drv, synchronize=lambda: None)
    assert S.anchor_host_give(1 << 30) == 0 and not S.anchor_give_pending()  # only the birth's groups are pinned: nothing to ask


def test_the_idle_poke_asks_once_per_backoff_while_the_host_is_short(monkeypatch):
    drv, a, ap, _b = _engaged(monkeypatch)
    for ids in [a.alloc(1) for _ in range(30)]:
        a.free(ids)
    from flliper.srt import formhp_host_konto as HK

    short = {"v": 0}
    monkeypatch.setattr(HK, "enabled", lambda: True)
    monkeypatch.setattr(HK, "konto", lambda: type("K", (), {"shortfall": lambda self, headroom_bytes=0: short["v"]})())
    assert S.anchor_idle_poke(now=100.0) is False
    short["v"] = 5 * MIB
    assert S.anchor_idle_poke(now=100.0) is True and S._STATE["anchor"]["give_req"] == 5 * MIB
    assert S.anchor_idle_poke(now=101.0) is False            # a request stands
    S._STATE["anchor"]["give_req"] = 0
    assert S.anchor_idle_poke(now=130.0) is False            # inside the backoff
    assert S.anchor_idle_poke(now=100.0 + S.ANCHOR_POKE_BACKOFF_S) is True


def test_a_failed_pin_is_named_counted_and_the_draw_goes_on(monkeypatch, caplog):
    drv, a, ap, _b = _engaged(monkeypatch)

    def no_pages(size, device, loc):
        raise S.StateCacheError("cuMemCreate(host NUMA 0, 786432) -> 2")

    drv.create = no_pages
    with caplog.at_level("ERROR"):
        got = [a.alloc(1) for _ in range(16)]
    assert all(g is not None for g in got) and S.anchor_mapped_groups() == 2 and S._STATE["anchor"]["failed"] >= 1
    assert "ANCHOR-ZONE GROW FAILED" in caplog.text
    assert int(a.alloc(1)[0]) <= 9   # the birth's ids are used up: a VRAM id, as before the zone when no host-RAM id is free -- never an id without pages


def test_the_seats_fallback_pins_every_group_before_the_ids_come_back(monkeypatch):
    drv, a, ap, _b = _engaged(monkeypatch)
    monkeypatch.setattr(S, "_driver", lambda: drv)
    monkeypatch.setattr(S, "_anchor_zero", lambda p, n: None)
    assert S.undeclare_zones() == 1
    assert S.anchor_mapped_groups() == 5 and a.zone_limit("anchor") is None


def test_the_boot_s_capture_window_leaves_the_elastic_zone_alone_and_the_quiet_state_hears_a_request():
    assert 'if zn.get("elastic"):' in inspect.getsource(FS.capture_window)
    from flliper.srt import formhp_hostmem as HM
    from flliper.srt import formhp_scheduler_hooks as SH

    assert "anchor_idle_poke" in inspect.getsource(HM._host_poke)
    assert '"anchor_zone_give"' in inspect.getsource(SH)


def test_the_seats_pair_checks_and_their_pinned_bytes_never_read_the_anchor_zone_as_a_seat_pair(monkeypatch):
    """The seat runtime asks 'is pair p mapped in every zone' with the SEAT pair index: the anchor zone's group p is no seat pair (its group 2 is unpinned
    after the birth -- seat pair 2 would look unmapped for ever), and its pinned groups are the post gdn_statecache, not gdn_statecache_track."""
    src = inspect.getsource(FS)
    assert src.count('for zn in _z["zones"].values() if not zn.get("elastic")') == 4
    assert 'for zn in _z["zones"].values())' not in src
    _born(monkeypatch)
    assert S.anchor_mapped_groups() == 2 and FS.track_pin_bytes() == 0   # the track zone is born unmapped: nothing of the seats is pinned


def test_437_a_group_pinned_moments_ago_is_not_given_back(monkeypatch):
    """Z1E65 GROW groups=4..4 GIVE groups=1 mib=864: pinned and released one second apart."""
    drv, a, ap, _b = _engaged(monkeypatch)
    monkeypatch.setattr(S, "ANCHOR_GROW_HOLD_S", 30.0)
    for ids in [a.alloc(1) for _ in range(30)]:
        a.free(ids)
    st = S._STATE["anchor"]
    st["grow_t"] = 1000.0
    assert S.anchor_shrink(9, cause="test", driver=drv, synchronize=lambda: None, now=1000.0 + S.ANCHOR_GROW_HOLD_S - 1) == 0
    assert st["held"] == 1 and S.anchor_mapped_groups() == 5
    assert S.anchor_shrink(9, cause="test", driver=drv, synchronize=lambda: None, now=1000.0 + S.ANCHOR_GROW_HOLD_S + 1) == 3 * st["group_bytes"]
    assert S.anchor_mapped_groups() == 2


# -- a tree's state that lies in a VRAM id goes back to host RAM (formhp_statecache.reclaim) ------------------------------------
def _states_in_vram(monkeypatch, n, drv, a):
    """``n`` states of the tree in VRAM ids, the REAL move (d_seat_compact.execute) over a pool of bytes. -> (sched, view)"""
    import types

    from flliper.srt.pdflip import d_seat_compact as C
    from test_formhp_statecache_1029 import OrderPool, OrderView

    slots = [int(a.alloc_hot(1)[0]) for _ in range(n)]
    pool = OrderPool([], 62)
    for s in slots:
        pool.mamba_cache.temporal[0, s] = float(s)
    cache = types.SimpleNamespace(req_to_token_pool=types.SimpleNamespace(mamba_pool=pool), _mamba_anchor_pool={}, evict=lambda params: pytest.fail("a conversation's state thrown away beside free host RAM"))
    view = OrderView(cache, [], [C.Anchor(node=f"n{s}", slot=s, pinned=False, backed=True) for s in slots])
    monkeypatch.setattr(C, "TreeView", lambda c: view)
    return types.SimpleNamespace(tree_cache=cache), view, pool, slots


def test_a_state_goes_back_to_a_place_that_has_pages(monkeypatch):
    drv, a, ap, _b = _engaged(monkeypatch)
    sched, view, pool, slots = _states_in_vram(monkeypatch, 2, drv, a)
    assert S.reclaim(sched, cause="test") == (2, 0) and S._STATE["reclaim_last"][4].startswith("VRAM ids")
    went = [int(view.values[f"n{s}"]) for s in slots]
    assert len(set(went)) == 2 and all(ap.first <= w <= ap.limit_for(1) for w in went), "the first group, as a draw does it: the top ones stay free and can go back"
    assert S.anchor_mapped_groups() == 2
    assert [float(pool.mamba_cache.temporal[0, w, 0]) for w in went] == [float(s) for s in slots]
    assert not bool(a.slot_used[slots].any()) and bool(a.slot_used[went].all())
    assert a._cold_lb == sum(1 for i in a.free_slots.tolist() if i > 9), "the next draw knows how many are left"


def test_with_no_such_place_left_the_next_group_is_pinned_and_no_state_is_thrown_away(monkeypatch):
    drv, a, ap, _b = _engaged(monkeypatch)
    a.set_cold_grow(None)
    held = [a.alloc(1) for _ in range(16)]                 # every place that has pages
    assert held and S.anchor_mapped_groups() == 2
    a.set_cold_grow(lambda n: S.anchor_grow(n, driver=drv, zero=lambda p, nb: None), 0)
    sched, view, _pool, slots = _states_in_vram(monkeypatch, 1, drv, a)
    assert S.reclaim(sched, cause="test") == (1, 0)
    assert S.anchor_mapped_groups() == 3 and ap.limit_for(2) < int(view.values[f"n{slots[0]}"]) <= ap.limit_for(3)


def test_no_state_goes_to_a_place_whose_pages_are_on_their_way_out(monkeypatch):
    drv, a, ap, _b = _engaged(monkeypatch)
    a.set_cold_grow(None)
    a.set_zone_limit(21, 21, "track")                      # the seats' own places in host RAM stand, and are about to go
    held = torch.arange(ap.first, ap.limit_for(2) + 1)
    assert a.claim_free_slots(held)
    sched, view, _pool, slots = _states_in_vram(monkeypatch, 1, drv, a)
    a.zone_pend({"track": (9, 21, 21)})
    out = []
    sched.tree_cache.evict = lambda params: out.append(params.mamba_num) or a.free(held[3:4]) or type("R", (), {"mamba_num_evicted": 1})()
    assert S.reclaim(sched, cause="test") == (1, 1) and out == [1]
    assert int(view.values[f"n{slots[0]}"]) == int(held[3])


def test_a_place_without_pages_is_nobody_s_and_no_state_is_looked_for_in_it(monkeypatch):
    """The seats' growth zone stands unmapped (three of nine VRAM ids have pages), three of the five groups in host RAM as well: the server believed six states lay in VRAM ids for good, and looked for them again and again."""
    import types

    drv, a, ap, _b = _engaged(monkeypatch)
    assert S.away_ids() == set(range(4, 10)) | set(range(10, 22)) | set(range(ap.limit_for(2) + 1, 62)) == set(a.zone_withheld_ids())
    st, runs = S._STATE, []
    st.update(counters={"cold_active": 0, "hot_alloc": 0, "probed": 0}, line_t=1e12, census=object(), census_t=1e12)
    free = lambda: (sum(1 for i in a.free_slots.tolist() if i <= 9), sum(1 for i in a.free_slots.tolist() if i > 9), 0.0)
    for name, val in (("_drain_probes", lambda: None), ("_census_side_active", lambda s: False), ("_census_read", lambda s: free()), ("anchor_ahead", lambda now=None: None)):
        monkeypatch.setattr(S, name, val, raising=False)
    monkeypatch.setattr(S, "reclaim", lambda sched, **kw: runs.append(kw["cause"]) or (0, 0))
    idle = types.SimpleNamespace(running_batch=None, chunked_req=None, cur_batch=None, last_batch=None, tree_cache=None)
    S.tick(idle, now=100.0)
    assert st["leak_est"] == 0 and runs == []
    held = a.alloc_hot(1)                                  # a state of the tree that lies in one
    S.tick(idle, now=110.0)
    assert st["leak_est"] == 1 and len(runs) == 1 and int(held[0]) <= 3
    from flliper.srt.mem_cache import mamba_evict_probe as P

    said = {}
    monkeypatch.setattr(P, "holder_text", lambda tree, **kw: said.update(kw) or "")
    st["census_vals"] = free()[:2]
    S.status_line(object(), idle)
    assert (said["hot_ids_used"], said["host_ids_used"]) == (1, 0)
