# SPDX-License-Identifier: Apache-2.0
"""formhp-pf2b-runner-1108 REAL_RUNNER step 3: the PF2b regions opened once at boot (formhp_pf2b_boot).

Pinned (CPU, fakes for the collective opener):
  * the capacity plan holds every route of real five-stage plans (the planner's 64k cut, a three-segment card, width 4096) -- fits() None;
    a plan beyond the capacity (width 16384, too many GDN layers on one card) is a named refusal;
  * every edge lands in a rank with a region; req / part equal plan_regions' all-sender sizes;
  * open_regions opens one region per kind in a fixed order; a region that does not open closes the ones before (all-or-nothing);
  * view(): the receiver's own bytes ("dst"), the writer's mapping of the peer ("src"), the wrong side raises, external windows without a
    provider are ExternalViewMissing, with one they come from it; credit routes per segment;
  * boot_open: switch off -> nothing opened, named; a failure never raises; held AS each external card with a BDF; the household gets the
    sizes as the owner "pf2b-regions" (host only).
"""

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

import types

import pytest
import torch


@pytest.fixture(autouse=True)
def _boot_regions_form(monkeypatch):
    # 09.11.: the default is PF2b episode-only (nothing opened at boot, test_formhp_pfwidth_fa_1109); this file pins the boot-region form
    # (FLLIPER_FORMHP_PF2B_EPISODE_REGIONS=0, the emergency switch)
    monkeypatch.setenv("FLLIPER_FORMHP_PF2B_EPISODE_REGIONS", "0")

from flliper.srt import formhp_pf2b_boot as B
from flliper.srt import formhp_pf2b_program as P
from flliper.srt import formhp_pf2b_regions as G
from flliper.srt.layers.moe.formhp_exchange import FormhpExchangeGeometry
from flliper.srt.layers.moe.formhp_exchange_multi import MultiSenderGeometry

RANKS = P.RANKS


def _base(peers=(1, 2, 3, 4)):
    return FormhpExchangeGeometry(host_rank=0, peers=peers, hidden_size=2560, top_k=10, dtype_bytes=2, max_decode_rows=8,
                                  prefill_sub_chunk_rows=2048, buffer_depth=2, layers_per_round=48, window_bytes=256 << 20,
                                  prefill_partial_bytes=2, decode_partial_bytes=2, partial_slot_bytes=2)


def _specs(**kw):
    ms_all = MultiSenderGeometry(base=_base(), senders=(0, 1, 2, 3, 4))
    return B.capacity_specs(ms_all, 3, cap=B.Capacity(**kw))


def setup_function(_f):
    B.reset_for_tests()


@pytest.mark.parametrize("segs,W", [
    ([("v100b", 0, 3), ("3080a", 3, 15), ("5090", 15, 36), ("v100a", 36, 37), ("3080b", 37, 48)], 2048),
    ([("v100b", 0, 3), ("5090", 3, 28), ("v100a", 28, 31), ("3080a", 31, 40), ("3080b", 40, 48)], 4096),
    ([("3080a", 0, 4), ("5090", 4, 8), ("3080a", 8, 12), ("5090", 12, 30), ("3080a", 30, 34), ("3080b", 34, 48)], 4096),
])
def test_capacity_holds_real_plans(segs, W):
    specs = _specs()
    senders = tuple(sorted({RANKS[c] for c, _a, _b in segs}))
    ms = MultiSenderGeometry(base=_base(), senders=senders)
    plan = G.plan_regions(ms, segs, P.HandoffLayout(width=W), ranks=RANKS, tp_world=3, kv_rows=W, kv_depth=4, requests=2)
    assert B.fits(plan, specs) is None
    for k, s in specs.items():
        for a, b in s.edges:
            assert s.sizes[b] > 0, (k, a, b)


def test_req_part_equal_the_all_sender_plan_and_refusals_are_named():
    specs = _specs()
    ms_all = MultiSenderGeometry(base=_base(), senders=(0, 1, 2, 3, 4))
    ref = G.plan_regions(ms_all, [("5090", 0, 48)], P.HandoffLayout(width=4096), ranks=RANKS, tp_world=3)
    assert specs["req"].sizes == ref.regions["req"].sizes and specs["part"].sizes == ref.regions["part"].sizes
    segs = [("5090", 0, 20), ("3080a", 20, 48)]
    ms = MultiSenderGeometry(base=_base(), senders=(0, 1))
    wide = G.plan_regions(ms, segs, P.HandoffLayout(width=16384), ranks=RANKS, tp_world=3, kv_rows=16384)
    why = B.fits(wide, specs)
    assert why is not None and ("beyond the boot region" in why or "the plan needs" in why)
    deep = G.plan_regions(ms, [("5090", 0, 8), ("3080a", 8, 48)], P.HandoffLayout(width=2048), ranks=RANKS, tp_world=3, kv_rows=2048,
                          requests=2)
    assert B.fits(deep, specs) is not None                     # 30 GDN layers on the 3080 > max_stage_gdn 18 (+ the KV_IN rings' slack)
    assert B.fits(deep, _specs(max_stage_gdn=30)) is None
    assert "mib_per_rank=" in B.specs_line(specs)


class _Reg:
    def __init__(self, name, sizes, rank, peers_t):
        self.name, self.sizes, self.rank = name, sizes, rank
        self.tensor = torch.zeros(sizes[rank], dtype=torch.uint8) if sizes[rank] else None
        self.peers = peers_t
        self.closed = False

    def close(self):
        self.closed = True


def _world_regions(specs):
    """Three ranks' fake regions; peers[dst] = the dst's own tensor (a test fake view)."""
    own = {r: {} for r in range(3)}
    for k, s in specs.items():
        for r in range(3):
            own[r][k] = torch.zeros(s.sizes[r], dtype=torch.uint8) if s.sizes[r] else None
    regs = {}
    for r in range(3):
        regs[r] = {}
        for k, s in specs.items():
            reg = _Reg(s.name, s.sizes, r, {b: own[b][k] for a, b in s.edges if a == r})
            reg.tensor = own[r][k]
            regs[r][k] = reg
    return regs


def test_open_regions_all_or_nothing():
    specs = _specs()
    opened = []

    def opener(cg, dev, sizes, edges, *, name, group, report):
        if name == G.REGION["kv"]:
            report.update(stage="bind", reason="no BAR1")
            return None
        r = _Reg(name, sizes, 0, {})
        opened.append(r)
        return r

    bw, why = B.open_regions(None, None, specs, rank=0, tp_world=3, opener=opener)
    assert bw is None and "formhp-pf2b-kv: bind: no BAR1" in why
    assert [r.name for r in opened] == [G.REGION["req"], G.REGION["part"], G.REGION["hand"]] and all(r.closed for r in opened)
    bw, why = B.open_regions(None, None, specs, rank=0, tp_world=3, opener=lambda *a, **k: _Reg(k["name"], a[2], 0, {}))
    assert why == "" and sorted(bw.regions) == ["aux", "credit", "hand", "kv", "part", "req", "state"]


def test_views_dst_src_external_and_credit():
    specs = _specs()
    regs = _world_regions(specs)
    bw = {r: B.BootWindows(rank=r, tp_world=3, specs=specs, regions=regs[r]) for r in range(3)}
    segs = [("5090", 0, 20), ("3080a", 20, 30), ("v100a", 30, 33), ("3080b", 33, 48)]
    ms = MultiSenderGeometry(base=_base(), senders=(0, 1, 2, 3))
    plan = G.plan_regions(ms, segs, P.HandoffLayout(width=1024), ranks=RANKS, tp_world=3, kv_rows=1024)
    rt = plan.route("hand", 0, 1, 1)
    w = bw[0].view(rt, "src")
    w[:4] = 7
    assert int(bw[1].view(rt, "dst")[0]) == 7 and w.numel() == rt.nbytes      # the writer's view IS the receiver's bytes
    assert int(bw[0].view(rt, "dst")[0]) == 7                                  # either spelling: the rank's end decides
    with pytest.raises(ValueError, match="is not the"):
        bw[2].view(rt, "dst")                                                   # neither end of the route
    # S5a (Ein Code): the V100 is a region owner -- no external window, no provider (register_external / ExternalViewMissing are gone)
    assert not hasattr(B, "ExternalViewMissing") and not hasattr(bw[1], "register_external") and not hasattr(bw[1], "externals")
    plan5 = G.plan_regions(ms, segs, P.HandoffLayout(width=1024), ranks=RANKS, tp_world=3, kv_rows=1024, owners=(0, 1, 2, 3))
    ext = plan5.route("hand", 1, 3, 2)                                          # 3080a -> V100a: a part of the V100's own region
    assert ext.region == G.REGION["hand"] and ext.framed
    asv = plan5.route("hand", 3, 2, 3)                                          # V100a -> 3080b: 3080b's region, a plain region route
    assert asv.region == G.REGION["hand"] and bw[2].view(asv, "dst").numel() == asv.nbytes
    cr = B.credit_route_of(0, 1, 1, 3)                                          # 3080a credits the 5090's hand-off of segment 1
    assert (cr.src, cr.dst, cr.offset, cr.region) == (1, 0, B.CREDIT_STRIDE, B.CREDIT_REGION)
    bw[1].view(cr, "src")[:4] = 9
    assert int(bw[0].view(cr, "dst")[0]) == 9
    assert B.credit_route_of(1, 3, 2, 5).region == B.CREDIT_REGION              # S5a: a V100 owner has a credit part like every owner (world 5)
    assert B.credit_route_of(3, 2, 3, 5).region == B.CREDIT_REGION and B.credit_route_of(3, 2, 3, 5).dst == 3
    with pytest.raises(ValueError, match="outside the 3-rank world"):
        B.credit_route_of(3, 2, 3, 3)                                           # a rank outside the episode's world has no credit part


def test_boot_open_switch_failure_hold_and_household(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_PF2B_EPISODE_REGIONS", "0")   # the boot regions of the emergency switch (default: per episode)
    g = types.SimpleNamespace(cpu_group=None, unique_name="tp")
    monkeypatch.setenv("FLLIPER_FORMHP_PF2B_REGIONS", "0")
    assert B.boot_open(g, None, _base(), rank=0, tp_world=3) is None and "=0" in B.why_not()
    monkeypatch.delenv("FLLIPER_FORMHP_PF2B_REGIONS")
    assert B.boot_open(g, None, _base(), rank=0, tp_world=3, opener=lambda *a, **k: 1 / 0) is None
    assert "ZeroDivisionError" in B.why_not()
    held, seen = [], {}
    monkeypatch.setattr(B.BootWindows, "hold_as", lambda self, card, bdf, **kw: held.append((card, bdf)) or {})
    monkeypatch.setattr(B, "publish_household", lambda specs, get_haus=None: seen.setdefault("pub", {0: 1.0}))
    cards = [types.SimpleNamespace(name="3080", bdf=""), types.SimpleNamespace(name="v100a", bdf="0000:41:00.0")]
    bw = B.boot_open(g, None, _base(), rank=0, tp_world=3, peer_cards=cards,
                     opener=lambda *a, **k: _Reg(k["name"], a[2], 0, {}))
    assert bw is B.get() and held == [("v100a", "0000:41:00.0")] and "pub" in seen


def test_publish_household_and_hold_as():
    specs = _specs()
    got = {}

    class H:
        def __init__(self, c):
            self.c = c

        def measure(self, **kw):
            got[self.c] = kw["owners"]["pf2b-regions"]

    done = B.publish_household(specs, get_haus=lambda c: H(c) if c < 2 else None)
    assert set(done) == {0, 1} and got[0] > 0 and got[1] > 0
    regs = _world_regions(specs)
    bw = B.BootWindows(rank=1, tp_world=3, specs=specs, regions=regs[1])
    calls = []
    d = bw.hold_as("v100a", "0000:41:00.0", hold=lambda reg, bdf, n: calls.append((reg.name, n)) or {"kind": "bar1", "size": n})
    assert set(d) == {k for k in specs if specs[k].sizes[1] > 0} and bw.held[("hand", "v100a")]["kind"] == "bar1"


def test_v100_kv_kv_in_and_aux_routes_fit_the_capacity():
    specs = _specs()
    segs = [("v100b", 0, 3), ("3080a", 3, 7), ("5090", 7, 36), ("v100a", 36, 40), ("3080b", 40, 48)]
    ms = MultiSenderGeometry(base=_base(), senders=(0, 1, 2, 3, 4))
    plan = G.plan_regions(ms, segs, P.HandoffLayout(width=4096), ranks=RANKS, tp_world=3, kv_rows=4096, requests=2, aux_layers=(2, 5, 39, 45),
                          owners=(0, 1, 2, 3, 4))
    assert plan.route("kv", 3, 0, 3).region == G.REGION["kv"]                        # S5a: a V100's QSA cells land in the 5090's region (plain)
    assert plan.route("state", 0, 3, 3).region == G.REGION["state"]                  # ... its state in the V100's own region (no external window)
    assert plan.route("aux", 4, 0, 0).region == G.REGION["aux"] and plan.route("aux", 1, 0, 1).segment == 1
    assert ("aux", 0, 0, 2) not in plan.routes                                           # the host's own segment has no aux ring
    pure = G.plan_regions(ms, [("5090", 0, 3), ("3080a", 3, 4), ("5090", 4, 48)], P.HandoffLayout(width=2048), ranks=RANKS,
                          tp_world=3, kv_rows=2048)
    assert ("state", 0, 1, 1) in pure.routes and ("state", 1, 0, 1) not in pure.routes  # KV_IN of a pure-QSA segment, no STATE_OUT
    assert pure.route("state", 0, 1, 1).nbytes == G._al(4 * 2048 * 1088)
    assert B.fits(pure, specs) is None
    assert "rank 3" in (B.fits(plan, specs) or "")      # S5a: the legacy boot regions (emergency switch) carry no V100 region: a V100 plan does not fit them, named
    assert G.aux_route_bytes(2, 4096, depth=4) > 4 * 2 * 4096 * 2560 * 2


def test_window_credit_view_zero_own():
    specs = _specs()
    regs = _world_regions(specs)
    bw = {r: B.BootWindows(rank=r, tp_world=3, specs=specs, regions=regs[r]) for r in range(3)}
    assert bw[1].window("req", 0).numel() == specs["req"].sizes[0] and bw[1].window("req", 1) is regs[1]["req"].tensor
    ms = MultiSenderGeometry(base=_base(), senders=(0, 1, 2))
    plan = G.plan_regions(ms, [("5090", 0, 10), ("3080a", 10, 20), ("3080b", 20, 48)], P.HandoffLayout(width=1024), ranks=RANKS,
                          tp_world=3, kv_rows=1024)
    rt = plan.route("hand", 1, 2, 2)
    bw[2].credit_view(rt)[:4] = 3                                                        # the receiver writes the sender's credit
    assert int(bw[1].credit_view(rt)[0]) == 3 and bw[1].credit_view(rt).numel() == B.CREDIT_STRIDE
    with pytest.raises(ValueError, match="names no segment"):
        bw[0].credit_view(plan.route("req", 1, 0))
    assert bw[1].zero_own() > 0 and int(bw[1].credit_view(rt)[0]) == 0
    with pytest.raises(ValueError):
        bw[1].zero_own(2)


def test_credit_bands_and_the_manifest_area():
    specs = _specs()
    assert specs["credit"].sizes[0] >= B.CREDIT_BLOCKS * B.CREDIT_STRIDE
    assert B.credit_route_of(0, 1, 40, 3).offset == 40 * B.CREDIT_STRIDE
    with pytest.raises(ValueError):
        B.credit_route_of(0, 1, B.CREDIT_BLOCKS, 3)
    regs = _world_regions(specs)
    cap = B.Capacity()
    bw = {r: B.BootWindows(rank=r, tp_world=3, specs=specs, regions=regs[r], capacity=cap) for r in range(3)}
    assert bw[1].manifest() is None
    data = bytes(range(256)) * 10
    bw[0].write_manifest(1, data)                                # the host writes into card 1's state region tail
    assert bw[1].manifest() == data
    bw[1].zero_own()
    assert bw[1].manifest() == data                              # an episode's zeroing keeps the manifest
    regs[1]["state"].tensor[-cap.manifest_bytes + B.MANIFEST_HDR] ^= 1
    with pytest.raises(ValueError, match="crc"):
        bw[1].manifest()
    with pytest.raises(ValueError, match="beyond the area"):
        bw[0].write_manifest(1, bytes(cap.manifest_bytes))
    assert B.usable(specs, "state", 1) == specs["state"].sizes[1] - cap.manifest_bytes and B.usable(specs, "state", 0) == specs["state"].sizes[0]
