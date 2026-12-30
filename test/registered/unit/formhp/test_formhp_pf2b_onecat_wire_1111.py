# SPDX-License-Identifier: Apache-2.0
"""formhp-prefill-pf2b-1111 step B: the SM70 WIRING -- build_stage rewires the boot-captured stage over the shared wire (ONE frame, no second one).

Pinned (CPU, the compute / boot / owner tests' doubles):
  * make_view_callables (B2): every named reference of a step-A spec resolves over BootWindows.view / credit_view / window to the RIGHT byte
    slice -- written through the view, it reads back in the owner's window; a missing route and an over-sized need are refused BY NAME;
  * build_stage (B3) for a segment of THIS card with a standing boot capture: acquire runs, the episode's MoE is bound into the graph's eager gap
    with the layer,x,ids,w,out signature, b.runner is a OneCatRunner and the teardown gives the pool really back (hold -> free -> bind(None) -> pause);
  * without a standing boot capture the SAME ARM stays the named NO_STAGE_COMPUTE refusal (the capture rule);
  * a VramRefused from the floor check comes back as the frame's named _ArmRefused and the pool STAYS parked (nothing resumed past it);
  * B4: RUNNER_WIRED is AN by default -- stage_compute_info reports stage_compute 1 beside a standing boot capture.
"""

from __future__ import annotations

import dataclasses
import importlib.util
import os
import sys
import types

import pytest
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)


def _load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(_HERE, name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules.setdefault(name, mod)
    spec.loader.exec_module(mod)
    return mod


T = _load("test_formhp_pf2b_compute_1cat_1110")          # FakeOps / ToyParts / spec_dict (layers [4,8), shapes [8,n])
B = _load("test_formhp_pf2b_compute_1cat_boot_1110")     # _boot: the boot capture on the fake adapter
O = _load("test_formhp_pf2b_compute_1cat_owner_1110")    # _geometry: the shared exchange geometry

from flliper.srt import formhp_devorder as DO            # noqa: E402
from flliper.srt import formhp_pf2b_boot as BT           # noqa: E402
from flliper.srt import formhp_pf2b_compute_1cat as C1   # noqa: E402
from flliper.srt import formhp_pf2b_exec as EX           # noqa: E402
from flliper.srt import formhp_pf2b_order as OR          # noqa: E402
from flliper.srt import formhp_pf2b_passes as PS         # noqa: E402
from flliper.srt import formhp_pf2b_program as PG        # noqa: E402
from flliper.srt import formhp_pf2b_regions as RG        # noqa: E402
from flliper.srt import formhp_pf2b_sender as SD         # noqa: E402
from flliper.srt import formhp_pf2b_stagesvc as SV       # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

# the boot capture's spec is layers [4,8) / width 8 -- the episode's own window must match it (fit_reason checks exactly that); the host leads
PLAN = [("5090", 0, 4), ("v100a", 4, 8), ("3080a", 8, 16)]


def _order(episode=9):
    o = OR.order_from_plan(PLAN, 8, 2, episode=episode, max_reqs=2, prefix0=16, rest_tokens=32)
    parts = tuple(OR.PartCell(0, r, 0, 4096) for r in (1, 3, 4))     # the ARM's part cells name every seat that owns a region this episode
    return dataclasses.replace(o, parts=parts)


def _rp(order):
    ms = BT.all_owner_geometry(O._geometry())
    padded, _pad = EX.link_segments(order.plan_segments())
    owners = tuple(sorted({int(s.card_rank) for s in order.segments} | set(range(5))))   # every seat of the geometry opens a region (S5a all-owner)
    return RG.plan_regions(ms, padded, PG.HandoffLayout(width=int(order.width), depth=int(order.depth)), ranks=OR.RANKS, tp_world=3,
                           host=EX.HOST, kv_depth=4, requests=int(order.max_reqs),
                           qsa=EX._qsa_layers(max(b for _c, _a, b in order.plan_segments())), owners=owners)


class _BW:
    """BootWindows double with ONE backing tensor per kind: views are real slices of it -- what a view writes reads back in the window."""

    tp_world = 3

    def __init__(self, ms, me):
        self.ms = ms
        # the episode's REAL need (inbox of the hand-in route + frame headroom) is ~340 KB; the bulk lane is its own part now (S4), one lane per V100 segment
        self.buf = {k: torch.zeros(1 << 20, dtype=torch.uint8) for k in ("hand", "kv", "state", "aux", "req", "part", "credit")}
        self.buf["bulk"] = torch.zeros(C1.lane_size(), dtype=torch.uint8)                # ONE lane = the part of a card with one V100 segment
        self.specs = {"hand": types.SimpleNamespace(sizes={me: 1 << 20})}

    def view(self, route, side):
        return self.buf[str(route.kind)][int(route.offset): int(route.offset) + int(route.nbytes)]

    def credit_view(self, route):
        return self.buf["credit"][0: int(route.nbytes)]

    def window(self, kind, rank):
        return self.buf[str(kind)]

    def own(self, kind):
        return self.buf[str(kind)]

    def zero_own(self, rank=None, *, sync=True):
        return 0


def _b():
    # the boot spec is the SERVE shape the connector builds: same layers/kinds/shapes the capture baked, serving modes, a named inbox region
    bs_spec = T.spec_dict(purpose="serve", moe="owners", weights="bulk", reqs=[[0, 0, 48], [1, 0, 48]],
                          inbox=dict(layout=dict(width=8, depth=2, framed=True), peer="3080", salt=C1.frame_salt(1, 2),
                                     region={"name": "down"}, offset=128),
                          bulk_credit=dict(region={"name": "bulk"}, offset=4096))
    C1.set_boot_spec(bs_spec)
    bs, ops, *_x = B._boot(spec=False)
    return bs, ops


def _svc(bw, rank=3):
    rt = types.SimpleNamespace(device=torch.device("cpu"), exchange=None)
    C1.set_expert_tier(lambda layer, h, ids, w: torch.zeros(h.shape[0], 64, dtype=torch.float32))
    svc = SV.WorkerStageService(rt, rank=rank, card="v100a", host_rank=0, tp_world=3, build=C1.build_stage, windows_factory=lambda *a: bw)
    svc.arm_async = False
    svc.model_runner = types.SimpleNamespace()
    return svc


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    C1._BOOT.update(boot=None, why="no boot capture in this test run", spec=None)
    monkeypatch.setattr(DO, "available", lambda kind="cuda": True)
    yield
    C1.set_expert_tier(None)
    SV.reset_for_tests()
    OR.reset_for_tests()


# --------------------------------------------------------------------------
# B2 -- the resolvers over the boot windows
# --------------------------------------------------------------------------

def test_a_route_reference_resolves_to_the_same_bytes_the_owner_writes():
    ms = BT.all_owner_geometry(O._geometry())
    bw = _BW(ms, 3)
    order = _order()
    rp = _rp(order)
    regions_fn, windows_fn = C1.make_view_callables(bw, rp, order, 3)
    sp = C1.spec_from_order(order, 3, rp)
    v = regions_fn(sp.out.region)                                              # the HAND-out reference: {"route": [...], "side": "src"}
    route = rp.routes[tuple(sp.out.region["route"])]
    v.t.fill_(7.0)
    assert float(bw.buf["hand"][int(route.offset)].item()) == 7.0              # the slice IS the backing window's byte range
    c = regions_fn(sp.inbox.region)                                    # the SAME named reference the spec carries
    assert int(c.size) == int(c.t.numel()) > 0
    w = windows_fn(4096)                                                       # this card's own hand window
    assert w.size >= 4096 and w.reply["kind"] == "hand" and w.reply["rank"] == 3
    assert sp.inbox_offset == int(rp.routes[("hand", 0, 3, sp.li)].offset)      # B1a: inbox at the HAND-IN route's offset (src -> this card), not behind a fixed band


def test_a_missing_route_and_an_oversized_need_are_refused_by_name():
    ms = BT.all_owner_geometry(O._geometry())
    bw = _BW(ms, 3)
    order = _order()
    rp = _rp(order)
    regions_fn, windows_fn = C1.make_view_callables(bw, rp, order, 3)
    sp = C1.spec_from_order(order, 3, rp)
    ref = dict(sp.out.region)
    rp.routes.pop(tuple(ref["route"]))
    with pytest.raises(C1.StageRefused, match="no route"):
        regions_fn(ref)
    with pytest.raises(C1.StageRefused, match="refused by name"):
        windows_fn(1 << 22)                                                    # beyond this card's boot window: named with both sizes


# --------------------------------------------------------------------------
# B3 / B4 -- build_stage over a standing boot capture
# --------------------------------------------------------------------------

def _arrive(snd, o, rows=2):
    """The owner's partial for the sender's NEXT window of owner ``o`` stands in its inbox -- framed exactly as ``_collect`` reads it."""
    c = snd.count[o]
    slot, use = snd._slot_use(c)
    framed = snd.rank in snd.framed_to
    body = SD.pack_partial(5, c, c, torch.zeros(rows, snd.hidden), snd.pbytes)
    SD.write_slot(snd.inbox, snd.ms.sender_part_slot(snd.rank, o, slot), body, framed=framed, round_=SD._round(snd.episode, c),
                  salt_=SD.part_salt(o, snd.rank), stats=snd.part_stats.get(o))
    SD.raise_flag(snd.inbox, snd.ms.sender_part_arrive_flag(snd.rank, o, slot), use)


def test_build_stage_rewires_the_captured_stage_binds_the_moe_and_sets_the_runner(monkeypatch):
    bs, _ops = _b()
    ms = BT.all_owner_geometry(O._geometry())
    bw = _BW(ms, 3)
    monkeypatch.setattr(BT, "get", lambda: bw)
    svc = _svc(bw)
    b = C1.build_stage(_order(), svc)
    assert b.runner is not None and isinstance(b.runner, C1.OneCatRunner)
    assert bs.routed.bound and b.sender is not None and isinstance(b.sender, SD.StageMoeSender)     # S1: the OWN sender feeds the eager gap
    assert b.sender.seats == ms.seats_of(3), b.sender.seats                                         # every seat this rank answers as a sender
    for o in b.sender.seats:
        _arrive(b.sender, o)
    out = torch.ones(2, 64)
    bs.routed(5, torch.zeros(2, 64).bfloat16(), torch.zeros(2, 2, dtype=torch.int32), torch.ones(2, 2), out)
    assert float(out.abs().sum()) == 0.0                                        # tier + collected partials: the BOUND fn ran, not the placeholder
    assert b.sender.c["chunks"] == len(b.sender.seats) and b.sender.c["windows"] == 1              # the REAL sender sent and collected, once per seat
    assert bs.pool.state != "paused"                                            # acquire brought the pool back for the episode
    for fn in reversed(b.teardown):
        fn()
    assert bs.pool.state == "paused" and not bs.routed.bound                    # the teardown gives the pool really back (give_back first, reversed)


def test_without_the_boot_capture_the_same_arm_stays_the_named_no_stage_compute(monkeypatch):
    bw = _BW(BT.all_owner_geometry(O._geometry()), 3)
    monkeypatch.setattr(BT, "get", lambda: bw)
    svc = _svc(bw)
    why = svc.handler(OR.OP_ARM, 10, _order(episode=10))
    assert why is not None and "stage compute" in why and "no capture in a running server" in why, why


def test_a_vram_refusal_from_the_floor_names_the_arm_and_leaves_the_pool_parked(monkeypatch):
    bs, _ops = _b()
    bs.pool.pause()
    bw = _BW(BT.all_owner_geometry(O._geometry()), 3)
    monkeypatch.setattr(BT, "get", lambda: bw)

    def floor(sp, window_bytes=0, free_fn=None):
        raise C1.VramRefused(99, 100, what="floor test", stage_b=99)

    bs.vram_check = floor
    svc = _svc(bw)
    with pytest.raises(SV._ArmRefused) as ei:
        C1.build_stage(_order(episode=11), svc)
    assert "stage compute" in str(ei.value)
    assert bs.pool.state == "paused"                                            # refused BEFORE the resume: nothing was brought back


def test_the_handshake_reports_the_wired_runner():
    bs, _ops = _b()
    assert C1.RUNNER_WIRED is True                                              # B4: the Vorgabe is AN
    # pf2bspec-b2-1113: + boot_layers = the range the boot capture recorded (the planner pins the card to it); the boot spec of _b() is layers [4, 8)
    # pf5d-1113 / pf5e-1113: + boot_width (the micro-batch width the capture was recorded at: the planner prices the card at it) and boot_cap (the pools' request slots / tokens per request: the planner leaves the card out of
    # an episode that does not fit) -- the stage tests' spec: width 8, 2 request slots, ppr x kv_page tokens
    info = C1.stage_compute_info()
    assert {k: info[k] for k in ("stage_compute", "boot_capture", "graph_need_mib", "boot_layers")} == {"stage_compute": 1, "boot_capture": 1, "graph_need_mib": int(bs.graph_need_mib), "boot_layers": [4, 8]}
    assert info["boot_width"] == 8 and info["boot_cap"]["nslots"] == 2 and info["boot_cap"]["tokens"] > 0 and set(info) == {"stage_compute", "boot_capture", "graph_need_mib", "boot_layers", "boot_width", "boot_cap"}, info


# --------------------------------------------------------------------------
# review to 02ce9066af S4 + the missing wiring steps (found while closing S2 / S4)
# --------------------------------------------------------------------------

def test_the_bulk_lane_size_is_one_number_for_the_host_and_the_stage():
    """The host lays ``lane(j) = j x bulk_lane_bytes()`` in the card's bulk part (swapbuild.start_v100_jobs, exec._bulk_bytes); the stage reads lane j at
    ``j x lane_size()``: two spellings of one formula must agree, or the first chunk lands in the wrong place."""
    from flliper.srt import formhp_pf2b_swapbuild as SB

    assert SB.bulk_lane_bytes() == C1.lane_size()


def _bulk_stage(lane_index, bulk_bytes_avail, hand_bytes=1 << 20):
    bs, ops, _ad, _fac, _logs = B._boot()
    asked = []
    regs = {"down": types.SimpleNamespace(t=torch.zeros(1 << 20, dtype=torch.uint8)),
            "bulkpart": types.SimpleNamespace(t=torch.full((bulk_bytes_avail,), 0xAB, dtype=torch.uint8))}

    def windows(n):
        asked.append(int(n))
        return types.SimpleNamespace(t=torch.zeros(hand_bytes, dtype=torch.uint8), size=hand_bytes, reply={"kind": "test"})

    d = T.spec_dict(episode=4, bulk_window={"name": "bulkpart"})
    st = bs.acquire(C1.StageSpec.from_dict(d), lane_index, regions=lambda s: regs[s["name"]], windows=windows)
    return st, regs, asked


def test_with_a_bulk_part_the_hand_window_holds_the_inbox_only_and_lane_j_sits_at_j_times_the_lane():
    lane = C1.lane_size()
    st, regs, asked = _bulk_stage(1, 2 * lane)
    st.open_windows()
    inbox_need = C1._al(st.inbox_off + (st.spec.inbox.layout.required_bytes if st.spec.inbox is not None else 0), 64)
    assert asked and asked[-1] == inbox_need                                   # the bulk lane is NOT behind the inbox any more: the hand window request has no lane in it
    assert st.bulk_off == lane and st.bulk_win is regs["bulkpart"]
    t = regs["bulkpart"].t
    assert int(t[lane: 2 * lane].abs().sum()) == 0 and int(t[:lane].min()) == 0xAB     # only THIS segment's lane (j = 1) was zeroed


def test_a_bulk_part_without_room_for_the_lane_is_refused_by_name():
    lane = C1.lane_size()
    st, _regs, _asked = _bulk_stage(1, lane + lane // 2)                       # lane 1 needs 2 x lane
    with pytest.raises(C1.StageRefused, match="holds no lane 1"):
        st.open_windows()


def test_a_card_resolves_only_its_own_part_window(monkeypatch):
    ms = BT.all_owner_geometry(O._geometry())
    bw = _BW(ms, 3)
    order = _order()
    rp = _rp(order)
    regions_fn, _w = C1.make_view_callables(bw, rp, order, 3)
    sp = C1.spec_from_order(order, 3, rp)
    assert sp.bulk_window == {"window": ["bulk", 3]}                           # S4: the lane is the card's own bulk part
    own = regions_fn(sp.bulk_window)
    assert own.t is bw.buf["bulk"] and own.size == C1.lane_size()
    with pytest.raises(C1.StageRefused, match="only ITS OWN"):
        regions_fn({"window": ["bulk", 4]})


def test_build_stage_leaves_the_stage_ready_and_the_runner_lands_the_bulk_before_the_first_pass(monkeypatch):
    bs, _ops = _b()
    bw = _BW(BT.all_owner_geometry(O._geometry()), 3)
    monkeypatch.setattr(BT, "get", lambda: bw)
    b = C1.build_stage(_order(), _svc(bw))
    st = b.runner.stage
    assert st.state == "ready"                                                  # open_windows + accept ran: a pass may begin (before: "the stage is rewired, not ready")
    calls = []
    st.bulk_bytes = 1                                                           # the episode streams weights
    monkeypatch.setattr(st, "land_bulk", lambda: calls.append("land"))
    monkeypatch.setattr(st, "begin_pass", lambda man: calls.append("begin") or (_ for _ in ()).throw(RuntimeError("stop (test)")))
    pb = PS.PassBlocks(pass_no=0, blocks=[T.blk(0, [(0, 0, 8, 0, 0)], pass_no=0)], logit_rows={}, last=False)
    for _ in range(2):
        with pytest.raises(RuntimeError, match="stop"):
            b.runner.run(pb)
    assert calls == ["land", "begin", "begin"]                                   # land_bulk ONCE, before the first begin_pass; never again in the episode


def test_the_frames_end_teardown_runs_with_the_onecat_runner_and_the_a11_end_releases_the_lent_region_even_when_the_teardown_raises(monkeypatch):
    """Review F2 (12.11.): OneCatRunner had no ``clock`` -- _end_teardown raised at EVERY end, and _apply_end skipped _release_lent."""
    bs, _ops = _b()
    bw = _BW(BT.all_owner_geometry(O._geometry()), 3)
    monkeypatch.setattr(BT, "get", lambda: bw)
    svc = _svc(bw)
    b = C1.build_stage(_order(), svc)
    assert set(b.runner.clock) >= {"wait_ms", "compute_ms", "send_ms", "kv_out", "state_out", "state_in", "aux_out"}
    pb = PS.PassBlocks(pass_no=0, blocks=[T.blk(0, [(0, 0, 8, 0, 0)], pass_no=0)], logit_rows={}, last=False)
    monkeypatch.setattr(b.runner.stage, "begin_pass", lambda man: (_ for _ in ()).throw(RuntimeError("stop (test)")))
    with pytest.raises(RuntimeError):
        b.runner.run(pb)
    assert b.runner.clock["compute_ms"] > 0.0                                   # the pass wall time is counted, an aborted pass too
    svc._end_teardown(b, "test end", 9, dict(svc.clock))                        # raised AttributeError ('clock') before F2
    # the A11 END: a raising stage teardown still releases the lent region
    svc2 = _svc(bw)
    released = []
    svc2.built, svc2.episode = b, 9
    monkeypatch.setattr(svc2, "_end", lambda why: (_ for _ in ()).throw(RuntimeError("teardown broke")))
    monkeypatch.setattr(svc2, "_release_lent", lambda why: released.append(why))
    with pytest.raises(RuntimeError, match="teardown broke"):
        svc2._apply_end(9, "x", False)
    assert released == ["x"]
