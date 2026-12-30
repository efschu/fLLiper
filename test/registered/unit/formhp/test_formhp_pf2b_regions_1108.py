"""formhp-pf2b-runner-1108 S1e part 1: the region plan (formhp_pf2b_regions) -- which directed BAR1 regions every rank opens and where a put lands.

* ONE sender, no stage segments (today's form): the request windows on the peers and the partial inbox on the host with today's edges and at
  least today's sizes -- the multi-sender plan contains the single-sender exchange;
* a real five-card multi-segment program: EVERY put the program issues (requests, partials, hand-offs, KV cells, GDN state) has a route; every
  edge lands in a rank with a region; every route's slot set is 16 B aligned and lies inside its region; two inboxes of one re-entered card do
  not overlap; no route is a relay -- every hand-off into a 3080 or a V100 is framed (Fix A), into the 5090 plain.
"""

from __future__ import annotations

import pytest

from flliper.srt import formhp_pf2b_program as P
from flliper.srt import formhp_pf2b_regions as G
from flliper.srt import formhp_pf2b_stages as S
from flliper.srt.layers.moe.formhp_exchange import FormhpExchangeGeometry
from flliper.srt.layers.moe.formhp_exchange_multi import MultiSenderGeometry, single_sender
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

# vramask-1110: these planner cases reason about plans WITH V100 cards -> they say so, explicitly (conftest ``v100_measured``: a measured free figure stands in for the seat's answer)
pytestmark = pytest.mark.usefixtures("v100_measured")

RANKS = P.RANKS


def _base(peers=(1, 2, 3, 4)):
    return FormhpExchangeGeometry(host_rank=0, peers=peers, hidden_size=2560, top_k=10, dtype_bytes=2, max_decode_rows=8,
                                  prefill_sub_chunk_rows=2048, buffer_depth=2, layers_per_round=48, window_bytes=256 << 20,
                                  prefill_partial_bytes=2, decode_partial_bytes=2, partial_slot_bytes=2)


def test_single_sender_is_todays_two_regions():
    g = _base()
    plan = G.plan_regions(single_sender(g), [("5090", 0, 48)], P.HandoffLayout(width=4096), ranks=RANKS, tp_world=3)
    req, part = plan.regions["req"], plan.regions["part"]
    assert set(req.edges) == {(0, 1), (0, 2)} and set(part.edges) == {(1, 0), (2, 0)}
    assert req.sizes[0] == 0 and req.sizes[1] >= g.required_peer_window_bytes and req.sizes[2] == req.sizes[1]
    assert part.sizes[0] >= g.required_host_window_bytes and part.sizes[1] == part.sizes[2] == 0
    for k in ("hand", "kv", "state"):
        assert plan.regions[k].edges == () and not any(plan.regions[k].sizes)
    with pytest.raises(KeyError):
        plan.route("req", 0, 3)       # S5a: a V100 that is no owner this episode has no route at all (the old external window is gone)
    ow = G.plan_regions(single_sender(g), [("5090", 0, 48)], P.HandoffLayout(width=4096), ranks=RANKS, tp_world=3, owners=(0, 1, 2, 3))
    r = ow.route("req", 0, 3)         # S5a: a V100 owner's request window is a region of its own, framed (the V100 is not OWNER-ordered)
    assert r.region == G.REGION["req"] and r.framed and ow.world == 4 and ow.owners == (0, 1, 2, 3) and ow.regions["req"].sizes[3] > 0


SEGS = [("v100a", 0, 3), ("5090", 3, 16), ("v100b", 16, 19), ("3080a", 19, 28), ("v100a", 28, 31), ("5090", 31, 40), ("3080b", 40, 48)]


def _program():
    rs, fam = S.rates(), S.families()
    mbs = S.micro_batches([13440] * 2, 4096)
    return P.compose(SEGS, mbs, owners=list(S.OWNERS), qsa=fam, dense_ms=lambda c, l, m, j: rs[c].layer_ms(fam[l], m, 0),
                     expert_ms=lambda c, m: rs[c].moe_ms_per_row * m, link_gbps={c: rs[c].link_gbps for c in S.OWNERS})


def test_every_put_of_a_multisegment_program_has_a_route():
    ms = MultiSenderGeometry(base=_base(), senders=(0, 1, 2, 3, 4))
    plan = G.plan_regions(ms, SEGS, P.HandoffLayout(width=4096), ranks=RANKS, tp_world=3, owners=(0, 1, 2, 3, 4))
    seg_of = {l: si for si, (_c, a, b) in enumerate(SEGS) for l in range(a, b)}
    prog = _program()
    n = 0
    for (card, _stream), ops in prog.ops.items():
        for op in ops:
            if op.kind == P.PUT and op.flag.startswith("req:"):
                _, s, o, _k = op.flag.split(":")
                r = plan.route("req", RANKS[s], RANKS[o])
            elif op.kind == P.PUT and op.flag.startswith("hand:"):
                si = int(op.flag.split(":")[1])
                r = plan.route("hand", RANKS[SEGS[si - 1][0]], RANKS[SEGS[si][0]], si)
            elif op.kind == P.KV_OUT:
                r = plan.route("kv", RANKS[card], 0, seg_of[op.layer])
            elif op.kind == P.PUT and op.flag.startswith(("state_in:", "state_out:")):
                si = int(op.flag.split(":")[1])
                a, b = (0, RANKS[SEGS[si][0]]) if op.flag.startswith("state_in") else (RANKS[SEGS[si][0]], 0)
                r = plan.route("state", a, b, si)
            else:
                continue
            n += 1
            assert r.offset % 16 == 0
            if r.region in G.REGION.values():
                assert r.offset + r.nbytes <= plan.regions[r.kind].sizes[r.dst], f"{r} outside its region"
            assert r.region != "relay_via_5090"
            if r.kind == "hand":
                assert r.framed == (r.dst != 0), r        # into a 3080 / V100 framed, into the 5090 (OWNER) plain
    for o, reqs in prog.owner_requests.items():   # the owners' partials back into every sender's inbox
        for req in reqs:
            plan.route("part", RANKS[o], RANKS[req.card])
    assert n > 1000
    for spec in plan.regions.values():
        for a, b in spec.edges:
            assert spec.sizes[b] > 0 and a != b
    # the 5090 is re-entered (segments 1 and 5): two inboxes side by side
    h1, h5 = plan.route("hand", 3, 0, 1), plan.route("hand", 3, 0, 5)     # both fed by the v100a (segments 0 and 4)
    assert h1.offset + h1.nbytes <= h5.offset or h5.offset + h5.nbytes <= h1.offset


def test_v100_writes_into_a_3080_are_framed_never_relayed():
    """Correction 08.11.: a V100's partial or hand-off into a 3080 lands DIRECTLY through the holder the 3080 registers as the V100, FRAMED
    (Fix A: fence + trailer check / re-read; the 3080 orders remote writes NONE); into the 5090 (OWNER) unframed; no route is a relay; M-A: a
    3080 writes into a V100 window directly."""
    ms = MultiSenderGeometry(base=_base(), senders=(0, 1, 2, 3, 4))
    plan = G.plan_regions(ms, SEGS, P.HandoffLayout(width=4096), ranks=RANKS, tp_world=3, owners=(0, 1, 2, 3, 4))
    assert all(r.region != "relay_via_5090" for r in plan.routes.values())
    # S5a: the V100 is a region owner like a 3080 -- every route of it is a plain REGION route (no external window, no special region name)
    assert all(r.region in G.REGION.values() or r.region.split("@as:")[0] in G.REGION.values() for r in plan.routes.values())
    for o in (1, 2):
        r = plan.route("part", 3, o)
        assert r.region == G.REGION["part"] and r.framed
    assert not plan.route("part", 3, 0).framed
    h = plan.route("hand", 4, 1, 3)                                              # v100b[16,19) -> 3080a[19,28) in this layout
    assert h.region == G.REGION["hand"] and h.framed
    assert h.nbytes == P.HandoffLayout(width=4096, framed=True).required_bytes > P.HandoffLayout(width=4096).required_bytes
    assert not plan.route("hand", 3, 0, 1).framed
    assert plan.route("req", 1, 3).region == G.REGION["req"] and plan.route("req", 1, 3).framed   # 3080 -> V100 owner window, framed


def test_check_slot_equals_barlinks():
    """09.11. (230v7x6, household seat): the region opener requires every edge destination to own >= world x USER_REGION_CHECK_SLOT
    (64 KiB); with 4096 here every pf2b region was too small and none opened. Pinned to barlink's constant (read from its source: no CUDA)."""
    import ast
    import pathlib

    src = pathlib.Path(G.__file__).parent / "distributed" / "device_communicators" / "barlink_user_region.py"
    val = next(ast.literal_eval(n.value) if not isinstance(n.value, ast.BinOp) else eval(compile(ast.Expression(n.value), "x", "eval"))
               for n in ast.parse(src.read_text()).body
               if isinstance(n, ast.Assign) and any(getattr(t, "id", "") == "USER_REGION_CHECK_SLOT" for t in n.targets))
    assert G.CHECK_SLOT_BYTES == val == 65536
    ms = MultiSenderGeometry(base=_base(), senders=(0, 1, 2, 3, 4))
    plan = G.plan_regions(ms, SEGS, P.HandoffLayout(width=4096), ranks=RANKS, tp_world=3, owners=(0, 1, 2, 3, 4))
    for spec in plan.regions.values():
        assert all(sz == 0 or sz >= plan.world * val for sz in spec.sizes), spec


def test_a_layer_bound_plan_with_a_v100_owner_carries_no_exchange_windows(monkeypatch):
    """(201) Z1C96: five owners = 506-530 MiB a card at 206k (three owners 263), '3080b LEND refused: Bar1Unavailable: ... 450887680 B
    contiguous of 531108864 B'. The exchange's windows (req / part) are most of it, and in the layer-bound form no card has a window to
    another. Without a V100 owner, without the layer-bound form or with the switch off the plan is the one of before."""
    from flliper.srt import formhp_pf2b_lbpool as LBP

    ms = MultiSenderGeometry(base=_base(), senders=(0, 1, 2, 3, 4))
    full = G.plan_regions(ms, SEGS, P.HandoffLayout(width=4096), ranks=RANKS, tp_world=3, owners=(0, 1, 2, 3, 4), exchange=True)
    monkeypatch.delenv(G.LB_NO_EXCHANGE_ENV, raising=False)
    monkeypatch.setattr(LBP, "on", lambda: True)
    lean = G.plan_regions(ms, SEGS, P.HandoffLayout(width=4096), ranks=RANKS, tp_world=3, owners=(0, 1, 2, 3, 4))
    assert not any(k[0] in ("req", "part") for k in lean.routes) and any(k[0] in ("req", "part") for k in full.routes)
    assert sum(lean.regions["req"].sizes) == 0 and sum(lean.regions["part"].sizes) == 0 and lean.regions["req"].edges == ()
    for kind in ("hand", "kv", "state", "aux"):
        assert lean.regions[kind].sizes == full.regions[kind].sizes and lean.regions[kind].edges == full.regions[kind].edges
    assert {k: v for k, v in full.routes.items() if k[0] not in ("req", "part")} == lean.routes, "every other route byte for byte"
    tot = lambda p, r: sum(int(p.regions[k].sizes[r]) for k in p.regions)  # noqa: E731
    assert tot(lean, 1) < tot(full, 1) and tot(lean, 3) < tot(full, 3)
    # the three-card plan (no V100 owner) is unchanged; so is every plan outside the layer-bound form / with the switch off
    assert G.exchange_windows((0, 1, 2), 3) is True and G.exchange_windows((0, 1, 2, 3), 3) is False
    # (201b) Z1D04: in a five-card launch the V100 are world MEMBERS (tp_world 5) -- the CARD decides, not a rank beyond the TP world
    assert G.exchange_windows((0, 1, 2, 3, 4), 5) is True, "without the card names nothing says a member is a V100"
    assert G.exchange_windows((0, 1, 2, 3, 4), 5, RANKS) is False and G.exchange_windows((0, 1, 2), 5, RANKS) is True
    member = G.plan_regions(ms, SEGS, P.HandoffLayout(width=4096), ranks=RANKS, tp_world=5, owners=(0, 1, 2, 3, 4))
    assert not any(k[0] in ("req", "part") for k in member.routes) and sum(member.regions["req"].sizes) == 0
    monkeypatch.setattr(LBP, "on", lambda: False)
    assert G.exchange_windows((0, 1, 2, 3, 4), 3) is True
    monkeypatch.setattr(LBP, "on", lambda: True)
    monkeypatch.setenv(G.LB_NO_EXCHANGE_ENV, "0")
    assert G.exchange_windows((0, 1, 2, 3, 4), 3) is True
    assert G.plan_regions(ms, SEGS, P.HandoffLayout(width=4096), ranks=RANKS, tp_world=3, owners=(0, 1, 2, 3, 4)).routes == full.routes
