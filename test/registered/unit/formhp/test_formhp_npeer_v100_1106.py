# SPDX-License-Identifier: Apache-2.0
"""formhp-v100-1106 (S5): Form B with N experts peers (2x 3080 + 2x V100 as partners 3/4) on the host side.

Pinned here, CPU only, no CUDA, no second process:
  * N=2 BYTE-IDENTICAL: the snapshot ``formhp_npeer_golden_1106.golden_snapshot`` (exchange window offsets of two
    production geometries, tier codes / names, the summing order of a 3-chunk prefill window, the uniform and per-layer
    placement, the layer-slot plan with and without the window objective, the byte plan, the tier map's classify) equals the
    output the SAME function gave on 66c040cd3, frozen below;
  * the generic tier / seat table (seat s -> 1, 2, 4, 5, ...; never TIER_CPU = 3) and its names;
  * an N=4 fake-fabric round trip (the pattern of test_formhp_exchange_1025): decode + chunked prefill, put -> partials ->
    sum deterministic (host first, then ascending seat) whatever the delivery order, two of the four peers "V100-like"
    (fp16 expert pass, non-contiguous external rank ids), a silent peer named by rank in the deadline, a dead one by the
    liveness hook;
  * four FormhpPeerRuntime instances serving a real 6-tier placement against the dense reference, bit for bit;
  * unequal partner cards: the placement deals the slow-link card the cold end, the window model takes the slowest seat,
    identical cards keep the v2 numbers exactly.
"""

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

import dataclasses
import json
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import pytest
import torch

import formhp_npeer_golden_1106 as golden
import formhp_wp11_kit as kit
from flliper.srt import formhp_layer_slots as ls
from flliper.srt import formhp_placement as fp
from flliper.srt import formhp_topology as topo
from flliper.srt import formhp_worker_forward as fw
from flliper.srt.layers.moe.formhp_exchange import (
    FormhpExchangeGeometry,
    FormhpExchangeV2,
    FormhpPeerDeadline,
    FormhpPeerGone,
    FormhpShapeMismatch,
    plan_chunks,
)
from flliper.srt.layers.moe.formhp_tier_map import ExpertTierMap

#: golden_snapshot() first frozen on 66c040cd3; RE-FROZEN 06.11. on the line HEAD 290d19f43 (desk/formhp-b230-1101, without this branch;
#: the line's §70 greedy guard added window_refused_greedy_share and changed plan_lines) -- the rebased branch gives the same 106 keys
GOLDEN_66C040CD3_JSON = (
    '{"geo_d2_fp32": {"host_flag_bytes": 32, "host_part_arrive": [[8, 12], [16, 20]], "host_part_slot": [[32, 20971'
    '568], [41943104, 62914640]], "host_req_consumed": [0, 4], "layout_violation": null, "part_chunk_bytes": 209715'
    '36, "peer_flag_bytes": 16, "peer_out_consumed": [21299456, 21299460], "peer_out_slot": [21299520, 42271056], "'
    'peer_part_consumed": [8, 12], "peer_req_arrive": [0, 4], "peer_req_slot": [16, 10649632], "pull_base": 2129945'
    '6, "pull_depth": 2, "pull_slot_bytes": 20971536, "req_chunk_bytes": 10649616, "required_host": 83886176, "requ'
    'ired_peer": 21299248, "seat_of": [0, 1], "slot_use": [1, 12227, 3072480], "stride_rows": 2048, "world": 3}, "g'
    'eo_d4_ring": {"host_flag_bytes": 48, "host_part_arrive": [[16, 20, 24, 28], [32, 36, 40, 44]], "host_part_slot'
    '": [[48, 10485824, 20971600, 31457376], [41943152, 52428928, 62914704, 73400480]], "host_req_consumed": [0, 4,'
    ' 8, 12], "layout_violation": null, "part_chunk_bytes": 10485776, "peer_flag_bytes": 32, "peer_out_consumed": ['
    '42598656, 42598660, 42598664], "peer_out_slot": [42598720, 53084496, 63570272], "peer_part_consumed": [16, 20,'
    ' 24, 28], "peer_req_arrive": [0, 4, 8, 12], "peer_req_slot": [32, 10649648, 21299264, 31948880], "pull_base": '
    '42598656, "pull_depth": 3, "pull_slot_bytes": 10485776, "req_chunk_bytes": 10649616, "required_host": 83886256'
    ', "required_peer": 42598496, "seat_of": [0, 1], "slot_use": [1, 12226, 3072464], "stride_rows": 2048, "world":'
    ' 3}, "gpu_tiers": [0, 1, 2], "placement": {"byte_counts": "8fd65a10f59248c5c9933e72", "lookup_counts": "45dd11'
    '9d763518a275dca400", "per_layer": "48d73ab0218c03cf95f48cf8", "plan_lines": "e9cd57444fd2ced6c2ecd1da", "unifo'
    'rm": "f958edaaa519921ceecab857", "uniform_counts": {"0": 30, "1": 34, "2": 33, "3": 31}, "window_counts": "45d'
    'd119d763518a275dca400", "window_crit": {"0": 0, "1": 11, "3": 1}, "window_metrics": {"after_cpu_critical_layer'
    's": 1.0, "after_distinct@1": 1.056072915, "after_distinct@8": 8.331069865, "after_distinct_max_layer@1": 0.144'
    '018243, "after_distinct_max_layer@8": 1.136858297, "after_host_critical_layers": 0.0, "after_host_share": 0.84'
    '1363774, "after_max_branch_us": 2235.139839181, "after_peer_critical_layers": 11.0, "after_per_token": 1.05607'
    '2784, "after_share": 0.008800607, "before_cpu_critical_layers": 1.0, "before_distinct@1": 1.210310668, "before'
    '_distinct@8": 9.501370571, "before_distinct_max_layer@1": 0.226364054, "before_distinct_max_layer@8": 1.748273'
    '29, "before_host_critical_layers": 0.0, "before_host_share": 0.836330456, "before_max_branch_us": 2370.6563942'
    '04, "before_peer_critical_layers": 11.0, "before_per_token": 1.210310964, "before_share": 0.010085925, "cpu_li'
    'ght_layers": 11.0, "cpu_light_need_min": 84.0, "cpu_light_need_sum": 1128.0, "gpu_max_layer": 114.0, "gpu_plac'
    'ed": 1164.0, "window_refused_cpu_max": 69.0, "window_refused_greedy_share": 0.008800607, "window_refused_host_'
    'max": 47.0, "window_refused_share": 0.010453571, "window_refused_uniform_share": 0.010085925}, "window_times":'
    ' [173.872394921, 189.729924269, 243.672601372, 131.148955278, 180.909058723, 214.288434058, 196.319344349, '
    '169.571776974, 143.625231737, 211.20072094, 200.13949929, 180.66189727]}, "sum_order": "2748e9a7b38786b78c617080", "tier_codes": {"cpu": 3, "host": 0, "pe'
    'er1": 1, "peer2": 2}, "tier_map": {"capacities": {"0": 6, "1": 7, "2": 7, "3": 12}, "classify": "1ac6672f2aa0e'
    '0cf8141aa13", "mask_keys": [0, 1, 2, 3]}, "tier_name": {"0": "host", "1": "peer1", "2": "peer2", "3": "cpu"}}'
)


# ======================================================================================================================
# 1. N = 2 byte-identical against 66c040cd3
# ======================================================================================================================
def test_n2_layout_codes_sum_order_and_placement_are_byte_identical_to_66c040cd3():
    want = json.loads("".join(GOLDEN_66C040CD3_JSON))
    got = json.loads(json.dumps(golden.golden_snapshot(), sort_keys=True))
    for key in sorted(set(want) | set(got)):
        assert got.get(key) == want.get(key), f"N=2 snapshot differs from 66c040cd3 at {key!r}"


def test_n2_peer_runtime_seat_table_is_the_v1_table():
    assert (fp.peer_tier(0), fp.peer_tier(1)) == (fp.TIER_PEER1, fp.TIER_PEER2) == (1, 2)
    assert fp.gpu_tiers(2) == fp.GPU_TIERS == (0, 1, 2)
    assert fp.gpu_tiers_of({0: 1, 1: 1, 2: 1, 3: 1}) == fp.GPU_TIERS
    assert dict(fp.TIER_NAME) == {0: "host", 1: "peer1", 2: "peer2", 3: "cpu"} and len(fp.TIER_NAME) == 4


# ======================================================================================================================
# 2. The generic tier / seat table
# ======================================================================================================================
def test_partner_codes_skip_the_cpu_tier_and_invert():
    assert [fp.peer_tier(s) for s in range(5)] == [1, 2, 4, 5, 6]
    assert fp.TIER_CPU not in fp.peer_tiers(40)
    for s in range(40):
        t = fp.peer_tier(s)
        assert fp.peer_seat(t) == s and fp.is_peer_tier(t)
        assert fp.tier_of_name(fp.tier_name(t)) == t and fp.tier_name(t) == f"peer{s + 1}"
    assert fp.peer_seat(fp.TIER_HOST) is None and fp.peer_seat(fp.TIER_CPU) is None
    assert fp.TIER_NAME[4] == "peer3" and fp.TIER_NAME[5] == "peer4" and 4 not in fp.TIER_NAME
    assert fp.TIER_NAME.get(4, "x") == "x"  # .get keeps dict semantics (callers that name unknown codes themselves)
    assert fp.gpu_tiers(4) == (0, 1, 2, 4, 5)
    assert fp.gpu_tiers_of({5: 1, 0: 1, 3: 1, 2: 1, 4: 1, 1: 1}) == (0, 1, 2, 4, 5)
    with pytest.raises(ValueError):
        fp.peer_tier(-1)
    with pytest.raises(KeyError):
        fp.tier_of_name("peer0")


def test_board_cards_map_to_the_generic_codes():
    from flliper.srt.layers.moe import formhp_peer_cold as pc

    assert [pc.tier_of_card(c) for c in range(5)] == [0, 1, 2, 4, 5] and pc.tier_of_card(-1) is None


def test_placement_json_round_trips_four_partners(tmp_path):
    L, E = 3, 16
    heat = golden._heat(L, E, 5)[:, :E]
    cap = {0: 3, 1: 2, 2: 2, 4: 2, 5: 2}
    t = fp.deal_placement(heat, cap, E, L, heat_source="npeer")
    assert t.tier_counts() == {0: 3, 1: 2, 2: 2, 3: 5, 4: 2, 5: 2}
    p = fp.write_placement_json(str(tmp_path / "p.json"), t)
    payload = json.load(open(p))
    assert payload["capacity"] == {"host": 3, "peer1": 2, "peer2": 2, "peer3": 2, "peer4": 2, "cpu": 5}
    back = fp.read_placement_json(p)
    assert np.array_equal(back.tier_of, t.tier_of) and back.capacity == t.capacity


# ======================================================================================================================
# 3. N = 4 exchange on a fake fabric
# ======================================================================================================================
HIDDEN, TOP_K = 16, 2


class _Fabric:
    def __init__(self):
        self.windows = {}


class _Put:
    def __init__(self, fabric, rank):
        self.fabric, self.rank, self._pending = fabric, rank, None

    def stage(self, t):
        self._pending = t

    def put(self, dst, source_ptr, nbytes, offset=0):
        assert source_ptr == self._pending.data_ptr() and nbytes == self._pending.numel()
        self.fabric.windows[dst][offset: offset + nbytes] = self._pending

    def set_flag(self, dst, offset, value):
        self.fabric.windows[dst][offset: offset + 4].view(torch.uint32).fill_(value % 2**32)

    def read_flag(self, offset):
        return int(self.fabric.windows[self.rank][offset: offset + 4].view(torch.uint32).item())


def _geo4(peers=(1, 2, 7, 9), **kw):
    base = dict(host_rank=0, peers=peers, hidden_size=HIDDEN, top_k=TOP_K, dtype_bytes=2, max_decode_rows=4,
                prefill_sub_chunk_rows=3, buffer_depth=2, layers_per_round=48, window_bytes=1)
    base.update(kw)
    p = FormhpExchangeGeometry(**base)
    base["window_bytes"] = max(p.required_host_window_bytes, p.required_peer_window_bytes)
    return FormhpExchangeGeometry(**base)


def _make4(geo):
    fab = _Fabric()
    ex = {}
    for r in (geo.host_rank, *geo.peers):
        ex[r] = FormhpExchangeV2(_Put(fab, r), geo, r, dtype=torch.bfloat16)
        fab.windows[r] = ex[r].window
    return fab, ex


#: the first N=4 boot: two 3080 (Marlin, bf16), the V100 14:00.0 at Gen3 x16 (11.1 GB/s measured
#: 5090 -> V100 BAR1) and the V100 11:00.0 at Gen3 x4 (3.3 GB/s), the x4 one decode only (prefill=False). The 3080 link
#: (25) and the compute rates are test values, not measurements.
CARDS4 = (
    topo.PeerCard(name="3080a", compute_gbs=700.0, link_gbs=25.0),
    topo.PeerCard(name="3080b", compute_gbs=700.0, link_gbs=25.0),
    topo.PeerCard(name="v100a", kernel=topo.KERNEL_SM70_NVFP4_FP16, act_dtype="fp16", compute_gbs=600.0, link_gbs=11.1),
    topo.PeerCard(name="v100b", kernel=topo.KERNEL_SM70_NVFP4_FP16, act_dtype="fp16", compute_gbs=600.0, link_gbs=3.3,
                  prefill=False),
)


def _peer_pass(card: topo.PeerCard, hr: torch.Tensor, scale: float) -> torch.Tensor:
    """A partner's expert pass on the RECEIVED bf16 rows: a 3080 in bf16 -> fp32, a V100 in fp16 (it converts the bf16 wire
    rows itself) -> fp32. The wire never sees fp16."""
    x = hr.to(torch.float16) if card.act_dtype == "fp16" else hr
    return (x.to(torch.float32) * scale).to(torch.float32)


def test_n4_geometry_has_one_block_per_peer_and_seats_follow_ascending_rank():
    g = _geo4()
    assert g.n_peers == 4 and g.seat_order == (1, 2, 7, 9)
    assert [g.seat_of(p) for p in (1, 2, 7, 9)] == [0, 1, 2, 3]  # external rank ids 7 / 9 still land in blocks 2 / 3
    assert g.layout_violation() is None
    hm = g.host_window_map()
    assert [s["rank"] for s in hm["seats"]] == [1, 2, 7, 9]
    flags = [f for s in hm["seats"] for f in s["part_arrive_flags"]] + hm["req_consumed_flags"]
    assert len(set(flags)) == len(flags) and max(flags) + 4 <= g.host_flag_bytes
    slots = sorted(o for s in hm["seats"] for o in s["part_slots"])
    assert all(b - a >= g.part_chunk_bytes for a, b in zip(slots, slots[1:]))
    assert slots[-1] + g.part_chunk_bytes == g.required_host_window_bytes
    # the host window grows by exactly the per-peer block; a peer's window does not depend on N
    g2 = _geo4(peers=(1, 2))
    assert g.required_host_window_bytes - g2.required_host_window_bytes == 2 * g.buffer_depth * g.part_chunk_bytes + (
        g.host_flag_bytes - g2.host_flag_bytes)
    assert g.required_peer_window_bytes == g2.required_peer_window_bytes
    with pytest.raises(FormhpShapeMismatch, match="at least one"):
        _geo4(peers=())
    with pytest.raises(FormhpShapeMismatch, match="not a peer"):
        g.seat_of(3)


@pytest.mark.parametrize("delivery", [(1, 2, 7, 9), (9, 7, 2, 1), (7, 1, 9, 2)])
def test_n4_decode_round_trip_sums_in_seat_order_whatever_lands_first(delivery):
    g = _geo4()
    _f, ex = _make4(g)
    gen = torch.Generator().manual_seed(4)
    h = torch.randn(3, HIDDEN, generator=gen).to(torch.bfloat16)
    ids = torch.randint(0, 512, (3, TOP_K), generator=gen, dtype=torch.int32)
    w = torch.rand(3, TOP_K, generator=gen)
    plan = ex[0].send_request(h, ids, w, 7, 11, deadline_s=5.0)
    assert plan.n_chunks == 1
    host = torch.randn(3, HIDDEN, generator=gen) * 1e3
    parts = {}
    for seat, peer in enumerate(g.seat_order):
        hr, ir, wr, n = ex[peer].await_request(7, 11, 0, deadline_s=5.0)
        assert torch.equal(hr, h) and torch.equal(ir, ids) and torch.equal(wr, w) and n == 1
        parts[peer] = _peer_pass(CARDS4[seat], hr, 1.0 / 3.0 + peer) + 1e-3 * (seat + 1)
    for peer in delivery:
        ex[peer].send_partial(parts[peer], 7, 11, 0, 1, deadline_s=5.0)
    total = ex[0].collect_partials(7, 11, host, 1, deadline_s=5.0)
    want = host.clone()
    for peer in g.seat_order:  # host first, then ascending seat: ((((host + p1) + p2) + p7) + p9)
        want += parts[peer]
    assert torch.equal(total, want)


def test_n4_prefill_chunks_with_credit_are_deterministic_and_complete():
    g = _geo4()
    _f, ex = _make4(g)
    gen = torch.Generator().manual_seed(9)
    rows = 8  # plan (3, 3, 2): chunk 2 reuses slot 0
    h = torch.randn(rows, HIDDEN, generator=gen).to(torch.bfloat16)
    ids = torch.randint(0, 512, (rows, TOP_K), generator=gen, dtype=torch.int32)
    w = torch.rand(rows, TOP_K, generator=gen)
    plan = plan_chunks(rows, 3)
    host = torch.randn(rows, HIDDEN, generator=gen)
    total = host.clone()
    got = {p: [] for p in g.peers}
    for k, (s, c) in enumerate(plan):
        for peer in g.seat_order:
            ex[0].place_request_chunk(peer, h[s: s + c], ids[s: s + c], w[s: s + c], 42, 5, k, plan.n_chunks, deadline_s=5.0)
        if k == 2:
            ex[0].collect_chunk(42, 5, 0, plan, total, deadline_s=5.0)
        for seat, peer in reversed(list(enumerate(g.seat_order))):
            hr, ir, _wr, n = ex[peer].await_request(42, 5, k, deadline_s=5.0)
            assert n == plan.n_chunks and torch.equal(hr, h[s: s + c]) and torch.equal(ir, ids[s: s + c])
            part = _peer_pass(CARDS4[seat], hr, 0.5 + seat)
            got[peer].append(part)
            ex[peer].send_partial(part, 42, 5, k, plan.n_chunks, deadline_s=5.0)
    for k in (1, 2):
        ex[0].collect_chunk(42, 5, k, plan, total, deadline_s=5.0)
    want = host.clone()
    for k, (s, c) in enumerate(plan):
        for peer in g.seat_order:
            want[s: s + c] += got[peer][k]
    assert torch.equal(total, want)
    assert all(ex[0].partial_arrived(p, 42, 5, 2) for p in g.peers) and all(ex[0].put_ready(p, 42, 5, 3) for p in g.peers)


def test_n4_a_silent_partner_is_named_by_rank_and_a_dead_one_by_liveness():
    g = _geo4()
    _f, ex = _make4(g)
    h = torch.zeros(2, HIDDEN, dtype=torch.bfloat16)
    ids = torch.zeros(2, TOP_K, dtype=torch.int32)
    w = torch.ones(2, TOP_K)
    ex[0].send_request(h, ids, w, 1, 0, deadline_s=5.0)
    for peer in (1, 2, 9):  # rank 7 (seat 2, the first V100) stays silent
        hr, *_ = ex[peer].await_request(1, 0, 0, deadline_s=5.0)
        ex[peer].send_partial(torch.ones(2, HIDDEN), 1, 0, 0, 1, deadline_s=5.0)
    with pytest.raises(FormhpPeerDeadline) as e:
        ex[0].collect_partials(1, 0, torch.zeros(2, HIDDEN), 1, deadline_s=0.05)
    assert e.value.counterparty == 7 and "rank 7" in str(e.value) and "seat 2" in str(e.value)
    _f, ex = _make4(g)
    ex[0].send_request(h, ids, w, 1, 0, deadline_s=5.0)
    ex[0].liveness = lambda r: "process gone (test)" if r == 9 else None
    for peer in (1, 2, 7):
        ex[peer].await_request(1, 0, 0, deadline_s=5.0)
        ex[peer].send_partial(torch.ones(2, HIDDEN), 1, 0, 0, 1, deadline_s=5.0)
    with pytest.raises(FormhpPeerGone, match="rank 9 is gone"):
        ex[0].collect_partials(1, 0, torch.zeros(2, HIDDEN), 1, deadline_s=5.0)


def test_n4_bf16_wire_partials_keep_the_seat_order():
    g = _geo4(decode_partial_bytes=2, prefill_partial_bytes=2, partial_slot_bytes=2)
    _f, ex = _make4(g)
    h = torch.randn(2, HIDDEN, generator=torch.Generator().manual_seed(2)).to(torch.bfloat16)
    ids = torch.zeros(2, TOP_K, dtype=torch.int32)
    w = torch.ones(2, TOP_K)
    ex[0].send_request(h, ids, w, 3, 1, deadline_s=5.0)
    parts = {}
    for seat, peer in enumerate(g.seat_order):
        hr, *_ = ex[peer].await_request(3, 1, 0, deadline_s=5.0)
        # an fp32 partial whose values are bf16-exact: the exchange narrows it to the bf16 wire itself (decode_partial_bytes=2)
        parts[peer] = _peer_pass(CARDS4[seat], hr, 0.25 * (seat + 1)).to(torch.bfloat16).to(torch.float32)
    for peer in reversed(g.seat_order):
        ex[peer].send_partial(parts[peer], 3, 1, 0, 1, deadline_s=5.0)
    host = torch.full((2, HIDDEN), 0.125)
    total = ex[0].collect_partials(3, 1, host, 1, deadline_s=5.0)
    want = host.clone()
    for peer in g.seat_order:
        want += parts[peer]
    assert torch.equal(total, want)


# ======================================================================================================================
# 4. Four FormhpPeerRuntime instances on a real 6-tier placement, against the dense reference
# ======================================================================================================================
def _tier_map4(seed=0):
    """kit's 4-layer / 12-expert model, dealt over host + FOUR partners + cpu (per layer a random permutation)."""
    counts = {fp.TIER_HOST: 3, 1: 2, 2: 2, 4: 2, 5: 1, fp.TIER_CPU: 2}
    rng = np.random.default_rng(seed)
    L, E = kit.L, kit.E
    tier_of = np.full((L, E), fp.TIER_CPU, np.uint8)
    slot_of = np.full((L, E), -1, np.int16)
    cpu_row = np.full((L, E), -1, np.int32)
    for layer in range(L):
        order = rng.permutation(E)
        pos = 0
        for tier in fp.gpu_tiers(4):
            chunk = order[pos: pos + counts[tier]]
            tier_of[layer, chunk] = tier
            slot_of[layer, chunk] = np.arange(counts[tier], dtype=np.int16)
            pos += counts[tier]
        cold = order[pos:]
        cpu_row[layer, cold] = np.arange(cold.size, dtype=np.int32)
    tables = fp.PlacementTables(tier_of, slot_of, cpu_row, counts, "npeer-test")
    tables.validate()
    return ExpertTierMap.from_placement(tables, device="cpu")


def test_four_peer_runtimes_serve_their_own_tiers_and_the_sum_is_the_dense_reference():
    tmap = _tier_map4()
    assert tmap.n_peers == 4 and tmap.tiers == (0, 1, 2, 4, 5, 3)
    weights = kit.make_weights("exact")
    arenas = {t: kit.Arena(t, tmap, weights) for t in tmap.tiers}
    peers = (1, 2, 3, 4)
    base = dict(host_rank=0, peers=peers, hidden_size=kit.H, top_k=kit.K, dtype_bytes=2, max_decode_rows=4,
                prefill_sub_chunk_rows=8, buffer_depth=2, layers_per_round=kit.L, window_bytes=1)
    p = FormhpExchangeGeometry(**base)
    base["window_bytes"] = max(p.required_host_window_bytes, p.required_peer_window_bytes)
    g = FormhpExchangeGeometry(**base)
    _f, ex = _make4(g)
    rts = {r: fw.FormhpPeerRuntime(ex[r], tmap, fp.peer_tier(g.seat_of(r)),
                                   fw.ReferenceTierExperts(arenas[fp.peer_tier(g.seat_of(r))].apply), deadline_s=5.0)
           for r in peers}
    for layer in range(kit.L):
        T = 3
        h = kit.make_h(0, layer, T)
        ids, wt = kit.make_route(0, layer, T)
        ex[0].send_request(h, ids.to(torch.int32), wt, 0, layer, deadline_s=5.0)
        for r in reversed(peers):
            rts[r].serve_layer(layer)
        cls = tmap.classify(layer, ids)
        host = torch.zeros(T, kit.H)
        for t in (fp.TIER_HOST, fp.TIER_CPU):
            s, w_ = fw.tier_inputs(cls, t, wt)
            host += fw.reference_masked_partial(arenas[t].apply, layer, h, s, w_)
        total = ex[0].collect_partials(0, layer, host, 1, deadline_s=5.0)
        want = kit.dense_reference(weights, layer, h, ids, wt, with_shared=False)
        assert torch.equal(total, want), f"layer {layer}"
        mask_sum = sum(cls.masks[t].to(torch.int32) for t in tmap.tiers)
        assert bool((mask_sum == 1).all())


def test_a_seat_must_serve_its_generic_tier_and_its_map_must_know_it():
    tmap4 = _tier_map4()
    g = _geo4(peers=(1, 2, 3, 4), layers_per_round=kit.L)
    _f, ex = _make4(g)
    with pytest.raises(fw.FormhpForwardError, match="seat 2 .*must serve tier peer3"):
        fw.FormhpPeerRuntime(ex[3], tmap4, fp.TIER_CPU, lambda *a: None)
    fw.FormhpPeerRuntime(ex[3], tmap4, 4, lambda *a: None)
    tmap2 = kit.make_tier_map()  # a v2 map: no peer3 mask
    with pytest.raises(fw.FormhpForwardError, match="n_peers=4"):
        fw.FormhpPeerRuntime(ex[3], tmap2, 4, lambda *a: None)


# ======================================================================================================================
# 5. Unequal partner cards: placement and window model
# ======================================================================================================================
def test_identical_cards_keep_the_v2_costs_and_peer_cost_table_exactly():
    ref = topo.reference_cards(2)
    c = ls.BranchCosts(0.9, 5.65, 54.0, 3.0, 40.0, 300.0, source="t", rows=6)
    assert ls.with_peer_cards(c, ref) is c
    assert ls.peer_cost_of(5.65, ref) == {1: 5.65, 2: 5.65}
    same = (topo.PeerCard(compute_gbs=700.0, link_gbs=25.0),) * 2
    assert ls.with_peer_cards(c, same) is c and topo.seat_scales(same) == ((1.0, 1.0), (1.0, 1.0))
    assert topo.peer_cards_from_env(2, env={}) == ref
    # weights off (kill switch): unequal cards count as equal
    assert topo.seat_scales(CARDS4, env={topo.PEER_CARD_WEIGHTS_ENV: "0"}) == ((1.0, 1.0),) * 4


def test_the_window_model_of_identical_seats_is_bitwise_the_v2_model_for_any_n():
    heat = golden._heat(6, 64, 11)
    curves = -np.sort(-heat, axis=1)
    c = ls.BranchCosts(0.9, 5.65, 54.0, 3.0, 40.0, 300.0, source="t", rows=6)
    c1 = ls.BranchCosts(0.9, 5.65, 54.0, 3.0, 40.0, 300.0, source="t", rows=6, seat_scale=((1.0, 1.0),) * 4)
    wc = ls.WindowCurves(curves, top_k=10, rows=6)
    h, g = np.full(6, 10, np.int64), np.full(6, 50, np.int64)
    for n in (2, 3, 4):
        a, b = wc.layer_times(h, g, c, n), wc.layer_times(h, g, c1 if n == 4 else c, n)
        assert all(np.array_equal(x, y) for x, y in zip(a, b))


def test_unequal_seats_raise_the_peer_branch_to_the_slowest_card():
    heat = golden._heat(6, 64, 11)
    curves = -np.sort(-heat, axis=1)
    c = ls.BranchCosts(0.9, 5.65, 54.0, 3.0, 40.0, 300.0, source="t", rows=6)
    cu = ls.with_peer_cards(c, CARDS4)
    assert cu.uneven(4) and "seats" in cu.describe()
    wc = ls.WindowCurves(curves, top_k=10, rows=6)
    h, g = np.full(6, 10, np.int64), np.full(6, 50, np.int64)
    _th, tp_eq, _pc, _dc = wc.branches(h, g, c, 4)
    _th, tp_un, _pc, _dc = wc.branches(h, g, cu, 4)
    assert (tp_un >= tp_eq - 1e-9).all() and (tp_un > tp_eq).any()
    a, b = zip(*topo.seat_scales(CARDS4))
    assert a[0] == a[1] == 1.0 and a[2] == a[3] == pytest.approx(700.0 / 600.0)
    assert b[0] == 1.0 and b[2] == pytest.approx(25.0 / 11.1) and b[3] == pytest.approx(25.0 / 3.3)
    assert topo.prefill_seats(CARDS4) == (0, 1, 2) and topo.cold_seats(CARDS4) == (3,)
    assert cu.seat_cold == (0.0, 0.0, 0.0, 0.25) and "/cold" in cu.describe()


@pytest.mark.parametrize("per_layer", [False, True])
def test_the_slow_link_card_is_dealt_the_cold_end_of_the_peer_block(per_layer):
    L, E = 8, 128
    heat = golden._heat(L, E, 21)
    cap = {0: 20, 1: 16, 2: 16, 4: 16, 5: 16}
    cost = ls.peer_cost_of(5.65, CARDS4)
    assert cost[1] == cost[2] < cost[4] < cost[5]
    lc = {t: [c] * L for t, c in cap.items()} if per_layer else None
    t_eq = fp.deal_placement(heat, cap, E, L, layer_capacity=lc, peer_cost=None if not per_layer else ls.peer_cost_of(
        5.65, topo.reference_cards(4)))
    t_un = fp.deal_placement(heat, cap, E, L, layer_capacity=lc, peer_cost=cost)
    sh_eq, sh_un = fp.tier_heat_shares(t_eq, heat), fp.tier_heat_shares(t_un, heat)
    # identical cards: the four partners carry about the same heat; unequal: the faster the card, the more heat
    assert max(sh_eq[t] for t in (1, 2, 4, 5)) < 1.2 * min(sh_eq[t] for t in (1, 2, 4, 5))
    assert sh_un[5] < sh_un[4] < min(sh_un[1], sh_un[2])
    assert sh_un[5] < 0.6 * sh_eq[5]
    for t in (0, 1, 2, 4, 5):  # counts stay the capacities: every card's VRAM is used
        assert t_un.tier_totals()[t] == cap[t] * L


def test_layer_slots_plan_four_partners_with_and_without_card_weights():
    L, E = 8, 128
    heat = golden._heat(L, E, 31)
    units = {0: 20 * L, 1: 16 * L, 2: 16 * L, 4: 14 * L, 5: 14 * L}
    uni = {0: 20, 1: 16, 2: 16, 4: 14, 5: 14}
    c = ls.BranchCosts(0.9, 5.65, 54.0, 3.0, 40.0, 300.0, source="t", rows=6)
    for costs in (c, ls.with_peer_cards(c, CARDS4)):
        plan = ls.allocate_layer_slots(heat, units, num_experts=E, uniform_slots=uni, top_k=10, rows=(1, 8), costs=costs)
        assert sorted(plan.counts) == [0, 1, 2, 3, 4, 5]
        for t in units:
            assert int(plan.counts[t].sum()) <= units[t] and int(plan.counts[t].min()) >= 1
        assert (sum(plan.counts[t] for t in plan.counts) == E).all()
        text = "\n".join(ls.plan_lines(plan))
        assert "layer-slots peer3:" in text and "layer-slots peer4:" in text
        t = fp.deal_placement(heat, uni, E, L, layer_capacity=plan.layer_capacity(),
                              peer_cost=ls.peer_cost_of(costs.peer_us, CARDS4), cold_tiers=ls.cold_tiers_of(CARDS4))
        t.validate()


def test_peer_cards_env_parsing_refuses_by_name_and_logs_its_effect():
    text = ("name=3080a,compute=700,link=25,prefill=1;name=3080b,compute=700,link=25,prefill=1;"
            "name=v100a,kernel=sm70_nvfp4_fp16,dtype=fp16,compute=600,link=11.1,prefill=1;"
            "name=v100b,kernel=sm70_nvfp4_fp16,dtype=fp16,compute=600,link=3.3,prefill=0")
    assert topo.parse_peer_cards(text, 4) == CARDS4
    assert topo.parse_peer_cards("", 3) == topo.reference_cards(3)
    assert topo.parse_peer_cards(";name=v,compute=1,prefill=1", 2)[0] == topo.REFERENCE_CARD
    with pytest.raises(ValueError, match="3 entries for 2"):
        topo.parse_peer_cards("a=1;;", 2)
    with pytest.raises(ValueError, match="unknown key 'speed'"):
        topo.parse_peer_cards("speed=3", 1)
    with pytest.raises(ValueError, match="act_dtype"):
        topo.parse_peer_cards("dtype=int8,prefill=1", 1)
    with pytest.raises(ValueError, match="names no prefill"):  # required field
        topo.parse_peer_cards("name=v100b,link=3.3", 1)
    explicit = topo.parse_peer_cards("prefill=1;prefill=0,compute_x=1.6,link_x=7.5", 2)
    assert topo.seat_scales(explicit) == ((1.0, 1.0), (1.6, 7.5))
    line = topo.cards_line(CARDS4)
    assert "seats=4 weights=on" in line and "seat3=v100b[sm70_nvfp4_fp16/fp16" in line and "prefill_seats=[0, 1, 2]" in line
    assert "cold_seats=[3]" in line


@pytest.mark.parametrize("per_layer", [False, True])
def test_the_decode_only_x4_card_holds_only_the_coldest_experts_of_every_layer(per_layer):
    L, E = 8, 128
    heat = golden._heat(L, E, 41) + np.arange(E)[None, ::-1] * 1e-3  # no ties: "colder" is strict
    cap = {0: 20, 1: 16, 2: 16, 4: 16, 5: 30}
    lc = {t: [c] * L for t, c in cap.items()} if per_layer else None
    cold = ls.cold_tiers_of(CARDS4)
    assert cold == (4, 5)  # S5e: the V100 x16, then the x4 -- in heat order after the 3080s
    t = fp.deal_placement(heat, cap, E, L, layer_capacity=lc, peer_cost=ls.peer_cost_of(5.65, CARDS4), cold_tiers=cold)
    for layer in range(L):
        row, h = t.tier_of[layer], heat[layer]
        x4 = h[row == 5]
        warm = h[np.isin(row, (0, 1, 2, 4))]
        cpu = h[row == fp.TIER_CPU]
        assert x4.size == 30 and x4.max() < warm.min()  # colder than every other GPU expert of the layer
        assert cpu.size == 0 or cpu.max() < x4.min()  # and the CPU tier keeps the very coldest
    with pytest.raises(fp.PlacementError, match="not a partner tier"):
        fp.deal_placement(heat, cap, E, L, cold_tiers=(fp.TIER_CPU,))


def test_the_window_model_puts_the_cold_seat_on_the_cold_range(monkeypatch):
    # formhp-pfcompact-1106: with FORMHP-PFCOMPACT on, a prefill=1 card on a slow link (the x4) takes COMPACT prefill rows and stays a
    # cold seat (formhp_topology.cold_seats, .compact-work/formhp_topology.py.patch) -- this test pins the decode-only rule alone
    monkeypatch.setenv("FLLIPER_FORMHP_PF_COMPACT", "off")
    heat = golden._heat(6, 128, 13)
    curves = -np.sort(-heat, axis=1)
    c = ls.BranchCosts(0.9, 5.65, 54.0, 3.0, 40.0, 300.0, source="t", rows=6)
    warm4 = tuple(dataclasses.replace(k, prefill=True) for k in CARDS4)
    cu_cold = ls.with_peer_cards(c, CARDS4, units=[16, 16, 16, 30])
    cu_warm = ls.with_peer_cards(c, warm4, units=[16, 16, 16, 30])
    assert cu_cold.seat_cold == (0.0, 0.0, 0.0, 30 / 78) and cu_warm.seat_cold == ()
    wc = ls.WindowCurves(curves, top_k=10, rows=6)
    h, g = np.full(6, 20, np.int64), np.full(6, 127, np.int64)
    tp_cold = wc.branches(h, g, cu_cold, 4)[1]
    tp_warm = wc.branches(h, g, cu_warm, 4)[1]
    assert np.isfinite(tp_cold).all() and np.isfinite(tp_warm).all() and not np.array_equal(tp_cold, tp_warm)
    # by hand: the x4 seat holds the coldest round(30/78 x 107) = 41 experts [86, 127) alone, the three warm seats share
    # [20, 86) by 1 / (compute_scale x fixed_scale)
    i = np.arange(6)
    w = np.full(6, 127 - 41)
    sc = cu_cold.seat_scale
    Dc, LMc = wc.touch[i, g] - wc.touch[i, w], wc.logmiss[i, g] - wc.logmiss[i, w]
    a, b = sc[3]
    want = (1.0 - np.exp(LMc)) * c.peer_fixed_us * b + c.peer_us * a * Dc
    Dw, LMw = wc.touch[i, w] - wc.touch[i, h], wc.logmiss[i, w] - wc.logmiss[i, h]
    wts = [1.0 / (x * y) for x, y in sc[:3]]
    for (x, y), ws in zip(sc[:3], wts):
        sh = ws / sum(wts)
        want = np.maximum(want, (1.0 - np.exp(sh * LMw)) * c.peer_fixed_us * y + c.peer_us * x * (sh * Dw))
    assert np.allclose(tp_cold, want, rtol=1e-12, atol=0.0)


def test_room_gain_lowers_the_3080_and_5090_budgets_only_as_far_as_the_v100_room_carries():
    L, E = 8, 128
    heat = golden._heat(L, E, 51)
    units = {0: 30 * L, 1: 30 * L, 2: 30 * L, 4: 30 * L, 5: 30 * L}  # 150 > 128 = E: everything fits, 22 x L spare
    new, rep = ls.rebudget_for_room(units, {1: 20 * L, 2: 20 * L, 0: 25 * L}, num_experts=E, num_layers=L)
    assert rep["need"] == E * L and rep["spare_before"] == 22 * L and rep["spare_after"] == 0 and rep["capped"] is False
    assert rep["freed"] == {1: 10 * L, 2: 10 * L, 0: 2 * L} and new[4] == units[4] and new[5] == units[5]
    plan = ls.allocate_layer_slots(heat, new, num_experts=E, top_k=10)
    assert (plan.counts[fp.TIER_CPU] == 0).all()  # every expert in VRAM, the room gain moved none to the CPU tier
    t = fp.deal_placement(heat, {t: int(np.asarray(plan.counts[t]).max()) for t in new}, E, L, layer_capacity=plan.layer_capacity())
    t.validate()  # an EMPTY CPU tier is a valid placement (formhp-v100-1106)
    assert int((t.tier_of == fp.TIER_CPU).sum()) == 0 and t.tier_totals()[fp.TIER_CPU] == 0
    assert ls.rebudget_for_room(units, {}, num_experts=E, num_layers=L, cpu_floor=1)[1]["spare_before"] == 23 * L
    for t in new:
        assert int(plan.counts[t].sum()) <= new[t]
    same, rep2 = ls.rebudget_for_room(units, {}, num_experts=E, num_layers=L)
    assert same == units and rep2["freed"] == {}
    small, rep3 = ls.rebudget_for_room({0: 20 * L, 1: 16 * L}, {1: 8 * L}, num_experts=E, num_layers=L)
    assert small == {0: 20 * L, 1: 16 * L} and rep3["capped"] is False  # no spare: nothing freed, named


# ======================================================================================================================
# 6. formhp-v100-1106 (C++ side): the CAPTURED exchange of N = 2 is byte-identical to aba092c47
# ======================================================================================================================
#: formhp_npeer_golden_1106.xchg_golden_snapshot() on aba092c47 (the line HEAD of the C++ N-partner change), CPU, build machine 06.11.;
#: re-taken 06.11. on the line HEAD 290d19f43 (without this branch): the same 419 keys, unchanged:
#: endpoint bytes (fp32 / bf16 production geometry), the backend's launch names + arguments of four armed forms (always-wait, tier-skip,
#: put+door, grid put + tail), the digests of every byte the legacy kernels write over the host simulation (396 cases)
#: and the two-partner FORMHP-PEER-ORDER kernels (ABI, prep of request / partial forms, verify counters; 16 keys, the order structs are
#: templated on the lane count since the N-partner probe).
GOLDEN_XCHG_ABA092C47_JSON = (
    '{"backend":{"grid":{"args":"9ab8cf9849bb252ebd128c34","names":["formhp_putgrid_launch","formhp_tail_launch","formhp_putg'
    'rid_launch","formhp_tail_launch","formhp_putgrid_launch","formhp_tail_launch","formhp_door_launch_round_advance"]},"putd'
    'oor":{"args":"2a41ed2a175360f0398ee0b2","names":["formhp_putdoor_launch_skip","formhp_xchg_launch_wait_add_skip","formhp'
    '_door_launch_wait_add_rows","formhp_putdoor_launch_skip","formhp_xchg_launch_wait_add_skip","formhp_door_launch_wait_add'
    '_rows","formhp_putdoor_launch_skip","formhp_xchg_launch_wait_add_skip","formhp_door_launch_wait_add_rows","formhp_door_l'
    'aunch_round_advance"]},"skip":{"args":"1e51122967433e5071e737ef","names":["formhp_xchg_launch_put_skip","formhp_door_lau'
    'nch_store_credit","formhp_xchg_launch_wait_add_skip","formhp_door_launch_wait_copy_skip","formhp_xchg_launch_put_skip","'
    'formhp_door_launch_store_credit","formhp_xchg_launch_wait_add_skip","formhp_door_launch_wait_copy_skip","formhp_xchg_lau'
    'nch_put_skip","formhp_door_launch_store_credit","formhp_xchg_launch_wait_add_skip","formhp_door_launch_wait_copy_skip","'
    'formhp_door_launch_round_advance"]},"wait":{"args":"138d9c872372723c5267dac1","names":["formhp_xchg_launch_put","formhp_'
    'door_launch_store","formhp_xchg_launch_wait_add","formhp_door_launch_wait_copy","formhp_xchg_launch_put","formhp_door_la'
    'unch_store","formhp_xchg_launch_wait_add","formhp_door_launch_wait_copy","formhp_xchg_launch_put","formhp_door_launch_st'
    'ore","formhp_xchg_launch_wait_add","formhp_door_launch_wait_copy","formhp_door_launch_round_advance"]},"xchg_ep_bf16":"0'
    '0000010007f000000000020007f000000000000007e00000050000000000000006000000000000000ca9a3b000000003000000000000000400000000'
    '000000000000000000000001000000000000000080000000000000008000000000000001000000000000000200000000000000040008002000000004'
    '5230100000a00000a000000020000000000000002000000","xchg_ep_fp32":"00000010007f000000000020007f000000000000007e00000050000'
    '000000000000000000000000000ca9a3b000000003000000000000000400000000000000000000000000000001000000000000000080000000000000'
    '0080000000000000010000000000000002000000000000000400080020000000045230100000a00000a000000020000000000000004000000"},"ord'
    'er":{"abi":[96,136,128,92,16,256],"prep/k0/m0/r1":"b34c53ef9d612bb0f4afb364","prep/k0/m0/r2":"045e1ae533c1e339172b3046",'
    '"prep/k0/m0/r3":"5dcfa2f767d51bf8e6803433","prep/k1/m0/r1":"8d9f6943c72ae65c0610e025","prep/k1/m0/r2":"f40ce4f13c9fb274c'
    '77f7772","prep/k1/m0/r3":"46fcc90057cf46590b34bb98","prep/k1/m1/r1":"f28ea3f365fffd2b333290d8","prep/k1/m1/r2":"f0eebf7c'
    'de66917dd06b347b","prep/k1/m1/r3":"d8c451d93147a7d66a99df5a","prep/k1/m2/r1":"e39612f8be74afdd95dae9f0","prep/k1/m2/r2":'
    '"c6307dbbe37fd2b79df67695","prep/k1/m2/r3":"7f95f05bc6bda49381019a37","verify/flagged":[0,2,0,1,4294967295,0,0,0,2,0,0,2'
    ',0,0,0,0,2,0],"verify/ok":[2,0,0,0,0,0,0,0,0,0,0,2,0,0,0,0,2,0],"verify/word":[1,1,1,2,2,0,0,1,0,0,0,2,0,0,0,0,2,0]},"si'
    'm":{"count/t1/n1":[1,0],"count/t1/n10":[1,3],"count/t1/n480":[103,86],"count/t256/n1":[0,0],"count/t256/n10":[1,2],"coun'
    't/t256/n480":[141,55],"count/t96/n1":[0,0],"count/t96/n10":[1,4],"count/t96/n480":[104,96],"put/pb2/t64/r1/l0/grid0":"b1'
    'b934f7a14a21cb19f73aa1","put/pb2/t64/r1/l0/grid1":"b1b934f7a14a21cb19f73aa1","put/pb2/t64/r1/l0/put":"b92d61893515a7db88'
    'f55fe9","put/pb2/t64/r1/l0/putdoor0":"b1b934f7a14a21cb19f73aa1","put/pb2/t64/r1/l0/putdoor1":"b1b934f7a14a21cb19f73aa1",'
    '"put/pb2/t64/r1/l0/serial":"b1b934f7a14a21cb19f73aa1","put/pb2/t64/r1/l3/grid0":"0a0a56af4805603644a7439c","put/pb2/t64/'
    'r1/l3/grid1":"0a0a56af4805603644a7439c","put/pb2/t64/r1/l3/put":"af561203dd736f3d0eed9697","put/pb2/t64/r1/l3/putdoor0":'
    '"0a0a56af4805603644a7439c","put/pb2/t64/r1/l3/putdoor1":"0a0a56af4805603644a7439c","put/pb2/t64/r1/l3/serial":"0a0a56af4'
    '805603644a7439c","put/pb2/t64/r48/l0/grid0":"0a57a82a0559ee62a4bda9ee","put/pb2/t64/r48/l0/grid1":"0a57a82a0559ee62a4bda'
    '9ee","put/pb2/t64/r48/l0/put":"1e4e89e4e7bee5f36574fb97","put/pb2/t64/r48/l0/putdoor0":"0a57a82a0559ee62a4bda9ee","put/p'
    'b2/t64/r48/l0/putdoor1":"0a57a82a0559ee62a4bda9ee","put/pb2/t64/r48/l0/serial":"0a57a82a0559ee62a4bda9ee","put/pb2/t64/r'
    '48/l3/grid0":"085d1ccb573c02d5e5cc7476","put/pb2/t64/r48/l3/grid1":"085d1ccb573c02d5e5cc7476","put/pb2/t64/r48/l3/put":"'
    '7d819794dead327f7994f18c","put/pb2/t64/r48/l3/putdoor0":"085d1ccb573c02d5e5cc7476","put/pb2/t64/r48/l3/putdoor1":"085d1c'
    'cb573c02d5e5cc7476","put/pb2/t64/r48/l3/serial":"085d1ccb573c02d5e5cc7476","put/pb2/t64/r8/l0/grid0":"55305501cf8a6923a8'
    'e044c0","put/pb2/t64/r8/l0/grid1":"55305501cf8a6923a8e044c0","put/pb2/t64/r8/l0/put":"58b744f8cd73d952dfb80399","put/pb2'
    '/t64/r8/l0/putdoor0":"55305501cf8a6923a8e044c0","put/pb2/t64/r8/l0/putdoor1":"55305501cf8a6923a8e044c0","put/pb2/t64/r8/'
    'l0/serial":"55305501cf8a6923a8e044c0","put/pb2/t64/r8/l3/grid0":"03d408d8b818a59a1227cc8f","put/pb2/t64/r8/l3/grid1":"03'
    'd408d8b818a59a1227cc8f","put/pb2/t64/r8/l3/put":"15209749283f50c4199e1865","put/pb2/t64/r8/l3/putdoor0":"03d408d8b818a59'
    'a1227cc8f","put/pb2/t64/r8/l3/putdoor1":"03d408d8b818a59a1227cc8f","put/pb2/t64/r8/l3/serial":"03d408d8b818a59a1227cc8f"'
    ',"put/pb2/t7/r1/l0/grid0":"8271b9ad68765cbfc77a7278","put/pb2/t7/r1/l0/grid1":"8271b9ad68765cbfc77a7278","put/pb2/t7/r1/'
    'l0/put":"e6151f9af6599f6c835f3260","put/pb2/t7/r1/l0/putdoor0":"8271b9ad68765cbfc77a7278","put/pb2/t7/r1/l0/putdoor1":"8'
    '271b9ad68765cbfc77a7278","put/pb2/t7/r1/l0/serial":"8271b9ad68765cbfc77a7278","put/pb2/t7/r1/l3/grid0":"bf40b392993682fb'
    '4d271b5c","put/pb2/t7/r1/l3/grid1":"bf40b392993682fb4d271b5c","put/pb2/t7/r1/l3/put":"f76b6c3459bf2e922d4e3a7e","put/pb2'
    '/t7/r1/l3/putdoor0":"bf40b392993682fb4d271b5c","put/pb2/t7/r1/l3/putdoor1":"bf40b392993682fb4d271b5c","put/pb2/t7/r1/l3/'
    'serial":"bf40b392993682fb4d271b5c","put/pb2/t7/r48/l0/grid0":"0a3da9731ce2bec85dff1cce","put/pb2/t7/r48/l0/grid1":"0a3da'
    '9731ce2bec85dff1cce","put/pb2/t7/r48/l0/put":"745f3aa327dcf7312de88eeb","put/pb2/t7/r48/l0/putdoor0":"0a3da9731ce2bec85d'
    'ff1cce","put/pb2/t7/r48/l0/putdoor1":"0a3da9731ce2bec85dff1cce","put/pb2/t7/r48/l0/serial":"0a3da9731ce2bec85dff1cce","p'
    'ut/pb2/t7/r48/l3/grid0":"996fbcd2712dd8128bfa81cf","put/pb2/t7/r48/l3/grid1":"996fbcd2712dd8128bfa81cf","put/pb2/t7/r48/'
    'l3/put":"77b55280f547c747b6b2c14f","put/pb2/t7/r48/l3/putdoor0":"996fbcd2712dd8128bfa81cf","put/pb2/t7/r48/l3/putdoor1":'
    '"996fbcd2712dd8128bfa81cf","put/pb2/t7/r48/l3/serial":"996fbcd2712dd8128bfa81cf","put/pb2/t7/r8/l0/grid0":"618e58371ed73'
    'a3e401798f5","put/pb2/t7/r8/l0/grid1":"618e58371ed73a3e401798f5","put/pb2/t7/r8/l0/put":"59be5d852462e6187bfaa04b","put/'
    'pb2/t7/r8/l0/putdoor0":"618e58371ed73a3e401798f5","put/pb2/t7/r8/l0/putdoor1":"618e58371ed73a3e401798f5","put/pb2/t7/r8/'
    'l0/serial":"618e58371ed73a3e401798f5","put/pb2/t7/r8/l3/grid0":"d35589ad5fd9e9cd1bfe3146","put/pb2/t7/r8/l3/grid1":"d355'
    '89ad5fd9e9cd1bfe3146","put/pb2/t7/r8/l3/put":"eb1d790fd44fc313a1d8f15c","put/pb2/t7/r8/l3/putdoor0":"d35589ad5fd9e9cd1bf'
    'e3146","put/pb2/t7/r8/l3/putdoor1":"d35589ad5fd9e9cd1bfe3146","put/pb2/t7/r8/l3/serial":"d35589ad5fd9e9cd1bfe3146","put/'
    'pb4/t64/r1/l0/grid0":"3a8012ab231f8c1fe897765b","put/pb4/t64/r1/l0/grid1":"3a8012ab231f8c1fe897765b","put/pb4/t64/r1/l0/'
    'put":"dd0e6ffadcd3a494b150ec80","put/pb4/t64/r1/l0/putdoor0":"3a8012ab231f8c1fe897765b","put/pb4/t64/r1/l0/putdoor1":"3a'
    '8012ab231f8c1fe897765b","put/pb4/t64/r1/l0/serial":"3a8012ab231f8c1fe897765b","put/pb4/t64/r1/l3/grid0":"a51ef19250942b7'
    '056a8495e","put/pb4/t64/r1/l3/grid1":"a51ef19250942b7056a8495e","put/pb4/t64/r1/l3/put":"fe6cbf85f387c627a952c242","put/'
    'pb4/t64/r1/l3/putdoor0":"a51ef19250942b7056a8495e","put/pb4/t64/r1/l3/putdoor1":"a51ef19250942b7056a8495e","put/pb4/t64/'
    'r1/l3/serial":"a51ef19250942b7056a8495e","put/pb4/t64/r48/l0/grid0":"973531787aeaa4c0ae58e026","put/pb4/t64/r48/l0/grid1'
    '":"973531787aeaa4c0ae58e026","put/pb4/t64/r48/l0/put":"48ebd003c1b318ef96c5b682","put/pb4/t64/r48/l0/putdoor0":"97353178'
    '7aeaa4c0ae58e026","put/pb4/t64/r48/l0/putdoor1":"973531787aeaa4c0ae58e026","put/pb4/t64/r48/l0/serial":"973531787aeaa4c0'
    'ae58e026","put/pb4/t64/r48/l3/grid0":"f5402cb7093287e3d2a15880","put/pb4/t64/r48/l3/grid1":"f5402cb7093287e3d2a15880","p'
    'ut/pb4/t64/r48/l3/put":"bbd58654a2de304be6403c34","put/pb4/t64/r48/l3/putdoor0":"f5402cb7093287e3d2a15880","put/pb4/t64/'
    'r48/l3/putdoor1":"f5402cb7093287e3d2a15880","put/pb4/t64/r48/l3/serial":"f5402cb7093287e3d2a15880","put/pb4/t64/r8/l0/gr'
    'id0":"632eda7709fd6fa5484815e5","put/pb4/t64/r8/l0/grid1":"632eda7709fd6fa5484815e5","put/pb4/t64/r8/l0/put":"507e82650d'
    '82fef8269c451e","put/pb4/t64/r8/l0/putdoor0":"632eda7709fd6fa5484815e5","put/pb4/t64/r8/l0/putdoor1":"632eda7709fd6fa548'
    '4815e5","put/pb4/t64/r8/l0/serial":"632eda7709fd6fa5484815e5","put/pb4/t64/r8/l3/grid0":"47c3a22395d84c72602c88ce","put/'
    'pb4/t64/r8/l3/grid1":"47c3a22395d84c72602c88ce","put/pb4/t64/r8/l3/put":"7d7e751ead26baaf68ca59a8","put/pb4/t64/r8/l3/pu'
    'tdoor0":"47c3a22395d84c72602c88ce","put/pb4/t64/r8/l3/putdoor1":"47c3a22395d84c72602c88ce","put/pb4/t64/r8/l3/serial":"4'
    '7c3a22395d84c72602c88ce","put/pb4/t7/r1/l0/grid0":"1699f118d8a1ecc7033f73b8","put/pb4/t7/r1/l0/grid1":"1699f118d8a1ecc70'
    '33f73b8","put/pb4/t7/r1/l0/put":"12e8251e13f15ef23cf62632","put/pb4/t7/r1/l0/putdoor0":"1699f118d8a1ecc7033f73b8","put/p'
    'b4/t7/r1/l0/putdoor1":"1699f118d8a1ecc7033f73b8","put/pb4/t7/r1/l0/serial":"1699f118d8a1ecc7033f73b8","put/pb4/t7/r1/l3/'
    'grid0":"b0e0a6bc25d06092a9efde84","put/pb4/t7/r1/l3/grid1":"b0e0a6bc25d06092a9efde84","put/pb4/t7/r1/l3/put":"a6309d1f30'
    'b01bc6efccb802","put/pb4/t7/r1/l3/putdoor0":"b0e0a6bc25d06092a9efde84","put/pb4/t7/r1/l3/putdoor1":"b0e0a6bc25d06092a9ef'
    'de84","put/pb4/t7/r1/l3/serial":"b0e0a6bc25d06092a9efde84","put/pb4/t7/r48/l0/grid0":"3806ecac1a4459351f03335d","put/pb4'
    '/t7/r48/l0/grid1":"3806ecac1a4459351f03335d","put/pb4/t7/r48/l0/put":"ea6dbcbbe2dd76f5775ae78f","put/pb4/t7/r48/l0/putdo'
    'or0":"3806ecac1a4459351f03335d","put/pb4/t7/r48/l0/putdoor1":"3806ecac1a4459351f03335d","put/pb4/t7/r48/l0/serial":"3806'
    'ecac1a4459351f03335d","put/pb4/t7/r48/l3/grid0":"9236fad3bd619ad466ecc46b","put/pb4/t7/r48/l3/grid1":"9236fad3bd619ad466'
    'ecc46b","put/pb4/t7/r48/l3/put":"9d67d25eba745ac0d945cf83","put/pb4/t7/r48/l3/putdoor0":"9236fad3bd619ad466ecc46b","put/'
    'pb4/t7/r48/l3/putdoor1":"9236fad3bd619ad466ecc46b","put/pb4/t7/r48/l3/serial":"9236fad3bd619ad466ecc46b","put/pb4/t7/r8/'
    'l0/grid0":"4a7c4f6a529425b0cf517378","put/pb4/t7/r8/l0/grid1":"4a7c4f6a529425b0cf517378","put/pb4/t7/r8/l0/put":"4044c84'
    '606175ece4ddb21ef","put/pb4/t7/r8/l0/putdoor0":"4a7c4f6a529425b0cf517378","put/pb4/t7/r8/l0/putdoor1":"4a7c4f6a529425b0c'
    'f517378","put/pb4/t7/r8/l0/serial":"4a7c4f6a529425b0cf517378","put/pb4/t7/r8/l3/grid0":"490db8c666103d2022eab99a","put/p'
    'b4/t7/r8/l3/grid1":"490db8c666103d2022eab99a","put/pb4/t7/r8/l3/put":"b774d48b99dc6146d75b9254","put/pb4/t7/r8/l3/putdoo'
    'r0":"490db8c666103d2022eab99a","put/pb4/t7/r8/l3/putdoor1":"490db8c666103d2022eab99a","put/pb4/t7/r8/l3/serial":"490db8c'
    '666103d2022eab99a","tail/pb2/t64/r1/host/grid0":"9ce556e61e065021cb2d4de6","tail/pb2/t64/r1/host/grid1":"9ce556e61e06502'
    '1cb2d4de6","tail/pb2/t64/r1/host/serial":"9ce556e61e065021cb2d4de6","tail/pb2/t64/r1/last/grid0":"38476e7baccebf9630a773'
    'e6","tail/pb2/t64/r1/last/grid1":"38476e7baccebf9630a773e6","tail/pb2/t64/r1/last/serial":"38476e7baccebf9630a773e6","ta'
    'il/pb2/t64/r1/peers/grid0":"8ea11886a7660bf62bdc5274","tail/pb2/t64/r1/peers/grid1":"8ea11886a7660bf62bdc5274","tail/pb2'
    '/t64/r1/peers/serial":"8ea11886a7660bf62bdc5274","tail/pb2/t64/r1/peers/wait_add":"375e5964e5236a6107ff7d70","tail/pb2/t'
    '64/r1/peerscpu/grid0":"73934e4a515b2d36d963875b","tail/pb2/t64/r1/peerscpu/grid1":"73934e4a515b2d36d963875b","tail/pb2/t'
    '64/r1/peerscpu/serial":"73934e4a515b2d36d963875b","tail/pb2/t64/r1/peerscpu/wait_add":"1995dc8188c973a1881feaf9","tail/p'
    'b2/t64/r1/seat0cpu/grid0":"4a3b6ff32bfacc85e4534b1a","tail/pb2/t64/r1/seat0cpu/grid1":"4a3b6ff32bfacc85e4534b1a","tail/p'
    'b2/t64/r1/seat0cpu/serial":"4a3b6ff32bfacc85e4534b1a","tail/pb2/t64/r1/seat1/grid0":"89485c3caf6d5c7d6daf583f","tail/pb2'
    '/t64/r1/seat1/grid1":"89485c3caf6d5c7d6daf583f","tail/pb2/t64/r1/seat1/serial":"89485c3caf6d5c7d6daf583f","tail/pb2/t64/'
    'r48/host/grid0":"41e6555b6d46a4fbe847cf6e","tail/pb2/t64/r48/host/grid1":"41e6555b6d46a4fbe847cf6e","tail/pb2/t64/r48/ho'
    'st/serial":"41e6555b6d46a4fbe847cf6e","tail/pb2/t64/r48/last/grid0":"90a439c24849288684ed3d8c","tail/pb2/t64/r48/last/gr'
    'id1":"90a439c24849288684ed3d8c","tail/pb2/t64/r48/last/serial":"90a439c24849288684ed3d8c","tail/pb2/t64/r48/peers/grid0"'
    ':"b6c9ec22b27c29261c7a892b","tail/pb2/t64/r48/peers/grid1":"b6c9ec22b27c29261c7a892b","tail/pb2/t64/r48/peers/serial":"b'
    '6c9ec22b27c29261c7a892b","tail/pb2/t64/r48/peers/wait_add":"dc1d9002495244fa54756aab","tail/pb2/t64/r48/peerscpu/grid0":'
    '"dd42c7bf44a99f19867c3c32","tail/pb2/t64/r48/peerscpu/grid1":"dd42c7bf44a99f19867c3c32","tail/pb2/t64/r48/peerscpu/seria'
    'l":"dd42c7bf44a99f19867c3c32","tail/pb2/t64/r48/peerscpu/wait_add":"9971055550f4565431d5c948","tail/pb2/t64/r48/seat0cpu'
    '/grid0":"d633c7c7f441c0cb93ef1f46","tail/pb2/t64/r48/seat0cpu/grid1":"d633c7c7f441c0cb93ef1f46","tail/pb2/t64/r48/seat0c'
    'pu/serial":"d633c7c7f441c0cb93ef1f46","tail/pb2/t64/r48/seat1/grid0":"c5ef5fa891c60f4bcad0c378","tail/pb2/t64/r48/seat1/'
    'grid1":"c5ef5fa891c60f4bcad0c378","tail/pb2/t64/r48/seat1/serial":"c5ef5fa891c60f4bcad0c378","tail/pb2/t64/r8/host/grid0'
    '":"86043e2456306270afa23f65","tail/pb2/t64/r8/host/grid1":"86043e2456306270afa23f65","tail/pb2/t64/r8/host/serial":"8604'
    '3e2456306270afa23f65","tail/pb2/t64/r8/last/grid0":"d6548a5c37031c9b69279a38","tail/pb2/t64/r8/last/grid1":"d6548a5c3703'
    '1c9b69279a38","tail/pb2/t64/r8/last/serial":"d6548a5c37031c9b69279a38","tail/pb2/t64/r8/peers/grid0":"4f7d8ed3158b7de4fd'
    '2bc53f","tail/pb2/t64/r8/peers/grid1":"4f7d8ed3158b7de4fd2bc53f","tail/pb2/t64/r8/peers/serial":"4f7d8ed3158b7de4fd2bc53'
    'f","tail/pb2/t64/r8/peers/wait_add":"6b06713614cf08d596f746a3","tail/pb2/t64/r8/peerscpu/grid0":"3fe7866f80da3a935495625'
    'b","tail/pb2/t64/r8/peerscpu/grid1":"3fe7866f80da3a935495625b","tail/pb2/t64/r8/peerscpu/serial":"3fe7866f80da3a93549562'
    '5b","tail/pb2/t64/r8/peerscpu/wait_add":"3f9e90c1239fca921bf002bd","tail/pb2/t64/r8/seat0cpu/grid0":"a6d9bf70df4e2188c72'
    '1e81d","tail/pb2/t64/r8/seat0cpu/grid1":"a6d9bf70df4e2188c721e81d","tail/pb2/t64/r8/seat0cpu/serial":"a6d9bf70df4e2188c7'
    '21e81d","tail/pb2/t64/r8/seat1/grid0":"9dccba1ad57595c521f56fa2","tail/pb2/t64/r8/seat1/grid1":"9dccba1ad57595c521f56fa2'
    '","tail/pb2/t64/r8/seat1/serial":"9dccba1ad57595c521f56fa2","tail/pb2/t7/r1/host/grid0":"094c72dd25f769b722814c8b","tail'
    '/pb2/t7/r1/host/grid1":"094c72dd25f769b722814c8b","tail/pb2/t7/r1/host/serial":"094c72dd25f769b722814c8b","tail/pb2/t7/r'
    '1/last/grid0":"9e71bca3a5af41332b90fe13","tail/pb2/t7/r1/last/grid1":"9e71bca3a5af41332b90fe13","tail/pb2/t7/r1/last/ser'
    'ial":"9e71bca3a5af41332b90fe13","tail/pb2/t7/r1/peers/grid0":"abcda873384e257da0590abc","tail/pb2/t7/r1/peers/grid1":"ab'
    'cda873384e257da0590abc","tail/pb2/t7/r1/peers/serial":"abcda873384e257da0590abc","tail/pb2/t7/r1/peers/wait_add":"d5f886'
    '57c628adbc4c854213","tail/pb2/t7/r1/peerscpu/grid0":"b9b254edb4057c4f906e857d","tail/pb2/t7/r1/peerscpu/grid1":"b9b254ed'
    'b4057c4f906e857d","tail/pb2/t7/r1/peerscpu/serial":"b9b254edb4057c4f906e857d","tail/pb2/t7/r1/peerscpu/wait_add":"6f176a'
    '9c719efa0411ffd0e3","tail/pb2/t7/r1/seat0cpu/grid0":"89c540e35cf67dfe61e468b3","tail/pb2/t7/r1/seat0cpu/grid1":"89c540e3'
    '5cf67dfe61e468b3","tail/pb2/t7/r1/seat0cpu/serial":"89c540e35cf67dfe61e468b3","tail/pb2/t7/r1/seat1/grid0":"f0e5d23e79d7'
    'c5e130e1287a","tail/pb2/t7/r1/seat1/grid1":"f0e5d23e79d7c5e130e1287a","tail/pb2/t7/r1/seat1/serial":"f0e5d23e79d7c5e130e'
    '1287a","tail/pb2/t7/r48/host/grid0":"201b94f9643b2e7b3d4e9138","tail/pb2/t7/r48/host/grid1":"201b94f9643b2e7b3d4e9138","'
    'tail/pb2/t7/r48/host/serial":"201b94f9643b2e7b3d4e9138","tail/pb2/t7/r48/last/grid0":"033053caff30f26afde2f8ba","tail/pb'
    '2/t7/r48/last/grid1":"033053caff30f26afde2f8ba","tail/pb2/t7/r48/last/serial":"033053caff30f26afde2f8ba","tail/pb2/t7/r4'
    '8/peers/grid0":"de3628921118e3cafef91bef","tail/pb2/t7/r48/peers/grid1":"de3628921118e3cafef91bef","tail/pb2/t7/r48/peer'
    's/serial":"de3628921118e3cafef91bef","tail/pb2/t7/r48/peers/wait_add":"e2583a37be5a0c4d1d436e7f","tail/pb2/t7/r48/peersc'
    'pu/grid0":"a39a21ebb1fa32af219a7d7e","tail/pb2/t7/r48/peerscpu/grid1":"a39a21ebb1fa32af219a7d7e","tail/pb2/t7/r48/peersc'
    'pu/serial":"a39a21ebb1fa32af219a7d7e","tail/pb2/t7/r48/peerscpu/wait_add":"e52c68eaacd99fc4f186511f","tail/pb2/t7/r48/se'
    'at0cpu/grid0":"043e48d56f839b6bfea4d900","tail/pb2/t7/r48/seat0cpu/grid1":"043e48d56f839b6bfea4d900","tail/pb2/t7/r48/se'
    'at0cpu/serial":"043e48d56f839b6bfea4d900","tail/pb2/t7/r48/seat1/grid0":"ce7f8dc3c6a16f9171bfef54","tail/pb2/t7/r48/seat'
    '1/grid1":"ce7f8dc3c6a16f9171bfef54","tail/pb2/t7/r48/seat1/serial":"ce7f8dc3c6a16f9171bfef54","tail/pb2/t7/r8/host/grid0'
    '":"a85ac6890d6c59103d21a64a","tail/pb2/t7/r8/host/grid1":"a85ac6890d6c59103d21a64a","tail/pb2/t7/r8/host/serial":"a85ac6'
    '890d6c59103d21a64a","tail/pb2/t7/r8/last/grid0":"d5d61599ca342097aadda4f6","tail/pb2/t7/r8/last/grid1":"d5d61599ca342097'
    'aadda4f6","tail/pb2/t7/r8/last/serial":"d5d61599ca342097aadda4f6","tail/pb2/t7/r8/peers/grid0":"f7ac82f508b8a2cffc0370a4'
    '","tail/pb2/t7/r8/peers/grid1":"f7ac82f508b8a2cffc0370a4","tail/pb2/t7/r8/peers/serial":"f7ac82f508b8a2cffc0370a4","tail'
    '/pb2/t7/r8/peers/wait_add":"400b80e611edc6e6b41400a7","tail/pb2/t7/r8/peerscpu/grid0":"f6c5e148a2c9a26f113e6f05","tail/p'
    'b2/t7/r8/peerscpu/grid1":"f6c5e148a2c9a26f113e6f05","tail/pb2/t7/r8/peerscpu/serial":"f6c5e148a2c9a26f113e6f05","tail/pb'
    '2/t7/r8/peerscpu/wait_add":"2642b3dfe06240c45b1a2044","tail/pb2/t7/r8/seat0cpu/grid0":"4408ea3321b80e47bd65f503","tail/p'
    'b2/t7/r8/seat0cpu/grid1":"4408ea3321b80e47bd65f503","tail/pb2/t7/r8/seat0cpu/serial":"4408ea3321b80e47bd65f503","tail/pb'
    '2/t7/r8/seat1/grid0":"bcc26b8cc93dd4c59f4bf648","tail/pb2/t7/r8/seat1/grid1":"bcc26b8cc93dd4c59f4bf648","tail/pb2/t7/r8/'
    'seat1/serial":"bcc26b8cc93dd4c59f4bf648","tail/pb4/t64/r1/host/grid0":"3585c459b48fc3f6705ebc50","tail/pb4/t64/r1/host/g'
    'rid1":"3585c459b48fc3f6705ebc50","tail/pb4/t64/r1/host/serial":"3585c459b48fc3f6705ebc50","tail/pb4/t64/r1/last/grid0":"'
    '3c96de55559fabfaba15598a","tail/pb4/t64/r1/last/grid1":"3c96de55559fabfaba15598a","tail/pb4/t64/r1/last/serial":"3c96de5'
    '5559fabfaba15598a","tail/pb4/t64/r1/peers/grid0":"809b0cd9bb64e7ec7f2176aa","tail/pb4/t64/r1/peers/grid1":"809b0cd9bb64e'
    '7ec7f2176aa","tail/pb4/t64/r1/peers/serial":"809b0cd9bb64e7ec7f2176aa","tail/pb4/t64/r1/peers/wait_add":"75f11445821674d'
    '546e01e10","tail/pb4/t64/r1/peerscpu/grid0":"7eff14bcfb7c31da72bf13da","tail/pb4/t64/r1/peerscpu/grid1":"7eff14bcfb7c31d'
    'a72bf13da","tail/pb4/t64/r1/peerscpu/serial":"7eff14bcfb7c31da72bf13da","tail/pb4/t64/r1/peerscpu/wait_add":"3dd110b9852'
    'd8e98a4651e89","tail/pb4/t64/r1/seat0cpu/grid0":"1e1bfb3d8994c93f413364b0","tail/pb4/t64/r1/seat0cpu/grid1":"1e1bfb3d899'
    '4c93f413364b0","tail/pb4/t64/r1/seat0cpu/serial":"1e1bfb3d8994c93f413364b0","tail/pb4/t64/r1/seat1/grid0":"8354559d2654c'
    '255dd9460a5","tail/pb4/t64/r1/seat1/grid1":"8354559d2654c255dd9460a5","tail/pb4/t64/r1/seat1/serial":"8354559d2654c255dd'
    '9460a5","tail/pb4/t64/r48/host/grid0":"92f48fb923f9d3f3c6a284ab","tail/pb4/t64/r48/host/grid1":"92f48fb923f9d3f3c6a284ab'
    '","tail/pb4/t64/r48/host/serial":"92f48fb923f9d3f3c6a284ab","tail/pb4/t64/r48/last/grid0":"5cbe1f461e82b849640227c7","ta'
    'il/pb4/t64/r48/last/grid1":"5cbe1f461e82b849640227c7","tail/pb4/t64/r48/last/serial":"5cbe1f461e82b849640227c7","tail/pb'
    '4/t64/r48/peers/grid0":"c64dd80529e00d32f845b7f4","tail/pb4/t64/r48/peers/grid1":"c64dd80529e00d32f845b7f4","tail/pb4/t6'
    '4/r48/peers/serial":"c64dd80529e00d32f845b7f4","tail/pb4/t64/r48/peers/wait_add":"d2e95e967613ecaac29d12ae","tail/pb4/t6'
    '4/r48/peerscpu/grid0":"55ec796d2d83f44f8e0603c2","tail/pb4/t64/r48/peerscpu/grid1":"55ec796d2d83f44f8e0603c2","tail/pb4/'
    't64/r48/peerscpu/serial":"55ec796d2d83f44f8e0603c2","tail/pb4/t64/r48/peerscpu/wait_add":"13f382f85d2a4186de675df1","tai'
    'l/pb4/t64/r48/seat0cpu/grid0":"9c6facbc90b73b5de53fac71","tail/pb4/t64/r48/seat0cpu/grid1":"9c6facbc90b73b5de53fac71","t'
    'ail/pb4/t64/r48/seat0cpu/serial":"9c6facbc90b73b5de53fac71","tail/pb4/t64/r48/seat1/grid0":"64d99de01a6e70b680ff1476","t'
    'ail/pb4/t64/r48/seat1/grid1":"64d99de01a6e70b680ff1476","tail/pb4/t64/r48/seat1/serial":"64d99de01a6e70b680ff1476","tail'
    '/pb4/t64/r8/host/grid0":"3b98b2b546e648a91c8a2ad1","tail/pb4/t64/r8/host/grid1":"3b98b2b546e648a91c8a2ad1","tail/pb4/t64'
    '/r8/host/serial":"3b98b2b546e648a91c8a2ad1","tail/pb4/t64/r8/last/grid0":"50b789b17509f71779581c18","tail/pb4/t64/r8/las'
    't/grid1":"50b789b17509f71779581c18","tail/pb4/t64/r8/last/serial":"50b789b17509f71779581c18","tail/pb4/t64/r8/peers/grid'
    '0":"1bb2f301fc7250860f28d497","tail/pb4/t64/r8/peers/grid1":"1bb2f301fc7250860f28d497","tail/pb4/t64/r8/peers/serial":"1'
    'bb2f301fc7250860f28d497","tail/pb4/t64/r8/peers/wait_add":"ad7c947788250b2ad49708d9","tail/pb4/t64/r8/peerscpu/grid0":"2'
    'f60622540b9933a685f8774","tail/pb4/t64/r8/peerscpu/grid1":"2f60622540b9933a685f8774","tail/pb4/t64/r8/peerscpu/serial":"'
    '2f60622540b9933a685f8774","tail/pb4/t64/r8/peerscpu/wait_add":"b801b0610fc73886f16b0be0","tail/pb4/t64/r8/seat0cpu/grid0'
    '":"a8566a57b83a8342fda781eb","tail/pb4/t64/r8/seat0cpu/grid1":"a8566a57b83a8342fda781eb","tail/pb4/t64/r8/seat0cpu/seria'
    'l":"a8566a57b83a8342fda781eb","tail/pb4/t64/r8/seat1/grid0":"8e58d1acce920a33a99afe5f","tail/pb4/t64/r8/seat1/grid1":"8e'
    '58d1acce920a33a99afe5f","tail/pb4/t64/r8/seat1/serial":"8e58d1acce920a33a99afe5f","tail/pb4/t7/r1/host/grid0":"5990454ac'
    '79659ffb9f970ff","tail/pb4/t7/r1/host/grid1":"5990454ac79659ffb9f970ff","tail/pb4/t7/r1/host/serial":"5990454ac79659ffb9'
    'f970ff","tail/pb4/t7/r1/last/grid0":"1e53d5de7c24f5d783ed4e92","tail/pb4/t7/r1/last/grid1":"1e53d5de7c24f5d783ed4e92","t'
    'ail/pb4/t7/r1/last/serial":"1e53d5de7c24f5d783ed4e92","tail/pb4/t7/r1/peers/grid0":"dc6dd1da4c233fe8b0f835cf","tail/pb4/'
    't7/r1/peers/grid1":"dc6dd1da4c233fe8b0f835cf","tail/pb4/t7/r1/peers/serial":"dc6dd1da4c233fe8b0f835cf","tail/pb4/t7/r1/p'
    'eers/wait_add":"97a54b7bd902309c4ddb75fa","tail/pb4/t7/r1/peerscpu/grid0":"51576c6b73a3b4c3ca2b32a0","tail/pb4/t7/r1/pee'
    'rscpu/grid1":"51576c6b73a3b4c3ca2b32a0","tail/pb4/t7/r1/peerscpu/serial":"51576c6b73a3b4c3ca2b32a0","tail/pb4/t7/r1/peer'
    'scpu/wait_add":"31377838d5298e82fbed5caf","tail/pb4/t7/r1/seat0cpu/grid0":"4ccb96d670239e986e8f6adb","tail/pb4/t7/r1/sea'
    't0cpu/grid1":"4ccb96d670239e986e8f6adb","tail/pb4/t7/r1/seat0cpu/serial":"4ccb96d670239e986e8f6adb","tail/pb4/t7/r1/seat'
    '1/grid0":"ba89160c17fe2c171c14c36d","tail/pb4/t7/r1/seat1/grid1":"ba89160c17fe2c171c14c36d","tail/pb4/t7/r1/seat1/serial'
    '":"ba89160c17fe2c171c14c36d","tail/pb4/t7/r48/host/grid0":"7a5d76172fe94fdb76f21af4","tail/pb4/t7/r48/host/grid1":"7a5d7'
    '6172fe94fdb76f21af4","tail/pb4/t7/r48/host/serial":"7a5d76172fe94fdb76f21af4","tail/pb4/t7/r48/last/grid0":"e019f88f37ad'
    '52739abd712b","tail/pb4/t7/r48/last/grid1":"e019f88f37ad52739abd712b","tail/pb4/t7/r48/last/serial":"e019f88f37ad52739ab'
    'd712b","tail/pb4/t7/r48/peers/grid0":"f49f565b38c0b1720d7fdd8b","tail/pb4/t7/r48/peers/grid1":"f49f565b38c0b1720d7fdd8b"'
    ',"tail/pb4/t7/r48/peers/serial":"f49f565b38c0b1720d7fdd8b","tail/pb4/t7/r48/peers/wait_add":"51c5860edfb623032c35ee6e","'
    'tail/pb4/t7/r48/peerscpu/grid0":"5a97cf568d819634f72539e7","tail/pb4/t7/r48/peerscpu/grid1":"5a97cf568d819634f72539e7","'
    'tail/pb4/t7/r48/peerscpu/serial":"5a97cf568d819634f72539e7","tail/pb4/t7/r48/peerscpu/wait_add":"fbfc321520217012415ff47'
    'e","tail/pb4/t7/r48/seat0cpu/grid0":"b97536bc7778202e938bcb6c","tail/pb4/t7/r48/seat0cpu/grid1":"b97536bc7778202e938bcb6'
    'c","tail/pb4/t7/r48/seat0cpu/serial":"b97536bc7778202e938bcb6c","tail/pb4/t7/r48/seat1/grid0":"32ac878c150c1445f400cf98"'
    ',"tail/pb4/t7/r48/seat1/grid1":"32ac878c150c1445f400cf98","tail/pb4/t7/r48/seat1/serial":"32ac878c150c1445f400cf98","tai'
    'l/pb4/t7/r8/host/grid0":"1d5485ba6fb48bda076f31c1","tail/pb4/t7/r8/host/grid1":"1d5485ba6fb48bda076f31c1","tail/pb4/t7/r'
    '8/host/serial":"1d5485ba6fb48bda076f31c1","tail/pb4/t7/r8/last/grid0":"d302d5307acb6989509d3efd","tail/pb4/t7/r8/last/gr'
    'id1":"d302d5307acb6989509d3efd","tail/pb4/t7/r8/last/serial":"d302d5307acb6989509d3efd","tail/pb4/t7/r8/peers/grid0":"26'
    '9fc62627cb652b8e8ddd72","tail/pb4/t7/r8/peers/grid1":"269fc62627cb652b8e8ddd72","tail/pb4/t7/r8/peers/serial":"269fc6262'
    '7cb652b8e8ddd72","tail/pb4/t7/r8/peers/wait_add":"5f17503ab345a0173ce28830","tail/pb4/t7/r8/peerscpu/grid0":"1a401eb7ba8'
    '6cb064bcd71f9","tail/pb4/t7/r8/peerscpu/grid1":"1a401eb7ba86cb064bcd71f9","tail/pb4/t7/r8/peerscpu/serial":"1a401eb7ba86'
    'cb064bcd71f9","tail/pb4/t7/r8/peerscpu/wait_add":"5592b283a1639001147e371b","tail/pb4/t7/r8/seat0cpu/grid0":"e33289a036d'
    'c81fc94b0826d","tail/pb4/t7/r8/seat0cpu/grid1":"e33289a036dc81fc94b0826d","tail/pb4/t7/r8/seat0cpu/serial":"e33289a036dc'
    '81fc94b0826d","tail/pb4/t7/r8/seat1/grid0":"0a8ad75e063c1a18fd7d8619","tail/pb4/t7/r8/seat1/grid1":"0a8ad75e063c1a18fd7d'
    '8619","tail/pb4/t7/r8/seat1/serial":"0a8ad75e063c1a18fd7d8619"}}'
)


def test_n2_captured_exchange_endpoint_launches_and_kernel_bytes_are_identical_to_aba092c47(tmp_path):
    def flat(d, p=""):
        for k, v in d.items():
            if isinstance(v, dict):
                yield from flat(v, p + k + "/")
            else:
                yield p + k, v

    want = dict(flat(json.loads("".join(GOLDEN_XCHG_ABA092C47_JSON))))
    got = dict(flat(json.loads(json.dumps(golden.xchg_golden_snapshot(str(tmp_path)), sort_keys=True))))
    assert len(want) >= 419 and any(k.startswith("order/") for k in want)
    diff = [k for k in sorted(set(want) | set(got)) if got.get(k) != want.get(k)]
    assert not diff, f"N=2 captured exchange differs from aba092c47 at {len(diff)} keys, first {diff[:5]}"
    assert golden.NO_H_SEEN[0] > 0                                            # (FORMHP-ARRIVED: some seat had nothing to compute and was told so)


# ======================================================================================================================
# formhp-pfcompact-1106: FORMHP-PFCOMPACT leaves every dense seat's bytes alone
# ======================================================================================================================
#: (N=2 re-taken 06.11. on the line HEAD 290d19f43 without this branch: unchanged, b5c6b3a979dfdce2bc1575f2)
#: sha256[:24] of (host window, every peer window, total) after one 3-chunk prefill round, frozen on 9e05f1d5c (HEAD before
#: FORMHP-PFCOMPACT, build machine 06.11.) -- N=2 and N=4, every seat dense
PFCOMPACT_DENSE_WINDOW_HASH = {2: "b5c6b3a979dfdce2bc1575f2", 4: "e9424065edbc23c5f5ec4295"}


def _prefill_window_hash(peers, compact_cards=None):
    import hashlib

    from flliper.srt.layers.moe import formhp_prefill_compact as pcm

    g = _geo4(peers=peers)
    _f, ex = _make4(g)
    if compact_cards is not None:
        # the policy on these cards gives no compact seat: the exchange must stay the dense one, byte for byte
        assert pcm.apply_compact_seats(ex[0], compact_cards, lambda: None, env={}) == ()
        assert ex[0].compact_peers == ()
    gen = torch.Generator().manual_seed(11)
    rows = 8
    h = torch.randn(rows, HIDDEN, generator=gen).to(torch.bfloat16)
    ids = torch.randint(0, 512, (rows, TOP_K), generator=gen, dtype=torch.int32)
    w = torch.rand(rows, TOP_K, generator=gen)
    plan = plan_chunks(rows, 3)
    total = torch.randn(rows, HIDDEN, generator=gen)
    for k, (s, c) in enumerate(plan):
        for peer in g.seat_order:
            ex[0].place_request_chunk(peer, h[s:s + c], ids[s:s + c], w[s:s + c], 42, 5, k, plan.n_chunks, deadline_s=5.0)
        if k >= 2:
            ex[0].collect_chunk(42, 5, k - 2, plan, total, deadline_s=5.0)
        for seat, peer in enumerate(g.seat_order):
            hr, _ir, wr, _n = ex[peer].await_request(42, 5, k, deadline_s=5.0)
            ex[peer].send_partial(hr.float() * (0.5 + seat) + wr[:, :1], 42, 5, k, plan.n_chunks, deadline_s=5.0)
    for k in (1, 2):
        ex[0].collect_chunk(42, 5, k, plan, total, deadline_s=5.0)
    d = hashlib.sha256()
    for r in (0, *peers):
        d.update(ex[r].window.numpy().tobytes())
    d.update(total.numpy().tobytes())
    return d.hexdigest()[:24]


def test_pfcompact_n2_and_dense_n4_windows_are_byte_identical_to_9e05f1d5c():
    assert _prefill_window_hash((1, 2)) == PFCOMPACT_DENSE_WINDOW_HASH[2]
    assert _prefill_window_hash((1, 2), compact_cards=CARDS4[:2]) == PFCOMPACT_DENSE_WINDOW_HASH[2]  # 2x 3080: no compact seat
    assert _prefill_window_hash((1, 2, 7, 9)) == PFCOMPACT_DENSE_WINDOW_HASH[4]
