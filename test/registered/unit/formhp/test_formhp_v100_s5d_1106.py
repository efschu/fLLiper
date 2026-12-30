# SPDX-License-Identifier: Apache-2.0
"""formhp-v100-1106 (S5d): the PREFILL MIRROR (the x16 V100 holds and computes the x4 V100's experts in prefill windows, the x4
computes them in decode), the BAR1 route of a V100 window (put / flag fence / device pointer, CUDA mocked), a V100 with 0 units,
the named room_caps=none line."""

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

import ctypes
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import pytest
import torch

import formhp_wp11_kit as kit
from flliper.srt import formhp_construct as fc
from flliper.srt import formhp_layer_slots as ls
from flliper.srt import formhp_placement as fp
from flliper.srt import formhp_topology as topo
from flliper.srt import formhp_worker_forward as fw
from flliper.srt.layers.moe import formhp_lane as fl
from flliper.srt.layers.moe import formhp_v100_host as vh
from flliper.srt.layers.moe.formhp_exchange import FormhpExchangeGeometry, FormhpExchangeV2, plan_chunks
from flliper.srt.layers.moe.formhp_tier_map import ExpertTierMap
from flliper.srt.layers.moe.formhp_transport import FabricTransport, InProcessFabric

CARDS = ("prefill=1;prefill=1;kernel=sm70_nvfp4_fp16,prefill=1,swaps=0,lane_d=0,pull=0,vram=16384;"
         "kernel=sm70_nvfp4_fp16,prefill=0,swaps=0,lane_d=0,pull=0,vram=16384")


# ------------------------------------------------------------------------------------------------------------------ mirror: plan
def test_the_x4_is_mirrored_by_the_x16_and_the_plan_fits_both_on_the_x16(monkeypatch):
    cards = topo.parse_peer_cards(CARDS, 4)
    assert topo.prefill_mirrors(cards) == {2: (3,)}
    with pytest.raises(ValueError, match="no preceding prefill seat"):
        topo.prefill_mirrors(topo.parse_peer_cards("prefill=1;prefill=1;kernel=sm70_nvfp4_fp16,prefill=0", 3))
    # fill: the whole rest must fit the holder; split by capacity (the x4's share = its decode load)
    # S5e: the rest BY CAPACITY over both V100s (no "whole rest on the holder"), what exceeds them stays CPU
    assert fc.fill_external((140, 130, 128, 120, 60), 2, 512, ((3, 4),)) == (140, 130, 128, 76, 38)
    assert fc.fill_external((140, 130, 128, 100, 60), 2, 512, ((3, 4),)) == (140, 130, 128, 72, 42)
    assert fc.fill_external((100, 100, 100, 100, 60), 2, 512, ((3, 4),)) == (100, 100, 100, 100, 60)  # 52 stay CPU
    assert fc.fill_external((200, 200, 200, 120, 60), 2, 512, ((3, 4),)) == (200, 200, 200, 0, 0)  # 0 units: nothing left
    monkeypatch.setenv(topo.PEER_CARDS_ENV, CARDS)
    assert fc._mirror_cards(3, topo.external_cards(2, env={topo.PEER_CARDS_ENV: CARDS, topo.EXTERNAL_PEERS_ENV: "2"})) == ((3, 4),)
    # S5e: the default posts (5090: 76 slots) no longer refuse -- the V100s carry the rest by capacity, the mirror where room is
    b0 = fc.solve_boot_plan(fc.BootInputs(budgets_mib=(32607, 20480, 20480, 16384, 16384), external_cards=2, prefill_mirror=((3, 4),)))
    assert b0.tables.capacity[3] == 0 and any("prefill-mirror" in n for n in b0.notes) and any("cpu_rest" in n for n in b0.notes)
    inp = fc.BootInputs(budgets_mib=(40000, 20480, 20480, 16384, 16384), external_cards=2, prefill_mirror=((3, 4),))
    b = fc.solve_boot_plan(inp)
    t = b.tables
    cap = t.capacity
    tp = cap[0] + cap[1] + cap[2]
    assert cap[4] + cap[5] == 512 - tp and abs(cap[4] - cap[5]) <= 1  # the rest, split by capacity
    per_layer = t.layer_counts(4) + t.layer_counts(5)
    assert int(per_layer.max()) <= 128 and t.capacity[5] > 0 and t.capacity[3] == 0
    assert any("room_caps=none" in n for n in b.notes)  # S5d: the room rebudget is not wired for boot 1, named


def test_a_v100_with_zero_units_gets_an_empty_tier_by_name():
    rng = np.random.default_rng(3)
    heat = np.floor(rng.pareto(1.2, size=(6, 64)) * 100)
    units = {0: 24 * 6, 1: 20 * 6, 2: 20 * 6, 4: 0, 5: 0}  # 64 per layer on the 5090 / 3080s: nothing left for the V100s
    plan = ls.allocate_layer_slots(heat, units, num_experts=64)
    assert int(plan.counts[4].sum()) == 0 and int(plan.counts[5].sum()) == 0 and plan.metrics["zero_unit_tiers"] == 2.0
    assert (plan.counts[fp.TIER_CPU] == 0).all()
    t = fp.deal_placement(heat, {0: 24, 1: 20, 2: 20, 4: 0, 5: 0}, 64, 6, layer_capacity=plan.layer_capacity(), cold_tiers=(5,))
    t.validate()
    m = ExpertTierMap.from_placement(t, device="cpu")
    assert m.n_peers == 4 and int((m.tier_of == 4).sum()) == 0  # the tier exists (classify masks) and holds nothing
    u = fp.deal_placement(heat, {0: 24, 1: 20, 2: 20, 4: 0, 5: 0}, 64, 6)
    u.validate()


# ------------------------------------------------------------------------------------------------------------------ mirror: protocol
def _map6(seed=0):
    """kit's model (4 layers, 12 experts) over host 3, 3080s 2 + 2, x16 2 (tier 4), x4 1 (tier 5), cpu 2."""
    counts = {0: 3, 1: 2, 2: 2, 4: 2, 5: 1, 3: 2}
    rng = np.random.default_rng(seed)
    tier_of = np.full((kit.L, kit.E), 3, np.uint8)
    slot_of = np.full((kit.L, kit.E), -1, np.int16)
    cpu_row = np.full((kit.L, kit.E), -1, np.int32)
    for layer in range(kit.L):
        order = rng.permutation(kit.E)
        pos = 0
        for tier in fp.gpu_tiers(4):
            ch = order[pos: pos + counts[tier]]
            tier_of[layer, ch] = tier
            slot_of[layer, ch] = np.arange(counts[tier], dtype=np.int16)
            pos += counts[tier]
        cold = order[pos:]
        cpu_row[layer, cold] = np.arange(cold.size, dtype=np.int32)
    return ExpertTierMap.from_placement(fp.PlacementTables(tier_of, slot_of, cpu_row, counts, "s5d"), device="cpu")


def _pass(arenas, tmap, tiers, layer, h, ids, w):
    """A card's expert pass over ``tiers`` (the V100 peer's g2l view: decode = its own tier, prefill = + the mirrored tier)."""
    cls = tmap.classify(layer, ids)
    out = torch.zeros(h.shape[0], kit.H)
    for t in tiers:
        s, w_ = fw.tier_inputs(cls, t, w)
        out += fw.reference_masked_partial(arenas[t].apply, layer, h, s, w_)
    return out


def test_a_tier5_lookup_is_computed_by_seat2_in_prefill_and_by_seat3_in_decode():
    tmap = _map6()
    weights = kit.make_weights("exact")
    arenas = {t: kit.Arena(t, tmap, weights) for t in tmap.tiers}
    base = dict(host_rank=0, peers=(1, 2, 3, 4), hidden_size=kit.H, top_k=kit.K, dtype_bytes=2, max_decode_rows=4,
                prefill_sub_chunk_rows=4, buffer_depth=4, layers_per_round=kit.L, window_bytes=1)
    p = FormhpExchangeGeometry(**base)
    base["window_bytes"] = max(p.required_host_window_bytes, p.required_peer_window_bytes)
    g = FormhpExchangeGeometry(**base)
    fab = InProcessFabric()
    ex = {r: FormhpExchangeV2(FabricTransport(fab, r), g, r, dtype=torch.bfloat16) for r in (0, 1, 2, 3, 4)}
    cards = topo.parse_peer_cards(CARDS, 4)
    fl.apply_prefill_seats(ex[0], cards)
    assert ex[0].prefill_peers == (1, 2, 3)
    decode_tiers = {1: (1,), 2: (2,), 3: (4,), 4: (5,)}
    prefill_tiers = {1: (1,), 2: (2,), 3: (4, 5), 4: ()}  # the x16 (rank 3, seat 2) computes tier 5 in prefill
    for T, rnd in ((3, 1), (10, 2), (2, 3)):  # a decode round, a 3-chunk prefill round, a decode round (the x4 again)
        for layer in range(kit.L):
            h = kit.make_h(rnd, layer, T)
            ids, wt = kit.make_route(rnd, layer, T)
            plan = plan_chunks(T, g.prefill_sub_chunk_rows)
            prefill = g.is_prefill_window(T, plan.n_chunks)
            host = _pass(arenas, tmap, (0, 3), layer, h, ids, wt)
            total = host.clone()
            ex[0].send_request(h, ids.to(torch.int32), wt, rnd, layer)
            serving = ex[0].prefill_peers if prefill else (1, 2, 3, 4)
            for k, (s0, c) in enumerate(plan):
                for r in serving:
                    hr, ir, wr, n = ex[r].await_request(rnd, layer, k, deadline_s=5.0)
                    tiers = prefill_tiers[r] if prefill else decode_tiers[r]
                    ex[r].send_partial(_pass(arenas, tmap, tiers, layer, hr, ir, wr), rnd, layer, k, n, deadline_s=5.0)
                ex[0].collect_chunk(rnd, layer, k, plan, total, deadline_s=0.5)
            want = kit.dense_reference(weights, layer, h, ids, wt, with_shared=False)
            assert torch.equal(total, want), f"layer {layer} T {T}"


def test_the_handshake_of_the_holder_lists_both_tiers_and_the_x4_only_its_own(tmp_path):
    from flliper.srt.layers.moe.formhp_control import geometry_with_control

    base = dict(host_rank=0, peers=(1, 2, 3, 4), hidden_size=2560, top_k=10, dtype_bytes=2, max_decode_rows=8,
                prefill_sub_chunk_rows=2048, buffer_depth=2, layers_per_round=48, window_bytes=1)
    p = FormhpExchangeGeometry(**base)
    base["window_bytes"] = max(p.required_host_window_bytes, p.required_peer_window_bytes)
    g = geometry_with_control(FormhpExchangeGeometry(**base), vh.boot_max_cells())
    rng = np.random.default_rng(8)
    heat = np.floor(rng.pareto(1.2, size=(48, 512)) * 1000)
    t = fp.deal_placement(heat, {0: 130, 1: 130, 2: 130, 4: 82, 5: 40}, 512, 48, cold_tiers=(5,))
    tm = ExpertTierMap.from_placement(t, device="cpu")
    kw = dict(geometry=g, boot_id="b", tier_map=tm, max_cells=vh.boot_max_cells(), counter_base=0,
              host_window={"kind": "shm", "path": "h", "size": g.window_bytes}, peer_window={"kind": "bar1"}, board_path="b",
              board_world=5, model_dir="m", deadline_s=1.0, host_timeout_s=1.0)
    h3 = vh.build_handshake(rank=3, prefill=True, prefill_tiers=(5,), **kw)
    h4 = vh.build_handshake(rank=4, prefill=False, **kw)
    assert h3["prefill_tiers"] == [5] and "prefill_tiers" not in h4
    for L in range(48):
        e4 = set(np.flatnonzero(t.tier_of[L] == 4).tolist())
        e5 = set(np.flatnonzero(t.tier_of[L] == 5).tolist())
        assert set(h3["experts"][str(L)]) == e4 | e5 and set(h4["experts"][str(L)]) == e5
    with pytest.raises(vh.V100JoinError, match="prefill_tiers"):
        vh.build_handshake(rank=4, prefill=False, prefill_tiers=(4,), **kw)


# ------------------------------------------------------------------------------------------------------------------ BAR1 route (mocked)
class _MockCuda:
    """barlink_bar1._Cuda's calls the route makes, on host memory: UVA = the host address is the device pointer; every async copy is
    applied at once in issue order (a stream's order), recorded for the order check."""

    def __init__(self):
        self.calls = []

    def register_io(self, address, length):
        self.calls.append(("register_io", address, length))

    def dev_ptr(self, host_address):
        return host_address

    def memcpy_async(self, dst, src, n, stream):
        ctypes.memmove(dst, src, n)
        self.calls.append(("copy", dst, n))

    def memcpy(self, dst, src, n):
        ctypes.memmove(dst, src, n)

    def unregister(self, address):
        self.calls.append(("unregister", address))
        return True

    def sync(self):
        pass


class _Mapped:
    def __init__(self, n):
        self.buf = ctypes.create_string_buffer(n)
        self.address = ctypes.addressof(self.buf)
        self.closed = False

    def close(self):
        self.closed = True


def test_the_bar1_route_puts_flags_behind_the_payload_and_exposes_the_device_pointer():
    maps = []

    def mapper(path, length, offset):
        assert path == "/sys/bus/pci/devices/0000:14:00.0/resource1_wc" and offset == 0x40000
        maps.append(_Mapped(length))
        return maps[-1]

    cu = _MockCuda()
    rw = {"kind": "bar1", "bdf": "0000:14:00.0", "bar1_offset": 0x40000 + 0x100, "size": 1 << 16, "runs": 1}
    r = vh.PeerBar1Mapping.map(rw, cuda=cu, mapper=mapper, stream=None)
    lead = 0x100
    assert r.host_addr == maps[0].address + lead and r.graph_window_ptr(3) == maps[0].address + lead
    assert cu.calls[0] == ("register_io", maps[0].address, (1 << 16) + lead)
    payload = torch.arange(64, dtype=torch.uint8)
    r.stage(payload)
    r.put(3, payload.data_ptr(), 64, offset=128)
    r.set_flag(3, 8, 0xDEADBEEF)
    assert [c[0] for c in cu.calls[1:]] == ["copy", "copy"] and cu.calls[1][1] < cu.calls[2][1] + 10**9  # payload, then flag
    assert cu.calls[1][1] == r.dev_ptr + 128 and cu.calls[2][1:] == (r.dev_ptr + 8, 4)
    assert r.read(128, 64) == bytes(range(64)) and int.from_bytes(r.read(8, 4), "little") == 0xDEADBEEF
    out = torch.zeros(64, dtype=torch.uint8)
    r.get(3, 128, out)
    assert torch.equal(out, payload)
    with pytest.raises(vh.V100JoinError, match="overrun"):
        r.set_flag(3, (1 << 16) - 2, 1)
    with pytest.raises(vh.V100JoinError, match="not the staged payload"):
        r.put(3, 12345, 64)
    # as a route of the host's routed transport: puts / flags / the graph pointer go through it
    from flliper.srt.layers.moe.formhp_transport import RoutedExchangeTransport

    class _Own:
        def local_window(self, n):
            return torch.zeros(n, dtype=torch.uint8)

        def stage(self, t):
            pass

        def read_flag(self, off):
            return 0

    rt = RoutedExchangeTransport(0, _Own(), {})
    vh.attach_external_route(rt, 3, r)
    assert rt.graph_window_ptr(3) == r.dev_ptr and rt.put_parts(3, 0, (0, 0, 1, 1), ()) is False  # no C++ put: the packed path
    p2 = torch.full((16,), 7, dtype=torch.uint8)
    rt.stage(p2)
    rt.put(3, p2.data_ptr(), 16, 256)
    rt.set_flag(3, 12, 5)
    assert r.read(256, 16) == bytes([7] * 16) and int.from_bytes(r.read(12, 4), "little") == 5
    r.close()
    assert maps[0].closed and cu.calls[-1][0] == "unregister"
