# SPDX-License-Identifier: Apache-2.0
"""formhp-v100-1106 (S5e): the V100s carry the rest by capacity with <= 128 per layer -- the 5090 / 3080s take a heavy layer's excess
and hand the same number back on light layers (rebalance_capped), so the CPU tier stays EMPTY whenever the V100s have the room;
the x4's prefill hits are computed by the x16 MIRROR where it has room, else by a CPU-tier PREFILL COPY (the host's prefill view),
in decode by the x4 itself; only a truly missing room leaves a CPU rest, named."""

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import pytest
import torch

import formhp_wp11_kit as kit
from flliper.srt import formhp_construct as fc
from flliper.srt import formhp_layer_slots as ls
from flliper.srt import formhp_placement as fp
from flliper.srt import formhp_worker_forward as fw
from flliper.srt.layers.moe import formhp_control as ctl
from flliper.srt.layers.moe.formhp_exchange import FormhpExchangeGeometry, FormhpExchangeV2, plan_chunks
from flliper.srt.layers.moe.formhp_tier_map import ExpertTierMap
from flliper.srt.layers.moe.formhp_transport import FabricTransport, InProcessFabric

L, E = 48, 512


def _heat(seed=230):
    """A prior whose per-layer concentration varies a lot (the 230ee layer slots: host 91..130, rest up to 261)."""
    rng = np.random.default_rng(seed)
    alpha = np.linspace(0.6, 2.4, L)[rng.permutation(L)]
    return np.floor(np.stack([rng.pareto(a, size=E) for a in alpha]) * 1000 + 1)


def test_the_real_230ee_numbers_leave_no_cpu_expert():
    # 230ee: host 109 per layer (5232 expert-layers), peers 134 (6432 each); the V100s ~14.5 GiB each = ~117 per layer (5616)
    tp = {0: 109 * L, 1: 134 * L, 2: 134 * L}
    rest = L * E - sum(tp.values())
    assert rest == 135 * L
    v = fc.fill_external((tp[0], tp[1], tp[2], 117 * L, 117 * L), 2, L * E, ((3, 4),))
    units = {0: v[0], 1: v[1], 2: v[2], 4: v[3], 5: v[4]}
    assert units[4] + units[5] == rest
    plan = ls.allocate_layer_slots(_heat(), units, num_experts=E, top_k=10, layer_caps={4: 128, 5: 128})
    assert (np.asarray(plan.counts[fp.TIER_CPU]) == 0).all()  # every expert in VRAM
    assert int(np.asarray(plan.counts[4]).max()) <= 128 and int(np.asarray(plan.counts[5]).max()) <= 128
    for t in units:
        assert int(np.asarray(plan.counts[t]).sum()) == units[t]  # the card totals unchanged
    assert "capped_to_cpu" not in plan.metrics
    tb = fp.deal_placement(_heat(), units, E, L, layer_capacity=plan.layer_capacity(), cold_tiers=(4, 5))
    tb.validate()
    h = _heat()
    for l in range(L):  # heat order: 5090 > 3080s > x16 > x4 in every layer
        row = tb.tier_of[l]
        x16, x4 = h[l][row == 4], h[l][row == 5]
        warm = h[l][np.isin(row, (0, 1, 2))]
        if x16.size and warm.size:
            assert x16.max() <= warm.min()
        if x4.size and x16.size:
            assert x4.max() <= x16.min()


def test_the_capped_rebalance_keeps_totals_and_moves_the_peak_to_the_3080s():
    pc = [np.array([100, 100, 100, 100]), np.array([100, 100, 100, 100]), np.array([160, 60, 100, 90])]  # 3080, 3080, V100
    out = ls.rebalance_capped(pc, [None, None, 128])
    assert int(out[2].max()) <= 128 and [int(x.sum()) for x in out] == [400, 400, 410]
    assert (sum(out) == sum(pc)).all()  # every layer's block unchanged
    stuck = ls.rebalance_capped([np.array([1, 1]), np.array([200, 120])], [None, 128])  # no room anywhere: stays, named later
    assert int(stuck[1][0]) == 200


def test_too_little_v100_room_leaves_a_named_cpu_rest():
    units = {0: 109 * L, 1: 134 * L, 2: 134 * L, 4: 40 * L, 5: 40 * L}  # 80 of the 135 per layer
    plan = ls.allocate_layer_slots(_heat(), units, num_experts=E, top_k=10, layer_caps={4: 128, 5: 128})
    cpu = np.asarray(plan.counts[fp.TIER_CPU])
    assert int(cpu.sum()) == L * E - sum(units.values()) and int(cpu.min()) >= 0  # the unavoidable rest, nothing more


def test_mirror_where_room_else_cpu_copy_named():
    h = _heat()
    cap = {0: 109, 1: 134, 2: 134, 4: 100, 5: 35}  # x16 100 own: room 28 per layer for the x4's 35
    t = fp.deal_placement(h, cap, E, L, cold_tiers=(4, 5))
    mir, cop, line = fc.plan_prefill_mirror(t, ((3, 4),), holder_units={3: 128 * L})
    assert all(len(mir[l]) == 28 for l in range(L)) and all(len(cop[l]) == 7 for l in range(L))
    for l in range(L):  # the hottest of the x4's experts are mirrored, the colder 7 get CPU copies
        assert max(h[l][cop[l]]) <= min(h[l][mir[l]])
        assert set(mir[l]) | set(cop[l]) == set(np.flatnonzero(t.tier_of[l] == 5).tolist())
    assert "mirror_layers=48 mirrored=1344 cpu_prefill_copies=336" in line
    mir2, cop2, _ = fc.plan_prefill_mirror(t, ((3, 4),), holder_units={3: 100 * L + 100})  # budget: only 100 mirrored in total
    assert sum(len(v) for v in mir2.values()) == 100 and sum(len(v) for v in cop2.values()) == 35 * L - 100


def _maps(seed=0):
    """kit's model: host 3, 3080s 2 + 2, x16 2 (tier 4), x4 2 (tier 5), cpu 1; prefill copies of ONE x4 expert per layer (the other is
    mirrored on the x16)."""
    counts = {0: 3, 1: 2, 2: 2, 4: 2, 5: 2, 3: 1}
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
    live = ExpertTierMap.from_placement(fp.PlacementTables(tier_of, slot_of, cpu_row, counts, "s5e"), device="cpu")
    mirrored = {l: [int(np.flatnonzero(tier_of[l] == 5)[0])] for l in range(kit.L)}
    copies = {l: {int(np.flatnonzero(tier_of[l] == 5)[1]): 1} for l in range(kit.L)}  # row 1 behind the one CPU row
    view = live.set_prefill_copies(copies)
    return live, view, mirrored, copies


def _pass(arenas, tmap, tiers, layer, h, ids, w, only=None):
    cls = tmap.classify(layer, ids)
    out = torch.zeros(h.shape[0], kit.H)
    for t in tiers:
        s, w_ = fw.tier_inputs(cls, t, w)
        if only is not None and t in only:  # the x16's prefill view holds only the MIRRORED experts of tier 5
            keep = torch.isin(ids.long(), torch.tensor(only[t][layer]))
            s, w_ = torch.where(keep, s, -1), torch.where(keep, w_, 0.0)
        out += fw.reference_masked_partial(arenas[t].apply, layer, h, s, w_)
    return out


def test_tier5_prefill_hits_go_to_the_x16_mirror_or_the_cpu_copy_decode_to_the_x4():
    live, view, mirrored, copies = _maps()
    assert live.prefill_view() is view and view.prefill_view() is view and live.has_prefill_copies()
    weights = kit.make_weights("exact")
    arenas = {t: kit.Arena(t, live, weights) for t in live.tiers}
    arenas_pf_cpu = kit.Arena(3, view, weights)  # the CPU arena WITH the copy rows (append_prefill_copies)
    base = dict(host_rank=0, peers=(1, 2, 3, 4), hidden_size=kit.H, top_k=kit.K, dtype_bytes=2, max_decode_rows=4,
                prefill_sub_chunk_rows=4, buffer_depth=4, layers_per_round=kit.L, window_bytes=1)
    p = FormhpExchangeGeometry(**base)
    base["window_bytes"] = max(p.required_host_window_bytes, p.required_peer_window_bytes)
    g = FormhpExchangeGeometry(**base)
    fab = InProcessFabric()
    ex = {r: FormhpExchangeV2(FabricTransport(fab, r), g, r, dtype=torch.bfloat16) for r in (0, 1, 2, 3, 4)}
    ex[0].set_prefill_peers((1, 2, 3))
    for T, rnd in ((3, 1), (10, 2), (2, 3)):
        for layer in range(kit.L):
            h = kit.make_h(rnd, layer, T)
            ids, wt = kit.make_route(rnd, layer, T)
            plan = plan_chunks(T, g.prefill_sub_chunk_rows)
            prefill = g.is_prefill_window(T, plan.n_chunks)
            if prefill:  # the host classifies with the prefill view: the copies are CPU rows
                host = _pass({0: arenas[0], 3: arenas_pf_cpu}, view, (0, 3), layer, h, ids, wt)
            else:
                host = _pass(arenas, live, (0, 3), layer, h, ids, wt)
            total = host.clone()
            ex[0].send_request(h, ids.to(torch.int32), wt, rnd, layer)
            for k, (s0, c) in enumerate(plan):
                for r in (ex[0].prefill_peers if prefill else (1, 2, 3, 4)):
                    hr, ir, wr, n = ex[r].await_request(rnd, layer, k, deadline_s=5.0)
                    if r == 3 and prefill:  # x16: own tier 4 + the mirrored tier-5 experts
                        part = _pass(arenas, live, (4, 5), layer, hr, ir, wr, only={5: mirrored})
                    else:
                        part = _pass(arenas, live, {1: (1,), 2: (2,), 3: (4,), 4: (5,)}[r], layer, hr, ir, wr)
                    ex[r].send_partial(part, rnd, layer, k, n, deadline_s=5.0)
                ex[0].collect_chunk(rnd, layer, k, plan, total, deadline_s=0.5)
            want = kit.dense_reference(weights, layer, h, ids, wt, with_shared=False)
            assert torch.equal(total, want), f"round {rnd} layer {layer}"


def test_the_prefill_view_follows_table_records_and_the_copy_rows_are_never_a_spare():
    live, view, _mirrored, copies = _maps()
    e = int(np.flatnonzero(live.tier_of[0].numpy() == 3)[0])  # the one CPU expert of layer 0 goes to the host, slot 3
    cells = np.array([[0, e, 0, 3, -1]], np.int32)
    ctl.apply_cells(live, cells)
    assert int(view.tier_of[0, e]) == 0 and int(view.slot_of[0, e]) == 3  # the view followed
    ce = next(iter(copies[0]))
    assert int(view.tier_of[0, ce]) == 3 and int(view.cpu_row[0, ce]) == 1 and int(live.tier_of[0, ce]) == 5
    from flliper.srt.layers.moe import formhp_swap_cascade as sc

    drv = sc.CascadeSwapDriver.__new__(sc.CascadeSwapDriver)
    drv.pinned_cpu_rows = {0: {1}}
    assert drv._claimed_cpu() == {0: {1}}
    drv.cpu_rows_claimed = lambda: {0: {5}, 2: {0}}
    assert drv._claimed_cpu() == {0: {1, 5}, 2: {0}}


def test_append_prefill_copies_rows_behind_the_arena():
    class Src:
        def __init__(self):
            self.done = []

        def native_expert(self, l, e):
            from types import SimpleNamespace

            return SimpleNamespace(gate=("g", l, e), up=("u", l, e), down=("d", l, e))

        def layer_done(self, l):
            self.done.append(l)

    import flliper.srt.formhp_expert_format as ef

    class Fmt:
        @staticmethod
        def ggml_from_native(g, u, d):
            return ("row", g[1], g[2])

    orig = ef.current
    ef.current = lambda: Fmt
    try:
        ar = {0: ["a", "b"], 1: ["c"]}
        rows = fc.append_prefill_copies(ar, Src(), {0: [7, 9], 2: [4]})
    finally:
        ef.current = orig
    assert rows == {0: {7: 2, 9: 3}, 2: {4: 0}} and ar[0][2:] == [("row", 0, 7), ("row", 0, 9)] and ar[2] == [("row", 2, 4)]
