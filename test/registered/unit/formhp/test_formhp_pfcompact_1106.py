# SPDX-License-Identifier: Apache-2.0
"""formhp-pfcompact-1106 FORMHP-PFCOMPACT: per-seat row compaction of Form B prefill windows (layers/moe/formhp_prefill_compact.py).

Pinned here, CPU only, no CUDA:
  * the compact ROWS word (bit 31 | dense rows << 16 | n) and its refusals; a dense header can never carry bit 31;
  * ``rows_hit`` / ``compact_plan`` against a Python loop (ascending hit rows, n, masked / out-of-range ids hit nothing);
  * a FOUR-seat fake fabric (2x 3080 dense, V100 x16 dense push, V100 x4 COMPACT push) driving 3-chunk prefill windows on the
    kit's exact model: the total equals the dense reference bit for bit and equals the same round with the x4 dense, byte for
    byte -- for random routes, for ZERO hit rows and for EVERY row a hit; in the serial collect and in the arrival-order collect
    (3080s pulled); the x4 receives exactly the hit rows; decode windows stay dense;
  * the refusals by name (pulled seat, non-peer, peer exchange, a dense partial from a compact seat, a wrong n, no put, a peer
    without the compact form);
  * the seat policy (``FLLIPER_FORMHP_PF_COMPACT`` auto / off / list, ``prefill_rows``);
  * the Triton put kernel under TRITON_INTERPRET=1 writes exactly the bytes of the torch packer (0 / some / all rows).
"""

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=40, suite="base-a-test-cpu")

import os
import subprocess
import sys
import textwrap

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import pytest
import torch

import formhp_wp11_kit as kit
from flliper.srt import formhp_placement as fp
from flliper.srt import formhp_topology as topo
from flliper.srt import formhp_worker_forward as fw
from flliper.srt.layers.moe import formhp_prefill_compact as pc
from flliper.srt.layers.moe.formhp_exchange import (
    FormhpExchangeGeometry,
    FormhpExchangeV2,
    FormhpHeaderMismatch,
    FormhpShapeMismatch,
    plan_chunks,
)
from flliper.srt.layers.moe.formhp_tier_map import ExpertTierMap

PEERS = (1, 2, 7, 9)  # seats 0..3: 3080a, 3080b, V100 x16 (rank 7), V100 x4 (rank 9)
X16, X4 = 7, 9
CODE = {1: 1, 2: 2, 7: 4, 9: 5}


# ======================================================================================================================
# 1. the header word
# ======================================================================================================================
def test_rows_word_round_trips_and_refuses_by_name():
    for c, n in ((1, 0), (1, 1), (2048, 0), (2048, 17), (2048, 2048), (pc.MAX_DENSE_ROWS, pc.MAX_DENSE_ROWS)):
        w = pc.encode_rows(c, n)
        assert w & pc.COMPACT_BIT and pc.decode_rows(w) == (c, n) and w < 2**32
    for dense in (1, 7, 2048, pc.MAX_DENSE_ROWS):
        assert pc.decode_rows(dense) is None  # a dense header never sets bit 31
    with pytest.raises(pc.FormhpCompactError, match="dense rows 0"):
        pc.encode_rows(0, 0)
    with pytest.raises(pc.FormhpCompactError, match="compact rows 5 outside 0..4"):
        pc.encode_rows(4, 5)
    with pytest.raises(pc.FormhpCompactError, match="dense rows 32768"):
        pc.encode_rows(32768, 1)
    w = (7, 2, 3, pc.encode_rows(6, 2))
    assert pc.check_words(w, seq=7, chunk_k=2, dense_rows=6, where="t", stride=8) == (6, 2, 3)
    signed = tuple(x - 2**32 if x >= 2**31 else x for x in w)  # the C++ / int32 header reads
    assert pc.check_words(signed, seq=7, chunk_k=2, dense_rows=6, where="t", stride=8) == (6, 2, 3)
    with pytest.raises(pc.FormhpCompactError, match="stale landing"):
        pc.check_words(w, seq=8, chunk_k=2, dense_rows=6, where="t", stride=8)
    with pytest.raises(pc.FormhpCompactError, match="DENSE header"):
        pc.check_words((7, 2, 3, 6), seq=7, chunk_k=2, dense_rows=6, where="t", stride=8)
    with pytest.raises(pc.FormhpCompactError, match="the plan says 5"):
        pc.check_words(w, seq=7, chunk_k=2, dense_rows=5, where="t", stride=8)
    with pytest.raises(pc.FormhpCompactError, match="outside 1..4"):
        pc.check_words(w, seq=7, chunk_k=2, dense_rows=None, where="t", stride=4)


# ======================================================================================================================
# 2. hit rows and the plan
# ======================================================================================================================
def test_rows_hit_and_plan_match_a_python_loop():
    gen = torch.Generator().manual_seed(3)
    E = 40
    tier_row = torch.randint(0, 6, (E,), generator=gen).to(torch.uint8)
    ids = torch.randint(0, E, (37, 4), generator=gen, dtype=torch.int32)
    ids[3, :] = -1  # a masked verify row
    ids[5, 1] = E + 3  # out of range: hits nothing here
    for code in range(6):
        hit = pc.rows_hit(tier_row, ids, code)
        want = [any(0 <= int(e) < E and int(tier_row[int(e)]) == code for e in row) for row in ids]
        assert hit.tolist() == want
        ridx, n = pc.compact_plan(hit)
        rows = [r for r, x in enumerate(want) if x]
        assert int(n[0]) == len(rows) and ridx[: len(rows)].tolist() == rows
        assert sorted(ridx.tolist()) == list(range(37))
    none = torch.zeros(5, dtype=torch.bool)
    ridx, n = pc.compact_plan(none)
    assert int(n[0]) == 0 and ridx.tolist() == [0, 1, 2, 3, 4]


def test_scatter_dense_is_the_dense_add_bit_for_bit_signed_zero_included():
    total = torch.tensor([[-0.0, 1.0], [2.0, -0.0], [-0.0, -0.0]])
    dense_part = torch.tensor([[0.0, 0.0], [0.5, 0.25], [0.0, 0.0]])  # the peer's dense partial: +0.0 where it has no hit
    a = total.clone()
    a += dense_part
    b = total.clone()
    b += pc.scatter_dense(dense_part[1:2].clone(), torch.tensor([1, 0, 2]), 1, 3)
    assert torch.equal(a.view(torch.int32), b.view(torch.int32))  # -0.0 + +0.0 = +0.0 on both paths
    assert torch.equal(pc.scatter_dense(torch.zeros(0, 2), torch.tensor([0, 1, 2]), 0, 3), torch.zeros(3, 2))


# ======================================================================================================================
# 3. a four-seat fake fabric
# ======================================================================================================================
class _Fabric:
    def __init__(self):
        self.windows = {}


class _Put:
    def __init__(self, fabric, rank, pull=False):
        self.fabric, self.rank, self._pending = fabric, rank, None
        self.pull_partials = bool(pull)

    def stage(self, t):
        self._pending = t

    def put(self, dst, source_ptr, nbytes, offset=0):
        assert source_ptr == self._pending.data_ptr() and nbytes == self._pending.numel()
        self.fabric.windows[dst][offset: offset + nbytes] = self._pending

    def set_flag(self, dst, offset, value):
        self.fabric.windows[dst][offset: offset + 4].view(torch.uint32).fill_(value % 2**32)

    def read_flag(self, offset):
        return int(self.fabric.windows[self.rank][offset: offset + 4].view(torch.uint32).item())

    def get(self, src, offset, out, stream=None):
        flat = out.view(torch.uint8).reshape(-1)
        flat.copy_(self.fabric.windows[src][offset: offset + flat.numel()])


def _tier_map4(seed=0, counts=None):
    """kit's 4-layer / 12-expert model dealt over host + FOUR partners + cpu (a random permutation per layer)."""
    counts = counts or {fp.TIER_HOST: 3, 1: 2, 2: 2, 4: 2, 5: 1, fp.TIER_CPU: 2}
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
    tables = fp.PlacementTables(tier_of, slot_of, cpu_row, counts, "pfcompact-test")
    tables.validate()
    return ExpertTierMap.from_placement(tables, device="cpu")


def _geo(sub=3, max_dec=2):
    base = dict(host_rank=0, peers=PEERS, hidden_size=kit.H, top_k=kit.K, dtype_bytes=2, max_decode_rows=max_dec,
                prefill_sub_chunk_rows=sub, buffer_depth=2, layers_per_round=kit.L, window_bytes=1)
    p = FormhpExchangeGeometry(**base)
    base["window_bytes"] = max(p.required_host_window_bytes, p.required_peer_window_bytes)
    return FormhpExchangeGeometry(**base)


def _world(geo, pull=False):
    fab = _Fabric()
    ex = {}
    for r in (0, *PEERS):
        ex[r] = FormhpExchangeV2(_Put(fab, r, pull=pull and r in (0, 1, 2)), geo, r, dtype=torch.bfloat16)
        fab.windows[r] = ex[r].window
    if ex[0].pull:
        ex[0].set_push_peers([X16, X4])  # the V100s push (PeerCard pull=0), the 3080s are pulled
    return fab, ex


def _route(layer, T, tmap, mode, seed):
    """Top-K distinct ids per row: ``random`` (kit), ``none`` (never an x4 expert), ``all`` (every row one x4 expert)."""
    ids, wt = kit.make_route(seed, layer, T)
    x4 = [e for e in range(kit.E) if int(tmap.tier_of[layer, e]) == CODE[X4]]
    other = [e for e in range(kit.E) if e not in x4]
    g = torch.Generator().manual_seed(77 + layer + 13 * seed)
    if mode == "none":
        ids = torch.stack([torch.tensor(other)[torch.randperm(len(other), generator=g)[: kit.K]] for _ in range(T)])
    elif mode == "all":
        rows = []
        for _ in range(T):
            rest = torch.tensor(other)[torch.randperm(len(other), generator=g)[: kit.K - 1]]
            rows.append(torch.cat([torch.tensor(x4[:1]), rest])[torch.randperm(kit.K, generator=g)])
        ids = torch.stack(rows)
    return ids.to(torch.int64), wt


def _partial(arena, tmap, layer, h, ids, w, code):
    cls = tmap.classify(layer, ids.to(torch.int64))
    s, w_ = fw.tier_inputs(cls, code, w)
    return fw.reference_masked_partial(arena.apply, layer, h, s, w_)


def _run_round(geo, tmap, arenas, *, compact, pull, mode, T=8, round_no=3, seed=0):
    """One prefill round over every layer, chunk by chunk (puts, peers, collects interleaved like the credit allows). Returns
    (totals per layer, rows the x4 received per (layer, chunk), the host exchange)."""
    _fab, ex = _world(geo, pull=pull)
    if compact:
        ex[0].set_compact_peers({X4: CODE[X4]}, lambda: tmap)
    totals, got_rows = {}, {}
    for layer in range(kit.L):
        h = kit.make_h(seed, layer, T)
        ids, wt = _route(layer, T, tmap, mode, seed)
        ids32 = ids.to(torch.int32)
        plan = plan_chunks(T, geo.prefill_sub_chunk_rows)
        assert plan.n_chunks >= 2 or T > geo.max_decode_rows
        cls = tmap.classify(layer, ids)
        host = torch.zeros(T, kit.H)
        for t in (fp.TIER_HOST, fp.TIER_CPU):
            s, w_ = fw.tier_inputs(cls, t, wt)
            host += fw.reference_masked_partial(arenas[t].apply, layer, h, s, w_)
        total = host.clone()
        for k, (s0, c) in enumerate(plan):
            for peer in geo.seat_order:
                ex[0].place_request_chunk(peer, h[s0: s0 + c], ids32[s0: s0 + c], wt[s0: s0 + c], round_no, layer, k, plan.n_chunks,
                                          deadline_s=5.0)
            if k >= geo.buffer_depth:
                ex[0].collect_chunk(round_no, layer, k - geo.buffer_depth, plan, total, deadline_s=5.0)
            for peer in reversed(geo.seat_order):
                code = CODE[peer]
                if peer == X4:
                    hr, ir, wr, n, dense, is_c = ex[peer].await_request_compact(round_no, layer, k, deadline_s=5.0)
                    assert n == plan.n_chunks and dense == c and is_c == compact
                    got_rows[(layer, k)] = (hr.clone(), ir.clone(), wr.clone())
                    part = _partial(arenas[code], tmap, layer, hr, ir, wr, code)
                    if is_c:
                        ex[peer].send_partial_compact(part, round_no, layer, k, plan.n_chunks, c, deadline_s=5.0)
                    else:
                        ex[peer].send_partial(part, round_no, layer, k, plan.n_chunks, deadline_s=5.0)
                    continue
                hr, ir, wr, n = ex[peer].await_request(round_no, layer, k, deadline_s=5.0)
                ex[peer].send_partial(_partial(arenas[code], tmap, layer, hr, ir, wr, code), round_no, layer, k, plan.n_chunks,
                                      deadline_s=5.0)
        for k in range(max(0, plan.n_chunks - geo.buffer_depth), plan.n_chunks):
            ex[0].collect_chunk(round_no, layer, k, plan, total, deadline_s=5.0)
        totals[layer] = total
        want = kit.dense_reference(kit_weights(), layer, h, ids, wt, with_shared=False)
        assert torch.equal(total, want), f"layer {layer}: total differs from the dense reference"
    return totals, got_rows, ex[0]


_W = None


def kit_weights():
    global _W
    if _W is None:
        _W = kit.make_weights("exact")
    return _W


def _arenas(tmap):
    return {t: kit.Arena(t, tmap, kit_weights()) for t in tmap.tiers}


@pytest.mark.parametrize("pull", [False, True], ids=["serial-collect", "arrival-collect"])
@pytest.mark.parametrize("mode", ["random", "none", "all"])
def test_four_seats_one_compact_sum_is_the_dense_reference_and_the_dense_round_byte_for_byte(mode, pull):
    tmap = _tier_map4()
    geo = _geo()
    arenas = _arenas(tmap)
    dense, rows_d, _h = _run_round(geo, tmap, arenas, compact=False, pull=pull, mode=mode)
    comp, rows_c, hx = _run_round(geo, tmap, arenas, compact=True, pull=pull, mode=mode)
    for layer in dense:
        assert torch.equal(dense[layer].view(torch.int32), comp[layer].view(torch.int32)), f"layer {layer} not byte-identical"
    # the x4 got exactly the rows whose top-k hit its experts, in ascending order
    sent = dense_rows = 0
    for (layer, k), (hr, ir, wr) in rows_c.items():
        hd, idd, wd = rows_d[(layer, k)]
        hit = pc.rows_hit(tmap.tier_of[layer], idd, CODE[X4])
        assert torch.equal(hr, hd[hit]) and torch.equal(ir, idd[hit]) and torch.equal(wr, wd[hit])
        sent += int(hit.sum())
        dense_rows += int(hd.shape[0])
    st = hx.compact_stats
    seat = _geo().seat_of(X4)
    assert st.by_seat[seat][1] == sent and st.by_seat[seat][2] == dense_rows
    if mode == "none":
        assert sent == 0
    if mode == "all":
        assert sent == dense_rows
    assert "seat3=chunks:" in st.line() and st.sync_puts == 0  # CPU tensors: no sync path counted
    assert not hx._compact_puts  # every compact put was collected
    if pull:  # the arrival-order collect served the chunks (3080s pulled, the V100s through _push_read)
        assert hx.pull and hx.push_peers == (X16, X4) and hx.stats.get("arrival_collects", 0) == kit.L * 3
    else:
        assert not hx.pull and not hx.stats.get("arrival_collects")


def test_a_decode_window_to_a_compact_seat_stays_dense():
    tmap = _tier_map4()
    geo = _geo()
    _f, ex = _world(geo)
    ex[0].set_compact_peers({X4: CODE[X4]}, lambda: tmap)
    h = kit.make_h(0, 1, 2)
    ids, wt = kit.make_route(0, 1, 2)
    ex[0].send_request(h, ids.to(torch.int32), wt, 5, 1, deadline_s=5.0)
    hr, ir, _wr, n, dense, is_c = ex[X4].await_request_compact(5, 1, 0, deadline_s=5.0)
    assert not is_c and dense == 2 and n == 1 and torch.equal(hr, h)


def test_compact_refusals_are_named():
    tmap = _tier_map4()
    geo = _geo()
    _f, ex = _world(geo, pull=True)
    with pytest.raises(FormhpShapeMismatch, match=r"compact peers \[1\] would PULL"):
        ex[0].set_compact_peers({1: 1}, lambda: tmap)
    with pytest.raises(FormhpShapeMismatch, match=r"compact peers \[5\] are not peers"):
        ex[0].set_compact_peers({5: 4}, lambda: tmap)
    with pytest.raises(FormhpShapeMismatch, match="set on the host exchange"):
        ex[X4].set_compact_peers({X4: 5}, lambda: tmap)
    with pytest.raises(FormhpShapeMismatch, match="need the host's prefill tier map"):
        ex[0].set_compact_peers({X4: 5})
    ex[0].set_compact_peers({}, None)  # off: allowed, nothing compact
    assert ex[0].compact_peers == () and ex[0].compact_stats is None

    def window_with(answer):
        _f, ex = _world(geo)
        ex[0].set_compact_peers({X4: CODE[X4]}, lambda: tmap)
        T = 5  # plan (3, 2)
        h = kit.make_h(0, 0, T)
        ids, wt = _route(0, T, tmap, "all", 0)
        plan = plan_chunks(T, 3)
        for peer in geo.seat_order:
            ex[0].place_request_chunk(peer, h[:3], ids[:3].to(torch.int32), wt[:3], 1, 0, 0, plan.n_chunks, deadline_s=5.0)
        for peer in geo.seat_order:
            if peer == X4:
                answer(ex[peer], plan)
                continue
            hr, *_ = ex[peer].await_request(1, 0, 0, deadline_s=5.0)
            ex[peer].send_partial(torch.zeros(3, kit.H), 1, 0, 0, plan.n_chunks, deadline_s=5.0)
        return ex[0], plan

    def dense_answer(e, plan):  # a peer that ignores the compact form and answers dense rows
        e.await_request_compact(1, 0, 0, deadline_s=5.0)
        e.send_partial(torch.zeros(3, kit.H), 1, 0, 0, plan.n_chunks, deadline_s=5.0)

    hx, plan = window_with(dense_answer)
    with pytest.raises(FormhpHeaderMismatch, match="DENSE header"):
        hx.collect_chunk(1, 0, 0, plan, torch.zeros(5, kit.H), deadline_s=5.0)

    def short_answer(e, plan):  # one row less than the host sent
        hr, ir, wr, n, dense, _c = e.await_request_compact(1, 0, 0, deadline_s=5.0)
        e.send_partial_compact(torch.zeros(hr.shape[0] - 1, kit.H), 1, 0, 0, n, dense, deadline_s=5.0)

    hx, plan = window_with(short_answer)
    with pytest.raises(FormhpHeaderMismatch, match="answered 2 rows, the host sent 3"):
        hx.collect_chunk(1, 0, 0, plan, torch.zeros(5, kit.H), deadline_s=5.0)

    def ok_answer(e, plan):
        hr, ir, wr, n, dense, _c = e.await_request_compact(1, 0, 0, deadline_s=5.0)
        e.send_partial_compact(torch.zeros(hr.shape[0], kit.H), 1, 0, 0, n, dense, deadline_s=5.0)

    hx, plan = window_with(ok_answer)
    hx._compact_puts.clear()  # the host lost its record of the put
    with pytest.raises(FormhpHeaderMismatch, match="without a compact put"):
        hx.collect_chunk(1, 0, 0, plan, torch.zeros(5, kit.H), deadline_s=5.0)

    # a peer without the compact form (the V100 peer before its patch, a 3080) refuses the header by name, never misreads it
    _f, ex = _world(geo)
    ex[0].set_compact_peers({X4: CODE[X4]}, lambda: tmap)
    h = kit.make_h(0, 0, 5)
    ids, wt = _route(0, 5, tmap, "random", 0)
    ex[0].place_request_chunk(X4, h[:3], ids[:3].to(torch.int32), wt[:3], 1, 0, 0, 2, deadline_s=5.0)
    with pytest.raises(FormhpHeaderMismatch, match="exceed the stride"):
        ex[X4].await_request(1, 0, 0, deadline_s=5.0)


# ======================================================================================================================
# 4. the seat policy
# ======================================================================================================================
CARDS4 = (
    topo.PeerCard(name="3080a", link_gbs=25.0),
    topo.PeerCard(name="3080b", link_gbs=25.0),
    topo.PeerCard(name="v100a", kernel=topo.KERNEL_SM70_NVFP4_FP16, act_dtype="fp16", link_gbs=11.1, pull=False),
    topo.PeerCard(name="v100b", kernel=topo.KERNEL_SM70_NVFP4_FP16, act_dtype="fp16", link_gbs=3.3, pull=False),
)


class _RowsCard:
    def __init__(self, link, rows):
        self.link_gbs, self.prefill_rows, self.name = link, rows, "c"


def test_seat_policy_auto_off_list_and_card_field():
    assert pc.compact_seats(CARDS4, {}) == (3,)  # default auto: the x4 link only
    assert pc.compact_seats(CARDS4, {pc.ENV: "off"}) == ()
    assert pc.compact_seats(CARDS4, {pc.ENV: "2,3"}) == (2, 3)
    assert pc.compact_seats(CARDS4[:2], {}) == ()  # the N=2 boot: no compact seat
    assert pc.compact_seats((topo.REFERENCE_CARD,) * 2, {}) == ()  # unknown links stay full
    assert pc.compact_seats((_RowsCard(25.0, "compact"), _RowsCard(3.3, "full")), {}) == (0,)
    with pytest.raises(pc.FormhpCompactError, match="seats \\[4\\]"):
        pc.compact_seats(CARDS4, {pc.ENV: "4"})
    with pytest.raises(pc.FormhpCompactError, match="neither auto"):
        pc.compact_seats(CARDS4, {pc.ENV: "x4"})
    with pytest.raises(pc.FormhpCompactError, match="prefill_rows='half'"):
        pc.compact_seats((_RowsCard(1.0, "half"),), {})
    # the handshake value of one seat follows the same rule (a prefill=0 seat is never compact)
    assert [pc.seat_prefill_rows(s, c, {}) for s, c in enumerate(CARDS4)] == ["full", "full", "full", "compact"]
    assert pc.seat_prefill_rows(2, CARDS4[2], {pc.ENV: "2"}) == "compact"
    assert pc.seat_prefill_rows(3, CARDS4[3], {pc.ENV: "off"}) == "full"
    x4_decode_only = topo.PeerCard(name="v100b", link_gbs=3.3, prefill=False)
    assert pc.seat_prefill_rows(3, x4_decode_only, {}) == "full"


def test_apply_compact_seats_registers_prefill_seats_and_names_an_inert_one(caplog):
    tmap = _tier_map4()
    geo = _geo()
    _f, ex = _world(geo)
    assert pc.apply_compact_seats(ex[0], CARDS4, lambda: tmap, env={}) == (3,)
    assert ex[0].compact_peers == (X4,) and ex[0]._compact[X4] == fp.peer_tier(3) == 5
    _f, ex = _world(geo)
    ex[0].set_prefill_peers([1, 2, 7])  # the x4 takes no prefill rows (prefill=0): compact is inert, named
    import logging

    with caplog.at_level(logging.INFO, logger=pc.logger.name):
        assert pc.apply_compact_seats(ex[0], CARDS4, lambda: tmap, env={}) == ()
    assert ex[0].compact_peers == () and "inert" in caplog.text


# ======================================================================================================================
# 5. the put kernel (Triton interpreter, CPU)
# ======================================================================================================================
_KERNEL_CHECK = textwrap.dedent(r"""
    import os, sys
    os.environ["TRITON_INTERPRET"] = "1"
    import torch
    from flliper.srt.layers.moe import formhp_prefill_compact as pc
    H, K, c = 48, 10, 7
    g = torch.Generator().manual_seed(1)
    h = torch.randn(c, H, generator=g).to(torch.bfloat16)
    ids = torch.randint(0, 512, (c, K), generator=g, dtype=torch.int32)
    w = torch.rand(c, K, generator=g)
    for hitlist in ([], [2], [0, 3, 6], list(range(c))):
        hit = torch.zeros(c, dtype=torch.bool)
        hit[hitlist] = True
        ridx, n = pc.compact_plan(hit)
        slot = torch.full((16 + c * (2 * H + 8 * K) + 8,), 0xAB, dtype=torch.uint8)
        pc.launch_compact_put(slot, (3000000000, 2, 5), h, ids, w, ridx, n, hidden_block=16)
        ref = pc.pack_reference((3000000000, 2, 5, pc.encode_rows(c, len(hitlist))), h, ids, w, ridx, len(hitlist))
        assert torch.equal(slot[: ref.numel()], ref), hitlist
        assert bool((slot[ref.numel():] == 0xAB).all()), "the kernel wrote past the n rows"
    print("KERNEL-OK")
""")


def test_put_kernel_writes_the_torch_packer_bytes_under_the_interpreter():
    pytest.importorskip("triton")
    env = dict(os.environ, TRITON_INTERPRET="1", CUDA_VISIBLE_DEVICES="")
    r = subprocess.run([sys.executable, "-c", _KERNEL_CHECK], env=env, capture_output=True, text=True, timeout=240)
    assert r.returncode == 0 and "KERNEL-OK" in r.stdout, r.stdout[-2000:] + r.stderr[-4000:]
