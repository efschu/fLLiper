# SPDX-License-Identifier: Apache-2.0
"""formhp-collect-1029 FORMHP-XCHG-RING: the exchange's credit ring is 4 deep and the host's partial slots are sized at the
partials' wire precision.

Finding (formb183l, boot_..._f49a81e1a6_1029_065234.D.log, 16384-row chunk, round 12583): with the 2-deep ring each 3080 waited
``send_credit_ms=338`` (FORMHP-PFPY rank=1/2) for the host to consume a partial slot, the host ``put_credit_ms=90`` for a request
slot, range A of the wavefront held 2 of 8 sub-chunks (``a_rows=4096 b_rows=12288``) and FORMHP-PFBAL ``late_ms=1064``,
``collect_ms=644``. What is pinned here (CPU, fake fabric):

* a 3080 can answer 4 sub-chunks before the host collects one (2 deep: its third partial waits for a credit);
* bf16 wire slots: the 4-deep window is the 2-deep fp32 window (no VRAM), a decode window still fits at fp32, the sums stay
  bit-exact in seat order, a slot narrower than the prefill partial is refused;
* ``exchange_geometry`` reads the depth / slot switches (Notaus: depth 2 + fp32 slots = the old geometry byte for byte);
* range A of a 2-range wavefront takes half of a 16k chunk at depth 4.
"""

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest
import torch

from flliper.srt.layers.moe.formhp_exchange import (  # noqa: E402
    SEQ_MODULUS,
    FormhpExchangeGeometry,
    FormhpExchangeV2,
    FormhpPeerDeadline,
    FormhpShapeMismatch,
    plan_chunks,
)

HOST, P1, P2 = 0, 1, 2
HIDDEN = 16
TOP_K = 2
DT = torch.bfloat16


def _geo(**kw):
    base = dict(host_rank=HOST, peers=(P1, P2), hidden_size=HIDDEN, top_k=TOP_K, dtype_bytes=2, max_decode_rows=4,
                prefill_sub_chunk_rows=8, buffer_depth=4, layers_per_round=48, window_bytes=None,
                prefill_partial_bytes=2, decode_partial_bytes=4, partial_slot_bytes=2)
    base.update(kw)
    if base["window_bytes"] is None:
        probe = FormhpExchangeGeometry(**{**base, "window_bytes": 1})
        base["window_bytes"] = max(probe.required_host_window_bytes, probe.required_peer_window_bytes)
    return FormhpExchangeGeometry(**base)


class _Fabric:
    def __init__(self):
        self.windows = {}


class _Put:
    def __init__(self, fabric, rank):
        self.fabric, self.rank, self._pending = fabric, rank, None

    def stage(self, tensor):
        self._pending = tensor

    def put(self, dst, source_ptr, nbytes, offset=0):
        p = self._pending
        assert source_ptr == p.data_ptr() and nbytes == p.numel()
        self.fabric.windows[dst][offset: offset + nbytes] = p

    def set_flag(self, dst, offset, value):
        self.fabric.windows[dst][offset: offset + 4].view(torch.uint32).fill_(value % SEQ_MODULUS)

    def read_flag(self, offset):
        return int(self.fabric.windows[self.rank][offset: offset + 4].view(torch.uint32).item())


def _make(geo):
    fab = _Fabric()
    ex = {}
    for r in (HOST, P1, P2):
        ex[r] = FormhpExchangeV2(_Put(fab, r), geo, r, dtype=DT)
        ex[r].xwin_credit = False  # one window here: the in-window credit is the rule under test
        fab.windows[r] = ex[r].window
    return ex


def _rows(n, seed):
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(n, HIDDEN, generator=g).to(DT), torch.randint(0, 512, (n, TOP_K), generator=g, dtype=torch.int32),
            torch.rand(n, TOP_K, generator=g))


def _answer(ex, peer, k, plan, dl):
    hr, _ir, _wr, n = ex[peer].await_request(9, 3, k, deadline_s=dl)
    part = hr.to(torch.float32) * (0.5 * peer) + 0.1 * k  # not bf16-exact: the wire rounds it
    ex[peer].send_partial(part, 9, 3, k, n, deadline_s=dl)
    return part.to(DT).to(torch.float32)  # what the bf16 wire carries


def test_a_3080_answers_depth_subchunks_before_the_host_collects_one():
    geo = _geo()
    ex = _make(geo)
    T = 8 * 8  # 8 sub-chunks of 8 rows
    plan = plan_chunks(T, 8)
    h, ids, w = _rows(T, 1)
    host_part = torch.rand(T, HIDDEN)
    total = host_part.clone()
    sent = {P1: {}, P2: {}}
    for k in range(4):  # the whole ring goes out at once: no request credit
        for p in (P1, P2):
            s = 8 * k
            ex[HOST].place_request_chunk(p, h[s: s + 8], ids[s: s + 8], w[s: s + 8], 9, 3, k, plan.n_chunks, deadline_s=0.05)
    for k in range(4):  # both 3080s answer four sub-chunks while the host collected none (no partial credit)
        for p in (P1, P2):
            sent[p][k] = _answer(ex, p, k, plan, 0.05)
    for k in range(4, 8):
        ex[HOST].collect_chunk(9, 3, k - 4, plan, total, deadline_s=0.05)
        for p in (P1, P2):
            s = 8 * k
            ex[HOST].place_request_chunk(p, h[s: s + 8], ids[s: s + 8], w[s: s + 8], 9, 3, k, plan.n_chunks, deadline_s=0.05)
            sent[p][k] = _answer(ex, p, k, plan, 0.05)
    for k in range(4, 8):
        ex[HOST].collect_chunk(9, 3, k, plan, total, deadline_s=0.05)
    exp = host_part.clone()
    for k in range(8):  # seat order, bf16 wire widened: the host's adds
        exp[8 * k: 8 * k + 8] += sent[P1][k]
        exp[8 * k: 8 * k + 8] += sent[P2][k]
    assert torch.equal(total, exp)


def test_the_two_deep_ring_makes_the_third_partial_wait_for_the_host():
    geo = _geo(buffer_depth=2, partial_slot_bytes=4)  # the ring before 29.10.
    ex = _make(geo)
    T = 4 * 8
    plan = plan_chunks(T, 8)
    h, ids, w = _rows(T, 2)
    for k in range(2):
        s = 8 * k
        ex[HOST].place_request_chunk(P1, h[s: s + 8], ids[s: s + 8], w[s: s + 8], 9, 3, k, plan.n_chunks, deadline_s=0.05)
        _answer(ex, P1, k, plan, 0.05)
    # chunk 2 needs request slot 0 back (the 3080 read chunk 0: put_ready) -- but its partial needs the host's consumed flag
    assert ex[HOST].put_ready(P1, 9, 3, 2)
    ex[HOST].place_request_chunk(P1, h[16:24], ids[16:24], w[16:24], 9, 3, 2, plan.n_chunks, deadline_s=0.05)
    with pytest.raises(FormhpPeerDeadline, match="credit"):
        _answer(ex, P1, 2, plan, 0.05)


def test_wire_slots_keep_the_window_of_the_old_ring_at_production_shape():
    prod = dict(hidden_size=2560, top_k=10, max_decode_rows=48, prefill_sub_chunk_rows=2048)
    old = _geo(buffer_depth=2, partial_slot_bytes=4, **prod)
    new = _geo(buffer_depth=4, partial_slot_bytes=2, **prod)
    old_b = max(old.required_host_window_bytes, old.required_peer_window_bytes)
    new_b = max(new.required_host_window_bytes, new.required_peer_window_bytes)
    assert new_b <= old_b + 256, (new_b, old_b)  # + 4 slot headers and the flag words: 80 B; the slots halved
    assert new.part_chunk_bytes == 16 + 2048 * 2560 * 2
    for seat in (0, 1):
        for slot in range(4):
            assert new.host_part_slot(seat, slot) % 16 == 0
            assert new.peer_req_slot(slot) % 16 == 0
    # a decode window carries fp32 partials of up to max_decode_rows rows: it fits the bf16-sized slot
    assert 16 + 48 * 2560 * 4 <= new.part_chunk_bytes


def test_a_decode_window_wider_than_the_wire_slot_sizes_the_slot():
    g = _geo(prefill_sub_chunk_rows=4, max_decode_rows=4, partial_slot_bytes=2)
    assert g.part_chunk_bytes == 16 + 4 * HIDDEN * 4  # the fp32 decode window is the wider one


def test_a_slot_narrower_than_the_prefill_partial_is_refused():
    with pytest.raises(FormhpShapeMismatch, match="partial_slot_bytes"):
        _geo(prefill_partial_bytes=4, partial_slot_bytes=2)
    with pytest.raises(FormhpShapeMismatch, match="partial_slot_bytes"):
        _geo(partial_slot_bytes=3)


def _boot():
    return types.SimpleNamespace(inputs=types.SimpleNamespace(hidden_size=2560, top_k=10), num_layers=48)


def test_exchange_geometry_reads_the_switches_and_the_notaus_is_the_old_geometry(monkeypatch):
    from flliper.srt import formhp_construct as C

    monkeypatch.delenv("FLLIPER_FORMHP_PF_XCHG_DEPTH", raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_XCHG_WIRE_SLOTS", raising=False)
    g = C.exchange_geometry(_boot(), max_decode_rows=48, prefill_partial_bytes=2, decode_partial_bytes=2)
    assert g.buffer_depth == 4 and g.partial_slot_bytes == 2
    cpu = C.exchange_geometry(_boot(), max_decode_rows=48)  # CPU reference tiers: fp32 partials, fp32 slots
    assert cpu.partial_slot_bytes == 4
    monkeypatch.setenv("FLLIPER_FORMHP_PF_XCHG_DEPTH", "2")
    monkeypatch.setenv("FLLIPER_FORMHP_XCHG_WIRE_SLOTS", "0")
    off = C.exchange_geometry(_boot(), max_decode_rows=48, prefill_partial_bytes=2, decode_partial_bytes=2)
    ref = C.exchange_geometry(_boot(), max_decode_rows=48, prefill_partial_bytes=2, decode_partial_bytes=2,
                              buffer_depth=2, wire_slots=False)
    assert (off.buffer_depth, off.partial_slot_bytes, off.window_bytes) == (2, 4, ref.window_bytes)
    # the old layout: fp32 slots, 2 deep (what every boot before 29.10. built)
    assert off.part_chunk_bytes == 16 + 2048 * 2560 * 4
    # VRAM: the 4-deep bf16 ring needs no more window than the 2-deep fp32 one (the control tail is the same)
    assert g.window_bytes <= off.window_bytes + 256
    line = C.xchg_ring_line(g)
    assert line.startswith("FORMHP-XCHG-RING self-test PASSED depth=4 ") and "range_a_rows=8192:4096,16384:8192,32768:8192" in line


def test_range_a_takes_half_of_a_16k_chunk_at_depth_4():
    from flliper.srt import formhp_pf_overlap as pfo

    assert pfo.a_chunks(8, 4) == 4 and pfo.a_chunks(8, 2) == 2
    assert pfo.range_chunks(8, 4) in ([4, 4], [2, 3, 3], [2, 2, 2, 2])  # K = 2 by the rule; a probe may run K + 1


def test_the_layout_self_test_passes_the_ring_and_names_an_overlap():
    prod = dict(hidden_size=2560, top_k=10, max_decode_rows=48, prefill_sub_chunk_rows=2048)
    for d, sb in ((2, 4), (4, 2), (8, 2), (4, 4)):
        assert _geo(buffer_depth=d, partial_slot_bytes=sb, **prod).layout_violation() is None
    g = _geo(**prod)
    import dataclasses

    small = dataclasses.replace(g, window_bytes=g.required_host_window_bytes - 1)
    assert "leaves its MoE area" in small.layout_violation()
