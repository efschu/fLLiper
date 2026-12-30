# SPDX-License-Identifier: Apache-2.0
"""formhp-pfglue-1028: the prefill window's put / collect glue in fewer C++ calls (P6/P5).

formb156 bench (median per round): host put_xfer 24.9 + put_flag 15.1, coll_hdr 21.6 + coll_flag 19.4 ms;
peer send_pack 19.2 + send_xfer 7.4 + send_flag 9.5, await_hdr 9.7 ms -- ~200 calls each per round, every one a ctypes round
trip that needs the GIL back (formhp_gilclock). Now:

* a put and its arrival flag are ONE ``formhp_pf_put`` (payload, read-back fence, flag -- the order set_flag issued them in,
  same stream): the host request and the peer partial (the peer no longer concatenates header + partial with ``torch.cat``);
* a flag wait reads the slot header in the same C++ call once the flag is in (host collect, peer await): no second call.
"""

import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import test_formhp_exchange_1025 as wp4  # noqa: E402
from flliper.srt.layers.moe import formhp_pfcpp as PC  # noqa: E402
from flliper.srt.layers.moe.formhp_exchange import SEQ_MODULUS, plan_chunks  # noqa: E402


@pytest.fixture(autouse=True, scope="module")
def _lib():
    PC.prepare(("cpu",), wait=True)


class PartsTransport(wp4.PutTransport):
    """``put`` mode with the C++ put's interface (``put_parts`` with an optional fused flag), recording every call."""

    put_parts_flag = True

    def __init__(self, fabric, rank):
        super().__init__(fabric, rank)
        self.calls = []

    def put_parts(self, dst, offset, header, parts, flag=None):
        self.calls.append(("put_parts", dst, offset, flag is not None))
        w = self.fabric.windows[dst]
        hb = torch.tensor([int(v) % SEQ_MODULUS for v in header], dtype=torch.int64).to(torch.uint32).view(torch.uint8)
        w[offset : offset + 16] = hb
        o = offset + 16
        for t in parts:
            b = t.contiguous().view(torch.uint8).reshape(-1)
            w[o : o + b.numel()] = b
            o += b.numel()
        if flag is not None:
            w[flag[0] : flag[0] + 4].view(torch.uint32).fill_(int(flag[1]) % SEQ_MODULUS)
        return True

    def set_flag(self, dst, offset, value):
        self.calls.append(("set_flag", dst, offset))
        super().set_flag(dst, offset, value)


def _make(geo):
    fabric = wp4.FakeFabric()
    fabric.reduce_acc = {}
    ts, ex = {}, {}
    for r in (wp4.HOST, wp4.P1, wp4.P2):
        ts[r] = PartsTransport(fabric, r)
        ex[r] = wp4.FormhpExchangeV2(ts[r], geo, r, dtype=wp4.DT)
        fabric.register(r, ex[r].window)
    return ts, ex


def _round(ex, rows, layer=0):
    geo = ex[wp4.HOST].geometry
    h, ids, w = wp4._request(rows=rows)
    plan = plan_chunks(rows, geo.prefill_sub_chunk_rows)
    host = ex[wp4.HOST]
    total = torch.zeros(rows, geo.hidden_size, dtype=torch.float32)
    got = {}
    for k, (s, c) in enumerate(plan):
        for p in (wp4.P1, wp4.P2):
            host.place_request_chunk(p, h[s : s + c], ids[s : s + c], w[s : s + c], 0, layer, k, plan.n_chunks)
        for p in (wp4.P1, wp4.P2):
            hh, ii, ww, n = ex[p].await_request(0, layer, k)
            got[(p, k)] = (hh, ii, ww, n)
            ex[p].send_partial(hh.to(torch.float32) * (p + 1), 0, layer, k, n)
        host.collect_chunk(0, layer, k, plan, total)
    return h, ids, w, got, total


@pytest.mark.parametrize("rows", [3, 21])
def test_put_and_its_flag_are_one_call_and_the_peer_sends_without_cat(rows, monkeypatch):
    geo = wp4._geo()
    ts, ex = _make(geo)
    cats = []
    real_cat = torch.cat
    monkeypatch.setattr(torch, "cat", lambda *a, **k: (cats.append(1), real_cat(*a, **k))[1])
    h, ids, w, got, total = _round(ex, rows)
    plan = plan_chunks(rows, geo.prefill_sub_chunk_rows)
    for k, (s, c) in enumerate(plan):
        for p in (wp4.P1, wp4.P2):
            hh, ii, ww, n = got[(p, k)]
            assert torch.equal(hh, h[s : s + c]) and torch.equal(ii, ids[s : s + c]) and torch.equal(ww, w[s : s + c])
    want = sum((p + 1) * h.to(torch.float32) for p in (wp4.P1, wp4.P2))
    assert torch.equal(total, want)
    host_puts = [c for c in ts[wp4.HOST].calls if c[0] == "put_parts"]
    assert host_puts and all(c[3] for c in host_puts)                     # every request put carries its flag
    for p in (wp4.P1, wp4.P2):
        sends = [c for c in ts[p].calls if c[0] == "put_parts"]
        assert len(sends) == plan.n_chunks and all(c[3] for c in sends)  # one call per partial, flag fused
        assert all(c[0] != "set_flag" or c[1] != wp4.HOST or c[2] not in
                   {geo.host_part_arrive_flag(geo.seat_of(p), k % geo.buffer_depth) for k in range(plan.n_chunks)}
                   for c in ts[p].calls)
    assert cats == []                                                     # no header + payload concatenation on any rank


def test_flag_wait_reads_the_header_in_the_same_call(monkeypatch):
    geo = wp4._geo()
    ts, ex = _make(geo)
    reads = []
    for e in ex.values():
        orig = e._read_header
        monkeypatch.setattr(e, "_read_header", lambda base, _o=orig: (reads.append(base), _o(base))[1])
    _round(ex, 21)
    assert reads == []  # host collect + peer await took their header from the wait


def test_wait_u32_hdr_returns_the_header_words_only_when_ready():
    win = torch.zeros(64, dtype=torch.uint8)
    win[16:32].view(torch.uint32).copy_(torch.tensor([7, 2, 3, 9], dtype=torch.int64).to(torch.uint32))
    win[4:8].view(torch.uint32).fill_(5)
    got = PC.wait_u32_hdr(win, 4, 5, 0.1, 16)
    assert got is not None and got[0] and got[4] == (7, 2, 3, 9)
    got = PC.wait_u32_hdr(win, 4, 6, 0.0, 16)
    assert got is not None and not got[0] and got[4] is None


def test_switch_off_keeps_the_separate_calls(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_PF_GLUE", "0")
    geo = wp4._geo()
    ts, ex = _make(geo)
    _, _, _, _, total = _round(ex, 21)
    assert any(c[0] == "set_flag" for c in ts[wp4.HOST].calls)
    assert not any(c[0] == "put_parts" for c in ts[wp4.P1].calls)


def test_fused_flags_carry_the_exact_use_and_no_second_flag_is_written():
    geo = wp4._geo()
    ts, ex = _make(geo)
    rows = 21
    _round(ex, rows, layer=1)
    plan = plan_chunks(rows, geo.prefill_sub_chunk_rows)
    host = ex[wp4.HOST]
    last = {}
    for k in range(plan.n_chunks):
        last[k % geo.buffer_depth] = host._use(0, 1, k) % SEQ_MODULUS
    for p in (wp4.P1, wp4.P2):
        seat = geo.seat_of(p)
        for slot, use in last.items():
            assert int(host.window[geo.host_part_arrive_flag(seat, slot):][:4].view(torch.uint32)) == use
            assert int(ex[p].window[geo.peer_req_arrive_flag(slot):][:4].view(torch.uint32)) == use
    req_flags = {geo.peer_req_arrive_flag(s) for s in range(geo.buffer_depth)}
    assert not [c for c in ts[wp4.HOST].calls if c[0] == "set_flag" and c[2] in req_flags]


def test_bar1_put_parts_with_flag_equals_put_then_set_flag():
    import test_formhp_pfcpp_1026 as T

    rows, seq, chunk, n_chunks, off, flag_off = 5, (1 << 32) - 3, 1, 3, 0, 2048
    g = torch.Generator().manual_seed(rows)
    h = torch.randn((rows, 16), generator=g).to(torch.bfloat16)
    ids = torch.randint(0, 99, (rows, 4), generator=g, dtype=torch.int32)
    w = torch.rand((rows, 4), generator=g)
    a, ra = T._bar1(True)
    b, rb = T._bar1(True)
    assert a.put_parts(2, off, (seq, chunk, n_chunks, rows), (h, ids, w), flag=(flag_off, (1 << 32) + 5))
    assert b.put_parts(2, off, (seq, chunk, n_chunks, rows), (h, ids, w))
    b.set_flag(2, flag_off, (1 << 32) + 5)
    assert torch.equal(ra.peers[2].t, rb.peers[2].t) and torch.equal(ra.fence_word, rb.fence_word)
    assert int(ra.fence_word) != 0 and a._fence_dirty[2] is False and b._fence_dirty[2] is False
