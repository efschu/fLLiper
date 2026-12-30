# SPDX-License-Identifier: Apache-2.0
"""v100-1224 (FORMHP-QSA-UNION-READ): the decode reader's way over the union of eight rows' cells (srt/layers/attention/qsa/union_reader) inside the server's own code.

The kernel is its own source, run on the CPU (cuda_block_sim) behind the wrapper the server calls; the backend, the reader's entry, the pool's geometry and the K/V writer are the server's. Made up: the
card's clock, and today's Triton kernel, whose interpreter cannot do a bf16 product (its own tests run it in fp16): the same attention in FP64 stands in its place and counts its calls."""
from __future__ import annotations

import logging
import os
import shutil
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import pytest
import torch

from flliper.jit_kernel import qsa_prompt_rows as pr
from flliper.jit_kernel import qsa_union as K
from flliper.srt import formhp_kvint8 as ki
from flliper.srt.layers import formhp_card_timer as timer
from flliper.srt.layers.attention import qwen_sparse_attn_backend as be
from flliper.srt.layers.attention.qsa import oob_door
from flliper.srt.layers.attention.qsa import union_reader as ur
from flliper.srt.layers.attention.qsa import verify_direct as vd

import test_v100_qsa_union_1224 as bench

pytestmark = pytest.mark.skipif(shutil.which("g++") is None, reason="no g++")
HEADS, KV, HD, ROW, SCALE, PICKS = 24, 2, 256, 528, 256 ** -0.5, 43
CPU = torch.device("cpu")


@pytest.fixture(scope="module")
def exe(tmp_path_factory):
    return bench.compiled(str(tmp_path_factory.mktemp("union")))


class Bench:
    """The kernel module's place: the source on the CPU, on the wrapper's own arguments. ``spoil``: what a broken kernel would do to the output."""

    def __init__(self, exe, d):
        self.exe, self.d, self.calls, self.spoil = exe, d, [], None

    def qsa_union_attend(self, q, k, v, row_bytes, picks, lens, lines, r2t, table, paged, limit, door, counting, scale, parts, part, lse, out):
        import subprocess

        n, heads = q.shape[:2]
        assert all(t.is_contiguous() for t in (q, k, v, picks, lens, lines, r2t, table, part, lse, out)) and q.dtype == out.dtype == torch.bfloat16 and k.dtype == v.dtype == torch.uint8
        assert picks.dtype == r2t.dtype == torch.int32 and part.numel() >= n * parts * heads * HD and lse.numel() >= n * parts * heads and part.dtype == lse.dtype == torch.float32
        assert limit == (table.shape[0] if paged else k.reshape(-1, row_bytes).shape[0] // 4) and (not counting or (door.dtype == torch.int64 and door.numel() >= 7))
        d = self.d / str(len(self.calls))
        d.mkdir(parents=True)
        self.calls.append((n, parts))
        for name, t in (("picks", picks), ("k", k), ("v", v), ("len", lens), ("req", lines), ("r2t", r2t), ("q", q.view(torch.int16))) + ((("page_table", table),) if paged else ()):
            t.numpy().tofile(d / name)
        np.array([n, picks.shape[1], limit, row_bytes, r2t.shape[1], int(lens.dtype == torch.int64), int(lines.dtype == torch.int64), 0], dtype=np.int64).tofile(d / "meta")
        np.array([scale]).tofile(d / "scale")
        r = subprocess.run([self.exe, str(d), str(parts)], capture_output=True, text=True, timeout=600)
        assert r.returncode == 0, r.stderr[-300:]
        out.copy_(torch.from_numpy(np.fromfile(d / "out", dtype=np.int16).copy()).view(torch.bfloat16).view(out.shape))
        if counting:
            door[:1] += int(np.fromfile(d / "door", dtype=np.int64)[0])
        shutil.rmtree(d)
        if self.spoil is not None:
            self.spoil(out)


@pytest.fixture()
def card(exe, tmp_path, monkeypatch):
    """A process whose tensors pass for the card's, with the kernel's source behind its wrapper, and a clock that says ``us[way]``."""
    for name in ("FLLIPER_QSA_VERIFY_UNION", "FLLIPER_QSA_VERIFY_DIRECT_SPLIT"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("FLLIPER_QSA_VERIFY_DIRECT_CFG", "16,4,1")                                # (a small tile: the interpreter walks it in Python)
    b = Bench(exe, tmp_path / "calls")
    monkeypatch.setattr(K, "_jit_qsa_union_module", lambda heads, kv: b)
    monkeypatch.setattr(K, "unfit", lambda *a: None)
    monkeypatch.setattr(ur, "_on_card", lambda q: True)
    b.recorded = []

    def record(fn, device):
        held = fn()
        b.recorded.append(tuple(held.shape))
        return held, lambda: held.copy_(fn())

    monkeypatch.setattr(ur, "_record", record)
    b.us = {"today": 140.0, "union": 40.0}
    b.timed = []

    def launch_us(fn, card, reps=0, warmup=0, **kw):
        before = len(b.calls)
        fn()
        kind = "union" if len(b.calls) > before else "today"
        b.timed.append((kind, b.calls[-1] if kind == "union" else None))
        return b.us[kind](b.calls[-1]) if callable(b.us[kind]) else b.us[kind]

    monkeypatch.setattr(timer, "launch_us", launch_us)
    monkeypatch.setattr(timer, "TorchCard", lambda device: None)
    import flliper.srt.formhp_card_room as cr

    monkeypatch.setattr(cr, "available_bytes", lambda device=None, **kw: 8 << 30)
    monkeypatch.setattr(ur, "SETS", 4)
    monkeypatch.setattr(ur, "race", lambda *a, _f=ur.race, **kw: _f(*a, **{"sets": 4, **kw}))
    monkeypatch.setitem(vd._SM_COUNT, "cpu", 24)                                                # a small card: fewer blocks to walk
    b.today = 0

    def rows_direct(q, k_pool, v_pool, r2t, req, pos, ln, scale, geo, *, page_table=None, page_shift=0):
        b.today += 1
        limit = page_table.numel() if page_table is not None else k_pool.shape[0] // 4
        return pr.reference(q, k_pool.reshape(-1, ROW), v_pool.reshape(-1, ROW), ROW, KV, bench.rows_of(pos, ln, req, r2t, page_table, limit), scale)[0]
    b.real_today = vd.rows_direct
    monkeypatch.setattr(vd, "rows_direct", rows_direct)
    b.whole_check = ur.selftest
    monkeypatch.setattr(ur, "selftest", lambda *a, **kw: (True, "left out here"))
    vd.reset_for_tests()
    ur.reset_for_tests()
    yield b
    vd.reset_for_tests()
    ur.reset_for_tests()


GEO = ki.geometry(KV, HD)


def call(r: ur.Round, per_session=8, **kw):
    """The server's call of its reader with a round's inputs."""
    return vd.qsa_verify_int8_direct(r.q, r.k[:, None], r.v[:, None], r.r2t, r.req[0], r.pos, r.lens, SCALE, GEO, page_table=r.table, page_shift=2, per_session=per_session, **kw)


def far(got, r):
    return ur.off(got, *pr.reference(r.q, r.k, r.v, ROW, KV, r.rows[0], SCALE))


def test_a_round_that_never_was_looks_like_the_servers():
    r = ur.make_round(CPU, 64, 8, HEADS, 2051, GEO, sets=2)
    assert tuple(r.pos.shape) == (64, 2051) and r.pos.dtype == r.r2t.dtype == r.table.dtype == torch.int32 and len(r.req) == 2 and r.req[1].tolist() == [8 + i // 8 for i in range(64)]
    for t in range(8):
        rows = [set((x[x >= 0] >> 2).tolist()) for x in r.pos[8 * t: 8 * t + 8]]
        assert all(512 <= len(x) <= 514 for x in rows) and 1.0 < len(set.union(*rows)) / 512 < 1.08, "a session's rows pick nearly the same groups"
    assert int((r.pos >= 0).sum(1).min()) == 2051 and bool((r.pos.long() < r.lens[:, None]).all()) and all(len(set(x.tolist())) == 2051 for x in r.pos)
    a, b = (set(x[x >= 0].tolist()) for x in r.rows)
    assert not a & b and len(a) > 8 * 2051, "every set of sessions reads cells of its own"
    whole = r.r2t.view(-1, 64)
    assert bool((whole % 64 == torch.arange(64)).all()), "the pool gives out whole pages"
    m = ur.make_round(CPU, 16, 3, HEADS, 2051, GEO)
    assert m.req[0].tolist() == [i // 3 for i in range(16)]
    s = ur.make_round(CPU, 16, 8, HEADS, 2051, GEO, short=True)
    assert int((s.pos >= 0).sum(1).max()) < 2051 and s.r2t.shape[1] % 64 == 0
    p = ur.make_round(CPU, 16, 8, HEADS, PICKS, GEO, idle=9)
    assert int((p.pos[7:] >= 0).sum()) == 0 and p.lens[7:].tolist() == [1] * 9 and p.req[0][7:].tolist() == [0] * 9 and int((p.pos[:7] >= 0).sum()) == 7 * PICKS


def test_the_kernel_passes_the_boots_check_and_a_broken_one_does_not(card):
    ok, why = card.whole_check(CPU, HEADS, PICKS, SCALE, GEO, (5, 2))
    assert ok and why.count("today") == 4 and "padding rows" in why and card.recorded == [(16, HEADS, HD)] * 4, why
    for what, spoil in (("one value", lambda out: out[3, 5].mul_(1.5)), ("a row that attends to nothing", lambda out: out[-1].fill_(1e-3)), ("not a number", lambda out: out[0, 0].fill_(float("nan")))):
        card.spoil = spoil
        ok, why = card.whole_check(CPU, HEADS, PICKS, SCALE, GEO, (3,))
        assert not ok and "off by" in why, what


def test_the_boot_times_a_row_count_once_and_the_rounds_take_the_faster_way(card, monkeypatch, caplog):
    monkeypatch.setenv("FLLIPER_QSA_VERIFY_UNION", "auto")
    r = ur.make_round(CPU, 16, 8, HEADS, PICKS, GEO, writer=True)
    card.us["union"] = lambda c: 30.0 + abs(c[1] - 3)                                            # best in 3 parts, of 6, 4, 3, 2
    with caplog.at_level(logging.INFO):
        got = call(r)
    assert ur.UnionState.ok is True and ur.UnionState.found[(16, 8)].parts == 3 and ur.UnionState.found[(16, 8)].mixed == (140.0, 30.0) and far(got, r) <= ur.TOL
    assert "self-test PASSED" in caplog.text and "THE UNION in 3" in caplog.text and "does not occur in this layout" in caplog.text
    assert [t[0] for t in card.timed].count("union") == 5 and card.calls[-1] == (16, 3), "four numbers of parts, the mixed round, then the call itself"
    timed, calls = len(card.timed), len(card.calls)
    assert torch.equal(call(r), got) is not None and len(card.timed) == timed and len(card.calls) == calls + 1, "judged once"
    card.us = {"today": 20.0, "union": 33.0}                                                     # one session: today's kernel stays
    one = ur.make_round(CPU, 8, 8, HEADS, PICKS, GEO, writer=True)
    with caplog.at_level(logging.INFO):
        old = call(one)
    assert not ur.UnionState.found[(8, 8)].takes and "rows=8, 8 a session" in caplog.text and len([c for c in card.calls if c[0] == 8]) >= 4
    calls, today = len(card.calls), card.today
    assert torch.equal(call(one), old) and len(card.calls) == calls and card.today == today + 1, "today's kernel, and it is not timed again"
    assert "union=r16/p3" in ur.summary() and "r8" not in ur.summary()


def test_the_switch(card, monkeypatch, caplog):
    r = ur.make_round(CPU, 8, 8, HEADS, PICKS, GEO, writer=True)
    from flliper.srt.environ import envs

    monkeypatch.setenv("FLLIPER_QSA_VERIFY_UNION", "0")
    call(r)
    assert not card.calls and card.today == 1 and ur.UnionState.ok is None and ur.most_slabs() == 0
    monkeypatch.delenv("FLLIPER_QSA_VERIFY_UNION")                                               # as a start has it
    assert envs.FLLIPER_QSA_VERIFY_UNION.get() == "1" == ur.way() and ur.most_slabs() == ur.MOST_SLABS
    card.us = {"today": 20.0, "union": 33.0}
    with caplog.at_level(logging.INFO):
        got = call(r)
    assert not ur.UnionState.found[(8, 8)].takes and card.calls[-1][0] == 8 and far(got, r) <= ur.TOL, "over the union although it is slower: it is exact"
    assert "union=r8" in ur.summary() and "today 20.0, over the union" in caplog.text and "all the same: it is exact" in caplog.text and "today's kernel" not in caplog.text
    calls = len(card.calls)
    monkeypatch.setenv("FLLIPER_QSA_VERIFY_UNION", "auto")
    call(r)
    assert len(card.calls) == calls and "r8" not in ur.summary(), "auto: the faster one"


def test_what_the_kernel_cannot_serve_goes_the_old_way(card, monkeypatch, caplog):
    r = ur.make_round(CPU, 8, 8, HEADS, PICKS, GEO, writer=True)
    monkeypatch.setattr(K, "unfit", lambda *a: "another model")
    call(r)
    assert not card.calls and ur.UnionState.ok is False and "another model" in caplog.text and "union=0(another model" in ur.summary()
    ur.reset_for_tests()
    monkeypatch.setattr(K, "unfit", lambda *a: None)
    vd.qsa_verify_int8_direct(r.q, r.k[:, None], r.v[:, None], r.r2t, r.req[0], r.pos, r.lens, SCALE, GEO, page_table=r.table[: r.table.numel() // 2 * 2], page_shift=3)
    assert ur.UnionState.ok is False and "pages of 8 cells" in ur.UnionState.why and not card.calls


def test_a_recording_that_was_not_timed_says_so_and_a_fault_later_puts_todays_kernel_back(card, monkeypatch, caplog):
    r = ur.make_round(CPU, 8, 8, HEADS, PICKS, GEO, writer=True)
    monkeypatch.setattr(ur, "_capturing", lambda q: True)
    call(r), call(r)
    assert caplog.text.count("recorded without having been timed") == 1 and not card.calls and ur.UnionState.ok is None
    monkeypatch.setattr(ur, "_capturing", lambda q: False)
    call(r)
    monkeypatch.setattr(ur, "_capturing", lambda q: True)                                         # now it is known: the recording takes it
    calls = len(card.calls)
    call(r)
    assert len(card.calls) == calls + 1
    monkeypatch.setattr(ur, "_capturing", lambda q: False)

    def broken(*a):
        raise RuntimeError("no such kernel")
    monkeypatch.setattr(card, "qsa_union_attend", broken, raising=False)
    today = card.today
    old = call(r)
    assert ur.UnionState.ok is False and "no such kernel" in caplog.text and card.today == today + 1 and far(old, r) <= ur.TOL and old.dtype == torch.bfloat16


def test_a_round_too_wide_for_the_scratch_keeps_todays_kernel(card, monkeypatch, caplog):
    r = ur.make_round(CPU, 16, 8, HEADS, PICKS, GEO, writer=True)
    monkeypatch.setattr(ur, "MOST_SLABS", 16)                                                     # one part of sixteen rows
    monkeypatch.setattr(K, "least_parts", lambda picks: 2)
    monkeypatch.setenv("FLLIPER_QSA_VERIFY_UNION", "1")                                            # asked for by name: the scratch is what the plan has booked all the same
    with caplog.at_level("INFO"):
        old = call(r)
    f = ur.UnionState.found[(16, 8)]
    assert not f.takes and "fewer than the 2 parts" in caplog.text and far(old, r) <= ur.TOL
    before = len(card.calls)
    call(r)
    assert len(card.calls) == before and ur.UnionState.ok is True


def test_no_room_beside_the_plan_and_a_failed_check(card, monkeypatch, caplog):
    import flliper.srt.formhp_card_room as cr

    r = ur.make_round(CPU, 8, 8, HEADS, PICKS, GEO, writer=True)
    monkeypatch.setattr(cr, "available_bytes", lambda device=None, **kw: 1 << 30)
    call(r)
    f = ur.UnionState.found[(8, 8)]
    assert f.union_us is None and not f.takes and "not timed: no room beside the plan -> the union in" in caplog.text and card.calls[-1] == (8, f.parts)
    ur.reset_for_tests()
    monkeypatch.setenv("FLLIPER_QSA_VERIFY_UNION", "auto")
    caplog.clear()
    today = card.today
    call(r)
    assert "no room beside the plan -> today's kernel" in caplog.text and card.today > today and not ur.UnionState.found[(8, 8)].takes
    monkeypatch.delenv("FLLIPER_QSA_VERIFY_UNION")
    ur.reset_for_tests()
    monkeypatch.setattr(ur, "selftest", card.whole_check)
    card.spoil = lambda out: out.mul_(1.1)
    old = call(r)
    assert ur.UnionState.ok is False and "self-test FAILED" in caplog.text and far(old, r) <= ur.TOL


def test_the_scratch_is_whole_from_the_first_call_and_the_plan_books_it(card, monkeypatch):
    r = ur.make_round(CPU, 8, 8, HEADS, PICKS, GEO, writer=True)
    monkeypatch.setattr(vd, "_launch", lambda *a: None)                                          # today's own code up to its kernels
    monkeypatch.setattr(vd, "_verify_merge", {(8, HEADS): lambda *a, **kw: None})
    assert vd.resolve_split(8, KV, PICKS, vd.resolve_cfg()[0], 24) > 1
    card.real_today(r.q, r.k[:, None], r.v[:, None], r.r2t, r.req[0], r.pos, r.lens, SCALE, GEO, page_table=r.table, page_shift=2)
    part, lse = vd._scratch(CPU, 1, HEADS, HD)
    assert part.shape[0] == lse.shape[0] == ur.MOST_SLABS
    for n in range(1, 105):
        some = ur.parts_of(n, KV, 170, 2051)
        assert some and all(n * p <= ur.MOST_SLABS and p >= K.least_parts(2051) for p in some), (n, some)
        assert K.tiles_of(n) * KV * some[0] <= 170 and some == sorted(some, reverse=True), "a block an SM"
    assert ur.parts_of(64, KV, 170, 2051) == [10, 8, 6] and ur.parts_of(8, KV, 170, 2051) == [80, 66, 53, 40]
    assert ur.parts_of(112, KV, 170, 2051) == [], "the scratch holds five parts of 112 rows, the table needs six"
    call(r)
    assert vd._scratch(CPU, 1, HEADS, HD)[0] is part, "a recording never sees it grow"
    booked = vd.partial_scratch_bytes(HEADS, HD, KV, 2051, vd.PLAN_BOOK_SMS)
    assert booked == part.numel() * 4 + lse.numel() * 4 < 16 << 20
    monkeypatch.setenv("FLLIPER_QSA_VERIFY_UNION", "0")
    assert vd.partial_scratch_bytes(HEADS, HD, KV, 2051, vd.PLAN_BOOK_SMS) == vd.max_slabs(KV, 2051, vd.resolve_cfg()[0], vd.PLAN_BOOK_SMS) * HEADS * (HD + 1) * 4 < booked


def as_a_pool(r):
    """(k, v of the pool's own rows, the rows somebody picks): what lies on the card's pages in ``r``, laid out as the pool counts."""
    whole = torch.zeros((int(r.table.numel()) * 4, 1, ROW), dtype=torch.uint8)
    k, v = whole.clone(), whole.clone()
    there = (r.table >= 0).nonzero()[:, 0]
    for c in range(4):
        k[there * 4 + c, 0], v[there * 4 + c, 0] = r.k[r.table[there].long() * 4 + c], r.v[r.table[there].long() * 4 + c]
    return k, v, (there[:, None] * 4 + torch.arange(4)).reshape(-1)


def test_through_the_pools_own_stream(card, monkeypatch):
    """A streamed pool as the server has it: the cells lie in the host's memory, the resolve brings the picked ones onto the card's pages, the kernel reads them through the pool's map."""
    import test_v100_kvs_many_1224 as kvs

    r = ur.make_round(CPU, 16, 8, HEADS, PICKS, GEO, writer=True, context=1024)
    k, v, rows = as_a_pool(r)
    kvs.many(monkeypatch, True)
    p = kvs.pool(1)
    p.stream(0).append(rows, k[rows, 0], v[rows, 0])
    b = object.__new__(be.QwenSparseAttnBackend)
    b.token_to_kv_pool, b.req_to_token_pool = p, types.SimpleNamespace(req_to_token=r.r2t)
    batch, meta = types.SimpleNamespace(req_pool_indices=torch.arange(2)), types.SimpleNamespace(row_req_pool_indices=r.req[0], sequence_lengths=r.lens)
    for _ in range(2):
        got = b._forward_verify_int8_direct(r.q, p.get_key_buffer(0), p.get_value_buffer(0), types.SimpleNamespace(layer_id=0, scaling=SCALE), batch, meta, r.pos, GEO)
        assert ur.UnionState.ok is True and list(ur.UnionState.found) == [(16, 8)] and card.calls[-1][0] == 16 and far(got.view(16, HEADS, HD), r) <= ur.TOL
    assert int((p.stream(0).page_table >= 0).sum()) == rows.numel() // 4


@pytest.mark.parametrize("sessions, rows, key", [(2, 16, (16, 8)), (1, 8, (8, 8)), (3, 8, (8, ur.MIXED))])
def test_the_backend_says_how_many_rows_a_session_has(card, monkeypatch, sessions, rows, key):
    """The backend's own forward, over a pool without a K/V stream (the picks are looked up in the pool's own rows)."""
    r = ur.make_round(CPU, rows, 8, HEADS, PICKS, GEO, writer=True)
    k, v, _rows = as_a_pool(r)
    b = object.__new__(be.QwenSparseAttnBackend)
    b.token_to_kv_pool, b.req_to_token_pool = types.SimpleNamespace(), types.SimpleNamespace(req_to_token=r.r2t)
    monkeypatch.setattr(be._kvstream, "pool_streams", lambda pool: None)
    batch = types.SimpleNamespace(req_pool_indices=torch.arange(sessions))
    meta = types.SimpleNamespace(row_req_pool_indices=r.req[0], sequence_lengths=r.lens)
    got = b._forward_verify_int8_direct(r.q, k, v, types.SimpleNamespace(layer_id=0, scaling=SCALE), batch, meta, r.pos, GEO)
    assert list(ur.UnionState.found) == [key] and card.calls[-1][0] == rows and far(got.view(rows, HEADS, HD), r) <= ur.TOL


def test_cells_outside_the_pool_reach_the_door(card):
    r = ur.make_round(CPU, 8, 8, HEADS, PICKS, GEO, writer=True)
    call(r)
    before = int(oob_door.counter(CPU)[0])
    r.r2t[int(r.req[0][0]), int(r.pos[0, 0]) // 4 * 4: int(r.pos[0, 0]) // 4 * 4 + 4] = 2 ** 30
    call(r)
    assert int(oob_door.counter(CPU)[0]) > before
    oob_door.counter(CPU).zero_()
