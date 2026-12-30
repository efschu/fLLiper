# SPDX-License-Identifier: Apache-2.0
"""formhp-stagepersist-1103 (package 1, 1a): ONE persistent K/V staging pair per prompt (Basalt prefill.cpp ``take_stage``),
allocated once for the prompt's END length and re-used by every QSA layer and chunk, instead of two ``torch.empty((n, row_bytes))`` per sequence, layer and chunk.

The tests drive the REAL ``QwenSparseAttnBackend._forward_streamed_prefix_extend`` on CPU (the host simulation of the gather, the Triton interpreter for the kernel) over a
real streamed pool, chunk after chunk of one prompt: bit-identity against the per-call path, exactly one allocation per prompt, ``priced >= ran`` over the chunk sequence, the
fallback with its reason, the release paths (prompt end, error, abort, pool drop), stream reuse, and a gate test without a gate mock (the default switches, a real streamed
pool, real ``Req`` objects, the Form B solo R12-shadow configuration). CPU only (CUDA_VISIBLE_DEVICES=, TRITON_INTERPRET=1)."""

from __future__ import annotations

import gc
import logging
import os
import types
import weakref
from array import array

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ["TRITON_INTERPRET"] = "1"

import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt import feature_effect as fe  # noqa: E402
from flliper.srt import formhp_kvstream as ks  # noqa: E402

PERSIST = "FLLIPER_FORMHP_KVSTREAM_STAGE_PERSIST"
CELL = 2048          # K + V of one cell of the test pool (fp16, 2 heads x 256: the pool build sets the geometry, row_bytes 1024)
ROWS_PER_LAYER = 64  # the test pool: size 60 + one page
END = 44             # the prompt's end length in cells
PREFIX0 = 8          # cached prefix before the first chunk
CHUNK = 12           # rows per chunk -> n = 20, 32, 44
TOPK = 4


class _L:
    scaling = 0.0625

    def __init__(self, layer_id):
        self.layer_id = layer_id


@pytest.fixture(autouse=True)
def _clean():
    ks.reset_holders_for_tests()
    ks._TLS_SCOPE.depth = 1          # the tests call the backend / the acquire inside a model pass scope; the no-pass-scope tests set 0
    ks._STAGE["priced_cap"] = ks._STAGE["priced_credit"] = ks._STAGE["last_cap"] = ks._STAGE["last_credit"] = 0
    fe.reset_for_tests()
    yield
    ks._TLS_SCOPE.depth = 0
    ks.reset_holders_for_tests()
    ks._STAGE["reqs"] = ()
    ks.set_pass(None)
    ks._STAGE["topk_cells"] = 0
    ks._STAGE["priced_cpr"] = 0
    ks._STAGE["priced"] = 0
    fe.reset_for_tests()


@pytest.fixture()
def pool():
    ks._reset_for_tests()
    ks.configure(8, 2051)
    p = ks.pool_class()(size=60, page_size=4, dtype=torch.float16, head_num=2, head_dim=256, layer_num=2, device="cpu", enable_memory_saver=False)
    assert ks.staging_cell_bytes() == CELL   # note_geometry by the pool build
    yield p
    ks.note_geometry(0)
    ks.take_staged_peak()
    ks._STAGE["reqs"] = ()
    ks.set_pass(None)
    ks._reset_for_tests()


class _Prompt:
    """One prompt of END cells in a streamed pool: the pool's K/V of every layer written up front (the real flow appends each chunk before its attention; the bytes the
    gather reads are the same), a backend double with the real method, and the chunk plan."""

    def __init__(self, pool, seed=3, end=END, prefix0=PREFIX0, chunk=CHUNK, rid="req-1", with_end=True, topk=TOPK):
        from flliper.srt.layers.attention import qwen_sparse_attn_backend as be
        from flliper.srt.layers.attention.qsa import sparse_attn as sa

        self.be, self.sa, self.pool, self.end, self.chunk, self.rid, self.topk = be, sa, pool, end, chunk, rid, topk
        self.prefix0 = prefix0
        g = torch.Generator().manual_seed(seed)
        perm = torch.randperm(ROWS_PER_LAYER - 4, generator=g)[:end]
        self.slots = perm.to(torch.int32)
        for layer in range(2):
            k = torch.randn(end, 2, 256, generator=g).to(torch.float16)
            v = torch.randn(end, 2, 256, generator=g).to(torch.float16)
            pool.set_kv_buffer(_L(layer), self.slots.long(), k, v)
        hybrid = types.SimpleNamespace(full_kv_pool=pool, get_key_buffer=pool.get_key_buffer, get_value_buffer=pool.get_value_buffer)
        r2t = torch.zeros(2, ROWS_PER_LAYER, dtype=torch.int32)
        r2t[1, :end] = self.slots
        self.fake = types.SimpleNamespace(token_to_kv_pool=hybrid, req_to_token_pool=types.SimpleNamespace(req_to_token=r2t))
        self.with_end = with_end
        self.g = g
        self.q = {}

    def chunks(self):
        p = self.prefix0
        while p < self.end:
            m = min(self.chunk, self.end - p)
            yield p, m
            p += m

    def fb(self, n, m):
        fb = types.SimpleNamespace(req_pool_indices=torch.tensor([1]), rids=[self.rid])
        if self.with_end:
            fb.kvs_end_lens = [self.end]
        return fb

    def price(self, p, m):
        """What CHUNK-FIT books for the pass that is about to run: the hook's request list (prefix, rows left) and its price."""
        ks.set_pass_requests([(p, self.end - p)])
        ks.set_pass(self.end - p)
        need = ks.staging_need_bytes(m, p)
        ks.note_priced(need)
        return need

    def run_chunk(self, p, m, layers=(0, 1)):
        n = p + m
        g = torch.Generator().manual_seed(1000 + n)
        idx = torch.randint(0, n, (m, self.topk), generator=g, dtype=torch.int32)
        idx[:, 0] = n - 1
        idx[:, 1] = idx[:, 2]            # a duplicate lane
        idx[:, self.topk - 1] = -1       # a -1 lane
        q = torch.randn(m, 4, 256, generator=g).to(torch.float16)
        fb = self.fb(n, m)
        outs = []
        with ks.stage_pass_scope(True):     # the model forward's pass scope: frees the buffer at the pass that stages a prompt to its end length
            for layer in layers:
                outs.append(self.be.QwenSparseAttnBackend._forward_streamed_prefix_extend(self.fake, q, _L(layer), fb, idx, [n], [m]))
        return outs

    def run_priced(self, p, m, layers=(0, 1)):
        """One chunk as CHUNK-FIT + the model run it: the price of the pass first (its capacity noted), then the pass."""
        self.price(p, m)
        return self.run_chunk(p, m, layers)

    def run_all(self, layers=(0, 1)):
        res = []
        peaks = []
        priced = []
        for p, m in self.chunks():
            priced.append(self.price(p, m))
            res.append(self.run_chunk(p, m, layers))
            peaks.append(ks.take_staged_peak())
        return res, priced, peaks


@pytest.fixture(autouse=True)
def _best_config(monkeypatch):
    from flliper.srt.layers.attention.qsa import sparse_attn as sa

    monkeypatch.setattr(sa, "_get_best_config", lambda total_q: (16, 4, 1))  # the launch table needs a CUDA device name; the interpreter does not


# ------------------------------------------------------------------------------------------------------ 1. bit-identity against today's path
def test_1_persistent_buffer_is_bit_identical_to_the_per_call_path_over_a_chunk_sequence(pool, monkeypatch):
    """Three chunks of one prompt (a growing prefix), two QSA layers each: the kernel output with the persistent pair equals the per-call path bit for bit
    (every one of the n rows is written by the gather, the -1 lanes as zero rows -- no stale byte of the previous layer / chunk)."""
    monkeypatch.setenv(PERSIST, "0")
    ref, _, _ = _Prompt(pool).run_all()
    assert ks._HSTAT["allocs"] == 0
    monkeypatch.setenv(PERSIST, "1")
    ks.reset_holders_for_tests()
    got, _, _ = _Prompt(pool).run_all()
    assert ks._HSTAT["allocs"] == 1 and ks._HSTAT["fallbacks"] == 0, ks._HSTAT
    assert len(ref) == len(got) == 3
    for a, b in zip(ref, got):
        for x, y in zip(a, b):
            assert torch.equal(x, y)


def test_1d_a_short_turn_at_a_long_prefix_compacts_into_a_smaller_pair_bit_identical(pool, monkeypatch):
    """K3 shape: 4 query rows x 4 index lanes = 16 lanes < n = 44 cells -> the buffer is the lane count, the capacity min(end, rows left x width) = 16, not the 44 cells
    of the sequence; the output equals the per-call path bit for bit, and the call joins the ``lt`` lane set of the 1-I instrument."""
    def go():
        ks.reset_holders_for_tests()
        ks.take_attn_stage(emit=False)
        p = _Prompt(pool, prefix0=40, chunk=4, seed=11)
        ks.note_topk_cells(TOPK)
        ks.note_priced(1)
        ks._STAGE["priced_cpr"] = TOPK                      # a pass priced with the width: the backend compacts
        res = []
        for pf, m in p.chunks():
            need = p.price(pf, m)
            ks._STAGE["priced_cpr"] = TOPK
            res.append((need, p.run_chunk(pf, m), ks.take_staged_peak()))
        return res

    monkeypatch.setenv(PERSIST, "0")
    ref = go()
    monkeypatch.setenv(PERSIST, "1")
    got = go()
    for (_, a, _), (_, b, _) in zip(ref, got):
        for x, y in zip(a, b):
            assert torch.equal(x, y)
    priced, _outs, ran = got[0]
    assert ks._HSTAT["cap_t"] == ks.capacity_cells(END, 4, TOPK) == 16
    assert priced >= ran >= 16 * CELL
    assert ks._ATT["cmp_lt"] == 2 and ks._ATT["cmp_ge"] == 0


def test_1b_gather_rows_with_out_equals_without_and_a_reused_buffer_holds_no_stale_row(pool):
    """The unit: ``gather_rows(out=buf)`` returns ``buf[:n]`` with the same bytes as the fresh tensor, also when ``buf`` held another gather before (longer, other rows)."""
    ls = pool.stream(0)
    g = torch.Generator().manual_seed(8)
    pool.set_kv_buffer(_L(0), torch.arange(40), torch.randn(40, 2, 256, generator=g).to(torch.float16), torch.randn(40, 2, 256, generator=g).to(torch.float16))
    buf_k = torch.full((40, ls.row_bytes), 0xAB, dtype=torch.uint8)
    buf_v = torch.full((40, ls.row_bytes), 0xCD, dtype=torch.uint8)
    for n, seed in ((40, 1), (17, 2), (33, 3)):
        idx = torch.randperm(40, generator=torch.Generator().manual_seed(seed))[:n].to(torch.int32)
        idx[3] = -1
        fk, fv = ls.gather_rows(idx, "k"), ls.gather_rows(idx, "v")
        ok, ov = ls.gather_rows(idx, "k", out=buf_k), ls.gather_rows(idx, "v", out=buf_v)
        assert ok.shape == fk.shape == (n, ls.row_bytes) and torch.equal(ok, fk) and torch.equal(ov, fv)
        assert ok.data_ptr() == buf_k.data_ptr() and not torch.equal(buf_k, buf_v)
        assert not bool(ok[3].any())          # the -1 lane is a zero row, not what the buffer held before


def test_1c_gather_rows_out_refuses_a_buffer_it_cannot_fill_by_name():
    """A stale / short / wrong-width buffer raises a NAMED error; nothing is written past it. The buffer here is a 4-row VIEW of a 100-row tensor, so even a
    mutant without the check would only write into the backing tensor."""
    ks_ = ks
    ks_._reset_for_tests()
    ks_.configure(8, 2051)
    p = ks_.pool_class()(size=60, page_size=4, dtype=torch.float16, head_num=2, head_dim=256, layer_num=1, device="cpu", enable_memory_saver=False)
    try:
        ls = p.stream(0)
        backing = torch.zeros(100, ls.row_bytes, dtype=torch.uint8)
        short = backing[:4]
        idx = torch.arange(5, dtype=torch.int32)
        with pytest.raises(ValueError, match=r"buffer holds 4 rows, the gather needs 5"):
            ls.gather_rows(idx, "k", out=short)
        assert not bool(backing.any())        # nothing was written
        with pytest.raises(ValueError, match="needs a contiguous uint8"):
            ls.gather_rows(idx, "k", out=torch.zeros(8, ls.row_bytes + 1, dtype=torch.uint8))
        with pytest.raises(ValueError, match="needs a contiguous uint8"):
            ls.gather_rows(idx, "k", out=torch.zeros(8, ls.row_bytes, dtype=torch.int8))
    finally:
        ks_._reset_for_tests()


# ------------------------------------------------------------------------------------------------------ 2. exactly one allocation per prompt
def test_2_exactly_one_allocation_over_the_chunk_sequence_and_a_second_only_for_a_longer_prompt(pool, caplog):
    caplog.set_level(logging.INFO)
    _Prompt(pool).run_all()
    assert ks._HSTAT["allocs"] == 1 and ks._HSTAT["grows"] == 0 and ks._HSTAT["bound_gaps"] == 0   # 3 chunks x 2 layers x (K, V): one pair
    assert not ks._HOLD and not ks.holders_live()                                      # freed with the prompt, the empty holder dropped (G3)
    # a SHORTER second prompt of the same holder re-uses the pair, a longer one makes a bigger pair
    ks.reset_holders_for_tests()
    a = _Prompt(pool, rid="A")
    c0 = list(a.chunks())[0]
    a.price(*c0)
    a.run_chunk(*c0)
    cap0 = next(iter(ks._HOLD.values())).cap
    assert cap0 == END and ks._HSTAT["allocs"] == 1
    short = _Prompt(pool, rid="B", end=30, prefix0=6, chunk=12, seed=5)
    c0 = list(short.chunks())[0]
    short.price(*c0)
    short.run_chunk(*c0)
    assert ks._HSTAT["allocs"] == 1 and ks._HSTAT["grows"] == 0                         # a shorter prompt re-uses the pair
    longer = _Prompt(pool, rid="C", end=56, prefix0=8, chunk=12, seed=6)
    c0 = list(longer.chunks())[0]
    longer.price(*c0)
    longer.run_chunk(*c0)
    assert ks._HSTAT["allocs"] == 2 and ks._HSTAT["grows"] == 1 and ks._HSTAT["bound_gaps"] == 0   # a longer one makes a bigger pair (the old one freed first)
    assert next(iter(ks._HOLD.values())).cap == 56
    assert any("reason=longer-prompt" in r.getMessage() for r in caplog.records)


def test_2b_the_old_pair_is_freed_before_the_new_one_is_made(pool, monkeypatch):
    a = _Prompt(pool, rid="A")
    a.price(*list(a.chunks())[0])
    a.run_chunk(*list(a.chunks())[0])
    h = next(iter(ks._HOLD.values()))
    old_k, old_v = weakref.ref(h.k), weakref.ref(h.v)
    seen = []
    real_empty = torch.empty

    def spy(*args, **kw):
        if kw.get("dtype") == torch.uint8 and args and isinstance(args[0], tuple) and args[0][0] > h.cap:
            gc.collect()
            seen.append((old_k() is None, old_v() is None))
        return real_empty(*args, **kw)

    monkeypatch.setattr(torch, "empty", spy)
    longer = _Prompt(pool, rid="C", end=56, prefix0=8, chunk=12, seed=6)
    longer.price(*list(longer.chunks())[0])
    longer.run_chunk(*list(longer.chunks())[0])
    assert seen and all(k and v for k, v in seen), seen            # at the first new allocation neither old tensor was alive any more


# ------------------------------------------------------------------------------------------------------ 3. priced >= ran over the chunk sequence
def test_3_priced_is_never_below_ran_over_the_chunk_sequence_and_the_line_has_no_under_priced(pool):
    p = _Prompt(pool)
    _res, priced, peaks = p.run_all()
    assert peaks[0] > 0 and all(pr >= ran for pr, ran in zip(priced, peaks)), (priced, peaks)
    for pr, ran in zip(priced, peaks):
        assert "UNDER-PRICED" not in ks.staging_line(pr, ran)
    # the first chunk books the CAPACITY (the prompt's end length), not the cells of its own n
    n_first = p.prefix0 + CHUNK
    assert ks.staged_cells(n_first, CHUNK) < END
    assert priced[0] >= END * CELL and peaks[0] >= END * CELL


def test_3b_a_single_chunk_prompt_prices_exactly_as_the_per_call_buffer_did(pool, monkeypatch):
    """rows left <= rows of the pass: the persistent capacity IS the n of that one pass -- no pad."""
    ks.note_topk_cells(TOPK)
    for pfx, rows_left, rows in ((300_000, 182, 4096), (100, 3000, 4096), (500_000, 64, 64)):
        monkeypatch.setenv(PERSIST, "1")
        on = ks._seq_price_persist(pfx, rows_left, rows)
        monkeypatch.setenv(PERSIST, "0")
        m = min(rows, rows_left)
        assert on == ks._seq_price_bytes(pfx + m, m)


def test_3c_the_capacity_price_is_monotone_and_bounds_every_chunk_of_the_prompt(pool):
    ks.note_topk_cells(2051)
    end = 600_000
    cap = ks.capacity_cells(end, 20_000)
    assert cap == min(end, 20_000 * 2051) == end
    for rows_left in range(20_000, 0, -997):
        for m in (1, 64, 182, 2287, rows_left):
            m = min(m, rows_left)
            n = end - rows_left + m
            assert ks.staged_cells(n, m) <= cap, (rows_left, m)


# ------------------------------------------------------------------------------------------------------ 4. fallback without an end length
def test_4_without_an_end_length_the_per_call_buffer_runs_counted_and_named(pool, caplog):
    p = _Prompt(pool, with_end=False)
    ref = _Prompt(pool, with_end=False)
    with caplog.at_level(logging.INFO):
        got, _, _ = p.run_all()
    assert ks._HSTAT["allocs"] == 0 and ks._HSTAT["fb"].get("no-end-len") == 6
    msgs = [r.getMessage() for r in caplog.records if "per-call fallback" in r.getMessage()]
    assert len(msgs) == 1                                          # rate limited: the first line of a kind, the count in the periodic line
    assert "reason=no-end-len" in msgs[0] and "end_len=None" in msgs[0] and "n=20" in msgs[0] and "rid=req-1" in msgs[0], msgs[0]
    assert not ks._HOLD
    ks.reset_holders_for_tests()
    on, _, _ = _Prompt(pool).run_all()                             # and the fallback result is the persistent result
    for a, b in zip(got, on):
        for x, y in zip(a, b):
            assert torch.equal(x, y)


def test_4b_every_lock_writes_a_line_with_reason_and_inputs(pool, monkeypatch, caplog):
    dev = torch.device("cpu")
    base = dict(device=dev, need_cells=20, end_len=44, prefix=8, rows=12, row_bytes=512, rid="rX", n_seq=20, compact=True, cpr=4)
    with caplog.at_level(logging.INFO):
        monkeypatch.setenv(PERSIST, "0")
        assert ks.stage_acquire(**base) is None
        monkeypatch.setenv(PERSIST, "1")
        assert ks.stage_acquire(**{**base, "end_len": None}) is None
        monkeypatch.setattr(ks, "_capturing_now", lambda: True)
        assert ks.stage_acquire(**base) is None
        monkeypatch.setattr(ks, "_capturing_now", lambda: False)
        # W3: a wavefront range on its own thread (no greenlet baton)
        monkeypatch.setattr("flliper.srt.formhp_pf_overlap.current", lambda: (types.SimpleNamespace(_green=False), 1))
        assert ks.stage_acquire(**base) is None
        monkeypatch.setattr("flliper.srt.formhp_pf_overlap.current", lambda: (types.SimpleNamespace(_green=True), 1))   # the greenlet baton shares the caller's holder
        lease = ks.stage_acquire(**base)
        assert lease is not None and ks.stage_acquire(**base) is None                              # busy: the second taker of the same (device, thread)
        lease.release()
        monkeypatch.setattr("flliper.srt.formhp_pf_overlap.current", lambda: None)
        # W4: outside a model pass scope nothing would free the buffer at the pass end
        ks._TLS_SCOPE.depth = 0
        assert ks.stage_acquire(**base) is None
        ks._TLS_SCOPE.depth = 1
        lease2 = ks.stage_acquire(**base)
        lease2.release()
        real_empty = torch.empty

        def boom(*a, **k):
            if k.get("dtype") == torch.uint8 and a and a[0][0] > 1000:
                raise RuntimeError("CUDA out of memory (test)")
            return real_empty(*a, **k)

        ks.stage_release_all("test")
        ks._STAGE["priced_cap"] = 5000                                  # a pass priced for 5000 cells
        monkeypatch.setattr(torch, "empty", boom)
        assert ks.stage_acquire(**{**base, "end_len": 5000, "need_cells": 20}) is None
    text = [r.getMessage() for r in caplog.records if "per-call fallback" in r.getMessage()]
    for reason in ("switch-off", "no-end-len", "capturing", "thread-wavefront", "busy", "no-pass-scope", "alloc-failed"):
        line = [t for t in text if f"reason={reason}" in t]
        assert line, (reason, text)
        assert "end_len=" in line[0] and "prefix=8" in line[0] and "row_bytes=512" in line[0] and "rid=rX" in line[0], line[0]
    assert "CUDA out of memory" in [t for t in text if "reason=alloc-failed" in t][0]


# ------------------------------------------------------------------------------------------------------ release paths
def _holder():
    hs = [h for h in ks._HOLD.values() if h.k is not None]
    return hs[0] if hs else None


def test_5_prompt_end_error_abort_and_pool_drop_free_the_buffer_and_nothing_leaks(pool, monkeypatch):
    p = _Prompt(pool)
    chunks = list(p.chunks())
    # (a) the prompt's chunks: the buffer stays between the chunks, goes at the pass of the LAST one (n == end); the empty holder leaves ``_HOLD`` (G3)
    for i, (pf, m) in enumerate(chunks):
        p.run_priced(pf, m)
        assert (_holder() is not None) == (i < len(chunks) - 1), i
    assert not ks._HOLD and ks._HSTAT["releases"] == 1
    # (b) an error inside the pass frees it whatever the owners say
    with pytest.raises(RuntimeError, match="boom"):
        with ks.stage_pass_scope(True):
            p.price(*chunks[0])
            _run_inside(p, *chunks[0])
            assert _holder() is not None
            raise RuntimeError("boom")
    assert _holder() is None and ks._PASS_DEPTH["n"] == 0
    # (c) an abort between two chunks: no live prompt owns it at the next scheduler tick
    p.run_priced(*chunks[0])
    h = _holder()
    assert h is not None and "req-1" in h.owners
    assert ks.stage_gc(["req-1"]) == 0 and h.k is not None          # still live (the chunked request): kept
    freed = ks.stage_gc(["somebody-else"])                           # req-1 was aborted
    assert freed == END * CELL and h.k is None and not h.owners and not ks._HOLD
    # (d) a pass in flight is never garbage-collected under it
    with ks.stage_pass_scope(True):
        p.price(*chunks[0])
        _run_inside(p, *chunks[0])
        assert ks.stage_gc([]) == 0 and _holder() is not None
    ks.stage_gc([])
    assert not ks._HOLD
    # (e) the kept pool is dropped / released / the process ends: the buffer goes FIRST (a live block would pin the dropped pool's segments)
    from flliper.srt import formhp_pfpool as pp

    for how in ("widen", "release", "shutdown"):
        p.run_priced(*chunks[0])
        assert _holder() is not None
        monkeypatch.setitem(pp._KEPT, "pass", object())
        monkeypatch.setitem(pp._LEND, "rows_max", 100)
        if how == "widen":
            assert pp._widen(200) is True
        elif how == "release":
            pp.release("test")
        else:
            pp.shutdown("test")
        assert _holder() is None, how
        pp._KEPT.pop("pass", None)


def _run_inside(p, pf, m, layers=(0, 1)):
    """The backend calls of one chunk WITHOUT their own pass scope (the caller holds the scope: an error / an in-flight pass)."""
    n = pf + m
    g = torch.Generator().manual_seed(1000 + n)
    idx = torch.randint(0, n, (m, p.topk), generator=g, dtype=torch.int32)
    idx[:, 0] = n - 1
    idx[:, p.topk - 1] = -1
    q = torch.randn(m, 4, 256, generator=g).to(torch.float16)
    for layer in layers:
        p.be.QwenSparseAttnBackend._forward_streamed_prefix_extend(p.fake, q, _L(layer), p.fb(n, m), idx, [n], [m])


def test_5b_a_buffer_in_use_is_never_freed_under_its_user_and_goes_at_the_lease_end():
    dev = torch.device("cpu")
    lease = ks.stage_acquire(dev, 20, 44, 8, 12, 512, rid="r", n_seq=20, compact=False, cpr=4)
    h = lease.holder
    k = lease.k
    assert ks.stage_release_all("pool drop") == 0 and h.k is not None and h.release_pending      # deferred: the user still holds the tensors
    k.fill_(7)                                                                                    # still valid memory (no use after free)
    lease.release()
    assert h.k is None and not h.in_use and not h.release_pending
    lease.release()                                                                               # idempotent
    assert ks.stage_acquire(dev, 20, 44, 8, 12, 512, rid="r", n_seq=20) is not None


def test_5c_a_changed_stream_makes_the_buffer_again_on_the_new_stream(monkeypatch, caplog):
    dev = torch.device("cpu")
    monkeypatch.setattr(ks, "_cur_stream", lambda d: 111)
    a = ks.stage_acquire(dev, 20, 44, 8, 12, 512, rid="r", n_seq=20)
    first = weakref.ref(a.k)
    a.release()
    with caplog.at_level(logging.INFO):
        monkeypatch.setattr(ks, "_cur_stream", lambda d: 222)
        b = ks.stage_acquire(dev, 20, 44, 8, 12, 512, rid="r", n_seq=20)
    gc.collect()
    assert b.reason == "stream" and ks._HSTAT["allocs"] == 2 and first() is None and b.holder.stream == 222
    assert any("reason=stream" in r.getMessage() for r in caplog.records)
    b.release()


def test_5d_the_side_thread_gets_its_own_holder_never_two_users_of_one_buffer():
    import threading

    dev = torch.device("cpu")
    main = ks.stage_acquire(dev, 20, 44, 8, 12, 512, rid="r", n_seq=20)
    got = {}

    def side():
        ks._TLS_SCOPE.depth = 1          # the side lane's own forward runs inside its own pass scope
        got["lease"] = ks.stage_acquire(dev, 20, 44, 8, 12, 512, rid="s", n_seq=20)

    t = threading.Thread(target=side)
    t.start()
    t.join()
    assert got["lease"] is not None and got["lease"].holder is not main.holder and got["lease"].k.data_ptr() != main.k.data_ptr()
    main.release()
    got["lease"].release()
    ks.stage_pass_end()                                       # only the calling thread's holders (the main one) are pass-ended
    assert got["lease"].holder.k is not None


def test_5e_the_decode_pass_scope_is_the_shared_null_scope():
    """The decode path runs no line of the holder: the scope of a non-extend / capture forward is one shared nullcontext object."""
    assert ks.stage_pass_scope(False) is ks._NULL_SCOPE
    import contextlib

    assert isinstance(ks._NULL_SCOPE, contextlib.nullcontext)
    with ks.stage_pass_scope(False):
        pass
    assert not ks._HOLD and ks._PASS_DEPTH["n"] == 0


def test_5f_notaus_gives_the_null_scope_too(monkeypatch):
    monkeypatch.setenv(PERSIST, "0")
    assert ks.stage_pass_scope(True) is ks._NULL_SCOPE


# ------------------------------------------------------------------------------------------------------ live activation: the ON line, the round line, FEATURE-EFFECT
def test_6_the_on_line_comes_with_the_first_prompt_and_carries_its_inputs(pool, caplog):
    with caplog.at_level(logging.INFO):
        _Prompt(pool).run_all()
    on = [r.getMessage() for r in caplog.records if "stage-buffer on: persistent per prompt" in r.getMessage()]
    assert len(on) == 1, on
    m = on[0]
    assert f"cap_cells={END}" in m and "(Basalt take_stage)" in m and "end_len=44" in m and "prefix=8" in m and "rows=12" in m and "rid=req-1" in m and "FLLIPER_FORMHP_KVSTREAM_STAGE_PERSIST=0 = per-call" in m, m
    assert "in_pool=0" in m and "priced_cap_cells=44" in m and "credited=0" in m and "pass_cap=44" in m, m        # W4: where it was made; the booking it was made against
    # the second prompt does not repeat it
    caplog.clear()
    with caplog.at_level(logging.INFO):
        ks.stage_release_all("test")
        _Prompt(pool, rid="again").run_chunk(PREFIX0, CHUNK)
    assert not [r for r in caplog.records if "stage-buffer on: persistent per prompt" in r.getMessage()]


def test_6b_the_round_line_and_the_feature_effect_line(pool):
    p = _Prompt(pool)
    ks.take_attn_stage(emit=False)
    ks.note_topk_cells(TOPK)
    for pf, m in p.chunks():
        p.run_priced(pf, m)
    line = ks.take_attn_stage()
    # allocs / capacity MiB (a few KiB here) / fallbacks, buffers made again within a prompt
    assert " stage_buf=1/0/0 remakes=0" in line, line
    import time

    now = time.monotonic()
    fe._STATE["t0"] = now
    lines = [ln for ln in fe.tick(now + 61) if " name=kv-stage-buffer " in ln]
    assert lines and "allocs=1" in lines[0] and "fallbacks=0" in lines[0] and "pad_mib_p50=" in lines[0], lines
    ks.reset_holders_for_tests()
    fe.reset_for_tests()
    p2 = _Prompt(pool, with_end=False)
    for pf, m in p2.chunks():
        p2.run_chunk(pf, m)
    ks.take_attn_stage(emit=False)
    ks.reset_holders_for_tests()
    ks._HSTAT["fallbacks_t"] = 3
    ks._HSTAT["fallbacks"] = 3
    ks.note_attn_stage(100, 10, 1024, 0.1, 0.1)
    assert " stage_buf=0/0/3" in ks.take_attn_stage()
    fe._STATE["t0"] = now
    lines = [ln for ln in fe.tick(now + 61) if " name=kv-stage-buffer " in ln]
    assert lines and "verdict=NO_EFFECT" in lines[0], lines     # the feature never ran: said, not "OK"


def test_6c_switch_off_names_itself_in_the_round_line(pool, monkeypatch):
    monkeypatch.setenv(PERSIST, "0")
    ks.note_attn_stage(100, 10, 1024, 0.1, 0.1)
    assert " stage_buf=off" in ks.take_attn_stage()


# ------------------------------------------------------------------------------------------------------ the gate test WITHOUT a gate mock (the live configuration)
@pytest.fixture
def form_b_solo(monkeypatch):
    """The Form B solo host as the boots run it: FLLIPER_FORMHP on, the R12 shadow plan installed (host, rank 0), the host detached -- nothing of the staging is mocked."""
    from flliper.srt import formhp_detach as fd
    from flliper.srt import rank_role

    monkeypatch.setenv("FLLIPER_FORMHP", "1")
    monkeypatch.setenv("FLLIPER_PDFLIP_ENABLE_FORM_A_HOST_SHADOW", "1")
    monkeypatch.delenv(PERSIST, raising=False)                  # the DEFAULT of the switch, as a boot without an override
    monkeypatch.delenv("FLLIPER_FORMHP_KV_STREAM", raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_KV_STAGE_COMPACT", raising=False)
    rank_role.set_form_a_role_plan(rank_role.RankRolePlan.parse("host,worker,worker"), rank=0)
    monkeypatch.setattr(fd, "_HOST_DETACHED", True)
    yield
    rank_role.set_form_a_role_plan(None)


def test_7_no_gate_mock_the_live_solo_form_b_configuration_reaches_the_persistent_buffer(pool, form_b_solo, caplog):
    """The chain a live boot walks, every link real: default switches (persist ON, KV stream ON, compaction ON), ``wanted()``, a real streamed pool
    (``pool_streamed``), real ``Req`` objects -> ``end_lens_of`` (what ``ForwardBatch.init_new`` stores as ``kvs_end_lens``), the real backend method -> ``stage_acquire``.
    A gate that silently stays closed in this configuration (the C-hash lesson of 03.11.) fails HERE: the buffer must be made and the ON line written."""
    from flliper.srt.managers.schedule_batch import Req
    from flliper.srt.sampling.sampling_params import SamplingParams

    assert ks.persist_on() and ks.wanted() and ks.compact_on()
    assert ks.pool_streamed(pool) and ks.pool_streams(pool) is pool
    ids = array("q", range(1, END + 1))
    req = Req(rid="live-1", origin_input_text="", origin_input_ids=ids, sampling_params=SamplingParams(temperature=0, max_new_tokens=1))
    req.output_ids = array("q")
    req.full_untruncated_fill_ids = array("q", ids)
    batch = types.SimpleNamespace(reqs=[req])
    ends = ks.end_lens_of(batch)
    assert ends == [END]
    # a request whose fill array is still empty (not yet refreshed) falls back to origin + output, never below it
    req2 = Req(rid="live-2", origin_input_text="", origin_input_ids=array("q", range(7)), sampling_params=SamplingParams(temperature=0, max_new_tokens=1))
    req2.output_ids = array("q", [1, 2])
    assert ks.end_lens_of(types.SimpleNamespace(reqs=[req2])) == [9]
    p = _Prompt(pool, rid=req.rid)
    p.fb = lambda n, m: types.SimpleNamespace(req_pool_indices=torch.tensor([1]), rids=[req.rid], kvs_end_lens=ks.end_lens_of(batch))
    with caplog.at_level(logging.INFO):
        p.run_all()
    assert ks._HSTAT["allocs"] == 1 and ks._HSTAT["fallbacks"] == 0
    assert any("stage-buffer on: persistent per prompt" in r.getMessage() and "rid=live-1" in r.getMessage() for r in caplog.records)
    # and the wiring a boot cannot test here is pinned: the ForwardBatch field + its fill in init_new, the pass scope in the model, the tick, the pool-drop hooks
    import inspect

    from flliper.srt import formhp_pfpool as pp
    from flliper.srt import formhp_scheduler_hooks as hooks
    from flliper.srt.model_executor import forward_batch_info as fbi
    from flliper.srt.models import qwen4_exp

    assert "kvs_end_lens" in fbi.ForwardBatch.__dataclass_fields__
    init_src = inspect.getsource(fbi.ForwardBatch.init_new)
    assert "_kvs_end.wanted() and _kvs_end.persist_on()" in init_src and "ret.kvs_end_lens = _kvs_end.end_lens_of(batch)" in init_src
    # W5 / W4: the field only for a real EXTEND (the mode the model's pass scope is entered for) -- not MIXED, not TARGET_VERIFY (= every DFlash decode step), not a draft extend
    assert "if batch.forward_mode == ForwardMode.EXTEND:" in init_src and "forward_mode.is_extend()" not in init_src.split("kvs_end_lens")[0].split("_maybe_init_non_generation_fields")[-1]
    assert "_kvs_scope.stage_pass_scope(_pool_ok)" in inspect.getsource(qwen4_exp.Qwen4ExpModel.forward)
    tick_src = inspect.getsource(hooks.round_tick)
    assert "stage_gc(_kvs_gc.live_rids_of(self))" in tick_src
    assert tick_src.index("_kvs_gc.holders_live()") < tick_src.index("live_rids_of(self)")      # W5: no request list is built while no holder exists
    for fn in (pp._widen, pp.release, pp.shutdown):
        assert "_release_stage_buffers(" in inspect.getsource(fn), fn
    assert inspect.getsource(pp._widen).index("_release_stage_buffers(") < inspect.getsource(pp._widen).index("del pool")


def test_7b_live_lists_see_the_chunked_request_and_the_waiting_queue():
    sched = types.SimpleNamespace(chunked_req=types.SimpleNamespace(rid="c1"), waiting_queue=[types.SimpleNamespace(rid="w1"), types.SimpleNamespace(rid="w2")])
    assert ks.live_rids_of(sched) == ["c1", "w1", "w2"]
    assert ks.live_rids_of(types.SimpleNamespace(chunked_req=None, waiting_queue=None)) == []
    assert ks.live_rids_of(object()) == []


def test_7c_the_price_hook_books_the_capacity_of_the_requests_end_length(pool, form_b_solo):
    """CHUNK-FIT side of the same chain: the scheduler's request list (prefix, rows left) is what ``staging_need_bytes`` prices -- the capacity of the largest end length."""
    ks.note_topk_cells(2051)
    ks.set_pass_requests([(400_000, 20_000), (300_000, 3000)])
    need = ks.staging_need_bytes(rows=4096, prefix=400_000)
    # the pass holds ONE buffer of the largest capacity; the index scratch beside it is the largest of the requests'
    assert need == ks.staging_bytes(max(420_000, 303_000)) + max(ks._seq_price_persist(400_000, 20_000, 4096, credit=True), ks._seq_price_persist(300_000, 3000, 4096, credit=True))
    assert need >= ks.staging_bytes(420_000)                    # the first request's END length, not its pass-n of 404096
    assert need > ks.staging_bytes(404_096)


# ------------------------------------------------------------------------------------------------------ the concern lines: decode / K1 / K2 untouched
def test_8_the_decode_path_and_the_resolve_never_call_the_holder():
    import ast
    import inspect

    from flliper.srt.layers.attention import qwen_sparse_attn_backend as qb

    src = inspect.getsource(qb.QwenSparseAttnBackend)
    tree = ast.parse(src)
    users = set()
    for fn in [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)]:
        seg = ast.get_source_segment(src, fn) or ""
        if "stage_acquire" in seg:
            users.add(fn.name)
    assert users == {"_forward_streamed_prefix_extend"}, users
