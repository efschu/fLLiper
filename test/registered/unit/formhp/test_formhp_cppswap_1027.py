"""formhp-cppswap-1027 -- the swap run copies on C++ lane threads (formhp_swap_engine), CPU only.

The swap threads' Python held the GIL against the scheduler thread (best boot 4 ms GIL wait / 12 ms swap CPU
per round, regressions 11-42 / 26-92 ms). These tests pin stage 1 of the C++ engine on its CPU build (the same source as the CUDA
build, host memcpy on the same lane threads):

* the engine itself: ABI, selftest, submit / query / wait / release, refused plans, unknown tickets, many threads at once;
* every run function the engine takes (``pack_rows_multi``, ``pack_rows_direct_multi``, ``scatter_rows_multi``,
  ``land_rows_direct_multi``, ``pack_fields_rows``, ``pack_fields_rows_direct``) leaves the SAME bytes as the Python path
  (``FLLIPER_FORMHP_SWAP_CPP_ENGINE=0``): fp8 / int32 / bf16 fields, sidecar None / ``[E]`` / ``[E, 1]``, the exact-scale NaN rule
  (finite replaces, NaN / inf keeps), pad zeroing of the direct packs, many layers in one call -- and the engine really ran;
* the named fallbacks: switch 0, a library that does not load, a slot named twice in one scatter.
"""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import ctypes
import logging
import threading

import numpy as np
import pytest
import torch

from flliper.srt.layers.moe import formhp_swap_cascade as sc
from flliper.srt.layers.moe import formhp_swap_engine as se
from flliper.srt.layers.quantization import nvfp4_expert_layouts as nl
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

E = 6
KEY = ("cpu", -1)


@pytest.fixture(autouse=True)
def _engine(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_CPP_ENGINE", "1")
    se.prepare(["cpu"], wait=True)
    assert KEY in se._ENGINES, se._FAILED
    yield


def _block(seed: int, sidecar: str = "f32") -> nl.MarlinExpertBlock:
    g = torch.Generator().manual_seed(seed)

    def ri(*shape):
        return torch.randint(-2**31, 2**31 - 1, shape, generator=g, dtype=torch.int32)

    def f8(*shape):
        return torch.randint(0, 255, shape, generator=g, dtype=torch.uint8).view(torch.float8_e4m3fn)

    gs13 = torch.randn((E, 1), generator=g).to(torch.bfloat16)
    gs2 = torch.randn((E, 1), generator=g).to(torch.bfloat16)
    s13 = s2 = None
    if sidecar == "f32":
        s13, s2 = torch.randn(E, generator=g), torch.randn(E, generator=g)
    elif sidecar == "f32col":
        s13, s2 = torch.randn((E, 1), generator=g), torch.randn((E, 1), generator=g)
    return nl.MarlinExpertBlock(ri(E, 2, 24), ri(E, 3, 8), f8(E, 2, 12), f8(E, 3, 5), gs13, gs2, s13, s2)


def _clone(b):
    return nl.MarlinExpertBlock(*[None if t is None else t.clone() for t in
                                  (b.w13, b.w2, b.s13, b.s2, b.gs13, b.gs2, b.gs13_f32, b.gs2_f32)])


def _same_block(a, b):
    for f in sc.MARLIN_FIELDS + ("gs13_f32", "gs2_f32"):
        x, y = getattr(a, f), getattr(b, f)
        if x is None or y is None:
            assert x is None and y is None, f
            continue
        assert torch.equal(x.contiguous().view(torch.uint8), y.contiguous().view(torch.uint8)), f


def _codec():
    return sc.MarlinPayloadCodec.from_block(_block(0))


def _rows(codec, n, fill=0x5A):
    st = sc._align(sc._HDR_BYTES + codec.nbytes, sc._SLOT_ALIGN)
    return torch.full((n, st), fill, dtype=torch.uint8)


def _items(blocks, per_layer):
    out, j = [], 0
    for l, b in enumerate(blocks):
        for a in per_layer[l]:
            out.append((b, a, j))
            j += 1
    return out


def _both(monkeypatch, fn):
    """fn() with the engine, then with the Python path; asserts the engine ran a job for the first."""
    j0 = se.stats["jobs"]
    a = fn()
    assert se.stats["jobs"] == j0 + 1, "the C++ engine did not take the call"
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_CPP_ENGINE", "0")
    b = fn()
    assert se.stats["jobs"] == j0 + 1, "the switch did not turn the engine off"
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_CPP_ENGINE", "1")
    return a, b


# ---------------------------------------------------------------------------------------------------------------------------
# the engine
# ---------------------------------------------------------------------------------------------------------------------------
def test_engine_abi_plan_query_wait_release():
    L, h = se._LIBS["cpu"], se._ENGINES[KEY]
    src = np.arange(4096, dtype=np.uint8)
    dst = np.full(4096, 7, dtype=np.uint8)
    ops = se._new_ops(3)
    ops[0] = (dst.ctypes.data, src.ctypes.data, 100, 4, 1000, 200, se.COPY, 0)  # 2-D: 4 rows of 100 B
    ops[1] = (dst.ctypes.data + 50, 0, 10, 4, 1000, 0, se.ZERO_HOST, 0)
    f = np.array([1.0, 2.0], dtype=np.float32)
    g = np.array([np.nan, 5.0], dtype=np.float32)
    ops[2] = (f.ctypes.data + 4, g.ctypes.data + 4, 4, 1, 0, 0, se.MERGE_F32, 0)
    t = ctypes.c_int64(0)
    assert L.formhp_swap_submit(h, ops.ctypes.data, 3, 0, 0, ctypes.byref(t)) == 1
    assert L.formhp_swap_wait(h, t.value, 0) == 1
    assert L.formhp_swap_query(h, t.value) == 1
    assert L.formhp_swap_release(h, t.value) == 1
    assert L.formhp_swap_query(h, t.value) == -1002  # released
    want = np.full(4096, 7, dtype=np.uint8)
    for r in range(4):
        want[r * 1000:r * 1000 + 100] = src[r * 200:r * 200 + 100]
        want[r * 1000 + 50:r * 1000 + 60] = 0
    assert np.array_equal(dst, want)
    assert f.tolist() == [1.0, 5.0]
    # a NaN source keeps the target
    ops2 = se._new_ops(1)
    ops2[0] = (f.ctypes.data, g.ctypes.data, 4, 1, 0, 0, se.MERGE_F32, 0)
    assert L.formhp_swap_submit(h, ops2.ctypes.data, 1, 0, 0, ctypes.byref(t)) == 1
    assert L.formhp_swap_wait(h, t.value, 0) == 1
    L.formhp_swap_release(h, t.value)
    assert f.tolist() == [1.0, 5.0]
    # refused plans: unknown kind, zero width, a device op in the CPU build -- nothing is queued
    for bad in ((dst.ctypes.data, src.ctypes.data, 4, 1, 0, 0, 9, 0), (dst.ctypes.data, src.ctypes.data, 0, 1, 0, 0, se.COPY, 0),
                (dst.ctypes.data, 0, 4, 1, 0, 0, se.ZERO_DEV, 0), (dst.ctypes.data, src.ctypes.data, 8, 2, 4, 8, se.COPY, 0)):
        ops2[0] = bad
        assert L.formhp_swap_submit(h, ops2.ctypes.data, 1, 0, 0, ctypes.byref(t)) < 0
    # FORMHP_SWAP_F_INLINE (the scheduler thread's commit): issued on the calling thread -- done when submit returns
    i0 = se.engine_stats(KEY)["inline"]
    f[:] = [1.0, 2.0]
    ops2[0] = (f.ctypes.data, g.ctypes.data + 4, 4, 1, 0, 0, se.MERGE_F32, 0)
    assert L.formhp_swap_submit(h, ops2.ctypes.data, 1, 0, se.F_INLINE, ctypes.byref(t)) == 1
    assert L.formhp_swap_query(h, t.value) == 1 and f.tolist() == [5.0, 2.0]
    L.formhp_swap_release(h, t.value)
    st = se.engine_stats(KEY)
    assert st["inline"] == i0 + 1
    assert st["lanes"] == se.LANES and st["broken"] == 0 and st["failures"] == 0


def test_engine_many_threads():
    """Several Python threads hand plans over at once (the staging thread + its lanes): every job lands its own bytes."""
    codec = _codec()
    blocks = [_block(200 + l) for l in range(4)]
    per_layer = [[0, 5], [1, 2, 3], [4], [0, 1, 2, 3, 4, 5]]
    items = _items(blocks, per_layer)
    ref = _rows(codec, len(items))
    sc._pack_block_rows_legacy(codec, blocks[0], per_layer[0], ref[0:2])
    j = 0
    for l, b in enumerate(blocks):
        n = len(per_layer[l])
        sc._pack_block_rows_legacy(codec, b, per_layer[l], ref[j:j + n])
        j += n
    outs = [_rows(codec, len(items)) for _ in range(8)]
    errs = []

    def work(o):
        try:
            for _ in range(20):
                sc.pack_rows_multi(codec, items, o)
        except BaseException as e:  # noqa: BLE001
            errs.append(e)

    ts = [threading.Thread(target=work, args=(o,)) for o in outs]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert not errs
    for o in outs:
        assert torch.equal(o, ref)


# ---------------------------------------------------------------------------------------------------------------------------
# bit identity with the Python path
# ---------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("sidecar", ["f32", "none", "f32col"])
@pytest.mark.parametrize("direct", [False, True])
def test_pack_rows_same_bytes(monkeypatch, sidecar, direct):
    codec = _codec()
    blocks = [_block(10 + l, sidecar if l % 2 == 0 else "f32") for l in range(5)]
    per_layer = [[3, 0], [5], [1, 2, 4], [0], [5, 3]]
    items = _items(blocks, per_layer)
    fn = sc.pack_rows_direct_multi if direct else sc.pack_rows_multi

    def run():
        rows = _rows(codec, len(items) + 1)  # one row no item names: its pads are zeroed by the direct pack too
        r = fn(codec, items, rows)
        return rows, r

    (a, ra), (b, rb) = _both(monkeypatch, run)
    assert torch.equal(a, b)
    assert ra == rb


@pytest.mark.parametrize("sidecar", ["f32", "none", "f32col"])
@pytest.mark.parametrize("direct", [False, True])
def test_cuda_plan_host_rows_nan_words(monkeypatch, sidecar, direct):
    """The CUDA engine's pack into HOST rows writes the NaN words of blocks without sidecar on the planning thread (no H2H
    copy on the lane stream): the plan made for key ("cuda", 0), executed here by the CPU build, = the Python path."""
    codec = _codec()
    blocks = [_block(30 + l, sidecar if l % 2 == 0 else "f32") for l in range(4)]
    items = _items(blocks, [[3, 0], [5], [1, 2, 4], [0]])
    rows = _rows(codec, len(items) + 1)
    got = se._items(codec, items, rows, True, "t")
    ops = se.plan_pack(codec, got, rows, sc._HDR_BYTES, direct, ("cuda", 0))
    assert ops is not None and not (ops["kind"] == se.ZERO_DEV).any()
    L, h = se._LIBS["cpu"], se._ENGINES[KEY]
    t = ctypes.c_int64(0)
    assert L.formhp_swap_submit(h, ops.ctypes.data, int(ops.shape[0]), 0, 0, ctypes.byref(t)) == 1
    assert L.formhp_swap_wait(h, t.value, 0) == 1
    L.formhp_swap_release(h, t.value)
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_CPP_ENGINE", "0")
    ref = _rows(codec, len(items) + 1)
    (sc.pack_rows_direct_multi if direct else sc.pack_rows_multi)(codec, items, ref)
    assert torch.equal(rows, ref)
    # a row named twice with a block without sidecar: not planned (the Python path's item order decides)
    if sidecar == "none":
        dup = [(blocks[0], 3, 0), (blocks[1], 5, 0)]
        assert se.plan_pack(codec, se._items(codec, dup, rows, True, "t"), rows, sc._HDR_BYTES, direct, ("cuda", 0)) is None


@pytest.mark.parametrize("sidecar", ["f32", "none", "f32col"])
def test_scatter_rows_same_bytes_nan_rule(monkeypatch, sidecar):
    codec = _codec()
    src = [_block(40 + l, "f32") for l in range(4)]
    per_layer = [[1, 4], [0], [2, 3, 5], [5]]
    rows = _rows(codec, 7)
    sc._pack_block_rows_legacy(codec, src[0], per_layer[0], rows[0:2])
    sc.pack_rows_multi(codec, _items(src, per_layer), rows)
    ex = sc.exact_view(codec, rows, sc._HDR_BYTES)
    ex[0, 0] = float("nan")  # NaN keeps the sidecar value
    ex[2, 1] = float("nan")
    ex[3, 0] = float("inf")  # not finite: keeps too
    ex[4, 1] = float("-inf")
    base = [_block(70 + l, sidecar) for l in range(4)]
    dst_items = [[0, 2], [5], [1, 3, 4], [0]]

    def run():
        dst = [_clone(b) for b in base]
        sc.scatter_rows_multi(codec, _items(dst, dst_items), rows)
        return dst

    a, b = _both(monkeypatch, run)
    for x, y in zip(a, b):
        _same_block(x, y)
    if sidecar != "none":  # the rule itself, not only "same as Python": slot 0 of layer 0 kept its gs13_f32
        assert float(a[0].gs13_f32.reshape(-1)[0]) == float(base[0].gs13_f32.reshape(-1)[0])


@pytest.mark.parametrize("sidecar", ["f32", "none", "f32col"])
def test_land_rows_direct_same_bytes_nan_rule(monkeypatch, sidecar):
    codec = _codec()
    src = [_block(90 + l, "f32") for l in range(3)]
    per_layer = [[0, 1], [2], [3, 4, 5]]
    rows = _rows(codec, 6)
    sc.pack_rows_multi(codec, _items(src, per_layer), rows)
    ex = sc.exact_view(codec, rows, sc._HDR_BYTES)
    ex[1, 0] = float("nan")
    ex[5, 1] = float("inf")
    base = [_block(120 + l, sidecar) for l in range(3)]
    picks = [(0, 4, 0), (0, 1, 1), (1, 0, 2), (2, 5, 3), (2, 2, 4), (2, 3, 5)]  # (layer, slot, row)

    def run():
        dst = [_clone(b) for b in base]
        r = sc.land_rows_direct_multi(codec, [(dst[l], a, j) for l, a, j in picks], rows)
        return dst, r

    (a, ra), (b, rb) = _both(monkeypatch, run)
    assert ra == rb
    for x, y in zip(a, b):
        _same_block(x, y)


@pytest.mark.parametrize("direct", [False, True])
def test_pack_fields_same_bytes(monkeypatch, direct):
    codec = _codec()
    blk = _block(150)
    n = 4
    fields = {f: getattr(blk, f)[1:1 + n].contiguous() for f in sc.MARLIN_FIELDS}
    exact = torch.tensor([[1.5, float("nan")], [2.0, 3.0], [float("inf"), -0.0], [4.25, 5.5]], dtype=torch.float32)
    fn = sc.pack_fields_rows_direct if direct else sc.pack_fields_rows

    def run():
        rows = _rows(codec, n)
        r = fn(codec, fields, exact, rows)
        return rows, r

    (a, ra), (b, rb) = _both(monkeypatch, run)
    assert torch.equal(a, b)
    assert ra == rb


def test_mailbox_and_bar1_callers_same_bytes(monkeypatch):
    """The callers on top (BAR1 put_runs / land_runs, mailbox put_block_runs) through the engine = through Python."""
    codec = _codec()
    blocks = {l: _block(300 + l) for l in range(3)}
    items = [(0, 0, 10, 2), (1, 0, 11, 5), (2, 2, 12, 1), (3, 1, 13, 0)]

    def run():
        lanes = sc.SwapBar1Lanes.in_process(codec, slots=8, n_seats=1)
        lanes.put_runs(0, 7, items, blocks)
        own = lanes.regions[0]
        up = lanes.rows(0, sc.UP, 0, 4)
        up.copy_(lanes.rows(0, sc.DOWN, 0, 4))
        up[:, :16].copy_(torch.tensor([[7, it[1], it[2], 1] for it in items], dtype=torch.int32).view(torch.uint8))
        dst = {l: _clone(b) for l, b in blocks.items()}
        lanes.land_runs(0, 7, [([0, 1], 0, [10, 11], dst[0], [3, 4]), ([2], 2, [12], dst[2], [0]), ([3], 1, [13], dst[1], [5])])
        return own.clone(), dst

    (oa, da), (ob, db) = _both_n(monkeypatch, run)
    assert torch.equal(oa, ob)
    for l in da:
        _same_block(da[l], db[l])


def _both_n(monkeypatch, fn):
    j0 = se.stats["jobs"]
    a = fn()
    assert se.stats["jobs"] > j0, "the C++ engine did not take the calls"
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_CPP_ENGINE", "0")
    j1 = se.stats["jobs"]
    b = fn()
    assert se.stats["jobs"] == j1
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_CPP_ENGINE", "1")
    return a, b


# ---------------------------------------------------------------------------------------------------------------------------
# named fallbacks
# ---------------------------------------------------------------------------------------------------------------------------
def test_scatter_duplicate_slot_runs_python(caplog):
    codec = _codec()
    src = _block(500)
    rows = _rows(codec, 2)
    sc.pack_block_rows(codec, src, [1, 2], rows)
    dst = _block(501)
    caplog.set_level(logging.WARNING, logger=se.__name__)
    j0 = se.stats["jobs"]
    sc.scatter_rows_multi(codec, [(dst, 3, 0), (dst, 3, 1)], rows)
    assert se.stats["jobs"] == j0
    ref = _block(501)
    sc._scatter_rows_to_block_legacy(codec, ref, [3], rows[0:1])
    sc._scatter_rows_to_block_legacy(codec, ref, [3], rows[1:2])
    _same_block(dst, ref)
    assert any("a slot named twice" in r.getMessage() for r in caplog.records) or "scatter: a slot named twice in one call" in se._NAMED


def test_load_failure_is_named_and_python_runs(monkeypatch, caplog):
    codec = _codec()
    blocks = [_block(600 + l) for l in range(2)]
    items = _items(blocks, [[0, 1], [2]])
    se.reset_for_tests()
    saved = se._LIBS.pop("cpu", None)
    try:
        monkeypatch.setattr(se, "build_library", lambda kind, force=False: (_ for _ in ()).throw(RuntimeError("no compiler")))
        caplog.set_level(logging.WARNING, logger=se.__name__)
        se._start(KEY).join()
        assert KEY in se._FAILED and "no compiler" in se._FAILED[KEY]
        assert any("FORMHP-SWAPCPP FALLBACK python" in r.getMessage() and "no compiler" in r.getMessage() for r in caplog.records)
        j0 = se.stats["jobs"]
        a = _rows(codec, 3)
        sc.pack_rows_multi(codec, items, a)  # no engine: the Python path, no boot abort
        assert se.stats["jobs"] == j0
        b = _rows(codec, 3)
        sc._pack_block_rows_legacy(codec, blocks[0], [0, 1], b[0:2])
        sc._pack_block_rows_legacy(codec, blocks[1], [2], b[2:3])
        assert torch.equal(a, b)
    finally:
        if saved is not None:
            se._LIBS["cpu"] = saved
        se.reset_for_tests()


def test_switch_off_never_opens(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_CPP_ENGINE", "0")
    se.reset_for_tests()
    se.prepare(["cpu"], wait=True)
    assert KEY not in se._ENGINES and KEY not in se._OPENING
    codec = _codec()
    blk = _block(700)
    rows = _rows(codec, 1)
    j0 = se.stats["jobs"]
    sc.pack_block_rows(codec, blk, [4], rows)
    assert se.stats["jobs"] == j0 and KEY not in se._OPENING


# ---------------------------------------------------------------------------------------------------------------------------
# formhp-pkgh-1028: the silent branches are counted + named, a failed job pauses the engine instead of switching it off
# ---------------------------------------------------------------------------------------------------------------------------
def test_rejects_counted_per_branch_and_named_once(caplog):
    codec = _codec()
    blk = _block(800)
    n = 3
    caplog.set_level(logging.INFO, logger=se.__name__)
    j0 = se.stats["jobs"]
    # pack_fields: a non-contiguous field (Python path, bytes as before), twice -> counted twice, named once
    fields = {f: getattr(blk, f)[0:n].contiguous() for f in sc.MARLIN_FIELDS}
    fields["w13"] = torch.empty_like(getattr(blk, "w13")[0:n]).transpose(1, 2).contiguous().transpose(1, 2)
    fields["w13"].copy_(getattr(blk, "w13")[0:n])
    assert not fields["w13"].is_contiguous()
    exact = torch.ones((n, 2), dtype=torch.float32)
    for _ in range(2):
        sc.pack_fields_rows(codec, fields, exact, _rows(codec, n))
    assert se.rejects.get("fields_contig") == 2
    assert sum("a stacked field is not contiguous" in r.getMessage() for r in caplog.records) == 1
    # exact scales of the wrong form
    fields["w13"] = getattr(blk, "w13")[0:n].contiguous()
    sc.pack_fields_rows(codec, fields, torch.ones((n, 2), dtype=torch.float64), _rows(codec, n))
    assert se.rejects.get("exact_form") == 1
    # _items: a slot index outside its block / a row index outside the rows -> counted, the Python path raises its error
    for items, branch in (([(blk, E + 3, 0)], "items_slot_range"), ([(blk, 1, 5)], "items_row_range")):
        with pytest.raises(Exception):
            sc.pack_rows_multi(codec, items, _rows(codec, 1))
        assert se.rejects.get(branch) == 1
    assert se.stats["jobs"] == j0
    # the stats line carries the per-branch counts
    caplog.clear()
    se._stats_line(KEY)
    line = [r.getMessage() for r in caplog.records if "rejects[" in r.getMessage()]
    assert line and "fields_contig=2" in line[0] and "exact_form=1" in line[0] and "broken_jobs=" in line[0]
    assert "job_failures=0" in line[0]


def _pack_case(seed):
    codec = _codec()
    blocks = [_block(seed + l) for l in range(2)]
    items = _items(blocks, [[0, 1], [2, 5]])
    ref = _rows(codec, 4)
    sc._pack_block_rows_legacy(codec, blocks[0], [0, 1], ref[0:2])
    sc._pack_block_rows_legacy(codec, blocks[1], [2, 5], ref[2:4])
    return codec, items, ref


def test_failed_job_pauses_the_engine_and_reopens(monkeypatch, caplog):
    codec, items, ref = _pack_case(900)
    monkeypatch.setattr(se, "_retry_cfg", lambda: (3, 2))
    L, h = se._LIBS["cpu"], se._ENGINES[KEY]
    caplog.set_level(logging.WARNING, logger=se.__name__)
    try:
        assert L.formhp_swap_inject_fail(h, 1, 0) == 1
        j0, b0 = se.stats["jobs"], se.stats["broken_jobs"]
        rows = _rows(codec, 4)
        sc.pack_rows_multi(codec, items, rows)  # the job fails -> no raise, the call re-runs on the Python path
        assert torch.equal(rows, ref)
        assert se.stats["jobs"] == j0 and se.stats["broken_jobs"] == b0 + 1
        assert KEY in se._ENGINES and KEY not in se._FAILED and se._COOL.get(KEY) == 3
        st = se.engine_stats(KEY)
        assert st["broken"] == 0 and st["job_failures"] == 1
        assert any("JOB FAILED pack" in r.getMessage() and "pauses 3 calls" in r.getMessage() for r in caplog.records)
        # two paused calls: the Python path, counted
        for _ in range(2):
            rows = _rows(codec, 4)
            sc.pack_rows_multi(codec, items, rows)
            assert torch.equal(rows, ref)
        assert se.stats["jobs"] == j0 and se.rejects.get("paused") == 2
        # the third call reopens and the engine takes it again
        rows = _rows(codec, 4)
        sc.pack_rows_multi(codec, items, rows)
        assert torch.equal(rows, ref) and se.stats["jobs"] == j0 + 1 and KEY not in se._COOL
        assert any("REOPENED cpu" in r.getMessage() for r in caplog.records)
    finally:
        se.reset_for_tests()


def test_failed_jobs_beyond_retry_max_switch_off(monkeypatch, caplog):
    codec, items, ref = _pack_case(950)
    monkeypatch.setattr(se, "_retry_cfg", lambda: (1, 1))
    L, h = se._LIBS["cpu"], se._ENGINES[KEY]
    caplog.set_level(logging.WARNING, logger=se.__name__)
    try:
        L.formhp_swap_inject_fail(h, 2, 0)
        for _ in range(2):  # failure 1 -> pause 1 call; the next call reopens, fails again: 2 > RETRY_MAX=1 -> off
            rows = _rows(codec, 4)
            sc.pack_rows_multi(codec, items, rows)
            assert torch.equal(rows, ref)
        assert KEY in se._FAILED and KEY not in se._ENGINES
        assert any("OFF for this boot" in r.getMessage() and "RETRY_MAX=1" in r.getMessage() for r in caplog.records)
        j0 = se.stats["jobs"]
        rows = _rows(codec, 4)
        sc.pack_rows_multi(codec, items, rows)
        assert torch.equal(rows, ref) and se.stats["jobs"] == j0 and se.rejects.get("engine_off", 0) >= 1
    finally:
        se.reset_for_tests()


@pytest.mark.parametrize("case", ["sticky", "retry_off"])
def test_sticky_failure_or_retry_off_is_permanent(monkeypatch, case):
    """A sticky CUDA error breaks the engine (EBROKEN on every later submit); RETRY_MAX=0 = the old rule (first failure = off)."""
    codec, items, ref = _pack_case(980)
    if case == "retry_off":
        monkeypatch.setattr(se, "_retry_cfg", lambda: (256, 0))
    L, h = se._LIBS["cpu"], se._ENGINES[KEY]
    try:
        L.formhp_swap_inject_fail(h, 1, 1 if case == "sticky" else 0)
        rows = _rows(codec, 4)
        sc.pack_rows_multi(codec, items, rows)
        assert torch.equal(rows, ref)
        assert KEY in se._FAILED and KEY not in se._COOL
        st = (lambda o: (L.formhp_swap_stats(h, o, 9), list(o))[1])((ctypes.c_int64 * 9)())
        assert st[6] == (1 if case == "sticky" else 0)  # broken flag of the C++ engine
        if case == "sticky":
            t = ctypes.c_int64(0)
            ops = se._new_ops(1)
            src = np.zeros(8, dtype=np.uint8)
            ops[0] = (src.ctypes.data, src.ctypes.data + 4, 4, 1, 0, 0, se.COPY, 0)
            assert L.formhp_swap_submit(h, ops.ctypes.data, 1, 0, 0, ctypes.byref(t)) == se.EBROKEN
    finally:
        se.reset_for_tests()
