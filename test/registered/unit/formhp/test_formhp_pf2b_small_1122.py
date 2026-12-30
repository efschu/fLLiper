# SPDX-License-Identifier: Apache-2.0
"""formhp-pf2b-small-1122 (43): the small segments of PF2b's stage pool never lie in a lent row, and a refused RETURN names torch's blocks.

Z1B62 (20fd869e24, 22.11.): the card of the LAST stage (3080a, layers [39,48)) refused RETURN 2657 times -- "22 MiB live in 2 block(s)" -- and the
largest python tensor in the lent rows had 256 bytes: 24 tiny tensors that other modules cache at their first use (the GDN chunk tables of
``gdn_blackwell.prepare_metadata_cutedsl``, ``qwen_sparse_attn_backend._ROWSBOUND["acc"]``, ``fused_qk_rmsnorm_rope_gate._BAD_POS_FLAGS``: "address fixed for
the life of the process"). They are born in the stage thread, i.e. in the stage pool, i.e. in torch's 2-MiB small-pool segment inside a lent row -- the finding
of formhp-central-1118 jj on the host's alias, and its remedy: such a block comes from cudaMalloc.

Pinned here, CPU only (the allocator compiled, CUDA faked through the fhpr_set_cuda seam):
  (1) armed, a block up to the small size comes from cudaMalloc, is NOT part of fhpr_live / fhpr_spill_live (RETURN's "empty pool"), is freed with cudaFree;
      beyond the cap it goes into the rows again and is counted; a large block always lies in the rows;
  (2) unarmed (every other user of the source) nothing changes;
  (3) leftover_blocks: torch's snapshot, only segments in a lent range, only blocks that are not free, the allocation stack, a segment held free;
  (4) the holder names a closure, a foreign frame (a parked thread), and who holds a tuple -- and never the scan's own cell;
  (5) the allocation stacks are switched once per lend and obey their knob.
"""

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

import ctypes
import threading

import pytest
import torch

from flliper.srt import formhp_peer_rows as PR

MIB = 1 << 20


@pytest.fixture(scope="module")
def so(tmp_path_factory):
    path, why = PR.build_allocator(str(tmp_path_factory.mktemp("fhpr")))
    if path is None:
        pytest.skip(f"no compiler: {why}")
    return path


def _lib(so):
    import shutil
    import tempfile

    d = tempfile.mkdtemp()                                                 # a fresh image per test: the allocator's state is static
    cp = shutil.copy(so, d + "/fhpr_copy.so")
    lib = PR._load(cp)
    lib.fhpr_malloc.restype = ctypes.c_void_p
    lib.fhpr_malloc.argtypes = [ctypes.c_ssize_t, ctypes.c_int, ctypes.c_void_p]
    lib.fhpr_free.restype = None
    lib.fhpr_free.argtypes = [ctypes.c_void_p, ctypes.c_ssize_t, ctypes.c_int, ctypes.c_void_p]
    return lib


def _fake_cuda(lib, n=8):
    bufs = [ctypes.create_string_buffer(2 * MIB) for _ in range(n)]
    free = [ctypes.addressof(b) for b in bufs]
    calls, frees = [], []
    CM = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t)
    CF = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p)

    def cmalloc(pp, size):
        calls.append(int(size))
        pp[0] = free.pop(0)
        return 0

    def cfree(p):
        frees.append(int(p))
        return 0

    keep = (CM(cmalloc), CF(cfree), bufs)
    lib.fhpr_set_cuda(keep[0], keep[1])
    return calls, frees, keep


def test_small_segments_of_the_stage_pool_come_from_cudamalloc_and_do_not_hold_the_rows(so):
    lib = _lib(so)
    rows = ctypes.create_string_buffer(64 * MIB)
    a0 = ctypes.addressof(rows)
    calls, frees, keep = _fake_cuda(lib)
    assert lib.fhpr_add(a0, 64 * MIB)
    lib.fhpr_set_stage_small(2 * MIB, 4 * MIB)                             # torch's small segment; at most two of them outside
    s1 = lib.fhpr_malloc(2 * MIB, 0, None)
    assert calls == [2 * MIB] and not (a0 <= s1 < a0 + 64 * MIB)           # NOT in a lent row
    assert lib.fhpr_live() == 0 and lib.fhpr_spill_live() == 0 and lib.fhpr_blocks() == 0     # RETURN's "empty pool" does not see it
    assert lib.fhpr_stage_small_live() == 2 * MIB and lib.fhpr_stage_small_blocks() == 1 and lib.fhpr_stage_smalls() == 1
    big = lib.fhpr_malloc(20 * MIB, 0, None)                               # a large segment: always in the rows
    assert a0 <= big < a0 + 64 * MIB and lib.fhpr_live() == 20 * MIB and calls == [2 * MIB]
    s2 = lib.fhpr_malloc(2 * MIB, 0, None)
    s3 = lib.fhpr_malloc(2 * MIB, 0, None)                                 # beyond the cap: into the rows again, counted
    assert len(calls) == 2 and a0 <= s3 < a0 + 64 * MIB
    assert lib.fhpr_stage_small_full() == 1 and lib.fhpr_stage_small_peak() == 4 * MIB and lib.fhpr_live() == 22 * MIB
    lib.fhpr_free(big, 20 * MIB, 0, None)
    lib.fhpr_free(s3, 2 * MIB, 0, None)
    assert lib.fhpr_live() == 0 and frees == []                            # the rows are empty while s1 / s2 (the caches of other modules) still live
    assert lib.fhpr_stage_small_live() == 4 * MIB and lib.fhpr_reset() == 1
    lib.fhpr_free(s2, 2 * MIB, 0, None)
    assert frees == [s2] and lib.fhpr_stage_small_live() == 2 * MIB and lib.fhpr_stage_small_blocks() == 1
    lib.fhpr_free(s1, 2 * MIB, 0, None)
    assert frees == [s2, s1] and lib.fhpr_stage_small_live() == 0 and lib.fhpr_stage_smalls() == 2
    assert rows and keep


def test_the_pass_pool_keeps_the_spill_rules_and_its_small_segments_out_of_the_rows(so):
    """(45) Z1B64: the stage PASS allocates through the spill entry, not through fhpr_malloc -- (43) left its small segment in a lent row. The pass pool's
    own entry: small -> cudaMalloc (the stage-small table, not RETURN's), large -> the rows, large beyond the rows -> the counted overflow."""
    lib = _lib(so)
    lib.fhpr_malloc_stage.restype = ctypes.c_void_p
    lib.fhpr_malloc_stage.argtypes = [ctypes.c_ssize_t, ctypes.c_int, ctypes.c_void_p]
    lib.fhpr_malloc_spill.restype = ctypes.c_void_p
    lib.fhpr_malloc_spill.argtypes = [ctypes.c_ssize_t, ctypes.c_int, ctypes.c_void_p]
    rows = ctypes.create_string_buffer(24 * MIB)
    a0 = ctypes.addressof(rows)
    inside = lambda p: a0 <= p < a0 + 24 * MIB                                           # noqa: E731
    calls, frees, keep = _fake_cuda(lib)
    assert lib.fhpr_add(a0, 24 * MIB)
    lib.fhpr_set_stage_small(2 * MIB, 64 * MIB)
    s1 = lib.fhpr_malloc_stage(2 * MIB, 0, None)
    assert not inside(s1) and lib.fhpr_live() == 0 and lib.fhpr_spill_live() == 0 and lib.fhpr_stage_small_live() == 2 * MIB
    big = lib.fhpr_malloc_stage(20 * MIB, 0, None)
    assert inside(big) and lib.fhpr_live() == 20 * MIB
    over = lib.fhpr_malloc_stage(2 * MIB + 512, 0, None)                                 # not small, and... it still fits the rows' last 4 MiB
    assert inside(over) and lib.fhpr_spill_live() == 0
    over2 = lib.fhpr_malloc_stage(2 * MIB + 512, 0, None)                                # beyond the rows: the counted overflow (the fake hands out 2-MiB buffers:
    assert not inside(over2) and lib.fhpr_spill_live() > 0                               # only the bookkeeping is under test)
    # the normal round's room pool is NOT touched by the stage-small route, armed or not
    room = lib.fhpr_malloc_spill(1 * MIB, 0, None)
    assert inside(room) and lib.fhpr_stage_smalls() == 1
    for p, n in ((big, 20 * MIB), (over, 2 * MIB + 512), (over2, 2 * MIB + 512), (room, 1 * MIB)):
        lib.fhpr_free(p, n, 0, None)
    assert lib.fhpr_live() == 0 and lib.fhpr_spill_live() == 0 and lib.fhpr_reset() == 1   # RETURN's "empty pool" while s1 (another module's cache) lives
    assert lib.fhpr_stage_small_live() == 2 * MIB
    lib.fhpr_free(s1, 2 * MIB, 0, None)
    assert lib.fhpr_stage_small_live() == 0 and s1 in frees
    assert rows and keep


def test_the_pass_pool_is_a_pool_of_its_own_with_its_own_entry(monkeypatch):
    PR.reset_for_tests()
    made, armed = [], []

    class _L:
        def fhpr_live(self):
            return 0

        def fhpr_set_stage_small(self, mx, cap):
            armed.append((mx, cap))

    monkeypatch.setitem(PR._ST, "stage_small_said", True)
    PR._ST.update(lent={0: 3}, lib=_L(), path="/x.so")
    f = lambda name: (lambda: made.append(name) or name)                                 # noqa: E731
    assert PR.stage_pool(mempool_factory=f("build"), use_pool=lambda p: p) == "build"
    assert PR.stage_pool(mempool_factory=f("room"), use_pool=lambda p: p, spill=True) == "room"
    assert PR.stage_pool(mempool_factory=f("pass"), use_pool=lambda p: p, spill=True, stage_pass=True) == "pass"
    assert PR.stage_pool(mempool_factory=f("again"), use_pool=lambda p: p, spill=True, stage_pass=True) == "pass" and made == ["build", "room", "pass"]

    # the real path names the allocator's entry: fhpr_malloc_stage for the pass, the old ones for the others; the pass and the build arm the small route
    import types

    entries = []
    fake = types.SimpleNamespace(cuda=types.SimpleNamespace(
        memory=types.SimpleNamespace(CUDAPluggableAllocator=lambda path, m, fr: entries.append((m, fr)) or types.SimpleNamespace(allocator=lambda: m)),
        MemPool=lambda a: f"pool:{a}", use_mem_pool=lambda p: p))
    monkeypatch.setitem(__import__("sys").modules, "torch", fake)
    PR._drop_pool()
    PR._ST.update(lent={0: 3})
    assert PR.stage_pool(spill=True, stage_pass=True) == "pool:fhpr_malloc_stage" and len(armed) == 1
    assert PR.stage_pool(spill=True) == "pool:fhpr_malloc_spill" and len(armed) == 1     # the room pool: never armed
    assert PR.stage_pool() == "pool:fhpr_malloc" and len(armed) == 2
    assert entries == [("fhpr_malloc_stage", "fhpr_free"), ("fhpr_malloc_spill", "fhpr_free"), ("fhpr_malloc", "fhpr_free")]
    monkeypatch.undo()
    PR.reset_for_tests()


def test_unarmed_nothing_changes_and_a_failing_cudamalloc_falls_back_into_the_rows(so):
    lib = _lib(so)
    rows = ctypes.create_string_buffer(8 * MIB)
    a0 = ctypes.addressof(rows)
    calls, _frees, keep = _fake_cuda(lib, n=0)                             # a cudaMalloc that would raise if it were asked
    assert lib.fhpr_add(a0, 8 * MIB)
    p = lib.fhpr_malloc(2 * MIB, 0, None)                                  # unarmed: the rows, as before
    assert a0 <= p < a0 + 8 * MIB and calls == [] and lib.fhpr_live() == 2 * MIB and lib.fhpr_stage_smalls() == 0
    lib.fhpr_free(p, 2 * MIB, 0, None)

    CM = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t)
    CF = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p)
    bad = (CM(lambda pp, n: 2), CF(lambda p: 0))                           # cudaMalloc fails (out of memory): the block must still be served
    lib.fhpr_set_cuda(bad[0], bad[1])
    lib.fhpr_set_stage_small(2 * MIB, 64 * MIB)
    q = lib.fhpr_malloc(2 * MIB, 0, None)
    assert a0 <= q < a0 + 8 * MIB and lib.fhpr_stage_small_full() == 1 and lib.fhpr_stage_small_live() == 0
    assert rows and keep and bad


def test_the_knobs(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_PF2B_STAGE_SMALL_MIB", raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_PF2B_STAGE_SMALL_CAP_MIB", raising=False)
    assert PR.stage_small_bytes() == (2 * MIB, 64 * MIB)                   # ON by default: torch's small-pool segment
    monkeypatch.setenv("FLLIPER_FORMHP_PF2B_STAGE_SMALL_MIB", "0")
    monkeypatch.setenv("FLLIPER_FORMHP_PF2B_STAGE_SMALL_CAP_MIB", "nonsense")
    assert PR.stage_small_bytes() == (0, 64 * MIB)

    class Lib:
        got = None

        def fhpr_set_stage_small(self, mx, cap):
            Lib.got = (mx, cap)

    monkeypatch.delenv("FLLIPER_FORMHP_PF2B_STAGE_SMALL_MIB", raising=False)
    monkeypatch.setitem(PR._ST, "stage_small_said", False)
    PR._arm_stage_small(Lib())
    assert Lib.got == (2 * MIB, 64 * MIB)
    PR._arm_stage_small(object())                                          # a fake lib of an older test: nothing to arm, no error
    monkeypatch.setitem(PR._ST, "lib", None)
    assert PR.stage_small_stats() == {"live_mib": 0.0, "peak_mib": 0.0, "blocks": 0.0, "taken": 0.0, "full": 0.0}


def test_leftover_blocks_names_what_is_not_free_in_the_lent_rows():
    fr = [{"filename": "/x/site-packages/torch/_tensor.py", "line": 1, "name": "inner"},
          {"filename": "/src/flliper/srt/layers/attention/qwen_sparse_attn_backend.py", "line": 675, "name": "_rowsbound"},
          {"filename": "/src/flliper/srt/formhp_pf2b_meta.py", "line": 300, "name": "run_stage"}]
    segs = [
        {"address": 1000, "total_size": 20 * MIB, "segment_type": "large", "segment_pool_id": (1, 7), "blocks": [
            {"address": 1000, "size": 5 * MIB, "requested_size": 5 * MIB - 3, "state": "active_allocated", "frames": fr},
            {"address": 2000, "size": 15 * MIB, "requested_size": 0, "state": "inactive", "frames": []}]},
        {"address": 5000, "total_size": 2 * MIB, "segment_type": "small", "segment_pool_id": (1, 7), "blocks": [
            {"address": 5000, "size": 512, "requested_size": 256, "state": "active_awaiting_free", "frames": []},
            {"address": 5512, "size": 2 * MIB - 512, "requested_size": 0, "state": "inactive", "frames": []}]},
        {"address": 7000, "total_size": 12 * MIB, "segment_type": "large", "segment_pool_id": (1, 7), "blocks": [
            {"address": 7000, "size": 12 * MIB, "requested_size": 0, "state": "inactive", "frames": []}]},
        {"address": 900000, "total_size": 20 * MIB, "segment_type": "large", "segment_pool_id": (0, 0), "blocks": [      # the card's normal pool: not ours
            {"address": 900000, "size": 20 * MIB, "requested_size": 20 * MIB, "state": "active_allocated", "frames": fr}]},
    ]
    got = PR.leftover_blocks([(1000, 3000), (5000, 1000), (7000, 10)], snapshot=lambda: segs)
    assert len(got) == 3
    assert got[0].startswith("a large segment of 12 MiB held free")                                    # largest first
    assert got[1].startswith("5.00MiB (requested 5242877 B) active_allocated in a large segment of 20 MiB @ ")
    assert "qwen_sparse_attn_backend.py:675:_rowsbound < formhp_pf2b_meta.py:300:run_stage" in got[1] and "_tensor.py" not in got[1]
    assert got[2].startswith("0.00MiB (requested 256 B) active_awaiting_free in a small segment of 2 MiB @ no stack recorded")
    assert PR.leftover_blocks([(1000, 3000), (5000, 1000), (7000, 10)], limit=1, snapshot=lambda: segs)[1] == "... (3 in all)"
    assert PR.leftover_blocks([], snapshot=lambda: segs) == []
    assert PR.leftover_blocks([(1, 2)], snapshot=lambda: 1 / 0)[0].startswith("(snapshot failed: ZeroDivisionError")


def _rng(t):
    st = t.untyped_storage()
    return (int(st.data_ptr()), int(st.nbytes()))


class _Cache:
    pass


def test_the_holder_names_a_closure_a_parked_frame_and_who_holds_a_tuple():
    # an attribute: named as before -- and NOT 'cell' (Z1B61 / Z1B62: every hit was 'held by a cell', the scan's own)
    c = _Cache()
    c.flag = torch.zeros(1, dtype=torch.int32)
    got = PR.leftover_tensors([_rng(c.flag)], objects=[c.flag])
    assert "_Cache.flag" in got[0] and "cell" not in got[0] and "frame" not in got[0]

    # a closure (functools-style caches, kernel launchers)
    def make():
        t = torch.zeros(2, dtype=torch.int64)

        def kernel_launcher():
            return t

        return kernel_launcher, _rng(t)

    fn, rng = make()
    got = PR.leftover_tensors([rng], objects=[fn()])
    assert "closure of " in got[0] and "kernel_launcher" in got[0]

    # a tuple in a cache dict of an object: the tuple AND its owner
    c.cache = {("chunks", 64): (torch.zeros(32, 2, dtype=torch.int32), torch.zeros(2, dtype=torch.int64), torch.zeros(1, dtype=torch.int32))}
    entry = c.cache[("chunks", 64)]
    got = PR.leftover_tensors([_rng(entry[0])], objects=[entry[0]])
    assert got[0].startswith("(32, 2) int32") and "tuple(len 3) in [_Cache.cache[('chunks', 64)]]" in got[0]

    # a local of a PARKED thread's frame (a service loop that keeps the last episode's block while it waits for the next job)
    ready, go, box = threading.Event(), threading.Event(), {}

    def service_loop():
        last_block = torch.zeros(256, dtype=torch.bool)
        box["rng"] = _rng(last_block)
        ready.set()
        go.wait(20)
        return last_block

    th = threading.Thread(target=service_loop, daemon=True)
    th.start()
    assert ready.wait(20)
    try:
        import gc

        objs = [o for o in gc.get_objects() if isinstance(o, torch.Tensor) and o.dtype == torch.bool and o.numel() == 256]
        got = PR.leftover_tensors([box["rng"]], objects=objs)
        assert len(got) == 1 and "frame test_formhp_pf2b_small_1122.py:service_loop:" in got[0]
    finally:
        go.set()
        th.join(20)

    # a frame that has FINISHED but is kept by a stored exception's traceback (the classic: ``self.last_error = exc``)
    def failing():
        kept_in_the_traceback = torch.zeros(7, dtype=torch.int16)
        box["rng2"] = _rng(kept_in_the_traceback)
        raise RuntimeError("stage failed")

    try:
        failing()
    except RuntimeError as exc:
        c.last_error = exc
    objs = [o for o in gc.get_objects() if isinstance(o, torch.Tensor) and o.dtype == torch.int16 and o.numel() == 7]
    got = PR.leftover_tensors([box["rng2"]], objects=objs)
    assert len(got) == 1 and "finished frame test_formhp_pf2b_small_1122.py:failing:" in got[0] and "kept by a traceback or a cycle" in got[0]
    c.last_error = None


def test_the_scan_leaves_no_frame_behind():
    """The frame index once kept its own frame in a local (the loop variable of sys._current_frames): a cycle that kept the scan's whole calling stack --
    and every tensor in its locals -- alive until the next gc, and the NEXT scan named those dead frames as holders."""
    import gc
    import types

    t = torch.zeros(300, dtype=torch.uint8)
    gc.collect()
    gc.disable()
    try:
        first = PR.leftover_tensors([_rng(t)], objects=[t])
        left = [f.f_code.co_name for f in gc.get_objects() if isinstance(f, types.FrameType)
                and f.f_code.co_name in ("leftover_tensors", "_holder", "_frame_locals_index", "refs", "owner_of")]
        assert left == []
        assert PR.leftover_tensors([_rng(t)], objects=[t]) == first and "frame" not in first[0]
    finally:
        gc.enable()


def test_the_allocation_stacks_are_switched_once_per_lend_and_obey_their_knob(monkeypatch):
    calls = []
    rec = lambda *a, **k: calls.append((a, k))                                           # noqa: E731
    monkeypatch.setitem(PR._ST, "alloc_stacks", False)
    monkeypatch.delenv("FLLIPER_FORMHP_PF2B_STAGE_ALLOC_STACKS", raising=False)
    PR._alloc_stacks(True, record=rec)
    PR._alloc_stacks(True, record=rec)                                                   # a second lend of the same episode: nothing new
    assert calls == [(("state",), {"context": "alloc", "stacks": "python"})]
    PR._alloc_stacks(False, record=rec)
    PR._alloc_stacks(False, record=rec)
    assert calls[1:] == [((None,), {})]
    monkeypatch.setenv("FLLIPER_FORMHP_PF2B_STAGE_ALLOC_STACKS", "0")
    PR._alloc_stacks(True, record=rec)
    assert len(calls) == 2 and PR._ST["alloc_stacks"] is False
    monkeypatch.delenv("FLLIPER_FORMHP_PF2B_STAGE_ALLOC_STACKS", raising=False)
    monkeypatch.setitem(PR._ST, "alloc_stacks_said", False)
    PR._alloc_stacks(True, record=lambda *a, **k: 1 / 0)                                 # torch refuses: an instrument, never an error
    assert PR._ST["alloc_stacks"] is False


class _PoolLib:
    """The allocator's figures as the RETURN path reads them."""

    def __init__(self, live, blocks):
        self.live, self.blocks = live, blocks

    def fhpr_live(self):
        return self.live

    def fhpr_blocks(self):
        return self.blocks


def test_the_cublas_workspaces_are_cleared_once_per_lend_when_the_figure_stands(monkeypatch, caplog):
    """(44) a stage thread's first cuBLAS call allocates the (handle, stream) workspace -- 8320 KiB, a 20-MiB segment -- in the stage pool; a C++ map holds
    it, no python object. When the pool's figure has stood for BLAS_CLEAR_NACKS refusals, torch's own clear is called once, the effect is said."""
    import logging

    lib = _PoolLib(20 * MIB, 1)
    for k, v in (("lends", 3), ("blas_state", None), ("lib", lib), ("tier", 1), ("blas_cleared", 0)):
        monkeypatch.setitem(PR._ST, k, v)
    monkeypatch.delenv("FLLIPER_FORMHP_PF2B_BLAS_CLEAR", raising=False)
    calls = []

    def clear():
        calls.append("clear")
        lib.live, lib.blocks = 0, 0                                         # the workspace was the block

    empty = lambda: calls.append("empty")                                   # noqa: E731
    with caplog.at_level(logging.INFO):
        assert PR._blas_clear(100 * MIB, clear, empty) is False             # the teardown still runs: the figure moves
        assert PR._blas_clear(20 * MIB, clear, empty) is False
        assert PR._blas_clear(20 * MIB, clear, empty) is False
        assert calls == []
        assert PR._blas_clear(20 * MIB, clear, empty) is True               # stood three refusals
        assert calls == ["clear", "empty"]
        for _ in range(50):
            assert PR._blas_clear(20 * MIB, clear, empty) is False          # once per lend
    line = [r.getMessage() for r in caplog.records if "CUBLAS-WORKSPACE cleared" in r.getMessage()]
    assert len(line) == 1 and "held 20.0 MiB in 1 block(s)" in line[0] and "0.0 MiB in 0 block(s)" in line[0] and "THAT was what the rows held" in line[0]

    # the next lend counts for itself; a clear that changes nothing says so; the knob switches it off
    caplog.clear()
    lib.live, lib.blocks = 20 * MIB, 1
    monkeypatch.setitem(PR._ST, "lends", 4)
    with caplog.at_level(logging.INFO):
        for _ in range(PR.BLAS_CLEAR_NACKS):
            PR._blas_clear(20 * MIB, lambda: None, empty)
    assert any("nothing changed: the holder is another one" in r.getMessage() for r in caplog.records)
    monkeypatch.setitem(PR._ST, "lends", 5)
    monkeypatch.setenv("FLLIPER_FORMHP_PF2B_BLAS_CLEAR", "0")
    n = len(calls)
    for _ in range(10):
        assert PR._blas_clear(20 * MIB, clear, empty) is False
    assert len(calls) == n
    monkeypatch.delenv("FLLIPER_FORMHP_PF2B_BLAS_CLEAR", raising=False)
    monkeypatch.setitem(PR._ST, "lends", 6)
    for _ in range(PR.BLAS_CLEAR_NACKS):
        PR._blas_clear(20 * MIB, lambda: 1 / 0, empty)                      # torch refuses: named, never an error

