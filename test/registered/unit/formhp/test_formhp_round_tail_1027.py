# SPDX-License-Identifier: Apache-2.0
"""formhp-pkgb-1027: the DFLASH decode round tail in C++/CUDA (formhp_csrc/formhp_round_tail.*), bit-identical to the chains.

CPU only: the CPU build runs the same per-entry bodies as the CUDA build (formhp_round_tail_common.h); the CUDA build is
compiled and its ABI checked here, its device self-test runs in the boot (``FORMHP-ROUNDTAIL SELFTEST``).

* translate: DraftKVSlotMapper.translate_write (sync-free) vs the one launch, every state tensor + the host bookkeeping, over
  rounds with the draft prep's block translate, the x_kv prefix-valid translate, first-time 2D allocations, frees, a pool
  pressed into the exact section and a hole-slot mark.
* tail: _commit_accept + new_seq_lens + the GDN commit's steps vs the worker's own functions, int32/int64 inputs.
* compact: DFlashWorkerV2._compute_compact_draft_seq_lens (+ suffix start, block end) vs the launch, page 1 and paged.
* the worker's integration: _update_target_mamba_state_after_verify hands the backend the same tensors with the switch on/off.
"""

from __future__ import annotations

import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest
import torch

from flliper.srt.layers.moe.formhp_csrc import formhp_round_tail as RT
from flliper.srt.speculative import dflash_solo_pool as sp
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="base-a-test-cpu")


@pytest.fixture(autouse=True)
def _on(monkeypatch, tmp_path_factory):
    monkeypatch.setenv("FLLIPER_FORMHP_ROUNDTAIL_CPP", "1")
    for p in RT.PARTS:
        monkeypatch.delenv(f"FLLIPER_FORMHP_ROUNDTAIL_{p.upper()}", raising=False)
    if "FLLIPER_FORMHP_GRAPH_LIB_DIR" not in os.environ:
        monkeypatch.setenv("FLLIPER_FORMHP_GRAPH_LIB_DIR", str(tmp_path_factory.getbasetemp() / "rtlib"))
    RT.reset_for_tests()
    yield


def _state(m):
    return [getattr(m, n).clone() for n, _ in RT._MAPPER_DTYPES] + [m._host_free_lb, m._alloc_ub_total, m._epoch]


def _assert_same(a, b):
    for x, y in zip(_state(a), _state(b)):
        if isinstance(x, torch.Tensor):
            assert torch.equal(x, y)
        else:
            assert x == y


def _pair(G=2048, S=200):
    a = sp.DraftKVSlotMapper(G, S, ctx_cap=S, device="cpu", sync_free=True)
    b = sp.DraftKVSlotMapper(G, S, ctx_cap=S, device="cpu", sync_free=True)
    return a, b


def _mask(g, cl):
    return torch.arange(g.shape[1]).unsqueeze(0) < cl.unsqueeze(1)


def test_cpu_selftest_passes():
    assert RT.run_selftest("cpu") == {"translate": True, "tail": True, "compact": True, "accept": True,
                                     "tailgather": True, "translate_grid": True}  # formhp-tailgather-1028: + tailgather


@pytest.mark.parametrize("slots", [200, 1500])
def test_translate_matches_mapper_over_rounds(slots):
    gen = torch.Generator().manual_seed(7)
    a, b = _pair(S=slots)
    taken = 0
    for rnd in range(40):
        a.begin_round()
        b.begin_round()
        rows, width = int(torch.randint(1, 7, (1,), generator=gen)), 8
        g = (torch.randperm(2048, generator=gen)[: rows * width] + 1).to(torch.int64).view(rows, width)
        cl = torch.randint(0, width + 1, (rows,), generator=gen, dtype=torch.int32)
        if rnd % 3 == 2:
            # x_kv writes globals the draft prep never translated: first-time allocation under the mask
            want = a.translate_write(g, valid=_mask(g, cl))
            got = RT.translate_write(b, g, cl)
        else:
            want = a.translate_write(g.reshape(-1))
            got = RT.translate_write(b, g.reshape(-1))
            assert got is not None
            assert torch.equal(want, got)
            _assert_same(a, b)
            want = a.translate_write(g, valid=_mask(g, cl.to(torch.int64)))
            got = RT.translate_write(b, g, cl.to(torch.int64))
        assert got is not None and got.shape == want.shape
        assert torch.equal(want, got), rnd
        _assert_same(a, b)
        taken += 1
        if rnd % 4 == 3:
            fr = (torch.randperm(2048, generator=gen)[:30] + 1).to(torch.int64)
            a.on_global_free(fr)
            b.on_global_free(fr)
    # 200 slots: the pool runs into its bound -> the exact section (legacy body + reclaim) runs through the same path for
    # most calls; 1500 slots: every call is the launch
    assert taken == 40 and RT.stats["translate"] >= (15 if slots == 200 else 67)


def test_translate_hole_slot_and_global_zero():
    a, b = _pair()
    a.begin_round()
    b.begin_round()
    a._slot_tail[0] = True  # a stray mark on the hole slot: the chain's index_fill_ clears it whenever an entry does not need
    b._slot_tail[0] = True
    g = torch.tensor([[0, 5, 6, 7]], dtype=torch.int64)  # global 0 = the padded dummy (maps to the hole)
    cl = torch.tensor([3], dtype=torch.int32)
    want = a.translate_write(g, valid=_mask(g, cl))
    got = RT.translate_write(b, g, cl)
    assert torch.equal(want, got) and want.tolist() == [[0, int(want[0, 1]), int(want[0, 2]), 0]]
    _assert_same(a, b)
    assert not bool(b._slot_tail[0])


def test_translate_all_need_keeps_hole_consts_untouched():
    a, b = _pair()
    b.map[0] = 0
    g = torch.arange(10, 18, dtype=torch.int64)
    want = a.translate_write(g)
    got = RT.translate_write(b, g)
    assert torch.equal(want, got)
    _assert_same(a, b)


def test_translate_not_taken_without_side_effects(monkeypatch):
    a, b = _pair()
    # legacy mapper (no sync-free state): never taken
    m = sp.DraftKVSlotMapper(64, 16, ctx_cap=16, device="cpu", sync_free=False)
    assert RT.translate_write(m, torch.arange(1, 5, dtype=torch.int64)) is None
    # int32 globals: named fallback, nothing touched
    before = _state(b)
    assert RT.translate_write(b, torch.arange(1, 5, dtype=torch.int32)) is None
    for x, y in zip(before, _state(b)):
        assert (torch.equal(x, y) if isinstance(x, torch.Tensor) else x == y)
    # too many entries for the grid path's int32 ranks (formhp-pkgh-1028: > TR_MAX_N is the grid path, taken)
    monkeypatch.setattr(RT, "TR_GRID_MAX_N", 8)
    before = _state(b)
    assert RT.translate_write(b, torch.arange(1, 10, dtype=torch.int64)) is None
    for x, y in zip(before, _state(b)):
        assert (torch.equal(x, y) if isinstance(x, torch.Tensor) else x == y)
    monkeypatch.setattr(RT, "TR_GRID_MAX_N", 1 << 30)
    monkeypatch.setenv("FLLIPER_FORMHP_ROUNDTAIL_TRANSLATE", "0")
    assert RT.translate_write(b, torch.arange(1, 5, dtype=torch.int64)) is None
    monkeypatch.setenv("FLLIPER_FORMHP_ROUNDTAIL_TRANSLATE", "1")
    monkeypatch.setenv("FLLIPER_FORMHP_ROUNDTAIL_CPP", "0")
    assert RT.translate_write(b, torch.arange(1, 5, dtype=torch.int64)) is None


def test_translate_pop_order_is_the_stack_tail_in_entry_order():
    """The comparison has teeth: the j-th needing entry takes _free[count - n + j] (not any other permutation)."""
    _, b = _pair()
    count = int(b._counters[0])
    stack = b._free[count - 6:count].to(torch.int64).clone()
    g = torch.tensor([[11, 12, 13, 14], [15, 16, 17, 18]], dtype=torch.int64)
    got = RT.translate_write(b, g, torch.tensor([4, 2], dtype=torch.int32))
    assert got[0].tolist() == stack[:4].tolist() and got[1].tolist() == stack[4:].tolist() + [0, 0]
    assert int(b._counters[0]) == count - 6


# --- formhp-pkgh-1028: the grid path (> TR_MAX_N entries) ----------------------------------------------------------------
@pytest.mark.parametrize("shape", [(74, 128), (4097,), (8193,), (33, 300)])
def test_translate_grid_matches_mapper(shape):
    """The live x_kv shape (74 x 128 = 9472, the boot's eager fallback), the edges around one/two blocks, and a second
    call of the same globals in the round (mostly mapped already) -- bit-identical to the chain, every call the grid path."""
    gen = torch.Generator().manual_seed(1028)
    G, S = 131072, 65536
    a, b = _pair(G=G, S=S)
    n = 1
    for x in shape:
        n *= x
    for rnd in range(3):
        a.begin_round()
        b.begin_round()
        g = (torch.randperm(G - 1, generator=gen)[:n] + 1).to(torch.int64)
        g[n // 5] = 0  # the padded dummy (hole) inside the batch
        g = g.view(shape)
        calls = [(g.reshape(-1), None)]
        if len(shape) == 2:
            calls.append((g, torch.randint(0, shape[1] + 1, (shape[0],), generator=gen, dtype=torch.int32)))
        else:
            calls.append((g.reshape(-1), None))  # the same globals again: mapped, no pop
        for gl, cl in calls:
            before = RT.stats["translate_grid"]
            want = a.translate_write(gl) if cl is None else a.translate_write(gl, valid=_mask(gl, cl))
            got = RT.translate_write(b, gl, cl)
            assert got is not None and RT.stats["translate_grid"] == before + 1
            assert torch.equal(want, got), rnd
            _assert_same(a, b)
        fr = g.reshape(-1)[: n // 2]
        fr = fr[fr > 0]
        a.on_global_free(fr)
        b.on_global_free(fr)


def test_translate_grid_pop_order_is_the_stack_tail_in_entry_order():
    """The grid path pops _free[count - n + j] for the j-th needing entry in ENTRY order across the whole batch (the scan
    is global, not per block): with every other entry masked out, the needing entries read the stack tail in order."""
    _, b = _pair(G=65536, S=20000)
    rows, width = 40, 256  # 10240 entries
    count = int(b._counters[0])
    g = (torch.arange(rows * width, dtype=torch.int64) + 1).view(rows, width)
    cl = torch.tensor([(r * 37) % (width + 1) for r in range(rows)], dtype=torch.int32)
    n_need = int(cl.sum())
    stack = b._free[count - n_need:count].to(torch.int64).clone()
    got = RT.translate_write(b, g, cl)
    assert got is not None and RT.stats["translate_grid"] == 1
    flat = [int(got[r, c]) for r in range(rows) for c in range(int(cl[r]))]
    assert flat == stack.tolist()
    for r in range(rows):
        assert got[r, int(cl[r]):].eq(0).all()
    assert int(b._counters[0]) == count - n_need


def test_translate_grid_hole_consts():
    """All entries need: the hole consts stay untouched (a stray tail mark on the hole survives, as in the chain); one entry
    that does not need: the hole consts are written (the mark is cleared) -- the grid's one-thread write in Phase D."""
    for all_need in (True, False):
        a, b = _pair(G=65536, S=20000)
        a._slot_tail[0] = True
        b._slot_tail[0] = True
        g = torch.arange(1, RT.TR_MAX_N + 101, dtype=torch.int64)
        if not all_need:
            g[17] = 0
        want = a.translate_write(g)
        got = RT.translate_write(b, g)
        assert got is not None and RT.stats["translate_grid"] >= 1
        assert torch.equal(want, got)
        _assert_same(a, b)
        assert bool(b._slot_tail[0]) is all_need
        RT.reset_for_tests()


# --- formhp-rtpartial-1028: a grid-path failure after Phase C is loud, never the eager chain on top ------------------------
def _cpu_lib():
    if RT.lib("cpu") is None:
        RT._load("cpu")
    L = RT.lib("cpu")
    assert L is not None, RT._FAILED.get("cpu")
    return L


def test_return_codes_match_the_contract():
    import re

    with open(os.path.join(RT.CSRC_DIR, "formhp_round_tail_common.h")) as f:
        h = f.read()
    for name in ("RT_OK", "RT_E_ARGS", "RT_E_TOO_MANY", "RT_E_LAUNCH", "RT_E_PARTIAL"):
        assert int(re.search(rf"#define {name} (-?\d+)", h).group(1)) == getattr(RT, name), name
    assert int(re.search(r"#define FORMHP_RT_ABI (\d+)", h).group(1)) == RT.ABI_VERSION


def test_translate_grid_partial_write_raises_no_fallback(monkeypatch):
    """The grid path fails after Phase C (sim hook = the CUDA build's failed Phase D launch): free stack popped and map
    written, counters[0] not decremented. The eager fallback would pop the same slots again -> it must NOT run; a named
    RoundTailPartialWrite is raised instead."""
    L = _cpu_lib()
    _, b = _pair(G=65536, S=20000)
    b.begin_round()
    count = int(b._counters[0])
    n = RT.TR_MAX_N + 101
    g = torch.arange(1, n + 1, dtype=torch.int64)
    stack_tail = b._free[count - n:count].to(torch.int64).clone()
    called = []
    monkeypatch.setattr(b, "_translate_write_sync_free", lambda *a, **k: called.append(1))
    monkeypatch.setattr(b, "_translate_write_legacy", lambda *a, **k: called.append(2))
    L.formhp_rt_sim_grid_fault(2)
    try:
        with pytest.raises(RT.RoundTailPartialWrite, match="PARTIAL WRITE"):
            RT.translate_write(b, g)
    finally:
        L.formhp_rt_sim_grid_fault(0)
    assert called == []
    assert RT.stats["translate"] == 0 and RT.stats["translate_grid"] == 0
    # the hazard the raise guards: the slots ARE popped (map written) while the free count still offers them again
    assert int(b._counters[0]) == count
    assert sorted(b.map[g].to(torch.int64).tolist()) == sorted(stack_tail.tolist())


def test_translate_grid_fault_before_phase_c_falls_back(monkeypatch):
    """A grid-path failure BEFORE Phase C (RT_E_LAUNCH: nothing written) keeps the named eager fallback -- bit-identical
    to the mapper's own call."""
    L = _cpu_lib()
    a, b = _pair(G=65536, S=20000)
    a.begin_round()
    b.begin_round()
    g = torch.arange(1, RT.TR_MAX_N + 102, dtype=torch.int64)
    g[33] = 0
    fb = RT.stats["fallbacks"]
    L.formhp_rt_sim_grid_fault(1)
    try:
        got = RT.translate_write(b, g)
    finally:
        L.formhp_rt_sim_grid_fault(0)
    want = a.translate_write(g)
    assert got is not None and torch.equal(want, got)
    _assert_same(a, b)
    assert RT.stats["fallbacks"] == fb + 1 and RT.stats["translate_grid"] == 0
    # the hook is one-shot: the next call is the grid launch again
    a.begin_round()
    b.begin_round()
    g2 = torch.arange(n0 := RT.TR_MAX_N + 200, 2 * n0, dtype=torch.int64)
    assert torch.equal(a.translate_write(g2), RT.translate_write(b, g2)) and RT.stats["translate_grid"] == 1
    _assert_same(a, b)


def test_translate_partial_code_from_the_launcher_raises(monkeypatch):
    """The Python side keys on the return code alone: RT_E_PARTIAL from the launcher (patched) raises, any other error code
    keeps the fallback."""
    L = _cpu_lib()
    for rc, raises in ((RT.RT_E_PARTIAL, True), (RT.RT_E_LAUNCH, False), (RT.RT_E_ARGS, False)):
        a, b = _pair()
        a.begin_round()
        b.begin_round()
        g = torch.arange(1, 65, dtype=torch.int64)
        fake = types.SimpleNamespace(formhp_rt_translate=lambda *_a, _rc=rc: _rc,
                                     formhp_rt_translate_scratch=L.formhp_rt_translate_scratch)
        monkeypatch.setattr(RT, "_ready", lambda part, t, _f=fake: _f)
        if raises:
            with pytest.raises(RT.RoundTailPartialWrite):
                RT.translate_write(b, g)
        else:
            assert torch.equal(RT.translate_write(b, g), a.translate_write(g))
            _assert_same(a, b)


# --- tail -----------------------------------------------------------------------------------------------------------------
def _worker_mod():
    return pytest.importorskip("flliper.srt.speculative.dflash_worker_v2")


@pytest.mark.parametrize("acc_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("pre_dtype", [torch.int32, torch.int64])
def test_commit_tail_matches_commit_accept(acc_dtype, pre_dtype):
    W = _worker_mod()
    gen = torch.Generator().manual_seed(11)
    for rnd in range(40):
        bs, block = int(torch.randint(1, 9, (1,), generator=gen)), 8
        cand = torch.randint(0, 150000, (bs, block), generator=gen, dtype=torch.int64)
        acc = torch.randint(0, block, (bs,), generator=gen).to(acc_dtype)
        bonus = torch.randint(0, 150000, (bs,), generator=gen, dtype=torch.int64)
        pre = torch.randint(0, 300000, (bs,), generator=gen).to(pre_dtype)
        interval = [0, 1, 7, 64, 256][rnd % 5]
        got = RT.commit_tail(cand, acc, bonus, pre, mamba=True, seq_pre=pre.clone() if interval else None,
                             interval=interval)
        out, com = W._commit_accept(cand, acc, bonus)
        nsl = pre + com.to(pre.dtype)
        assert torch.equal(got[0], out) and torch.equal(got[1], com) and got[1].dtype == com.dtype
        assert torch.equal(got[2], nsl) and got[2].dtype == nsl.dtype
        last, steps = RT.ref_mamba_steps(pre if interval else None, nsl, com, interval)
        assert torch.equal(got[3], last)
        assert (got[4] is None) == (steps is None)
        if steps is not None:
            assert torch.equal(got[4], steps)
        ms = RT.mamba_steps(com, nsl, seq_pre=pre if interval else None, interval=interval)
        assert torch.equal(ms[0], last)
        if steps is not None:
            assert torch.equal(ms[1], steps)


def test_worker_mamba_commit_same_backend_args_on_and_off(monkeypatch):
    """_update_target_mamba_state_after_verify: the backend receives the same tensors with the switch on and off (eager
    track chain of the worker vs the launch, Triton-path inputs and fused-tail precomputed inputs)."""
    W = _worker_mod()
    monkeypatch.setattr(W, "mamba_track_grid", lambda page: 64)
    seen = []

    class _BE:
        def update_mamba_state_after_mtp_verify(self, **kw):
            seen.append(kw)

    stub = types.SimpleNamespace(
        _need_mamba_verify_commit=True,
        target_worker=types.SimpleNamespace(model_runner=types.SimpleNamespace(attn_backend=_BE(), model=None)),
    )
    stub._rt_commit_accept = types.MethodType(W.DFlashWorkerV2._rt_commit_accept, stub)
    fn = types.MethodType(W.DFlashWorkerV2._update_target_mamba_state_after_verify, stub)
    gen = torch.Generator().manual_seed(3)
    for track in (False, True):
        batch = types.SimpleNamespace(mamba_track_indices=torch.arange(4) if track else None,
                                      tree_cache=types.SimpleNamespace(page_size=1))
        pre = torch.randint(0, 5000, (4,), generator=gen, dtype=torch.int64)
        cand = torch.randint(0, 1000, (4, 8), generator=gen, dtype=torch.int64)
        acc = torch.randint(0, 8, (4,), generator=gen, dtype=torch.int32)
        bonus = torch.randint(0, 1000, (4,), generator=gen, dtype=torch.int64)
        res = {}
        for on in ("0", "1"):
            monkeypatch.setenv("FLLIPER_FORMHP_ROUNDTAIL_CPP", on)
            seen.clear()
            out, com, nsl, pre_m = stub._rt_commit_accept(cand, acc, bonus, pre, batch, pre.clone())
            if nsl is None:
                nsl = pre + com.to(pre.dtype)
            fn(batch=batch, seq_lens_pre_verify=pre.clone(), seq_lens_post_verify=nsl, commit_lens=com,
               precomputed=pre_m)
            fn(batch=batch, seq_lens_pre_verify=pre.clone(), seq_lens_post_verify=nsl, commit_lens=com)  # Triton path
            res[on] = (out, com, nsl, list(seen))
            assert (pre_m is None) == (on == "0")
        o0, o1 = res["0"], res["1"]
        assert torch.equal(o0[0], o1[0]) and torch.equal(o0[1], o1[1]) and torch.equal(o0[2], o1[2])
        assert len(o0[3]) == len(o1[3]) == 2
        for k0, k1 in zip(o0[3], o1[3]):
            assert torch.equal(k0["last_correct_step_indices"], k1["last_correct_step_indices"])
            assert (k0["mamba_steps_to_track"] is None) == (k1["mamba_steps_to_track"] is None) == (not track)
            if track:
                assert torch.equal(k0["mamba_steps_to_track"], k1["mamba_steps_to_track"])


# --- compact --------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("page", [1, 16, 64])
@pytest.mark.parametrize("sl_dtype", [torch.int32, torch.int64])
def test_compact_matches_worker(page, sl_dtype):
    W = _worker_mod()
    stub = types.SimpleNamespace(draft_window_size=2048, device="cpu", page_size=page)
    gen = torch.Generator().manual_seed(5)
    for _ in range(20):
        bs = int(torch.randint(1, 9, (1,), generator=gen))
        sl = torch.randint(0, 300000, (bs,), generator=gen).to(sl_dtype)
        sl[0] = 3  # shorter than the window
        want = W.DFlashWorkerV2._compute_compact_draft_seq_lens(stub, sl)
        be = torch.empty(bs, dtype=torch.int32)
        got = RT.compact_lens(sl, window=2048, page=page, block=8, block_end_out=be)
        assert torch.equal(got[0], want) and got[0].dtype == want.dtype
        assert torch.equal(got[1], sl.to(torch.int64) - want.to(torch.int64))
        want_be = torch.empty(bs, dtype=torch.int32)
        torch.add(want, 8, out=want_be)
        assert torch.equal(be, want_be)


# --- the CUDA build compiles and its ABI matches -------------------------------------------------------------------------
def test_cuda_build_compiles_and_abi():
    if not (os.path.exists("/usr/local/cuda/bin/nvcc") or os.environ.get("NVCC")):
        pytest.skip("no nvcc")
    path = RT.build_library("cuda")
    RT._load("cuda")
    assert RT.lib("cuda") is not None, RT._FAILED.get("cuda")
    assert os.path.exists(path)
    # formhp-pkgh-1028: the grid path's scratch query is exported (its CUB size query needs a device: the boot's self-test)
    assert RT.lib("cuda").formhp_rt_translate_scratch(RT.TR_MAX_N) == 0
