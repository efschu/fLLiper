# SPDX-License-Identifier: Apache-2.0
"""formhp-tailgather-1028: the window pool's per-round draft prep (DraftKVSlotMapper.clear_window_tail_for_rows +
rebuild_window_rows_sync_free) as ONE native formhp_round_tail launch (``tail_gather``).

CPU only (the CPU sim runs the same entry bodies as the CUDA build; the on-device self-test runs at the next boot). Checks:
bit-identity against the two eager calls (draft table, hole block, every mapper buffer, host bookkeeping) over random
rounds; "not taken" leaves everything untouched; the launch count (42 eager ops -> 0 dispatched ops); the switch; the worker
wiring; the CUDA build compiles for sm86 + sm120 with the ABI; and one mutant per named danger direction ("wrong row
cleared", "gather reads a stale slot") is caught.
"""

from __future__ import annotations

import collections
import inspect
import os
import subprocess

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from flliper.srt.layers.moe.formhp_csrc import formhp_round_tail as RT
from flliper.srt.speculative import dflash_solo_pool as P
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

_BUFS = ("map", "_slot_global", "_slot_epoch", "_slot_tail", "_free", "_counters")


@pytest.fixture(autouse=True)
def _on(monkeypatch, tmp_path_factory):
    monkeypatch.setenv("FLLIPER_FORMHP_ROUNDTAIL_CPP", "1")
    for p in RT.PARTS:
        monkeypatch.delenv(f"FLLIPER_FORMHP_ROUNDTAIL_{p.upper()}", raising=False)
    if "FLLIPER_FORMHP_GRAPH_LIB_DIR" not in os.environ:
        monkeypatch.setenv("FLLIPER_FORMHP_GRAPH_LIB_DIR", str(tmp_path_factory.getbasetemp() / "rtlib"))
    RT.reset_for_tests()
    yield
    RT.reset_for_tests()


def _state(m):
    st = {k: getattr(m, k).clone() for k in _BUFS if isinstance(getattr(m, k, None), torch.Tensor)}
    st.update(lb=getattr(m, "_host_free_lb", None), ub=getattr(m, "_alloc_ub_total", None), holes=m.holes_read_total,
              epoch=m._epoch)
    return st


def _assert_same_state(a, b):
    sa, sb = _state(a), _state(b)
    for k in sa:
        if isinstance(sa[k], torch.Tensor):
            assert torch.equal(sa[k], sb[k]), k
        else:
            assert sa[k] == sb[k], k


def _pair(monkeypatch, lean=True, G=4000, S=900):
    monkeypatch.setenv("FLLIPER_FORMHP_DBUILD_LEAN", "1" if lean else "0")
    ms = [P.DraftKVSlotMapper(G, S, 64, device="cpu", sync_free=True) for _ in range(2)]
    gen = torch.Generator().manual_seed(7)
    mapped = torch.randperm(G, generator=gen)[:600] + 1
    for m in ms:
        m.translate_write(mapped.clone())
        m.mark_window_tail(mapped[:350].clone())
    return ms, mapped


def _eager(m, tgt, tab, rpi, start, lengths, max_len, lookback, holes):
    m.clear_window_tail_for_rows(tgt, rpi, start, lengths, max_len, lookback=lookback)
    return P.rebuild_window_rows_sync_free(mapper=m, target_req_to_token=tgt, draft_req_to_token=tab, req_pool_indices=rpi,
                                           start=start, lengths=lengths, max_len=max_len, return_holes=holes)


def test_cpu_selftest_includes_tailgather():
    res = RT.run_selftest("cpu")
    assert res["tailgather"] is True
    assert all(res.values()), res


@pytest.mark.parametrize("lean", [True, False])
@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("tgt_dtype", [torch.int32, torch.int64])
def test_tail_gather_bit_identical_to_eager(lean, seed, tgt_dtype, monkeypatch):
    (a, b), mapped = _pair(monkeypatch, lean=lean)
    G, rows, width, dwidth = 4000, 14, 700, 420
    gen = torch.Generator().manual_seed(100 + seed)
    ta = torch.full((rows, dwidth), -3, dtype=torch.int32)
    tb = ta.clone()
    for rnd in range(6):
        tgt = torch.randint(0, G + 1, (rows, width), generator=gen).to(tgt_dtype)  # mapped, unmapped, global 0
        bs = int(torch.randint(1, 8, (1,), generator=gen))
        rpi = torch.randperm(rows, generator=gen)[:bs].to(torch.int64 if rnd % 2 else torch.int32)
        lengths = torch.randint(0, 330, (bs,), generator=gen).to(torch.int32 if rnd % 3 else torch.int64)
        if rnd == 4:
            lengths[0] = 0
        start = torch.randint(0, 300, (bs,), generator=gen).to(torch.int64 if rnd % 2 == 0 else torch.int32)
        max_len = int(lengths.max()) + int(torch.randint(0, 11, (1,), generator=gen))
        lookback = [0, 64, 2048][rnd % 3]
        holes = rnd % 2 == 1
        for m in (a, b):
            m.begin_round()
        want = _eager(a, tgt, ta, rpi, start, lengths, max_len, lookback, holes)
        got = RT.tail_gather(b, tgt, tb, rpi, start, lengths, max_len, lookback=lookback, return_holes=holes)
        assert got is not None
        assert (want is None) == (got[0] is None)
        if want is not None:
            assert want.dtype == got[0].dtype and torch.equal(want, got[0])
        assert torch.equal(ta, tb)
        _assert_same_state(a, b)
        fr = mapped[torch.randperm(600, generator=gen)[:40]]
        for m in (a, b):
            m.on_global_free(fr)
    assert RT.stats["tailgather"] == 6


def test_tail_gather_empty_batch_and_zero_width_match_eager(monkeypatch):
    (a, b), _ = _pair(monkeypatch)
    tgt = torch.randint(0, 4001, (6, 300), dtype=torch.int32)
    ta = torch.full((6, 200), -1, dtype=torch.int32)
    tb = ta.clone()
    for bs, max_len in ((0, 10), (3, 0)):
        rpi = torch.arange(bs, dtype=torch.int64)
        z = torch.zeros(bs, dtype=torch.int64)
        want = _eager(a, tgt, ta, rpi, z, z.to(torch.int32), max_len, 64, True)
        got = RT.tail_gather(b, tgt, tb, rpi, z, z.to(torch.int32), max_len, lookback=64, return_holes=True)
        assert want is None and got == (None,)
        assert torch.equal(ta, tb)
        _assert_same_state(a, b)
    assert RT.stats["tailgather"] == 0  # nothing launched


def test_tail_gather_drains_pending_frees_like_eager(monkeypatch):
    (a, b), mapped = _pair(monkeypatch)
    tgt = mapped[:400].view(4, 100).to(torch.int32)
    ta = torch.zeros(4, 160, dtype=torch.int32)
    tb = ta.clone()
    for m in (a, b):
        m.on_global_free(mapped[:50].clone())  # queued, applied by the first drain
        m.begin_round()
    rpi = torch.tensor([2, 0], dtype=torch.int64)
    start = torch.tensor([0, 10], dtype=torch.int64)
    lengths = torch.tensor([100, 80], dtype=torch.int32)
    want = _eager(a, tgt, ta, rpi, start, lengths, 100, 64, True)
    got = RT.tail_gather(b, tgt, tb, rpi, start, lengths, 100, lookback=64, return_holes=True)
    assert torch.equal(want, got[0]) and bool(got[0].any())  # the freed globals read the hole
    assert torch.equal(ta, tb)
    _assert_same_state(a, b)


def test_out_of_range_entries_read_the_hole_never_stray(monkeypatch):
    """A column beyond the target table (the eager gather would device-assert) reads as a counted hole; nothing else moves."""
    (_, b), _ = _pair(monkeypatch)
    tgt = torch.randint(1, 4001, (3, 50), dtype=torch.int32)
    tab = torch.full((3, 80), -1, dtype=torch.int32)
    before = b._counters[1].item()
    b.begin_round()
    got = RT.tail_gather(b, tgt, tab, torch.tensor([1]), torch.tensor([40]), torch.tensor([20], dtype=torch.int32), 20,
                         lookback=0, return_holes=True)
    assert got is not None
    assert bool(got[0][0, 10:].all())  # columns 50.. of the target table do not exist
    assert torch.equal(tab[1, 10:20], torch.zeros(10, dtype=torch.int32))
    assert int(b._counters[1].item()) - before >= 10
    assert torch.equal(tab[0], torch.full((80,), -1, dtype=torch.int32)) and torch.equal(tab[2], tab[0])


def _not_taken(monkeypatch, b, tgt, tab, **kw):
    snap = _state(b)
    tab0 = tab.clone()
    rpi = kw.pop("rpi", torch.tensor([0, 1]))
    got = RT.tail_gather(b, tgt, tab, rpi, torch.tensor([0, 5]), torch.tensor([20, 30], dtype=torch.int32),
                         kw.pop("max_len", 30), lookback=64, return_holes=True)
    assert got is None
    assert torch.equal(tab, tab0)
    for k, v in snap.items():
        assert (torch.equal(v, getattr(b, k)) if isinstance(v, torch.Tensor) else v == _state(b)[k]), k


def test_not_taken_leaves_everything_untouched(monkeypatch):
    (_, b), _ = _pair(monkeypatch)
    tgt = torch.randint(0, 4001, (4, 100), dtype=torch.int32)
    tab = torch.full((4, 64), -1, dtype=torch.int32)
    monkeypatch.setenv("FLLIPER_FORMHP_ROUNDTAIL_TAILGATHER", "0")
    _not_taken(monkeypatch, b, tgt, tab)  # switched off
    monkeypatch.delenv("FLLIPER_FORMHP_ROUNDTAIL_TAILGATHER")
    _not_taken(monkeypatch, b, tgt, tab, max_len=65)  # host bound > draft width: the eager rebuild raises after its clear
    _not_taken(monkeypatch, b, tgt, tgt[:, :64])  # draft table aliases the target table
    _not_taken(monkeypatch, b, tgt, tab.to(torch.int16))  # a dtype this build does not take
    _not_taken(monkeypatch, b, tgt[:, ::2], tab)  # inner stride != 1
    _not_taken(monkeypatch, b, tgt, tab, rpi=torch.tensor([0.0, 1.0]))  # float rows
    legacy = P.DraftKVSlotMapper(4000, 900, 64, device="cpu", sync_free=False)
    _not_taken(monkeypatch, legacy, tgt, tab)  # not the sync-free mapper


def test_switch_default_on_in_registry():
    from flliper.srt.environ import envs

    assert envs.FLLIPER_FORMHP_ROUNDTAIL_TAILGATHER.get() is True
    assert RT.enabled("tailgather")


# --- the launch count: what the round dispatches before and after ---------------------------------------------------------
_VIEWS = {"view", "unsqueeze", "slice", "expand", "_unsafe_view", "alias", "select", "reshape", "squeeze", "detach",
          "lift_fresh", "t", "as_strided", "empty"}


class _Count(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.ops = collections.Counter()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func.overloadpacket.__name__ not in _VIEWS:
            self.ops[str(func)] += 1
        return func(*args, **(kwargs or {}))


@pytest.mark.parametrize("holes", [False, True])
def test_launch_count_eager_vs_native(holes, monkeypatch):
    """bs6, window 2048: the eager lean prep dispatches 42 kernels (44 with the hole block); the native path none -- its one
    launch is a ctypes call (the hole block's torch.empty is an allocation, not a kernel)."""
    (a, b), _ = _pair(monkeypatch, G=20000, S=13000)
    tgt = torch.randint(1, 20001, (16, 4300), dtype=torch.int32)
    rpi, start = torch.arange(6, dtype=torch.int64), torch.full((6,), 100, dtype=torch.int64)
    lengths = torch.full((6,), 2048, dtype=torch.int32)
    for m in (a, b):
        m._ramp_view(4096, "cpu")
        m.begin_round()
    RT.tail_gather(b, tgt, torch.zeros(16, 2100, dtype=torch.int32), rpi, start, lengths, 2048, lookback=2048)  # load lib
    ta, tb = torch.zeros(16, 2100, dtype=torch.int32), torch.zeros(16, 2100, dtype=torch.int32)
    with _Count() as ce:
        _eager(a, tgt, ta, rpi, start, lengths, 2048, 2048, holes)
    with _Count() as cn:
        got = RT.tail_gather(b, tgt, tb, rpi, start, lengths, 2048, lookback=2048, return_holes=holes)
    assert got is not None
    assert sum(ce.ops.values()) == (44 if holes else 42), dict(ce.ops)
    assert sum(cn.ops.values()) == 0, dict(cn.ops)


def test_worker_takes_tail_gather_with_eager_fallback():
    W = pytest.importorskip("flliper.srt.speculative.dflash_worker_v2")
    src = inspect.getsource(W)
    i = src.index("_rt.tail_gather(")
    seg = src[i:i + 3000]
    assert "lookback=int(self.draft_window_size)" in seg and "return_holes=self._window_hole_mask" in seg
    assert "mapper.clear_window_tail_for_rows(" in seg and "rebuild_window_rows_sync_free(" in seg  # the eager fallback
    # begin_round before, in the sync-free branch (formhp-drafter-1029: as the decode-round form, begin_decode_round)
    assert src[:i].rfind('getattr(mapper, "begin_decode_round", mapper.begin_round)()') > src[:i].rfind("sync_free")


# --- the CUDA build (compile only, no GPU) ---------------------------------------------------------------------------------
def test_cuda_build_compiles_sm86_sm120_and_abi():
    if not (os.path.exists("/usr/local/cuda/bin/nvcc") or os.environ.get("NVCC")):
        pytest.skip("no nvcc")
    mk = open(os.path.join(RT.CSRC_DIR, RT.MAKEFILE)).read()
    assert "sm_86" in mk and "sm_120" in mk
    RT._load("cuda")
    assert RT.lib("cuda") is not None, RT._FAILED.get("cuda")
    assert RT.lib("cuda").formhp_rt_abi() == RT.ABI_VERSION == 6  # formhp-cxxloop-1029: + epoch_dev


# --- mutants: one per named danger direction ---------------------------------------------------------------------------------
def _mutant_lib(tmp_path, define):
    so = str(tmp_path / f"sim_{define}.so")
    r = subprocess.run(["make", "-C", RT.CSRC_DIR, "-f", RT.MAKEFILE, f"RT_EXTRA=-D{define}", f"RT_SIM_SO={so}", so],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    return so


@pytest.mark.parametrize("define,needle", [
    ("RT_TG_MUTANT_WRONG_ROW", "mapper._slot_tail differs"),  # wrong row cleared: the tail marks of another request drop
    ("RT_TG_MUTANT_STALE_SLOT", "draft req_to_token differs"),  # gather keeps a stale slot in the draft row
])
def test_mutant_is_caught(define, needle, tmp_path, monkeypatch):
    so = _mutant_lib(tmp_path, define)
    monkeypatch.setattr(RT, "build_library", lambda kind, force=False: so)
    RT._LIBS.pop("cpu", None)
    RT._FAILED.pop("cpu", None)
    try:
        RT._load("cpu")
        assert RT.lib("cpu") is not None, RT._FAILED.get("cpu")
        why = RT._selftest_tailgather(torch.device("cpu"), torch.Generator().manual_seed(1027))
        assert needle in why, why
    finally:
        RT._LIBS.pop("cpu", None)
        RT._FAILED.pop("cpu", None)
