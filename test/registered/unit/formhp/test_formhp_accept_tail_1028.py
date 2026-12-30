# SPDX-License-Identifier: Apache-2.0
"""formhp-accepttail-1028: the greedy accept of the DFLASH round as ONE native call (formhp_round_tail ``accept``).

CPU only: the CPU build runs the same per-row bodies as the CUDA build (formhp_round_tail_common.h); the CUDA build is
compiled with -Werror in test_formhp_round_tail_1027.py and its device self-test (against the Triton accept AND the eager
chain) runs in the boot (``FORMHP-ROUNDTAIL SELFTEST ok accept``).

* the call vs the eager chain (torch.argmax + compute_dflash_correct_drafts_and_bonus + _commit_accept + new_seq_lens in the
  Triton buffers' dtypes + the GDN commit's step chain): bs 1/6/16, block 2/4/16, fp32/bf16 logits, padded rows, ties, NaN,
  int32/int64 candidates and prefix lens, mamba with/without track interval;
* the vocab-parallel shard variants: the ids of vocab_parallel_argmax over 1/2/3 simulated ranks (uneven shards) as input;
* not taken = nothing written (unsupported logits dtype, switch off);
* the worker: _accept_tail_round fills the fused slot and broadcasts it exactly ONCE on the native path, the Triton
  fallback and the eager fallback alike (rank unity of the collective sequence), bit-identical outputs and GDN steps.
"""

from __future__ import annotations

import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest
import torch

from flliper.srt.layers.moe.formhp_csrc import formhp_round_tail as RT
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=30, suite="base-a-test-cpu")


@pytest.fixture(autouse=True)
def _on(monkeypatch, tmp_path_factory):
    monkeypatch.setenv("FLLIPER_FORMHP_ROUNDTAIL_CPP", "1")
    for p in RT.PARTS:
        monkeypatch.delenv(f"FLLIPER_FORMHP_ROUNDTAIL_{p.upper()}", raising=False)
    if "FLLIPER_FORMHP_GRAPH_LIB_DIR" not in os.environ:
        monkeypatch.setenv("FLLIPER_FORMHP_GRAPH_LIB_DIR", str(tmp_path_factory.getbasetemp() / "rtlib"))
    RT.reset_for_tests()
    yield


def _W():
    return pytest.importorskip("flliper.srt.speculative.dflash_worker_v2")


def _eager(cand, tgt, pre, seq_pre, interval):
    """The old round's chain, in the Triton buffers' dtypes (bonus int32, new_seq_lens int64)."""
    W = _W()
    from flliper.srt.speculative.dflash_utils import compute_dflash_correct_drafts_and_bonus

    acc, bon = compute_dflash_correct_drafts_and_bonus(candidates=cand, target_predict=tgt)
    out, com = W._commit_accept(cand, acc, bon)
    nsl = (pre + com.to(pre.dtype)).to(torch.int64)
    last, steps = RT.ref_mamba_steps(seq_pre if interval else None, nsl, com, interval)
    return acc.to(torch.int32), com, bon.to(torch.int32), out, nsl, last, steps


@pytest.mark.parametrize("bs", [1, 6, 16])
@pytest.mark.parametrize("block", [2, 4, 16])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_accept_matches_eager_chain(bs, block, dtype):
    gen = torch.Generator().manual_seed(1000 * bs + block)
    for rnd in range(8):
        vocab = [997, 4099, 31, 2][rnd % 4]
        pre_dtype = torch.int32 if rnd % 2 else torch.int64
        cand_dtype = torch.int32 if rnd % 3 == 2 else torch.int64
        logits, cand, pre = RT._accept_case(gen, "cpu", bs, block, vocab, dtype=dtype, pad=(rnd % 2) * 7, nan=rnd % 4 == 3,
                                            pre_dtype=pre_dtype, cand_dtype=cand_dtype)
        interval = [0, 1, 7, 64][rnd % 4]
        seq_pre = (pre.to(torch.int64) - torch.randint(0, 2 * block, (bs,), generator=gen)).clamp(min=0)
        if rnd % 2:
            seq_pre = seq_pre.to(torch.int32)
        acc, com, bon, out, nsl, lc, stp = RT._accept_outs(bs, block, "cpu")
        tbuf = torch.empty(bs * block, dtype=torch.int64)
        assert RT.accept_tail(cand, pre, acc, com, bon, out, nsl, logits=logits, target_out=tbuf, last_correct=lc,
                              steps=stp if interval else None, seq_pre=seq_pre if interval else None,
                              interval=interval) is True
        tgt = torch.argmax(logits, dim=-1).view(bs, block)
        assert torch.equal(tbuf.view(bs, block), tgt)
        w = _eager(cand.to(torch.int64), tgt, pre, seq_pre, interval)
        for got, want in zip((acc, com, bon, out, nsl, lc), w[:6]):
            assert got.dtype == want.dtype and torch.equal(got, want)
        if interval:
            assert torch.equal(stp, w[6])
    assert RT.stats["accept"] == 8 and RT.stats["fallbacks"] == 0


def test_argmax_ties_and_nan_follow_torch():
    """first maximal column wins; NaN is the maximum (the first NaN); -inf rows -> column 0."""
    rows, vocab = 6, 9
    lg = torch.zeros(rows, vocab)
    lg[0, 3] = lg[0, 7] = 5.0                      # tie -> 3
    lg[1, 2] = float("nan"); lg[1, 5] = float("nan")  # NaN -> 2
    lg[2, 8] = float("inf")
    lg[3] = float("-inf")                           # all -inf -> 0
    lg[4, 0] = -0.0; lg[4, 1] = 0.0                 # -0 == +0 -> 0
    lg[5, 6] = 1.0; lg[5, 4] = float("nan")         # NaN beats 1.0 -> 4
    cand = torch.zeros(1, rows, dtype=torch.int64)
    pre = torch.zeros(1, dtype=torch.int64)
    acc, com, bon, out, nsl, lc, _ = RT._accept_outs(1, rows, "cpu")
    tbuf = torch.empty(rows, dtype=torch.int64)
    assert RT.accept_tail(cand, pre, acc, com, bon, out, nsl, logits=lg, target_out=tbuf)
    assert torch.equal(tbuf, torch.argmax(lg, dim=-1))
    assert tbuf.tolist() == [3, 2, 8, 0, 0, 4]


@pytest.mark.parametrize("tp", [1, 2, 3])
@pytest.mark.parametrize("ids_dtype", [torch.int64, torch.int32])
def test_vocab_parallel_shard_ids_as_input(tp, ids_dtype):
    """The vocab-argmax round: the ids of vocab_parallel_argmax over tp uneven shards (+ padded shard columns) are the
    target input; the call equals the logits call and the eager chain."""
    W = _W()
    gen = torch.Generator().manual_seed(77 + tp)
    bs, block, vocab = 6, 4, 1001
    logits, cand, pre = RT._accept_case(gen, "cpu", bs, block, vocab)
    bounds = [0] + sorted(torch.randperm(vocab - 1, generator=gen)[: tp - 1].add(1).tolist()) + [vocab]
    packs = []
    for r in range(tp):
        lo, hi = bounds[r], bounds[r + 1]
        shard = torch.full((bs * block, hi - lo + 3), -1e30)  # padded shard columns beyond num_org are not read
        shard[:, : hi - lo] = logits[:, lo:hi]
        packs.append(W.vocab_shard_pack(shard, hi - lo, lo))
    ids = W.vocab_shard_select(torch.stack(packs)).view(bs, block)
    assert torch.equal(ids, torch.argmax(logits, dim=-1).view(bs, block))
    a1 = RT._accept_outs(bs, block, "cpu")
    a2 = RT._accept_outs(bs, block, "cpu")
    assert RT.accept_tail(cand, pre, *a1[:5], target_in=ids.to(ids_dtype).contiguous(), last_correct=a1[5])
    assert RT.accept_tail(cand, pre, *a2[:5], logits=logits, target_out=torch.empty(bs * block, dtype=torch.int64),
                          last_correct=a2[5])
    for x, y in zip(a1[:6], a2[:6]):
        assert torch.equal(x, y)
    w = _eager(cand, ids, pre, None, 0)
    for x, y in zip(a1[:6], w[:6]):
        assert torch.equal(x, y)


def test_not_taken_writes_nothing(monkeypatch):
    gen = torch.Generator().manual_seed(5)
    logits, cand, pre = RT._accept_case(gen, "cpu", 3, 4, 50)
    outs = RT._accept_outs(3, 4, "cpu")
    for t in outs:
        t.fill_(-7)
    snap = [t.clone() for t in outs]
    tbuf = torch.full((12,), -7, dtype=torch.int64)
    # fp16 logits: not a kind this build takes -> named fallback, nothing written
    assert RT.accept_tail(cand, pre, *outs[:5], logits=logits.half(), target_out=tbuf, last_correct=outs[5]) is None
    # a wrong output dtype
    assert RT.accept_tail(cand, pre, outs[0], outs[1], outs[3], outs[3], outs[4], logits=logits, target_out=tbuf) is None
    # the switch
    monkeypatch.setenv("FLLIPER_FORMHP_ROUNDTAIL_ACCEPT", "0")
    assert RT.accept_tail(cand, pre, *outs[:5], logits=logits, target_out=tbuf, last_correct=outs[5]) is None
    for a, b in zip(outs, snap):
        assert torch.equal(a, b)
    assert int(tbuf.ne(-7).sum()) == 0
    assert RT.stats["accept"] == 0 and RT.stats["fallbacks"] == 2


def test_launcher_error_code_is_a_named_fallback(monkeypatch):
    L = RT._ready("accept", torch.zeros(1))
    assert L is not None
    fake = types.SimpleNamespace(formhp_rt_accept=lambda *_a: RT.RT_E_LAUNCH)
    monkeypatch.setattr(RT, "_ready", lambda part, t: fake)
    gen = torch.Generator().manual_seed(9)
    logits, cand, pre = RT._accept_case(gen, "cpu", 2, 4, 40)
    outs = RT._accept_outs(2, 4, "cpu")
    fb = RT.stats["fallbacks"]
    assert RT.accept_tail(cand, pre, *outs[:5], logits=logits, target_out=torch.empty(8, dtype=torch.int64)) is None
    assert RT.stats["fallbacks"] == fb + 1


# --- the worker -------------------------------------------------------------------------------------------------------------
class _Sync:
    def __init__(self):
        self.calls = []

    def sync(self, site, values):
        self.calls.append((site, values))
        return values


def _worker(block, need_mamba=True):
    W = _W()
    w = W.DFlashWorkerV2.__new__(W.DFlashWorkerV2)
    w.device = torch.device("cpu")
    w.block_size = block
    w._accept_bonus_buffer_cap = 0
    w._accept_bonus_buffer_slot = 0
    w._accept_len_buf = None
    w._commit_lens_bufs = []
    w._bonus_id_bufs = []
    w._out_tokens_bufs = []
    w._new_seq_lens_bufs = []
    w._accept_sync_fused = True
    w._accept_bonus_flats = []
    w._accept_bonus_last_flat = None
    w._accept_tail_mode = True
    w._accept_tail_triton_ok = True
    w._accept_tail_targets = None
    w._accept_tail_mamba_bufs = []
    w._accept_tail_last_slot = 0
    w._need_mamba_verify_commit = need_mamba
    w._tp_sync = _Sync()
    return w


@pytest.mark.parametrize("path", ["native", "triton", "eager"])
@pytest.mark.parametrize("track", [False, True])
def test_worker_accept_tail_round_one_broadcast_same_results(monkeypatch, path, track):
    W = _W()
    monkeypatch.setattr(W, "mamba_track_grid", lambda page: 16)
    if path != "native":
        monkeypatch.setattr(W._rt, "accept_tail", lambda *a, **k: None)
    triton_calls = []
    if path == "triton":
        def _fake_triton(**kw):  # the Triton kernel's outputs by the eager chain (no Triton on CPU)
            triton_calls.append(1)
            acc, com, bon, out, nsl, _, _ = _eager(kw["candidates"], kw["target_top1"], kw["prefix_lens"], None, 0)
            for k, v in (("accept_lens_out", acc), ("commit_lens_out", com), ("bonus_ids_out", bon),
                         ("out_tokens_out", out), ("new_seq_lens_out", nsl)):
                kw[k].copy_(v)
        monkeypatch.setattr(W, "_compute_dflash_accept_bonus_triton_unchecked", _fake_triton)
    else:
        def _raise(**kw):
            raise RuntimeError("no triton on cpu")
        monkeypatch.setattr(W, "_compute_dflash_accept_bonus_triton_unchecked", _raise)
    block = 4
    w = _worker(block)
    gen = torch.Generator().manual_seed(21)
    for rnd, bs in enumerate((6, 1, 6, 9, 3)):  # 9 grows the slot ring mid-run
        logits, cand, pre = RT._accept_case(gen, "cpu", bs, block, 300)
        seq_pre = (pre - torch.randint(0, 2 * block, (bs,), generator=gen)).clamp(min=0)
        batch = types.SimpleNamespace(mamba_track_indices=torch.arange(bs) if track else None,
                                      tree_cache=types.SimpleNamespace(page_size=1))
        w._tp_sync.calls.clear()
        acc, com, bon, out, nsl, tgt, mpre = w._accept_tail_round(
            bs=bs, candidates=cand, logits=logits, vocab_target_predict=None, prefix_lens=pre, batch=batch,
            seq_lens_pre_verify=seq_pre)
        # ONE broadcast, of this round's fused slot, on every path
        assert len(w._tp_sync.calls) == 1
        site, flat = w._tp_sync.calls[0]
        assert site == W.SpecTpSyncSite.DFLASH_ACCEPT_GREEDY and flat is w._accept_bonus_last_flat
        base = flat.untyped_storage().data_ptr()
        for t in (acc, com, bon, out, nsl, mpre[0]) + ((mpre[1],) if track else ()):
            assert t.untyped_storage().data_ptr() == base  # every decision travels in that broadcast
        want_tgt = torch.argmax(logits, dim=-1).view(bs, block)
        assert torch.equal(tgt, want_tgt)
        e = _eager(cand, want_tgt, pre, seq_pre, 16 if track else 0)
        for x, y in zip((acc, com, bon, out, nsl, mpre[0]), e[:6]):
            assert x.dtype == y.dtype and torch.equal(x, y)
        assert (mpre[1] is None) == (not track)
        if track:
            assert torch.equal(mpre[1], e[6])
    if path == "triton":
        assert triton_calls and w._accept_tail_triton_ok
    if path == "eager":
        assert not w._accept_tail_triton_ok


def test_worker_mode_off_keeps_the_old_layout():
    """Without the accept tail mode the fused slot is the old size (the old broadcast unchanged)."""
    W = _W()
    w = _worker(8)
    w._accept_tail_mode = False
    w._next_accept_bonus_buffers(5)
    (_, _, _, _, _), total = W.DFlashWorkerV2._fused_accept_layout(w._accept_bonus_buffer_cap, 8)
    assert int(w._accept_bonus_last_flat.numel()) == total and w._accept_tail_mamba_bufs == []
    w2 = _worker(8)
    w2._next_accept_bonus_buffers(5)
    assert int(w2._accept_bonus_last_flat.numel()) == total + 4 * w2._accept_bonus_buffer_cap


def test_mode_is_decided_from_rank_uniform_inputs_only():
    """The predicate of the collective sequence: env + fused + platform, fixed at init (no library / self-test state)."""
    import inspect

    W = _W()
    src = inspect.getsource(W.DFlashWorkerV2.__init__)
    i = src.index("self._accept_tail_mode = bool(")
    pred = src[i:src.index(")", src.index('_rt.enabled("accept")')) + 1]
    for banned in ("_ready", "lib(", "_SELFTEST", "tp_rank", "_audit"):
        assert banned not in pred, banned


@pytest.mark.parametrize("bs,block", [(1 << 20, 1 << 12), (1 << 15, 1 << 16), (1 << 24, 1 << 8)])
@pytest.mark.parametrize("argmax", [True, False])
def test_row_product_bound_refuses_before_any_write(bs, block, argmax):
    """formhp-dbuild-1028 (review r_qh2c R-1): each axis within its own cap, the product bs * block beyond the CUDA
    grid.x maximum (the argmax launch's ``(unsigned) rows``) -> RT_E_TOO_MANY from the shared check, nothing touched (the
    pointers below are far too small for those shapes: a build without the bound would read/write out of bounds)."""
    L = RT._ready("accept", torch.zeros(1))
    assert L is not None
    probe = torch.full((8,), -7, dtype=torch.int64)
    p = probe.data_ptr()
    a = RT.RtAcceptC(
        p if argmax else None, None if argmax else p, p if argmax else None,
        p, p, None,
        p, p, p, p, p,
        None, None,
        bs, block, 4 if argmax else 0, 4 if argmax else 0, 0,
        RT.RT_F32 if argmax else 0, 0 if argmax else RT.RT_I64, RT.RT_I64, RT.RT_I64, RT.RT_I64,
        RT.ACC_ARGMAX if argmax else 0,
    )
    assert L.formhp_rt_accept(RT.ctypes.byref(a), None) == RT.RT_E_TOO_MANY
    assert int(probe.ne(-7).sum()) == 0
