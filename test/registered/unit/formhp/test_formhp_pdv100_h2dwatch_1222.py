"""NO copy host -> card on the compute stream while a block fetch is in flight (formhp_pdv100_worker.H2DWatch).

The card has one copy queue a direction. A sparse-MQA block sent the request's page (position -> row of the host copy) to the card at every K / V
write; the copy queued behind the fetches of the NEXT blocks, the block stood until they were through (+0.15 s a block on stage 1, up to +1.15 s on
stage 2; v100prof/pass_modell.py replays the operation's passes with that rule within 2 %).

The REAL PStage.run_chunks / block_forward of the small model on FAKE card tensors (shapes and devices, no card: FakeTensorMode), the CUDA streams
and events as stand-ins; only the card's own kernels (index scores, top-k, attention, gather, the experts) are shape functions. The start's warm-up
runs the same watch on the card itself. Mutants: the page sent at every write (the old kv_rows); the page not sent before the fetches; the refused
experts' mask built at every fetch (the old _tm_block)."""

from __future__ import annotations

import contextlib
import os
import sys
import types

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_formhp_pdv100_worker_1221 import CpuKernels, _model, _moe_blocks, _mutant, _tm_source, _tm_stage, ckpt  # noqa: E402,F401  (the fixture)

from flliper.srt import formhp_kvint8 as KI  # noqa: E402
from flliper.srt import formhp_pdv100_block as B  # noqa: E402
from flliper.srt import formhp_pdv100_kern as K  # noqa: E402
from flliper.srt import formhp_pdv100_moe as MO  # noqa: E402
from flliper.srt import formhp_pdv100_store as ST  # noqa: E402
from flliper.srt import formhp_pdv100_worker as W  # noqa: E402
from flliper.srt.mem_cache.sparse_mqa_kv_pool import KV_ROW_ALIGN  # noqa: E402
from flliper.srt.models import mistral_large_5 as M  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

T = 24
CARD = torch.device("cuda:0")


class _Ev:
    def __init__(self, **_kw):
        pass

    def record(self, *_a):
        pass

    def elapsed_time(self, _o):
        return 0.0


class _Stream:
    cuda_stream = 1

    def __init__(self, *_a):
        pass

    def wait_event(self, _e):
        pass


class _NoBatch:
    def __init__(self, *_a, **_k):
        pass

    def selftest(self, _d):
        return "off (no card)"

    def __call__(self, *_a):
        return False


class _All(W.H2DWatch):
    """... and what crossed at allowed times: on the copy stream, and on the compute stream with no fetch open."""

    def __init__(self, stage):
        super().__init__(stage)
        self.on_copy, self.before = [], []

    def __torch_dispatch__(self, func, types_, args=(), kwargs=None):
        n = len(self.stage._open)
        out = super().__torch_dispatch__(func, types_, args, kwargs)
        nb = self.crossing(func._schema.name, args, out)
        if nb and self.stage._on_copy_stream:
            self.on_copy.append(int(nb))
        elif nb and not n:
            self.before.append((func._schema.name, int(nb)))
        return out


def _fake_card(monkeypatch):
    cur = _Stream()
    monkeypatch.setattr(torch.cuda, "Stream", _Stream)
    monkeypatch.setattr(torch.cuda, "Event", _Ev)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *_a: cur)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "stream", lambda _s: contextlib.nullcontext())
    monkeypatch.setattr(W, "BatchCopy", _NoBatch)
    monkeypatch.setattr(M, "GLUE_FUSED", False)                             # the torch chains (what the V100 ran on 22.12.), no Triton launch
    monkeypatch.setattr(M, "ROUTE_FUSED", False)
    for mod, name in ((M, "_E8M0_LUTS"), (M, "_ONE")):                      # tables kept per device: never a fake one left behind
        monkeypatch.setattr(mod, name, {})
    # the card's own kernels as shape functions
    monkeypatch.setattr(K, "index_scores", lambda iq, keys, w, pos: torch.empty(iq.shape[0], keys.shape[0], dtype=torch.float32, device=iq.device))
    monkeypatch.setattr(K, "index_picks", lambda sc, pos, topk, radix=True: torch.empty(sc.shape[0], min(int(topk), int(sc.shape[1])), dtype=torch.int32,
                                                                                         device=sc.device))
    monkeypatch.setattr(K, "sparse_attn", lambda q, k, v, picks, scale, kv8=None: torch.empty_like(q))
    monkeypatch.setattr(K, "gather_rows", lambda *_a: None)
    monkeypatch.setattr(torch.Tensor, "nonzero", lambda self, **_k: torch.zeros((4, 1), dtype=torch.int64, device=self.device))   # its size is data
    from flliper.kernels.ops.mamba import gdp_prompt as GP

    monkeypatch.setattr(GP, "conv_prep", lambda raw, tail, taps, vec=0: torch.empty(raw.shape, dtype=torch.float32, device=raw.device))
    monkeypatch.setattr(GP, "gate_norm", lambda o, gate, on, eps, heads, dt: torch.empty(o.shape, dtype=dt, device=o.device))
    monkeypatch.setattr(torch, "bincount", lambda x, weights=None, minlength=0: torch.zeros(int(minlength), dtype=torch.int64, device=x.device))
    monkeypatch.setattr(MO, "routed_tm", lambda latent, ids, w, blk, act, stage, slab=None: torch.zeros(latent.shape[0], latent.shape[1],
                                                                                                        device=latent.device))
    monkeypatch.setattr(ST, "slot_block", lambda stage, buf, index: MO.TmBlock(buf, buf, buf, buf, (buf, buf), (buf, buf), buf, 1, 1))


def _run(ckpt, monkeypatch, bad=(), passes=2):
    """Two passes of one job over the small model, the first block fixed, the others through three slots -> (the watch, the stage)."""
    params, w, cfg = ckpt
    m = _model(ckpt)
    tm = _tm_stage(m)
    src, ordinal = _tm_source(m, tm)
    if bad:
        src.index = types.SimpleNamespace(bad_of=lambda o: list(bad), n_experts=src.index.n_experts, stride=src.index.stride, block_bytes=src.index.block_bytes)
        one = torch.zeros(4, 4)
        src.side = lambda o: {int(e): (one, one) for e in bad}
    kern = CpuKernels(tm_stage=tm)
    sd = [i for i in m.block_ids if m.blocks[str(i)].spec.mixer != M.MIXER_GDP]
    rb = int(KI.geometry(1, cfg.head_dim, KV_ROW_ALIGN).row_bytes)
    n_kv = passes * T
    host = {L: (torch.zeros(n_kv, 1, rb, dtype=torch.uint8), torch.zeros(n_kv, 1, rb, dtype=torch.uint8)) for L in sd}
    page = torch.arange(n_kv, dtype=torch.int64)
    lay = {i: W.dense_layout(W.dense_fields(m.blocks[str(i)])) for i in m.block_ids}     # packed before, as the dense store hands them over
    rec = {i: W.pack_block(m.blocks[str(i)], lay[i]) for i in m.block_ids}
    _fake_card(monkeypatch)
    with FakeTensorMode(allow_non_fake_inputs=True):
        stage = W.PStage({i: m.blocks[str(i)] for i in m.block_ids}, [m.block_ids[0]], CARD, kern, tm=src, ordinal=ordinal, n_slots=3, pin=False,
                         records=rec, layouts=lay)
        stage.routed_rows = 0                                              # the big job's pass: whole blocks fetched
        rows = B.RowsPool(n_kv + 8, sd, 1, cfg.head_dim, cfg.index_head_dim, KV_ROW_ALIGN, CARD, kv_bufs=host, kv_page=page,
                          kv_dev={L: (1, 2) for L in sd})
        gdp = {i: B.GdpState(torch.zeros(int(m.blocks[str(i)].mixer.h), int(m.blocks[str(i)].mixer.vd), int(m.blocks[str(i)].mixer.kd), device=CARD))
               for i in m.block_ids if m.blocks[str(i)].spec.mixer == M.MIXER_GDP}
        watch = _All(stage)
        for p in range(passes):
            x = torch.empty(T, cfg.num_residual_streams, cfg.hidden_size, dtype=torch.bfloat16, device=CARD)      # the streams' dtype in a job
            with watch:
                stage.run_chunk(x, gdp, rows, p * T)
    return watch, stage, len(sd), page


def test_no_copy_to_the_card_on_the_compute_stream_beside_open_fetches(ckpt, monkeypatch):
    watch, stage, n_attn, page = _run(ckpt, monkeypatch)
    assert watch.seen == [] and watch.text() == "0", watch.text()
    assert n_attn >= 1 and len(watch.on_copy) >= 2 * (len(stage.order) - 1) - 2, "the watch saw no fetches"
    assert watch.before == [("aten::_to_copy", page.numel() * 8)], watch.before     # the page, ONCE a job, before the first fetch


def _old_kv_rows(self, pos):
    if self.kv_page is None:
        return pos
    page = self.kv_page.to(pos.device)
    return torch.where(pos >= 0, page[pos.clamp_min(0).to(torch.int64)].to(pos.dtype), pos)


def test_mutant_the_page_sent_at_every_write_is_counted(ckpt, monkeypatch):
    monkeypatch.setattr(B.RowsPool, "kv_rows", _old_kv_rows)
    watch, stage, n_attn, page = _run(ckpt, monkeypatch)
    assert watch.seen, "the old code's copies were not seen"
    assert {(name, nb) for name, nb, _n, _b in watch.seen} == {("aten::_to_copy", page.numel() * 8)}
    assert all(stage.blocks[b].spec.mixer != M.MIXER_GDP for _name, _nb, _n, b in watch.seen) and "in block" in watch.text()


def test_mutant_the_page_not_sent_before_the_fetches_is_counted(ckpt, monkeypatch):
    monkeypatch.setattr(W.PStage, "run_chunks", _mutant(W.PStage.run_chunks, "pg(self.dev)", "pass"))
    watch, _stage, _n, page = _run(ckpt, monkeypatch)
    assert [(name, nb) for name, nb, _o, _b in watch.seen] == [("aten::_to_copy", page.numel() * 8)], watch.text()     # once, but beside open fetches


def test_the_refused_experts_mask_is_built_once_and_before_the_fetches(ckpt, monkeypatch):
    watch, stage, _n, _page = _run(ckpt, monkeypatch, bad=(1, 3))
    assert watch.seen == [], watch.text()
    assert set(stage._refused) == {stage.ordinal[b] for b in stage.order if b in stage.ordinal}


def test_mutant_the_mask_built_at_every_fetch_is_counted(ckpt, monkeypatch):
    def old(self, b):
        o = self.ordinal[b]
        side = self.tm.side(o) if self.tm.index.bad_of(o) else {}
        return side, MO.refused_mask(int(self.tm.index.n_experts), sorted(side), self.dev) if side else None

    monkeypatch.setattr(W.PStage, "_side_of", old)
    watch, _stage, _n, _page = _run(ckpt, monkeypatch, bad=(1, 3))
    assert watch.seen, "the index list of every fetch was not seen"


def test_the_watch_knows_every_way_across():
    x = W.H2DWatch.crossing
    with FakeTensorMode():
        h, c = torch.zeros(4), torch.zeros(4, device=CARD)
        i = torch.zeros(2, dtype=torch.int64)
    assert x("aten::copy_", (c, h), c) == 16 and x("aten::copy_", (h, c), h) == 0 and x("aten::copy_", (c, c), c) == 0
    assert x("aten::_to_copy", (h,), c) == 16 and x("aten::_to_copy", (c,), h) == 0
    assert x("aten::lift_fresh", (c,), c) == 16
    assert x("aten::index", (c, [i]), c) == 16 and x("aten::index_put_", (c, [i], c), c) == 16 and x("aten::index", (h, [i]), h) == 0
    assert x("aten::add_", (c, c), c) == 0
