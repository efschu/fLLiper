"""(main): a small pass fetches only the ROUTED experts of a streamed
MoE block -- the block's routing depends only on its input (LatentShortcutMoE reads its shortcut before the mixer), the stage computes it
ahead with the block's own calls, fetches those experts (runs of consecutive experts at their offsets of the TM record) and hands the
routing to the block (Kernels.route_given), so the experts used are the experts fetched.

Pinned (CPU, the worker tests' small model: 12 experts, top 3; 1Cat's TurboMind ops = line v100's emulation reading the slot's TM bytes):
the routed-only pass is the full pass BIT FOR BIT (streams, GDP states); it moves only the routed experts (the others' bytes in the slot
untouched); a block resident from a routed-only pass gets its other experts before a full pass needs them; nothing of a routing is left
over; above the rows bound the whole block comes. Mutant: one routed expert not fetched -- caught."""

from __future__ import annotations

import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_formhp_pdv100_worker_1221 as WT  # noqa: E402
from test_formhp_pdv100_worker_1221 import ckpt  # noqa: E402,F401  (the fixture)

from flliper.srt import formhp_pdv100_block as B  # noqa: E402
from flliper.srt import formhp_pdv100_worker as W  # noqa: E402
from flliper.srt.models import mistral_large_5 as M  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

SENT = 0xAB


def _stage(ckpt, fixed, n_slots=2, routed_rows=2048, fill=None):
    m = WT._model(ckpt)
    st = WT._tm_stage(m)
    src, ordinal = WT._tm_source(m, st)
    blocks = {i: m.blocks[str(i)] for i in m.block_ids}
    stage = W.PStage(blocks, fixed(m) if callable(fixed) else fixed, "cpu", WT.CpuKernels(tm_stage=st), tm=src, ordinal=ordinal,
                     n_slots=n_slots)
    stage.routed_rows = int(routed_rows)
    if fill is not None:
        for sl in stage.slots:
            if sl.tm is not None:
                sl.tm.fill_(fill)
    return m, stage, src, ordinal


def _xs(cfg, ts, seed=7):
    g = torch.Generator().manual_seed(seed)
    return [(torch.randn(t, cfg.num_residual_streams, cfg.hidden_size, generator=g) * 0.5).to(torch.float16) for t in ts]


def _run(ckpt, stage, m, xs, state=None):
    cfg = ckpt[2]
    if state is None:
        gdp = {i: B.new_gdp_state(m.blocks[str(i)].mixer, "cpu") for i in m.block_ids if m.blocks[str(i)].spec.mixer == M.MIXER_GDP}
        state = (gdp, WT._rows(m, cfg), [0])
    gdp, rows, pos = state
    outs = []
    for x in xs:
        y, _ = stage.run_chunk(x.clone(), gdp, rows, pos[0], ())
        outs.append(y.clone())
        pos[0] += int(x.shape[0])
    return outs, state


def _same(a, b):
    (oa, (ga, ra, _)), (ob, (gb, rb, _)) = a, b
    for x, y in zip(oa, ob):
        assert torch.equal(x, y), f"streams differ: max {float((x.float() - y.float()).abs().max()):.3g}"
    for i in ga:
        assert torch.equal(ga[i].S, gb[i].S) and torch.equal(ga[i].conv, gb[i].conv), f"GDP state of block {i}"
    for L in ra.k:
        assert torch.equal(ra.k[L], rb.k[L]) and torch.equal(ra.v[L], rb.v[L])


def _middle(m):
    return [m.block_ids[0], m.block_ids[-1]]


def test_routed_only_pass_is_the_full_pass(ckpt):
    xs = _xs(ckpt[2], (2, 1))
    m0, ref_st, _, _ = _stage(ckpt, lambda m: m.block_ids)                 # every block fixed: the experts resident whole
    ref = _run(ckpt, ref_st, m0, xs)
    m1, st, _, _ = _stage(ckpt, _middle, fill=SENT)
    got = _run(ckpt, st, m1, xs)
    _same(ref, got)
    lr = st.last_routed
    assert lr and lr["blocks"] > 0 and lr["experts"] < lr["of"] and 0 < lr["bytes"] < lr["full_bytes"]
    m2, off, _, _ = _stage(ckpt, _middle, routed_rows=0, fill=SENT)        # off: the whole blocks, the same result
    _same(ref, _run(ckpt, off, m2, xs))
    assert off.last_routed is None


def test_routed_only_moves_only_the_routed_experts(ckpt):
    m, st, src, ordinal = _stage(ckpt, _middle, n_slots=len(WT._model(ckpt).block_ids), fill=SENT)   # every streamed block its slot
    _run(ckpt, st, m, _xs(ckpt[2], (1,)))
    stride, n_exp = int(src.index.stride), int(src.index.n_experts)
    checked = 0
    for sl in st.slots:
        b = sl.holds
        if b is None or b not in ordinal or sl.tm_have is None:
            continue
        host = src.host(ordinal[b])
        for e in range(n_exp):
            seg = sl.tm[e * stride:(e + 1) * stride]
            if e in sl.tm_have:
                assert torch.equal(seg, host[e * stride:(e + 1) * stride]), f"block {b} expert {e}: not its record"
            else:
                assert bool((seg == SENT).all()), f"block {b} expert {e}: moved though not routed"
        checked += 1
    assert checked >= 1
    assert st.kernels.route_given == {}                                      # every handed routing taken


def test_resident_block_gets_its_other_experts_for_a_full_pass(ckpt):
    n = len(WT._model(ckpt).block_ids)
    m0, ref_st, _, _ = _stage(ckpt, lambda m: m.block_ids)
    ref = _run(ckpt, ref_st, m0, _xs(ckpt[2], (1,), seed=3))
    ref = _run(ckpt, ref_st, m0, _xs(ckpt[2], (13,), seed=5), state=ref[1])
    m1, st, _, _ = _stage(ckpt, _middle, n_slots=n, fill=SENT)
    got = _run(ckpt, st, m1, _xs(ckpt[2], (1,), seed=3))                    # routed-only: the residents hold a part of their experts
    assert any(sl.tm_have is not None for sl in st.slots)
    st.routed_rows = 0                                                        # the next pass is a full one
    got = _run(ckpt, st, m1, _xs(ckpt[2], (13,), seed=5), state=got[1])
    _same(ref, got)
    assert all(sl.tm_have is None for sl in st.slots)


def test_above_the_rows_bound_the_whole_block_comes(ckpt):
    m, st, _, _ = _stage(ckpt, _middle, routed_rows=4)
    _run(ckpt, st, m, _xs(ckpt[2], (5,)))
    assert st.last_routed is None and all(sl.tm_have is None for sl in st.slots)


def test_mutant_one_routed_expert_not_fetched_is_caught(ckpt, monkeypatch):
    xs = _xs(ckpt[2], (2, 1))
    m0, ref_st, _, _ = _stage(ckpt, lambda m: m.block_ids)
    ref = _run(ckpt, ref_st, m0, xs)
    orig = W.PStage._top_up

    def short(self, b, slot, want, defer=False):
        if want is not None and len(want) > 1:
            want = sorted(want)[:-1]
        return orig(self, b, slot, want, defer=defer)

    monkeypatch.setattr(W.PStage, "_top_up", short)
    m1, st, _, _ = _stage(ckpt, _middle, fill=SENT)
    got = _run(ckpt, st, m1, xs)
    try:
        _same(ref, got)
    except AssertionError:
        return
    raise AssertionError("a routed expert left out was not seen")


class _Ev:
    def __init__(self, *a, **k):
        pass

    def record(self, *a):
        pass


class _St:
    def __init__(self, log, name):
        self.log, self.name = log, name

    def wait_event(self, ev):
        pass


def test_the_routed_copies_are_waited_for_at_the_expert_products(ckpt, monkeypatch):
    """(Basalt prompt.cpp:612-623, copied / done): the routed experts' copies start right after the routing, the block's
    mixer computes, and the compute stream waits for the copies at the expert products -- the order with a stand-in copy stream on the
    CPU: top_up(b) -> the block starts -> its experts -> the wait for b's copies. Mutant (the wait right after the copies): caught."""
    import contextlib

    log = []
    monkeypatch.setattr(torch.cuda, "Event", _Ev)
    monkeypatch.setattr(torch.cuda, "stream", lambda s: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a: _St(log, "compute"))
    m, st, _, _ = _stage(ckpt, _middle)
    st.copy_stream = _St(log, "copy")
    st.meter = False
    by_id = {id(st.blocks[b]): b for b in st.order}
    moe_b = {id(st.blocks[b].moe): b for b in st.order if getattr(st.blocks[b], "moe", None) is not None}
    orig_fwd, orig_top, orig_wait, orig_exp = B.block_forward, W.PStage._top_up, W.PStage._wait_event, st.kernels.experts

    def fwd(blk, *a, **k):
        log.append(("fwd", by_id[id(blk)]))
        return orig_fwd(blk, *a, **k)

    def top(self, b, slot, want, defer=False):
        log.append(("top_up", b))
        return orig_top(self, b, slot, want, defer=defer)

    def wait(self, ev, b=None):
        log.append(("wait", b))
        return orig_wait(self, ev, b)

    def exp(moe, *a, **k):
        log.append(("experts", moe_b[id(moe)]))
        return orig_exp(moe, *a, **k)

    monkeypatch.setattr(B, "block_forward", fwd)
    monkeypatch.setattr(W.PStage, "_top_up", top)
    monkeypatch.setattr(W.PStage, "_wait_event", wait)
    monkeypatch.setattr(st.kernels, "experts", exp)

    def check():
        blocks = [b for kind, b in log if kind == "top_up"]
        assert blocks, "no routed-only block"
        for b in blocks:
            i_top, i_fwd = log.index(("top_up", b)), log.index(("fwd", b))
            i_exp, i_wait = log.index(("experts", b)), log.index(("wait", b))
            assert i_top < i_fwd < i_exp < i_wait, (b, log[i_top:i_wait + 1])
            assert ("wait", None) not in log[i_top:i_fwd], (b, log[i_top:i_fwd])

    _run(ckpt, st, m, _xs(ckpt[2], (2,)))
    check()
    assert st._expert_wait == {} and st.kernels.before_experts is None
    log.clear()
    st.defer_experts = False                                        # the mutant: the wait right after the copies
    _run(ckpt, st, m, _xs(ckpt[2], (2,), seed=9))
    try:
        check()
    except (AssertionError, ValueError):
        return
    raise AssertionError("the wait right after the copies was not seen")



class _MoveBatch:
    """BatchCopy's stand-in on the CPU: the listed copies by ctypes.memmove (what one cudaMemcpyBatchAsync call does), or a refusal."""

    def __init__(self, ok=True):
        self.ok_, self.calls = ok, []

    def __call__(self, dsts, srcs, sizes, stream_handle):
        import ctypes

        self.calls.append(len(dsts))
        if not self.ok_:
            return False
        for d, s_, z in zip(dsts, srcs, sizes):
            ctypes.memmove(int(d), int(s_), int(z))
        return True


def test_one_batched_copy_a_block_lands_the_same_bytes(ckpt, monkeypatch):
    """(Basalt prompt.cpp:467-480): a block's expert runs in ONE batched call -- its pointers (the slot's TM bytes +
    e x stride, the host record + e x stride, (e1 - e0) x stride) land the experts where the per-run copies do: the pass bit for bit the
    reference's; a refused call falls back to the copies one by one, the same result."""
    import contextlib

    monkeypatch.setattr(torch.cuda, "Event", _Ev)
    monkeypatch.setattr(torch.cuda, "stream", lambda s: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a: _St([], "compute"))
    xs = _xs(ckpt[2], (2, 1))
    m0, ref_st, _, _ = _stage(ckpt, lambda m: m.block_ids)
    ref = _run(ckpt, ref_st, m0, xs)
    for ok in (True, False):
        m1, st, _, _ = _stage(ckpt, _middle, fill=SENT)
        st.copy_stream = _St([], "copy")
        st.copy_stream.cuda_stream = 0
        st.meter = False
        st.batch_copy = _MoveBatch(ok)
        got = _run(ckpt, st, m1, xs)
        _same(ref, got)
        assert st.batch_copy.calls and max(st.batch_copy.calls) > 1          # several runs a block went in one call
