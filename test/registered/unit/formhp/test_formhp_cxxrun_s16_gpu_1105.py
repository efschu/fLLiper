# SPDX-License-Identifier: Apache-2.0
"""cxx-dauerschleife-1105 §16 on the card: the FlashInfer paged prefill of the DFlash draft planned on the length BOUNDS (every row =
window + block kv entries, today's split) with the round's real indptrs copied on the device. Needs the fLLiper §16 prefill patch (the
planned chunk count): then the bounds plan computes what the exact plan computes (within bf16 rounding, full windows bit for bit) -- also
as a CUDA graph captured once and replayed after the lengths changed, and for a LEAD (a graph captured on full windows replayed on a batch
with a short row, what DfRun's lead path does after a batch change).

Run against the loaded flashinfer, or against a patched include overlay without touching the shared trees:
  FLLIPER_FI_OVERLAY=<dir with include/ (patched) and ws_patched/>  -> JIT from the overlay's include into its own workspace (AOT off).
Measured 05.11. on the 5090 (gpuq kjqrdt): exact plan patched == unpatched bit for bit (9 sets); bounds plan unpatched 0.3-2.9 off,
patched <= 0.008 (= the exact plan's own distance to the torch reference); 30-35 us per call for both (the fixed split W+B: 130-325 us)."""

from __future__ import annotations

import os
import pathlib

import pytest

torch = pytest.importorskip("torch")

pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or os.environ.get("TRITON_INTERPRET") == "1",
                                reason="real FlashInfer kernels")

_OV = os.environ.get("FLLIPER_FI_OVERLAY")
if _OV and torch.cuda.is_available():
    os.environ.setdefault("FLASHINFER_WORKSPACE_BASE", str(pathlib.Path(_OV) / "ws_patched"))
    from flashinfer.jit import core as _jit_core
    from flashinfer.jit import env as _jit_env

    _jit_env.FLASHINFER_INCLUDE_DIR = pathlib.Path(_OV) / "include"
    _jit_core.JitSpec.is_aot = property(lambda self: False)

W, B = 2048, 8
HQ, HKV, D = 16, 4, 128
SETS = [[100, 2048, 517], [1, 7, 2048, 2048, 300, 1999], [200], [200] * 6, [2048] + [100] * 5, [5, 2047, 2048], [2048] * 6]


def _patched() -> bool:
    from flliper.srt.speculative import formhp_fi_lendata as fil

    return fil.marker_sites() == fil.PATCH_SITES


needs_patch = pytest.mark.skipif(not _patched() if torch.cuda.is_available() else True, reason="FlashInfer without the fLLiper §16 patch")


def _setup(dev, bs):
    flashinfer = pytest.importorskip("flashinfer")
    slots = 6 * (W + B) + 16
    k = torch.randn(slots, 1, HKV, D, device=dev, dtype=torch.bfloat16)
    v = torch.randn(slots, 1, HKV, D, device=dev, dtype=torch.bfloat16)
    q = torch.randn(bs * B, HQ, D, device=dev, dtype=torch.bfloat16)
    ws = torch.empty(128 << 20, dtype=torch.uint8, device=dev)
    qo_buf = torch.zeros(bs + 1, dtype=torch.int32, device=dev)  # a cuda-graph wrapper has a fixed batch size (one per captured bs)
    kv_buf = torch.zeros(bs + 1, dtype=torch.int32, device=dev)
    idx_buf = torch.zeros(bs * (W + B), dtype=torch.int32, device=dev)
    last_buf = torch.ones(bs, dtype=torch.int32, device=dev)
    wr = flashinfer.BatchPrefillWithPagedKVCacheWrapper(ws, "NHD", use_cuda_graph=True, qo_indptr_buf=qo_buf, paged_kv_indptr_buf=kv_buf,
                                                        paged_kv_indices_buf=idx_buf, paged_kv_last_page_len_buf=last_buf)
    return wr, (k, v), q, (qo_buf, kv_buf, idx_buf, last_buf)


def _indptrs(lens):
    kv = torch.zeros(len(lens) + 1, dtype=torch.int32)
    kv[1:] = torch.cumsum(torch.tensor([x + B for x in lens], dtype=torch.int32), 0)
    qo = torch.arange(0, (len(lens) + 1) * B, B, dtype=torch.int32)
    return qo, kv


def _plan(wr, qo, kv, idx, bs, split=None):
    wr.plan(qo, kv, idx, torch.ones(bs, dtype=torch.int32), HQ, HKV, D, 1, causal=True, q_data_type=torch.bfloat16,
            kv_data_type=torch.bfloat16, fixed_split_size=split)


def _bounds_plan(wr, bs, dev):
    """The §16 Python path: flashinfer_backend._len_data_bounds -> plan on the bounds, today's split."""
    from flliper.srt.layers.attention import flashinfer_backend as fb

    qo_b, kv_b, _last = fb._len_data_bounds(bs, B, W + B)
    _plan(wr, qo_b, kv_b, torch.arange(int(kv_b[-1]), dtype=torch.int32, device=dev), bs)


def _device_lens(bufs, lens, dev):
    qo_buf, kv_buf, idx_buf, last_buf = bufs
    qo, kv = _indptrs(lens)
    qo_buf.copy_(qo.to(dev))
    kv_buf.copy_(kv.to(dev))
    idx_buf[: int(kv[-1])].copy_(torch.arange(int(kv[-1]), dtype=torch.int32, device=dev))
    last_buf.fill_(1)


def _ref(q, kvc, lens, dev):
    k, v = kvc
    _qo, kv = _indptrs(lens)
    out = []
    for i, L in enumerate(lens):
        n, s0 = L + B, int(kv[i])
        kk = k[s0:s0 + n, 0].float().repeat_interleave(HQ // HKV, dim=1)
        vv = v[s0:s0 + n, 0].float().repeat_interleave(HQ // HKV, dim=1)
        sc = torch.einsum("qhd,khd->hqk", q[i * B:(i + 1) * B].float(), kk) / D ** 0.5
        qpos, kpos = torch.arange(B, device=dev) + n - B, torch.arange(n, device=dev)
        out.append(torch.einsum("hqk,khd->qhd", sc.masked_fill(kpos[None, None, :] > qpos[None, :, None], float("-inf")).softmax(-1), vv))
    return torch.cat(out)


def _exact(dev, lens, q, kvc):
    bs = len(lens)
    wr, _, _, _ = _setup(dev, bs)
    qo, kv = _indptrs(lens)
    _plan(wr, qo, kv, torch.arange(int(kv[-1]), dtype=torch.int32, device=dev), bs)
    return wr.run(q, kvc).clone()


def _dist(a, ref):
    return float((a.float() - ref).abs().max())


@needs_patch
@pytest.mark.parametrize("lens", SETS)
def test_bounds_plan_with_device_lengths_is_the_exact_plan(lens):
    dev = torch.device("cuda", 0)
    torch.manual_seed(0)
    bs = len(lens)
    wr, kvc, q, bufs = _setup(dev, bs)
    ex = _exact(dev, lens, q, kvc)
    _bounds_plan(wr, bs, dev)
    _device_lens(bufs, lens, dev)
    got = wr.run(q, kvc).clone()
    R = _ref(q, kvc, lens, dev)
    e_ex, e_got = _dist(ex, R), _dist(got, R)
    print(f"FORMHP-DRAFT-LEN-DATA-GPU lens={lens} exact_vs_ref={e_ex:.4f} bounds_vs_ref={e_got:.4f} bounds_eq_exact={torch.equal(got, ex)}")
    assert e_got <= max(2 * e_ex, 4e-3), (e_got, e_ex)
    if min(lens) >= W:
        assert torch.equal(got, ex)  # full windows: the bounds plan IS today's plan


@needs_patch
@pytest.mark.parametrize("lens", SETS[:6])
def test_a_graph_on_the_bounds_plan_replays_after_the_lengths_changed(lens):
    """The engine's RUN: one capture, the lengths grow by a block per round on the device."""
    dev = torch.device("cuda", 0)
    torch.manual_seed(0)
    bs = len(lens)
    wr, kvc, q, bufs = _setup(dev, bs)
    _bounds_plan(wr, bs, dev)
    _device_lens(bufs, lens, dev)
    out = torch.empty(bs * B, HQ, D, device=dev, dtype=torch.bfloat16)
    s = torch.cuda.Stream(dev)
    s.wait_stream(torch.cuda.current_stream(dev))
    with torch.cuda.stream(s):
        wr.run(q, kvc, out=out)
    torch.cuda.current_stream(dev).wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        wr.run(q, kvc, out=out)
    for step in range(1, 4):
        lens2 = [min(W, x + step * B) for x in lens]
        _device_lens(bufs, lens2, dev)
        g.replay()
        torch.cuda.synchronize(dev)
        ex2 = _exact(dev, lens2, q, kvc)
        R2 = _ref(q, kvc, lens2, dev)
        assert _dist(out, R2) <= max(2 * _dist(ex2, R2), 4e-3), (lens2, _dist(out, R2), _dist(ex2, R2))


@needs_patch
def test_a_lead_graph_from_full_windows_drafts_a_short_row_right():
    """DfRun's lead path: the chained-draft span was recorded on FULL windows (every key's recording at boot), the batch changed -- a new
    request with a short prompt joined. The same graph replayed with the new batch's device lengths equals the exact plan of that batch."""
    dev = torch.device("cuda", 0)
    torch.manual_seed(0)
    bs = 3
    wr, kvc, q, bufs = _setup(dev, bs)
    _bounds_plan(wr, bs, dev)
    _device_lens(bufs, [W, W, W], dev)
    out = torch.empty(bs * B, HQ, D, device=dev, dtype=torch.bfloat16)
    s = torch.cuda.Stream(dev)
    s.wait_stream(torch.cuda.current_stream(dev))
    with torch.cuda.stream(s):
        wr.run(q, kvc, out=out)
    torch.cuda.current_stream(dev).wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        wr.run(q, kvc, out=out)
    g.replay()
    torch.cuda.synchronize(dev)
    full = out.clone()
    assert torch.equal(full, _exact(dev, [W, W, W], q, kvc))
    lead = [W, 37, W]  # row 1: a new request with a 37-token prompt
    _device_lens(bufs, lead, dev)
    g.replay()
    torch.cuda.synchronize(dev)
    ex, R = _exact(dev, lead, q, kvc), _ref(q, kvc, lead, dev)
    print(f"FORMHP-DRAFT-LEN-DATA-GPU lead {lead}: graph_vs_ref={_dist(out, R):.4f} exact_vs_ref={_dist(ex, R):.4f} "
          f"argmax_eq={bool(torch.equal(out.float().argmax(-1), ex.float().argmax(-1)))}")
    assert _dist(out, R) <= max(2 * _dist(ex, R), 4e-3)
    assert torch.equal(out[0:B], full[0:B])  # row 0 (same kv slots as before the batch change): bit for bit


def test_the_probe_matches_the_kernel():
    """formhp_fi_lendata: marker + probe agree with what the kernel does (patched: PASS; unpatched: the probe itself fails)."""
    from flliper.srt.speculative import formhp_fi_lendata as fil

    dev = torch.device("cuda", 0)
    ok, detail = fil.probe(dev, HQ, HKV, D, torch.bfloat16, torch.bfloat16, W, B)
    print(f"FORMHP-DRAFT-LEN-DATA-GPU probe patched={_patched()} ok={ok} {detail}")
    assert ok is _patched(), detail


@pytest.mark.parametrize("bs", [1, 6])
def test_bounds_plan_cost_against_todays_plan(bs):
    dev = torch.device("cuda", 0)
    res = {}
    for lens in ([W] * bs, [100] * bs):
        wr, kvc, q, bufs = _setup(dev, bs)
        qo, kv = _indptrs(lens)
        _plan(wr, qo, kv, torch.arange(int(kv[-1]), dtype=torch.int32, device=dev), bs)
        for name in ("today", "bounds"):
            if name == "bounds":
                _bounds_plan(wr, bs, dev)
                _device_lens(bufs, lens, dev)
            best = 1e9
            for _ in range(5):
                for _ in range(10):
                    wr.run(q, kvc)
                a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                a.record()
                for _ in range(100):
                    wr.run(q, kvc)
                b.record()
                torch.cuda.synchronize(dev)
                best = min(best, a.elapsed_time(b) / 100 * 1e3)
            res[(lens[0], name)] = best
    print(f"FORMHP-DRAFT-LEN-DATA-GPU bs={bs} us/call " + " ".join(f"len{k[0]}_{k[1]}={v:.1f}" for k, v in res.items()))
