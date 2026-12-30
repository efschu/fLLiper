"""P2a (plan-5k-alle-bs-1107): the QSA verify reads the packed int8 KV directly -- no int8 -> bf16 pack, no xqa over a bf16 copy.

Finding (DENSECLOCK-FINE ``attn_block.attn``, D.log 230v5k): 87 us at bs1 -> 375 us at bs6 per attention layer (12 layers = the +4.0 ms of the dense part):
the int8 cell's pack dequantised every selected row into a bf16 scratch (4.3 MB written + 4.3 MB read by xqa per verify row and layer) and left the L2
between bs4 and bs5. ``qsa/verify_direct.py`` reads the packed rows straight from the pool in one split-KV launch (+ a tiny LSE merge).

Pinned here (CPU; the Triton kernels through the interpreter, CUDA_VISIBLE_DEVICES=; the sm_120 compile in a subprocess without the interpreter):
(1) the kernel against an fp32 reference over the SAME bf16-rounded dequantised K/V, for 1 / 2 / 3 / 5 splits and several lane layouts (holes, positions past
    the length, a row without keys, short rows): the tolerance is the P-to-query-dtype rounding of the P x V product and the fp32 split order, named below;
(2) against the pack + decode path it replaces (``_forward_trtllm_sparse`` with the switch off, the decode a torch double of xqa): same inputs, same tolerance;
(3) the wiring: switch on -> the decode double and the pack scratch are never touched; off -> the old path; fp8 / 16-bit pools never take it;
(4) a streamed pool: the arena read through the residency map gives the resident pool's result within the tolerance, a block without a page contributes nothing;
(5) the launch geometry (splits per row count, the partial scratch bound, no growth by row count), the sm_120 compile with its shared memory;
(6) the instruments: ON line once, GRAPH line per row count, FEATURE-EFFECT ``qsa-verify-direct`` from the DENSECLOCK-FINE ``attn`` piece, the DENSECLOCK
    ``~attn`` mark still bracketing the attention call; no host read in the launcher (a scan, with its own mutant).
"""

from __future__ import annotations

import ast
import inspect
import logging
import os
import re
import subprocess
import sys
import textwrap
import types
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest
import torch

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=300, suite="base-a-test-cpu")

# imported BEFORE the interpreter context: its kernels are then compiled-mode objects the fixture swaps (flliper.test.triton_interpret)
from flliper.srt.layers.attention import qwen_sparse_attn_backend as qb  # noqa: E402
from flliper.srt.layers.attention.qsa import verify_direct as vd  # noqa: E402

H, D, HQ = 2, 128, 6  # kv heads, head dim (2 scale groups), q heads (3 per kv head)
_PY = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", "..", "python"))
SRT = Path(_PY) / "flliper" / "srt"

#: tolerance of the kernel against an fp32 reference over the same K/V: P is rounded to the query dtype for the P x V product (fp16 here: 2^-11; bf16 on the card:
#: 2^-8, the same rounding xqa's bf16 cache has) and the splits are merged in fp32 -- relative to the largest output value
TOL_REL_MAX = {torch.float16: 2e-3}


@pytest.fixture(scope="module", autouse=True)
def _triton_interpreter():
    from flliper.test.triton_interpret import interpreted_kernels

    with interpreted_kernels():
        yield


@pytest.fixture()
def vdk(monkeypatch):
    for name in ("FLLIPER_QSA_VERIFY_INT8_DIRECT", "FLLIPER_QSA_VERIFY_DIRECT_SPLIT", "FLLIPER_QSA_VERIFY_DIRECT_CFG"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("FLLIPER_QSA_VERIFY_DIRECT_CFG", "16,4,1")  # a small tile: the interpreter walks it in Python
    monkeypatch.setenv("FLLIPER_FORMHP", "1")
    monkeypatch.setenv("FLLIPER_FORMHP_KV_FORMAT", "int8_g64")
    from flliper.srt import formhp_kvint8 as ki

    ki._reset_for_tests()
    vd.reset_for_tests()
    yield vd
    vd.reset_for_tests()
    ki._reset_for_tests()


def _ki():
    from flliper.srt import formhp_kvint8 as ki

    return ki


def _case(rows=5, topk=150, ctx=400, pool_rows=1024, seed=0, dtype=torch.float16, lens=None, n_valid=None):
    """A packed int8 pool, two requests' req_to_token rows, and ``rows`` query rows: valid-first top-k positions of random length."""
    ki = _ki()
    g = torch.Generator().manual_seed(seed)
    kf = torch.randn(pool_rows, H, D, generator=g) * 1.5
    vf = torch.randn(pool_rows, H, D, generator=g) * 1.5
    kb = ki.quantize_rows(kf).reshape(pool_rows, 1, -1)
    vb = ki.quantize_rows(vf).reshape(pool_rows, 1, -1)
    r2t = torch.randperm(pool_rows, generator=g)[: 2 * ctx].reshape(2, ctx).to(torch.int32)
    req_rows = (torch.arange(rows) % 2).to(torch.int32)
    seq = torch.tensor(lens if lens is not None else [ctx - 7 * i for i in range(rows)], dtype=torch.int32)
    idx = torch.full((rows, topk), -1, dtype=torch.int32)
    for t in range(rows):
        n = min(int(seq[t]), topk) if n_valid is None else min(n_valid[t], int(seq[t]), topk)
        idx[t, :n] = torch.randperm(int(seq[t]), generator=g)[:n].sort().values.to(torch.int32)
    q = torch.randn(rows, HQ, D, generator=g).to(dtype)
    return kb, vb, r2t, req_rows, seq, idx, q


def _reference(q, kb, vb, r2t, req_rows, seq, idx, scale):
    """fp32 attention over the dequantised K/V rounded to ``q.dtype`` (the pack's rounding); a lane counts when 0 <= position < length."""
    ki = _ki()
    kd = ki.dequantize_rows(kb.reshape(kb.shape[0], -1), H, D, dtype=q.dtype).float()
    vd_ = ki.dequantize_rows(vb.reshape(vb.shape[0], -1), H, D, dtype=q.dtype).float()
    out = torch.zeros(q.shape[0], HQ, D)
    for t in range(q.shape[0]):
        pos = idx[t].long()
        ok = (pos >= 0) & (pos < int(seq[t]))
        if not bool(ok.any()):
            continue
        slots = r2t[int(req_rows[t]), pos[ok]].long()
        for h in range(HQ):
            g_ = h // (HQ // H)
            s = (kd[slots, g_] @ q[t, h].float()) * scale
            p = torch.softmax(s, dim=0)
            out[t, h] = p @ vd_[slots, g_]
    return out


def _run(vdk, q, kb, vb, r2t, req_rows, seq, idx, scale=0.125, **kw):
    return vdk.qsa_verify_int8_direct(q, kb, vb, r2t, req_rows, idx, seq, scale, _ki().geometry(H, D), **kw)


def _close(got, want, dtype, what=""):
    ref_max = float(want.abs().max()) or 1.0
    err = float((got.float() - want.float()).abs().max())
    assert err <= TOL_REL_MAX[dtype] * ref_max + 1e-6, f"{what}: max abs error {err:.3g} vs {TOL_REL_MAX[dtype]:g} x {ref_max:.3g}"


# ------------------------------------------------------------------------------------------------------------------------------ (1) kernel
@pytest.mark.parametrize("split", ["1", "2", "3", "5"])
def test_kernel_matches_the_fp32_reference_for_every_split(vdk, monkeypatch, split):
    monkeypatch.setenv("FLLIPER_QSA_VERIFY_DIRECT_SPLIT", split)
    kb, vb, r2t, req_rows, seq, idx, q = _case()
    out = _run(vdk, q, kb, vb, r2t, req_rows, seq, idx)
    assert out.shape == q.shape and out.dtype == q.dtype
    _close(out, _reference(q, kb, vb, r2t, req_rows, seq, idx, 0.125), q.dtype, f"split {split}")
    launched_split = list(vd._LAUNCHED.values())[-1][1]
    assert launched_split == min(int(split), -(-150 // 16)) or launched_split < int(split)  # lanes per split are whole tiles: 5 splits of 150 -> 5 x 32 lanes


def test_the_splits_agree_with_the_single_pass(vdk, monkeypatch):
    """The merge is the same softmax: 1 split vs 4 differ by the fp32 summation order only (~1e-6 relative), nothing at the dtype's rounding."""
    kb, vb, r2t, req_rows, seq, idx, q = _case(seed=3)
    outs = []
    for split in ("1", "4"):
        monkeypatch.setenv("FLLIPER_QSA_VERIFY_DIRECT_SPLIT", split)
        outs.append(_run(vdk, q, kb, vb, r2t, req_rows, seq, idx).float())
    assert float((outs[0] - outs[1]).abs().max()) <= 2e-3 * float(outs[0].abs().max())


def test_holes_future_positions_short_rows_and_a_row_without_keys(vdk, monkeypatch):
    monkeypatch.setenv("FLLIPER_QSA_VERIFY_DIRECT_SPLIT", "3")
    kb, vb, r2t, req_rows, seq, idx, q = _case(rows=6, topk=96, lens=[300, 40, 5, 300, 17, 300], n_valid=[96, 40, 5, 0, 17, 60], seed=5)
    idx[0, 10] = -1                      # a hole in the middle of a row: the lane is ignored, the later lanes still count
    idx[1, 3] = 250                      # a position past the row's own length (40): ignored
    idx[5, 70:75] = 9999                 # lanes past the valid prefix holding garbage positions beyond the length
    out = _run(vdk, q, kb, vb, r2t, req_rows, seq, idx)
    _close(out, _reference(q, kb, vb, r2t, req_rows, seq, idx, 0.125), q.dtype, "edge rows")
    assert float(out[3].abs().max()) == 0.0, "a row without keys gives 0 (the rows kernel's answer), never NaN"
    assert bool(torch.isfinite(out.float()).all())


def test_a_masked_lane_never_reads_the_pool_poison(vdk, monkeypatch):
    """Rows the top-k does not name hold NaN-scale poison (0x7F codes, NaN fp16 scale): they must never reach the output."""
    monkeypatch.setenv("FLLIPER_QSA_VERIFY_DIRECT_SPLIT", "2")
    kb, vb, r2t, req_rows, seq, idx, q = _case(rows=3, topk=64, ctx=200, n_valid=[64, 30, 64], seed=7)
    keep = torch.zeros(kb.shape[0], dtype=torch.bool)
    for t in range(3):
        keep[r2t[int(req_rows[t]), idx[t][idx[t] >= 0].long()].long()] = True
    kp, vp = kb.clone(), vb.clone()
    kp[~keep] = 0x7F
    vp[~keep] = 0x7F
    out = _run(vdk, q, kp, vp, r2t, req_rows, seq, idx)
    assert bool(torch.isfinite(out.float()).all())
    _close(out, _reference(q, kb, vb, r2t, req_rows, seq, idx, 0.125), q.dtype, "poisoned pool")
    assert int(keep.sum()) < kb.shape[0] // 4  # the poison covers most of the pool


# bf16 is the card's query dtype but not the interpreter's (its numpy tl.dot has no bf16: the rows kernel's own bf16 launch dies there, this kernel returns garbage
# there); the kernel is dtype generic, every numeric test above runs in fp16 and the bf16 form is compiled for sm_120 below (_COMPILE: bf16 query).


# ------------------------------------------------------------------------------------------------------------------------ (2)+(3) wiring
def _ref_decode(query, kv_cache, workspace_buffer, block_tables, seq_lens, max_seq_len, bmm1_scale=1.0, bmm2_scale=1.0, calls=None, **kw):
    """Stands in for xqa over the bf16 pack: fp32 attention over the packed pages of each query row."""
    if calls is not None:
        calls.append(kv_cache[0].dtype)
    kc, vc = kv_cache
    T, Hq, Dd = query.shape
    Hkv = kc.shape[1]
    q = query.float()
    out = torch.zeros(T, Hq, Dd)
    for t in range(T):
        n = int(seq_lens[t])
        pages = block_tables[t]
        k = torch.cat([kc[int(p)].float() for p in pages], dim=1)[:, :n]
        v = torch.cat([vc[int(p)].float() for p in pages], dim=1)[:, :n]
        for h in range(Hq):
            g_ = h // (Hq // Hkv)
            s = (q[t, h] @ k[g_].T) * float(bmm1_scale)
            out[t, h] = torch.softmax(s, dim=-1) @ v[g_] * float(bmm2_scale)
    return out.to(query.dtype)


def _backend(r2t, geo):
    be = object.__new__(qb.QwenSparseAttnBackend)
    be._cuda_graph_max_tokens = 0
    be.req_to_token_pool = types.SimpleNamespace(req_to_token=r2t)
    be.req_to_token = r2t
    be._fa2_scratch = {}
    be._trtllm_sparse_tables = {}
    be._trtllm_workspace = None
    be.token_to_kv_pool = None
    be._kv_int8_geometry = lambda pool=None: geo
    return be


def _forward(be, q, kb, vb, seq, idx, req_rows, decode):
    md = types.SimpleNamespace(sequence_lengths=seq, is_cuda_graph=False, row_req_pool_indices=req_rows, fa2_valid_counts=None)
    fb = types.SimpleNamespace(req_pool_indices=req_rows)
    layer = types.SimpleNamespace(scaling=0.125, layer_id=0)
    return be._forward_trtllm_sparse(q, kb, vb, layer, fb, md, idx, decode)


def test_direct_path_equals_the_pack_path_it_replaces_within_the_named_tolerance(vdk, monkeypatch):
    kb, vb, r2t, req_rows, seq, idx, q = _case(rows=4, topk=150, seed=11)
    geo = _ki().geometry(H, D)
    calls_on, calls_off = [], []
    be = _backend(r2t, geo)
    on = _forward(be, q, kb, vb, seq, idx, req_rows, lambda **kw: _ref_decode(calls=calls_on, **kw))
    assert calls_on == [], "switch ON: the xqa decode is never called"
    assert be._fa2_scratch == {} and be._trtllm_workspace is None, "switch ON: no pack scratch, no xqa workspace"
    monkeypatch.setenv("FLLIPER_QSA_VERIFY_INT8_DIRECT", "0")
    be2 = _backend(r2t, geo)
    be2._trtllm_workspace = torch.zeros(16, dtype=torch.uint8)
    off = _forward(be2, q, kb, vb, seq, idx, req_rows, lambda **kw: _ref_decode(calls=calls_off, **kw))
    assert calls_off == [q.dtype], "switch OFF: the pack + decode path as before (bf16/16-bit pack)"
    assert len(be2._fa2_scratch) == 1
    assert on.shape == off.shape == (4, HQ * D)
    _close(on, off, q.dtype, "direct vs pack+decode")


def test_fp8_and_16bit_pools_never_take_the_direct_path(vdk):
    kb, vb, r2t, req_rows, seq, idx, q = _case(rows=2, topk=64)
    be = _backend(r2t, None)  # no int8 geometry: the pool is not the int8 cell
    be._trtllm_workspace = torch.zeros(16, dtype=torch.uint8)
    k_pool = torch.randn(1024, H, D).to(torch.float16)
    calls = []
    _forward(be, q, k_pool, k_pool.clone(), seq, idx, req_rows, lambda **kw: _ref_decode(calls=calls, **kw))
    assert calls == [q.dtype]
    assert vd._LAUNCHED == {}


# ---------------------------------------------------------------------------------------------------------------------------- (4) streamed
def test_the_arena_through_the_residency_map_matches_the_resident_pool(vdk, monkeypatch):
    monkeypatch.setenv("FLLIPER_QSA_VERIFY_DIRECT_SPLIT", "2")
    CPB, shift = 4, 2
    kb, vb, r2t, req_rows, seq, idx, q = _case(rows=3, topk=48, ctx=120, pool_rows=512, n_valid=[48, 30, 48], seed=13)
    blocks = sorted({int(r2t[int(req_rows[t]), int(p)]) // CPB for t in range(3) for p in idx[t].tolist() if 0 <= p < int(seq[t])})
    n_slots = len(blocks) + 3
    pt = torch.full((kb.shape[0] // CPB,), -1, dtype=torch.int32)
    ak = torch.full((n_slots * CPB, 1, kb.shape[-1]), 0x7F, dtype=torch.uint8)  # poison everywhere but the resident blocks
    av = ak.clone()
    for sl, b in zip(torch.randperm(n_slots).tolist(), blocks):
        pt[b] = sl
        ak[sl * CPB:(sl + 1) * CPB] = kb[b * CPB:(b + 1) * CPB]
        av[sl * CPB:(sl + 1) * CPB] = vb[b * CPB:(b + 1) * CPB]
    resident = _run(vdk, q, kb, vb, r2t, req_rows, seq, idx)
    streamed = _run(vdk, q, ak, av, r2t, req_rows, seq, idx, page_table=pt, page_shift=shift)
    _close(streamed, resident, q.dtype, "arena vs resident")  # same lanes and arithmetic: a tolerance, no bit criterion
    _close(streamed, _reference(q, kb, vb, r2t, req_rows, seq, idx, 0.125), q.dtype, "arena vs fp32 reference")
    with pytest.raises(ValueError, match="residency map needs its block shift"):
        _run(vdk, q, ak, av, r2t, req_rows, seq, idx, page_table=pt, page_shift=0)
    # one block loses its page: its lanes contribute nothing (== the top-k without them), the poison never reaches the output
    lost = blocks[len(blocks) // 2]
    pt2 = pt.clone()
    pt2[lost] = -1
    got = _run(vdk, q, ak, av, r2t, req_rows, seq, idx, page_table=pt2, page_shift=shift)
    kept = torch.full_like(idx, -1)
    for t in range(3):
        keep = [p for p in idx[t].tolist() if not (0 <= p < int(seq[t]) and int(r2t[int(req_rows[t]), p]) // CPB == lost)]
        kept[t, : len(keep)] = torch.tensor(keep, dtype=torch.int32)
    assert bool(torch.isfinite(got.float()).all())
    _close(got, _reference(q, kb, vb, r2t, req_rows, seq, kept, 0.125), q.dtype, "lost block")


# -------------------------------------------------------------------------------------------------------------------------- (5) geometry
def test_split_per_row_count_fills_the_card_and_the_scratch_has_a_row_free_bound(vdk):
    sms, hkv, topk, bn = 170, 2, 2051, 32
    rows_splits = {r: vd.resolve_split(r, hkv, topk, bn, sms) for r in (8, 16, 24, 32, 40, 48, 64, 96, 256)}
    # bs1..bs6 verify rows 8..48: ~3 CTAs per SM inside ONE wave (floor), capped at 16 splits; beyond the CTA bound a single pass
    assert rows_splits == {8: 16, 16: 15, 24: 10, 32: 7, 40: 6, 48: 5, 64: 3, 96: 2, 256: 1}, rows_splits
    for r in (16, 24, 32, 40, 48):
        ctas = r * hkv * rows_splits[r]
        assert 0.85 * 3 * sms <= ctas <= 3 * sms, (r, ctas)   # one wave of 3 resident CTAs per SM, nearly full
    assert 8 * hkv * rows_splits[8] == 256                       # bs1: capped by the 16-split limit (160 lanes per CTA), not by the card
    bound = vd.max_slabs(hkv, topk, bn, sms)
    assert bound >= max(r * s for r, s in rows_splits.items() if s > 1)  # a single pass needs no partials
    mib = bound * 24 * (256 + 1) * 4 / 2**20  # q heads 24, head dim 256 (the card's geometry)
    # the xqa pack scratch the int8 cell books in the kv post is 132 MiB (formhp_kvint8.xqa_pack_extra_bytes): the partials stay far inside it
    assert mib < 24, mib
    assert vd.resolve_split(48, hkv, 100, bn, sms) == 4  # never a split with less than one tile of lanes


def test_the_scratch_never_grows_with_the_row_count(vdk, monkeypatch):
    """A captured graph bakes the scratch address: every row count after the first reuses the same buffers (no allocation inside a capture)."""
    kb, vb, r2t, req_rows, seq, idx, q = _case(rows=2, topk=64)
    _run(vdk, q, kb, vb, r2t, req_rows, seq, idx)
    first = {k: (v[0].data_ptr(), v[0].shape) for k, v in vd._SCRATCH.items()}
    for rows in (3, 4, 6, 2):
        kb, vb, r2t, req_rows, seq, idx, q = _case(rows=rows, topk=64, seed=rows)
        _run(vdk, q, kb, vb, r2t, req_rows, seq, idx)
    now = {k: (v[0].data_ptr(), v[0].shape) for k, v in vd._SCRATCH.items()}
    assert now == first or all(k in now for k in first)  # same key -> same buffer
    for k in first:
        assert now[k] == first[k]


_COMPILE = textwrap.dedent(
    """
    import os
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ.pop("TRITON_INTERPRET", None)
    os.environ["FLLIPER_FORMHP"] = "1"
    os.environ["FLLIPER_FORMHP_KV_FORMAT"] = "int8_g64"
    import torch
    from flliper.test.triton_compile_check import capture, compile_all
    from flliper.srt.layers.attention.qsa import verify_direct as vd
    from flliper.srt import formhp_kvint8 as ki
    Hkv, Dd, Hq, topk = 2, 256, 24, 2051
    geo = ki.geometry(Hkv, Dd)
    kb = torch.zeros(4096, 1, geo.row_bytes, dtype=torch.uint8)
    r2t = torch.zeros(4, 4096, dtype=torch.int32)
    sm = []
    res = []
    for cfg in ("auto", "64,8,2"):
        os.environ["FLLIPER_QSA_VERIFY_DIRECT_CFG"] = cfg
        with capture(vd, "_verify_int8_split_fwd") as r1, capture(vd, "_verify_merge") as r2:
            for rows in (8, 24, 48, 300):   # bs1 / bs3 / bs6 verify rows, and a row count past the CTA bound (single pass)
                q = torch.zeros(rows, Hq, Dd, dtype=torch.bfloat16)
                vd.qsa_verify_int8_direct(q, kb, kb, r2t, torch.zeros(rows, dtype=torch.int32), torch.zeros(rows, topk, dtype=torch.int32),
                                          torch.full((rows,), 4096, dtype=torch.int32), 0.0625, geo)
            # the streamed pool's form: the residency map in the loop (PAGE_SHIFT 2)
            rows = 8
            q = torch.zeros(rows, Hq, Dd, dtype=torch.bfloat16)
            vd.qsa_verify_int8_direct(q, kb, kb, r2t, torch.zeros(rows, dtype=torch.int32), torch.zeros(rows, topk, dtype=torch.int32),
                                      torch.full((rows,), 4096, dtype=torch.int32), 0.0625, geo, page_table=torch.zeros(1024, dtype=torch.int32), page_shift=2)
        shared = []
        out = compile_all(r1 + r2, cc=120, shared_out=shared)
        res.append((cfg, len(r1), len(r2), [e for _l, e in out if e is not None][:2], max(s for _l, s in shared) if shared else -1))
    print("RES", res)
    """
)


def test_kernels_compile_for_sm120_from_the_real_wrapper_inside_the_shared_memory():
    import ast as _ast

    env = {k: v for k, v in os.environ.items() if k != "TRITON_INTERPRET"}
    env.update(CUDA_VISIBLE_DEVICES="", PYTHONPATH=_PY)
    p = subprocess.run([sys.executable, "-c", _COMPILE], env=env, capture_output=True, text=True, timeout=1800)
    out = [l for l in p.stdout.splitlines() if l.startswith("RES ")]
    assert out, p.stdout[-2000:] + p.stderr[-3000:]
    res = _ast.literal_eval(out[0][4:])
    auto = res[0]
    assert auto[3] == [], auto[3]
    assert auto[1] == 5 and auto[2] == 4, auto  # five launches (four row counts + the streamed form), the merge only where there are splits
    assert 0 < auto[4] <= 101376, f"the default tile needs {auto[4]} B of shared memory (sm_120 limit 101376)"
    # the 64-lane / 8-warp tile (the rows kernel's) at 2 stages: compiles too (the launcher lowers the stages by its own estimate when a card says no)
    assert res[1][3] == [], res[1][3]


# ---------------------------------------------------------------------------------------------------------------------- (6) instruments
def test_on_line_once_and_a_graph_line_per_row_count(vdk, monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger=vd.logger.name)
    for rows in (2, 3, 2):
        kb, vb, r2t, req_rows, seq, idx, q = _case(rows=rows, topk=48, seed=rows)
        _run(vdk, q, kb, vb, r2t, req_rows, seq, idx)
    text = "\n".join(r.getMessage() for r in caplog.records)
    assert text.count("FORMHP-QSA-VERIFY-DIRECT ON ") == 1
    assert "switch=FLLIPER_QSA_VERIFY_INT8_DIRECT=1" in text and "FEATURE-EFFECT qsa-verify-direct" in text
    assert len(re.findall(r"FORMHP-QSA-VERIFY-DIRECT-GRAPH rows=(\d+)", text)) == 2  # rows 2 and 3, the repeat is not logged again
    assert "rows=2 kv_heads=2 split=" in text and "rows=3 kv_heads=2 split=" in text


def test_feature_effect_is_fed_by_the_denseclock_fine_attn_piece(vdk, monkeypatch):
    from flliper.srt import feature_effect as fe
    from flliper.srt import formhp_denseclock as dc

    monkeypatch.setenv("FLLIPER_FEATURE_EFFECT", "1")
    kb, vb, r2t, req_rows, seq, idx, q = _case(rows=2, topk=48)
    _run(vdk, q, kb, vb, r2t, req_rows, seq, idx)  # the direct kernel launched in this process
    recs = [{"~attn_block.attn": [24.0, 26.0, 25.0], "~attn_block.qkv": [90.0], "~attn_block.gate": [3.0], "attn_total": [100.0], "attn_dense": [80.0]}]
    # the real FINE formatter calls the hook
    line = dc.format_fine_line(0, recs)
    assert line is not None and "attn_block.attn_us=" in line
    feat = getattr(fe, "_FEATURES", {}).get(vd.NAME)
    assert feat is not None, "FEATURE-EFFECT qsa-verify-direct is registered by the first FINE line"
    assert feat.samples.get("metric") == [25.0]
    assert feat.hyp.target == 30.0 and feat.hyp.metric.startswith("attn_us")
    # nothing launched in this process (switch off / rank without the int8 cell) -> no feature, no noise
    vd.reset_for_tests()
    getattr(fe, "_FEATURES", {}).pop(vd.NAME, None)
    dc.format_fine_line(0, recs)
    assert vd.NAME not in getattr(fe, "_FEATURES", {})


def test_the_denseclock_attn_mark_still_brackets_the_attention_call():
    """DENSECLOCK keeps measuring the path: ``~attn`` follows the attention call in the decoder layer, kernel-agnostic."""
    src = (SRT / "models" / "qwen4_exp.py").read_text()
    m = re.search(r"attn_output = self\.attn\(q, k, v, forward_batch, \*\*attention_kwargs\)\n\s+dense_mark\(\"~attn\"\)", src)
    assert m, "dense_mark('~attn') must directly follow the attention call"
    assert 'dense_mark("~attn")' not in (SRT / "layers" / "attention" / "qsa" / "verify_direct.py").read_text()


def test_the_denseclock_fine_formatter_calls_the_hook():
    src = inspect.getsource(__import__("flliper.srt.formhp_denseclock", fromlist=["x"]).format_fine_line)
    assert "verify_direct" in src and "observe_fine" in src


_HOST_READS = (".item(", ".cpu(", ".tolist(", "synchronize(", ".numpy(", "torch.cuda.Event", "torch.nonzero", "cudaMemcpy", "time.sleep")


def _host_reads(source: str):
    return [tok for tok in _HOST_READS if tok in source]


def _hot_sources():
    return {
        "launcher": inspect.getsource(vd.qsa_verify_int8_direct) + inspect.getsource(vd._launch) + inspect.getsource(vd.resolve_split),
        "backend": inspect.getsource(qb.QwenSparseAttnBackend._forward_verify_int8_direct),
    }


def test_no_host_read_or_sync_in_the_launch_path_and_the_scan_catches_a_mutant():
    for name, src in _hot_sources().items():
        assert _host_reads(src) == [], (name, _host_reads(src))
    mutant = _hot_sources()["launcher"].replace("rows = q.shape", "rows = int(q.sum().item()) if False else q.shape", 1)
    mutant += "\n    n = counts.item()\n"  # a host read in the launch path
    assert _host_reads(mutant) == [".item("], "the scan must turn red on a mutant that reads the device"


def test_switches_are_registered_default_on():
    from flliper.srt.environ import envs

    assert envs.FLLIPER_QSA_VERIFY_INT8_DIRECT.default is True or envs.FLLIPER_QSA_VERIFY_INT8_DIRECT.get() is True
    assert str(envs.FLLIPER_QSA_VERIFY_DIRECT_SPLIT.get()) == "auto" and str(envs.FLLIPER_QSA_VERIFY_DIRECT_CFG.get()) == "auto"
    assert vd.resolve_cfg() == vd.DEFAULT_CFG


def test_cfg_and_split_switch_validation(monkeypatch):
    monkeypatch.setenv("FLLIPER_QSA_VERIFY_DIRECT_CFG", "48,4,2")
    with pytest.raises(ValueError, match="power of two"):
        vd.resolve_cfg()
    monkeypatch.setenv("FLLIPER_QSA_VERIFY_DIRECT_CFG", "nonsense")
    with pytest.raises(ValueError, match="want 'auto'"):
        vd.resolve_cfg()
    monkeypatch.setenv("FLLIPER_QSA_VERIFY_DIRECT_SPLIT", "0")
    with pytest.raises(ValueError, match=">= 1"):
        vd.resolve_split(8, 2, 2051, 32, 170)


def test_the_kv_post_books_the_partial_scratch_instead_of_the_pack_while_the_direct_verify_is_on(vdk, monkeypatch):
    """The planner books what the path allocates: ON -> the split-KV partials (~6 MiB at 24 q heads), OFF -> the bf16 pack's 132 MiB; q heads unknown -> the pack's
    bound (conservative); fp8 cell / non-QSA model -> 0 as before."""
    import dataclasses

    from flliper.srt.formhp_model_geometry import SEED
    from flliper.srt.formhp_plan import FormHPPosts

    geo = dataclasses.replace(SEED, attn_layers=12, kv_heads=2, head_dim=256, indexer_kv_heads=1, indexer_head_dim=128, kind="geometry",
                              index_budget=2048, index_ratio=4, q_heads=24)
    pack = 138412032  # 132 MiB, formhp_kvint8.xqa_pack_extra_bytes(2, 256)
    booked = geo.kv_int8_pack_scratch_bytes()
    assert booked == vd.partial_scratch_bytes(24, 256, 2, 2051, vd.PLAN_BOOK_SMS) and 0 < booked < 16 * 2**20, booked
    assert FormHPPosts.measured_formb(0.27, geometry=geo).kv_int8_pack_bytes == booked  # the kv post carries it
    monkeypatch.setenv("FLLIPER_QSA_VERIFY_INT8_DIRECT", "0")
    assert geo.kv_int8_pack_scratch_bytes() == pack
    monkeypatch.setenv("FLLIPER_QSA_VERIFY_INT8_DIRECT", "1")
    assert dataclasses.replace(geo, q_heads=0).kv_int8_pack_scratch_bytes() == pack
    assert dataclasses.replace(geo, indexer_kv_heads=0).kv_int8_pack_scratch_bytes() == 0
    monkeypatch.setenv("FLLIPER_FORMHP_KV_FORMAT", "fp8_e4m3")
    assert geo.kv_int8_pack_scratch_bytes() == 0
    # the booking covers the allocation: the scratch the launcher makes for the largest asked row count never exceeds it
    monkeypatch.setenv("FLLIPER_FORMHP_KV_FORMAT", "int8_g64")
    assert vd.max_slabs(2, 2051, 32, vd.sm_count("cuda:0")) * 24 * (256 + 1) * 4 <= geo.kv_int8_pack_scratch_bytes()


def test_the_plan_booking_is_the_same_on_every_rank(monkeypatch):
    """formhp-p2a-plansms-1107: the plan's partial-scratch post never reads this process's cuda:0 (5090 rank 170 SMs vs 3080 rank 68 SMs made two
    tier maps and killed Boot A in boot_agreement); it books at PLAN_BOOK_SMS, which bounds every card's real count."""
    import inspect
    from flliper.srt import formhp_model_geometry as mg

    src = inspect.getsource(mg)
    assert "_vd.PLAN_BOOK_SMS)" in src
    monkeypatch.setattr(vd, "sm_count", lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("plan read cuda:0")))
    a = vd.partial_scratch_bytes(24, 256, 2, 2051, vd.PLAN_BOOK_SMS)
    assert a == vd.partial_scratch_bytes(24, 256, 2, 2051, vd.PLAN_BOOK_SMS) and a > 0
    assert vd.partial_scratch_bytes(24, 256, 2, 2051, 170) <= a and vd.partial_scratch_bytes(24, 256, 2, 2051, 68) <= a
