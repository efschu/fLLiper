# SPDX-License-Identifier: Apache-2.0
"""Driver of test_formhp_kvstream_e2e_1102.py (run in a subprocess with TRITON_INTERPRET=1, CUDA_VISIBLE_DEVICES=).

The REAL backend code paths (QwenSparseAttnBackend.forward_decode / _forward_extend_impl, the real HybridLinearKVPool get/set methods with the
global -> local QSA layer map, the real MHATokenToKVPool and the real streamed subclass over the host simulation of the unmodified CUDA kernels),
one RESIDENT pool and one STREAMED pool fed the same K/V and the same top-k, and the attention OUTPUT compared. ``q`` reports ``is_cuda`` so the
device branches (rows kernel, resolve, staged prefix extend) run under the Triton interpreter, exactly as they route on the card.

A scenario with ``"int8": true`` (formhp-kvint8-1102 composed with the streaming, review 14) runs BOTH pools over the packed int8 cell (head_num 1 x
head_dim row_bytes, uint8; the real MHATokenToKVPoolInt8 and its streamed subclass): same K/V through the same quantising writer, the reference is the float64
attention over the DEQUANTISED resident bytes. The streamed host copy of the unwritten rows holds a poison (``"poison": "random"`` = random bytes, else 0x7F =
code 127 with an fp16 NaN scale) that the resident zeros do not.

Prints one line ``RES {json}`` per scenario: max abs difference streamed vs resident and both against a float64 torch reference."""

from __future__ import annotations

import dataclasses
import json
import os
import random
import sys
import traceback
import types

import torch

from flliper.srt import formhp_kvstream as ks
from flliper.srt.layers.attention import qwen_sparse_attn_backend as be
from flliper.srt.layers.attention.qsa import phase_kernels as pk
from flliper.srt.layers.attention.qsa import sparse_attn as sa
from flliper.srt.layers.attention.qsa.kernel import torch_expand_qsa_block_indices
from flliper.srt.mem_cache.memory_pool import HybridLinearKVPool, MHATokenToKVPool

# the launch tables need a CUDA device name; the interpreter does not care
sa._get_rows_config = lambda total_q: (16, 4, 1)
sa._get_best_config = lambda total_q: (16, 4, 1)
sa._get_prefill_config = lambda total_q: (16, 4, 1)

FP8 = torch.float8_e4m3fn
QDT = torch.float16
POISON = 0x7F  # fp8 e4m3fn NaN code
GLOBAL_IDS = (3, 7)  # QSA attention layers inside a GDN model: global 3 / 7 -> the full pool's local 0 / 1

# which code paths ran (per backend object): the proof that the streamed side took its own route
PATHS = {}
_RING_CAP0 = ks.RING_CAP
_ORIG_RESOLVE_TRTLLM = be._resolve_trtllm_sparse_decode
_ORIG_FP8_WANTED = be._xqa_fp8_pack_wanted
_ORIG_FP8_SELFTEST = be.QwenSparseAttnBackend._xqa_fp8_selftest


def _count(name, fn):
    def w(self, *a, **k):
        key = (id(self), name)
        PATHS[key] = PATHS.get(key, 0) + 1
        return fn(self, *a, **k)

    return w


for _n in ("_forward_streamed_prefix_extend", "_attend_rows", "_forward_paged_attention", "_forward_trtllm_sparse", "_kvs_resolve_for_pack"):
    if hasattr(be.QwenSparseAttnBackend, _n):  # _kvs_resolve_for_pack exists only with formhp-xqastream-1102
        setattr(be.QwenSparseAttnBackend, _n, _count(_n, getattr(be.QwenSparseAttnBackend, _n)))

# formhp-xqastream-1102: the xqa route on CPU. The REAL pack (_trtllm_sparse_pack_decode -> _compact_kv, Triton interpreter) runs on both sides; only
# FlashInfer's trtllm/xqa decode -- a CUDA kernel -- is replaced by a torch stand-in (as in test_qsa_phase_kernels_1029): one request per query row
# over its packed pages, fp32 softmax. The stand-in also keeps the packed pages it was handed, so the driver compares the PACK bytes of the two sides.
PACKS = []


def xqa_standin(query, kv_cache, workspace_buffer, block_tables, seq_lens, max_seq_len, bmm1_scale=1.0, bmm2_scale=1.0, **kw):
    kc, vc = kv_cache
    T, Hq, D = query.shape
    Hkv = kc.shape[1]
    used = int(block_tables[:T].max()) + 1 if T else 0
    PACKS.append((plain(kc[:used]).clone(), plain(vc[:used]).clone(), plain(seq_lens[:T]).clone()))
    q = plain(query).float()
    out = torch.zeros(T, Hq, D)
    for t in range(T):
        n = int(seq_lens[t])
        if n <= 0:
            continue
        k = torch.cat([plain(kc[int(p)]).float() for p in block_tables[t]], dim=1)[:, :n]
        v = torch.cat([plain(vc[int(p)]).float() for p in block_tables[t]], dim=1)[:, :n]
        for h in range(Hq):
            gi = h // (Hq // Hkv)
            p = torch.softmax((q[t, h] @ k[gi].T) * float(bmm1_scale), dim=-1)
            out[t, h] = p @ v[gi]
    return out.to(query.dtype)


def _bytes(t):
    return t.contiguous().view(torch.uint8) if t.dtype != torch.uint8 else t
_orig_ck = sa.sparse_gqa_fwd_interface_triton_ck


def _ck(*a, **k):
    PATHS[("ck",)] = PATHS.get(("ck",), 0) + 1
    return _orig_ck(*a, **k)


be.sparse_gqa_fwd_interface_triton_ck = _ck


class CudaLike(torch.Tensor):
    """A CPU tensor that answers ``is_cuda`` like a card tensor, so the backend takes its device branches (the Triton interpreter runs them)."""

    @property
    def is_cuda(self):  # noqa: D401
        return True


def cl(t):
    return t.as_subclass(CudaLike)


def plain(t):
    return t.as_subclass(torch.Tensor) if isinstance(t, torch.Tensor) else t


class Hybrid:
    """The real HybridLinearKVPool accessors over a full pool (global id -> local slot), without the mamba side."""

    _p_layer_split_kv = None
    use_mla = False
    layer_transfer_counter = None
    _transfer_full_attention_id = HybridLinearKVPool._transfer_full_attention_id
    _wait_for_layer = HybridLinearKVPool._wait_for_layer
    get_key_buffer = HybridLinearKVPool.get_key_buffer
    get_value_buffer = HybridLinearKVPool.get_value_buffer
    get_kv_buffer = HybridLinearKVPool.get_kv_buffer
    set_kv_buffer = HybridLinearKVPool.set_kv_buffer

    def __init__(self, full):
        self.full_kv_pool = full
        self.full_attention_layer_id_mapping = {g: i for i, g in enumerate(GLOBAL_IDS)}


class Mode:
    def __init__(self, name):
        self.name = name

    def is_target_verify(self):
        return self.name == "verify"

    def is_draft_extend_v2(self):
        return False


def make_backend(pool, r2t, plan):
    b = object.__new__(be.QwenSparseAttnBackend)
    b.token_to_kv_pool = pool
    b.req_to_token = r2t
    b.req_to_token_pool = types.SimpleNamespace(req_to_token=r2t)
    b.dcp_size = 1
    b.dcp_rank = 0
    b.form_a_dcp = None
    b.uneven_dcp_weighted = False
    b._phase_plan = plan
    b.forward_metadata = None
    b.is_draft_worker = False
    b.compress_ratio = 4
    # the xqa route's scratch / tables / workspace (QwenSparseAttnBackend.__init__ sets them on the card)
    b._fa2_scratch, b._trtllm_sparse_tables = {}, {}
    b._trtllm_workspace = torch.zeros(16, dtype=torch.uint8)
    b._cuda_graph_max_tokens = 64
    return b


def layer_obj(gid, hq, d):
    return types.SimpleNamespace(layer_id=gid, tp_q_head_num=hq, tp_k_head_num=2, tp_v_head_num=2, head_dim=d, scaling=d**-0.5)


def reference(q, kpool, vpool, slots, scale):
    """float64 torch reference over the RESIDENT pool's fp8 bytes (rows = physical slots, -1 = none)."""
    kf, vf = kpool.float().double(), vpool.float().double()
    T, H, D = q.shape
    hkv = kf.shape[1]
    g = H // hkv
    out = torch.zeros(T, H, D, dtype=torch.float64)
    for t in range(T):
        r = slots[t]
        r = r[r >= 0].long()
        if r.numel() == 0:
            continue
        for h in range(H):
            kk = kf[r, h // g]
            vv = vf[r, h // g]
            s = (kk @ q[t, h].double()) * scale
            p = torch.softmax(s, 0)
            out[t, h] = p @ vv
    return out


def topk_for(pos, seq_len, rng, token_topk, ratio=4, density=0.6):
    """One query row's top-k shaped like the indexer's: a random subset of the visible compressed blocks expanded, the tail, valid-first."""
    block_topk = (token_topk + ratio - 1) // ratio
    vis_blocks = (pos + 1) // ratio
    cand = list(range(vis_blocks))
    rng.shuffle(cand)
    pick = cand[: min(block_topk, max(1, int(len(cand) * density)) if cand else 0)]
    bi = torch.full((1, block_topk), -1, dtype=torch.int32)
    if pick:
        bi[0, : len(pick)] = torch.tensor(pick, dtype=torch.int32)
    return torch_expand_qsa_block_indices(bi, torch.tensor([pos]), torch.tensor([seq_len]), ratio, token_topk)[0]


def run_pack_unit(cfg):
    """formhp-xqastream-1102: the xqa pack itself (qwen_sparse_kv_extraction_compact_triton, page-aligned zero-filled layout) reading a streamed layer's
    ARENA through its residency map (page_table) against the same pack over the RESIDENT pool -- f16 dequant and the fp8 byte copy (RAW). A lane whose
    block is not resident (page_table -1: an overflow the sizing rules out) must give a ZERO row, never the poisoned arena bytes of a free slot."""
    torch.manual_seed(cfg.get("seed", 11))
    rng = random.Random(cfg.get("seed", 11))
    HKV, D, CPB = 2, cfg.get("d", 64), ks.CELLS_PER_BLOCK
    i8 = bool(cfg.get("int8"))
    if i8:
        from flliper.srt import formhp_kvint8 as ki

        geo8 = ki.geometry(HKV, D)  # the packed int8 cell: [codes | fp16 scales] per row, head_num 1 x head_dim row_bytes
    R = cfg.get("pool_rows", 4096)
    n_slots = cfg.get("slots", 1024)
    T, K, page = cfg.get("rows", 6), cfg.get("topk", 127), be._TRTLLM_SPARSE_PAGE_SIZE
    if i8:
        pool_k = ki.pack_rows((torch.randn(R, HKV, D) * 1.5).to(QDT), HKV, D).reshape(R, 1, geo8.row_bytes)
        pool_v = ki.pack_rows(torch.randn(R, HKV, D).to(QDT), HKV, D).reshape(R, 1, geo8.row_bytes)
    else:
        pool_k = (torch.randn(R, HKV, D) * 1.5).to(FP8)
        pool_v = torch.randn(R, HKV, D).to(FP8)
    C = 1024
    r2t = torch.randperm(R - CPB)[: 2 * C].reshape(2, C).to(torch.int32) + CPB  # rows of two requests; block 0 (padding) unused
    req = torch.tensor([i % 2 for i in range(T)], dtype=torch.int32)
    lens = torch.tensor([rng.randint(K // 2, C) for _ in range(T)], dtype=torch.int32)
    idx = torch.full((T, K), -1, dtype=torch.int32)
    for t in range(T):
        n = min(int(lens[t]), K - 3)
        idx[t, :n] = torch.tensor(sorted(rng.sample(range(int(lens[t])), n)), dtype=torch.int32)
        idx[t, n] = int(lens[t]) + 5  # a position past the length (the host/device gap): masked by the length on both sides
    lens_t = lens
    # residency: every block the selection names gets a slot (shuffled), the arena holds the host bytes there, every other arena row is POISON
    named = sorted({int(r2t[int(req[t]), int(p)]) // CPB for t in range(T) for p in idx[t].tolist() if 0 <= p < int(lens[t])})
    assert len(named) <= n_slots, (len(named), n_slots)
    slots = list(range(n_slots))
    rng.shuffle(slots)
    pt = torch.full((R // CPB,), -1, dtype=torch.int32)
    cell = (1, geo8.row_bytes) if i8 else (HKV, D)
    ar_k = torch.full((n_slots * CPB,) + cell, POISON, dtype=torch.uint8)
    ar_v = torch.full((n_slots * CPB,) + cell, POISON, dtype=torch.uint8)
    for b, sl in zip(named, slots):
        pt[b] = sl
        ar_k[sl * CPB : (sl + 1) * CPB] = pool_k[b * CPB : (b + 1) * CPB].view(torch.uint8)
        ar_v[sl * CPB : (sl + 1) * CPB] = pool_v[b * CPB : (b + 1) * CPB].view(torch.uint8)
    if not i8:
        ar_k, ar_v = ar_k.view(FP8), ar_v.view(FP8)
    pages_per_row = (K + page - 1) // page
    stride = pages_per_row * page
    cu = torch.arange(T + 1, dtype=torch.int32) * stride
    rep = {"name": cfg["name"], "named_blocks": len(named)}

    def pack(kb, vb, dt, page_table=None):
        ok_ = torch.full((T * stride, HKV, D), 7, dtype=torch.uint8).view(dt) if dt == FP8 else torch.full((T * stride, HKV, D), 7.0, dtype=dt)
        ov_ = ok_.clone()
        kw = {} if page_table is None else {"page_table": page_table, "page_shift": CPB.bit_length() - 1}
        if i8:
            kw["kv_int8"] = geo8
        sa.qwen_sparse_kv_extraction_compact_triton(kb, vb, r2t, req, idx, lens_t, cu, ok_, ov_, T, K, zero_fill_cols=stride, **kw)
        return ok_, ov_

    for tag, dt in (("f16", QDT),) if i8 else (("f16", QDT), ("raw", FP8)):  # the e4m3 byte copy has no int8 form
        rk, rv = pack(pool_k, pool_v, dt)
        sk, sv = pack(ar_k, ar_v, dt, page_table=pt)
        rep[f"pack_equal_{tag}"] = bool(torch.equal(_bytes(rk), _bytes(sk)) and torch.equal(_bytes(rv), _bytes(sv)))
    # one named block loses its slot: its lanes must come out as zero rows (the resident side has the bytes -- only those lanes may differ)
    lost = named[len(named) // 2]
    pt2 = pt.clone()
    pt2[lost] = -1
    rk, rv = pack(pool_k, pool_v, QDT)
    sk, sv = pack(ar_k, ar_v, QDT, page_table=pt2)
    lane_lost = torch.zeros(T * stride, dtype=torch.bool)
    for t in range(T):
        for j, p in enumerate(idx[t].tolist()):
            if 0 <= p < int(lens[t]) and int(r2t[int(req[t]), p]) // CPB == lost:
                lane_lost[t * stride + j] = True
    rep["lost_lanes"] = int(lane_lost.sum())
    rep["lost_zero"] = bool((sk[lane_lost] == 0).all() and (sv[lane_lost] == 0).all())
    rep["others_equal"] = bool(torch.equal(sk[~lane_lost], rk[~lane_lost]) and torch.equal(sv[~lane_lost], rv[~lane_lost]))
    rep["finite"] = bool(torch.isfinite(sk.float()).all() and torch.isfinite(sv.float()).all())
    # review 43: the top-k filter of the streamed xqa route -- identity while every block has a page; with the lost block exactly its lanes leave
    # (stable, -1 appended), so the valid count the pack derives from the positions shrinks by them
    from flliper.srt.layers.attention.qsa import rows_resolve as rr

    if not hasattr(rr, "qsa_topk_drop_unplaced"):
        rep["filter_identity"] = rep["filter_drops_lost"] = False
        return rep
    f0 = rr.qsa_topk_drop_unplaced(idx, lens_t, req, r2t, pt, CPB.bit_length() - 1)
    f1 = rr.qsa_topk_drop_unplaced(idx, lens_t, req, r2t, pt2, CPB.bit_length() - 1)
    want = torch.full_like(idx, -1)
    for t in range(T):
        keep = [p for p in idx[t].tolist() if not (0 <= p < int(lens[t]) and int(r2t[int(req[t]), p]) // CPB == lost)]
        want[t, : len(keep)] = torch.tensor(keep, dtype=torch.int32)
    rep["filter_identity"] = bool(torch.equal(f0, idx))
    rep["filter_drops_lost"] = bool(torch.equal(f1, want)) and int((f1 >= 0).sum()) == int((idx >= 0).sum()) - rep["lost_lanes"]
    return rep


def run(cfg):
    seed = cfg.get("seed", 1)
    torch.manual_seed(seed)
    rng = random.Random(seed)
    H, HKV, D = cfg["hq"], 2, cfg["d"]
    P = cfg["page"]
    size = cfg["size"]
    lens0 = cfg["lens"]
    token_topk = cfg["topk"]
    n_slots = cfg.get("slots", 1024)
    B = len(lens0)

    i8 = bool(cfg.get("int8"))
    ks._reset_for_tests()
    PATHS.clear()
    ks.RING_CAP = int(cfg.get("ring_cap") or _RING_CAP0)
    if cfg.get("ring_cap"):
        pass  # a small pending-write ring: the full-ring whole-map drop runs
    if i8:
        from flliper.srt import formhp_kvint8 as ki

        ki._reset_for_tests()
        geo8 = ki.configure(HKV, D)
        ks.configure(8, token_topk + 3, n_slots=n_slots, int8_geometry=geo8)
        pk_kw = dict(size=size, page_size=P, dtype=torch.uint8, head_num=1, head_dim=geo8.row_bytes, layer_num=len(GLOBAL_IDS), device="cpu", enable_memory_saver=False)
        res_full = ki._pool_class()(**pk_kw)
        str_full = ks.pool_class()(**pk_kw)
    else:
        ks.configure(8, token_topk + 3, n_slots=n_slots)
        res_full = MHATokenToKVPool(size=size, page_size=P, dtype=FP8, head_num=HKV, head_dim=D, layer_num=len(GLOBAL_IDS), device="cpu", enable_memory_saver=False)
        str_full = ks.pool_class()(size=size, page_size=P, dtype=FP8, head_num=HKV, head_dim=D, layer_num=len(GLOBAL_IDS), device="cpu", enable_memory_saver=False)
    hy_r, hy_s = Hybrid(res_full), Hybrid(str_full)
    # review 24: the streamed side's never-written host rows hold a POISON (0x7F = NaN in fp8 e4m3fn) that the resident side (zeros) does not:
    # a read of an unwritten or stale row -- the reserve-ahead rows of a host/device length gap, a row past a sequence -- shows up as a divergence
    # (NaN in the streamed output), never hidden by both sides reading the same zeros. The arenas start zero; every row they serve comes from
    # the host copy via resolve, so the poison reaches them only through a wrong read.
    for ls in str_full.layer_streams:
        if i8 and cfg.get("poison") == "random":
            g = torch.Generator().manual_seed(seed + 100)
            ls.host_k.copy_(torch.randint(0, 256, tuple(ls.host_k.shape), dtype=torch.uint8, generator=g))
            ls.host_v.copy_(torch.randint(0, 256, tuple(ls.host_v.shape), dtype=torch.uint8, generator=g))
        else:
            ls.host_k.fill_(POISON)
            ls.host_v.fill_(POISON)

    # pages handed out like the allocator does: random free pages, slot 0's page reserved (padding)
    max_len = max(lens0) + cfg.get("grow", 512)
    n_pages = size // P
    pages = list(range(1, n_pages + 1))
    rng.shuffle(pages)
    r2t = torch.zeros((B + 1, ((max_len + P - 1) // P) * P), dtype=torch.int32)
    req_rows = list(range(1, B + 1))
    for b in range(B):
        need = (max_len + P - 1) // P
        mine, pages = pages[:need], pages[need:]
        for j, pg in enumerate(mine):
            r2t[req_rows[b], j * P : (j + 1) * P] = torch.arange(pg * P, pg * P + P, dtype=torch.int32)

    xqa = bool(cfg.get("xqa"))
    # P2a (plan-5k-alle-bs-1107): on the int8 cell the xqa route's verify reads the packed rows directly (qsa/verify_direct.py, default ON) and never builds the pack;
    # the scenarios that pin the PACK (and what xqa is handed) run with the switch off, the "direct" ones with it on
    os.environ["FLLIPER_QSA_VERIFY_INT8_DIRECT"] = "1" if cfg.get("direct") else "0"
    PACKS.clear()
    be._resolve_trtllm_sparse_decode = (lambda: xqa_standin) if xqa else _ORIG_RESOLVE_TRTLLM
    if cfg.get("fp8pack"):
        # the sm_120 form: the pack is a byte copy of the fp8 rows (formhp-xqafp8-1028), the self-test passed
        be._xqa_fp8_pack_wanted = lambda k_dtype, arch_major: k_dtype == FP8
        be.QwenSparseAttnBackend._xqa_fp8_selftest = lambda self, *a, **k: True
    else:
        be._xqa_fp8_pack_wanted = _ORIG_FP8_WANTED
        be.QwenSparseAttnBackend._xqa_fp8_selftest = _ORIG_FP8_SELFTEST
    if xqa:
        # the 5090 host's plan: verify = xqa (FlashInfer's trtllm decode importable), plain decode = rows (rows path armed); both sides the same
        plan = pk.resolve_plan(pk.request_from_env(), xqa_available=True, rows_armed=True, dcp_size=1, fa_available=False)
        assert plan.verify == "xqa", plan
        if cfg.get("xqa_decode"):
            plan = dataclasses.replace(plan, decode="xqa")  # FLLIPER_QSA_DECODE_KERNEL=xqa: the plain decode through the pack too
    else:
        plan = pk.resolve_plan(pk.worker_request(pk.request_from_env()), xqa_available=False, rows_armed=True, dcp_size=1, fa_available=False)
    be_r, be_s = make_backend(hy_r, r2t, plan), make_backend(hy_s, r2t, plan)
    layers = {g: layer_obj(g, H, D) for g in GLOBAL_IDS}

    def write(gid, rows_b, k, v):
        loc = torch.cat([r2t[req_rows[b], s:e].long() for b, s, e in rows_b])
        hy_r.set_kv_buffer(layers[gid], loc, k.clone(), v.clone())
        hy_s.set_kv_buffer(layers[gid], loc, k.clone(), v.clone())

    # the prefixes (a prefill that already ran): written through the real hybrid -> full pool writer
    for gid in GLOBAL_IDS:
        for b in range(B):
            n = lens0[b]
            k = torch.randn(n, HKV, D).to(QDT) * 1.3
            v = torch.randn(n, HKV, D).to(QDT)
            write(gid, [(b, 0, n)], k, v)

    lens = list(lens0)
    report = {"name": cfg["name"], "steps": []}

    def meta(rows_seq, seq_lens_dev):
        graph = bool(cfg.get("graph", False))
        if xqa:
            # production layout of a speculative / decode forward (_build_metadata: sequence_lengths and row_req_pool_indices PER QUERY ROW,
            # token_to_batch_idx = arange) -- the xqa pack indexes both by the query row
            n = len(rows_seq)
            return be.QwenSparseAttnMetadata(
                sequence_lengths=torch.tensor([seq_lens_dev[b] for b in rows_seq], dtype=torch.int32),
                token_to_batch_idx=torch.arange(n, dtype=torch.int32),
                token_slot_table=r2t[torch.tensor([req_rows[b] for b in rows_seq])],
                indexer_metadata=None,
                row_req_pool_indices=torch.tensor([req_rows[b] for b in rows_seq], dtype=torch.int32),
                is_cuda_graph=graph,
                fa2_valid_counts=torch.zeros(n, dtype=torch.int32) if graph else None,
            )
        return be.QwenSparseAttnMetadata(
            sequence_lengths=torch.tensor(seq_lens_dev, dtype=torch.int32),
            token_to_batch_idx=torch.tensor(rows_seq, dtype=torch.int32),
            token_slot_table=r2t[torch.tensor(req_rows)],
            indexer_metadata=None,
            row_req_pool_indices=torch.tensor(req_rows, dtype=torch.int32),
            is_cuda_graph=graph,
        )

    def compare(tag, out_r, out_s, q, gid, logical, rows_seq, packs=None):
        slots = torch.stack([torch.where(logical[i] >= 0, r2t[req_rows[rows_seq[i]], logical[i].clamp(min=0).long()], torch.tensor(-1, dtype=torch.int32))
                             for i in range(logical.shape[0])])
        lid = GLOBAL_IDS.index(gid)
        if i8:  # the reference attends the DEQUANTISED bytes of the resident pool (code x scale, the kernel's own decode)
            kref = ki.dequantize_rows(res_full.k_buffer[lid], HKV, D)
            vref = ki.dequantize_rows(res_full.v_buffer[lid], HKV, D)
        else:
            kref, vref = res_full.k_buffer[lid].view(FP8), res_full.v_buffer[lid].view(FP8)
        ref = reference(plain(q).reshape(-1, H, D), kref, vref, slots, D**-0.5)
        o_r = plain(out_r).reshape(-1, H, D).double()
        o_s = plain(out_s).reshape(-1, H, D).double()
        step = {
            "tag": tag,
            "layer": gid,
            "rows": int(o_r.shape[0]),
            "str_vs_res": float((o_s - o_r).abs().max()),
            "res_vs_ref": float((o_r - ref).abs().max()),
            "str_vs_ref": float((o_s - ref).abs().max()),
            "str_finite": bool(torch.isfinite(o_s).all()),
            "bitwise": bool(torch.equal(plain(out_r), plain(out_s))),
        }
        if packs is not None:
            pr, ps = packs
            step["xqa_calls"] = [len(pr), len(ps)]
            step["pack_bitwise"] = bool(len(pr) == len(ps) and all(
                torch.equal(_bytes(a[0]), _bytes(b[0])) and torch.equal(_bytes(a[1]), _bytes(b[1])) and torch.equal(a[2], b[2])
                for a, b in zip(pr, ps)))
        report["steps"].append(step)

    # ---------------------------------------------------------------- decode rounds (eviction across rounds, several sequences, both layers)
    for rnd in range(cfg.get("decode_rounds", 3)):
        loc_rows = [(b, lens[b], lens[b] + 1) for b in range(B)]
        for gid in GLOBAL_IDS:
            k = torch.randn(B, HKV, D).to(QDT)
            v = torch.randn(B, HKV, D).to(QDT)
            q = torch.randn(B, H, D).to(QDT)
            logical = torch.stack([topk_for(lens[b], lens[b] + 1, rng, token_topk) for b in range(B)]).to(torch.int32)
            fb = types.SimpleNamespace(out_cache_loc=torch.cat([r2t[req_rows[b], s:e].long() for b, s, e in loc_rows]), forward_mode=Mode("decode"))
            md = meta(list(range(B)), [lens[b] + 1 for b in range(B)])
            be_r.forward_metadata = be_s.forward_metadata = md
            tk = (lambda t: cl(t)) if cfg.get("graph") else (lambda t: t)
            n0 = len(PACKS)
            out_r = be_r.forward_decode(cl(q), k.clone(), v.clone(), layers[gid], fb, topk_indices=tk(logical.clone()))
            n1 = len(PACKS)
            out_s = be_s.forward_decode(cl(q), k.clone(), v.clone(), layers[gid], fb, topk_indices=tk(logical.clone()))
            compare(f"decode{rnd}", out_r, out_s, q, gid, logical, list(range(B)), packs=(PACKS[n0:n1], PACKS[n1:]))
        lens = [n + 1 for n in lens]

    # ---------------------------------------------------------------- target verify (W draft rows per sequence)
    W = cfg.get("verify_w", 4)
    for vr in range(cfg.get("verify_rounds", 1)):
        loc_rows = [(b, lens[b], lens[b] + W) for b in range(B)]
        rows_seq = [b for b in range(B) for _ in range(W)]
        for gid in GLOBAL_IDS:
            k = torch.randn(B * W, HKV, D).to(QDT)
            v = torch.randn(B * W, HKV, D).to(QDT)
            q = torch.randn(B * W, H, D).to(QDT)
            logical = torch.stack([topk_for(lens[b] + j, lens[b] + W, rng, token_topk) for b in range(B) for j in range(W)]).to(torch.int32)
            fb = types.SimpleNamespace(out_cache_loc=torch.cat([r2t[req_rows[b], s:e].long() for b, s, e in loc_rows]), forward_mode=Mode("verify"))
            md = meta(rows_seq, [lens[b] + W for b in range(B)])
            be_r.forward_metadata = be_s.forward_metadata = md
            tk = (lambda t: cl(t)) if cfg.get("graph") else (lambda t: t)
            if cfg.get("overflow"):
                # review 43: a resolve that OVERFLOWS (more distinct blocks in one call than the ring has slots) leaves blocks without a page.
                # Their lanes must leave the row like -1 lanes on the rows path -- never a zero row inside the valid count. The streamed call runs
                # first; the lanes whose block has no page AFTER it are read off the layer's map; the RESIDENT xqa path then gets the same top-k with
                # exactly those lanes removed (stable, -1 appended): both packs and outputs must be bitwise equal, the reference skips those lanes.
                n0 = len(PACKS)
                out_s = be_s._forward_extend_impl(cl(q), k.clone(), v.clone(), layers[gid], fb, topk_indices=tk(logical.clone()))
                n1 = len(PACKS)
                ptab = str_full.stream(GLOBAL_IDS.index(gid)).page_table
                eff = torch.full_like(logical, -1)
                dropped = 0
                for i in range(logical.shape[0]):
                    b = rows_seq[i]
                    keep = []
                    for p in logical[i].tolist():
                        if 0 <= p < lens[b] + W and int(ptab[int(r2t[req_rows[b], p]) >> 2]) < 0:
                            dropped += 1
                            continue
                        keep.append(p)
                    eff[i, : len(keep)] = torch.tensor(keep, dtype=torch.int32)
                out_r = be_r._forward_extend_impl(cl(q), k.clone(), v.clone(), layers[gid], fb, topk_indices=tk(eff.clone()))
                compare(f"verify{vr}", out_r, out_s, q, gid, eff, rows_seq, packs=(PACKS[n1:], PACKS[n0:n1]))
                report["steps"][-1]["dropped"] = dropped
                continue
            n0 = len(PACKS)
            out_r = be_r._forward_extend_impl(cl(q), k.clone(), v.clone(), layers[gid], fb, topk_indices=tk(logical.clone()))
            n1 = len(PACKS)
            out_s = be_s._forward_extend_impl(cl(q), k.clone(), v.clone(), layers[gid], fb, topk_indices=tk(logical.clone()))
            compare(f"verify{vr}", out_r, out_s, q, gid, logical, rows_seq, packs=(PACKS[n0:n1], PACKS[n1:]))
        lens = [n + W for n in lens]

    # ---------------------------------------------------------------- a chunk WITH a prefix (several sequences in one extend)
    ext = cfg.get("extend", [])
    if ext:
        loc_rows = [(b, lens[b], lens[b] + m) for b, m in enumerate(ext)]
        rows_seq = [b for b, m in enumerate(ext) for _ in range(m)]
        new_lens = [lens[b] + m for b, m in enumerate(ext)]
        for gid in GLOBAL_IDS:
            T = sum(ext)
            k = torch.randn(T, HKV, D).to(QDT)
            v = torch.randn(T, HKV, D).to(QDT)
            q = torch.randn(T, H, D).to(QDT)
            logical = torch.stack([topk_for(lens[b] + j, new_lens[b], rng, token_topk) for b, m in enumerate(ext) for j in range(m)]).to(torch.int32)
            if cfg.get("holes"):
                # rows a selection can hand the attention: one with NO key (every lane -1) and one whose first tile has no key (16 leading -1 lanes,
                # e.g. the top positions masked past the attention's length): the resident rows kernel gives 0 / the remaining keys
                logical[0] = -1
                row = logical[1].clone()
                n_valid = int((row >= 0).sum())
                logical[1] = -1
                logical[1, 16 : 16 + min(n_valid, logical.shape[1] - 16)] = row[: min(n_valid, logical.shape[1] - 16)]
            fb = types.SimpleNamespace(
                out_cache_loc=torch.cat([r2t[req_rows[b], s:e].long() for b, s, e in loc_rows]),
                forward_mode=Mode("extend"),
                extend_seq_lens_cpu=list(ext),
                extend_seq_lens=torch.tensor(ext, dtype=torch.int32),
                seq_lens_cpu=torch.tensor(new_lens, dtype=torch.int64),
                seq_lens=torch.tensor(new_lens, dtype=torch.int64),
                req_pool_indices=torch.tensor(req_rows, dtype=torch.int64),
            )
            md = meta(rows_seq, new_lens)
            be_r.forward_metadata = be_s.forward_metadata = md
            out_r = be_r._forward_extend_impl(cl(q), k.clone(), v.clone(), layers[gid], fb, topk_indices=logical.clone())
            out_s = be_s._forward_extend_impl(cl(q), k.clone(), v.clone(), layers[gid], fb, topk_indices=logical.clone())
            compare("extend", out_r, out_s, q, gid, logical, rows_seq)
        lens = new_lens

        # one more decode round AFTER the extend: the chunk's rows must be read back from the ring
        loc_rows = [(b, lens[b], lens[b] + 1) for b in range(B)]
        for gid in GLOBAL_IDS:
            k = torch.randn(B, HKV, D).to(QDT)
            v = torch.randn(B, HKV, D).to(QDT)
            q = torch.randn(B, H, D).to(QDT)
            logical = torch.stack([topk_for(lens[b], lens[b] + 1, rng, token_topk, density=1.0) for b in range(B)]).to(torch.int32)
            fb = types.SimpleNamespace(out_cache_loc=torch.cat([r2t[req_rows[b], s:e].long() for b, s, e in loc_rows]), forward_mode=Mode("decode"))
            md = meta(list(range(B)), [lens[b] + 1 for b in range(B)])
            be_r.forward_metadata = be_s.forward_metadata = md
            n0 = len(PACKS)
            out_r = be_r.forward_decode(cl(q), k.clone(), v.clone(), layers[gid], fb, topk_indices=logical.clone())
            n1 = len(PACKS)
            out_s = be_s.forward_decode(cl(q), k.clone(), v.clone(), layers[gid], fb, topk_indices=logical.clone())
            compare("decode_after_extend", out_r, out_s, q, gid, logical, list(range(B)), packs=(PACKS[n0:n1], PACKS[n1:]))

    c = [str_full.stream(g).counters() for g in range(len(GLOBAL_IDS))]
    report["counters"] = c
    report["paths"] = {("res" if k[0] == id(be_r) else "str" if k[0] == id(be_s) else "?") + ":" + k[-1] if len(k) == 2 else k[0]: v for k, v in PATHS.items()}
    return report


if __name__ == "__main__":
    for cfg in json.loads(sys.argv[1]):
        try:
            rep = run_pack_unit(cfg) if cfg.get("pack_unit") else run(cfg)
        except Exception:  # noqa: BLE001 -- one failing scenario is reported by name; the others still run
            rep = {"name": cfg["name"], "error": traceback.format_exc()[-3000:]}
        print("RES " + json.dumps(rep), flush=True)
