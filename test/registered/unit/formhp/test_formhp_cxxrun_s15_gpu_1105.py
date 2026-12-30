# SPDX-License-Identifier: Apache-2.0
"""cxx-dauerschleife-1105 §15 on the card: the selector accept's sampling flag combinations as VARIANTS of one FORMHP-SEGGRAPH family
(design (b)). Every variant is captured by the real worker path (``DFlashWorkerV2._selacc_graph_run``) with the real accept (dspark
``accept_sampling``: the target builders, sgl-kernel renorm kernels, the Triton chain kernel); afterwards each variant's graph, launched
on the SHARED static inputs into the SHARED output buffers (what a switched C++ launch does), is byte-equal to the eager accept of the same
inputs and RNG state -- in any order of switching (greedy-mixed, default, top_p, top_k 20 / 40, min_p, top_k + top_p, everything)."""

from __future__ import annotations

import os
import types

import pytest

torch = pytest.importorskip("torch")

pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or os.environ.get("TRITON_INTERPRET") == "1",
                                reason="real CUDA graphs and kernels")

BS, BLOCK, V = 4, 8, 4096


def _si(dev, temps, top_ks, top_ps, min_ps):
    t = lambda x, dt: torch.tensor(x, dtype=dt, device=dev)  # noqa: E731
    top_ks_t = t(top_ks, torch.int32)
    return types.SimpleNamespace(
        is_all_greedy=False, temperatures=t(temps, torch.float32).view(-1, 1), top_ks=top_ks_t, top_ps=t(top_ps, torch.float32),
        min_ps=t(min_ps, torch.float32), need_top_k_sampling=bool((top_ks_t < V).any()), need_top_p_sampling=any(p < 1.0 for p in top_ps),
        need_min_p_sampling=any(m > 0 for m in min_ps))


def _di(top_ks):
    ks = [int(k) for k in top_ks]
    return types.SimpleNamespace(max_top_k=max(max(ks), 1), uniform_top_k_value=ks[0] if all(k == ks[0] for k in ks) else None)


ALL = 1 << 30
VARIANTS = {
    "default": ([1.0] * BS, [ALL] * BS, [1.0] * BS, [0.0] * BS),
    "topp": ([0.7] * BS, [ALL] * BS, [0.9] * BS, [0.0] * BS),
    "topk20": ([0.7] * BS, [20] * BS, [1.0] * BS, [0.0] * BS),
    "topk40": ([0.7] * BS, [40] * BS, [1.0] * BS, [0.0] * BS),
    "minp": ([0.7] * BS, [ALL] * BS, [1.0] * BS, [0.05] * BS),
    "topk20topp": ([0.7] * BS, [20] * BS, [0.9] * BS, [0.0] * BS),
    "mixgreedy": ([1.0, 1.0, 1.0, 1.0], [20, 1, 20, 1], [0.95, 1.0, 0.95, 1.0], [0.0] * BS),
    "mixall": ([1.0, 0.7, 0.7, 0.7], [20, ALL, 40, 1], [0.95, 0.9, 1.0, 1.0], [0.0, 0.0, 0.05, 0.0]),
}


def test_selacc_variants_share_one_family_and_each_switched_launch_is_its_eager_accept(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_SELACC_GRAPH", "1")
    monkeypatch.setenv("FLLIPER_FORMHP_SELACC_FAMILY", "1")
    from flliper.srt.speculative.dflash_worker_v2 import DFlashWorkerV2, selacc_variant
    from flliper.srt.speculative.dspark_components.kernels.dspark_accept import accept_sampling

    dev = torch.device("cuda", 0)
    g = torch.Generator(device=dev).manual_seed(5)
    logits = torch.randn(BS * BLOCK, V, device=dev, generator=g)
    draft_probs = torch.softmax(torch.randn(BS, BLOCK - 1, V, device=dev, generator=g), -1)
    cands = torch.randint(0, V, (BS, BLOCK), device=dev, generator=g)
    cand_ids = torch.zeros(BS, BLOCK - 1, 4, dtype=torch.int64, device=dev)
    q_rows = torch.zeros(BS, BLOCK - 1, 4, device=dev)
    widths = torch.full((BS,), BLOCK, dtype=torch.int32, device=dev)

    def body(c, ci, q, si, di, vl):
        a, b, _ = accept_sampling(candidates=c, target_logits=logits, draft_probs=draft_probs, sampling_info=si, draft_input=di,
                                  gamma=BLOCK - 1, verify_num_draft_tokens=BLOCK, verify_lens=vl)
        return a.to(torch.int32), b.to(torch.int64)

    w = types.SimpleNamespace(tp_rank=0, _stable_buffer_cap=lambda bs: 6)
    run = lambda si, di: DFlashWorkerV2._selacc_graph_run(  # noqa: E731
        w, body, BS, BLOCK, V, False, cands, cand_ids, q_rows, logits, draft_probs, None, si, di, widths)
    infos = {}
    for name, (t, k, p, m) in VARIANTS.items():
        si, di = _si(dev, t, k, p, m), _di(k)
        infos[name] = (si, di)
        got = None
        for _ in range(3):
            got = run(si, di)
        assert got is not None, f"{name}: no graph after the warm-up (self-test failed?)"
    seg = w._selacc_seg
    fams = list(seg._fams.values())
    variants = {selacc_variant(si, di) for si, di in infos.values()}
    print(f"FORMHP-CXXRUN-S15-GPU selacc family variants={len(fams[0].variants)} distinct={len(variants)} counts={seg.counts}")
    assert len(fams) == 1, "every flag combination of one bs must be a variant of ONE family"
    fam_key = next(e.family for e in seg._ents.values() if e.family is not None)
    fam = fams[0]
    order = list(VARIANTS) + list(reversed(VARIANTS)) + ["topk40", "default", "mixall", "topk20"]
    for name in order:
        si, di = infos[name]
        gr = seg.variant_graph(fam_key, selacc_variant(si, di))
        assert gr is not None, name
        rng = torch.cuda.get_rng_state(dev)
        want = body(cands, cand_ids, q_rows, si, di, widths)
        torch.cuda.set_rng_state(rng, dev)
        statics = fam.statics
        live = [cands, cand_ids, q_rows, si.temperatures, si.top_ks, si.top_ps, widths, si.min_ps]
        torch._foreach_copy_([s for s in statics if s is not None], [x for x in live if x is not None])
        gr.replay()
        torch.cuda.synchronize(dev)
        for wv, gv in zip(want, fam.outs):
            assert torch.equal(wv, gv), f"{name}: the switched launch differs from the eager accept"
