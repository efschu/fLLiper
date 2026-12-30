# SPDX-License-Identifier: Apache-2.0
"""formhp-adaptk-1028 (FORMHP-ADAPTIVE-K): a masked verify row touches no expert anywhere, the accept with widths is spec decoding with
a block of w, and the default (full width) path is bit for bit unchanged. CPU only (TRITON_INTERPRET=1 runs the window-prep and the
peer classify kernels exactly as compiled for the card).

Pinned:
  * window prep kernel == its torch twin with a row mask (random masks, duplicates, out-of-range ids), an all-ones mask == no mask,
    masked lanes: id -1, weight 0, no host / cpu slot, no heat, no cold bit, not an error;
  * the peer classify kernel and ``ExpertTierMap.classify`` read -1 as no tier and NOT as an error (other bad ids still are);
  * the row-mask layout and its arm / reset on CPU; the accept self-test (sentinel candidates vs the block of w, bit for bit);
  * the sampling chain cut (``truncate_chain_next_token``);
  * the worker runtime: full width arms nothing (default path), a narrowed window masks rows >= w and the reset restores all ones.
Red on b166989d8 (no ``rmask``, -1 is an error, no rowmask / runtime modules)."""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")

import numpy as np  # noqa: E402
import torch  # noqa: E402

from flliper.srt.layers.moe import formhp_window_prep as wp  # noqa: E402

_PY = wp.__file__.rsplit("/flliper/", 1)[0]


def _run(code: str) -> str:
    env = dict(os.environ, TRITON_INTERPRET="1", CUDA_VISIBLE_DEVICES="", PYTHONPATH=os.path.abspath(_PY))
    p = subprocess.run([sys.executable, "-c", textwrap.dedent(code)], env=env, capture_output=True, text=True, timeout=900)
    out = [l for l in p.stdout.splitlines() if l.startswith("RES ")]
    assert out, p.stdout[-2000:] + p.stderr[-3000:]
    return out[0][4:]


def test_window_prep_kernel_with_row_mask_under_the_interpreter():
    res = _run("""
        import torch
        from flliper.srt.layers.moe import formhp_window_prep as wp
        prep = wp.WindowPrep(512, "cpu")
        ok, why = wp.selftest(prep, experts=512, top_k=10, rows=(1, 5, 16, 48), device="cpu")
        # an explicit case: rows 1 and 3 masked of 4
        E, k = 16, 3
        tier = torch.tensor([0, 3] * 8, dtype=torch.uint8)
        slot = torch.where(tier == 3, torch.full((E,), -1, dtype=torch.int16), torch.arange(E, dtype=torch.int16))
        row = torch.where(tier == 3, torch.arange(E, dtype=torch.int32) + 100, torch.full((E,), -1, dtype=torch.int32))
        ids = torch.tensor([[1, 2, 3], [1, 5, 7], [0, 1, 1], [9, 11, 13]], dtype=torch.int64)
        w = torch.full((4, 3), 0.5)
        rm = torch.tensor([1, 0, 1, 0], dtype=torch.int8)
        err = torch.zeros(1, dtype=torch.int64); cold = torch.zeros(1, dtype=torch.int64); heat = torch.zeros(E, dtype=torch.int32)
        ids32, w32, cs, cw, hs, hw = wp.window_prep(prep, ids, w, tier, slot, row, err, cold, heat, tier_host=0, tier_cpu=3, rmask=rm)
        explicit = (ids32[1].tolist() == [-1, -1, -1] and ids32[3].tolist() == [-1, -1, -1] and float(w32[1].sum()) == 0.0
                    and int(cold[0]) == 2 and int(err[0]) == 0 and int(heat.sum()) == 6 and int(heat[9]) == 0
                    and cs[1].tolist() == [-1, -1, -1] and hs[3].tolist() == [-1, -1, -1])
        print("RES", ok, why, explicit)
    """)
    assert res == "True ok True", res


def test_peer_classify_kernel_reads_minus_one_as_masked_not_error():
    from flliper.srt.formhp_placement import TIER_CPU, TIER_HOST, TIER_PEER1, TIER_PEER2, deal_placement
    from flliper.srt.layers.moe.formhp_classify_kernel import INVALID_TIER, classify_triton
    from flliper.srt.layers.moe.formhp_tier_map import ExpertTierMap

    heat = np.random.default_rng(3).integers(0, 1000, (4, 12))
    tables = deal_placement(heat, {TIER_HOST: 4, TIER_PEER1: 3, TIER_PEER2: 2, TIER_CPU: 3}, num_experts=12, num_layers=4,
                            heat_source="adaptk-test")
    tmap = ExpertTierMap.from_placement(tables, device="cpu")
    got = classify_triton(tmap, 0, torch.tensor([[1, 5, -1], [-1, 3, 7]], dtype=torch.int64))
    assert int(got.err[0]) == 0
    assert got.tier_of_ids[0, 2] == INVALID_TIER and got.tier_of_ids[1, 0] == INVALID_TIER
    assert int(got.counts.sum()) == 4
    bad = classify_triton(tmap, 0, torch.tensor([[1, 5, -2]], dtype=torch.int64))
    assert int(bad.err[0]) == 1  # any other negative id is still an error
    cls = tmap.classify(0, torch.tensor([[1, -1, 3]], dtype=torch.int64))  # check=True: -1 is masked, not raised
    assert int(cls.tier_of_ids[0, 1]) == 255 and int(cls.local_slot[0, 1]) == -1 and int(cls.cpu_row[0, 1]) == -1
    assert not any(bool(m[0, 1]) for m in cls.masks.values())
    ref = tmap.classify(0, torch.tensor([[1, 3]], dtype=torch.int64))
    for t, m in cls.masks.items():
        assert torch.equal(m[:, [0, 2]], ref.masks[t])


def test_row_mask_layout_arm_and_reset():
    from flliper.srt.speculative import formhp_verify_rowmask as rm

    host = torch.zeros(4 * 8, dtype=torch.int8)
    rm.fill_host_mask(host, [3, 8, 1], 8)
    assert host.view(4, 8).tolist() == [[1, 1, 1, 0, 0, 0, 0, 0], [1] * 8, [1] + [0] * 7, [0] * 8]
    mask = torch.ones(48, dtype=torch.int8)
    arm = rm.RowMaskArm(8, masks=[mask])
    assert arm.arm([8] * 6, 6) is False and bool((mask == 1).all())  # full width: nothing written (default path)
    assert arm.arm([3, 2, 8], 3) is True
    assert mask.view(6, 8)[:3].sum(1).tolist() == [3, 2, 8] and int(mask[24:].sum()) == 0  # padding seats masked
    assert arm.live(3).sum(1).tolist() == [3, 2, 8]
    arm.reset()
    assert bool((mask == 1).all())


def test_accept_selftest_and_chain_cut():
    from flliper.srt.speculative import formhp_adaptive_k_rt as rt
    from flliper.srt.speculative.dflash_utils import truncate_chain_next_token

    ok, why = rt.selftest_accept("cpu", 8)
    assert ok, why
    base = torch.tensor([[1, 2, 3, 4, -1]] * 3, dtype=torch.int64)
    cut = truncate_chain_next_token(base, torch.tensor([1, 3, 5]))
    assert cut.tolist() == [[-1, -1, -1, -1, -1], [1, 2, -1, -1, -1], [1, 2, 3, 4, -1]]


def test_runtime_full_width_is_the_default_path_and_narrowing_masks_rows():
    from flliper.srt.speculative import formhp_adaptive_k as ak
    from flliper.srt.speculative import formhp_adaptive_k_rt as rt
    from flliper.srt.speculative import formhp_verify_rowmask as rm

    mask = torch.ones(48, dtype=torch.int8)
    rm._WINDOW_MASKS[:] = [mask]
    try:
        worker = types.SimpleNamespace(block_size=8, tp_rank=0, target_worker=None)
        rt._rank_uniform = lambda: True  # noqa: E731 -- a world of one, as on the detached Form B host
        r = rt.AdaptiveKRuntime(worker)
        batch = types.SimpleNamespace(reqs=[types.SimpleNamespace(rid=f"r{i}") for i in range(6)])
        cands = torch.arange(48, dtype=torch.int64).view(6, 8)
        # the first window: self-test, no fit yet -> full width -> nothing armed, candidates untouched
        assert r.before_verify(batch, 6) is None and bool((mask == 1).all())
        r.after_accept(None)
        # teach a steep measured cost and a modest acceptance, then the controller narrows
        for n, ms in ((48, 40.5), (18, 26.5), (48, 40.7), (18, 26.3), (30, 33.5), (48, 40.6), (12, 22.5)):
            r.ctrl.observe_period(6, n, ms)
        for _ in range(30):
            r.ctrl.glob.observe(8, 1)
        r.ctrl.seats.clear()
        while (r.ctrl.round + 1) % ak.FULL_EVERY == 0 or (r.ctrl.round + 1) % ak.PROBE_EVERY == 0:
            r.ctrl.choose_full(list(range(6)))
        r._last = None  # the test's own wall time between two calls is not a window period
        ws = r.before_verify(batch, 6)
        assert ws is not None and sum(ws) < 48, ws
        assert mask.view(6, 8).sum(1).tolist() == ws
        acc = r.accept_candidates(cands, 6)
        for s, w in enumerate(ws):
            assert acc[s, :w].tolist() == cands[s, :w].tolist() and bool((acc[s, w:] == -1).all())
        out = acc.clone()
        r.after_accept(out)
        assert bool((out >= 0).all()) and bool((mask == 1).all())
        # a forced window (grammar / logprob) is full width, nothing armed, counted by reason
        assert r.before_verify(batch, 6, forced="grammar") is None and bool((mask == 1).all())
        assert r.ctrl._st["modes"].get("forced:grammar") == 1
    finally:
        rm._WINDOW_MASKS[:] = []


def test_window_prep_kernel_with_mask_cross_compiles_sm86_sm120_no_gpu():
    code = textwrap.dedent(
        """
        import os
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        os.environ.pop("TRITON_INTERPRET", None)
        import triton
        from triton.backends.compiler import GPUTarget
        from triton.compiler import ASTSource
        import flliper.srt.layers.moe.formhp_window_prep as W
        sig = {"ids_ptr": "*i64", "w_ptr": "*bf16", "tier_ptr": "*u8", "slot_ptr": "*i16", "row_ptr": "*i32",
               "ids32_ptr": "*i32", "w32_ptr": "*fp32", "hslot_ptr": "*i32", "hw_ptr": "*fp32", "cslot_ptr": "*i32", "cw_ptr": "*fp32",
               "err_ptr": "*i64", "cold_ptr": "*i64", "heat_ptr": "*i32", "hits_ptr": "*i32", "rmask_ptr": "*i8",
               "N": "i32", "E": "i32", "K": "i32", "BLOCK": "constexpr", "EB": "constexpr", "HAS_HEAT": "constexpr",
               "T_HOST": "constexpr", "T_CPU": "constexpr", "HAS_RMASK": "constexpr"}
        for has in (True, False):
            cx = {"BLOCK": 512, "EB": 512, "HAS_HEAT": True, "T_HOST": 0, "T_CPU": 3, "HAS_RMASK": has}
            for cc in (86, 120):
                k = triton.compile(ASTSource(fn=W._window_prep_kernel, signature=sig, constexprs=cx), target=GPUTarget("cuda", cc, 32))
                assert len(k.asm["cubin"]) > 1000, (cc, has)
        print("COMPILED-OK")
        """
    )
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONPATH=os.path.abspath(_PY))
    env.pop("TRITON_INTERPRET", None)
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=600)
    assert "COMPILED-OK" in r.stdout, r.stdout[-2000:] + r.stderr[-3000:]


def test_sampling_chain_kernel_with_widths_equals_block_of_w_under_the_interpreter():
    res = _run("""
        from flliper.srt.speculative import formhp_adaptive_k_rt as rt
        ok, why = rt.selftest_sampling_chain("cpu", 8)
        print("RES", ok, why)
    """)
    assert res == "True ok", res


def test_selector_sampling_round_is_not_forced_full_width():
    """Repro formb171 (8dbf436b0): every round was a DFlash2 selector-sampling round (FORMHP-SEGGRAPH selacc n=256 per 256 windows)
    and the controller logged modes=forced=256 / k_hist=8:1.00. A sampling batch must reach the controller, grammar / logprob not."""
    import inspect

    from flliper.srt.speculative import dflash_worker_v2 as dw

    src = inspect.getsource(dw.DFlashWorkerV2.forward_batch_generation)
    i = src.index("_ak.before_verify(")
    call = src[i : src.index("_h58r.launch_begin()", i)]
    assert "_selector_sample" not in call, "selector-sampling rounds must not force full width"
    assert '"grammar"' in call and '"logprob"' in call
    assert "verify_lens=_ak_selector_widths" in src
    sel = inspect.getsource(dw.DFlashWorkerV2._selector_sampling_accept)
    assert "verify_lens=vl" in sel
    g = inspect.getsource(dw.DFlashWorkerV2._selacc_graph_run)
    assert "verify_lens is not None" in g and "verify_lens, min_ps]" in g  # formhp-samplerparity-1029: min_ps staged after the widths


def test_sampling_chain_kernel_with_lens_cross_compiles_sm86_sm120_no_gpu():
    code = textwrap.dedent(
        """
        import os
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        os.environ.pop("TRITON_INTERPRET", None)
        import triton
        from triton.backends.compiler import GPUTarget
        from triton.compiler import ASTSource
        import flliper.srt.speculative.reject_sampling as R
        i = "i32"
        sig = {"Predicts": "*i32", "AcceptIndex": "*i32", "AcceptTokenNum": "*i32", "Candidates": "*i64", "RetriveIndex": "*i64",
               "UniformSamples": "*fp32", "UniformSamplesFinal": "*fp32", "TargetProbs": "*fp32", "DraftProbs": "*fp32",
               "VerifyLens": "*i64", "stride_cand_b": i, "stride_cand_s": i, "stride_idx_b": i, "stride_idx_s": i,
               "stride_uni_b": i, "stride_uni_s": i, "stride_tp_b": i, "stride_tp_s": i, "stride_tp_v": i, "stride_dp_b": i,
               "stride_dp_s": i, "stride_dp_v": i, "NUM_SLOTS": "constexpr", "VOCAB_SIZE": "constexpr", "BLOCK_V": "constexpr",
               "HAS_LENS": "constexpr"}
        for has in (True, False):
            cx = {"NUM_SLOTS": 8, "VOCAB_SIZE": 248320, "BLOCK_V": 4096, "HAS_LENS": has}
            for cc in (86, 120):
                k = triton.compile(ASTSource(fn=R.speculative_sampling_classic_kernel, signature=sig, constexprs=cx),
                                   target=GPUTarget("cuda", cc, 32))
                assert len(k.asm["cubin"]) > 1000, (cc, has)
        print("COMPILED-OK")
        """
    )
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONPATH=os.path.abspath(_PY))
    env.pop("TRITON_INTERPRET", None)
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=600)
    assert "COMPILED-OK" in r.stdout, r.stdout[-2000:] + r.stderr[-3000:]


def test_sampling_selftest_and_live_launches_compile_sm120_from_the_real_wrapper():
    """formb173 (c4e6989e07): the boot self-test raised RuntimeError('PassManager::run failed') (TritonGPUCoalesce, cuda:120) --
    its block-of-w reference launched speculative_sampling_classic_kernel with NUM_SLOTS=1. Every launch the self-test and the
    live selector accept make is recorded from the real wrapper (triton_compile_check) and compiled for sm_120."""
    code = textwrap.dedent(
        """
        import os
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        os.environ.pop("TRITON_INTERPRET", None)
        import torch
        from flliper.test.triton_compile_check import capture, compile_all
        import flliper.srt.speculative.reject_sampling as R
        from flliper.srt.speculative import formhp_adaptive_k_rt as rt
        with capture(R, "speculative_sampling_classic_kernel") as rec:
            rt.selftest_sampling_chain("cpu", 8)
            for lens_dtype in (torch.int64, torch.int32, None):  # the live selector accept: block 8, NF vocab, widths_tensor dtype
                bs, slots, V = 6, 8, 248320
                ridx = torch.arange(bs * slots).view(bs, slots)
                R.chain_speculative_sampling_triton(
                    predicts=torch.zeros(bs * slots, dtype=torch.int32), accept_index=torch.zeros((bs, slots), dtype=torch.int32),
                    accept_token_num=torch.zeros(bs, dtype=torch.int32), candidates=torch.zeros((bs, slots), dtype=torch.int64),
                    retrive_index=ridx, retrive_next_token=ridx, retrive_next_sibling=ridx,
                    uniform_samples=torch.zeros((bs, slots - 1)), uniform_samples_for_final_sampling=torch.zeros(bs),
                    target_probs=torch.zeros((bs, slots, V)), draft_probs=torch.zeros((bs, slots - 1, V)), threshold_single=1.0,
                    threshold_acc=1.0, deterministic=True,
                    verify_lens=None if lens_dtype is None else torch.full((bs,), 3, dtype=lens_dtype))
        res = compile_all(rec, cc=120)
        bad = [f"{l}: {e[:120]}" for l, e in res if e is not None]
        print("RES", len(rec), len(res), "|".join(bad) if bad else "ALL-OK")
        """
    )
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONPATH=os.path.abspath(_PY))
    env.pop("TRITON_INTERPRET", None)
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=1200)
    out = [l for l in r.stdout.splitlines() if l.startswith("RES ")]
    assert out, r.stdout[-2000:] + r.stderr[-3000:]
    n_launch, n_variant, verdict = out[0][4:].split(" ", 2)
    assert int(n_launch) > 10 and int(n_variant) >= 3, out[0]  # a recorder that saw nothing is not a pass
    assert verdict == "ALL-OK", verdict
