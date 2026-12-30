# SPDX-License-Identifier: Apache-2.0
"""formhp-padmask-1109 (V100 seat finding): the graph's PADDED rows must route no expert. (1) ``Qwen2MoeSparseMoeBlock._forward_router_experts`` hands ``num_token_non_padded`` to the
REAL ``TopK`` so rows at and above it get ``topk_ids = -1`` (mutant: not handed over -> the padded rows keep real ids); (2) the host window prep reads -1 as "no expert": weight 0, no tier / heat /
cold, NOT a range error -- kernel (Triton interpreter) and torch chain, also in a FULL-WIDTH window (row mask all 1) where it used to count and the drain raised TierMapError; ADAPTIVE-K's
-1 + weight 0 is unchanged. CPU only."""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import inspect
import subprocess
import sys
import textwrap
import types

import pytest
import torch

from flliper.srt.layers.moe import formhp_window_prep as wp
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=90, suite="base-a-test-cpu")

_PY = wp.__file__.rsplit("/flliper/", 1)[0]


def _run(code: str) -> str:
    env = dict(os.environ, TRITON_INTERPRET="1", CUDA_VISIBLE_DEVICES="", PYTHONPATH=os.path.abspath(_PY))
    p = subprocess.run([sys.executable, "-c", textwrap.dedent(code)], env=env, capture_output=True, text=True, timeout=900)
    out = [l for l in p.stdout.splitlines() if l.startswith("RES ")]
    assert out, p.stdout[-2000:] + p.stderr[-3000:]
    return out[0][4:]


# ------------------------------------------------------------------------------------------------ (1) the router
def _real_topk(top_k=2):
    from flliper.srt.layers.moe.topk import TopK

    return TopK(top_k=top_k, renormalize=True, layer_id=0)


def _gpu_path(monkeypatch):
    """Route the REAL ``TopK.forward_cuda -> select_experts -> _post_process_topk_ids`` on CPU: only the four device kernels are replaced by their torch twins (the router's
    ``fused_topk`` and its documented ``mask_topk_ids`` = rows >= num_token_non_padded get -1; the compiled postprocess runs un-compiled; the symmetric-memory scope is a no-op)."""
    import contextlib

    from flliper.srt.layers.moe import topk as T

    def fused_topk(hidden_states, gating_output, topk, renormalize, **kw):
        w, ids = torch.topk(torch.softmax(gating_output.float(), -1), topk, dim=-1)
        return (w / w.sum(-1, keepdim=True) if renormalize else w), ids.to(torch.int32)

    def mask_topk_ids(topk_ids, n):
        topk_ids[torch.arange(topk_ids.shape[0]) >= int(n)] = -1

    monkeypatch.setattr(T, "_is_cuda", True)
    monkeypatch.setattr(T, "fused_topk", fused_topk)
    monkeypatch.setattr(T, "mask_topk_ids", mask_topk_ids)
    monkeypatch.setattr(T, "_biased_grouped_topk_postprocess", T._biased_grouped_topk_postprocess._torchdynamo_orig_callable)
    monkeypatch.setattr(T, "use_symmetric_memory", lambda *a, **k: contextlib.nullcontext())
    monkeypatch.setattr(T, "get_tp_group", lambda: None)
    class _Backend:  # every ``is_<backend>()`` answers False: the plain standard path
        def __getattr__(self, name):
            return lambda: False

    monkeypatch.setattr(T, "get_moe_runner_backend", lambda: _Backend())
    monkeypatch.setattr(T.TopK, "__call__", lambda self, *a, **k: self.forward_cuda(*a, **k), raising=False)
    return T


def _block(topk):
    """A stand-in with exactly the attributes ``_forward_router_experts`` reads (the real TopK is the one under test)."""
    E = 16
    gate_w = torch.randn(E, 8, generator=torch.Generator().manual_seed(3))
    return types.SimpleNamespace(gate=lambda h: (h @ gate_w.t(), None), topk=topk, enable_shared_expert_fusion=False, lookahead_next=None,
                                 experts=lambda h, t: t)


def _route(num_token_non_padded, handed_over=True):
    from flliper.srt.models.qwen2_moe import Qwen2MoeSparseMoeBlock

    blk = _block(_real_topk())
    h = torch.randn(10, 8, generator=torch.Generator().manual_seed(5))
    if handed_over:
        return Qwen2MoeSparseMoeBlock._forward_router_experts(blk, h, num_token_non_padded)
    return Qwen2MoeSparseMoeBlock._forward_router_experts(blk, h)  # the mutant: the old call (the argument is not handed to TopK)


def test_padded_rows_get_minus_one_through_the_real_topk(monkeypatch):
    _gpu_path(monkeypatch)
    out = _route(torch.tensor(6, dtype=torch.int32))
    ids = out.topk_ids
    assert tuple(ids.shape) == (10, 2)
    assert bool((ids[6:] == -1).all()) and bool((ids[:6] >= 0).all())  # rows 6..9 are padding: no expert


def test_mutant_without_the_argument_the_padded_rows_keep_real_expert_ids(monkeypatch):
    _gpu_path(monkeypatch)
    out = _route(torch.tensor(6, dtype=torch.int32), handed_over=False)
    assert bool((out.topk_ids >= 0).all())  # exactly the finding: padded rows route real experts


def test_the_block_forward_reads_the_batch_count_and_hands_it_down_on_both_paths():
    from flliper.srt.models import qwen2_moe as M

    fwd = inspect.getsource(M.Qwen2MoeSparseMoeBlock.forward)
    assert '_ntnp = getattr(forward_batch, "num_token_non_padded", None)' in fwd
    assert "_forward_router_experts(hidden_states, _ntnp)" in fwd and "num_token_non_padded=_ntnp" in fwd  # eager path and the capture's dual-stream path
    dual = inspect.getsource(M.Qwen2MoeSparseMoeBlock.forward_normal_dual_stream)
    assert dual.count("_forward_router_experts(hidden_states, num_token_non_padded)") == 2
    assert "num_token_non_padded" not in inspect.getsource(M.Qwen2MoeSparseMoeBlock.forward_normal_dual_stream).split("def forward_normal_dual_stream")[0]


def test_no_padding_means_the_old_call_exactly():
    from flliper.srt.models.qwen2_moe import Qwen2MoeSparseMoeBlock

    seen = {}

    class T:
        def __call__(self, h, logits, **kw):
            seen["kw"] = kw
            return types.SimpleNamespace()

    blk = types.SimpleNamespace(gate=lambda h: (h, None), topk=T(), enable_shared_expert_fusion=False, lookahead_next=None, experts=lambda h, t: t)
    Qwen2MoeSparseMoeBlock._forward_router_experts(blk, torch.zeros(2, 4))
    assert seen["kw"] == {}  # None: every other path calls topk(hidden, logits) as before


# ------------------------------------------------------------------------------------------------ (2) the host window prep
E = 8


def _case():
    tier = torch.tensor([0, 1, 2, 3, 0, 3, 3, 1], dtype=torch.uint8)
    slot = torch.tensor([5, 6, 7, -1, 8, -1, -1, 9], dtype=torch.int16)
    row = torch.tensor([-1, -1, -1, 40, -1, 41, 42, -1], dtype=torch.int32)
    ids = torch.tensor([[3, 0, 6], [-1, -1, -1], [4, 7, -1]], dtype=torch.int64)  # row 1 is a padded row; row 2 has one -1 lane
    w = torch.tensor([[0.5, 0.25, 0.125], [1.0, 2.0, 4.0], [8.0, 0.5, 0.75]], dtype=torch.float32)
    return ids, w, tier, slot, row


def _ref(rmask=None):
    ids, w, tier, slot, row = _case()
    err = torch.zeros(1, dtype=torch.int64)
    cold = torch.zeros(1, dtype=torch.int64)
    heat = torch.zeros(E, dtype=torch.int32)
    out = wp.reference_prep(ids, w, tier, slot, row, err, cold, heat, tier_host=0, tier_cpu=3, rmask=rmask)
    return out, err, cold, heat


@pytest.mark.parametrize("rmask", [None, torch.ones(3, dtype=torch.int8)], ids=["no_mask", "full_width_mask_all_ones"])
def test_minus_one_lanes_are_no_expert_not_an_error_in_the_torch_chain(rmask):
    (ids32, w32, cslots, cw, hslots, hw), err, cold, heat = _ref(rmask)
    assert err.tolist() == [0]  # the full-width window used to count 4 here and the drain raised TierMapError
    assert ids32.tolist() == [[3, 0, 6], [-1, -1, -1], [4, 7, -1]]
    assert w32[1].tolist() == [0.0, 0.0, 0.0] and w32[2, 2].item() == 0.0 and w32[2, 0].item() == 8.0
    assert cslots[1].tolist() == [-1, -1, -1] and cw[1].tolist() == [0.0, 0.0, 0.0] and hslots[1].tolist() == [-1, -1, -1] and hw[1].tolist() == [0.0, 0.0, 0.0]
    assert cslots[2].tolist() == [-1, -1, -1] and hslots[2].tolist() == [8, -1, -1]  # row 2: expert 4 (host slot 8), expert 7 (peer), the -1 lane nothing
    assert cold.tolist() == [2]  # experts 3 and 6 (row 0); the padded lanes added none (they would have added expert 0's tier: host)
    assert heat.tolist() == [1, 0, 0, 1, 1, 0, 1, 1]  # no heat for any -1 lane (clamped id 0 gets nothing)


def test_the_old_chain_counted_the_padded_lanes_the_mutant():
    ids, w, tier, slot, row = _case()
    flat = ids.reshape(-1).long()
    bad_old = int(((flat < 0) | (flat >= E)).sum())
    assert bad_old == 4  # what the full-width window counted: 4 lanes -> TierMapError after the round (review of the V100 seat)


def test_other_out_of_range_ids_are_still_errors():
    ids = torch.tensor([[-2, 9, -1]], dtype=torch.int64)
    tier, slot, row = _case()[2:]
    err = torch.zeros(1, dtype=torch.int64)
    wp.reference_prep(ids, torch.ones(1, 3), tier, slot, row, err, torch.zeros(1, dtype=torch.int64), None, tier_host=0, tier_cpu=3)
    assert err.tolist() == [2]  # -2 and 9: still the named error; the -1 lane is not


def test_adaptive_k_rows_are_unchanged_minus_one_and_weight_zero():
    rmask = torch.tensor([1, 0, 1], dtype=torch.int8)  # row 1 masked by ADAPTIVE-K
    (ids32, w32, cslots, cw, hslots, hw), err, cold, heat = _ref(rmask)
    assert ids32[1].tolist() == [-1, -1, -1] and w32[1].tolist() == [0.0, 0.0, 0.0] and err.tolist() == [0]


def test_the_graph_window_helper_matches_the_chain_and_classify_counts_no_error():
    from flliper.srt import formhp_graph_window as gw

    ids32 = torch.tensor([[3, 0, 6], [-1, -1, -1]], dtype=torch.int32)
    w32 = torch.ones(2, 3)
    w, live = wp.no_expert_lanes(ids32, w32, None)
    assert live.tolist() == [[True, True, True], [False, False, False]] and w[1].tolist() == [0.0, 0.0, 0.0]
    rm_live = torch.tensor([[True, True, True], [True, True, True]])  # a full-width row mask: everything live
    w, live = wp.no_expert_lanes(ids32, w32, rm_live)
    assert live.tolist() == [[True, True, True], [False, False, False]]
    # ``_classify`` (the torch chain of the captured window) with that live mask: no error counted
    E_ = 8
    cls_masks = {t: torch.zeros(2, 3, dtype=torch.bool) for t in (0, 1, 2, 3)}

    class TMap:
        num_experts = E_

        def classify(self, layer, safe, check=False):
            return types.SimpleNamespace(masks={t: m.clone() for t, m in cls_masks.items()})

    st = types.SimpleNamespace(err=torch.zeros(1, dtype=torch.int64), cold=torch.zeros(4, dtype=torch.int64), heat=torch.zeros(1, E_, dtype=torch.int32))
    win = types.SimpleNamespace(tmap=TMap(), stats=st)
    gw.FormhpGraphWindow._classify(win, 0, ids32, live)
    assert st.err.tolist() == [0] and st.heat[0].tolist() == [1, 0, 0, 1, 0, 0, 1, 0]  # row 1's padded lanes: no error, no heat
    # the mutant: classify without the live mask counts them (the old full-width behaviour)
    st.err.zero_()
    gw.FormhpGraphWindow._classify(win, 0, ids32, None)
    assert st.err.tolist() == [3]


def test_the_chain_of_the_captured_window_uses_the_helper():
    from flliper.srt import formhp_graph_window as gw

    src = inspect.getsource(gw.FormhpGraphWindow._run_window)
    assert "no_expert_lanes(ids32, w32, live)" in src and src.index("no_expert_lanes") < src.index("self._classify(layer, ids32, live)")


def test_the_prep_kernel_reads_minus_one_as_no_expert_under_the_interpreter_with_and_without_a_row_mask():
    res = _run("""
        import torch
        from flliper.srt.layers.moe import formhp_window_prep as wp
        E = 8
        tier = torch.tensor([0, 1, 2, 3, 0, 3, 3, 1], dtype=torch.uint8)
        slot = torch.tensor([5, 6, 7, -1, 8, -1, -1, 9], dtype=torch.int16)
        row = torch.tensor([-1, -1, -1, 40, -1, 41, 42, -1], dtype=torch.int32)
        ids = torch.tensor([[3, 0, 6], [-1, -1, -1], [4, 7, -1]], dtype=torch.int64)
        w = torch.tensor([[0.5, 0.25, 0.125], [1.0, 2.0, 4.0], [8.0, 0.5, 0.75]], dtype=torch.float32)
        bad = []
        for label, rm in (("none", None), ("ones", torch.ones(3, dtype=torch.int8)), ("adapt", torch.tensor([1, 0, 1], dtype=torch.int8))):
            outs = []
            for fn in ("kernel", "ref"):
                err = torch.zeros(1, dtype=torch.int64); cold = torch.zeros(1, dtype=torch.int64); heat = torch.zeros(E, dtype=torch.int32)
                if fn == "kernel":
                    got = wp.window_prep(wp.WindowPrep(E, "cpu"), ids, w, tier, slot, row, err, cold, heat, tier_host=0, tier_cpu=3, rmask=rm)
                else:
                    got = wp.reference_prep(ids, w, tier, slot, row, err, cold, heat, tier_host=0, tier_cpu=3, rmask=rm)
                outs.append((got, err.tolist(), cold.tolist(), heat.tolist()))
            (gk, ek, ck, hk), (gr, er, cr, hr) = outs
            same = all(torch.equal(a, b) for a, b in zip(gk, gr)) and ek == er and ck == cr and hk == hr
            if not same or ek != [0]:
                bad.append((label, ek, er, ck, cr))
        ok, why = wp.selftest(wp.WindowPrep(512, "cpu"), experts=512, top_k=10, rows=(1, 5, 16, 48), device="cpu")
        print("RES", bad, ok, why)
    """)
    assert res == "[] True ok", res


# ------------------------------------------------------------------------------------------------ F1: the Form B seam (formhp_host_mlp -> _default_route)
# Under Form B the NF model calls ``formhp_host_mlp`` (qwen4_exp), never ``Qwen2MoeSparseMoeBlock.forward``: the padded rows are masked after ``rt.route_fn``.
class _FakeRt:
    def __init__(self):
        self.route_fn = None
        self.graph = None
        self.lanes = None
        self.hostclock = None
        self.round_no = 0
        self.got = None

    def layer_ordinal(self, layer_id):
        return layer_id

    def shared_fn(self, mlp, h):
        return None

    def moe_forward(self, layer, h, ids, w, shared_out=None):
        self.got = (ids.clone(), w.clone())
        return h


def _host_mlp_world(monkeypatch, route_fn):
    from flliper.srt import formhp_worker_forward as fw
    from flliper.srt.layers.moe import topk as T

    _gpu_path(monkeypatch)
    monkeypatch.setattr(T, "_can_fuse_padded_region", lambda x: False)  # CPU: the eager torch fill (the same rows, the same -1) instead of the Triton launch
    rt = _FakeRt()
    rt.route_fn = route_fn
    monkeypatch.setattr(fw, "get_formhp_host_runtime", lambda: rt)
    monkeypatch.setattr(fw, "_padding_mask_on", lambda: True)   # formhp-ntnpfix-1110: these tests are the "mask ON" boot (a gapped ladder); the OFF boot is pinned below
    gate_w = torch.randn(16, 8, generator=torch.Generator().manual_seed(3))
    mlp = types.SimpleNamespace(gate=lambda h: (h @ gate_w.t(), None), topk=_real_topk(), experts=types.SimpleNamespace(), _hc_routed=None)
    return fw, rt, mlp


def _fb(n):
    return types.SimpleNamespace(num_token_non_padded=None if n is None else torch.tensor(n, dtype=torch.int32))


def _h():
    return torch.randn(10, 8, generator=torch.Generator().manual_seed(5))


def test_f1_formhp_host_mlp_masks_the_padded_rows_after_the_default_route(monkeypatch):
    fw, rt, mlp = _host_mlp_world(monkeypatch, None)
    rt.route_fn = fw._default_route
    fw.formhp_host_mlp(mlp, _h(), _fb(6), 0)
    ids = rt.got[0]
    assert bool((ids[6:] == -1).all()) and bool((ids[:6] >= 0).all())


def test_f1_the_hc_fold_route_is_masked_too(monkeypatch):
    fw, rt, mlp = _host_mlp_world(monkeypatch, None)
    rt.route_fn = fw._default_route
    h = _h()
    ids0 = torch.arange(20, dtype=torch.int32).view(10, 2) % 16
    w0 = torch.full((10, 2), 0.5)
    mlp._hc_routed = (h, ids0.clone(), w0)  # the FFN read already computed router + top-k (hc_read_fused): _default_route returns those ids
    fw.formhp_host_mlp(mlp, h, _fb(4), 0)
    ids = rt.got[0]
    assert bool((ids[4:] == -1).all()) and ids[:4].tolist() == ids0[:4].tolist()
    assert mlp._hc_routed is None


def test_f1_mutant_without_the_mask_the_padded_rows_keep_real_ids(monkeypatch):
    fw, rt, mlp = _host_mlp_world(monkeypatch, None)
    rt.route_fn = fw._default_route
    monkeypatch.setattr(fw, "_route_masked", lambda rt_, mlp_, h, fb: rt_.route_fn(mlp_, h, fb))  # the old call: no mask
    fw.formhp_host_mlp(mlp, _h(), _fb(6), 0)
    assert bool((rt.got[0] >= 0).all())


def test_f1_no_count_means_the_ids_as_routed(monkeypatch):
    fw, rt, mlp = _host_mlp_world(monkeypatch, None)
    rt.route_fn = fw._default_route
    fw.formhp_host_mlp(mlp, _h(), _fb(None), 0)
    assert bool((rt.got[0] >= 0).all())
    fw.formhp_host_mlp(mlp, _h(), None, 0)  # no forward batch at all (tests / warm-up)
    assert bool((rt.got[0] >= 0).all())


def test_f1_the_captured_prefill_route_is_masked_too(monkeypatch):
    fw, rt, mlp = _host_mlp_world(monkeypatch, None)
    rt.route_fn = fw._default_route
    seen = {}
    monkeypatch.setattr(fw._pf, "active", lambda: True)
    monkeypatch.setattr(fw._pf, "moe_window_break", lambda h, ids, w, shared, layer: seen.setdefault("ids", ids.clone()) is not None and h)
    fw.formhp_host_mlp(mlp, _h(), _fb(6), 0)
    assert bool((seen["ids"][6:] == -1).all())


# ------------------------------------------------------------------------------------------------ F2: the registry copies a count when the batch has none
def _registry():
    from flliper.srt.model_executor import input_buffers
    from flliper.srt.model_executor.cuda_graph_buffer_registry import build_decode_registry

    input_buffers._forward_input_buffer_pool.clear()
    return build_decode_registry(device=torch.device("cpu"), max_bs=8, max_num_token=8, seq_len_fill_value=1, cache_loc_dtype=torch.int64,
                                 enable_num_token_non_padded=True, share_pool=False)


def _fill(reg, count):
    fb = types.SimpleNamespace(
        batch_size=3, input_ids=torch.arange(3), positions=torch.arange(3), out_cache_loc=torch.arange(3), req_pool_indices=torch.arange(3),
        seq_lens=torch.ones(3, dtype=torch.int64), seq_lens_cpu=torch.ones(3, dtype=torch.int64), mrope_positions=None,
        num_token_non_padded=None if count is None else torch.tensor(count, dtype=torch.int32),
    )
    reg.fill_from(fb, raw_bs=3, padded_bs=4, raw_num_tokens=3, padded_num_tokens=4)
    return reg.get_slot("num_token_non_padded").buffer


def test_f2_a_batch_without_a_count_resets_the_buffer_to_the_real_rows(monkeypatch):
    reg = _registry()
    assert _fill(reg, 1).item() == 1  # an earlier batch (another bucket) left count 1
    assert _fill(reg, None).item() == 3  # a batch with NO count: every real row counts (was: the stale 1 stayed -> rows 1.. routed as padding)
    assert _fill(reg, 2).item() == 2  # a batch that carries one: the copied value


# ------------------------------------------------------------------------------------------------ formhp-ntnpfix-1110: the mask only where the padding mask is ON
def test_ntnpfix_switch_off_a_stale_capture_count_masks_nothing(monkeypatch):
    """The 7xc5 incoherence: ladder WITHOUT a gap, ``padding_mask_on()`` False. The graph was captured last for bs=1..8 and the capture ForwardBatch carried the buffer filled with
    8; nothing refills it at replay (``enable_num_token_non_padded`` False, the C++ RUN never does). ``_route_masked`` used to mask every row from 8 on: the second sequence and
    each further one routed no expert. Now rows >= 8 keep their topk_ids."""
    fw, rt, mlp = _host_mlp_world(monkeypatch, None)
    rt.route_fn = fw._default_route
    monkeypatch.setattr(fw, "_padding_mask_on", lambda: False)
    h = torch.randn(16, 8, generator=torch.Generator().manual_seed(7))
    ids0, w0 = rt.route_fn(mlp, h, _fb(None))
    fw.formhp_host_mlp(mlp, h, _fb(8), 0)                        # the stale capture count: 8 of 16 rows
    ids = rt.got[0]
    assert bool((ids >= 0).all()), "rows >= 8 must keep their routed experts"
    assert ids.tolist() == ids0.tolist()


def test_ntnpfix_switch_on_the_mask_works_as_before(monkeypatch):
    fw, rt, mlp = _host_mlp_world(monkeypatch, None)
    rt.route_fn = fw._default_route
    monkeypatch.setattr(fw, "_padding_mask_on", lambda: True)
    h = torch.randn(16, 8, generator=torch.Generator().manual_seed(7))
    fw.formhp_host_mlp(mlp, h, _fb(8), 0)
    ids = rt.got[0]
    assert bool((ids[8:] == -1).all()) and bool((ids[:8] >= 0).all())     # replay fills the count: rows >= 8 are the padding


def test_ntnpfix_mutant_without_the_condition_masks_the_real_rows(monkeypatch):
    """The pre-fix code: the mask whenever a count is present. With the switch off and a stale count it masks real rows -- the check above is what turns red."""
    fw, rt, mlp = _host_mlp_world(monkeypatch, None)
    rt.route_fn = fw._default_route
    monkeypatch.setattr(fw, "_padding_mask_on", lambda: True)    # the mutant: the condition always true
    h = torch.randn(16, 8, generator=torch.Generator().manual_seed(7))
    fw.formhp_host_mlp(mlp, h, _fb(8), 0)
    assert bool((rt.got[0][8:] == -1).all()), "the mutant masks rows 8.. although the switch is off -> test_ntnpfix_switch_off... would be red"


def test_ntnpfix_the_capture_batch_carries_the_buffer_only_with_the_switch():
    import inspect

    from flliper.srt.model_executor.runner import decode_cuda_graph_runner as D

    src = inspect.getsource(D.DecodeCudaGraphRunner.capture_prepare)
    assert "_ntnp_on = enable_num_token_non_padded()" in src
    assert "if _ntnp_on:\n            buffers.num_token_non_padded[...] = num_tokens" in src
    assert "num_token_non_padded=buffers.num_token_non_padded if _ntnp_on else None" in src


def test_ntnpfix_the_moe_block_reads_the_count_only_with_the_switch():
    import inspect

    from flliper.srt.models import qwen2_moe as M

    src = inspect.getsource(M.Qwen2MoeSparseMoeBlock.forward)
    assert "if _ntnp is not None and not enable_num_token_non_padded():" in src and "_ntnp = None" in src
