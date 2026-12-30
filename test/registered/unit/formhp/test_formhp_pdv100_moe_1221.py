"""pd-v100 (21.12.2026): the V100's routed experts as fp16 GEMMs (formhp_pdv100_moe.routed_bmm) and the kernels' torch references
(formhp_pdv100_kern).

Contract (W4A16 exact; MXFP4 exactly to fp16 + grouped cuBLAS by lane count):
* the MXFP4 -> fp16 reference IS the model's decode (mistral_large_5.mxfp4_decode) rounded to fp16, low nibble first;
* routed_bmm gives the per-expert reference of the block program (formhp_pdv100_block.Kernels.experts: exact fp16 weights, fp16
  activations, the model's activation) for the small model's MoE blocks, with the model's own routing;
* the grouping (lane counts sorted, padded to the group's longest) does not change the result, whatever the group size;
* the GDP scan's torch reference is the block program's rule.
Mutants: padding to the group's SHORTEST expert, the high nibble first -- caught.

The TurboMind way (TM grouped is THE MoE way, the bmm way only the named fallback), on line v100's CPU emulation of
1Cat's ops (test_formhp_v100_ml5_1220.TmOpsRef: a scrambled layout -- the code under test may rely on no layout), with group -> slot maps:
* routed_tm over the block converted by formhp_v100_experts_tm's own spec (admit / to_kernel) and prepare gives the per-expert reference;
  the passes (``slab``) do not change it;
* an expert the spec refuses (a LIVE unit with a scale below the fp16 range) is computed beside the stages with its exact fp32 weights; a
  DEAD unit's such scale is admitted (held as 0) and changes nothing;
* the grouped stage computes only after line v100's own load checks passed; a wrong one is the named fallback to the loop;
* V100Kernels takes the TM way when the worker set the block's slot, else routed_bmm, logged once by name.
Mutants: the weighted sum read in sorted instead of lane order, the refused expert's lanes left in the stages -- caught.
"""

from __future__ import annotations

import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nc_ref as R  # noqa: E402
import test_formhp_v100_ml5_1220 as V1  # noqa: E402  -- line v100's emulation of 1Cat's TurboMind ops

from flliper.srt import formhp_pdv100_block as B  # noqa: E402
from flliper.srt import formhp_pdv100_kern as K  # noqa: E402
from flliper.srt import formhp_pdv100_moe as MO  # noqa: E402
from flliper.srt.configs.mistral_large_5 import mistral_large_5_config_from_params  # noqa: E402
from flliper.srt.models import mistral_large_5 as M  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def rel(a, b):
    return ((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-12)).item()


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    torch.set_num_threads(2)
    params = R.small_params()
    w = R.random_weights(params, seed=11)
    cfg = mistral_large_5_config_from_params(params)
    m = M.MistralLarge5TextModel(cfg, dtype=torch.float16)
    M.load_checkpoint(m, w.items())
    return cfg, m


def _moes(model):
    cfg, m = model
    return [m.blocks[str(b.idx)].moe for b in cfg.blocks if b.ffn == "moe"]


def _check_unpack(fn):
    g = torch.Generator().manual_seed(4)
    packed = torch.randint(0, 256, (3, 8, 32), generator=g, dtype=torch.uint8)
    scale = torch.randint(110, 135, (3, 8, 2), generator=g, dtype=torch.uint8)
    want = M.mxfp4_decode(packed, scale, torch.float32).to(torch.float16)
    got = fn(packed, scale)
    assert got.dtype == torch.float16 and torch.equal(got, want)


def test_unpack_reference_is_the_models_decode():
    _check_unpack(K.mxfp4_unpack_ref)
    _check_unpack(lambda p, s: K.mxfp4_unpack(p.contiguous(), s.contiguous()))       # off the card: the reference


def _route(moe, s_n=37, seed=5):
    g = torch.Generator().manual_seed(seed)
    shortcut = (torch.randn(s_n, moe.gate.shape[1], generator=g) * 0.5).to(torch.float16)
    ids, w = moe.route(shortcut)
    latent = (torch.randn(s_n, moe.down_proj.shape[0], generator=g) * 0.5).to(torch.float16)
    return latent, ids, w


def _check_bmm(model, fn):
    for moe in _moes(model):
        latent, ids, w = _route(moe)
        want = B.Kernels().experts(moe, latent, ids, w)
        got = fn(latent, ids, w, MO.expert_tensors(moe), float(moe.cfg_clamp))
        assert got.dtype == torch.float32 and got.shape == want.shape
        assert rel(got, want) < 2e-3, f"{rel(got, want):.2e}"


def test_routed_bmm_is_the_per_expert_reference(model):
    _check_bmm(model, MO.routed_bmm)


def test_grouping_does_not_change_the_result(model):
    moe = _moes(model)[0]
    latent, ids, w = _route(moe, s_n=53, seed=9)
    ref = MO.routed_bmm(latent, ids, w, MO.expert_tensors(moe), float(moe.cfg_clamp), group=1)
    for g in (2, 3, 5, 64):
        got = MO.routed_bmm(latent, ids, w, MO.expert_tensors(moe), float(moe.cfg_clamp), group=g)
        assert rel(got, ref) < 1e-3, f"group {g}: {rel(got, ref):.2e}"


def test_scan_reference_is_the_block_rule():
    g = torch.Generator().manual_seed(3)
    t, h, r, kd, vd = 9, 4, 3, 8, 4
    q = B.l2n(torch.randn(t, h, kd, generator=g))
    k = B.l2n(torch.randn(t, h, r, kd, generator=g))
    v = torch.randn(t, h, r, vd, generator=g)
    decay = torch.exp(-torch.rand(t, h, generator=g) * 0.4)
    beta = torch.sigmoid(torch.randn(t, h, r, generator=g))
    s0 = torch.randn(h, vd, kd, generator=g) * 0.1
    want_o, want_s = B.Kernels().delta(q, k, v, decay, beta, s0)
    st = s0.clone()
    got = K.gdp_scan_ref(q, k, v, decay, beta, st)
    assert torch.equal(got, want_o) and torch.equal(st, want_s)


# ---------------------------------------------------------------------------------------------------------------------------------------
# the TurboMind way
# ---------------------------------------------------------------------------------------------------------------------------------------
class TmOpsIds(V1.TmOpsRef):
    """Line v100's emulation, its stage honouring the group -> slot map (``dense_ids``) as 1Cat's grouped call does."""

    def stage(self, kind, out, x, offs, dense_ids, pw, ps, c, k, n, group):
        for g in range(c):
            a, b = int(offs[g]), int(offs[g + 1])
            if b <= a:
                continue
            e = int(dense_ids[g])
            codes, sc = self._undo(pw[e], ps[e], k, n)
            W = V1._E2M1[codes.long()] * sc.float().repeat_interleave(16, 0)
            out[a:b] = (x[a:b].float() @ W).half()


class GroupedIds:
    name = "cpu-grouped-emulation"

    def __init__(self, ops):
        self.ops = ops

    def stage(self, kind, out, x, offs, dense_ids, pw, ps, c, k, n, group):
        self.ops.stage(kind, out, x, offs, dense_ids, pw, ps, c, k, n, group)


class GroupedNoMap(GroupedIds):
    """A grouped call that ignores the group -> slot map: line v100's check must refuse it."""

    def stage(self, kind, out, x, offs, dense_ids, pw, ps, c, k, n, group):
        V1.TmOpsRef.stage(self.ops, kind, out, x, offs, dense_ids, pw, ps, c, k, n, group)


def _stage(moe, grouped=None):
    H, I = int(moe.down_proj.shape[0]), int(moe.experts_w1_packed.shape[1])
    return MO.TmStage(TmOpsIds(), H, I, "cpu", grouped=grouped)


def _act(moe):
    clamp = float(moe.cfg_clamp)
    return lambda x: M.clamped_relu2(x, clamp, True)


def _exact_ref(moe, ex, latent, ids, w):
    """Per expert with the weights decoded EXACTLY in fp32 (the side path's arithmetic; the same values as fp16 for every admitted expert)."""
    acc = torch.zeros(latent.shape[0], latent.shape[1], dtype=torch.float32)
    for e in torch.unique(ids).tolist():
        rows, cols = (ids == e).nonzero(as_tuple=True)
        w1 = M.mxfp4_decode(ex["w1"][e], ex["s1"][e], torch.float32)
        w2 = M.mxfp4_decode(ex["w2"][e], ex["s2"][e], torch.float32)
        h = torch.nn.functional.linear(latent[rows].float(), w1).to(torch.float16)
        y = torch.nn.functional.linear(_act(moe)(h).float(), w2).to(torch.float16)
        acc.index_add_(0, rows, y.float() * w[rows, cols, None].float())
    return acc


def _check_tm(model, slab=None):
    for moe in _moes(model):
        st = _stage(moe)
        blk = MO.tm_block_from_raw(st, MO.expert_tensors(moe))
        assert blk.refused is None and not blk.side
        latent, ids, w = _route(moe, s_n=41, seed=12)
        want = B.Kernels().experts(moe, latent, ids, w)
        got = MO.routed_tm(latent, ids, w, blk, _act(moe), st, slab=slab, act_rows=29)
        assert got.dtype == torch.float32 and got.shape == want.shape
        assert rel(got, want) < 2e-3, f"{rel(got, want):.2e}"


def test_routed_tm_is_the_per_expert_reference(model):
    _check_tm(model)


def test_passes_do_not_change_the_result(model):
    moe = _moes(model)[0]
    st = _stage(moe)
    blk = MO.tm_block_from_raw(st, MO.expert_tensors(moe))
    latent, ids, w = _route(moe, s_n=37, seed=4)
    whole = MO.routed_tm(latent, ids, w, blk, _act(moe), st)
    for slab in (1, 5, 36):
        assert rel(MO.routed_tm(latent, ids, w, blk, _act(moe), st, slab=slab), whole) < 1e-6


def _with_low_scale(moe, live: bool):
    """The block's experts with ONE w1 unit of expert 2 carrying e8m0 code 90 (2^-37, below the fp16 range); ``live`` False also zeroes that
    unit's column of the down matrix (a DEAD unit: line v100's e17 admission holds the scale as 0)."""
    ex = {k: v.clone() for k, v in MO.expert_tensors(moe).items()}
    e, u = 2, 5
    ex["s1"][e, u, :] = 90
    keep = 0xF0 if u % 2 == 0 else 0x0F
    if live:
        ex["w2"][e, :, u // 2] |= (0x02 if u % 2 == 0 else 0x20)          # a non-zero code in the unit's column: the unit is live
    else:
        ex["w2"][e, :, u // 2] &= keep                                    # the unit's column of the down matrix exactly zero
    return ex, e


def test_refused_expert_goes_beside_the_stages(model):
    moe = _moes(model)[0]
    ex, e = _with_low_scale(moe, live=True)
    st = _stage(moe)
    blk = MO.tm_block_from_raw(st, ex)
    assert sorted(blk.side) == [e] and bool(blk.refused[e]) and int(blk.refused.sum()) == 1
    latent, ids, w = _route(moe, s_n=40, seed=8)
    ids[::3, 0] = e                                                       # the refused expert carries lanes
    got = MO.routed_tm(latent, ids, w, blk, _act(moe), st, slab=17)
    want = _exact_ref(moe, ex, latent, ids, w)
    assert rel(got, want) < 2e-3, f"{rel(got, want):.2e}"


def test_dead_unit_scale_is_admitted(model):
    moe = _moes(model)[0]
    ex, e = _with_low_scale(moe, live=False)
    st = _stage(moe)
    blk = MO.tm_block_from_raw(st, ex)
    assert blk.refused is None and not blk.side
    latent, ids, w = _route(moe, s_n=40, seed=8)
    ids[::3, 0] = e
    got = MO.routed_tm(latent, ids, w, blk, _act(moe), st)
    assert rel(got, _exact_ref(moe, ex, latent, ids, w)) < 2e-3


def test_grouped_stage_only_after_line_v100s_checks(model):
    moe = _moes(model)[0]
    good = _stage(moe, grouped=GroupedIds(TmOpsIds()))
    assert good.grouped and good.note.startswith("grouped") and "grouped selfcheck" in good.note
    bad = _stage(moe, grouped=GroupedNoMap(TmOpsIds()))
    assert not bad.grouped and bad.note.startswith("FALLBACK loop")
    blk = MO.tm_block_from_raw(good, MO.expert_tensors(moe))
    latent, ids, w = _route(moe, s_n=23, seed=2)
    assert rel(MO.routed_tm(latent, ids, w, blk, _act(moe), good), B.Kernels().experts(moe, latent, ids, w)) < 2e-3


class WeakPtrOps(TmOpsIds):
    """Pointer tables that point INTO their weights the way 1Cat's do: they do not keep them alive (weak references here)."""

    def build_ptrs(self, w, s, k_ld, q_ld, n):
        import weakref

        return [weakref.ref(w), weakref.ref(s)]

    def stage(self, kind, out, x, offs, dense_ids, pw, ps, c, k, n, group):
        w, s = pw(), ps()
        assert w is not None and s is not None, "the pointer table points into freed weights"
        super().stage(kind, out, x, offs, dense_ids, w, s, c, k, n, group)


def test_line_v100_checks_run_with_their_weights_alive(model):
    """Line v100's load checks build pointer tables over ``torch.stack(...)`` temporaries (device 21.12.: freed before the stage, the bytes
    reused -- "computes wrong ... rel 1"); TmStage keeps every build_ptrs input alive for the checks."""
    moe = _moes(model)[0]
    H, I = int(moe.down_proj.shape[0]), int(moe.experts_w1_packed.shape[1])
    st = MO.TmStage(WeakPtrOps(), H, I, "cpu", grouped=GroupedIds(WeakPtrOps()))
    assert st.grouped and "stage selfcheck" in st.note and not st._ns.ops.kept


def test_the_stand_in_catches_freed_weights():
    """What makes the test above worth something. Line v100's checks hold their stacks themselves by now (formhp_v100_experts_tm), so leaving out ``_KeepArgs`` frees nothing any more."""
    ops = WeakPtrOps()
    pw, ps = ops.build_ptrs(torch.zeros(2, 4), torch.zeros(2, 4), 1, 1, 2)          # temporaries: gone before the stage
    with pytest.raises(AssertionError, match="freed weights"):
        ops.stage("n", None, None, None, None, pw, ps, 2, 4, 4, 1)


def test_v100_kernels_take_the_tm_way_or_name_the_fallback(model):
    moe = _moes(model)[0]
    lines = []
    st = _stage(moe)
    kern = B.V100Kernels(tm_stage=st, log=lines.append)
    latent, ids, w = _route(moe, s_n=19, seed=3)
    kern.tm_blocks[id(moe)] = MO.tm_block_from_raw(st, MO.expert_tensors(moe))
    tm = kern.experts(moe, latent, ids, w)
    assert not lines and rel(tm, MO.routed_tm(latent, ids, w, kern.tm_blocks[id(moe)], _act(moe), st)) == 0.0
    del kern.tm_blocks[id(moe)]
    bmm = kern.experts(moe, latent, ids, w)
    kern.experts(moe, latent, ids, w)
    assert len(lines) == 1 and "FALLBACK routed_bmm" in lines[0] and "no TM block" in lines[0]
    assert rel(bmm, tm) < 2e-3


# ---------------------------------------------------------------------------------------------------------------------------------------
# mutants
# ---------------------------------------------------------------------------------------------------------------------------------------
def _mutant(fn, old: str, new: str):
    """The real function's source with ONE change, compiled in its module's namespace (the mutant stays in step with the code)."""
    import inspect

    src = inspect.getsource(fn)
    assert old in src, f"the mutation point {old!r} is gone from {fn.__name__}"
    ns = dict(sys.modules[fn.__module__].__dict__)
    exec(compile(src.replace(old, new, 1), f"<mutant {fn.__name__}>", "exec"), ns)
    return ns[fn.__name__]


def test_mutant_padding_to_the_shortest_is_caught(model):
    mutant = _mutant(MO.routed_bmm, "m = cnt[es[0]]", "m = cnt[es[-1]]")
    with pytest.raises((AssertionError, RuntimeError, IndexError)):
        _check_bmm(model, mutant)


def test_mutant_high_nibble_first_is_caught():
    mutant = _mutant(K.mxfp4_unpack_ref, "(lut[pk & 0xF], lut[pk >> 4])", "(lut[pk >> 4], lut[pk & 0xF])")
    with pytest.raises(AssertionError):
        _check_unpack(mutant)


def test_mutant_sum_in_sorted_order_is_caught(model, monkeypatch):
    mutant = _mutant(MO._routed_tm_pass, "out.add_(y.index_select(0, inv[:, k])", "out.add_(y.index_select(0, sidx.view(s_n, k_n)[:, k])")
    monkeypatch.setattr(MO, "_routed_tm_pass", mutant)
    with pytest.raises(AssertionError):
        _check_tm(model)


def test_mutant_refused_lanes_left_in_the_stages_is_caught(model, monkeypatch):
    mutant = _mutant(MO._routed_tm_pass, "key = flat if blk.refused is None else", "key = flat if True else")
    monkeypatch.setattr(MO, "_routed_tm_pass", mutant)
    with pytest.raises(AssertionError):
        test_refused_expert_goes_beside_the_stages(model)
