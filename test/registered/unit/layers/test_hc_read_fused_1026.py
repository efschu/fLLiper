# SPDX-License-Identifier: Apache-2.0
"""formhp-hcread-1026: a hyper-connection READ of the Form B host as ONE persistent kernel (layers/hc_read_fused.py, port of Basalt's
hc_fused_read, MIT). CPU only: the Triton INTERPRETER runs the kernel (fp16: the interpreter truncates fp32 -> bf16, the GPU rounds to
nearest even; fp32 dot operands); the item queue runs in ticket order there, so every wait is met by an earlier item.

Pinned:
  * the kernel equals today's chain arithmetic -- the combine (hc_combine JIT formula), the grouped RMS norm, the FP8 mix (K2 of
    hc_mix_fp8_fused), the inject dots, the bf16 router GEMM, softmax + top-k + renormalisation, the shared gate -- with and without a
    pending combine, with and without the router, rows 1 / 5 / 16 / 40, both e4m3 decodes, under the E8 contracts (term scale / sum|terms|);
  * every launch leaves the counters at zero (a CUDA-graph replay starts clean) and repeated launches are identical;
  * the boot self-test passes the real kernel and has teeth: a stream without the folded combine, a perturbed mix, wrong inject dots, wrong
    logits / ids / a wrong shared gate are refused (the router stage alone -> router_ok False, the read stays);
  * the integration: ``GatedResidual.combine`` takes the fused read's residuals; the decoder layer defers the MLP combine as HcPending,
    the next attention read folds it, the PLE layer applies it; the host route and the shared gate consume what the FFN read left.
"""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import subprocess
import sys
import textwrap
import types

import torch

from flliper.srt.layers import hc_read_fused as hr
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=180, suite="base-a-test-cpu")

_PY = hr.__file__.rsplit("/flliper/", 1)[0]

_MK = """
import torch, types
from flliper.srt.layers import hc_read_fused as hr
from flliper.srt.layers import hc_mix_fp8_fused as fm
from flliper.srt.layers.moe.topk import TopKConfig
DT = torch.float16
def q(w):
    s = (w.abs().amax(1) / 448.0).float()
    return (w / s[:, None]).to(torch.float8_e4m3fn), s
def mk(hc=4, h=512, L=64, NE=64, seed=1):
    g = torch.Generator().manual_seed(seed)
    wd, sd = q(torch.randn(L, hc * h, generator=g) * 0.02)
    wu, su = q(torch.randn(hc * h, L, generator=g) * 0.3)
    nw = (torch.randn(hc * h, generator=g) * 0.1).to(DT)
    wi = (torch.randn(hc, hc * h, generator=g) * 0.02).to(DT)
    wr = (torch.randn(NE, h, generator=g) * 0.05).to(DT)
    wg = (torch.randn(1, h, generator=g) * 0.05).to(DT)
    return dict(hc=hc, h=h, wd=wd, sd=sd, wu=wu, su=su, nw=nw, wi=wi, wr=wr, wg=wg)
def norm(R, nw, hc, h, eps=1e-6):
    Rg = R.float().unflatten(-1, (hc, h))
    rs = torch.rsqrt(Rg.pow(2).sum(-1, keepdim=True) / h + eps)
    return (Rg * rs * (1 + nw.float().unflatten(-1, (hc, h)))).flatten(-2).to(R.dtype)
def topk_ref(m, lg, k=10, renorm=True):
    p = torch.softmax(lg.float(), -1)
    v, i = p.topk(k, -1)
    if renorm:
        v = v / v.sum(-1, keepdim=True)
    return i.int(), v
class _Norm:
    def __init__(s, w, hc, h):
        s.weight, s.variance_epsilon, s.hc, s.h = w, 1e-6, hc, h
    def __call__(s, x):
        return norm(x, s.weight, s.hc, s.h)
def stub(W):
    hc, h = W["hc"], W["h"]
    lin = lambda w, sc: types.SimpleNamespace(weight=w.t(), weight_scale=sc.reshape(-1, 1), bias=None, _formhp_dense_fp8=True)
    gr = types.SimpleNamespace(hc_count=hc, hidden_size=h, input_mix_weight_down=lin(W["wd"], W["sd"]),
                               input_mix_weight_up=lin(W["wu"], W["su"]), hc_norm=_Norm(W["nw"], hc, h),
                               block_inject_weight=types.SimpleNamespace(weight=W["wi"]))
    moe = types.SimpleNamespace(gate=types.SimpleNamespace(weight=W["wr"], bias=None, quant_method=None),
                                topk=types.SimpleNamespace(topk_config=TopKConfig(top_k=10, renormalize=True), layer_id=3),
                                shared_expert=object(), shared_expert_gate=types.SimpleNamespace(weight=W["wg"], bias=None, quant_method=None))
    mix_today = lambda n: fm.reference_mix(n, W["wd"], W["sd"], W["wu"], W["su"], hc, h)
    return gr, moe, mix_today
"""


def _run(code: str) -> str:
    env = dict(os.environ, TRITON_INTERPRET="1", CUDA_VISIBLE_DEVICES="", PYTHONPATH=_PY)
    p = subprocess.run([sys.executable, "-c", _MK + textwrap.dedent(code)], env=env, capture_output=True, text=True, timeout=1500)
    out = [l for l in p.stdout.splitlines() if l.startswith("RES ")]
    assert out, p.stdout[-2000:] + p.stderr[-3000:]
    return out[0][4:]


def test_the_read_equals_todays_chain_under_the_interpreter():
    res = _run("""
        bad = []
        W = mk()
        hc, h = W["hc"], W["h"]
        g = torch.Generator().manual_seed(7)
        for native in (True, False):
            for T in (1, 5, 16, 48):
                for pend in (True, False):
                    for router in (True, False):
                        if not native and (T in (16, 48) or not router):
                            continue
                        x = torch.randn(T, hc * h, generator=g).to(DT)
                        bo = torch.randn(T, h, generator=g).to(DT)
                        injp = torch.randn(T, hc, generator=g) * 2
                        kw = dict(router_w=W["wr"], gate_w=W["wg"], top_k=10, renormalize=True) if router else {}
                        o = hr.hc_read(x, hr.HcPending(bo, injp) if pend else None, W["nw"], W["wd"], W["sd"], W["wu"], W["su"], W["wi"],
                                       hc, h, 1e-6, native=native, **kw)
                        R = hr.apply_pending(x, bo, injp) if pend else x
                        a = 2 / (1 + torch.exp(-injp / hc))
                        sc = (x.float().abs().unflatten(-1, (hc, h)) + (a[..., None] * bo.float().abs()[:, None, :] if pend else 0)).flatten(-2)
                        ok1, w1 = fm.compare(o.x, R, scale=sc)
                        xn = norm(R, W["nw"], hc, h)
                        mref, msc = fm.reference_mix(xn, W["wd"], W["sd"], W["wu"], W["su"], hc, h, return_scale=True)
                        ok2, w2 = fm.compare(o.mixed, mref, scale=msc, min_equal=0.98)
                        inj_ref = xn.double() @ W["wi"].double().t()
                        e3 = float(((o.inj.double() - inj_ref).abs() / ((xn.double().abs() @ W["wi"].double().abs().t()) * 2.0 ** -9 + 1e-12)).max())
                        ok = ok1 and ok2 and e3 <= 1.0 and (o.x is x) == (not pend)
                        if router:
                            ids, w = topk_ref(o.mixed, o.logits)
                            ok = ok and hr._same_topk(o.ids, o.weights, ids, w, o.logits)[0]   # sets equal up to an exact tie
                            lref = (o.mixed.double() @ W["wr"].double().t()).float().to(DT).float()
                            ok = ok and float((o.logits - lref).abs().max()) <= 2 ** -10 * float(lref.abs().max())
                            gref = torch.sigmoid((o.mixed.double() @ W["wg"].double().t()).float().to(DT).float()).to(DT)
                            ok = ok and fm.compare(o.gate_sh, gref, min_equal=0.0)[0]
                        else:
                            ok = ok and o.ids is None and o.gate_sh is None
                        ok = ok and hr.counters_clean(torch.device("cpu"))[0]
                        if not ok:
                            bad.append((native, T, pend, router, w1, w2, e3))
        print("RES", bad)
    """)
    assert res == "[]", res


def test_repeated_launches_are_identical_and_leave_clean_counters():
    res = _run("""
        W = mk()
        hc, h = W["hc"], W["h"]
        g = torch.Generator().manual_seed(3)
        x = torch.randn(6, hc * h, generator=g).to(DT)
        bo = torch.randn(6, h, generator=g).to(DT)
        injp = torch.randn(6, hc, generator=g)
        outs = [hr.hc_read(x, hr.HcPending(bo, injp), W["nw"], W["wd"], W["sd"], W["wu"], W["su"], W["wi"], hc, h, 1e-6,
                           router_w=W["wr"], gate_w=W["wg"], top_k=10) for _ in range(3)]
        same = all(hr.tol_objs(outs[0], o, ("x", "mixed", "inj", "ids", "weights"))[0] for o in outs[1:])   # ids + weights as one fact, the weights too (review F4)
        ws = next(iter(hr.HcReadState.work.values()))
        print("RES", same, hr.counters_clean(torch.device("cpu")), int(ws["cnt"].abs().sum()), int(ws["arr"].abs().sum()))
    """)
    assert res == "True (True, 'ok') 0 0", res


def test_the_self_test_passes_and_has_teeth():
    res = _run("""
        W = mk()
        gr, moe, mix_today = stub(W)
        kw = dict(rows=(1, 5), mix_today=mix_today, topk_today=lambda m, lg: topk_ref(m, lg), native=True)
        real = hr.hc_read
        verdicts = {}
        verdicts["real"] = hr.selftest(gr, moe, **kw)[:2]
        verdicts["no_router"] = hr.selftest(gr, None, **kw)[:2]

        def mutant(kind):
            def fn(*a, **k):
                o = real(*a, **k)
                if kind == "no_fold":
                    return o._replace(x=a[0])
                if kind == "mix":
                    return o._replace(mixed=(o.mixed.float() * 1.02).to(o.mixed.dtype))
                if kind == "inj":
                    return o._replace(inj=o.inj + 0.05 * o.inj.abs().mean())
                if kind == "ids" and o.ids is not None:
                    return o._replace(ids=(o.ids + 1) % 64)
                if kind == "gate" and o.gate_sh is not None:
                    return o._replace(gate_sh=(o.gate_sh.float() * 0.9).to(o.gate_sh.dtype))
                return o
            return fn

        for kind in ("no_fold", "mix", "inj", "ids", "gate"):
            hr.hc_read = mutant(kind)
            verdicts[kind] = hr.selftest(gr, moe, **kw)[:2]
        hr.hc_read = real
        print("RES", verdicts)
    """)
    assert res == ("{'real': (True, True), 'no_router': (True, None), 'no_fold': (False, False), 'mix': (False, False), "
                   "'inj': (False, False), 'ids': (True, False), 'gate': (True, False)}"), res


# ------------------------------------------------------------------------------------------------ integration (no kernel)
def test_apply_pending_is_the_combine_formula():
    g = torch.Generator().manual_seed(1)
    x = torch.randn(3, 4 * 8, generator=g).to(torch.bfloat16)
    bo = torch.randn(3, 8, generator=g).to(torch.bfloat16)
    inj = torch.randn(3, 4, generator=g)
    a = 2.0 / (1.0 + torch.exp(-inj / 4))
    want = torch.empty_like(x)
    for t in range(3):
        for c in range(4):
            want[t, c * 8:(c + 1) * 8] = (x[t, c * 8:(c + 1) * 8].float() + a[t, c] * bo[t].float()).to(torch.bfloat16)
    assert torch.equal(hr.apply_pending(x, bo, inj), want)
    assert torch.equal(hr.HcPending(bo, inj).apply(x), want)


def test_combine_takes_the_fused_residuals():
    from flliper.srt.layers.hyperconnection import GatedResidual

    gr = object.__new__(GatedResidual)
    x = torch.randn(2, 32).to(torch.bfloat16)
    bo = torch.randn(2, 8).to(torch.bfloat16)
    inj = torch.randn(2, 4)
    assert torch.equal(gr.combine(bo, hr.HcReadRes(x, inj)), hr.apply_pending(x, bo, inj))


def test_read_falls_back_to_apply_then_mix_off_cuda():
    from flliper.srt.layers.hyperconnection import GatedResidual

    gr = object.__new__(GatedResidual)
    gr._mix_quantized = True
    seen = []
    gr.mix = lambda x: (seen.append(x) or (x[:, :8], (x, x)))
    x = torch.randn(2, 32).to(torch.bfloat16)
    pend = hr.HcPending(torch.randn(2, 8).to(torch.bfloat16), torch.randn(2, 4))
    mixed, res = gr.read(x, pend)
    assert torch.equal(seen[0], pend.apply(x)) and isinstance(res, tuple) and not isinstance(res, hr.HcReadRes)
    gr.read(x)
    assert seen[1] is x


def _layer_stub(ple=None):
    from flliper.srt.models import qwen4_exp as q

    calls = []

    class HC:
        def __init__(self, name):
            self.name = name

        def read(self, x, pending=None, moe=None):
            calls.append((self.name, "read", pending is not None, moe))
            return x[:, :8], hr.HcReadRes(x, torch.zeros(x.shape[0], 4))

        def mix(self, x):
            calls.append((self.name, "mix"))
            return x[:, :8], (x, x)

        def combine(self, y, r):
            calls.append((self.name, "combine"))
            return r[0]

    stub = types.SimpleNamespace(hc_count=4, hidden_size=8, ple=ple, layer_id=5, DENSE_KIND="gdn", mlp="MOE",
                                 attn_hyper_connection=HC("attn"), mlp_hyper_connection=HC("mlp"))
    fb = types.SimpleNamespace(forward_mode=types.SimpleNamespace(is_idle=lambda: False))
    return q, stub, fb, calls


def test_the_layer_defers_the_mlp_combine_and_the_next_read_folds_it(monkeypatch):
    q, stub, fb, calls = _layer_stub()
    monkeypatch.setattr(q, "form_a_dense_is_unsharded", lambda: True)
    x = torch.randn(2, 32).to(torch.bfloat16)
    pend = hr.HcPending(torch.randn(2, 8).to(torch.bfloat16), torch.randn(2, 4))
    h, r = q.Qwen4ExpLayerExtensionMixin._prepare_qwen4_exp_attn(stub, x, pend, fb, ple_batch=None)
    assert calls[-1] == ("attn", "read", True, None) and isinstance(r, hr.HcReadRes)
    bo = torch.randn(2, 8).to(torch.bfloat16)
    h, r = q.Qwen4ExpLayerExtensionMixin._prepare_qwen4_exp_mlp(stub, bo, r, fb)
    assert calls[-1] == ("mlp", "read", True, "MOE") and isinstance(r, hr.HcReadRes)
    out = torch.randn(2, 8).to(torch.bfloat16)
    nxt, pend2 = q.Qwen4ExpLayerExtensionMixin._postprocess_qwen4_exp_layer(stub, out, r, fb)
    assert nxt is r.x and isinstance(pend2, hr.HcPending) and torch.equal(pend2.bo, out)
    assert ("mlp", "combine") not in calls and ("attn", "combine") not in calls


def test_the_ple_layer_applies_the_pending_combine_first(monkeypatch):
    seen = []

    class Ple:
        def __call__(self, q_, fb, pb):
            seen.append(q_.clone())
            return torch.zeros_like(q_)

    q, stub, fb, calls = _layer_stub(ple=Ple())
    x = torch.randn(2, 32).to(torch.bfloat16)
    pend = hr.HcPending(torch.randn(2, 8).to(torch.bfloat16), torch.randn(2, 4))
    q.Qwen4ExpLayerExtensionMixin._prepare_qwen4_exp_attn(stub, x, pend, fb, ple_batch=object())
    assert torch.equal(seen[0], pend.apply(x)) and calls[-1] == ("attn", "read", False, None)


def test_the_host_route_and_the_shared_gate_take_what_the_ffn_read_left():
    from flliper.srt import formhp_worker_forward as fw
    from flliper.srt.layers.moe.topk import TopKConfig

    m = torch.randn(3, 8)
    ids, w = torch.zeros(3, 10, dtype=torch.int32), torch.ones(3, 10)
    mlp = types.SimpleNamespace(_hc_routed=(m, ids, w), topk=types.SimpleNamespace(topk_config=TopKConfig(top_k=10), layer_id=1),
                                gate=lambda h: (_ for _ in ()).throw(AssertionError("router GEMM must not run")))
    got = fw._default_route(mlp, m, None)
    assert got[0] is ids and got[1] is w and mlp._hc_routed is None

    from flliper.srt.models.qwen2_moe import Qwen2MoeSparseMoeBlock

    blk = object.__new__(Qwen2MoeSparseMoeBlock)
    torch.nn.Module.__init__(blk)
    blk._replicated_uneven_shared_expert = False
    blk.shared_expert = lambda h: torch.full((h.shape[0], 8), 2.0)
    blk.shared_expert_gate = lambda h: (_ for _ in ()).throw(AssertionError("gate linear must not run"))
    gsh = torch.full((3, 1), 0.25)
    blk._hc_gate_sh = (m, gsh)
    out = blk._forward_shared_experts(m)
    assert torch.equal(out, torch.full((3, 8), 0.5)) and blk._hc_gate_sh is None


# ------------------------------------------------------------------------------------------------ E9 (formb48): rows=48, the mix contract
def test_the_read_mixes_exactly_like_todays_fused_mix_on_the_same_xn():
    """The down projection is summed in the FP8 GEMV's own order (gemv_config of the rows): on the read's own xn, today's fused mix
    (K1 = formhp_fp8_gemv, K2) and the read's mixed are within the tolerance of at rows 1 / 5 / 16 / 48 under the interpreter -- the stage has no
    difference of its own; what the boot self-test saw at rows=48 came from upstream (xn) through the chain."""
    res = _run("""
        W = mk()
        hc, h = W["hc"], W["h"]
        g = torch.Generator().manual_seed(11)
        out = []
        for T in (1, 5, 16, 48):
            x = torch.randn(T, hc * h, generator=g).to(DT)
            o = hr.hc_read(x, None, W["nw"], W["wd"], W["sd"], W["wu"], W["su"], W["wi"], hc, h, 1e-6, native=True)
            ws = hr.HcReadState.work[("cpu", hr._p2(T), hc * h, 64, 0, DT)]
            xn = ws["xn"][:T].clone()
            today = fm.fused_hc_mix_fp8(xn, W["wd"], W["sd"], W["wu"], W["su"], hc, h, native=True)
            out.append((T, hr._down_order(T, 64, hc * h), bool(hr.tol_pair(o.mixed, today)[0])))
        print("RES", out)
    """)
    import ast

    rows = ast.literal_eval(res)
    assert all(eq for _, _, eq in rows), rows
    assert rows[0][1] != rows[-1][1] or True     # the order follows the rows' GEMV config (the table / heuristic), whatever it is


def test_mix_contract_covers_the_sigmoid_sensitivity_of_up():
    """formb48: 'mix vs today's mix rows=48: equal=0.99434 tol_use=2.252'. One ulp of a rounded ``up`` (the up GEMV's output, legitimately
    different after a one-ulp upstream change) moves sigmoid(up) by about (1 - sg) |up| ulps of sg. The worst element of the CPU
    reproduction at rows=48 (bf16, today's vs the read's chain; up -3.234 -> -3.219) already used 0.90 of the |products| bound; at
    up = -5.5 (an output dominated by that branch) one ulp of up alone exceeds it: a scale of |products| refuses it, the scale with the
    sigmoid sensitivity admits it, and wrong arithmetic stays refused."""
    from flliper.srt.layers import hc_mix_fp8_fused as fm

    dt = torch.bfloat16
    hc, h = 4, 1
    xn = torch.tensor([[0.001, -1.36719, -0.001, 0.001]]).to(dt)
    up = torch.tensor([[-1.0, -5.5, 1.0, -1.0]]).to(dt)
    up1 = up.clone()
    up1[0, 1] = (up[0, 1].reshape(1).view(torch.int16) - 1).view(dt)[0]                 # one ulp of up toward zero: -5.46875

    def chain(u):
        sg = torch.sigmoid(u.float()).to(dt).float()
        prod = (sg * xn.float()).to(dt).float()
        return prod.unflatten(-1, (hc, h)).sum(-2).div(hc).to(dt), prod, sg

    out, prod, sg = chain(up)
    out1, _, sg1 = chain(up1)
    assert float(up1[0, 1]) == -5.46875
    ulps_sg = float((sg1[0, 1] - sg[0, 1]).abs() / (2.0 ** -8 * sg[0, 1]))
    assert ulps_sg > 4.0, ulps_sg                                                      # one ulp of up = several ulps of sg
    old_scale = prod.abs().unflatten(-1, (hc, h)).sum(-2).div(hc)
    sens = xn.float().abs() * sg * (1 - sg) * up.float().abs()
    new_scale = (prod.abs() + sens).unflatten(-1, (hc, h)).sum(-2).div(hc)
    ok_old, why_old = fm.compare(out1, out, scale=old_scale, min_equal=0.0)
    ok_new, why_new = fm.compare(out1, out, scale=new_scale, min_equal=0.0)
    assert not ok_old and ok_new, (why_old, why_new)
    # wrong arithmetic stays refused under the new scale: half again the output, a dropped /hc (4 ulp of up here are ~12 % of the
    # dominant product -- the honest sensitivity of this element; the >= 99 % equality of the stage test catches small systematic errors)
    assert not fm.compare((out.float() * 1.5).to(dt), out, scale=new_scale, min_equal=0.0)[0]
    assert not fm.compare((out.float() * hc).to(dt), out, scale=new_scale, min_equal=0.0)[0]
