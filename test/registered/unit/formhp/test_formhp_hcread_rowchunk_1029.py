# SPDX-License-Identifier: Apache-2.0
"""formhp-hcrowchunk-1029: the fused HC read's up dot (phase C) and router dot (phase D) in 16-row chunks -- within the tolerance, and the
kernel's peak shared memory <= 48 KB at every row tile, so two CTAs fit on one sm_120 SM (100 KB per SM) instead of one.

Why. formb178d FORMHP-HCCLOCK (bs6, summed over 48 layers a round): attn 1.88 ms (B 0.64, C 0.97), ffn 2.28 ms (B 0.64, C 0.98, D 0.28,
E 0.18) -- C is the largest phase. ``triton.compile`` for cuda:120 of the card's variant (hc 4, h 2560, L 320, 48 rows -> RP 64): 68 KB
shared memory (attn) / 80 KB (FFN, RS 10), 252 / 255 registers. The peak is the whole [64, 512] bf16 SW tile the up dot stages in shared
memory (64 KB; 80 KB in the FFN read: the router's [64, 256] MIX tile double-buffered by the pipeliner). 100 KB per SM -> ONE resident CTA
per SM: grid_mult > 1 (the boot tune's x2..x4) adds no residency, and phase C's 640 CSPLIT items run in 640 / 170 = 3.8 waves on 170 CTAs.
Chunked (16 rows of the T live rows per dot, ``tl.range(..., num_stages=1)``): 48 KB in every variant (the B loop's two pipeline stages
are the new peak), 199 / 255 registers -> two CTAs per SM.

Bit-identical. Each output element of a dot is the k-ordered MMA chain of its own row and column; Triton never splits K across warps, so a
row's chain does not depend on how many rows share the dot. The chunked code keeps the K tiles, the per-row scale, every ``to(DT)``, the
branch order and every fold unchanged.

The interpreter's dot: ``np.matmul`` (OpenBLAS 0.3.30 in the venv) gives a DIFFERENT fp32 result per element depending on the matrix shape
and the thread count (measured 1029: a [64, 512] @ [512, 16] product vs its 16-row slices: 400 / 400 slices differ; a 32-row prefix of a
64-row product differs with one thread). It therefore cannot express "the same per-element reduction" across tile shapes, which is what the
hardware guarantees. The interpreter tests below replace the interpreter's ``create_dot`` with a k-ordered fp32 model (per element:
``acc = acc + a[m, k] * b[k, n]`` for k = 0..K-1 starting from the accumulator) -- the same model for the old and the new kernel, shape
invariant like the MMA, and still sensitive to any change of K order, branch order or rounding (the mutants).

Pinned (CPU only):
(1) interpreter, rows 1 / 8 / 48, hc 4, h 512, L 192 (LP 256: padded K like the card's 320 -> 512): the attention read with / without a
    pending combine x CSPLIT x BGROUP; the FFN read with the router x CSPLIT x BGROUP x DFAST x router K splits 1 / 2 with the shared gate,
    and without the gate x CSPLIT x DFAST -- rowchunk on vs off, ``torch.equal`` on x, mixed, inj, ids, weights, gate_sh and the logits,
    fold counters back at 0;
(2) mutants (a wrong dependency in the new code): the chunked C dot / the chunked router dot reading chunk 0's operand rows in every
    chunk -> red at 48 rows; at 8 rows (one chunk) the same mutants stay green (control);
(3) ``resolve_rowchunk`` / ``rowchunk_selftest`` (stub layer; a differing variant fails it);
(4) sm_120 (no interpreter, subprocess): every rowchunk variant the wrapper launches compiles with ptxas for cuda:120 AND its shared
    memory is <= 48 KB (two CTAs per SM); the whole-tile FFN read at 48 rows is > 48 KB (the defect this lever removes).
"""

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=900, suite="base-a-test-cpu")

import ast
import os
import subprocess
import sys
import textwrap

_PY = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", "python"))
_SRC = os.path.join(_PY, "flliper", "srt", "layers", "hc_read_fused.py")

_MK = textwrap.dedent(
    """
    import os, sys, types, importlib.util, tempfile, torch
    import numpy as np
    from triton.runtime import interpreter as _ip
    from flliper.srt.layers import hc_read_fused as hr

    _orig_dot = _ip.InterpreterBuilder.create_dot
    def _kdot(self, a, b, d, input_precision, max_num_imprecise_acc):
        # k-ordered fp32 model of the MMA (see the module docstring): shape invariant per element, unlike np.matmul
        A, B = a.data, b.data
        assert not (a.dtype.primitive_bitwidth == 8 or b.dtype.primitive_bitwidth == 8), "fp8 dot operands: not modelled"
        A = A.astype(np.float32); B = B.astype(np.float32)
        acc = np.array(d.data, dtype=np.float32, copy=True)
        for k in range(A.shape[-1]):
            acc = (acc + A[..., :, k:k + 1] * B[..., k:k + 1, :]).astype(np.float32)
        return _ip.TensorHandle(acc, d.dtype.scalar)
    _ip.InterpreterBuilder.create_dot = _kdot

    DT = torch.bfloat16
    def q(w):
        s = (w.abs().amax(1) / 448.0).float()
        return (w / s[:, None]).to(torch.float8_e4m3fn), s
    def mk(hc=4, h=512, L=192, NE=64, seed=1):
        g = torch.Generator().manual_seed(seed)
        wd, sd = q(torch.randn(L, hc * h, generator=g) * 0.02)
        wu, su = q(torch.randn(hc * h, L, generator=g) * 0.3)
        nw = (torch.randn(hc * h, generator=g) * 0.1).to(DT)
        wi = (torch.randn(hc, hc * h, generator=g) * 0.02).to(DT)
        wr = (torch.randn(NE, h, generator=g) * 0.05).to(DT)
        wg = (torch.randn(1, h, generator=g) * 0.05).to(DT)
        return dict(hc=hc, h=h, wd=wd, sd=sd, wu=wu, su=su, nw=nw, wi=wi, wr=wr, wg=wg)
    def read(mod, W, x, pend, router, gate, rs, cs, bg, df, rc):
        kw = {}
        if router:
            kw = dict(router_w=W["wr"], gate_w=W["wg"] if gate else None, top_k=8, renormalize=True, router_splits=rs)
        o = mod.hc_read(x, pend, W["nw"], W["wd"], W["sd"], W["wu"], W["su"], W["wi"], W["hc"], W["h"], 1e-6, native=False, csplit=cs,
                        bgroup=bg, dfast=df, rowchunk=rc, **kw)
        return o._replace(logits=None if o.logits is None else o.logits.clone())
    def same(a, b):
        return hr.tol_objs(a, b, ("x", "mixed", "inj", "ids", "weights", "gate_sh", "logits"))[0]   # ids + weights as one fact (review F4)
    def clean(mod):
        return all(int(w["arrc"].count_nonzero()) == 0 and int(w["arr"].count_nonzero()) == 0 and int(w["cnt"].count_nonzero()) == 0
                   for w in mod.HcReadState.work.values())
    def mutant(old, new):
        src = open(SRC).read()
        assert src.count(old) == 1, ("mutation site not unique", src.count(old))
        d = tempfile.mkdtemp(prefix="hcrc_mut_")
        f = os.path.join(d, "hc_read_fused_mut.py")
        open(f, "w").write(src.replace(old, new))
        spec = importlib.util.spec_from_file_location("hc_read_fused_mut", f)
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        return m
    def pairs(mod, W, cases):
        g = torch.Generator().manual_seed(3)
        res = []
        for T, router, gate, rs, pend_on, cs, bg, df in cases:
            x = torch.randn(T, W["hc"] * W["h"], generator=g).to(DT)
            pend = hr.HcPending(torch.randn(T, W["h"], generator=g).to(DT), torch.randn(T, W["hc"], generator=g)) if pend_on else None
            a = read(hr, W, x, pend, router, gate, rs, cs, bg, df, False)
            b = read(mod, W, x, pend, router, gate, rs, cs, bg, df, True)
            res.append(bool(same(a, b) and clean(hr) and clean(mod)))
        return res
    """
)


def _run(code: str, interpret: bool = True, timeout: int = 1700):
    env = {k: v for k, v in os.environ.items() if k != "TRITON_INTERPRET"}
    env.update(CUDA_VISIBLE_DEVICES="", PYTHONPATH=_PY)
    if interpret:
        env["TRITON_INTERPRET"] = "1"
    prelude = f"SRC = {_SRC!r}\n" + (_MK if interpret else "")
    p = subprocess.run([sys.executable, "-c", prelude + textwrap.dedent(code)], env=env, capture_output=True, text=True, timeout=timeout)
    out = [l for l in p.stdout.splitlines() if l.startswith("RES ")]
    assert out, p.stdout[-2000:] + p.stderr[-3000:]
    return ast.literal_eval(out[0][4:])


def test_rowchunk_attention_read_within_tolerance():
    r = _run("""
        W = mk()
        cases = [(T, False, False, 1, p, cs, bg, False) for T in (1, 8, 48) for p in (False, True) for cs in (False, True)
                 for bg in (False, True)]
        print("RES", [len(cases), pairs(hr, W, cases)])
    """)
    n, res = r
    assert n == 24 and len(res) == n and all(res), res


def test_rowchunk_ffn_read_within_tolerance():
    r = _run("""
        W = mk()
        cases = [(T, True, True, rs, False, cs, bg, df) for T in (1, 8, 48) for cs in (False, True) for bg in (False, True)
                 for df in (False, True) for rs in (1, 2)]
        cases += [(T, True, False, 1, True, cs, True, df) for T in (1, 8, 48) for cs in (False, True) for df in (False, True)]
        print("RES", [len(cases), pairs(hr, W, cases)])
    """)
    n, res = r
    assert n == 60 and len(res) == n and all(res), res


def test_mutants_make_it_red():
    # A wrong dependency inside the new code only (the old kernel stays): (a) the chunked phase-C dot (CSPLIT) takes chunk 0's SW rows as
    # its operand in EVERY chunk (a stale operand: rows 16.. computed from rows 0..15); (b) the chunked router dot takes chunk 0's MIX rows
    # in every chunk. Red at 48 rows (3 chunks); at 8 rows (one chunk) the same mutant is green -- the control that the test sees the
    # chunking itself and not some unrelated difference.
    r = _run(r"""
        W = mk()
        ma = mutant(
            "swc = tl.load(SW + rr[:, None] * L + offs_l[None, :], mask=mr[:, None] & ml[None, :], other=0.0,\n"
            "                                          cache_modifier=\".cg\")\n                            if DOT_F32:\n"
            "                                swc = swc.to(tl.float32)\n                            up = tl.dot(swc, tl.trans(w))\n",
            "swc = tl.load(SW + offs_r[:, None] * L + offs_l[None, :], mask=mr[:, None] & ml[None, :], other=0.0,\n"
            "                                          cache_modifier=\".cg\")\n                            if DOT_F32:\n"
            "                                swc = swc.to(tl.float32)\n                            up = tl.dot(swc, tl.trans(w))\n")
        mb = mutant(
            "mx = tl.load(MIX + rr[:, None] * H + offs_k[None, :], mask=mr[:, None], other=0.0, cache_modifier=\".cg\")",
            "mx = tl.load(MIX + offs_r[:, None] * H + offs_k[None, :], mask=mr[:, None], other=0.0, cache_modifier=\".cg\")")
        ra = pairs(ma, W, [(48, False, False, 1, False, True, True, False), (48, True, True, 2, True, True, False, True)])
        rb = pairs(mb, W, [(48, True, True, 1, False, True, True, True), (48, True, False, 2, False, False, True, False)])
        ctrl = pairs(ma, W, [(8, False, False, 1, True, True, True, False)]) + pairs(mb, W, [(8, True, True, 1, False, True, True, True)])
        print("RES", [ra, rb, ctrl])
    """)
    ra, rb, ctrl = r
    assert ra == [False, False], ra
    assert rb == [False, False], rb
    assert ctrl == [True, True], ctrl


def test_resolve_and_selftest():
    r = _run("""
        st = hr.HcReadState
        out = [hr.resolve_rowchunk(True), hr.resolve_rowchunk(False)]
        st.rowchunk_ok = None; out.append(hr.resolve_rowchunk())
        st.rowchunk_ok = True; out.append(hr.resolve_rowchunk())
        st.rowchunk_ok = False; out.append(hr.resolve_rowchunk())
        st.rowchunk_ok = True; os.environ["FLLIPER_FORMHP_HC_READ_ROWCHUNK"] = "0"; out.append(hr.resolve_rowchunk())
        del os.environ["FLLIPER_FORMHP_HC_READ_ROWCHUNK"]; st.rowchunk_ok = None
        W = mk()
        lin = lambda w, sc: types.SimpleNamespace(weight=w.t(), weight_scale=sc.reshape(-1, 1))
        gr = types.SimpleNamespace(hc_count=W["hc"], hidden_size=W["h"], input_mix_weight_down=lin(W["wd"], W["sd"]),
                                   input_mix_weight_up=lin(W["wu"], W["su"]), hc_norm=types.SimpleNamespace(variance_epsilon=1e-6),
                                   block_inject_weight=types.SimpleNamespace(weight=W["wi"]))
        hr._norm_weight = lambda g: W["nw"]
        ok, why = hr.rowchunk_selftest(gr, None, rows=(1, 20, 48))
        real = hr.hc_read
        def bad(*a, rowchunk=None, **k):
            o = real(*a, rowchunk=rowchunk, **k)
            return o._replace(mixed=o.mixed + 1) if rowchunk else o
        hr.hc_read = bad
        ok2, why2 = hr.rowchunk_selftest(gr, None, rows=(1,))
        print("RES", [out, ok, ok2, "mixed: off by" in why2])
    """)
    out, ok, ok2, named = r
    assert out == [True, False, False, True, False, False], out
    assert ok is True and ok2 is False and named


def test_rowchunk_variants_compile_for_sm120_within_48k():
    r = _run("""
        import torch
        from flliper.srt.layers import hc_read_fused as hr
        from flliper.test import triton_compile_check as tcc
        DT = torch.bfloat16
        def q(w):
            s = (w.abs().amax(1) / 448.0).float()
            return (w / s[:, None]).to(torch.float8_e4m3fn), s
        hc, h, L = 4, 2560, 320                  # the card's geometry: 4 branches, hidden 2560, hc_lowrank 320
        g = torch.Generator().manual_seed(1)
        wd, sd = q(torch.randn(L, hc * h, generator=g) * 0.02)
        wu, su = q(torch.randn(hc * h, L, generator=g) * 0.3)
        nw = (torch.randn(hc * h, generator=g) * 0.1).to(DT)
        wi = (torch.randn(hc, hc * h, generator=g) * 0.02).to(DT)
        wrs = {ne: (torch.randn(ne, h, generator=g) * 0.05).to(DT) for ne in (256, 512)}
        wg = (torch.randn(1, h, generator=g) * 0.05).to(DT)
        hr._interpreting = lambda: True          # lets hc_read take CPU tensors; the launches get the card's GT=True below
        hr.HcClock.stamps = torch.zeros(hr.HcClock.MAX_SLOTS, 8, dtype=torch.int64)
        hr.HcClock.flag = torch.zeros(1, dtype=torch.int32)
        # (rows, router, NE, RS, pending, csplit, bgroup, dfast, clock slot, rowchunk); RS 10 = 256 experts on 170 SMs, 5 = 512 experts
        combos = [(48, False, 0, 1, True, cs, bg, False, 0, True) for cs in (False, True) for bg in (False, True)]
        combos += [(1, False, 0, 1, False, True, True, False, None, True), (20, False, 0, 1, True, True, True, False, 0, True)]
        combos += [(48, True, 256, rs, False, cs, True, df, 0, True) for cs in (False, True) for df in (False, True) for rs in (1, 10)]
        combos += [(48, True, 512, 5, False, True, True, True, 0, True), (1, True, 256, 10, False, True, True, True, None, True),
                   (20, True, 256, 10, True, True, True, True, 0, True)]
        combos += [(48, True, 256, 10, False, True, True, True, 0, False)]   # the whole-tile FFN read (before): > 48 KB
        with tcc.capture(hr, "_hc_read_kernel") as rec:
            for T, router, ne, rs, pend, cs, bg, df, slot, rc in combos:
                x = torch.randn(T, hc * h, generator=g).to(DT)
                p = hr.HcPending(torch.randn(T, h, generator=g).to(DT), torch.randn(T, hc, generator=g)) if pend else None
                kw = dict(router_w=wrs[ne], gate_w=wg, top_k=10, renormalize=True, router_splits=rs) if router else {}
                try:
                    hr.hc_read(x, p, nw, wd, sd, wu, su, wi, hc, h, 1e-6, native=True, csplit=cs, bgroup=bg, dfast=df, clock_slot=slot,
                               rowchunk=rc, **kw)
                except Exception:
                    pass   # the recorder returns nothing; what follows the launch may trip on the empty outputs
        for ln in rec:
            ln.kwargs["GT"] = True
        shared = []
        res = tcc.compile_all(rec, cc=120, shared_out=shared)
        bad = [(k, e) for k, e in res if e is not None]
        rc_sh = [s for k, s in shared if "RC=True" in k]
        base_sh = [s for k, s in shared if "RC=False" in k]
        print("RES", [len(rec), len(res), [k + " -> " + e for k, e in bad][:4], rc_sh, base_sh])
    """, interpret=False)
    n_launch, n_var, bad, rc_sh, base_sh = r
    assert n_launch >= 18, n_launch
    assert bad == [], bad
    assert n_var >= 18 and len(rc_sh) >= 17, (n_var, len(rc_sh))
    assert max(rc_sh) <= 49152, rc_sh            # two CTAs per SM on sm_120: 2 x (48 KB + 1 KB reserved) <= 100 KB
    assert base_sh and min(base_sh) > 49152, base_sh
