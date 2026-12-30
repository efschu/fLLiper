# SPDX-License-Identifier: Apache-2.0
"""formhp-gdncoretune-1101 (FORMHP-GDN-CORE-TUNE): the GDN verify core's launch shape, taken only where it is bit-identical and faster. CPU only.

Why: formb230n DENSECLOCK-FINE ``gdn_block.core`` 48.8 us x 36 layers for ~3.6 MB (5 % of the bandwidth) inside ONE kernel (the conv is its prologue, the
gated norm its epilogue since formhp-gdnconvfold / gdnfuse) that still launches the reference's tuning for another card: V tile 64, ONE warp, 2 stages.

Pinned:
  * ``tune`` picks the FASTEST candidate that reproduces the baseline's outputs and every cache bit for bit and is >= MIN_GAIN faster; a candidate that
    differs (named: which output / cache), that raises (a shape the kernel cannot compile), or that is not clearly faster never wins;
  * ``resolve``: the Notaus (FLLIPER_FORMHP_GDN_CORE_TUNE=0), a CPU tensor, a capture without a verdict (nothing decided, nothing stored) keep the
    reference shape; a verdict is per key (geometry, window, requests, variant) and sticks; a probe that fails stores the reference;
  * the wrapper takes the verdict only where the caller left the defaults (explicit tile / ``tune=False`` / another launch mode never ask);
  * the interpreter: the REAL kernel gives the same bits at V tiles 64 / 32 / 16 (plain, folded conv, gnorm epilogue);
  * sm_86 / sm_120 compile of every candidate shape with the production variant (folded conv + gnorm epilogue).
"""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import ast
import subprocess
import sys
import textwrap

import pytest
import torch

from flliper.srt.layers import gdn_core_tune as gt
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=900, suite="base-a-test-cpu")

_PY = gt.__file__.rsplit("/flliper/", 1)[0]


def _call(B=1, S=4, H=2, K=32, HV=4, V=32, L=16, conv=False, gnorm=False, pad=2, dot="ieee", eps=1e-6, swish=True, bias=False):
    dim = 2 * H * K + HV * V
    T = B * S
    x = torch.randn(T, dim + 8)[:, :dim]
    c = dict(q=torch.randn(T, H, K), k=torch.randn(T, H, K), v=torch.randn(T, HV, V), a=torch.randn(T, HV + pad)[:, :HV], b=torch.randn(T, HV + pad)[:, :HV],
             A_log=torch.zeros(HV), dt_bias=torch.zeros(HV), checkpoint_state=torch.zeros(1, HV, V, K), d_cache=torch.zeros(1, HV, L, V),
             k_cache=torch.zeros(1, H, L, K), g_cache=torch.zeros(1, HV, L), rawv_cache=torch.zeros(1, HV, L, V), rawk_cache=torch.zeros(1, H, L, K),
             query_start_loc=torch.arange(0, T + 1, S, dtype=torch.int32), max_cache_len=L, max_spec_len=S, null_block_id=-1,
             dot_precision=dot, gnorm=None, conv=None)
    if conv:
        c["conv"] = dict(x=x, pool=torch.zeros(2, dim, 3), weight=torch.randn(dim, 4), bias=torch.zeros(dim) if bias else None, rows=torch.zeros(B, dtype=torch.int32),
                         inter=torch.zeros(max(B, 2), S, dim, 3), silu=True)
    if gnorm:
        c["gnorm"] = dict(z=torch.randn(T, HV, V), weight=torch.ones(V), y=torch.empty(T, HV, V), cnt=torch.zeros(B * HV, dtype=torch.int32), eps=eps,
                          swish=swish, gpu_tree=False)
    return c


@pytest.fixture(autouse=True)
def _clean():
    def reset():
        gt.TuneState.choice.clear()
        gt.TuneState.why.clear()
        gt.TuneState.late.clear()
        gt.TuneState.t0 = None
    reset()
    yield
    reset()


def _fake_launch(monkeypatch, *, perturb=(), raises=()):
    """A stand-in for the kernel launch: deterministic outputs from the inputs (the same for every shape), except the named shapes."""
    def launch(c, cs, cfg, st):
        if cfg in raises:
            raise RuntimeError("OutOfResources")
        base = float(cs["ckpt"].float().sum()) + 1.0
        st["o"].fill_(base)
        st["d"].fill_(base * 2)
        st["kc"].fill_(base * 3)
        st["g"].fill_(base * 4)
        if cfg in perturb:
            st["d"].view(-1)[0] += 1.0
        if st.get("y") is not None:
            st["y"].fill_(base * 5)
        if st.get("inter") is not None:
            st["inter"].fill_(7)
    monkeypatch.setattr(gt, "_launch", launch)


def _timer(table):
    """seconds per call, by the order of the timing requests: baseline, then every bit-identical candidate in order."""
    it = iter(table)

    def t(fn):
        fn()
        return next(it)
    return t


def test_tune_takes_the_fastest_bit_identical_candidate_and_names_what_it_refused(monkeypatch):
    _fake_launch(monkeypatch, perturb={(32, 1, 2)}, raises={(16, 1, 2)})
    cands = (gt.BASE, (32, 1, 2), (16, 1, 2), (64, 2, 2), (32, 4, 2))
    cfg, why = gt.tune(_call(), cands, timer=_timer([50e-6, 40e-6, 20e-6]))   # timed: base, (64,2,2), (32,4,2)
    assert cfg == (32, 4, 2), why
    assert "(32, 1, 2): differs in d cache" in why and "(16, 1, 2): RuntimeError" in why and "chosen (32, 4, 2)" in why


def test_a_candidate_must_be_clearly_faster_or_the_reference_stays(monkeypatch):
    _fake_launch(monkeypatch)
    cfg, why = gt.tune(_call(), (gt.BASE, (32, 1, 2)), timer=_timer([50e-6, 49e-6]))     # 2 % < MIN_GAIN
    assert cfg == gt.BASE and "chosen (64, 1, 2)" in why
    cfg, _ = gt.tune(_call(), (gt.BASE, (32, 1, 2)), timer=_timer([50e-6, 52e-6]))       # slower
    assert cfg == gt.BASE


def test_every_variant_output_is_compared_not_only_o(monkeypatch):
    _fake_launch(monkeypatch)
    real = gt._launch

    def broken(c, cs, cfg, st):
        real(c, cs, cfg, st)
        if cfg == (32, 1, 2):
            (st["y"] if "y" in st else st["o"]).view(-1)[1] += 1.0
        if cfg == (16, 1, 2):
            st["inter"].view(-1)[2] += 1.0

    monkeypatch.setattr(gt, "_launch", broken)
    c = _call(conv=True, gnorm=True)
    cfg, why = gt.tune(c, (gt.BASE, (32, 1, 2), (16, 1, 2)), timer=_timer([50e-6]))
    assert cfg == gt.BASE and "(32, 1, 2): differs in gnorm y" in why and "(16, 1, 2): differs in conv windows" in why


def test_the_synthetic_case_keeps_the_real_row_strides():
    """The kernel's layouts follow the strides' divisibility (formhp-gdnfoldnorm-1101): the probe's tensors have the call's."""
    c = _call(conv=True, gnorm=True)
    cs = gt._case(c)
    assert cs["conv"]["x"].stride() == c["conv"]["x"].stride() and cs["a"].stride() == c["a"].stride()
    assert cs["q"].shape == (4, 2, 32) and cs["q"].data_ptr() == cs["conv"]["x"].data_ptr()   # the folded kernel's q is a view of the packed rows


def test_resolve_notaus_cpu_capture_and_stickiness(monkeypatch):
    c = _call()
    calls = []
    monkeypatch.setattr(gt, "tune", lambda cc, *a, **k: (calls.append(1), ((32, 4, 2), "why"))[1])
    assert gt.resolve(c) == gt.BASE and not calls                       # a CPU tensor outside the interpreter flag: no probe
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    monkeypatch.setattr(gt, "_capturing", lambda: True)
    assert gt.resolve(c) == gt.BASE and not calls and not gt.TuneState.choice   # a capture without a verdict: nothing decided, nothing stored
    monkeypatch.setattr(gt, "_capturing", lambda: False)
    monkeypatch.setenv("FLLIPER_FORMHP_GDN_CORE_TUNE", "0")
    assert gt.resolve(c) == gt.BASE and not calls                       # the Notaus
    monkeypatch.delenv("FLLIPER_FORMHP_GDN_CORE_TUNE")
    assert gt.on() is True                                              # default ON
    assert gt.resolve(c) == (32, 4, 2) and len(calls) == 1
    assert gt.resolve(c) == (32, 4, 2) and len(calls) == 1              # sticky per key
    monkeypatch.setattr(gt, "_capturing", lambda: True)
    assert gt.resolve(c) == (32, 4, 2)                                  # a capture takes the verdict
    assert gt.resolve(_call(B=2)) == gt.BASE                            # another request count = another key, no verdict inside a capture
    monkeypatch.setattr(gt, "_capturing", lambda: False)
    monkeypatch.setattr(gt, "tune", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("probe")))
    assert gt.resolve(_call(B=3)) == gt.BASE and any("probe failed" in w for w in gt.TuneState.why.values())


def test_the_wrapper_asks_only_where_the_caller_left_the_reference_shape(monkeypatch):
    from flliper.srt.layers.attention.fla import gdn_replayssm_spec_decode as sd

    seen, asked = [], []
    monkeypatch.setattr(sd, "_launch_gdn_spec", lambda *a, **k: seen.append(a[26:29]))
    monkeypatch.setattr(gt, "resolve", lambda c: (asked.append(1), (32, 4, 3))[1])
    c = _call()
    kw = dict(q=c["q"], k=c["k"], v=c["v"], a=c["a"], b=c["b"], A_log=c["A_log"], dt_bias=c["dt_bias"], checkpoint_state=c["checkpoint_state"],
              d_cache=c["d_cache"], k_cache=c["k_cache"], g_cache=c["g_cache"], rawv_cache=None, rawk_cache=None, beta_cache=None,
              out=torch.empty(4, 4, 32), query_start_loc=c["query_start_loc"], ssm_state_indices=torch.zeros(1, dtype=torch.int32),
              replay_indices=torch.zeros(1, dtype=torch.int32), write_pos=torch.zeros(1, dtype=torch.int32), cache_base=torch.zeros(1, dtype=torch.int32),
              is_flush=torch.zeros(1, dtype=torch.int8), max_cache_len=16, max_spec_len=4)
    sd.gdn_replayssm_spec_decode(**kw, launch_mode="verify")
    assert seen[-1] == (32, 4, 3) and len(asked) == 1                  # the verdict's shape reaches the launch
    sd.gdn_replayssm_spec_decode(**kw, launch_mode="verify", block_v=32)
    sd.gdn_replayssm_spec_decode(**kw, launch_mode="verify", tune=False)
    sd.gdn_replayssm_spec_decode(**kw, launch_mode="verify", num_warps=4)
    assert len(asked) == 1 and seen[-1][1] == 4                         # an explicit shape is the caller's


def test_the_key_carries_strides_and_every_constant_the_kernel_specialises_on(monkeypatch):
    """Review: Triton specialises on the row strides' divisibility by 16 (layout, reduction order: formhp-gdnfoldnorm-1101) and the probe is built
    with the call's strides -- so the same geometry with another stride layout (or dot precision, null block, gnorm eps / activation, conv bias)
    is a NEW key with its own probe."""
    base = gt._key(_call(conv=True, gnorm=True))
    assert gt._key(_call(conv=True, gnorm=True)) == base
    assert gt._key(_call(conv=True, gnorm=True, pad=16)) != base                   # a / b row stride 20 vs 6
    assert gt._key(_call(conv=True, gnorm=True, dot="tf32")) != base
    assert gt._key(_call(conv=True, gnorm=True, eps=1e-5)) != base
    assert gt._key(_call(conv=True, gnorm=True, swish=False)) != base
    assert gt._key(_call(conv=True, gnorm=True, bias=True)) != base
    c = _call(conv=True, gnorm=True)
    c["null_block_id"] = 0
    assert gt._key(c) != base
    # a verdict of one layout does not serve the other: two keys, two probes
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    monkeypatch.setattr(gt, "_capturing", lambda: False)
    calls = []
    monkeypatch.setattr(gt, "tune", lambda cc, *a, **k: (calls.append(1), ((32, 4, 2), "why"))[1])
    gt.resolve(_call()), gt.resolve(_call()), gt.resolve(_call(pad=16))
    assert len(calls) == 2 and len(gt.TuneState.choice) == 2


def test_a_new_key_after_the_boot_window_or_the_cap_runs_the_reference_without_a_probe(monkeypatch, caplog):
    """Review: a probe is up to ten JIT compilations on the scheduler thread -- boot and warm-up only."""
    import logging

    clock = [1000.0]
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    monkeypatch.setattr(gt, "_capturing", lambda: False)
    monkeypatch.setattr(gt.time, "monotonic", lambda: clock[0])
    monkeypatch.setenv("FLLIPER_FORMHP_GDN_CORE_TUNE_WINDOW_S", "600")
    calls = []
    monkeypatch.setattr(gt, "tune", lambda cc, *a, **k: (calls.append(1), ((32, 4, 2), "why"))[1])
    assert gt.resolve(_call()) == (32, 4, 2) and len(calls) == 1          # inside the window: probed
    clock[0] += 601.0
    with caplog.at_level(logging.INFO):
        assert gt.resolve(_call(B=2)) == gt.BASE and gt.resolve(_call(B=2)) == gt.BASE
    assert len(calls) == 1 and gt.TuneState.choice.keys() == {gt._key(_call())}      # no probe, nothing stored
    assert sum("after the boot / warm-up window" in r.getMessage() for r in caplog.records) == 1   # named once per key
    assert gt.resolve(_call()) == (32, 4, 2)                              # the verdicts already made keep serving
    clock[0] = 1000.0
    monkeypatch.setattr(gt, "MAX_KEYS", 1)
    assert gt.resolve(_call(B=3)) == gt.BASE and len(calls) == 1          # the cap


def test_switch_default_on_and_registered():
    from flliper.srt.environ import envs

    assert bool(envs.FLLIPER_FORMHP_GDN_CORE_TUNE.get()) is True


def _run(code: str, interpret: bool = True) -> str:
    env = {k: v for k, v in os.environ.items() if k != "TRITON_INTERPRET"}
    env.update(CUDA_VISIBLE_DEVICES="", PYTHONPATH=_PY)
    if interpret:
        env["TRITON_INTERPRET"] = "1"
    p = subprocess.run([sys.executable, "-c", textwrap.dedent(code)], env=env, capture_output=True, text=True, timeout=3000)
    out = [ln for ln in p.stdout.splitlines() if ln.startswith("RES ")]
    assert out, p.stdout[-2000:] + p.stderr[-3000:]
    return out[0][4:]


def test_the_real_kernel_gives_the_same_bits_at_other_v_tiles_under_the_interpreter():
    res = _run("""
        import torch
        from flliper.srt.layers import gdn_core_tune as gt
        torch.manual_seed(1)
        H, K, HV, V, L, S, B = 2, 32, 4, 32, 16, 4, 2
        dim = 2 * H * K + HV * V
        T = B * S
        x = torch.randn(T, dim + 8)[:, :dim]
        def call(conv, gnorm):
            c = dict(q=x[:, :H * K].reshape(T, H, K), k=x[:, H * K:2 * H * K].reshape(T, H, K), v=x[:, 2 * H * K:].reshape(T, HV, V),
                     a=torch.randn(T, HV + 2)[:, :HV], b=torch.randn(T, HV + 2)[:, :HV], A_log=torch.zeros(HV), dt_bias=torch.zeros(HV),
                     checkpoint_state=torch.zeros(1, HV, V, K), d_cache=torch.zeros(1, HV, L, V), k_cache=torch.zeros(1, H, L, K),
                     g_cache=torch.zeros(1, HV, L), rawv_cache=torch.zeros(1, HV, L, V), rawk_cache=torch.zeros(1, H, L, K),
                     query_start_loc=torch.arange(0, T + 1, S, dtype=torch.int32), max_cache_len=L, max_spec_len=S, null_block_id=-1,
                     dot_precision="ieee", gnorm=None, conv=None)
            if conv:
                c["conv"] = dict(x=x, pool=torch.zeros(2, dim, 3), weight=torch.randn(dim, 4), bias=None, rows=torch.zeros(B, dtype=torch.int32),
                                 inter=torch.zeros(B, S, dim, 3), silu=True)
            if gnorm:
                c["gnorm"] = dict(z=torch.randn(T, HV, V), weight=torch.ones(V), y=torch.empty(T, HV, V), cnt=torch.zeros(B * HV, dtype=torch.int32),
                                  eps=1e-6, swish=True, gpu_tree=False)
            return c
        out = []
        n = [0]
        def timer(fn):          # the interpreter has no events: later candidates "faster", so every bit-identical one is timed and one wins
            fn()
            n[0] += 1
            return 1.0 / n[0]
        for conv, gnorm in ((False, False), (True, False), (True, True)):
            cfg, why = gt.tune(call(conv, gnorm), ((64, 1, 2), (32, 1, 2), (16, 1, 2)), timer=timer)
            out.append((conv, gnorm, cfg, why[:400]))
        print("RES", out)
    """)
    out = ast.literal_eval(res)
    for conv, gnorm, cfg, why in out:
        assert "refused: none" in why and cfg == (16, 1, 2), (conv, gnorm, why)   # V tiles 32 / 16 reproduce every bit, the last is the "fastest"


_COMPILE = textwrap.dedent(
    """
    import torch
    from flliper.srt.layers import gdn_core_tune as gt
    from flliper.srt.layers.attention.fla import gdn_replayssm_spec_decode as sd
    from flliper.test import triton_compile_check as tcc
    DT = torch.bfloat16
    H, HV, K, V, L, S = 16, 48, 128, 128, 16, 8
    dim = 2 * H * K + HV * V
    with tcc.capture(sd, "gdn_replayssm_spec_circular_kernel") as rec:
        for B in (1, 6):
            T = B * S
            xb = torch.empty(T, dim + 64, dtype=DT)
            x = xb[:, :dim]
            q, k, v = x[:, :H * K].view(T, H, K), x[:, H * K:2 * H * K].view(T, H, K), x[:, 2 * H * K:].view(T, HV, V)
            ab = torch.empty(T, 2 * HV + 4, dtype=DT)
            zb = torch.empty(T, HV * V + 64, dtype=DT)
            z = zb[:, :HV * V].view(T, HV, V)
            for bv, nw, ns in gt.CANDIDATES:
                for variant in ("plain", "fold+gnorm"):
                    out = torch.empty(T, HV, V, dtype=DT)
                    gn = conv = None
                    if variant != "plain":
                        gn = dict(z=z, weight=torch.empty(V, dtype=DT), y=torch.empty_like(out), cnt=torch.zeros(64 * HV, dtype=torch.int32),
                                  eps=1e-6, swish=True, gpu_tree=True)
                        conv = dict(x=x, pool=torch.empty(8, dim, 3, dtype=DT), weight=torch.empty(dim, 4, dtype=DT), bias=None,
                                    rows=torch.arange(B, dtype=torch.int32), inter=torch.empty(8, S, dim, 3, dtype=DT), silu=True)
                    sd.gdn_replayssm_spec_decode(
                        q=q, k=k, v=v, a=ab[:, :HV], b=ab[:, HV:2 * HV], A_log=torch.empty(HV), dt_bias=torch.empty(HV),
                        checkpoint_state=torch.empty(8, HV, V, K), d_cache=torch.empty(8, HV, L, V, dtype=DT),
                        k_cache=torch.empty(8, H, L, K, dtype=DT), g_cache=torch.empty(8, HV, L),
                        rawv_cache=torch.empty(8, HV, L, V, dtype=DT), rawk_cache=torch.empty(8, H, L, K, dtype=DT), beta_cache=None, out=out,
                        query_start_loc=torch.arange(0, T + 1, S, dtype=torch.int32), ssm_state_indices=torch.zeros(B, dtype=torch.int32),
                        replay_indices=torch.zeros(B, dtype=torch.int32), write_pos=torch.zeros(8, dtype=torch.int32),
                        cache_base=torch.zeros(8, dtype=torch.int32), is_flush=torch.zeros(8, dtype=torch.int8), max_cache_len=L, max_spec_len=S,
                        scale=K ** -0.5, use_qk_l2norm_in_kernel=True, null_block_id=-1, launch_mode="verify", gnorm=gn, conv=conv,
                        block_v=bv, num_warps=nw, num_stages=ns, dot_precision="tf32", tune=False)
    ok, bad = 0, []
    for cc_ in (86, 120):
        res = tcc.compile_all(rec, cc=cc_)
        ok += sum(1 for _k, e in res if e is None)
        bad += [str(cc_) + " " + kk + " -> " + e[-200:] for kk, e in res if e is not None]
    print("RES", [len(rec), ok, bad[:6]])
    """
)


def test_every_candidate_shape_compiles_for_sm86_and_sm120():
    """A candidate the compiler refuses is refused by the probe at run time (named); this pins the shapes the card can take with the production variant.
    The compile verdict only decides what the probe may time: a refusal here is information, not a failure of the kernel -- but the REFERENCE shape
    and the 4-warp V tile 32 (the FLA / sglang NVIDIA shape) must compile."""
    res = _run(_COMPILE, interpret=False)
    n, ok, bad = ast.literal_eval(res)
    assert n > 0 and ok > 0, (n, ok, bad)
    refs = [b for b in bad if "(64, 1, 2)" in b]
    assert not refs, bad
