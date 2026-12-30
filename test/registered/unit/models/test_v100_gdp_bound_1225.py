# SPDX-License-Identifier: Apache-2.0
"""v100-1225: the prompt kernels of the gated DeltaProduct for a model whose decay has a lower bound (Mistral 5 Flash, params.json ``gdp.decay.lower_bound`` -20; the Nano names none).

Until now such a model kept the expansion to three steps a token and fla's kernels, and a pass with a snapshot ran every kernel of the mixer once a part. The bound is one line in the two
kernels that make the rows ready; the reference puts it on the LOG decay, behind the softplus and the head's factor. The kernels run here from their own text (gdp_prompt_sim.py). No card."""
from __future__ import annotations

import logging
import math
import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import gdp_prompt_sim as sim  # noqa: E402
import nc_ref as R  # noqa: E402
from flliper.jit_kernel import gdp_prompt_basalt as gpb  # noqa: E402
from flliper.srt import formhp_pf2b_switches as SW  # noqa: E402
from flliper.srt import formhp_pf_overlap as PFO  # noqa: E402
from flliper.srt.configs.mistral_large_5 import mistral_large_5_config_from_params  # noqa: E402
from flliper.srt.models import mistral_large_5 as M  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

BOUND = -20.0
BASALT = "expf(g < lower ? lower : g)"


@pytest.fixture(scope="module")
def lib(tmp_path_factory):
    return sim.build(tmp_path_factory.mktemp("gdp"))


def mixer(monkeypatch, bound=BOUND, sharp=True):
    """A mixer of the kernels' geometry from the model's own kind of parameters. ``sharp``: decays from hardly any to far below the bound."""
    monkeypatch.setenv("FLLIPER_ML5_MXFP8", "0")
    p = R.small_params(dim=128)
    p["gdp"] = dict(p["gdp"], n_qk_heads=2, n_v_heads=2, qk_head_dim=gpb.GDP_K, v_head_dim=gpb.GDP_V, conv_kernel_size=4, num_householder=3,
                    decay={"activation": "softplus", "lower_bound": bound})
    m = M.GDPMixer(mistral_large_5_config_from_params(p), torch.bfloat16)
    g = torch.Generator().manual_seed(7)
    with torch.no_grad():
        for n, par in m.named_parameters():
            par.copy_((torch.randn(par.shape, generator=g, dtype=torch.float32) * (0.5 if "conv1d" in n else 0.2)).to(par.dtype))
        if sharp:
            m.w_decay.mul_(20.0)
            m.A_log.copy_(torch.tensor([0.0, 1.5]))
            m.dt_bias.copy_(torch.tensor([-4.0, -2.0]))
    return m


@pytest.fixture
def card(lib, monkeypatch):
    """The mixer's way on a card, on the host: the kernels from their own text behind the wrappers of the tree."""
    mod = sim.Module(lib)
    monkeypatch.setattr(gpb, "_jit_gdp_prompt_module", lambda: mod)
    monkeypatch.setattr(gpb, "unfit", lambda *a: None)
    monkeypatch.setattr(M.GDPMixer, "prep_fits", lambda self, raw, gate: M.gdp_conv_prep_on() and self.prompt_unfit(raw.device) is None)
    monkeypatch.setattr(M, "_CUT_ONCE_OFF", [None])
    monkeypatch.setattr(M, "_PROMPT_SCAN_OFF", [None])
    monkeypatch.setattr(M, "_WAYS_OFF", {})
    monkeypatch.setattr(PFO, "_TURN_CUT", {"backend": True, "off": None, "live": None})
    for name in ("GDP_PROMPT_SCAN", "GDP_CONV_PREP", "GDP_CUT_ONCE"):
        monkeypatch.delenv("FLLIPER_ML5_" + name, raising=False)
    return mod


def rule(logits, a_log, dt_bias, bound):
    """The reference's decay (vllm mistral_large5/nvidia/gdp.py compute_log_decay), float64."""
    g = -a_log.double().exp() * F.softplus(logits.double() + dt_bias.double())
    return torch.exp(g if bound is None else g.clamp_min(bound))


# ------------------------------------------------------------------------------------------------- the decays
@pytest.mark.parametrize("bound", [None, BOUND, -0.5])
def test_both_kernels_hold_the_log_decay_where_the_reference_does(card, monkeypatch, bound):
    m = mixer(monkeypatch, bound)
    h, r, rows, cols = 2, 3, 37, 2 * (gpb.GDP_K * 4 + gpb.GDP_V * 3)
    g = torch.Generator().manual_seed(1)
    logits = torch.randn(rows, h, generator=g, dtype=torch.float32) * 6.0
    logits[:2] = M.decay_bound_rows(m.A_log, m.dt_bias, bound or BOUND)
    logits[2] = torch.tensor([60.0, 90.0])
    beta, raw = torch.randn(rows, h * r, generator=g, dtype=torch.float32), torch.randn(rows, cols, generator=g, dtype=torch.float32).to(torch.bfloat16)
    want = rule(logits, m.A_log, m.dt_bias, bound)
    if bound is not None:
        assert int((want == math.exp(bound)).sum()) > 4 and int((want > 1.01 * math.exp(bound)).sum()) > 4, "decays at the bound and above it"
    ab = gpb.ab_rows(logits, beta, h, r)
    conv = gpb.conv_prep(raw, m._conv_taps32(raw.device), torch.zeros(3, cols), ab, m.A_log, m.dt_bias, h, r, m.lower)
    ref = gpb.ab_rows(logits, beta, h, r)
    conv_ref = gpb.conv_prep_reference(raw, m._conv_taps32(raw.device), torch.zeros(3, cols), ref, m.A_log, m.dt_bias, h, r, m.lower)
    c2, a2 = conv.clone(), gpb.ab_rows(logits, beta, h, r)
    card.gdp_prompt_prep(c2, a2, m.A_log, m.dt_bias, h, r, gpb.decay_bound(m.lower))
    for name, got in (("conv prep", ab), ("prep", a2), ("the form in torch", ref)):
        seen = want > 1e-30                                                        # (below, FP32 has no digits left)
        assert float(((got[:, :h].double() - want).abs() / want)[seen].max()) < 2e-5, name
        assert float((got[:, h:h * (1 + r)] - torch.sigmoid(beta)).abs().max()) < 1e-6, name
    assert M._rel_floor(conv, conv_ref) < 1e-5
    assert [c for c in card.calls] == [("conv_prep", rows, -math.inf if bound is None else bound), ("prep", rows, -math.inf if bound is None else bound)]


def test_the_distance_of_a_decay_that_is_no_number_is_none_a_check_lets_through(monkeypatch):
    m = mixer(monkeypatch)
    logits = M.decay_bound_rows(m.A_log, m.dt_bias, BOUND)
    ab = rule(logits, m.A_log, m.dt_bias, BOUND).float()
    assert M.decay_bound_distance(ab, m.A_log, m.dt_bias, logits, BOUND) < 1e-6
    assert float(ab[0].min()) == pytest.approx(math.exp(BOUND), rel=1e-6) and float(ab[1].min()) == pytest.approx(math.exp(BOUND / 2), rel=1e-3)
    ab[1, 1] = float("nan")
    assert M.decay_bound_distance(ab, m.A_log, m.dt_bias, logits, BOUND) == math.inf


def test_a_model_without_a_bound_gets_the_numbers_it_had(lib):
    x = np.concatenate([np.random.default_rng(0).normal(0, s, 200000) for s in (1.0, 30.0, 3000.0)] + [[0.0, -0.0, np.inf, -np.inf, np.nan, 3e38, -3e38, 1e-40, 20.0, 88.7, 89.0]]).astype(np.float32)
    now, before = np.empty_like(x), np.empty_like(x)
    p = lambda a: a.ctypes.data_as(sim.ctypes.c_void_p)  # noqa: E731
    f = sim.ctypes.c_float
    for a_log, dt in ((0.0, 0.0), (2.7, -4.5), (-1.0, 3.0)):
        lib.sim_decays(p(x), f(a_log), f(dt), f(-math.inf), p(now), p(before), len(x))
        assert (now.view(np.uint32) == before.view(np.uint32)).all()
        lib.sim_decays(p(x), f(a_log), f(dt), f(BOUND), p(now), p(before), len(x))
        held = before < np.float32(math.exp(BOUND)) * np.float32(0.99999)
        assert held.any() and np.allclose(now[held], math.exp(BOUND), rtol=1e-6, atol=0) and (now[~held & ~np.isnan(x)] == before[~held & ~np.isnan(x)]).all()
        assert np.isnan(now[np.isnan(x)]).all(), "a logit that is no number is not turned into a decay"
    assert gpb.decay_bound(None) == -math.inf and gpb.decay_bound(-20) == -20.0


# ------------------------------------------------------------------------------------------------- a pass about 256 rows, whole and cut
def pool(m, slots=6):
    c = int(m.q_conv1d.shape[0]) + int(m.k_conv1d.shape[0]) + int(m.v_conv1d.shape[0])
    return torch.zeros(slots, m.h, m.vd, m.kd), torch.zeros(slots, c, 3, dtype=torch.bfloat16)


def close(a, b, tol=4e-3):
    return M._rel_rms(a, b) < tol


@pytest.mark.parametrize("rows", [255, 256, 257, 319])
def test_a_prompt_about_256_rows_ends_in_one_state_whole_cut_and_in_two_passes(card, monkeypatch, rows):
    """The prefix tree's snapshot lies at the last multiple of 64 a pass reaches: for 256 to 319 tokens at 256. Beside the kernels in one pass: the pass in two parts, the prompt in two
    passes with the state in the pool between them, and the way until now (the expansion through the step rule, the log decay clamped by torch)."""
    m = mixer(monkeypatch)
    x = (torch.randn(rows, 128, generator=torch.Generator().manual_seed(rows)) * 0.5).to(torch.bfloat16)
    cut = rows // 64 * 64
    assert (cut == 256) == (rows >= 256)
    track, slot = {0: (cut, torch.tensor([5]))}, torch.tensor([0])

    def run(track, how="", pieces=None):
        monkeypatch.setenv("FLLIPER_ML5_GDP_CUT_ONCE", "0" if how == "parts" else "1")
        monkeypatch.setenv("FLLIPER_ML5_GDP_PROMPT_SCAN", "0" if how == "before" else "1")
        card.calls.clear()
        s, conv = pool(m)
        with torch.no_grad():
            if pieces is None:
                y = m.extend_pool(x, s, conv, slot, [0, rows], [True], track=track)
            else:
                y = torch.cat([m.extend_pool(x[a:b], s, conv, slot, [0, b - a], [a == 0]) for a, b in pieces if b > a])
        return y, s, conv, list(card.calls)

    y0, s0, c0, calls0 = run(None)
    assert calls0 == [("conv_prep", rows, BOUND), ("gram", rows, None), ("scan", rows, None), ("gate_norm", rows, None)]
    y1, s1, c1, calls1 = run(track)
    left = [("scan", rows - cut, None)] if rows > cut else []
    assert calls1 == [("conv_prep", rows, BOUND), ("gram", rows, None), ("scan", cut, None)] + left + [("gate_norm", rows, None)], "once, but for the recurrence"
    y2, s2, c2, calls2 = run(track, "parts")
    assert [k for k in calls2 if k[0] == "conv_prep"] == [("conv_prep", cut, BOUND)] + ([("conv_prep", rows - cut, BOUND)] if left else [])
    y3, s3, c3, _ = run(None, pieces=[(0, cut), (cut, rows)])
    y4, s4, c4, calls4 = run(track, "before")
    assert not calls4, "the way until now runs none of these kernels"
    for name, (y, s, c) in {"cut": (y1, s1, c1), "in parts": (y2, s2, c2), "two passes": (y3, s3, c3), "before": (y4, s4, c4)}.items():
        assert close(y, y0) and close(s[0], s0[0]) and close(c[0], c0[0]), (name, M._rel_rms(y, y0), M._rel_rms(s[0], s0[0]))
    for name, s, c in (("in parts", s2, c2), ("before", s4, c4)):
        assert close(s1[5], s[5]) and close(c1[5], c[5]), (name, M._rel_rms(s1[5], s[5]))
    assert float(s0[0].abs().max()) > 0.01 and M._rel_rms(s1[5], s0[0]) > 0.05 or rows == 256, "a state some rows earlier is another one"


def guarded(*shape, dtype=torch.float32, guard=4096):
    """A buffer in the middle of a larger one; -> (it, a function that says whether what lies around it is as it was)."""
    n = math.prod(shape)
    whole = torch.full((n + 2 * guard,), -7.25, dtype=dtype)
    return whole[guard:guard + n].view(*shape), lambda: bool((whole[:guard] == -7.25).all() and (whole[guard + n:] == -7.25).all())


@pytest.mark.parametrize("h", [40, 24])
def test_the_models_own_geometry(card, h):
    """The 40 heads of the model with the bound (and the 24 of the one without): the four kernels of a pass against their forms in torch, and nothing written beside what is theirs."""
    r, rows, bound = 3, 17, BOUND if h == 40 else None
    cols, width = h * (gpb.GDP_K * 4 + gpb.GDP_V * 3), gpb.ab_width(h, 3)
    g = torch.Generator().manual_seed(h)
    f32 = lambda *s, sc=1.0: torch.randn(*s, generator=g, dtype=torch.float32) * sc  # noqa: E731
    raw, taps, tail, gate = f32(rows, cols + 64).to(torch.bfloat16)[:, 64:], f32(cols, 4, sc=0.5), f32(3, cols), f32(rows, h * gpb.GDP_V + 32).to(torch.bfloat16)[:, 32:]
    logits, beta, a_log, dt, w = f32(rows, h, sc=6.0), f32(rows, h * r), f32(h, sc=0.7), f32(h) - 1.0, f32(h * gpb.GDP_V)
    (conv, c_ok), (ab, a_ok), (s, s_ok), (o, o_ok), (y, y_ok) = (guarded(rows, cols), guarded(rows, width), guarded(h, gpb.GDP_V, gpb.GDP_K), guarded(rows, h * gpb.GDP_V),
                                                                 guarded(rows, h * gpb.GDP_V, dtype=torch.bfloat16))
    ab.copy_(gpb.ab_rows(logits, beta, h, r))
    ref, s_ref = ab.clone(), f32(h, gpb.GDP_V, gpb.GDP_K, sc=0.05)
    s.copy_(s_ref)
    card.gdp_prompt_conv_prep(raw, taps, tail, conv, ab, a_log, dt, h, r, gpb.decay_bound(bound))
    conv_ref = gpb.conv_prep_reference(raw, taps, tail, ref, a_log, dt, h, r, bound)
    assert M._rel_floor(conv, conv_ref) < 1e-5 and M._rel_floor(ab[:, :h * (1 + r)], ref[:, :h * (1 + r)]) < 1e-5
    card.gdp_prompt_gram(conv, ab, h, r)
    card.gdp_prompt_scan(conv[:9], ab[:9], s, s, o[:9], h, r)
    card.gdp_prompt_scan(conv[9:], ab[9:], s, s, o[9:], h, r)
    o_ref = gpb.scan_reference(conv_ref, ref, s_ref, h, r)
    assert M._rel_floor(o, o_ref) < 2e-5 and M._rel_floor(s, s_ref) < 2e-5
    card.gdp_prompt_gate_norm(o, gate, w, 1e-5, h, y)
    assert M._bf16_steps(y, gpb.gate_norm_reference(o, gate, w, 1e-5, h))[1] <= 1.0 + 1e-6
    assert all(ok() for ok in (c_ok, a_ok, s_ok, o_ok, y_ok))
    assert M._rel_floor(torch.log(ab[:, :h]), torch.log(rule(logits, a_log, dt, bound)).float()) < 1e-5 or bound is None


def test_the_bound_changes_a_state_that_would_be_forgotten(card, monkeypatch):
    """With a bound as weak as -0.5 the clamp is seen in the numbers of a pass: the kernels follow the reference there, too."""
    x = (torch.randn(70, 128, generator=torch.Generator().manual_seed(3)) * 0.5).to(torch.bfloat16)
    got = {}
    for bound in (-0.5, None):
        m = mixer(monkeypatch, bound)
        for scan in ("1", "0"):
            monkeypatch.setenv("FLLIPER_ML5_GDP_PROMPT_SCAN", scan)
            s, conv = pool(m)
            with torch.no_grad():
                got[bound, scan] = (m.extend_pool(x, s, conv, torch.tensor([0]), [0, 70], [True]), s[0].clone())
    for bound in (-0.5, None):
        assert all(close(a, b) for a, b in zip(got[bound, "1"], got[bound, "0"])), bound
    assert M._rel_rms(got[-0.5, "1"][1], got[None, "1"][1]) > 0.1


# ------------------------------------------------------------------------------------------------- the start's checks
def test_the_starts_checks_run_through_on_the_kernels(card, monkeypatch, caplog):
    m = mixer(monkeypatch)
    monkeypatch.setattr(PFO, "_TURN_CUT", {"backend": True, "off": "until it did", "live": None})
    with caplog.at_level(logging.INFO), torch.no_grad():
        assert M.gdp_prompt_checks(m, torch.device("cpu")) is None
    text = [r.getMessage() for r in caplog.records]
    for mark in ("GDP-PROMPT-SCAN SELFTEST OK", "GDP-CONV-PREP SELFTEST OK", "GDP-CUT-ONCE SELFTEST OK", "GDP-RANGE-CUT SELFTEST OK"):
        assert sum(mark in t for t in text) == 1, (mark, text)
    assert all("log decays held at -20" in t for t in text if "PROMPT-SCAN" in t or "CONV-PREP" in t)
    assert {c[2] for c in card.calls if c[0] in ("prep", "conv_prep")} == {BOUND}
    assert PFO.turn_cut_on()
    monkeypatch.setenv("FLLIPER_ML5_GDP_PROMPT_SCAN", "0")                          # turned in the running server
    assert not PFO.turn_cut_on() and "=0" in m.prompt_unfit(torch.device("cpu"))
    monkeypatch.setenv("FLLIPER_ML5_GDP_PROMPT_SCAN", "1")
    assert PFO.turn_cut_on() and m.prompt_unfit(torch.device("cpu")) is None


WRONG = {"no bound": (BASALT, "expf(g)"), "the bound before the head's factor": (
    "    const float g = -expf(a_log) * softplusf(x + dt_bias);\n    return expf(g < lower ? lower : g);",
    "    const float t = -softplusf(x + dt_bias);\n    return expf(expf(a_log) * (t < lower ? lower : t));"), "another bound": (BASALT, "expf(g < lower ? lower - 1.0f : g)")}


@pytest.mark.parametrize("fault", list(WRONG))
@pytest.mark.parametrize("prep", ["1", "0"])
def test_a_wrong_bound_sends_a_bounded_model_back_to_the_way_it_ran_on(lib, card, monkeypatch, caplog, tmp_path, fault, prep):
    monkeypatch.setenv("FLLIPER_ML5_GDP_CONV_PREP", prep)
    wrong = sim.Module(sim.build(tmp_path, [WRONG[fault]]))
    monkeypatch.setattr(gpb, "_jit_gdp_prompt_module", lambda: wrong)
    m = mixer(monkeypatch)
    with caplog.at_level(logging.INFO), torch.no_grad():
        why = M.gdp_prompt_checks(m, torch.device("cpu"))
        assert why and "prepared decays" in why and M._PROMPT_SCAN_OFF[0] == why == m.prompt_unfit(torch.device("cpu"))
        assert [r.levelname for r in caplog.records if "GDP-PROMPT-SCAN SELFTEST FAILED" in r.getMessage()] == ["ERROR"]
        assert not M.gdp_prompt_scan_on() and not PFO.turn_cut_on()
        wrong.calls.clear()
        s, conv = pool(m)
        m.extend_pool(torch.randn(70, 128).to(torch.bfloat16), s, conv, torch.tensor([0]), [0, 70], [True], track={0: (64, torch.tensor([5]))})
    assert not wrong.calls and float(s[0].abs().max()) > 0 and float(s[5].abs().max()) > 0


def test_each_of_the_two_kernels_is_judged_by_its_own_check(card, monkeypatch, caplog, tmp_path):
    """The conv prep alone without the bound: the scan's check, which makes its rows ready with the other kernel, has nothing to say -- and the prefill goes back to that kernel, not to the
    expansion + fla: it was just checked with the bound. A pass with a turn anchor does not overlap: its check runs on the kernel that failed."""
    line = "                abr[i] = i < heads ? gdp_decay(x, a_log[i], dt_bias[i], lower)"
    wrong = sim.Module(sim.build(tmp_path, [(line, line.replace("gdp_decay(x, a_log[i], dt_bias[i], lower)", "expf(-expf(a_log[i]) * softplusf(x + dt_bias[i]))"))]))
    monkeypatch.setattr(gpb, "_jit_gdp_prompt_module", lambda: wrong)
    m = mixer(monkeypatch)
    with torch.no_grad():
        assert "log decays held at -20" in M.gdp_prompt_scan_selftest(m, "cpu", rows=24)
        with pytest.raises(RuntimeError, match="GDP-CONV-PREP SELFTEST: the prepared decays"):
            M.gdp_conv_prep_selftest(m, "cpu", rows=24)
        PFO.turn_cut_off("the snapshot's self-test did not run")                    # (as the start does before its checks)
        with caplog.at_level(logging.INFO):
            assert M.gdp_prompt_checks(m, torch.device("cpu")) is None
        assert "prepared decays" in M._WAYS_OFF["GDP-CONV-PREP"] and M.gdp_prompt_scan_on() and not M.gdp_conv_prep_on() and not PFO.turn_cut_on()
        assert [r.levelname for r in caplog.records if "GDP-CONV-PREP SELFTEST FAILED" in r.getMessage()] == ["ERROR"]
        wrong.calls.clear()
        m._prompt_delta(*gpb.pack_rows(torch.randn(9, 1408), torch.randn(9, 2), torch.randn(9, 6), 2, 3), None)      # (what a prefill pass runs then)
    assert {c[0] for c in wrong.calls} & {"prep", "conv_prep"} == {"prep"} and [c[2] for c in wrong.calls if c[0] == "prep"] == [BOUND]


def test_a_model_without_a_bound_stops_the_start_as_before(card, monkeypatch, tmp_path):
    wrong = sim.Module(sim.build(tmp_path, [("float o = decay * x[N];", "float o = x[N];")]))
    monkeypatch.setattr(gpb, "_jit_gdp_prompt_module", lambda: wrong)
    with torch.no_grad(), pytest.raises(RuntimeError, match="against the FP32 step rule"):
        M.gdp_prompt_checks(mixer(monkeypatch, None, sharp=False), torch.device("cpu"))
    assert M._PROMPT_SCAN_OFF == [None]
    why = None
    with torch.no_grad():
        why = M.gdp_prompt_checks(mixer(monkeypatch, sharp=False), torch.device("cpu"))
    assert why and "against the FP32 step rule" in why


def test_the_check_holds_what_it_books(card, monkeypatch):
    """The ledger's post of the start's checks against the bytes that lived at once (the tensors of the forms and of the rows; what a kernel holds itself is shared memory)."""
    from torch.utils._python_dispatch import TorchDispatchMode
    from torch.utils._pytree import tree_leaves
    from weakref import finalize

    class Live(TorchDispatchMode):
        now = top = 0
        seen = {}

        def gone(self, key, n):
            self.now -= n
            self.seen.pop(key, None)

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            out = func(*args, **(kwargs or {}))
            for t in tree_leaves(out):
                if isinstance(t, torch.Tensor):
                    st = t.untyped_storage()
                    if st._cdata not in self.seen:
                        n = st.nbytes()
                        self.seen[st._cdata] = finalize(st, self.gone, st._cdata, n)
                        self.now += n
                        self.top = max(self.top, self.now)
            return out

    m, rows = mixer(monkeypatch), 128
    tops = []
    for check in (M.gdp_prompt_scan_selftest, M.gdp_conv_prep_selftest):
        live = Live()
        live.seen = {}
        with torch.no_grad(), live:
            check(m, torch.device("cpu"), rows=rows)
        tops.append(live.top / (rows * m.h))
    assert 5000 < max(tops) <= M.GDP_SELFTEST_BYTES, tops
    assert M.gdp_selftest_mib(m, 384) * (1 << 20) >= 384 * m.h * max(tops)


# ------------------------------------------------------------------------------------------------- where they run
def test_what_the_parameters_say_reaches_the_kernels_and_what_makes_no_sense_does_not(card, monkeypatch):
    x = torch.randn(9, 128).to(torch.bfloat16)
    for bound, given in ((BOUND, BOUND), (None, -math.inf), (-3.25, -3.25)):
        m = mixer(monkeypatch, bound)
        assert m.lower == bound and m.prompt_unfit(torch.device("cpu")) is None
        for prep in ("1", "0"):                                                    # both ways of making the rows ready
            monkeypatch.setenv("FLLIPER_ML5_GDP_CONV_PREP", prep)
            card.calls.clear()
            with torch.no_grad():
                if prep == "1":
                    m.forward(x)
                else:
                    conv, ab = gpb.pack_rows(torch.randn(9, 1408), torch.randn(9, 2), torch.randn(9, 6), 2, 3)
                    m._prompt_delta(conv, ab, None)
            assert [c[2] for c in card.calls if c[0] == ("conv_prep" if prep == "1" else "prep")] == [given]
    monkeypatch.setenv("FLLIPER_ML5_GDP_CONV_PREP", "1")
    for bad in (0.0, 1.0, float("nan")):
        m = mixer(monkeypatch)
        m.lower = bad
        assert "no negative number" in m.prompt_unfit(torch.device("cpu"))


def test_the_switch_is_one_the_running_server_turns():
    assert "FLLIPER_ML5_GDP_PROMPT_SCAN" in SW.NAMES
