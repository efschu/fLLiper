# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1222 (v100, short passes): a prefill pass whose state is snapshotted (the prefix tree's track, a turn anchor) runs every kernel of the GDP mixer
once; only the recurrence stops at the snapshots. Before, the whole mixer ran once a part. No card here: the prompt kernels by their reference forms."""
import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.jit_kernel import gdp_prompt_basalt as gpb  # noqa: E402
from flliper.srt.models import mistral_large_5 as M  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402
from test_v100_gdp_conv_prep_1221 import _mixer  # noqa: E402

register_cpu_ci(est_time=20, suite="base-a-test-cpu")


class Kernels:
    """The JIT module's exports by their reference forms, counted."""

    def __init__(self):
        self.calls = []

    def gdp_prompt_gram(self, conv, ab, h, n):
        self.calls.append(("gram", int(conv.shape[0])))

    def gdp_prompt_scan(self, conv, ab, s0, s1, out, h, n):
        assert s0 is s1 and conv.is_contiguous() and ab.is_contiguous() and out.is_contiguous()
        out.copy_(gpb.scan_reference(conv, ab, s1, h, n))
        self.calls.append(("scan", int(conv.shape[0])))


@pytest.fixture
def card(monkeypatch):
    """The mixer on the prompt kernels' path, on the CPU."""
    k = Kernels()

    def conv_prep(*a):
        k.calls.append(("prep", int(a[0].shape[0])))
        return gpb.conv_prep_reference(*a)

    def gate_norm(*a):
        k.calls.append(("norm", int(a[0].shape[0])))
        return gpb.gate_norm_reference(*a)

    monkeypatch.setattr(gpb, "_jit_gdp_prompt_module", lambda: k)
    monkeypatch.setattr(gpb, "conv_prep", conv_prep)
    monkeypatch.setattr(gpb, "gate_norm", gate_norm)
    monkeypatch.setattr(gpb, "unfit", lambda *a: None)
    monkeypatch.setattr(M.GDPMixer, "prep_fits", lambda self, raw, gate: True)
    monkeypatch.setattr(M, "_CUT_ONCE_OFF", [None])
    monkeypatch.delenv("FLLIPER_ML5_GDP_CUT_ONCE", raising=False)
    return k


def pool(m, slots=8, seed=3):
    c = int(m.q_conv1d.shape[0]) + int(m.k_conv1d.shape[0]) + int(m.v_conv1d.shape[0])
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(slots, m.h, m.vd, m.kd, generator=g) * 0.05, torch.randn(slots, c, 3, generator=g).to(torch.bfloat16))


def run(m, x, bounds, fresh, track, once, monkeypatch):
    monkeypatch.setenv("FLLIPER_ML5_GDP_CUT_ONCE", "1" if once else "0")
    s, conv = pool(m)
    with torch.no_grad():
        y = m.extend_pool(x, s, conv, torch.arange(len(fresh)), bounds, fresh, track=track)
    return y, s, conv


CUTS = {"one": [30], "track and turn anchor": [17, 32], "given late first": [32, 17], "before the tail's width": [1, 2], "at the start": [0], "at the end": [40],
        "twice the same": [16, 16], "everywhere": [0, 5, 40]}


@pytest.mark.parametrize("name", list(CUTS))
@pytest.mark.parametrize("fresh", [True, False])
def test_outputs_snapshots_and_final_state_are_those_of_the_parts(card, monkeypatch, name, fresh):
    m = _mixer(monkeypatch)
    x = (torch.randn(47, 128, generator=torch.Generator().manual_seed(2)) * 0.5).to(torch.bfloat16)
    track = {0: [(c, torch.tensor([3 + j])) for j, c in enumerate(CUTS[name])]}
    ya, sa, ca = run(m, x, [0, 40, 47], [fresh, False], track, True, monkeypatch)
    once, card.calls[:] = list(card.calls), []
    yb, sb, cb = run(m, x, [0, 40, 47], [fresh, False], track, False, monkeypatch)
    assert M._rel_rms(ya, yb) < 2e-3                                        # the products of the whole pass and of its parts: bf16 rounding
    for i in range(8):
        assert M._rel_rms(sa[i], sb[i]) < 2e-3 and M._rel_rms(ca[i], cb[i]) < 2e-3, i
    inner = sorted({c for c in CUTS[name] if 0 < c < 40})
    assert [k for k, _ in once] == ["prep", "gram"] + ["scan"] * (len(inner) + 1) + ["norm"] + ["prep", "gram", "scan", "norm"]
    assert len([k for k, _ in card.calls if k == "prep"]) == len(inner) + 2


@pytest.mark.parametrize("cut", [1, 16, 30, 40])
def test_the_next_turn_on_an_anchor_of_the_new_way_is_what_a_fresh_pass_computes(card, monkeypatch, cut):
    """Through the pool, as the server goes: a turn leaves its anchor in a slot of the prefix tree, the next turn starts from that slot -- against the whole
    prompt computed fresh in one pass without any anchor, and against the next turn on an anchor of the old way."""
    m = _mixer(monkeypatch)
    x = (torch.randn(64, 128, generator=torch.Generator().manual_seed(6)) * 0.5).to(torch.bfloat16)
    got = {}
    for once in (True, False):
        monkeypatch.setenv("FLLIPER_ML5_GDP_CUT_ONCE", "1" if once else "0")
        s, conv = pool(m)
        with torch.no_grad():
            first = m.extend_pool(x[:40], s, conv, torch.tensor([0]), [0, 40], [True], track={0: [(cut, torch.tensor([5]))]})
            turn = m.extend_pool(x[cut:], s, conv, torch.tensor([5]), [0, 64 - cut], [False])
        got[once] = (first, turn, s[5].clone(), conv[5].clone())
    s, conv = pool(m)
    with torch.no_grad():
        fresh = m.extend_pool(x, s, conv, torch.tensor([0]), [0, 64], [True])
    for once, (first, turn, S, tail) in got.items():
        assert M._rel_rms(turn, fresh[cut:]) < 3e-3 and M._rel_rms(first, fresh[:40]) < 3e-3, once
        assert M._rel_rms(S, s[0]) < 3e-3 and M._rel_rms(tail, conv[0]) < 3e-3, once
    assert M._rel_rms(got[True][1], got[False][1]) < 3e-3


def test_the_products_run_once_a_pass(card, monkeypatch):
    m = _mixer(monkeypatch)
    x = torch.randn(40, 128).to(torch.bfloat16)
    n = []
    real = M.F.linear
    monkeypatch.setattr(type(M.F), "linear", staticmethod(lambda *a, **k: (n.append(1), real(*a, **k))[1]))
    counts = {}
    for track in (None, {0: [(17, torch.tensor([3])), (32, torch.tensor([4]))]}):
        for once in (True, False):
            n.clear()
            run(m, x, [0, 40], [False], track, once, monkeypatch)
            counts[track is not None, once] = len(n)
    assert counts[True, True] == counts[False, True] == counts[False, False] and counts[True, False] == 3 * counts[False, False], counts


def test_elsewhere_the_pass_runs_in_parts(card, monkeypatch):
    m = _mixer(monkeypatch)
    x = torch.randn(40, 128).to(torch.bfloat16)
    track = {0: [(17, torch.tensor([3]))]}
    want = run(m, x, [0, 40], [False], track, False, monkeypatch)
    for how in ("no prompt kernels", "no conv prep"):
        with monkeypatch.context() as mp:
            if how == "no conv prep":
                mp.setattr(M.GDPMixer, "prep_fits", lambda self, raw, gate: False)
            else:
                mp.setattr(gpb, "unfit", lambda *a: "device cpu (CUDA only)")
                m.__dict__.pop("_prompt_unfit_memo", None)
            card.calls.clear()
            y, s, c = run(m, x, [0, 40], [False], track, True, monkeypatch)
            m.__dict__.pop("_prompt_unfit_memo", None)
        assert M._rel_rms(y, want[0]) < 2e-2 and M._rel_rms(s[3], want[1][3]) < 2e-2 and M._rel_rms(c[3], want[2][3]) < 2e-3, how


def test_the_boot_check_holds_at_every_place_and_for_the_next_turn(card, monkeypatch):
    m = _mixer(monkeypatch)
    txt = M.gdp_cut_selftest(m, "cpu", rows=40, chunk=16)
    assert M._CUT_ONCE_OFF[0] is None and M.gdp_cut_once_on(), txt
    assert "anchors after ((1,), (40,), (16,), (16, 34), (0, 39))" in txt and "next turn" in txt and "one row off" in txt
    once = [c for c in card.calls if c == ("prep", 40)]
    assert len(once) == 1 + 5 + 1 + 1                                          # fresh, the five places in one pass; (40,) in parts, the turn from row 0


MUTANTS = {"every anchor a row late": lambda c, n: min(n, c + 1), "every anchor a row early": lambda c, n: max(0, c - 1),
           "the last one a row early": lambda c, n: c - (c == n), "the chunk's end a row late": lambda c, n: c + (c == 16)}


@pytest.mark.parametrize("name", list(MUTANTS))
def test_mutant_an_anchor_one_row_off_sends_the_passes_to_parts(card, monkeypatch, caplog, name):
    m = _mixer(monkeypatch)
    real = gpb.prompt_scan

    def off(conv, ab, a, d, state, h, n, prepared=False, cuts=(), at=None):
        rows = int(conv.shape[0])
        return real(conv, ab, a, d, state, h, n, prepared=prepared, cuts=[MUTANTS[name](int(c), rows) for c in cuts], at=at)

    monkeypatch.setattr(gpb, "prompt_scan", off)
    M.gdp_cut_selftest(m, "cpu", rows=40, chunk=16)
    assert not M.gdp_cut_once_on() and any("GDP-CUT-ONCE SELFTEST FAILED" in r.getMessage() for r in caplog.records)
    card.calls.clear()
    run(m, torch.randn(40, 128).to(torch.bfloat16), [0, 40], [False], {0: [(17, torch.tensor([3]))]}, True, monkeypatch)
    assert [k for k, _ in card.calls].count("prep") == 2                       # in parts, as before


def test_mutant_the_conv_tail_of_another_row_is_caught(card, monkeypatch):
    m = _mixer(monkeypatch)
    real = M.GDPMixer.new_tail
    monkeypatch.setattr(M.GDPMixer, "new_tail", staticmethod(lambda tail, raw, w=3: real(tail, raw[:-1] if 1 < int(raw.shape[0]) < 40 else raw, w)))
    M.gdp_cut_selftest(m, "cpu", rows=40, chunk=16)
    assert not M.gdp_cut_once_on()


def test_a_check_that_could_not_tell_one_row_is_no_proof(card, monkeypatch):
    m = _mixer(monkeypatch)
    real = gpb.scan_reference

    def frozen(conv, ab, state, h, n):                                         # a state no row moves: right and one row off look alike
        keep = state.clone()
        out = real(conv, ab, state, h, n)
        state.copy_(keep)
        return out

    monkeypatch.setattr(gpb, "scan_reference", frozen)
    txt = M.gdp_cut_selftest(m, "cpu", rows=40, chunk=16)
    assert not M.gdp_cut_once_on() and "one row off differs by 0.0e+00" in txt


def test_cuts_out_of_order_or_past_the_end_are_refused(card):
    c, a = torch.zeros(4, 2 * (4 * 128 + 3 * 64)), torch.zeros(4, gpb.ab_width(2, 3))
    for bad in ([3, 2], [5]):
        with pytest.raises(ValueError, match="cuts"):
            gpb.prompt_scan(c, a, None, None, torch.zeros(2, 64, 128), 2, 3, prepared=True, cuts=bad, at=lambda j, s: None)


def test_the_running_server_can_turn_it():
    from flliper.srt import formhp_pf2b_switches as S

    assert "FLLIPER_ML5_GDP_CUT_ONCE" in S.NAMES
