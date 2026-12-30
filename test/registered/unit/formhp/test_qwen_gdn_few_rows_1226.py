# SPDX-License-Identifier: Apache-2.0
"""FORMHP-GDN-PROMPT with few rows of one request beside many of another: several short ones around a long one, with states kept inside the pass; and what is left of the first request in the last range of a pass that is
computed in ranges, down to a single row (a pass is cut in its first request only, on the 64-row grid). The kernels are the step-by-step stand-ins of test_formhp_qwen_gdn_prompt_1223, the backend and its pool are the server's."""
import types

import pytest
import torch

import test_formhp_qwen_gdn_prompt_1223 as T
import test_formhp_qwen_turn_cut_1223 as turn
from flliper.jit_kernel import gdn_prompt_basalt as K
from flliper.srt import formhp_pf_overlap as pfo
from flliper.srt.model_executor.forward_context import ForwardContext, forward_context
from flliper.test.ci.ci_register import register_cpu_ci
from test_formhp_qwen_gdn_prompt_1223 import steps  # noqa: F401
from test_formhp_qwen_turn_cut_1223 import _env as turn_env  # noqa: F401

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

near = lambda a, b, t=2e-3: float((a.double() - b.double()).norm() / b.double().norm().clamp_min(1e-30)) < t  # noqa: E731


def _window(c, before, reqs, r, n):
    """The three inputs in front of row ``n`` of request ``r``'s slice: its own rows and, where they are fewer, the end of the window it came with."""
    at = sum(m for _p, m in reqs[:r])
    h = before.conv[5 + r].float() * (1.0 if reqs[r][0] > 0 else 0.0)
    return torch.cat((h, c["qkvz"][at: at + n, :K.QKV].float().t()), 1)[:, -3:]


@pytest.mark.parametrize("reqs,track,turns", [
    ([(128, 585), (0, 55), (64, 54), (0, 57)], [True, False, False, False], [(0, 128 + 320)]),
    ([(0, 55), (64, 2), (128, 585), (0, 1), (192, 57)], [False, False, True, False, False], [(2, 128 + 64)]),
    ([(0, 3), (64, 63), (128, 640), (0, 64), (64, 65)], [False, False, True, True, True], []),
], ids=lambda v: "+".join(str(n) for _p, n in v) if v and isinstance(v[0], tuple) and len(v) > 1 else None)
def test_several_short_requests_around_a_long_one_with_states_kept_inside_the_pass(turn_env, steps, monkeypatch, reqs, track, turns):  # noqa: F811
    from flliper.srt.layers import gdn_prompt as gp

    c, pool, be, fb = T._world(reqs, turns=turns, track=track)
    monkeypatch.setattr(gp, "_on_card", lambda t: True)
    monkeypatch.setattr(gp, "MIN_ROWS", 64)
    monkeypatch.setattr(gp.PromptState, "ok", True)
    monkeypatch.setattr(gp.PromptState, "few", True)
    before = types.SimpleNamespace(conv=pool.conv.clone(), ssm=pool.ssm.clone())
    md = be.forward_metadata
    rows = [sum(n for _p, n in reqs[:r]) for r in range(len(reqs) + 1)]
    if md.track_conv_indices is not None:                                      # every kept window lies inside one slice
        for w in md.track_conv_indices.tolist():
            assert any(rows[r] <= w[0] and w[2] < rows[r + 1] and w == list(range(w[0], w[0] + 3)) for r in range(len(reqs))), w
    with forward_context(ForwardContext(attn_backend=be)):
        out = gp.maybe(T._mixer(c), c["qkvz"], c["ba"], fb)
    assert out is not None and gp.PromptState.chained == 0
    for r, (_p, n) in enumerate(reqs):
        _w, st, normed = T._after(c, before, reqs, r, n)
        assert torch.equal(pool.conv[5 + r].float(), _window(c, before, reqs, r, n)), f"the window request {r} leaves"
        assert near(pool.ssm[5 + r], st) and near(out[rows[r]: rows[r + 1]], normed, 5e-3), r
    want = [(20 + r, r, n // 64 * 64) for r, (_p, n) in enumerate(reqs) if track[r]] + [(30 + k, r, x - reqs[r][0]) for k, (r, x) in enumerate(turns)]
    for slot, r, n in want:
        _w, st, _ = T._after(c, before, reqs, r, n)
        assert n >= 64 and torch.equal(pool.conv[slot].float(), _window(c, before, reqs, r, n)) and near(pool.ssm[slot], st), slot
    rest = [i for i in range(turn.SLOTS) if i not in {5 + r for r in range(len(reqs))} | {s for s, _r, _n in want}]
    assert torch.equal(pool.ssm[rest], before.ssm[rest]) and torch.equal(pool.conv[rest], before.conv[rest])


@pytest.mark.parametrize("rest", [1, 2, 3, 63, 64, 65, 130])
def test_what_is_left_of_the_first_request_in_the_last_range(turn_env, steps, monkeypatch, rest):  # noqa: F811
    """The pass whole and in two ranges (build_children_multi, as in the server): the same rows, states, windows and kept states."""
    from flliper.srt.layers import gdn_prompt as gp

    m = 128
    reqs, track = [(64, m + rest), (0, 200), (64, 5)], [True, True, False]
    monkeypatch.setattr(gp, "_on_card", lambda t: True)
    monkeypatch.setattr(gp.PromptState, "ok", True)
    monkeypatch.setattr(gp.PromptState, "few", True)
    got = []
    for cut in (False, True):
        c, pool, be, fb = T._world(reqs, turns=[], track=track)
        mixer = T._mixer(c)
        with forward_context(ForwardContext(attn_backend=be)):
            if not cut:
                out = gp.serve(mixer, c["qkvz"], c["ba"], fb, be, list(fb.extend_seq_lens_cpu))
            else:
                outs, at = [], 0
                for ch in pfo.build_children_multi(fb, m, track_chunk=64):
                    lens = [int(x) for x in ch.extend_seq_lens_cpu]
                    n = sum(lens)
                    be.init_forward_metadata(ch)
                    if be.forward_metadata.track_conv_indices is not None:
                        base = [sum(lens[:i]) for i in range(len(lens) + 1)]
                        for w in be.forward_metadata.track_conv_indices.tolist():
                            assert any(base[i] <= w[0] and w[2] < base[i + 1] for i in range(len(lens))), (lens, w)
                    o = gp.serve(mixer, c["qkvz"][at: at + n], c["ba"][at: at + n], ch, be, lens)
                    assert o is not None
                    outs.append(o)
                    at += n
                assert len(outs) == 2
                out = torch.cat(outs)
        got.append((out.clone(), pool.conv.clone(), pool.ssm.clone()))
    (o0, c0, s0), (o1, c1, s1) = got
    assert torch.equal(c0, c1), [i for i in range(turn.SLOTS) if not torch.equal(c0[i], c1[i])]
    assert near(s1, s0) and near(o1, o0, 5e-3)
