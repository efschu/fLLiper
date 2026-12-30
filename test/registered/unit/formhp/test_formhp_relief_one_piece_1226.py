# SPDX-License-Identifier: Apache-2.0
"""A prompt pass of ONE sub-chunk that is relieved: the card behind the slow link sits it out, a partner card computes its experts.

A partner card runs such a pass from its recorded pieces, which know nothing of the relief, unless the first layer's row is armed at its first request (``PfReliefPeer.may_share``). It is off unless
``FLLIPER_FORMHP_PF_RELIEF_MIN_CHUNKS`` says 1; here the real host, partner threads, relief, table and exchange run it, the partner's choice of its way as ``formhp_peer_pfgraph.serve_window`` makes it."""
from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest
import torch

import test_formhp_pfovl_1026 as ovl
import test_formhp_qwen_sit_out_part_1223 as q19
from flliper.srt.layers.moe import formhp_pf_relief as pr
from flliper.test.ci.ci_register import register_cpu_ci
from test_formhp_qwen_sit_out_part_1223 import FAST, L, OWNER, SLOW, rigs  # noqa: F401  (rigs: the fixture)

register_cpu_ci(est_time=20, suite="stage-a-test-cpu")


def _recorded(r):
    """``r.way``: how often the partner card ran a pass from Python and how often from its recorded pieces -- those compute what the card holds and nothing else."""
    rp, chunks, state, r.way = r.rp, {}, {"on": True}, {"python": 0, "recorded": 0}
    begin, end, ask = rp.begin, rp.end_window, r.host._pf_sit_out

    def asked(round_no, layer, T, n_chunks, *a, **k):
        if layer == 0:
            chunks[round_no] = n_chunks
        return ask(round_no, layer, T, n_chunks, *a, **k)

    def begin_(round_no, layer):
        if layer == 0:
            state["on"] = rp.may_share(round_no, chunks[round_no])
            r.way["python" if state["on"] else "recorded"] += 1
        return begin(round_no, layer) if state["on"] else None

    r.host._pf_sit_out, rp.begin, rp.end_window = asked, begin_, lambda *a: end(*a) if state["on"] else None
    return r


def _on(monkeypatch):
    """In the running server, by the switch file."""
    for k, v in ((pr.ENV_MIN_CHUNKS, "1"), (pr.ENV_FROM_ROWS, "1"), (pr.ENV_ALL_ROWS, "4000")):
        monkeypatch.setenv(k, v)


@pytest.mark.parametrize("T", [5, 7, 8])
def test_a_pass_of_one_sub_chunk_goes_without_the_slow_card(rigs, monkeypatch, T):   # noqa: F811
    toy, x, want = q19._reference(rigs, T)
    r = _recorded(rigs(slots=8))
    _on(monkeypatch)
    for n in (1, 2, 3):
        assert torch.equal(ovl.sequential(r, toy, x, [0])[0], want) and not r.errors
        assert r.rl.promised(r.rl._promise[0]) == (SLOW,) and r.looked[SLOW] == [] and sum(r.looked[FAST]) > 0
        assert r.way == {"python": n, "recorded": 0} and r.rl._leases == {} and r.rl.stats["windows"] == n * L
    assert f" sit_out={SLOW} " in r.lines[-1] and q19._asked(r, OWNER) == 3 * L


def test_passes_of_one_and_of_several_sub_chunks_in_turn_and_the_switch_off_again(rigs, monkeypatch):   # noqa: F811
    small, big = q19._reference(rigs, 8), q19._reference(rigs, 40)
    monkeypatch.setenv(pr.ENV_FROM_ROWS, "1")
    monkeypatch.setenv(pr.ENV_ALL_ROWS, "4000")
    r = _recorded(rigs(slots=8))
    for one, sat in (("1", (SLOW,)), ("2", ()), ("1", (SLOW,)), ("3", ())):
        monkeypatch.setenv(pr.ENV_MIN_CHUNKS, one)
        for (toy, x, want), who in ((small, sat), (big, (SLOW,)), (small, sat)):
            assert torch.equal(ovl.sequential(r, toy, x, [0])[0], want) and not r.errors
            assert r.rl.promised(r.rl._promise[0]) == who, (one, int(x.shape[0]))
    assert r.way == {"python": 4 + 4, "recorded": 4} and r.rl._leases == {}


def test_counter_check_a_partner_card_that_is_not_told_leaves_a_part_of_the_sum_out(rigs, monkeypatch):   # noqa: F811
    toy, x, want = q19._reference(rigs, 8)
    monkeypatch.setattr(pr.PfReliefPeer, "may_share", lambda self, round_no, n_chunks: int(n_chunks) >= 2)
    monkeypatch.setattr(pr, "ACK_WAIT_S", 0.2)
    r = _recorded(rigs(slots=8))
    _on(monkeypatch)
    try:
        got = ovl.sequential(r, toy, x, [0])[0]
    except Exception as exc:  # noqa: BLE001 -- the host notices that nobody confirmed the row: named, no sum goes on
        assert "ACK" in str(exc) or "confirm" in str(exc) or "relief" in str(exc).lower(), exc
    else:
        assert not torch.equal(got, want)
    assert r.way["recorded"] == 1
