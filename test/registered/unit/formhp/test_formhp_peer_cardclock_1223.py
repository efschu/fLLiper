# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1223: a 3080 that serves a prompt's wide pass without graphs writes FORMHP-PEER-PFTIME like the V100s (formhp_peer_cardclock).

Real partner loops (FormhpPeerRuntime.serve_forever, two of them) behind the real host runtime over the fake fabric (test_formhp_worker_forward_wp11):
  * one line a card and wide pass, with that pass's number, its pieces, and a time for every phase; a decode round and a one-chunk window write none;
  * the time lands in the phase it was spent in: the card's own experts, the ones taken over, the wait for the host, the wait for its credit;
  * the V100s' fields are all there, under the same names -- one script reads both;
  * the clock is an instrument: broken or switched off, the pass gives the same rows;
  * on a card the events are used again from pass to pass and read once, behind the last answer."""
from __future__ import annotations

import logging
import os
import re
import sys
import time
from types import SimpleNamespace as NS

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402
import torch  # noqa: E402

import test_formhp_worker_forward_wp11 as W  # noqa: E402
from flliper.srt.layers.moe import formhp_peer_cardclock as CC  # noqa: E402
from flliper.srt.layers.moe import formhp_peer_pfpieces as PP  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=30, suite="base-a-test-cpu")
rig_factory, L, kit = W.rig_factory, W.L, W.kit


def _lines(caplog, n, wait_s=5.0):
    end = time.monotonic() + wait_s                                            # (the partner writes behind its last answer: a moment after the host is through)
    while True:
        got = [r.getMessage() for r in caplog.records if r.getMessage().startswith(CC.PFTIME_MARK)]
        if len(got) >= n or time.monotonic() > end:
            return got
        time.sleep(0.01)


def _f(line, key):
    return float(re.search(r"\b%s=(-?[\d.]+)" % key, line)[1])


def test_each_partner_says_where_its_time_went(rig_factory, caplog):
    rig = rig_factory(sub_chunk=8)
    with caplog.at_level(logging.INFO):
        rig.forward(3)                                                         # a decode round
        rig.forward(20)                                                        # three chunks
        got = _lines(caplog, 2)
        rig.forward(3)
        rig.forward(17)
        both = _lines(caplog, 4)
    rig.close()
    assert len(got) == 2 and len(both) == 4 and sorted(int(_f(x, "rank")) for x in got) == [kit.P1, kit.P2]
    assert {int(_f(x, "round")) for x in got} == {1} and {int(_f(x, "round")) for x in both[2:]} == {3}
    for x in both:
        assert _f(x, "chunks") == 3 and _f(x, "pieces") == 3 * L and _f(x, "bucket") == 8 and _f(x, "seat") == _f(x, "rank") - 1
        t = {p: _f(x, p + "_ms") for p in CC.PHASES}
        assert min(t.values()) >= 0 and t["mid"] > 0 and t["send"] > 0 and t["req0"] > 0
        assert abs(sum(t.values()) - _f(x, "win_ms")) < 0.1 * len(t), (t, x)     # nothing of the pass is missing, nothing twice
        assert abs(_f(x, "own_ms") - sum(t[p] for p in CC.OWN)) < 0.4 and abs(_f(x, "waits_for_host_ms") - t["req"] - t["credit"]) < 0.2


def test_the_v100s_fields_under_their_names(rig_factory, caplog):
    theirs = PP.piece_time_line({**{n: 1.0 for n, _k in PP.PFTIME_SUMS}, "req_late": 1, "credit_late": 1, "req_max": 1.0, "credit_max": 1.0}, rank=3, seat=2, round_no=9, bucket=2048, n_chunks=7,
                                layers=48, pieces=336, win_ms=10.0)
    rig = rig_factory(sub_chunk=8)
    with caplog.at_level(logging.INFO):
        rig.forward(20)
        mine = _lines(caplog, 2)[0]
    rig.close()
    keys = lambda x: re.findall(r"(\w+)=", x.split(" (")[0])                    # noqa: E731
    assert [k for k in keys(mine) if k != "relief_ms"] == keys(theirs) and "relief_ms" in keys(mine)


def test_the_time_lands_where_it_was_spent(rig_factory, caplog, monkeypatch):
    rig = rig_factory(sub_chunk=8)
    p1, p2 = rig.peers[kit.P1], rig.peers[kit.P2]
    own = p1.experts
    p1.experts = lambda *a: (time.sleep(0.02), own(*a))[1]                     # the first card's own experts take 20 ms a piece
    p2.pf_relief_peer = NS(begin=lambda r, l: 1, end_window=lambda r, l: None,  # the second takes experts over: 15 ms a piece
                           apply=lambda st, h, ids, w: (time.sleep(0.015), torch.zeros((h.shape[0], kit.H)))[1])
    with caplog.at_level(logging.INFO):
        rig.forward(20)
        a, b = sorted(_lines(caplog, 2), key=lambda x: _f(x, "rank"))
    rig.close()
    n = 3 * L
    assert _f(a, "mid_ms") >= 20 * n and _f(a, "relief_ms") < 5 * n and _f(b, "relief_ms") >= 15 * n and _f(b, "mid_ms") < 15 * n
    assert _f(b, "req0_ms") + _f(b, "req_ms") > n * 0.5                         # the faster one waits: the host takes its next step when both have answered


def test_a_wait_for_the_hosts_credit_is_not_the_cards_own_time():
    cc = CC.CardClock(1, 0, cuda=False, emit=lambda s: None).open(5, 2048, 2)
    cc.mark("mid")
    time.sleep(0.006)
    cc.mark("send", waited_ms=4.0)
    cc.mark("gap")
    cc.mark("req")
    cc.mark("mid")
    cc.mark("send", waited_ms=1e9)                                             # never more than the stretch
    x = cc.close()
    assert 3.9 <= _f(x, "credit_ms") <= 4.6 and 1.5 <= _f(x, "send_ms") < 6 and "credit_late=1/2" in x and _f(x, "credit_max_ms") == 4.0
    assert _f(x, "own_ms") < 8 and cc.close() == ""


@pytest.mark.parametrize("how", ["off", "open", "close"])
def test_an_instrument_never_costs_a_pass(rig_factory, caplog, monkeypatch, how):
    if how == "off":
        monkeypatch.setenv(CC.ENV, "0")
    else:
        monkeypatch.setattr(CC.CardClock, how, lambda self, *a: 1 // 0)
    rig = rig_factory(sub_chunk=8)
    with caplog.at_level(logging.INFO):
        for _ in range(2):
            rig.forward(20)                                                    # (checks every row against the dense reference)
        time.sleep(0.05)
    rig.close()
    assert not _lines(caplog, 1, wait_s=0.0)


def test_on_a_card_the_events_are_used_again(monkeypatch):
    now, made, waited = [0.0], [], []

    class Event:
        def __init__(self, enable_timing):
            assert enable_timing
            made.append(self)

        def record(self):
            now[0] += 1.0
            self.t = now[0]

        def elapsed_time(self, other):
            assert waited and waited[-1] >= other.t, "read before the card was through"
            return other.t - self.t

        def synchronize(self):
            waited.append(self.t)

    monkeypatch.setattr(torch.cuda, "Event", Event)
    cc = CC.CardClock(2, 1, cuda=True, emit=lambda s: None)
    for r in range(3):
        cc.open(r, 2048, 2)
        for l in range(4):
            for k in range(2):
                if l or k:
                    cc.mark("gap")
                    cc.mark("req" if k else "req0")
                for p in ("mid", "relief", "send"):
                    cc.mark(p)
        x = cc.close()
        assert _f(x, "round") == r and _f(x, "pieces") == 8 and _f(x, "mid_ms") == 8 and _f(x, "relief_ms") == 8 and _f(x, "req_ms") == 4 and _f(x, "req0_ms") == 3 and _f(x, "own_ms") == 31
    assert len(made) == 1 + 8 * 3 + 7 * 2 and len(waited) == 3
