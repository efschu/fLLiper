# SPDX-License-Identifier: Apache-2.0
"""formhp-quiet-1224: a partner card that reads its piece of a prompt and never answers. What the host does, in order: it says so (FLLIPER_FORMHP_PEER_QUIET_S), it goes on waiting, and after its patience
(formhp_exchange.silent_s: 300 s until the warm phases have their verdict, then FLLIPER_FORMHP_PEER_SILENT_S) it frees the waits and ends the pass by name.

Real: the exchange of host and partners, the collector of whole windows with its library (CPU build: a thread per seat runs that seat's links), its watchdog, the marker of the boot window. The seconds are
short. What a card's own wait does when its word is written from outside is asked on the cards (karte/experten/senden_karte.py, the last stage); how the server ends from there: test_formhp_named_end_1222."""

from __future__ import annotations

import logging
import os
import sys
import time
import types

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from test_formhp_collect_window_1223 import CPU, CW, FX, PEERS, World, _libs, _switched_on, _way  # noqa: F401 -- fixtures: the window way is on, its libraries stand

from flliper.srt import formhp_boot_window as bw
from flliper.srt import formhp_devorder as D
from flliper.srt import formhp_pf2b_switches as SWF
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=30, suite="stage-a-test-cpu")
SILENT, QUIET = "FLLIPER_FORMHP_PEER_SILENT_S", "FLLIPER_FORMHP_PEER_QUIET_S"


@pytest.fixture
def boot(monkeypatch, tmp_path):
    """The boot window of a server of its own."""
    monkeypatch.setenv(bw.ENV_DIR, str(tmp_path))
    monkeypatch.setitem(bw._STATE, "opened", 0.0)
    monkeypatch.setitem(bw._STATE, "path", "")
    monkeypatch.setattr(bw, "sync_all", lambda why: None)
    return bw


def _pass(w, silent=None, late_s=0.0, rnd=0, layer=0):
    """One window of a prompt pass: every partner reads its pieces and answers them; ``silent`` never, or ``late_s`` later."""
    parts = {(p, k): w.part(k) for p in PEERS for k in range(w.plan.n_chunks)}
    assert w.host.collect_window_begin(rnd, w.plan, CPU)
    for p in PEERS:
        if p != silent or late_s:
            w.later(lambda p=p: ((time.sleep(late_s) if p == silent else None), [w.answer(p, rnd, layer, k, parts[p, k]) for k in range(w.plan.n_chunks)]))
    total = torch.zeros(w.T, parts[PEERS[0], 0].shape[1])
    w.host.collect_window_queue(rnd, layer, w.plan.n_chunks)
    w.host.collect_window_add(rnd, layer, total, w.plan.n_chunks - 1)
    w.host.devcollect_round_end()
    return total, sum(torch.cat([parts[p, k] for k in range(w.plan.n_chunks)]) for p in PEERS)


def _said(caplog):
    return [r.getMessage() for r in caplog.records if D.QUIET_MARK in r.getMessage()]


def test_the_patience_is_long_until_the_warm_phases_have_their_verdict(boot, monkeypatch):
    monkeypatch.setattr(FX, "PEER_DEADLINE_S", 300.0)
    assert FX.silent_s() == 300.0, "still loading: no window was opened yet"
    boot.open_host("test")
    assert FX.silent_s() == 300.0, "warm phases: kernels are compiled"
    assert boot.close("verdict") and FX.silent_s() == 60.0
    for said, s in (("20", 20.0), ("0", 300.0), ("900", 300.0)):
        monkeypatch.setenv(SILENT, said)
        assert FX.silent_s() == s
    assert {SILENT, QUIET} <= set(SWF.NAMES), "both turn in the running server"


def test_a_partner_that_never_answers_is_named_then_the_pass_ends(boot, monkeypatch, caplog):
    caplog.set_level(logging.INFO)
    boot.open_host("test")
    boot.close("verdict")
    monkeypatch.setenv(SILENT, "1.6")
    monkeypatch.setenv(QUIET, "0.4")
    w, t0 = World(13), time.monotonic()
    with pytest.raises(FX.FormhpPeerGone, match=rf"rank {PEERS[1]} is gone \(silent: no link of {len(PEERS)} chain\(s\) finished for 1.6 s"):
        _pass(w, silent=PEERS[1])
    assert 1.5 < time.monotonic() - t0 < 8.0
    said = _said(caplog)
    assert said and "prompt pass of 13 rows, round 0" in said[0] and f"TP{PEERS[1]} owes {w.plan.n_chunks}, first layer:piece:seat 0:0:" in said[0] and "ends by name after 2 s" in said[0]
    assert not any(f"TP{p} owes" in s for s in said for p in PEERS if p != PEERS[1]) and len(said) <= 3, said
    w.join()
    total, want = _pass(w, rnd=1)                                                   # the next pass finds the cards as they were
    assert torch.equal(total, want)


def test_the_windows_left_do_not_each_wait_for_the_watchdog(boot, monkeypatch):
    """A pass of four windows, the thread one window ahead of the partners; the second card falls silent in the first. The watchdog looks once a second here."""
    boot.open_host("test")
    boot.close("verdict")
    monkeypatch.setenv(SILENT, "0.5")
    monkeypatch.setitem(D.DevOrderGuard.__init__.__kwdefaults__, "check_every_s", 1.0)
    w, t0 = World(13), time.monotonic()
    parts = {(p, layer, k): w.part(k) for p in PEERS for layer in range(4) for k in range(w.plan.n_chunks)}

    def partner(p):
        for layer in range(4):
            for k in range(w.plan.n_chunks):
                w.answer(p, 0, layer, k, parts[p, layer, k])

    with pytest.raises(FX.FormhpPeerGone, match=rf"rank {PEERS[1]} is gone \(silent: "):
        assert w.host.collect_window_begin(0, w.plan, CPU)
        for p in PEERS:
            if p != PEERS[1]:
                w.later(lambda p=p: partner(p))
        for layer in range(4):
            if layer:
                w.host.collect_window_lead(0, layer)
            w.host.collect_window_queue(0, layer, w.plan.n_chunks)                  # (no adds: on a card they are queued behind the links, this build's wait for them)
        w.host.devcollect_round_end()
    assert 0.9 < time.monotonic() - t0 < 3.2                                        # found at the first look; before, at a second one more for each window left
    w.join()


def test_a_late_answer_is_taken_and_its_time_is_said(boot, monkeypatch, caplog):
    """In the warm phases the same silence ends nothing."""
    caplog.set_level(logging.INFO)
    monkeypatch.setattr(FX, "PEER_DEADLINE_S", 20.0)
    monkeypatch.setenv(SILENT, "0.5")
    monkeypatch.setenv(QUIET, "0.3")
    boot.open_host("test")
    w = World(13)
    total, want = _pass(w, silent=PEERS[0], late_s=1.5)
    assert torch.equal(total, want)
    said = _said(caplog)
    assert "no card has answered" in said[0] and "after 20 s without an answer" in said[0] and "QUIET over: a partner answered after 1." in said[-1]
    w.join()


@pytest.mark.parametrize("quiet, lines", [(10.0, [10, 20, 40]), (0.0, [])])
def test_the_line_comes_at_ten_twenty_forty_seconds(monkeypatch, caplog, quiet, lines):
    """The scan alone under a clock of its own: 60 s of patience, a look every quarter of a second."""
    caplog.set_level(logging.INFO)
    now = [100.0]
    monkeypatch.setattr(D, "time", types.SimpleNamespace(monotonic=lambda: now[0], sleep=lambda s: None))
    monkeypatch.setenv(QUIET, str(quiet))
    ran, freed = types.SimpleNamespace(query=lambda: True), []
    open_ = types.SimpleNamespace(query=lambda: False)
    chain = types.SimpleNamespace(links=[types.SimpleNamespace(done=ran, peer=2, label="4:0:1"), types.SimpleNamespace(done=open_, peer=2, label="4:1:1")], release_pending=lambda **k: freed.append(now[0]) or 1)
    sc, at = D._Scan(None, 60.0, lambda: "prompt pass, round 7"), []
    sc.tick([chain])
    while sc.fault is None:
        now[0] += 0.25
        sc.tick([chain])
        at += [round(now[0] - 100.0)] * (len(_said(caplog)) - len(at))
    assert at == lines and freed and 60.0 <= now[0] - 100.0 < 61.0 and sc.fault[0] == 2
    assert all("(prompt pass, round 7)" in s and "TP2 owes 1, first layer:piece:seat 4:1:1" in s for s in _said(caplog))


def test_every_watchdog_of_a_prompt_pass_has_this_patience():
    """The piece-by-piece way starts its watchdog on a card only: that it asks the same question is read off the source."""
    import ast

    found = []
    for mod in (FX, CW):
        for node in ast.walk(ast.parse(open(mod.__file__, encoding="utf-8").read())):
            if isinstance(node, ast.Call) and getattr(node.func, "attr", getattr(node.func, "id", "")) in ("DevOrderGuard", "watch_all"):
                found.append(ast.unparse(next(k.value for k in node.keywords if k.arg == "deadline_s")))
    assert len(found) == 4 and all(f.endswith("silent_s()") for f in found), found
