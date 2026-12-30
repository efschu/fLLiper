# SPDX-License-Identifier: Apache-2.0
"""formhp-idleloop-1112 -- the PYTHON-driver fallback of ``FormhpPeerGraphRuntime.serve_round_prearmed`` arms a graph only over a VISIBLE request now.

The fallback (loop is None) used to launch the FULL round graph BEFORE the host's request exists; layer 0 spins; every soft decline leaves the remaining
layers draining over zeros -- a GEMM chain with no window. The new default returns ``"classic"`` right away: the existing classic path (serve_round ->
serve_rest) starts the round once the request is in the window, so the round graph never runs ahead of a window.
FLLIPER_FORMHP_PEER_PREARM_FULLGRAPH=1/on/true/yes restores the old pre-arm. The C++ branch (loop is not None) is byte-equivalent either way -- its arm
graph is one kernel and its body graph already waits for the started word. Each test's docstring names the MUTANT that turns it red; the mutants were
not executed by this file's author -- the list makes the checks falsifiable.
"""
from __future__ import annotations

import importlib.util
import os
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

HERE = os.path.dirname(os.path.abspath(__file__))
SRT = os.path.join(HERE, "..", "..", "..", "..", "python", "flliper", "srt")


def _load(name, fn):
    spec = importlib.util.spec_from_file_location(name, os.path.join(SRT, fn))
    m = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = m
    spec.loader.exec_module(m)
    return m


M = _load("formhp_peer_graph_idleload_fallback_1112", "formhp_peer_graph.py")


class _Graph:
    def __init__(self):
        self.n = 0

    def replay(self):
        self.n += 1


class _MP:   # minimal monkeypatch stand-in (usable outside pytest by the dry-run harness)
    @staticmethod
    def setattr(obj, name, value):
        setattr(obj, name, value)

    @staticmethod
    def setenv(name, value):
        os.environ[name] = value

    @staticmethod
    def delenv(name, raising=True):
        os.environ.pop(name, None)


def _rt(monkeypatch, loop=None, noted_attr=True):
    """A runtime with just what ``serve_round_prearmed`` touches; every graph-replay path is stubbed EXCEPT the real branch logic."""
    calls = []
    rt = object.__new__(M.FormhpPeerGraphRuntime)
    cur = types.SimpleNamespace(next_layer=0, broken=None, round=0)
    cur.advance_round = lambda: calls.append("advance")
    rt.peer = types.SimpleNamespace(_cursor=cur)
    rt.loop = loop
    rt.prearm_ok = True
    rt.rows_pred = 8
    rt.programs = {8: object()}
    rt.capture_graphs = True
    rt.graphs = {8: _Graph()}
    rt.arm_skipped = 0
    rt.clock = None
    rt.errors = []
    rt.replays = 0
    rt.prearmed = 0
    rt.declined = 0
    rt.soft_declines = {}
    rt.last_decline = ""
    rt._ctrl_noted = False
    rt.arm_worthwhile = lambda: True
    rt._arm_state = lambda round_no: calls.append("arm")
    rt.clock_fn = lambda: 0.0
    rt._run_prearmed = lambda rows, round_no, t0, stop: calls.append("run") or None
    rt._verdict = lambda rows, round_no, gone, dt: calls.append("verdict") or None
    rt.note_ctrl = lambda on: calls.append(("ctrl", bool(on)))
    rt._serve_cpp = lambda **k: calls.append(("cpp", k.get("prearmed"))) or "CPP"
    if noted_attr:
        rt._idleload_noted = False
    lines = []
    monkeypatch.setattr(M, "logger", types.SimpleNamespace(info=lines.append))
    return rt, calls, lines


def test_1_default_fallback_returns_classic_without_any_graph_replay(monkeypatch):
    """Standard (switch unset): "classic" and NO graph replay before the request is visible -- the round starts over the classic path instead.
    MUTANT "Fallback-Standard AUS->AN-Pre-Arm": the old path would arm and replay -> graphs[8].n > 0 and rv == 8 -> red. MUTANT "C++-Zweig
    beruehrt": covered by test_3. MUTANT "Zeile je Aufruf statt je Runtime": a second call would write a second line -> the len(lines) checks red."""
    monkeypatch.delenv("FLLIPER_FORMHP_PEER_PREARM_FULLGRAPH", raising=False)
    rt, calls, lines = _rt(monkeypatch)
    assert rt.serve_round_prearmed(stop=None) == "classic"
    assert rt.graphs[8].n == 0 and rt.replays == 0            # nothing launched ahead of a visible request
    assert rt.arm_skipped == 0                                # the arm_worthwhile accounting is not even reached
    assert len(lines) == 1 and lines[0].startswith("FORMHP-PEERGRAPH IDLELOAD python fallback: full-graph pre-arm OFF")
    assert "FLLIPER_FORMHP_PEER_PREARM_FULLGRAPH=1 = the old pre-arm" in lines[0]
    assert rt.serve_round_prearmed(stop=None) == "classic"    # called again...
    assert len(lines) == 1                                    # ...still ONE named line per runtime


def test_2_switch_on_restores_the_old_pre_arm(monkeypatch):
    """FLLIPER_FORMHP_PEER_PREARM_FULLGRAPH=1: the old pre-arm runs -- the armed round is launched and served, rows come back, the line is NOT
    written. MUTANT: rv would be "classic" -> red. Values on/true/yes count too."""
    for value in ("1", "on", "TRUE", "yes"):
        monkeypatch.setenv("FLLIPER_FORMHP_PEER_PREARM_FULLGRAPH", value)
        rt, calls, lines = _rt(monkeypatch)
        assert rt.serve_round_prearmed(stop=None) == 8, value
        assert calls == ["arm", "run", "verdict", ("ctrl", False), "advance"], calls
        assert len(lines) == 0                                # the old path prints nothing new
    monkeypatch.setenv("FLLIPER_FORMHP_PEER_PREARM_FULLGRAPH", "0")   # OFF values keep the new default
    rt, calls, lines = _rt(monkeypatch)
    assert rt.serve_round_prearmed(stop=None) == "classic"


def test_3_cpp_branch_unchanged_in_both_switch_states(monkeypatch):
    """loop is not None: the C++ engine decides -- ``_serve_cpp(prearmed=True)`` exactly as before, in BOTH switch states, no fallback line, no
    classic-by-default shortening. MUTANT "C++-Zweig beruehrt": a changed rv or a stray INFO line -> red."""
    for value in (None, "1"):
        if value is None:
            monkeypatch.delenv("FLLIPER_FORMHP_PEER_PREARM_FULLGRAPH", raising=False)
        else:
            monkeypatch.setenv("FLLIPER_FORMHP_PEER_PREARM_FULLGRAPH", value)
        rt, calls, lines = _rt(monkeypatch, loop=object())
        assert rt.serve_round_prearmed(stop=None) == "CPP"
        assert calls == [("cpp", True)], calls                 # the SAME call as before this change
        assert len(lines) == 0
    # a broken/unready cursor still shortens to "classic" inside the C++ branch -- untouched by the fallback switch
    rt, calls, lines = _rt(monkeypatch, loop=object())
    rt.peer._cursor.broken = RuntimeError("x")
    assert rt.serve_round_prearmed(stop=None) == "classic"
    assert calls == [] and len(lines) == 0


def test_4_runtime_without_the_noted_attribute_still_writes_one_line(monkeypatch):
    """A stub-built runtime without ``_idleload_noted`` (object.__new__ path) is served by the getattr fallback -- line once, classic twice.
    MUTANT: relying on the attribute existing (no getattr default) -> AttributeError -> red."""
    monkeypatch.delenv("FLLIPER_FORMHP_PEER_PREARM_FULLGRAPH", raising=False)
    rt, calls, lines = _rt(monkeypatch, noted_attr=False)
    assert rt.serve_round_prearmed(stop=None) == "classic"
    assert rt.serve_round_prearmed(stop=None) == "classic"
    assert len(lines) == 1
