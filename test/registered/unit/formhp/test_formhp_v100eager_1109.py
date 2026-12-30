# SPDX-License-Identifier: Apache-2.0
"""formhp-v100eager-1109 (a): WHY a V100 peer round ran eager, counted by cause (the V100 run under CUDA graphs, never eager -- 0.95-4.1 % of
the peer rounds were eager on 09.11. and the single counter ``eager_rounds`` mixed the causes).

(1) the real ``V100Peer._serve_loop`` driven by a scripted device: a ``soft_rows`` decline whose row count has no graph counts
    ``eager_rows_gt_buckets`` (and ``eager_rows_max`` = the highest count seen), every other soft code (``soft_chunks``) counts ``eager_soft``; a
    ``soft_rows`` decline whose count HAS a graph replays it and counts neither
(2) the prefill pass: ``_eager_round`` counts ``prefill_passes`` once per eager expert pass of a prefill window, none for a decode-class window
(3) the counters reach the EXISTING FEATURE-EFFECT name=peer-roundclock line (appended last) at the next flush
(5) the host's JOIN line (``write_handshake``) names the decode buckets the peer will capture
(4) every ``EAGER_EFFECT_EVERY_ROUNDS`` rounds, by the round count and no timer: the line is written at the round edge, not before, not by a clock; a
    seat with no roundclock line writes the same words as one FEATURE-EFFECT name=v100-eager line
"""
from __future__ import annotations

import ast
import contextlib
import importlib.util
import inspect
import os
import sys
import textwrap
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
MOE = os.path.join(HERE, "..", "..", "..", "..", "python", "flliper", "srt", "layers", "moe")


def _load(name, fn):
    spec = importlib.util.spec_from_file_location(name, os.path.join(MOE, fn))
    m = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = m
    spec.loader.exec_module(m)
    return m


P = _load("formhp_v100_peer_eager1109", "formhp_v100_peer.py")
RC = _load("formhp_peer_roundclock_eager1109", "formhp_peer_roundclock.py")

ST_HDR = 5
SOFT_REASON, SOFT_ROWS, SOFT_CHUNKS, SOFT_CTRL, SOFT_STOP = 0xE1, 1, 2, 3, 4


def _soft(code):
    return (SOFT_REASON << 56) | (code << 48) | 7


class _Graph:
    def __init__(self):
        self.n = 0

    def replay(self):
        self.n += 1


class _Ev:
    def __init__(self, *a, **k):
        pass

    def record(self, s):
        pass


def _peer(monkeypatch, script, graphs=(8, 16), rc=None):
    """A V100Peer with just what ``_serve_loop`` touches. ``script`` = per protocol round the device's verdict: None = the graph ran clean, else
    ``(code, hdr_rows, n_chunks)`` = a soft decline with that header."""
    monkeypatch.setattr(torch.cuda, "stream", lambda s=None: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "Event", _Ev)
    monkeypatch.setattr(P, "write_json_atomic", lambda *a, **k: None)
    p = object.__new__(P.V100Peer)
    K = types.SimpleNamespace(soft_reason=SOFT_REASON, soft_rows=SOFT_ROWS, soft_chunks=SOFT_CHUNKS, soft_ctrl=SOFT_CTRL, soft_stop=SOFT_STOP,
                              st_hdr=ST_HDR, idle_ctrl_event=None, K={"FORMHP_PEER_IDLE_CTRL_MAGIC": 1})
    p.K = K
    p.rank, p.seat, p.prefill, p.shm_dir = 3, 1, True, "/nonexistent"
    # 7xc (merge of v100pfpass; the V100 seat's form): _serve_loop asks the geometry first whether a declined window is a PREFILL window (the prefill graph pieces
    # serve it); with no pieces on this stub (pfg None) it falls through to the eager round and its cause counters
    _mdr = max(graphs)
    p.g = types.SimpleNamespace(max_decode_rows=_mdr, is_prefill=lambda rows, n, _m=_mdr: int(n) > 1 or int(rows) > _m)
    p.pfg = None
    p.reply = {}
    p.board = types.SimpleNamespace(set_state=lambda *a, **k: None)
    p.graphs = {r: _Graph() for r in graphs}
    p.stream = None
    p.d_state = [torch.zeros(1), torch.zeros(1)]
    p.arm_h = [0, 0, 0]
    p.arm = types.SimpleNamespace(copy_=lambda *a, **k: None)
    p.ctl = {"inbox_flag": 0, "inbox_header": 0}
    p.words_np = np.zeros(4, dtype=np.int64)
    p.hs_np = np.zeros(16, dtype=np.uint64)
    p.rclk, p.trace, p.h_trace = rc, None, None
    p._t_done_prev = 0.0
    p._rt_buf = []
    p.cb, p.n_applied = 0, 0
    p.stats = {"rounds": 0, "graph_rounds": 0, "eager_rounds": 0, "soft": {}, "eager_rows_gt_buckets": 0, "eager_rows_max": 0, "eager_soft": 0,
               "prefill_passes": 0}
    p.eager_calls = []
    it = iter(script)
    state = {"stopping": False}
    p._ack_stage = lambda: None
    p._stop_reason = lambda: None
    p._apply_control = lambda *a, **k: 0   # basis-13: PF5 round-stamp passes round_no
    p._ctl_arm_off = lambda round_no=None: 0   # basis-13: formhp-round-stamp-1111 arm word (PF5 line) reads the control window; this scaffold has none
    p._quiet_boundary = lambda: None
    p._arm_want = lambda: 0
    p._eager_round = lambda round_no: p.eager_calls.append(round_no)

    def wait_round(round_no, ev):
        try:
            v = next(it)
        except StopIteration:
            p.hs_np[1] = _soft(SOFT_STOP)
            p.hs_np[ST_HDR] = 0
            return "script end"
        if v is None:
            p.hs_np[1] = 0
        else:
            code, hdr_rows, n_chunks = v
            p.hs_np[1] = _soft(code)
            p.hs_np[3] = hdr_rows
            p.hs_np[ST_HDR] = n_chunks
        return None

    p._wait_round = wait_round
    return p


# ------------------------------------------------------------------------------------------------------------------------------ (1) by cause
def test_1_rows_without_graph_and_other_soft_codes_are_counted_apart(monkeypatch):
    p = _peer(monkeypatch, [None, (SOFT_ROWS, 56, 1), (SOFT_ROWS, 64, 1), (SOFT_ROWS, 56, 1), (SOFT_CHUNKS, 2048, 3), (SOFT_CHUNKS, 2048, 3), None])
    # the launch's geometry: 64 decode rows (56 / 64 are DECODE-class windows without a graph); a 3-chunk window is a PREFILL window, and with no pieces on this stub it is a named
    # prefill defect -- formhp-v100set-1110 (review of eagerlive E1) counts it under its own cause (eager_prefill_defect), no longer as eager_soft
    p.g.max_decode_rows, p.g.is_prefill = 64, (lambda rows, n: int(n) > 1 or int(rows) > 64)
    P.V100Peer._serve_loop(p)
    s = p.stats
    assert s["eager_rows_gt_buckets"] == 3 and s["eager_rows_max"] == 64, s
    assert s["eager_soft"] == 0 and s["eager_prefill_defect"] == 2, s
    assert s["eager_rounds"] == 5 == len(p.eager_calls), s   # the sum is the old counter, nothing lost
    assert s["eager_rounds"] == s["eager_rows_gt_buckets"] + s["eager_soft"] + s["eager_prefill_defect"]
    assert s["graph_rounds"] == 2, s


def test_1b_a_soft_rows_decline_with_a_graph_replays_it_and_counts_neither(monkeypatch):
    p = _peer(monkeypatch, [(SOFT_ROWS, 16, 1), None, (SOFT_ROWS, 8, 1), None])
    P.V100Peer._serve_loop(p)
    s = p.stats
    assert s["eager_rounds"] == 0 and s["eager_rows_gt_buckets"] == 0 and s["eager_soft"] == 0 and s["eager_rows_max"] == 0, s
    assert p.graphs[16].n >= 1 and p.graphs[8].n >= 1


def test_1c_the_round_path_only_stores_and_the_cause_is_read_from_the_soft_code_not_a_guess():
    src = textwrap.dedent(inspect.getsource(P.V100Peer._serve_loop))
    assert "eager_rows_gt_buckets" in src and "eager_soft" in src and "eager_rows_max" in src
    fn = ast.parse(src).body[0]
    # no clock, no sleep, no log call is added to the round path by this counter: the only call besides the stores is the edge hook
    for n in ast.walk(fn):
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr in ("sleep", "monotonic", "time", "perf_counter_ns"):
            pytest.fail(f"a clock read in the serve loop: {ast.dump(n)[:120]}")


# ------------------------------------------------------------------------------------------------------------------------------ (2) prefill pass
def test_2_prefill_passes_are_counted_where_partial_is_called_for_a_prefill_window():
    src = textwrap.dedent(inspect.getsource(P.V100Peer._eager_round))
    i = src.index("self._partial(")
    before = src[:i]
    assert "g.is_prefill(h_rows, n)" in before and 'prefill_passes' in before, "the counter sits at the _partial call, by is_prefill"
    # the counter is conditional on the prefill verdict (a decode-class window never counts)
    assert "if _pf:" in before


def test_2b_is_prefill_decides_what_counts():
    g = types.SimpleNamespace(max_decode_rows=48, decode_buckets=())   # basis-13: formhp-pfrefuse-1110 S2a (PF5 line) reads the ladder; without one = the wire rule alone
    # decode-class: one chunk within max_decode_rows; prefill: several chunks or more rows than the decode slot
    assert not P.Geometry.is_prefill(g, 48, 1)
    assert P.Geometry.is_prefill(g, 49, 1)
    assert P.Geometry.is_prefill(g, 8, 2)


# ------------------------------------------------------------------------------------------------------------------------------ (3) FE line
def test_3_the_counters_ride_on_the_existing_roundclock_line(monkeypatch):
    out = []
    rc = RC.RoundClock(rank=3, seat=1, kind="v100", every=4, layers=40, emit=out.append, kernel="k")
    p = _peer(monkeypatch, [], rc=rc)
    p.stats.update(rounds=100, graph_rounds=96, eager_rounds=4, eager_rows_gt_buckets=3, eager_rows_max=64, eager_soft=1, prefill_passes=80)
    p.graphs = {r: _Graph() for r in (1, 8, 48)}
    rc.extra_fn = p._eager_fields
    for _ in range(4):
        rc.note_round(8, 1.0)
    fe_lines = [x for x in out if x.startswith("FEATURE-EFFECT name=peer-roundclock")]
    assert len(fe_lines) == 1, out
    line = fe_lines[0]
    assert line.endswith("graphs_max=48"), line
    for w in ("eager_rounds=4", "eager_rows_gt_buckets=3", "eager_rows_max=64", "eager_soft=1", "prefill_passes=80", "eager_pct=4.00"):
        assert w in line, (w, line)
    # appended LAST: the old fields are where they were
    assert line.index("rows_p50=") < line.index("eager_rounds=")


def test_3b_a_roundclock_without_extra_fn_writes_the_line_as_before():
    out = []
    rc = RC.RoundClock(rank=3, seat=1, kind="v100", every=2, layers=40, emit=out.append)
    rc.note_round(8, 1.0)
    rc.note_round(8, 1.0)
    fe_line = [x for x in out if x.startswith("FEATURE-EFFECT")][0]
    assert "eager_" not in fe_line


# ------------------------------------------------------------------------------------------------------------------------------ (4) every N rounds
def test_4_the_line_is_written_every_N_rounds_by_the_round_count_and_no_timer(monkeypatch):
    N = P.EAGER_EFFECT_EVERY_ROUNDS
    assert N >= 256 and isinstance(N, int)
    logged = []
    monkeypatch.setattr(P, "log", lambda s: logged.append(s))
    p = _peer(monkeypatch, [None] * (N + 5))   # no roundclock on this seat: the standalone line
    P.V100Peer._serve_loop(p)
    lines = [x for x in logged if "FEATURE-EFFECT name=v100-eager" in x]
    assert len(lines) == 1, lines
    assert f"rounds={N} " in lines[0] and "eager_rounds=0" in lines[0], lines[0]
    assert p._eff_next == 2 * N


def test_4b_not_before_N_rounds(monkeypatch):
    N = P.EAGER_EFFECT_EVERY_ROUNDS
    logged = []
    monkeypatch.setattr(P, "log", lambda s: logged.append(s))
    p = _peer(monkeypatch, [None] * (N - 2))
    P.V100Peer._serve_loop(p)
    assert not [x for x in logged if "FEATURE-EFFECT name=v100-eager" in x]


def test_4c_with_the_roundclock_the_real_cadence_256_is_untouched_no_second_line_no_cut_window(monkeypatch):
    """Review G1: the edge must not write its own line next to the roundclock's, and must not cut a roundclock window short (cadence 256, the default)."""
    N = P.EAGER_EFFECT_EVERY_ROUNDS
    EVERY = RC.DEFAULT_EVERY
    assert EVERY == 256
    for eager in (False, True):
        out = []
        rc = RC.RoundClock(rank=3, seat=1, kind="v100", every=EVERY, layers=40, emit=out.append)
        logged = []
        monkeypatch.setattr(P, "log", lambda s, logged=logged: logged.append(s))
        script = [None] * (N + 3 * EVERY)
        if eager:   # eager rounds between the graph rounds: they do not feed the clock (as in the loop), they count toward the edge
            script = [None, (SOFT_ROWS, 56, 1)] * (N // 2 + 2 * EVERY)
        p = _peer(monkeypatch, script, rc=rc)
        rc.extra_fn = p._eager_fields
        P.V100Peer._serve_loop(p)
        assert p.stats["rounds"] >= N and p._eff_next > N, "the edge was crossed"
        lines = [x for x in out if x.startswith("FEATURE-EFFECT name=peer-roundclock")]
        assert lines and all("eager_rounds=" in x for x in lines), out
        assert not [x for x in logged if "name=v100-eager" in x], "a second line next to the roundclock's"
        wins = [x for x in out if x.startswith("FORMHP-PEER-ROUNDCLOCK rank=") and " rounds=" in x]
        assert wins and all(" rounds=%d " % EVERY in x for x in wins), [x[:80] for x in wins]


def test_4d_the_peer_wires_the_counters_into_the_existing_line_and_names_the_constant():
    src = inspect.getsource(P.V100Peer.__init__)
    # formhp-v100grouped-1110 (K1d): the window fields are the eager counters + the grouped pass's words (one function, ``_window_fields``)
    assert "self.rclk.extra_fn = self._window_fields" in src
    assert "self._eager_fields()" in inspect.getsource(P.V100Peer._window_fields)
    assert "EAGER_EFFECT_EVERY_ROUNDS" in inspect.getsource(P.V100Peer._eager_effect) or "EAGER_EFFECT_EVERY_ROUNDS" in inspect.getsource(P)


# ------------------------------------------------------------------------------------------------------------------------------ (5) host JOIN line
def test_5_the_join_line_names_the_decode_buckets(caplog, tmp_path):
    import logging

    sys.path.insert(0, HERE)
    import test_formhp_v100_join_1106 as jn
    from flliper.srt.layers.moe import formhp_v100_host as vh

    hs = jn._handshake(3, str(tmp_path))
    caplog.set_level(logging.INFO)
    vh.write_handshake(str(tmp_path), hs)
    lines = [m for m in caplog.messages if "handshake " in m and "decode_buckets=" in m]
    assert len(lines) == 1, caplog.messages
    assert "decode_buckets=[1, 2, 4, 6, 8] (5 graphs, rows 1..8" in lines[0], lines[0]
