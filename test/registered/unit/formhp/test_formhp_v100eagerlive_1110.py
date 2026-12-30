# SPDX-License-Identifier: Apache-2.0
"""formhp-v100eagerlive-1110: the V100 peer's live eager counter -- ``V100 EAGER reason=<r> bs=- rows=<n> chunks=<c> n=<events of r> total=<all eager>`` at the
1st and then every 64th eager event OF EACH REASON (event-driven, no timer).

(1) 1st and 64th (and 128th), nothing in between (the real ``V100Peer._serve_loop`` on a scripted device)
(2) per reason apart: rows_gt_buckets / soft_chunks / soft_other each count and print on their own; the sum is eager_rounds
(3) the prefill defect reasons come from ``_serve_prefill_window`` (real ``PrefillGraphs``): pf_graph_off, bucket_missing, pieces_missing, n_chunks_budget,
    no_pfg, seat_prefill_off -- named and stable; a cause never carries into the next round
(4) no timer: the line depends on the event count only (a clock that jumps changes nothing); no clock call in the helper
(5) mutants: a line at every event (flood), one counter for all reasons, a dropped reason -- each turns a check red
(6) a prefill bucket whose capture failed: its windows run in the next larger CAPTURED bucket (eager_prefill stays 0, bucket_up counts, one boot line names
    the bucket and its substitute); the biggest bucket failing = the join is refused by name; mutant: route without the fallback -> red
The peer imports nothing from flliper (the AST envelope test in test_formhp_pf2b_v100stage_1109.py covers the module; checked again here).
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
PEER_PATH = os.path.join(MOE, "formhp_v100_peer.py")

ST_HDR = 5
SOFT_REASON, SOFT_ROWS, SOFT_CHUNKS, SOFT_CTRL, SOFT_STOP, SOFT_UNKNOWN = 0xE1, 1, 2, 3, 4, 9


def _load_source(name: str, src: str):
    spec = importlib.util.spec_from_loader(name, loader=None)
    m = importlib.util.module_from_spec(spec)
    m.__file__ = PEER_PATH
    sys.modules[name] = m
    exec(compile(src, PEER_PATH, "exec"), m.__dict__)  # noqa: S102 -- the peer module itself, optionally mutated
    return m


SRC = open(PEER_PATH).read()
PF_PATH = os.path.join(MOE, "formhp_peer_pfpieces.py")
PF_SRC = open(PF_PATH).read()
P = _load_source("formhp_v100_peer_eagerlive1110", SRC)


def _soft(code):
    return (SOFT_REASON << 56) | (code << 48) | 7


class _Graph:
    def replay(self):
        pass


class _Ev:
    def __init__(self, *a, **k):
        pass

    def record(self, s):
        pass


def _peer(M, monkeypatch, script, *, pfg=None, prefill=True, graphs=(8, 16), g_extra=None):
    """A V100Peer with just what ``_serve_loop`` touches (as test_formhp_v100eager_1109). ``script`` = per protocol round None (graph ran clean) or
    ``(code, hdr_word, n_chunks)`` (a soft decline)."""
    monkeypatch.setattr(torch.cuda, "stream", lambda s=None: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "Event", _Ev)
    monkeypatch.setattr(M, "write_json_atomic", lambda *a, **k: None)
    p = object.__new__(M.V100Peer)
    K = types.SimpleNamespace(soft_reason=SOFT_REASON, soft_rows=SOFT_ROWS, soft_chunks=SOFT_CHUNKS, soft_ctrl=SOFT_CTRL, soft_stop=SOFT_STOP,
                              st_hdr=ST_HDR, idle_ctrl_event=None, K={"FORMHP_PEER_IDLE_CTRL_MAGIC": 1})
    p.K = K
    p.rank, p.seat, p.prefill, p.shm_dir = 3, 1, prefill, "/nonexistent"
    mdr = max(graphs)
    g = dict(max_decode_rows=mdr, buffer_depth=4, max_uses_per_window=8, is_prefill=lambda rows, n, _m=mdr: int(n) > 1 or int(rows) > _m)
    g.update(g_extra or {})
    p.g = types.SimpleNamespace(**g)
    p.pfg = pfg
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
    p.rclk, p.trace, p.h_trace = None, None, None
    p._t_done_prev = 0.0
    p._rt_buf = []
    p.cb, p.n_applied = 0, 0
    p.stats = {"rounds": 0, "graph_rounds": 0, "eager_rounds": 0, "soft": {}, "eager_rows_gt_buckets": 0, "eager_rows_max": 0, "eager_soft": 0,
               "prefill_passes": 0, "eager_by_reason": {}}
    p.eager_calls = []
    p._eff_next = 10 ** 9
    it = iter(script)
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
            code, hdr_word, n_chunks = v
            p.hs_np[1] = _soft(code)
            p.hs_np[3] = hdr_word
            p.hs_np[ST_HDR] = n_chunks
        return None

    p._wait_round = wait_round
    return p


def _capture_log(M, monkeypatch):
    out = []
    monkeypatch.setattr(M, "log", lambda msg: out.append(msg))
    return out


def _live(out):
    return [x for x in out if x.startswith("V100 EAGER ")]


def _field(line, key):
    for w in line.split():
        if w.startswith(key + "="):
            return w.split("=", 1)[1]
    raise AssertionError(f"{key} not in {line!r}")


# ------------------------------------------------------------------------------------------------------------------------------ the checks
def check_first_and_64th(M, monkeypatch):
    out = _capture_log(M, monkeypatch)
    p = _peer(M, monkeypatch, [(SOFT_ROWS, 12, 1)] * 130)
    M.V100Peer._serve_loop(p)
    lines = _live(out)
    assert p.stats["eager_rounds"] == 130 == len(p.eager_calls), p.stats
    assert [int(_field(x, "n")) for x in lines] == [1, 64, 128], lines          # the 1st, the 64th, the 128th -- nothing in between
    assert [int(_field(x, "total")) for x in lines] == [1, 64, 128], lines
    assert all(_field(x, "reason") == "rows_gt_buckets" and _field(x, "rows") == "12" and _field(x, "chunks") == "1" for x in lines), lines
    assert lines[0] == "V100 EAGER reason=rows_gt_buckets bs=- rows=12 chunks=1 n=1 total=1 rank=3 seat=1", lines[0]


def check_per_reason(M, monkeypatch):
    out = _capture_log(M, monkeypatch)
    # 64 rows events (12 rows: a decode-class window with no rung), 3 events the device coded 'chunks' on a single-chunk decode header (a prefill
    # window would be named by its defect instead), 2 unknown-code events, interleaved; graph rounds in between count nothing
    script = []
    for i in range(64):
        script.append((SOFT_ROWS, 12, 1))
        if i == 3:
            script += [(SOFT_CHUNKS, 12, 1), None, (SOFT_UNKNOWN, 8, 1)]
        if i == 10:
            script += [(SOFT_CHUNKS, 12, 1), (SOFT_UNKNOWN, 8, 1), (SOFT_CHUNKS, 12, 1)]
    p = _peer(M, monkeypatch, script)
    M.V100Peer._serve_loop(p)
    lines = _live(out)
    by = {}
    for x in lines:
        by.setdefault(_field(x, "reason"), []).append(int(_field(x, "n")))
    assert by == {"rows_gt_buckets": [1, 64], "soft_chunks": [1], "soft_other": [1]}, (by, lines)
    s = p.stats["eager_by_reason"]
    assert s == {"rows_gt_buckets": 64, "soft_chunks": 3, "soft_other": 2}, s
    assert sum(s.values()) == p.stats["eager_rounds"] == p.stats["eager_rows_gt_buckets"] + p.stats["eager_soft"]
    # total = ALL eager rounds so far, whatever the reason: the 64th rows line comes after 64 + 3 + 2 events
    assert int(_field([x for x in lines if _field(x, "reason") == "rows_gt_buckets" and _field(x, "n") == "64"][0], "total")) == 69, lines


def _real_pfg(M, out, *, ladder=(16, 32), layers=2):
    return M.PrefillGraphs(layers, ladder, 32, rank=3, emit=out.append)


def check_prefill_defect_reasons(M, monkeypatch):
    out = _capture_log(M, monkeypatch)
    emitted = []
    cases, counted = {}, {}

    def run(name, pfg, *, prefill=True, n_chunks=1, dense0=20):
        p = _peer(M, monkeypatch, [(SOFT_CHUNKS if n_chunks > 1 else SOFT_ROWS, dense0, n_chunks)], pfg=pfg, prefill=prefill, graphs=(8,))
        M.V100Peer._serve_loop(p)
        cases[name] = [x for x in _live(out)]
        counted[name] = dict(p.stats["eager_by_reason"])
        out.clear()
        return p

    pf = _real_pfg(M, emitted)
    pf.off("capture failed")                                                         # (a) the whole path is off
    run("pf_graph_off", pf)
    pf = _real_pfg(M, emitted)
    pf.missing[32] = "capture OOM"                                                    # (b) one bucket failed its capture
    run("bucket_missing", pf, dense0=20)
    pf = _real_pfg(M, emitted)                                                        # (c) nothing captured at all
    run("pieces_missing", pf, dense0=20)
    pf = _real_pfg(M, emitted)
    run("n_chunks_budget", pf, n_chunks=4 * 8 + 1, dense0=32)                       # (d) more chunks than the use counter holds ((n-1)//4 >= 8)
    run("no_pfg", None, n_chunks=2, dense0=32)                                       # (e) no prefill pieces on this peer
    run("seat_prefill_off", _real_pfg(M, emitted), prefill=False, n_chunks=2, dense0=32)   # (f) a prefill=False seat
    # formhp-v100set-1110 (review of pf3080 B1, no double live lines): a defect the shared PrefillGraphs.note_eager wrote (its own EAGER line, in ``emitted``) is only
    # COUNTED under its reason; a defect it did not write (no pfg / a prefill=False seat) gets the V100 EAGER line
    noted = ("pf_graph_off", "bucket_missing", "pieces_missing", "n_chunks_budget")
    for key, lines in cases.items():
        assert counted[key] == {f"prefill_defect:{key}": 1}, (key, counted[key])        # counted under its reason, line or not
        if key in noted:
            assert lines == [], (key, lines)
        else:
            assert len(lines) == 1, (key, lines)
            assert _field(lines[0], "reason") == f"prefill_defect:{key}", (key, lines)
            assert _field(lines[0], "n") == "1"
    assert len([x for x in emitted if "FORMHP-V100-PFGRAPH EAGER" in x]) == len(noted), emitted
    assert _field(cases["no_pfg"][0], "chunks") == "2" and _field(cases["no_pfg"][0], "rows") == "32"

    # a cause never carries into the next round: a defect window, then a plain decode-class soft_rows window (no pieces involved)
    pf = _real_pfg(M, emitted)
    p = _peer(M, monkeypatch, [(SOFT_ROWS, 20, 1), (SOFT_ROWS, 5, 1)], pfg=pf, graphs=(8,))
    p.g.is_prefill = lambda rows, n: int(n) > 1 or int(rows) > 16
    M.V100Peer._serve_loop(p)
    assert [_field(x, "reason") for x in _live(out)] == ["rows_gt_buckets"], out        # the defect window's line is the shared note_eager's, not a second one
    assert p.stats["eager_by_reason"] == {"prefill_defect:pieces_missing": 1, "rows_gt_buckets": 1}


def check_no_timer_event_count_only(M, monkeypatch):
    out = _capture_log(M, monkeypatch)
    p = _peer(M, monkeypatch, [])
    now = [1000.0]
    for name in ("time", "monotonic", "perf_counter"):
        monkeypatch.setattr(M.time, name, lambda *a, _n=now: _n[0])
    for i in range(63):
        now[0] += 3600.0                                  # an hour between events: a timer would print
        p._eager_live("soft_other", 8, 1)
    lines = _live(out)
    assert [int(_field(x, "n")) for x in lines] == [1], lines   # the 1st only; the 2nd..63rd are silent however much time passes
    p._eager_live("soft_other", 8, 1)
    assert [int(_field(x, "n")) for x in _live(out)] == [1, 64], out


# ------------------------------------------------------------------------------------------------------------------------------ (1)-(4)
def test_1_first_and_64th_not_between(monkeypatch):
    check_first_and_64th(P, monkeypatch)


def test_2_per_reason_apart_and_the_sum_is_eager_rounds(monkeypatch):
    check_per_reason(P, monkeypatch)


def test_3_prefill_defect_reasons_named_and_stable(monkeypatch):
    check_prefill_defect_reasons(P, monkeypatch)


def test_4_no_timer_the_count_decides(monkeypatch):
    check_no_timer_event_count_only(P, monkeypatch)


def test_4b_no_clock_call_in_the_helper_and_the_round_path_adds_no_formatting():
    # formhp-pf3080-1110: the counter + line live in the SHARED pattern module (eager_live_line); the peer's _eager_live only calls it
    shared = P._pfpieces.eager_live_line
    for fn_obj in (P.V100Peer._eager_live, shared):
        fn = ast.parse(textwrap.dedent(inspect.getsource(fn_obj))).body[0]
        for n in ast.walk(fn):
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr in ("sleep", "monotonic", "time", "perf_counter", "perf_counter_ns", "Timer"):
                pytest.fail(f"a clock/timer in the live helper: {ast.dump(n)[:120]}")
            if isinstance(n, ast.Name) and n.id in ("Timer", "Thread"):
                pytest.fail("a timer/thread in the live helper")
    # the f-string is only reached under the due-compare (the line is built only when it is printed)
    src = textwrap.dedent(inspect.getsource(shared))
    assert src.index("if n == 1 or n % max(1, int(every)) == 0") < src.index('return (f"{label} reason=')
    assert "_pfpieces.eager_live_line(" in inspect.getsource(P.V100Peer._eager_live)
    assert P.EAGER_LIVE_EVERY == 64
    assert P._pfpieces.EAGER_LINE_EVERY == 64 == P.EAGER_LIVE_EVERY


def test_4c_the_peer_imports_only_the_one_list_of_tree_modules_and_nothing_heavy():
    """einecode S2: the old 'peer imports nothing from flliper' pin is replaced by ONE SOURCE -- the exact list test_formhp_nocpu_1108.PEER_TREE_MODULES -- plus nothing heavy."""
    import os
    import sys

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import test_formhp_nocpu_1108 as nc

    got = nc.peer_tree_modules(P.__file__)
    assert got == nc.PEER_TREE_MODULES, (sorted(set(got) - set(nc.PEER_TREE_MODULES)), sorted(set(nc.PEER_TREE_MODULES) - set(got)))
    heavy = ("transformers", "sglang", "sgl_kernel", "flashinfer", "msgspec", "vllm")
    for node in ast.walk(ast.parse(SRC)):
        names = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""] if isinstance(node, ast.ImportFrom) else []
        assert not any(m.split(".")[0] in heavy for m in names), names


# ------------------------------------------------------------------------------------------------------------------------------ (5) mutants
def _mutant(old: str, new: str):
    """A real source mutation of the peer, or -- formhp-pf3080-1110: the route / counter / live line moved to the shared pattern module -- of THAT file (the
    peer is then loaded against the mutated copy)."""
    if SRC.count(old) == 1:
        return _load_source("formhp_v100_peer_eagerlive1110_mut", SRC.replace(old, new))
    assert PF_SRC.count(old) == 1, (old, PF_SRC.count(old), SRC.count(old))
    spec = importlib.util.spec_from_loader("formhp_peer_pfpieces_mut", loader=None)
    pf = importlib.util.module_from_spec(spec)
    sys.modules["formhp_peer_pfpieces_mut"] = pf
    exec(compile(PF_SRC.replace(old, new), PF_PATH, "exec"), pf.__dict__)  # noqa: S102
    anchor = "_pfpieces = load_pfpieces_lib()"
    assert SRC.count(anchor) == 1
    return _load_source("formhp_v100_peer_eagerlive1110_mut", SRC.replace(anchor, "_pfpieces = sys.modules['formhp_peer_pfpieces_mut']"))


DUE = "if n == 1 or n % max(1, int(every)) == 0:"


def test_5a_mutant_a_line_at_every_event_is_red(monkeypatch):
    M = _mutant(DUE, "if True:")
    for check in (check_first_and_64th, check_per_reason, check_no_timer_event_count_only):
        with pytest.raises(AssertionError):
            check(M, monkeypatch)


def test_5b_mutant_one_counter_for_all_reasons_is_red(monkeypatch):
    M = _mutant("n = by[reason] = by.get(reason, 0) + 1", 'n = by[reason] = by.get("all", 0) + 1; by["all"] = n')
    with pytest.raises(AssertionError):
        check_per_reason(M, monkeypatch)


def test_5c_mutant_a_dropped_reason_is_red(monkeypatch):
    # the prefill-defect name is lost (the line says soft_chunks / rows_gt_buckets for a defect window)
    M = _mutant("self._eager_live(cause or (", "self._eager_live((")
    with pytest.raises(AssertionError):
        check_prefill_defect_reasons(M, monkeypatch)
    # the soft_other name is lost (unknown codes fall into soft_chunks)
    M2 = _mutant('else "soft_other"), hdr_rows, n_chunks, quiet=', 'else "soft_chunks"), hdr_rows, n_chunks, quiet=')
    with pytest.raises(AssertionError):
        check_per_reason(M2, monkeypatch)
    # no line for rows_gt_buckets at all
    M3 = _mutant('("rows_gt_buckets" if code == K.soft_rows else', '("" if code == K.soft_rows else')
    with pytest.raises(AssertionError):
        check_first_and_64th(M3, monkeypatch)


def test_5d_mutant_a_defect_key_dropped_in_route_is_red(monkeypatch):
    M = _mutant('self.route_key = "bucket_missing" if B in self.missing else "pieces_missing"', 'self.route_key = "pieces_missing"')
    with pytest.raises(AssertionError):
        check_prefill_defect_reasons(M, monkeypatch)


# ------------------------------------------------------------------------------------------------------------------------------ (6) bucket fallback
class _G:
    def replay(self):
        pass

    def pool(self):
        return None


def _capture(M, ladder, fail, *, layers=2):
    out = []
    pf = M.PrefillGraphs(layers, ladder, ladder[-1], rank=3, emit=out.append)

    def body(L, B):
        if B in fail and L == layers - 1:
            raise RuntimeError(f"cudaErrorStreamCaptureInvalidated at bucket {B}")

    @contextlib.contextmanager
    def ctx(g, pool):
        yield

    pf.capture(body, new_graph=_G, capture_ctx=ctx, prepare=lambda: None, sync=lambda: None, check=lambda L, B: None, free_mib=lambda: 1000)
    return pf, out


def check_route_up(M, monkeypatch):
    # (a) a MIDDLE bucket fails: its windows run in the next larger captured one; the others in their own
    pf, out = _capture(M, (64, 128, 256, 512), {128})
    assert sorted(pf.missing) == [128] and pf.join_refusal() is None
    assert pf.route(100, 1) == (256, "") and pf.route_up_from == 128
    assert pf.route(128, 1) == (256, "") and pf.route_up_from == 128
    assert pf.route(64, 1) == (64, "") and pf.route_up_from == 0
    assert pf.route(200, 1) == (256, "") and pf.route_up_from == 0
    assert pf.route(10, 3) == (512, "") and pf.route_up_from == 0            # several chunks -> S, captured
    boot = [x for x in out if "NOT-CAPTURED" in x]
    assert len(boot) == 1 and "buckets=[128]" in boot[0] and "-> served by 256" in boot[0] and "cudaErrorStreamCaptureInvalidated" in boot[0], out
    pf.note_up(128, 256)
    pf.note_up(128, 256)
    assert pf.stats["bucket_up"] == 2 and len([x for x in out if " UP " in x]) == 1       # counted every time, named once per own bucket
    assert pf.stats["eager_prefill"] == 0
    # two failures in a row: the next larger CAPTURED one
    pf2, _ = _capture(M, (64, 128, 256, 512), {128, 256})
    assert pf2.route(100, 1) == (512, "") and pf2.route_up_from == 128 and pf2.join_refusal() is None
    # (b) the BIGGEST fails: no fallback -- the join is refused by name, and its windows are no graph window
    pf3, out3 = _capture(M, (64, 128, 256, 512), {512})
    msg = pf3.join_refusal()
    assert msg is not None and "512" in msg and "cudaErrorStreamCaptureInvalidated" in msg and "refused" in msg, msg
    assert pf3.route(100, 1) == (128, "") and pf3.route(10, 3)[0] is None and pf3.route_key == "bucket_missing"
    assert pf3.route(300, 1)[0] is None
    boot3 = [x for x in out3 if "NOT-CAPTURED" in x]
    assert len(boot3) == 1 and "NONE (join refused)" in boot3[0], out3
    # nothing failed: no boot line, no refusal
    pf4, out4 = _capture(M, (64, 128), set())
    assert pf4.join_refusal() is None and not [x for x in out4 if "NOT-CAPTURED" in x] and pf4.route(100, 1) == (128, "")


def test_6_a_failed_bucket_runs_in_the_next_larger_one_and_the_biggest_refuses_the_join(monkeypatch):
    check_route_up(P, monkeypatch)


def test_6b_the_peer_capture_raises_the_named_refusal_source_wiring():
    src = inspect.getsource(P.V100Peer._capture_prefill)
    assert src.index("join_refusal()") < src.index("} ON rank"), "the refusal comes before the ON line"
    assert "raise V100PeerError" in src[src.index("join_refusal()"):]


def test_6c_mutant_route_without_the_fallback_is_red(monkeypatch):
    M = _mutant("R = self.substitute(B)", "R = B if self._complete(B) else None")
    with pytest.raises(AssertionError):
        check_route_up(M, monkeypatch)


def test_6d_mutant_the_biggest_bucket_missing_is_not_refused_is_red(monkeypatch):
    M = _mutant("        if self._complete(top):\n            return None\n", "        return None\n")
    with pytest.raises(AssertionError):
        check_route_up(M, monkeypatch)
